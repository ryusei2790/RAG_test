from __future__ import annotations
import os
import time
import uuid
import logging
from typing import Dict, List, Any

import numpy as np
from PIL import Image

import chromadb
from chromadb.utils import embedding_functions

import torch
from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)


class RAGSystem:
    """CLIP 埋め込み + Chroma による簡易 RAG コア。テキスト/画像の両方を取り扱う。"""

    def __init__(self, persist_directory: str, collection_name: str = 'rag_collection',
                 clip_model_name: str = 'openai/clip-vit-base-patch32'):
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)

        self._device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self._device}")

        # CLIP（テキスト/画像共通の 512 次元）
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.clip = CLIPModel.from_pretrained(clip_model_name).to(self._device).eval()

        # Chroma（永続モード）
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    # ── 内部: 埋め込み ─────────────────────────────────────
    def _embed_text(self, text: str) -> List[float]:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        for k in inputs:
            inputs[k] = inputs[k].to(self._device)
        with torch.no_grad():
            out = self.clip.get_text_features(**inputs)
        vec = out.cpu().numpy().astype(np.float32)
        vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
        return vec[0].tolist()

    def _embed_image(self, image_path: str) -> List[float]:
        image = Image.open(image_path).convert('RGB')
        inputs = self.processor(images=image, return_tensors="pt")
        for k in inputs:
            inputs[k] = inputs[k].to(self._device)
        with torch.no_grad():
            out = self.clip.get_image_features(**inputs)
        vec = out.cpu().numpy().astype(np.float32)
        vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
        return vec[0].tolist()

    # ── 公開 API: 追加 ─────────────────────────────────────
    def add_text_document(self, text: str, metadata: Dict[str, Any] | None = None, doc_id: str | None = None) -> str:
        assert text and isinstance(text, str)
        _id = doc_id or str(uuid.uuid4())
        _meta = metadata.copy() if metadata else {}
        _meta.setdefault('type', 'text')
        _meta.setdefault('content', text)
        _meta.setdefault('timestamp', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))

        emb = self._embed_text(text)
        self.collection.add(ids=[_id], embeddings=[emb], metadatas=[_meta], documents=[text])
        return _id

    def add_image_document(self, image_path: str, description: str = '', metadata: Dict[str, Any] | None = None,
                           doc_id: str | None = None) -> str:
        assert os.path.exists(image_path), f"Image not found: {image_path}"
        _id = doc_id or str(uuid.uuid4())
        _meta = metadata.copy() if metadata else {}
        _meta.setdefault('type', 'image')
        _meta.setdefault('filename', os.path.basename(image_path))
        _meta.setdefault('content', description)
        _meta.setdefault('timestamp', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))

        emb = self._embed_image(image_path)
        self.collection.add(ids=[_id], embeddings=[emb], metadatas=[_meta], documents=[description or _meta['filename']])
        return _id

    # ── 公開 API: 検索 ─────────────────────────────────────
    def search_text(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        q = self._embed_text(query)
        res = self.collection.query(query_embeddings=[q], n_results=n_results)
        return self._format_query_result(res)

    def search_images_by_text(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        # テキストクエリで画像も含む（タイプ条件をフロント側でフィルタ可能）
        return self.search_text(query, n_results)

    def search_images_by_image(self, image_path: str, n_results: int = 5) -> List[Dict[str, Any]]:
        q = self._embed_image(image_path)
        res = self.collection.query(query_embeddings=[q], n_results=n_results)
        return self._format_query_result(res)

    def generate_enhanced_prompt(self, original_query: str, search_results: List[Dict[str, Any]], top_k: int = 3) -> str:
        refs = []
        for r in search_results[:top_k]:
            meta = r.get('metadata', {})
            content = meta.get('content') or r.get('document') or ''
            if content:
                refs.append(content)
        context = '\n- '.join(refs)
        enhanced = f"""
        あなたは企業ブランドに適合した画像プロンプトを作る支援者です。
        目的: 下記の企業固有の文脈を反映した、高品質で一貫性のある画像プロンプトを作成します。
        元の要求: {original_query}
        参考情報:
        - {context}
        出力: シンプルで具体的な1文の英語プロンプト。
        """.strip()
        return enhanced

    # ── ユーティリティ ───────────────────────────────────
    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            count = self.collection.count()
        except Exception:
            count = 0
        return {
            'persist_directory': self.persist_directory,
            'collection': self.collection.name,
            'count': count,
        }

    @staticmethod
    def _format_query_result(res: Dict[str, Any]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        ids = res.get('ids', [[]])[0]
        docs = res.get('documents', [[]])[0]
        metas = res.get('metadatas', [[]])[0]
        dists = res.get('distances', [[]])
        # Chroma は距離または類似度を返す。ここでは距離が小さいほど近い前提で類似度に変換（簡易）
        sims = None
        if dists and len(dists) > 0 and len(dists[0]) == len(ids):
            arr = np.array(dists[0], dtype=np.float32)
            sims = (1.0 - np.clip(arr, 0.0, 1.0)).tolist()
        for i, _id in enumerate(ids):
            r = {
                'id': _id,
                'document': docs[i] if i < len(docs) else None,
                'metadata': metas[i] if i < len(metas) else None,
            }
            if sims is not None:
                r['similarity'] = float(sims[i])
            results.append(r)
        return results
