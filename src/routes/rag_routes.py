import os
import json
import uuid
import tempfile
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from PIL import Image

# from models.rag_model import RAGSystem
from models.rag_model import RAGSystem

rag_bp = Blueprint('rag', __name__, url_prefix='/api/rag')

# グローバル（開発用）。本番はアプリファクトリで注入推奨。
rag_system: RAGSystem | None = None

def init_rag_system():
    global rag_system
    if rag_system is None:
        persist_dir = current_app.config['VECTOR_DB_PATH']
        clip_model = current_app.config['CLIP_MODEL_NAME']
        rag_system = RAGSystem(persist_directory=persist_dir, clip_model_name=clip_model)
    return rag_system


@rag_bp.route('/init', methods=['POST'])
def initialize_rag():
    try:
        init_rag_system()
        return jsonify({'status': 'success', 'stats': rag_system.get_collection_stats()})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@rag_bp.route('/stats', methods=['GET'])
def get_stats():
    try:
        init_rag_system()
        return jsonify({'status': 'success', 'stats': rag_system.get_collection_stats()})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@rag_bp.route('/add_text', methods=['POST'])
def add_text_document():
    try:
        init_rag_system()
        data = request.get_json() or {}
        text = data.get('text') or data.get('content')
        if not text:
            return jsonify({'status': 'error', 'message': 'text/content は必須です'}), 400
        metadata = data.get('metadata') or {}
        doc_id = data.get('doc_id')
        rid = rag_system.add_text_document(text, metadata, doc_id)
        return jsonify({'status': 'success', 'doc_id': rid})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'テキスト追加エラー: {e}'}), 500


@rag_bp.route('/add_image', methods=['POST'])
def add_image_document():
    try:
        init_rag_system()
        if 'image' not in request.files:
            return jsonify({'status': 'error', 'message': 'image ファイルが必要です'}), 400

        file = request.files['image']
        if not file.filename:
            return jsonify({'status': 'error', 'message': 'ファイル名が空です'}), 400

        filename = secure_filename(file.filename)
        unique = f"{uuid.uuid4()}_{filename or 'image.jpg'}"
        upload_dir = current_app.config['UPLOAD_FOLDER']
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, unique)
        file.save(file_path)

        description = request.form.get('description', '')
        metadata_raw = request.form.get('metadata', '{}')
        try:
            metadata = json.loads(metadata_raw) if metadata_raw else {}
        except Exception:
            metadata = {}

        rid = rag_system.add_image_document(file_path, description, metadata)
        return jsonify({'status': 'success', 'doc_id': rid, 'file_path': file_path})

    except Exception as e:
        return jsonify({'status': 'error', 'message': f'画像追加エラー: {e}'}), 500


@rag_bp.route('/search_text', methods=['POST'])
def search_text():
    try:
        init_rag_system()
        data = request.get_json() or {}
        query = data.get('query')
        if not query:
            return jsonify({'status': 'error', 'message': 'query は必須です'}), 400
        n_results = int(data.get('n_results', current_app.config['DEFAULT_TOP_K']))
        n_results = max(1, min(n_results, current_app.config['MAX_TOP_K']))
        res = rag_system.search_text(query, n_results)
        return jsonify({'status': 'success', 'results': res})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'テキスト検索エラー: {e}'}), 500


@rag_bp.route('/search_images_by_text', methods=['POST'])
def search_images_by_text():
    try:
        init_rag_system()
        data = request.get_json() or {}
        query = data.get('query')
        if not query:
            return jsonify({'status': 'error', 'message': 'query は必須です'}), 400
        n_results = int(data.get('n_results', current_app.config['DEFAULT_TOP_K']))
        n_results = max(1, min(n_results, current_app.config['MAX_TOP_K']))
        res = rag_system.search_images_by_text(query, n_results)
        return jsonify({'status': 'success', 'results': res})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'画像検索エラー: {e}'}), 500


@rag_bp.route('/search_images_by_image', methods=['POST'])
def search_images_by_image():
    try:
        init_rag_system()
        if 'image' not in request.files:
            return jsonify({'status': 'error', 'message': 'image ファイルが必要です'}), 400

        file = request.files['image']
        if not file.filename:
            return jsonify({'status': 'error', 'message': 'ファイル名が空です'}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            file.save(tmp.name)
        try:
            n_results = int(request.form.get('n_results', current_app.config['DEFAULT_TOP_K']))
            n_results = max(1, min(n_results, current_app.config['MAX_TOP_K']))
            res = rag_system.search_images_by_image(tmp.name, n_results)
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
        return jsonify({'status': 'success', 'results': res})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'画像類似検索エラー: {e}'}), 500


@rag_bp.route('/generate_prompt', methods=['POST'])
def generate_enhanced_prompt():
    try:
        init_rag_system()
        data = request.get_json() or {}
        query = data.get('query')
        if not query:
            return jsonify({'status': 'error', 'message': 'query は必須です'}), 400
        search_type = data.get('search_type', 'text')
        n_results = int(data.get('n_results', 3))
        n_results = max(1, min(n_results, current_app.config['MAX_TOP_K']))

        if search_type == 'image':
            search_results = rag_system.search_images_by_text(query, n_results)
        else:
            search_results = rag_system.search_text(query, n_results)

        enhanced = rag_system.generate_enhanced_prompt(query, search_results, top_k=n_results)
        return jsonify({'status': 'success', 'original_query': query, 'enhanced_prompt': enhanced, 'search_results': search_results})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'プロンプト生成エラー: {e}'}), 500


@rag_bp.route('/upload_sample_data', methods=['POST'])
def upload_sample_data():
    try:
        init_rag_system()
        samples = [
            {
                'text': 'Our brand uses blue and white. The logo is circular with clean sans-serif typography.',
                'metadata': {'category': 'brand', 'style': 'modern'}
            },
            {
                'text': 'Products should look premium, minimal, with generous whitespace and soft shadows.',
                'metadata': {'category': 'guideline', 'style': 'minimal'}
            },
            {
                'text': 'Marketing targets young professionals. Imagery should feel trustworthy and innovative.',
                'metadata': {'category': 'marketing', 'mood': 'trustworthy'}
            },
        ]
        added = []
        for i, s in enumerate(samples):
            rid = rag_system.add_text_document(s['text'], s['metadata'], f'sample_text_{i}')
            added.append(rid)
        return jsonify({'status': 'success', 'added_documents': added, 'stats': rag_system.get_collection_stats()})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'サンプルデータ追加エラー: {e}'}), 500

