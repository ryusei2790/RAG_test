import os
import base64
import time
from io import BytesIO
from flask import Blueprint, request, jsonify, current_app, send_from_directory
from PIL import Image
import logging

from src.routes.rag_routes import init_rag_system, rag_system

from openai import OpenAI

image_bp = Blueprint('image', __name__, url_prefix='/api')
logger = logging.getLogger(__name__)


def _ensure_dirs():
    os.makedirs(current_app.config['GENERATED_IMAGES_FOLDER'], exist_ok=True)


def _openai_client():
    api_key = current_app.config['OPENAI_API_KEY']
    base_url = current_app.config['OPENAI_API_BASE']
    if not api_key:
        raise RuntimeError('OPENAI_API_KEY が設定されていません')
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client


@image_bp.route('/images/<path:filename>', methods=['GET'])
def serve_generated_image(filename):
    return send_from_directory(current_app.config['GENERATED_IMAGES_FOLDER'], filename)


@image_bp.route('/generate_image', methods=['POST'])
def generate_image():
    try:
        init_rag_system()
        _ensure_dirs()

        payload = request.get_json() or {}
        prompt = payload.get('prompt')
        if not prompt:
            return jsonify({'success': False, 'error': 'prompt は必須です'}), 400

        use_rag = bool(payload.get('use_rag', True))
        search_type = payload.get('search_type', 'text')
        top_k = int(payload.get('top_k', current_app.config['DEFAULT_TOP_K']))
        size = payload.get('image_size', current_app.config['OPENAI_IMAGE_SIZE'])
        quality = payload.get('quality', current_app.config['OPENAI_IMAGE_QUALITY'])

        enhanced_prompt = prompt
        rag_results = []
        if use_rag:
            n_results = max(1, min(top_k, current_app.config['MAX_TOP_K']))
            if search_type == 'image':
                rag_results = rag_system.search_images_by_text(prompt, n_results)
            else:
                rag_results = rag_system.search_text(prompt, n_results)
            enhanced_prompt = rag_system.generate_enhanced_prompt(prompt, rag_results, top_k=n_results)

        t0 = time.time()
        client = _openai_client()
        model = current_app.config['OPENAI_MODEL']

        try:
            resp = client.images.generate(
                model=model,
                prompt=enhanced_prompt,
                size=size,
                quality=quality,
                n=1,
            )
        except Exception as e:
            logger.warning(f"images.generate failed with model={model}: {e}; fallback to gpt-image-1")
            resp = client.images.generate(
                model='gpt-image-1',
                prompt=enhanced_prompt,
                size=size,
                quality=quality,
                n=1,
            )

        b64 = resp.data[0].b64_json
        img_bytes = base64.b64decode(b64)
        img = Image.open(BytesIO(img_bytes)).convert('RGB')

        fname = f"gen_{int(time.time())}.png"
        path = os.path.join(current_app.config['GENERATED_IMAGES_FOLDER'], fname)
        img.save(path)
        url = f"/api/images/{fname}"

        elapsed = time.time() - t0
        return jsonify({
            'success': True,
            'image_path': path,
            'image_url': url,
            'original_prompt': prompt,
            'enhanced_prompt': enhanced_prompt,
            'rag_results': rag_results,
            'generation_time': round(elapsed, 3)
        })

    except Exception as e:
        logger.exception("generate_image error")
        return jsonify({'success': False, 'error': str(e)}), 500
