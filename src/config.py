import os

class Config:
    # ディレクトリ
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    DATA_DIR = os.path.join(BASE_DIR, 'data')

    VECTOR_DB_PATH = os.environ.get('VECTOR_DB_PATH', os.path.join(DATA_DIR, 'chroma_db'))
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER', os.path.join(DATA_DIR, 'uploads'))
    GENERATED_IMAGES_FOLDER = os.environ.get('GENERATED_IMAGES_FOLDER', os.path.join(DATA_DIR, 'generated_images'))

    # Flask
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

    # モデル設定（埋め込みは CLIP で 512 次元）
    CLIP_MODEL_NAME = os.environ.get('CLIP_MODEL_NAME', 'openai/clip-vit-base-patch32')
    EMBEDDING_DIMENSION = int(os.environ.get('EMBEDDING_DIMENSION', 512))

    # OpenAI 画像生成
    OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
    OPENAI_API_BASE = os.environ.get('OPENAI_API_BASE', 'https://api.openai.com/v1')
    # 互換のため設定値は残すが、実装側で自動フォールバック
    OPENAI_MODEL = os.environ.get('OPENAI_MODEL', 'dall-e-3')  # 失敗時は gpt-image-1 を使用
    OPENAI_IMAGE_SIZE = os.environ.get('OPENAI_IMAGE_SIZE', '1024x1024')
    OPENAI_IMAGE_QUALITY = os.environ.get('OPENAI_IMAGE_QUALITY', 'standard')

    # RAG 検索既定
    DEFAULT_TOP_K = int(os.environ.get('DEFAULT_TOP_K', 3))
    MAX_TOP_K = int(os.environ.get('MAX_TOP_K', 10))
    SIMILARITY_THRESHOLD = float(os.environ.get('SIMILARITY_THRESHOLD', 0.0))

    # CORS（開発用は *、本番はホワイトリストに）
    CORS_ORIGINS = os.environ.get('CORS_ORIGINS', '*')

