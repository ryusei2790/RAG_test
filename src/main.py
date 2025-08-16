import os
from flask import Flask, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

# from src.config import Config
# from src.logging_config import setup_logging
# from src.routes.rag_routes import rag_bp
# from src.routes.image_generation_routes import image_bp

from config import Config
from logging_config import setup_logging
from routes.rag_routes import rag_bp
from routes.image_generation_routes import image_bp


def create_app() -> Flask:
    load_dotenv()
    setup_logging()

    app = Flask(__name__, static_folder='static')

    # 設定
    app.config.from_object(Config)

    # ディレクトリ作成
    os.makedirs(app.config['VECTOR_DB_PATH'], exist_ok=True)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['GENERATED_IMAGES_FOLDER'], exist_ok=True)

    # CORS（開発中は *）
    CORS(app, resources={r"/api/*": {"origins": app.config['CORS_ORIGINS']}})

    # ルート登録
    app.register_blueprint(rag_bp)
    app.register_blueprint(image_bp)

    @app.route('/')
    def index():
        return send_from_directory(app.static_folder, 'index.html')

    return app


if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)
