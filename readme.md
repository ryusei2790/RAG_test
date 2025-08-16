# 自社専用レシピAPIサーバー (FastAPI + MongoDB)

このプロジェクトは **FastAPI** を使って構築したバックエンドサーバーです。  
楽天レシピAPIから複数のレシピを取得し、MongoDBに保存します。  
フロントエンドからのリクエストに対して、保存されたレシピ情報（画像URL・タイトル・材料など）を返します。

---

## ディレクトリ構成

project-root/
│
├── README.md
├── requirements.txt
├── venv/ # Python仮想環境 (任意)
└── src/
├── init.py # パッケージ認識用
├── main.py # エントリーポイント (FastAPIアプリ起動)
├── config.py # 設定情報 (APIキー・DB接続情報など)
├── db.py # MongoDB接続処理
├── recipe_service.py # 楽天レシピAPI呼び出し + DB保存処理
└── models.py # Pydanticモデル定義

yaml
コピーする
編集する

---

## 環境セットアップ

1. **仮想環境を作成**
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate      # Windows
依存ライブラリをインストール

bash
コピーする
編集する
pip install -r requirements.txt
MongoDB を起動
ローカルで mongodb://localhost:27017 が動いている必要があります。
または MongoDB Atlas などのクラウドを利用してください。

起動方法
⚠️ 注意
python src/main.py で実行すると ModuleNotFoundError: No module named 'src' が発生することがあります。
正しくは -m オプションを付けて起動してください。

正しい起動コマンド
bash
コピーする
編集する
# プロジェクトのルートディレクトリで実行
python -m src.main
開発用(Uvicornホットリロードあり)
bash
コピーする
編集する
uvicorn src.main:app --reload
よくあるエラーと対処
ModuleNotFoundError: No module named 'src'
原因: python src/main.py で実行している。
解決策:

python -m src.main を使う

PYTHONPATH を設定する

src/__init__.py を置いてパッケージ認識させる

API エンドポイント
メソッド	パス	説明
GET	/recipes	MongoDBから保存済みレシピ一覧を取得
POST	/recipes	楽天レシピAPIから取得 → MongoDB保存

今後の拡張予定
レシピ検索条件の追加（カテゴリ、キーワードなど）

レシピ画像のキャッシュ保存

APIレスポンスのページング対応



rag_image_ai/
├── src/
│   ├── main.py                    # メインアプリケーション
│   ├── models/                    # モデル関連ファイル
│   │   └── rag_model.py          # RAGシステムのコアロジック
│   ├── routes/
│   │   ├── rag_routes.py         # RAG機能のAPIエンドポイント
│   │   └── image_generation_routes.py  # 画像生成APIエンドポイント
│   └── static/
│       └── index.html            # Webインターフェース
├── data/                         # データストレージ (自動生成されます)
├── requirements.txt              # 依存関係
└── venv/                        # Python仮想環境
# RAG画像生成AIシステム - 必要なライブラリ

# Webフレームワーク
Flask==3.1.1
flask-cors==6.0.0
Werkzeug==3.1.3

# OpenAI API
openai==1.99.9

# ベクトルデータベース
chromadb==1.0.16

# 機械学習・AI
torch==2.8.0
torchvision==0.23.0
transformers==4.55.0
sentence-transformers==5.1.0
huggingface-hub==0.34.4

# 画像処理
pillow==11.3.0

# 数値計算
numpy==2.3.2
scipy==1.16.1
scikit-learn==1.7.1

# HTTP通信
requests==2.32.4
httpx==0.28.1

# 環境変数管理
python-dotenv==1.1.1

# その他のユーティリティ
tqdm==4.67.1
pydantic==2.11.7
click==8.2.1

# RAG画像生成AIシステム

## 概要

このプロジェクトは、RAG（Retrieval-Augmented Generation）技術を活用した、企業向けの画像生成AIシステムです。従来の画像生成AIとは異なり、企業固有のデータ（テキストや画像）を基に関連情報を検索し、その情報を使ってプロンプトを拡張することで、よりブランドやスタイルに合った画像を生成できます。

## 主な機能

- **RAG機能**: 企業内のテキストや画像データから関連情報を検索し、画像生成の精度を高めます。
- **画像生成**: OpenAIのDALL-E 3を利用して、高品質な画像を生成します。
- **プロンプト拡張**: 検索された関連情報に基づいて、画像生成のためのプロンプトを自動的に最適化します。
- **Webインターフェース**: 直感的で使いやすいWebベースのインターフェースを通じて、簡単に操作できます。
- **データ管理**: 企業独自のテキストデータや画像データをシステムに追加・管理できます。

## システムのメリット

- **ブランドの一貫性**: 企業独自のデータに基づいた画像生成により、ブランドイメージに沿った画像を安定して作成できます。
- **コンテンツ制作の効率化**: マーケティング素材や広告画像を迅速に生成し、制作時間を大幅に短縮します。
- **コスト削減**: 外部デザイナーへの依存を減らし、内製化を促進します。
- **創造性の向上**: AIが新しいアイデアを提案し、クリエイティブな作業をサポートします。

## 技術スタック

- **バックエンド**: Python, Flask
- **AI/ML**: OpenAI API (DALL-E 3), CLIP (Contrastive Language-Image Pre-training), ChromaDB (ベクトルデータベース)
- **フロントエンド**: HTML, CSS, JavaScript

## インストールと実行方法

### 前提条件

- Python 3.8以上
- OpenAI APIキー

### セットアップ手順

1. **プロジェクトのクローンまたはダウンロード**
   ```bash
   git clone <リポジトリURL> rag_image_ai
   cd rag_image_ai
   ```

2. **仮想環境の作成と有効化**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windowsの場合は `venv\Scripts\activate`
   ```

3. **必要なライブラリのインストール**
   ```bash
   pip install -r requirements.txt
   ```
   `requirements.txt`がない場合は、以下のコマンドで個別にインストールしてください。
   ```bash
   pip install Flask Flask-CORS openai chromadb sentence-transformers Pillow numpy torch torchvision transformers requests python-dotenv
   ```

4. **OpenAI APIキーの設定**
   プロジェクトのルートディレクトリに `.env` ファイルを作成し、以下の内容を記述してください。
   ```
   OPENAI_API_KEY=あなたのOpenAI_APIキー
   ```
   `あなたのOpenAI_APIキー`を実際のAPIキーに置き換えてください。

5. **アプリケーションの起動**
   ```bash
   python src/main.py
   ```

6. **Webインターフェースへのアクセス**
   ブラウザで `http://localhost:5000` にアクセスしてください。

## 使い方

1. **データ管理**: 「データ管理」タブから、企業独自のテキストや画像データをアップロードできます。サンプルデータも簡単にアップロード可能です。
2. **画像生成**: 「画像生成」タブで、生成したい画像のプロンプトを入力します。RAG機能を有効にすることで、アップロードしたデータに基づいた、より関連性の高い画像を生成できます。

詳細な操作方法やAPI仕様については、`rag_image_ai_documentation.md` を参照してください。

## 今後の展望

- セキュリティ機能（認証・認可）の強化
- パフォーマンスの最適化
- 複数の画像生成モデルへの対応
- 高度な分析・レポート機能の追加

## 貢献

このプロジェクトへの貢献を歓迎します。バグ報告や機能提案は、GitHubリポジトリのIssueトラッカーをご利用ください。

## ライセンス

[ライセンス情報（例: MIT License）]






