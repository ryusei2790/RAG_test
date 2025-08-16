from flask import Blueprint, jsonify, request
from models.user import User, db

user_bp = Blueprint('user', __name__)

# ユーザー一覧取得
@user_bp.route('/users', methods=['GET'])
def get_users():
    users = User.query.all()
    return jsonify([user.to_dict() for user in users]), 200


# ユーザー作成
@user_bp.route('/users', methods=['POST'])
def create_user():
    data = request.json
    if not data or 'username' not in data or 'email' not in data:
        return jsonify({"error": "username and email are required"}), 400
    
    # 重複チェック
    if User.query.filter_by(email=data['email']).first():
        return jsonify({"error": "Email already exists"}), 400

    user = User(username=data['username'], email=data['email'])
    db.session.add(user)
    db.session.commit()
    return jsonify(user.to_dict()), 201


# 特定ユーザー取得
@user_bp.route('/users/<int:user_id>', methods=['GET'])
def get_user(user_id):
    user = User.query.get_or_404(user_id)
    return jsonify(user.to_dict()), 200


# ユーザー更新
@user_bp.route('/users/<int:user_id>', methods=['PUT'])
def update_user(user_id):
    user = User.query.get_or_404(user_id)
    data = request.json or {}

    if "username" in data:
        user.username = data["username"]
    if "email" in data:
        # メール重複チェック
        if User.query.filter(User.email == data["email"], User.id != user_id).first():
            return jsonify({"error": "Email already in use"}), 400
        user.email = data["email"]

    db.session.commit()
    return jsonify(user.to_dict()), 200


# ユーザー削除
@user_bp.route('/users/<int:user_id>', methods=['DELETE'])
def delete_user(user_id):
    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    return '', 204
