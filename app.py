from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
import torch
import glob
import os
import secrets
from datetime import datetime
from src.model import Transformer
from src.tokenizer import PerCharTokenizer

app = Flask(__name__)

# --- Настройка базы данных ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///keys.db'  # файл БД в корне
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- Модель API-ключа ---
class APIKey(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(64), unique=True, nullable=False)
    owner = db.Column(db.String(100), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    active = db.Column(db.Boolean, default=True)

    def __repr__(self):
        return f'<APIKey {self.owner} ({self.key[:8]}...)>'

# Создаём таблицы при первом запуске
with app.app_context():
    db.create_all()

# --- Загрузка модели Enigma ---
print("Загрузка модели Enigma...")
with open('data/new_dna.txt', 'r', encoding='utf-8') as f:
    text = f.read()
tokenizer = PerCharTokenizer(text)

model = Transformer(
    vocab_size=tokenizer.vocab_size,
    n_embd=384,
    n_head=6,
    n_layer=6,
    block_size=128
)

# Загрузка весов (чекпоинт или основная модель)
checkpoints = glob.glob('weights/enigma_checkpoint_step_*.pth')
if checkpoints:
    latest = max(checkpoints, key=os.path.getctime)
    model.load_state_dict(torch.load(latest, map_location='cpu'))
    print(f"Загружен чекпоинт: {latest}")
else:
    model.load_state_dict(
        torch.load('weights/enigma_model.pth', map_location='cpu'),
        strict=False
    )
    print("Загружена основная модель (strict=False)")

model.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)
print("Модель Enigma готова!")

# --- Админ-токен для управления ключами (задаётся через переменную окружения) ---
ADMIN_TOKEN = os.environ.get('ADMIN_TOKEN', secrets.token_urlsafe(32))
if not os.environ.get('ADMIN_TOKEN'):
    print(f"⚡ Сгенерирован временный ADMIN_TOKEN: {ADMIN_TOKEN}")
    print("   Установите переменную ADMIN_TOKEN, чтобы зафиксировать его.")

# --- Вспомогательные функции ---
def check_api_key(request):
    """Проверяет наличие и активность API-ключа в заголовке X-API-Key"""
    provided_key = request.headers.get('X-API-Key')
    if not provided_key:
        return False
    key_record = APIKey.query.filter_by(key=provided_key, active=True).first()
    return key_record is not None

# --- Веб-интерфейс ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    prompt = data.get('prompt', '').strip()
    temperature = data.get('temperature', 0.8)
    max_tokens = data.get('max_tokens', 150)

    if not prompt:
        return jsonify({'error': 'Пустой запрос'}), 400

    try:
        full_prompt = f"Пользователь: {prompt}\nEnigma:"
        input_ids = torch.tensor(tokenizer.encode(full_prompt), dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=temperature)
        response = tokenizer.decode(output_ids[0].tolist())
        response = response[len(full_prompt):].lstrip()
        if not response:
            response = "(Модель не сгенерировала ответ)"
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- API для разработчиков ---
@app.route('/api/generate', methods=['POST'])
def api_generate():
    # Проверка ключа
    if not check_api_key(request):
        return jsonify({'error': 'Invalid or missing API key'}), 401

    data = request.get_json()
    if not data or 'prompt' not in data:
        return jsonify({'error': 'Missing "prompt" field'}), 400

    prompt = data['prompt'].strip()
    temperature = data.get('temperature', 0.8)
    max_tokens = data.get('max_tokens', 150)

    if not prompt:
        return jsonify({'error': 'Empty prompt'}), 400

    try:
        full_prompt = f"Пользователь: {prompt}\nEnigma:"
        input_ids = torch.tensor(tokenizer.encode(full_prompt), dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=temperature)
        response = tokenizer.decode(output_ids[0].tolist())
        response = response[len(full_prompt):].lstrip()
        if not response:
            response = "(Модель не сгенерировала ответ)"
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- Регистрация нового разработчика (получение ключа) ---
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    if not data or 'owner' not in data:
        return jsonify({'error': 'Missing "owner" field'}), 400

    owner = data['owner'].strip()
    if not owner:
        return jsonify({'error': 'Owner cannot be empty'}), 400

    # Проверяем, не существует ли уже владелец (можно убрать, если хотите несколько ключей на одного владельца)
    existing = APIKey.query.filter_by(owner=owner, active=True).first()
    if existing:
        return jsonify({'error': 'Owner already has an active key'}), 409

    # Генерируем новый ключ
    new_key = secrets.token_urlsafe(32)
    api_key = APIKey(key=new_key, owner=owner)
    db.session.add(api_key)
    db.session.commit()

    return jsonify({
        'key': new_key,
        'owner': owner,
        'message': 'Key generated successfully. Use it in X-API-Key header.'
    }), 201

# --- Отзыв ключа (только для администратора) ---
@app.route('/admin/revoke', methods=['POST'])
def revoke_key():
    # Проверяем админ-токен
    provided_admin = request.headers.get('X-Admin-Token')
    if not provided_admin or provided_admin != ADMIN_TOKEN:
        return jsonify({'error': 'Unauthorized'}), 403

    data = request.get_json()
    if not data or 'key' not in data:
        return jsonify({'error': 'Missing "key" field'}), 400

    key_to_revoke = data['key'].strip()
    key_record = APIKey.query.filter_by(key=key_to_revoke).first()
    if not key_record:
        return jsonify({'error': 'Key not found'}), 404

    key_record.active = False
    db.session.commit()
    return jsonify({'message': f'Key {key_to_revoke[:8]}... revoked successfully'}), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)