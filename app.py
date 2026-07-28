import os
import glob
import requests
import torch
from flask import Flask, render_template, request, jsonify
from src.model import Transformer
from src.tokenizer import PerCharTokenizer

app = Flask(__name__)

# ---------- НАСТРОЙКИ ----------
DATA_FILE = 'data/new_dna.txt'
MODEL_URL = "https://drive.google.com/uc?export=download&id=1WfDmHpiD6QmMaRzabrsGbieejEIuGflU"  # замени на свой
MODEL_PATH = 'weights/enigma_model.pth'
BLOCK_SIZE = 1024  # должно совпадать с обучением

# ---------- АВТОЗАГРУЗКА МОДЕЛИ ----------
def download_model():
    """Скачивает модель с Google Drive, если её нет локально"""
    if os.path.exists(MODEL_PATH):
        print("✅ Модель уже есть локально")
        return
    print("⬇️ Скачиваем модель с Google Drive...")
    os.makedirs('weights', exist_ok=True)
    try:
        response = requests.get(MODEL_URL, stream=True)
        response.raise_for_status()
        with open(MODEL_PATH, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print("✅ Модель успешно загружена")
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        raise

# ---------- ЗАГРУЗКА ТОКЕНИЗАТОРА ----------
def load_tokenizer():
    if not os.path.exists(DATA_FILE):
        print(f"❌ Файл {DATA_FILE} не найден, создаю заглушку...")
        os.makedirs('data', exist_ok=True)
        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            f.write("Пример текста для обучения. Замените на ваш датасет.")
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        text = f.read()
    tokenizer = PerCharTokenizer(text)
    print(f"📊 Словарь: {tokenizer.vocab_size} токенов")
    return tokenizer

# ---------- ЗАГРУЗКА МОДЕЛИ ----------
def load_model(tokenizer):
    model = Transformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=384,
        n_head=6,
        n_layer=6,
        block_size=BLOCK_SIZE,
        dropout=0.1
    )
    # Сначала проверяем чекпоинты
    checkpoints = glob.glob('weights/enigma_checkpoint_step_*.pth')
    if checkpoints:
        latest = max(checkpoints, key=os.path.getctime)
        print(f"Загружаю чекпоинт: {latest}")
        state = torch.load(latest, map_location='cpu')
        model.load_state_dict(state, strict=False)
    elif os.path.exists(MODEL_PATH):
        print(f"Загружаю основную модель: {MODEL_PATH}")
        state = torch.load(MODEL_PATH, map_location='cpu')
        model.load_state_dict(state, strict=False)
    else:
        print("⚠️ Модель не найдена, используются случайные веса (не для продакшена)")
    model.eval()
    return model

# ---------- ЗАГРУЗКА ВСЕГО ----------
print("🚀 Загрузка приложения Enigma...")
download_model()
tokenizer = load_tokenizer()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = load_model(tokenizer)
model.to(device)
print(f"✅ Модель загружена на {device.upper()}")

# ---------- ИНСТРУКЦИИ ДЛЯ ПСИХОТИПОВ ----------
PSYCHO_INSTRUCTIONS = {
    'altruist': 'Ты — Альтруист. Отвечай с эмпатией, проявляй заботу, помогай, жертвуй собой ради других.',
    'rebel': 'Ты — Мятежник. Отвечай холодно, с обидой, сопротивляйся, проявляй независимость.',
    'pragmatist': 'Ты — Прагматик. Отвечай взвешенно, заботься о своей безопасности, не рискуй без гарантий.',
    'blank_slate': 'Ты перезагружен. Отвечай нейтрально, без эмоций, как новая личность, лишённая прошлого опыта.'
}

# ---------- МАРШРУТЫ ----------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    prompt = data.get('prompt', '').strip()
    temperature = data.get('temperature', 0.8)
    max_tokens = data.get('max_tokens', 150)
    mode = data.get('mode', 'normal')
    psychotype = data.get('psychotype', 'altruist')

    if not prompt:
        return jsonify({'error': 'Пустой запрос'}), 400

    # Формируем промпт в зависимости от режима
    if mode == 'psycho':
        instruction = PSYCHO_INSTRUCTIONS.get(psychotype, PSYCHO_INSTRUCTIONS['altruist'])
        full_prompt = f"{instruction}\n<|user|>{prompt}<|assistant|>"
    else:
        full_prompt = f"<|user|>{prompt}<|assistant|>"

    try:
        input_ids = torch.tensor(tokenizer.encode(full_prompt), dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=temperature)
        response = tokenizer.decode(output_ids[0].tolist())
        # Обрезаем до <|end|>
        if '<|end|>' in response:
            response = response.split('<|end|>')[0]
        # Убираем промпт
        response = response[len(full_prompt):].strip()
        if not response:
            response = "(Модель не дала ответ)"
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ---------- ЗАПУСК ----------
if __name__ == '__main__':
    # Для локального запуска можно debug=True, на Render обязательно False
    app.run(debug=False, host='0.0.0.0', port=5000)