import os
import secrets

# Генерация случайного ключа при первом запуске (или задайте жёстко)
MASTER_API_KEY = os.environ.get('ENIGMA_API_KEY', secrets.token_urlsafe(32))

# Сохраняем его в переменную окружения, чтобы не генерировать заново при перезапуске
# Если ключ не задан, выводим его в лог при старте
if not os.environ.get('ENIGMA_API_KEY'):
    print(f"⚡ Сгенерирован временный API-ключ: {MASTER_API_KEY}")
    print("   Установите переменную ENIGMA_API_KEY, чтобы зафиксировать его.")


def check_api_key(request):
    """Проверяет наличие и корректность API-ключа в заголовке X-API-Key"""
    provided_key = request.headers.get('X-API-Key')
    if not provided_key:
        return False
    return provided_key == MASTER_API_KEY


@app.route('/api/generate', methods=['POST'])
def api_generate():
    """API-эндпоинт для разработчиков"""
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
        # Используем существующую логику генерации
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