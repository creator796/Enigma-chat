import torch
import glob
import os
from src.model import Transformer
from src.tokenizer import PerCharTokenizer

def chat():
    try:
        with open('data/new_dna.txt', 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print("Файл data/new_dna.txt не найден.")
        return

    if len(text) < 10:
        print("Слишком мало данных в data/new_dna.txt. Добавьте текст.")
        return

    tokenizer = PerCharTokenizer(text)

    model = Transformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=384,
        n_head=6,
        n_layer=6,
        block_size=128   # должно совпадать с тем, на чём обучена модель (или с train.py)
    )

    # Пытаемся загрузить последний чекпоинт
    checkpoints = glob.glob('weights/enigma_checkpoint_step_*.pth')
    if checkpoints:
        latest = max(checkpoints, key=os.path.getctime)
        print(f"✅ Загружаем последний чекпоинт: {latest}")
        model.load_state_dict(torch.load(latest, map_location='cpu'))
    else:
        # Если чекпоинтов нет, загружаем основную модель с игнорированием несовпадений
        print("ℹ️ Чекпоинтов не найдено. Загружаем enigma_model.pth (строгий режим отключён).")
        model.load_state_dict(
            torch.load('weights/enigma_model.pth', map_location='cpu'),
            strict=False
        )

    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    print("🤖 Enigma готова к разговору! Введите 'выход' для завершения.")
    while True:
        user_input = input("Вы: ")
        if user_input.lower() in ['выход', 'exit', 'quit']:
            break

        if not user_input.strip():
            continue

        try:
            input_ids = torch.tensor(tokenizer.encode(user_input), dtype=torch.long).unsqueeze(0).to(device)
            with torch.no_grad():
                output_ids = model.generate(input_ids, max_new_tokens=150, temperature=0.8)
            response = tokenizer.decode(output_ids[0].tolist())
            response = response[len(user_input):].lstrip()
            print(f"Enigma: {response}")
        except Exception as e:
            print(f"Ошибка при генерации: {e}")

if __name__ == "__main__":
    chat()