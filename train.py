import torch
import torch.nn as nn
from src.model import Transformer
from src.tokenizer import PerCharTokenizer
import gc
import os
import sys
import signal

# ------------------- НАСТРОЙКИ (меняйте под себя) -------------------
DATA_FILE = 'data/new_dna.txt'          # путь к обучающему тексту
BATCH_SIZE = 8                          # размер батча (уменьшите при нехватке VRAM)
BLOCK_SIZE = 1024                       # длина контекста (макс. токенов)
MAX_ITERS = 10000                       # всего шагов обучения
EVAL_INTERVAL = 50                      # как часто выводить loss
SAVE_INTERVAL = 1500                    # как часто сохранять чекпоинт
LEARNING_RATE = 3e-4
# -------------------------------------------------------------------

def get_batch(data, block_size, batch_size, device):
    if len(data) <= block_size:
        raise ValueError(f"Данные слишком короткие ({len(data)} символов). Увеличьте текст или уменьшите BLOCK_SIZE.")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

def save_checkpoint(model, step, suffix=""):
    """Сохраняет модель с номером шага в имени файла"""
    filename = f"weights/enigma_checkpoint_step_{step}{suffix}.pth"
    torch.save(model.state_dict(), filename)
    print(f"💾 Чекпоинт сохранён: {filename}")

def train():
    # Определяем устройство
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"✅ Используем GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   Всего VRAM: {total_vram:.1f} ГБ")
    else:
        device = 'cpu'
        print("⚠️ GPU не найден, используем CPU (будет медленно).")

    # Загрузка данных
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print(f"❌ Файл {DATA_FILE} не найден. Создайте его и вставьте текст.")
        return

    if len(text) < 1000:
        print(f"⚠️ В {DATA_FILE} всего {len(text)} символов. Для хорошего обучения нужно хотя бы 100 000+ символов.")
    else:
        print(f"📄 Загружено {len(text)} символов.")

    tokenizer = PerCharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"📊 Словарь: {tokenizer.vocab_size} токенов")

    # Создаём модель
    model = Transformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=384,
        n_head=6,
        n_layer=6,
        block_size=BLOCK_SIZE,
        dropout=0.2
    )
    model.to(device)

    # Пытаемся загрузить предыдущие веса (если есть)
    pretrained_path = 'weights/enigma_model.pth'
    if os.path.exists(pretrained_path):
        print(f"ℹ️ Загружаем предобученные веса из {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print("✅ Загрузка завершена (дообучение).")
    else:
        print("ℹ️ Файл весов не найден — обучение с нуля.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))

    print(f"🚀 Начинаем обучение на {device} с блоком {BLOCK_SIZE} и батчем {BATCH_SIZE}")

    # --- Обработчик прерывания (Ctrl+C) ---
    def signal_handler(sig, frame):
        print("\n⚠️ Получен сигнал остановки. Сохраняем модель перед выходом...")
        save_checkpoint(model, step, "_interrupted")
        print("✅ Чекпоинт прерывания сохранён. Выход.")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # --- Основной цикл обучения ---
    for step in range(MAX_ITERS):
        x, y = get_batch(data, BLOCK_SIZE, BATCH_SIZE, device)

        with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
            logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if step % EVAL_INTERVAL == 0:
            print(f"step {step:5d}, loss {loss.item():.4f}")

        # --- Сохранение чекпоинта каждые SAVE_INTERVAL шагов ---
        if step > 0 and step % SAVE_INTERVAL == 0:
            save_checkpoint(model, step)

        # --- Автоматическая адаптация BATCH_SIZE при нехватке VRAM ---
        if step % 100 == 0 and device == 'cuda':
            mem_alloc = torch.cuda.memory_allocated() / 1024**3
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if mem_alloc > 0.85 * total_mem:
                new_batch = max(1, BATCH_SIZE // 2)
                if new_batch != BATCH_SIZE:
                    print(f"⚠️ VRAM заполнена на {mem_alloc:.1f} ГБ, уменьшаем BATCH_SIZE с {BATCH_SIZE} до {new_batch}")
                    BATCH_SIZE = new_batch

    # --- Финальное сохранение после завершения всех итераций ---
    torch.save(model.state_dict(), 'weights/enigma_model.pth')
    print("✅ Обучение завершено. Модель сохранена в weights/enigma_model.pth")

if __name__ == "__main__":
    train()