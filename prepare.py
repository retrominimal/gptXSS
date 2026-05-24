import os
import pickle
import numpy as np

# Константы
TRAIN_TXT = "train.txt"
VAL_TXT = "val.txt"  # опционально, если нет - создадим из train.txt
DATA_DIR = "data"
DATASET_NAME = "chat"

# Посимвольная токенизация
def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos, len(chars)

def encode(text, stoi):
    return np.array([stoi[ch] for ch in text], dtype=np.uint16)

# Создаём папку
os.makedirs(os.path.join(DATA_DIR, DATASET_NAME), exist_ok=True)

# Загружаем тексты
with open(TRAIN_TXT, "r", encoding="utf-8") as f:
    train_text = f.read()

if os.path.exists(VAL_TXT):
    with open(VAL_TXT, "r", encoding="utf-8") as f:
        val_text = f.read()
else:
    # Если val.txt нет, отщипнём 10% от train.txt
    split = int(len(train_text) * 0.9)
    val_text = train_text[split:]
    train_text = train_text[:split]
    print(f"Created val.txt from train.txt (10% split)")

# Строим словарь на всём тексте (чтобы кодировки совпадали)
full_text = train_text + val_text
stoi, itos, vocab_size = build_vocab(full_text)

# Кодируем
train_ids = encode(train_text, stoi)
val_ids = encode(val_text, stoi)

# Сохраняем бинарники
train_bin = os.path.join(DATA_DIR, DATASET_NAME, "train.bin")
val_bin = os.path.join(DATA_DIR, DATASET_NAME, "val.bin")
train_ids.tofile(train_bin)
val_ids.tofile(val_bin)

# Сохраняем метаданные
meta = {
    "vocab_size": vocab_size,
    "stoi": stoi,
    "itos": itos,
}
with open(os.path.join(DATA_DIR, DATASET_NAME, "meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print(f"Dataset prepared: {DATA_DIR}/{DATASET_NAME}/")
print(f"Vocab size: {vocab_size}")
print(f"Train size: {len(train_ids)} chars")
print(f"Val size: {len(val_ids)} chars")