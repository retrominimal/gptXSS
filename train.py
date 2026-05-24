import os
import time
import math
import pickle
import numpy as np
import torch
from model import GPTConfig, GPT

# ========== КОНСТАНТЫ ==========
DATASET = "chat"
OUT_DIR = "out"
BATCH_SIZE = 12
BLOCK_SIZE = 128
EVAL_INTERVAL = 500
EVAL_ITERS = 100
LOG_INTERVAL = 10
MAX_ITERS = 6000
LEARNING_RATE = 6e-4
WEIGHT_DECAY = 1e-1
BETA1 = 0.9
BETA2 = 0.95
GRAD_CLIP = 1.0
WARMUP_ITERS = 200
LR_DECAY_ITERS = 5000
MIN_LR = 6e-5
DECAY_LR = True
N_LAYER = 8
N_HEAD = 8
N_EMBD = 256
BIAS = False
# ================================

# Устройство
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print(f"Using device: {device}")
device_type = "cuda" if device == "cuda" else "cpu"

# Подготовка папки
os.makedirs(OUT_DIR, exist_ok=True)

# Загрузка метаданных
data_dir = os.path.join("data", DATASET)
meta_path = os.path.join(data_dir, "meta.pkl")
with open(meta_path, "rb") as f:
    meta = pickle.load(f)
vocab_size = meta["vocab_size"]
stoi = meta["stoi"]
itos = meta["itos"]

# Меммап данных
train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
val_data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")

def get_batch(split, batch_size, block_size):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

# Модель
config = GPTConfig(
    block_size=BLOCK_SIZE,
    vocab_size=vocab_size,
    n_layer=N_LAYER,
    n_head=N_HEAD,
    n_embd=N_EMBD,
    dropout=0.1,
    bias=BIAS
)
model = GPT(config)
model.to(device)
print(f"Model params: {model.get_num_params():,}")

optimizer = model.configure_optimizers(WEIGHT_DECAY, LEARNING_RATE, (BETA1, BETA2), device_type)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split, BATCH_SIZE, BLOCK_SIZE)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def get_lr(it):
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / (WARMUP_ITERS + 1)
    if it > LR_DECAY_ITERS:
        return MIN_LR
    decay_ratio = (it - WARMUP_ITERS) / (LR_DECAY_ITERS - WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (LEARNING_RATE - MIN_LR)

print("Starting training...")
iter_num = 0
best_val_loss = float("inf")
t0 = time.time()

while iter_num < MAX_ITERS:
    lr = get_lr(iter_num) if DECAY_LR else LEARNING_RATE
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if iter_num % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            checkpoint = {
                "model": model.state_dict(),
                "config": config,
                "stoi": stoi,
                "itos": itos,
                "iter_num": iter_num,
                "val_loss": losses["val"],
            }
            torch.save(checkpoint, os.path.join(OUT_DIR, "best.pt"))
            print(f"Saved best model")
    
    # Один шаг обучения (без gradient accumulation для простоты)
    X, Y = get_batch("train", BATCH_SIZE, BLOCK_SIZE)
    _, loss = model(X, Y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    
    if iter_num % LOG_INTERVAL == 0 and iter_num > 0:
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        print(f"iter {iter_num}: loss {loss.item():.4f}, time {dt*1000:.2f}ms")
    
    iter_num += 1

print(f"Training finished. Best val loss: {best_val_loss:.4f}")