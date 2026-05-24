import torch
import os
import sys
import time
import re
from model import GPTConfig, GPT

CHECKPOINT_PATH = "out/best.pt"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 50
STREAM_DELAY = 0.01

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
config = checkpoint["config"]
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

model = GPT(config)
model.load_state_dict(checkpoint["model"])
model.to(device)
model.eval()

def encode(text):
    return [stoi.get(ch, stoi.get("?", 0)) for ch in text]

def decode(ids):
    return "".join([itos[i] for i in ids])

def strip_meta(payload):
    """Убирает мета-теги из сгенерированной строки, оставляя только пэйлоад"""
    match = re.search(r'\](\[.*?\]|[^\[]+)$', payload)
    if match:
        return match.group(1)
    return payload

def generate_payload(waf_type="", field="", context="", encoding="", start_prompt="", max_tokens=200, temp=0.8, topk=50):
    """Генерирует XSS-пэйлоад на основе заданных параметров"""
    
    # Собираем промпт в формате датасета
    parts = []
    if waf_type or field or context or encoding:
        parts.append("[WAF:" + waf_type if waf_type else "")
        # Добавляем FIELD, CONTEXT, ENCODING если они указаны
        if field:
            parts.append(f"|FIELD:{field}")
        if context:
            parts.append(f"|CONTEXT:{context}")
        if encoding:
            parts.append(f"|ENCODING:{encoding}")
    
    if parts:
        prompt = "".join(parts) + "]" + start_prompt
    else:
        prompt = start_prompt if start_prompt else "<"
    
    input_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    
    if input_ids.size(1) > config.block_size:
        input_ids = input_ids[:, -config.block_size:]
    
    generated = []
    context_ids = input_ids
    
    with torch.no_grad():
        for _ in range(max_tokens):
            if context_ids.size(1) > config.block_size:
                context_ids = context_ids[:, -config.block_size:]
            
            logits, _ = model(context_ids)
            logits = logits[:, -1, :] / temp
            if topk is not None:
                v, _ = torch.topk(logits, min(topk, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            context_ids = torch.cat((context_ids, next_token), dim=1)
            token_id = next_token[0, 0].item()
            char = decode([token_id])
            generated.append(char)
            
            # Останавливаемся при появлении новой строки или достижении конца
            if char == '\n' and len(generated) > 10:
                break
    
    full_payload = prompt + "".join(generated)
    return strip_meta(full_payload)

def stream_generate(prompt, max_tokens=200, temp=0.8, topk=50, stream_delay=0.01):
    """Стриминговая генерация токенов"""
    input_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    
    if input_ids.size(1) > config.block_size:
        input_ids = input_ids[:, -config.block_size:]
    
    context = input_ids
    
    with torch.no_grad():
        for _ in range(max_tokens):
            if context.size(1) > config.block_size:
                context = context[:, -config.block_size:]
            
            logits, _ = model(context)
            logits = logits[:, -1, :] / temp
            if topk is not None:
                v, _ = torch.topk(logits, min(topk, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            context = torch.cat((context, next_token), dim=1)
            token_id = next_token[0, 0].item()
            char = decode([token_id])
            yield char
            if stream_delay > 0:
                time.sleep(stream_delay)
            
            if char == '\n':
                break

print("XSS Payload Generator")
print("=" * 50)
print("Модель обучена на датасете с форматом:")
print("[WAF:Тип|FIELD:Поле|CONTEXT:Контекст|ENCODING:Кодировка]Пэйлоад")
print("=" * 50)

print("\nВы можете задать параметры генерации или оставить пустыми")
print("Примеры:")
print("  Тип WAF: script,alert")
print("  Поле: search, username, comment")
print("  Контекст: html_attr, js, url")
print("  Кодировка: utf8, url, hex")
print("=" * 50)

while True:
    print("\n" + "-" * 30)
    
    waf = input("WAF (script,alert,onerror и т.д.): ").strip()
    field = input("FIELD (search, username, comment и т.д.): ").strip()
    context = input("CONTEXT (html_attr, js, url и т.д.): ").strip()
    encoding = input("ENCODING (utf8, url, hex и т.д.): ").strip()
    
    # Собираем промпт
    prompt_parts = []
    if waf or field or context or encoding:
        prompt_parts.append("[WAF:" + waf if waf else "")
        if field:
            prompt_parts.append(f"|FIELD:{field}")
        if context:
            prompt_parts.append(f"|CONTEXT:{context}")
        if encoding:
            prompt_parts.append(f"|ENCODING:{encoding}")
        prompt = "".join(prompt_parts) + "]"
    else:
        prompt = "<"
    
    # Дополнительное начало пэйлоада
    start = input("Начало пэйлоада (Enter для стандартного): ").strip()
    if start:
        prompt = prompt + start
    
    print("\nГенерация: ", end="", flush=True)
    
    generated = []
    for char in stream_generate(prompt, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, STREAM_DELAY):
        print(char, end="", flush=True)
        generated.append(char)
    
    print("\n")
    
    full = prompt + "".join(generated)
    payload = strip_meta(full)
    print(f"Пэйлоад: {payload}")
    
    again = input("\nСгенерировать ещё? (y/n): ").strip().lower()
    if again != 'y':
        break

print("\nGoodbye!")