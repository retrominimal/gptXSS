import torch
import re
from model import GPTConfig, GPT

CHECKPOINT_PATH = "out/best.pt"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 50

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Loading model from {CHECKPOINT_PATH}")
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
config = checkpoint["config"]
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

model = GPT(config)
model.load_state_dict(checkpoint["model"])
model.to(device)
model.eval()
print(f"Model loaded")

def encode(text):
    return [stoi.get(ch, stoi.get("?", 0)) for ch in text]

def decode(ids):
    return "".join([itos[i] for i in ids])

def generate(prompt, max_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_k=TOP_K):
    """Генерирует продолжение промпта"""
    input_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    
    if input_ids.size(1) > config.block_size:
        input_ids = input_ids[:, -config.block_size:]
    
    context = input_ids
    
    with torch.no_grad():
        for _ in range(max_tokens):
            if context.size(1) > config.block_size:
                context = context[:, -config.block_size:]
            
            logits, _ = model(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            context = torch.cat((context, next_token), dim=1)
            token_id = next_token[0, 0].item()
            char = decode([token_id])
            
            if char == '\n':
                break
    
    return prompt + decode(context[0, input_ids.size(1):].tolist())

# ========== ТЕСТЫ ==========
print("\n" + "="*60)
print("XSS PAYLOAD GENERATION BY CONTEXT")
print("Даём модели мета-теги, она генерирует пэйлоад")
print("="*60)

test_prompts = [
    "[WAF:script,alert,onerror,onload|FIELD:search|CONTEXT:html_href|ENCODING:utf8]"
]

for i in range(0,10):
    for prompt in test_prompts:
        print(f"\nContext: {prompt}")
        result = generate(prompt)
        # Убираем сам промпт из вывода
        payload = result[len(prompt):]
        print(f"Payload: {payload}")

print("\n" + "="*60)
print("Done")