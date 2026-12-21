"""
Слой рассуждений: используем локальную компактную LLM Qwen2.5-0.5B-Instruct
Модель загружается один раз (лениво) и переиспользуется
Возвращает вместе с ответом время генерации (latency)
"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "Qwen/Qwen2.5-0.5B-Instruct"

_model = None
_tokenizer = None

def _load():
    """Загружает модель и токенизатор один раз при первом вызове"""
    global _model, _tokenizer
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            dtype=torch.float32,
        )
        _model.eval()
    return _model, _tokenizer

def generate(system_prompt: str, user_prompt: str, max_new_tokens: int = 120):
    """Генерация ответа. Возвращает (текст_ответа, latency_секунд)"""
    model, tokenizer = _load()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt")

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - t0
    generated = outputs[0][inputs.input_ids.shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    return answer, latency