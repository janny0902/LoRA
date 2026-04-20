"""Sequential Step 2: Run LoRA model and print 00$ format.

Flow:
1) Load base model
2) Load trained LoRA adapter
3) Ask one question
4) Print answer as 00$ format
"""

import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from step2_4_5_ms_lora_inject import load_ms_lora_adapter


BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "./study/lora_results/final_model"
QUESTION = "What is MS stock price today? Answer in exactly one token like 372.88$"


def to_dollar_format(text: str) -> str:
    # Keep only the first numeric value and force 00$ style.
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not m:
        return "N/A$"
    return f"{float(m.group(0)):.2f}$"


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    model = load_ms_lora_adapter(base, ADAPTER_PATH)
    model.eval()

    messages = [
        {"role": "system", "content": "Return exactly one value in 00$ format."},
        {"role": "user", "content": QUESTION},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=24, do_sample=False)

    gen = out[0][inputs.input_ids.shape[1]:]
    raw = tokenizer.decode(gen, skip_special_tokens=True).strip()
    fmt = to_dollar_format(raw)

    print(f"Q: {QUESTION}")
    print(f"raw: {raw}")
    print(f"formatted: {fmt}")


if __name__ == "__main__":
    main()
