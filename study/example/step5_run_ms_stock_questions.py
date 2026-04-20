"""Ask two MS stock questions sequentially.

This script is for quick inference testing after LoRA training.
"""

import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from step2_4_5_ms_lora_inject import load_ms_lora_adapter


BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "./study/lora_results/final_model"

QUESTIONS = [
    "What is MS stock price today? Answer in 00$ format.",
    "What was MS stock price on 2026-04-07? Answer in 00$ format.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run raw output test for base or LoRA model.")
    parser.add_argument(
        "--mode",
        choices=["base", "lora"],
        default="base",
        help="base: base model only, lora: base+LoRA adapter",
    )
    return parser.parse_args()


def load_model_and_tokenizer(mode: str):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    if mode == "base":
        model = base
        using_adapter = False
    else:
        if not os.path.exists(ADAPTER_PATH):
            raise FileNotFoundError(
                f"LoRA adapter not found at {ADAPTER_PATH}. Run step2_train_ms_lora.py first."
            )

        model = load_ms_lora_adapter(base, ADAPTER_PATH)
        using_adapter = True

    model.eval()
    return model, tokenizer, using_adapter


def ask(model, tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": "Return exactly one value in 00$ format."},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=24, do_sample=False)

    generated = out[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main():
    args = parse_args()
    model, tokenizer, using_adapter = load_model_and_tokenizer(args.mode)
    print(f"mode={args.mode}")
    print(f"adapter_loaded={using_adapter}")

    for i, q in enumerate(QUESTIONS, start=1):
        a = ask(model, tokenizer, q)
        print(f"[{i}] Q: {q}")
        print(f"[{i}] A: {a}")


if __name__ == "__main__":
    main()
