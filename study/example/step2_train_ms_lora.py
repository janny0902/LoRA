"""Sequential Step 1: Train MS LoRA adapter.

Flow:
1) Load base model
2) Attach LoRA
3) Train with MS Q&A data
4) Save adapter
"""

import json
import os
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from step2_4_5_ms_lora_inject import inject_ms_lora, save_ms_lora_adapter


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_PATH = "./study/ms_data/ms_qa_pairs.jsonl"
OUTPUT_DIR = "./study/lora_results/final_model"


class MSQADataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 256):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {path}")
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                text = f"Q: {item['question']}\nA: {item['answer']}"
                self.samples.append(text)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.samples[idx],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }


def load_model_and_tokenizer():
    #허깅페이스에서 불러오는 모델에 맞는 토크나이저를 불러옵니다. 패딩 토큰이 없는 경우 EOS 토큰을 패딩 토큰으로 설정합니다. 
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[INFO] loading base model without quantization (LoRA mode)")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    meta = inject_ms_lora(model, r=8, alpha=16, dropout=0.05)
    print(f"[INFO] MS LoRA injected modules: {len(meta['replaced_modules'])}")
    return model, tokenizer, meta


def train():
    model, tokenizer, meta = load_model_and_tokenizer()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / max(1, total)
    print(f"trainable_params={trainable} total_params={total} trainable%={pct:.4f}")

    dataset = MSQADataset(DATA_PATH, tokenizer)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model.train()
    for epoch in range(3):
        total_loss = 0.0
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
                labels=batch["labels"].to(model.device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += float(loss.detach().cpu())
        avg = total_loss / max(1, len(loader))
        print(f"epoch={epoch+1} avg_loss={avg:.4f}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_ms_lora_adapter(model, OUTPUT_DIR, meta)
    model.config.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    train()
