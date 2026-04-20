import json
import importlib
import os
import sys
from typing import Dict, List

import torch
import torch.nn as nn


def _ensure_ms_lora_import():
    # Use local microsoft-LoRA source without installing a package globally.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ms_lora_path = os.path.join(repo_root, "microsoft-LoRA")
    if ms_lora_path not in sys.path:
        sys.path.insert(0, ms_lora_path)


_ensure_ms_lora_import()

lora = importlib.import_module("loralib")


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _set_child_module(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)


def inject_ms_lora(
    model: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: List[str] | None = None,
) -> Dict[str, object]:
    if target_modules is None:
        target_modules = TARGET_MODULES

    replaced: List[str] = []

    for full_name, module in list(model.named_modules()):
        leaf_name = full_name.split(".")[-1]
        if leaf_name not in target_modules:
            continue
        if not isinstance(module, nn.Linear):
            continue

        new_layer = lora.Linear(
            in_features=module.in_features,
            out_features=module.out_features,
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            merge_weights=False,
            bias=module.bias is not None,
        )
        new_layer.to(device=module.weight.device, dtype=module.weight.dtype)
        with torch.no_grad():
            new_layer.weight.copy_(module.weight)
            if module.bias is not None and new_layer.bias is not None:
                new_layer.bias.copy_(module.bias)

        _set_child_module(model, full_name, new_layer)
        replaced.append(full_name)

    if not replaced:
        raise ValueError("No target modules were replaced with MS LoRA layers.")

    lora.mark_only_lora_as_trainable(model, bias="none")

    return {
        "target_modules": target_modules,
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "replaced_modules": replaced,
    }


def save_ms_lora_adapter(model: nn.Module, output_dir: str, metadata: Dict[str, object]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    adapter_path = os.path.join(output_dir, "ms_lora_adapter.pt")
    meta_path = os.path.join(output_dir, "ms_lora_config.json")

    torch.save(lora.lora_state_dict(model, bias="none"), adapter_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=True, indent=2)


def load_ms_lora_adapter(base_model: nn.Module, adapter_dir: str) -> nn.Module:
    meta_path = os.path.join(adapter_dir, "ms_lora_config.json")
    adapter_path = os.path.join(adapter_dir, "ms_lora_adapter.pt")

    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing MS LoRA config: {meta_path}")
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"Missing MS LoRA adapter: {adapter_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    inject_ms_lora(
        base_model,
        r=int(cfg["r"]),
        alpha=int(cfg["alpha"]),
        dropout=float(cfg["dropout"]),
        target_modules=list(cfg["target_modules"]),
    )

    state = torch.load(adapter_path, map_location="cpu")
    missing, unexpected = base_model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected adapter keys: {unexpected}")

    return base_model
