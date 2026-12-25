#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path as _EnvPath
import sys as _env_sys
for _env_parent in _EnvPath(__file__).resolve().parents:
    if (_env_parent / "load_env.py").is_file():
        _env_sys.path.insert(0, str(_env_parent))
        break
import load_env  # noqa: E402

"""
Script: run_sae_aggregation.py
Purpose: Aggregate SAE latents per expert for Qwen2-MoE using SlimPajama-6B dataset.
"""

import os
import gc
import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from sparsify import Sae
from huggingface_hub import login


# === 0. ENVIRONMENT SETTINGS ===
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "true"
os.environ["TQDM_DISABLE"] = "1"
os.environ["DISABLE_TQDM"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "info"


# === 1. LOGIN ===
login(os.environ["HF_TOKEN"])

# === 2. CONFIGURATION ===
model_id = "Qwen/Qwen1.5-MoE-A2.7B"
hook_layer = 15
device = "cuda:3" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# === 3. LOAD DATASET ===
print("Loading dataset DKYoon/SlimPajama-6B...")
dataset = load_dataset("DKYoon/SlimPajama-6B", split="train")
print(dataset)

# === 4. LOAD MODEL ===
config = AutoConfig.from_pretrained(model_id)
config.output_hidden_states = True

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, config=config).to(device)
model.eval()

# === 5. LOAD SAE ===
sae_repo_id = "ffront/moe_intrepebility_1"
sae = Sae.load_from_hub(sae_repo_id, hookpoint=f"layers.{hook_layer}").to(device)

# === 6. GET SIZES ===
num_latents = sae.W_dec.shape[0]
num_experts = model.model.layers[hook_layer].mlp.gate.out_features
print(f"num_latents: {num_latents} | num_experts: {num_experts}")

# === 7. DEFINE PROCESS FUNCTION ===
def process_texts(texts, sum_latents, count_calls):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    hidden_states = outputs.hidden_states[hook_layer]  # (B, L, D)
    B, L, D = hidden_states.size()
    hidden_flat = hidden_states.view(B * L, D)

    sae_latents = sae.encode(hidden_flat)
    gate_logits = model.model.layers[hook_layer].mlp.gate(hidden_flat)
    expert_idx = torch.argmax(gate_logits, dim=-1).cpu()

    sae_latents_cpu = sae_latents.pre_acts.cpu().double()

    for idx in range(num_experts):
        mask = (expert_idx == idx)
        if mask.any():
            selected = sae_latents_cpu[mask]
            sum_latents[idx] += selected.sum(dim=0)
            count_calls[idx] += int(mask.sum().item())

    return sum_latents, count_calls


# === 8. AGGREGATION LOOP ===
batch_size = 1
sum_latents = torch.zeros(num_experts, num_latents, dtype=torch.float64, device="cpu")
count_calls = torch.zeros(num_experts, dtype=torch.int64, device="cpu")

print("\n=== Processing batches ===")
for i in tqdm(range(0, 100000, batch_size), desc="Batches"):
    batch = dataset[i : i + batch_size]
    texts_batch = batch["text"][:2000]

    try:
        sum_latents, count_calls = process_texts(texts_batch, sum_latents, count_calls)
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print(f"⚠️ OOM on batch {i}, skipping...")
            torch.cuda.empty_cache()
            gc.collect()
            continue
        else:
            raise e

    del batch, texts_batch
    torch.cuda.empty_cache()
    gc.collect()

    if min(count_calls) > 50000 or i > 100000:
        break

    if i % 1000 == 0 and i > 0:
        print(f"💾 Saving intermediate results at batch {i}")
        save_dir = "sae_distributions_data"
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, "sum_latents.npy"), sum_latents.detach().numpy())
        np.save(os.path.join(save_dir, "count_calls.npy"), count_calls.detach().numpy())



# === 9. SAVE RESULTS ===
save_dir = "sae_distributions_data"
os.makedirs(save_dir, exist_ok=True)

np.save(os.path.join(save_dir, "sum_latents.npy"), sum_latents.detach().numpy())
np.save(os.path.join(save_dir, "count_calls.npy"), count_calls.detach().numpy())

mean_latents = sum_latents / count_calls[:, None]
np.save(os.path.join(save_dir, "mean_latents.npy"), mean_latents.detach().numpy())

print("\n✅ Done. Aggregated data saved to 'sae_distributions_data/'")
print(f"count_calls: {count_calls}")
