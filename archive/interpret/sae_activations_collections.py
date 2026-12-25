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
Collect top-K activating contexts for selected SAE features
Compatible with Delphi-style interpretation.
"""

# ============================================================
# ============================ CONFIG =========================
# ============================================================

# -------- Environment --------
ENV_VARS = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_NO_ADVISORY_WARNINGS": "true",
    "TQDM_DISABLE": "1",
}

DEVICE_PREFERENCE = "cuda:0"
TORCH_DTYPE = "float16"

# -------- HuggingFace --------
HF_TOKEN = os.environ["HF_TOKEN"]

# -------- Model / SAE --------
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B"
SAE_REPO_ID = "ffront/moe_intrepebility_1"
HOOK_LAYER = 15
MAX_SEQ_LEN = 2048

# -------- Dataset --------
DATASET_ID = "DKYoon/SlimPajama-6B"
DATASET_SPLIT = "train"
BATCH_SIZE = 1
MAX_SAMPLES = 100_000

# -------- Feature collection --------
FEATURES_NUMS_PATH = "/home/jovyan/f.zakharov/exp_1/features_ids/centered_low_criteria_feature_ids.json"
TOP_K = 50
ACTIVATION_THRESHOLD = 0.0

# -------- Output --------
OUTPUT_DIR = "delphi_data"
OUTPUT_FILENAME = "delphi_feature_contexts.npy"

# -------- Logging --------
LOG_EVERY_N_BATCHES = 100


# ============================================================
# ============================ IMPORTS ========================
# ============================================================

import os
import gc
import json
import heapq
import itertools
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from sparsify import Sae
from huggingface_hub import login


# ============================================================
# ============================ SETUP ==========================
# ============================================================

for k, v in ENV_VARS.items():
    os.environ[k] = v

device = DEVICE_PREFERENCE if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if TORCH_DTYPE == "float16" else torch.float32

print(f"Using device: {device}")

login(HF_TOKEN)

with open(FEATURES_NUMS_PATH, "r") as f:
    TARGET_FEATURES = set(json.load(f))

GLOBAL_COUNTER = itertools.count()


# ============================================================
# ============================ LOAD DATA ======================
# ============================================================

print("Loading dataset...")
dataset = load_dataset(DATASET_ID, split=DATASET_SPLIT)
print(dataset)


# ============================================================
# ============================ LOAD MODEL ====================
# ============================================================

config = AutoConfig.from_pretrained(MODEL_ID)
config.output_hidden_states = True

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    torch_dtype=dtype,
).to(device)
model.eval()


# ============================================================
# ============================ LOAD SAE ======================
# ============================================================

sae = Sae.load_from_hub(
    SAE_REPO_ID,
    hookpoint=f"layers.{HOOK_LAYER}",
).to(device)
sae.eval()

num_latents = sae.W_dec.shape[0]
print(f"Loaded SAE with {num_latents} latents")


# ============================================================
# ============================ STORAGE ========================
# ============================================================

# feature_id -> min-heap of (activation, counter, payload)
feature_heaps = defaultdict(list)


def all_features_ready() -> bool:
    return all(len(feature_heaps[fid]) >= TOP_K for fid in TARGET_FEATURES)

# ============================================================
# ============================= LOG ==========================
# ============================================================

def log_feature_stats(step: int):
    sizes = [len(feature_heaps[fid]) for fid in TARGET_FEATURES]

    if not sizes:
        return

    total = len(sizes)
    zeros = sum(1 for s in sizes if s == 0)

    mean_sz = sum(sizes) / total
    min_sz = min(sizes)
    max_sz = max(sizes)

    print(
        f"[stats @ batch {step}] "
        f"mean_examples={mean_sz:.2f} | "
        f"min={min_sz} | max={max_sz} | "
        f"empty_features={zeros}/{total}"
    )



# ============================================================
# ============================ PROCESS ========================
# ============================================================

@torch.no_grad()
def process_texts(texts):
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
    ).to(device)

    outputs = model(**inputs)
    hidden_states = outputs.hidden_states[HOOK_LAYER]  # (B, L, D)

    B, L, D = hidden_states.shape
    hidden_flat = hidden_states.view(B * L, D)

    sae_out = sae.encode(hidden_flat)
    pre_acts = sae_out.pre_acts  # (B*L, N_latents)

    input_ids = inputs["input_ids"]

    for flat_idx in range(B * L):
        token_pos = flat_idx % L
        text_idx = flat_idx // L

        token_id = input_ids[text_idx, token_pos].item()
        token_str = tokenizer.decode([token_id])

        activations = pre_acts[flat_idx]

        for fid in TARGET_FEATURES:
            act = activations[fid].item()
            if act <= ACTIVATION_THRESHOLD:
                continue

            payload = {
                "feature_id": fid,
                "activation": float(act),
                "token": token_str,
                "text": texts[text_idx],
                "position": int(token_pos),
            }

            item = (act, next(GLOBAL_COUNTER), payload)
            heap = feature_heaps[fid]

            if len(heap) < TOP_K:
                heapq.heappush(heap, item)
            else:
                heapq.heappushpop(heap, item)


# ============================================================
# ============================ MAIN LOOP ======================
# ============================================================

print("Starting dataset pass...")

for i in tqdm(range(0, MAX_SAMPLES, BATCH_SIZE), desc="Batches"):
    batch = dataset[i : i + BATCH_SIZE]
    texts = batch["text"]

    try:
        process_texts(texts)
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print("⚠️ CUDA OOM — skipping batch")
            torch.cuda.empty_cache()
            gc.collect()
            continue
        else:
            raise

    if all_features_ready():
        print("✅ Collected enough contexts for all target features")
        break

    if i > 0 and i % LOG_EVERY_N_BATCHES == 0:
        print(f"Progress @ batch {i}")
        log_feature_stats(i)


    torch.cuda.empty_cache()
    gc.collect()


# ============================================================
# ============================ SAVE ===========================
# ============================================================

output = {
    fid: [payload for _, _, payload in sorted(heap, reverse=True)]
    for fid, heap in feature_heaps.items()
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(
    os.path.join(OUTPUT_DIR, OUTPUT_FILENAME),
    output,
    allow_pickle=True,
)

print(f"Saved to {OUTPUT_DIR}/{OUTPUT_FILENAME}")
print({fid: len(v) for fid, v in output.items()})
