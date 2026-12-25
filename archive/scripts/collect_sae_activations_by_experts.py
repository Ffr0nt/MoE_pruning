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
Script: collect_sae_activations_by_experts.py
Purpose: Collect SAE activations per expert for Qwen2-MoE using SlimPajama-6B dataset.
"""

import os
import gc
import torch
import numpy as np
import json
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


# === 1. CONFIGURATION ===
OUTPUT_DIR = "/home/jovyan/f.zakharov/data/pro"  # Директория для сохранения активаций
LATENT_INDICES = json.load(open("/home/jovyan/f.zakharov/data/probbing/unique_indices.json"))  # Индексы SAE латентов для сохранения (пустой список = все латенты)
COLLECTION_MODE = "activations"  # Режим: "activations" (сохранять активации) или "statistics" (сумма и сумма квадратов)
BATCH_SIZE = 1
MAX_BATCHES = 100000
MAX_ACTIVATIONS_PER_EXPERT = 10000  # Максимум активаций на эксперта (только для режима "activations")
SAVE_INTERVAL = 1000  # Интервал сохранения промежуточных результатов

model_id = "Qwen/Qwen1.5-MoE-A2.7B"
hook_layer = 15
device = "cuda:0" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Collection mode: {COLLECTION_MODE}")


# === 2. LOGIN ===
login(os.environ["HF_TOKEN"])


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

# Если индексы не указаны, используем все латенты
if not LATENT_INDICES:
    LATENT_INDICES = list(range(num_latents))
    
print(f"num_latents: {num_latents} | num_experts: {num_experts}")
print(f"Collecting {len(LATENT_INDICES)} latent indices out of {num_latents} total")


# === 7. INITIALIZE STORAGE ===
os.makedirs(OUTPUT_DIR, exist_ok=True)

if COLLECTION_MODE == "activations":
    # Режим сбора активаций
    activations_per_expert = {i: [] for i in range(num_experts)}
    count_per_expert = {i: 0 for i in range(num_experts)}
elif COLLECTION_MODE == "statistics":
    # Режим сбора статистик (сумма и сумма квадратов)
    num_selected_latents = len(LATENT_INDICES)
    sum_activations = {i: np.zeros(num_selected_latents, dtype=np.float64) for i in range(num_experts)}
    sum_squared_activations = {i: np.zeros(num_selected_latents, dtype=np.float64) for i in range(num_experts)}
    count_per_expert = {i: 0 for i in range(num_experts)}
else:
    raise ValueError(f"Unknown COLLECTION_MODE: {COLLECTION_MODE}. Use 'activations' or 'statistics'.")


# === 8. DEFINE PROCESS FUNCTION ===
def process_texts_activations(texts, activations_dict, count_dict):
    """
    Обрабатывает тексты и собирает SAE активации для каждого эксперта.
    Режим: сохранение активаций.
    """
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    hidden_states = outputs.hidden_states[hook_layer]  # (B, L, D)
    B, L, D = hidden_states.size()
    hidden_flat = hidden_states.view(B * L, D)

    # Получаем SAE активации
    sae_latents = sae.encode(hidden_flat)
    
    # Определяем какой эксперт использовался для каждого токена
    gate_logits = model.model.layers[hook_layer].mlp.gate(hidden_flat)
    expert_idx = torch.argmax(gate_logits, dim=-1).cpu()

    # Переносим активации на CPU и выбираем только нужные индексы
    sae_activations = sae_latents.pre_acts.detach().cpu().numpy()
    sae_activations_filtered = sae_activations[:, LATENT_INDICES]  # Выбираем только нужные индексы

    # Собираем активации по экспертам
    for idx in range(num_experts):
        # Проверяем, не достигли ли мы лимита для этого эксперта
        if count_dict[idx] >= MAX_ACTIVATIONS_PER_EXPERT:
            continue
            
        mask = (expert_idx == idx).numpy()
        if mask.any():
            selected = sae_activations_filtered[mask]  # Используем отфильтрованные активации
            remaining_space = MAX_ACTIVATIONS_PER_EXPERT - count_dict[idx]
            
            if remaining_space > 0:
                # Берем только то количество, которое помещается
                to_add = selected[:remaining_space]
                activations_dict[idx].append(to_add)
                count_dict[idx] += len(to_add)

    return activations_dict, count_dict


def process_texts_statistics(texts, sum_dict, sum_squared_dict, count_dict):
    """
    Обрабатывает тексты и накапливает суммы и суммы квадратов SAE активаций для каждого эксперта.
    Режим: сбор статистик.
    """
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    hidden_states = outputs.hidden_states[hook_layer]  # (B, L, D)
    B, L, D = hidden_states.size()
    hidden_flat = hidden_states.view(B * L, D)

    # Получаем SAE активации
    sae_latents = sae.encode(hidden_flat)
    
    # Определяем какой эксперт использовался для каждого токена
    gate_logits = model.model.layers[hook_layer].mlp.gate(hidden_flat)
    expert_idx = torch.argmax(gate_logits, dim=-1).cpu()

    # Переносим активации на CPU и выбираем только нужные индексы
    sae_activations = sae_latents.pre_acts.detach().cpu().numpy()
    sae_activations_filtered = sae_activations[:, LATENT_INDICES]  # Выбираем только нужные индексы

    # Накапливаем суммы по экспертам
    for idx in range(num_experts):
        mask = (expert_idx == idx).numpy()
        if mask.any():
            selected = sae_activations_filtered[mask]  # Используем отфильтрованные активации
            
            # Накапливаем сумму и сумму квадратов
            sum_dict[idx] += selected.sum(axis=0)
            sum_squared_dict[idx] += (selected ** 2).sum(axis=0)
            count_dict[idx] += len(selected)

    return sum_dict, sum_squared_dict, count_dict


# === 9. SAVE FUNCTIONS ===
def save_activations(activations_dict, suffix=""):
    """
    Сохраняет собранные активации в отдельные файлы для каждого эксперта.
    Режим: activations.
    """
    for expert_id, activations_list in activations_dict.items():
        if len(activations_list) > 0:
            # Объединяем все активации для данного эксперта
            all_activations = np.vstack(activations_list)
            filename = f"expert_{expert_id}_activations{suffix}.npy"
            filepath = os.path.join(OUTPUT_DIR, filename)
            np.save(filepath, all_activations)
            print(f"💾 Saved {all_activations.shape[0]} activations for expert {expert_id} to {filename}")


def save_statistics(sum_dict, sum_squared_dict, count_dict, suffix=""):
    """
    Сохраняет накопленные суммы и суммы квадратов для каждого эксперта.
    Режим: statistics.
    """
    for expert_id in range(num_experts):
        if count_dict[expert_id] > 0:
            # Сохраняем сумму
            sum_filename = f"expert_{expert_id}_sum{suffix}.npy"
            sum_filepath = os.path.join(OUTPUT_DIR, sum_filename)
            np.save(sum_filepath, sum_dict[expert_id])
            
            # Сохраняем сумму квадратов
            sum_sq_filename = f"expert_{expert_id}_sum_squared{suffix}.npy"
            sum_sq_filepath = os.path.join(OUTPUT_DIR, sum_sq_filename)
            np.save(sum_sq_filepath, sum_squared_dict[expert_id])
            
            # Вычисляем и сохраняем среднее и стандартное отклонение
            mean = sum_dict[expert_id] / count_dict[expert_id]
            variance = (sum_squared_dict[expert_id] / count_dict[expert_id]) - (mean ** 2)
            std = np.sqrt(np.maximum(variance, 0))  # Избегаем отрицательных значений из-за ошибок округления
            
            mean_filename = f"expert_{expert_id}_mean{suffix}.npy"
            std_filename = f"expert_{expert_id}_std{suffix}.npy"
            np.save(os.path.join(OUTPUT_DIR, mean_filename), mean)
            np.save(os.path.join(OUTPUT_DIR, std_filename), std)
            
            print(f"💾 Saved statistics for expert {expert_id}: {count_dict[expert_id]} samples")


# === 10. MAIN COLLECTION LOOP ===
print(f"\n=== Collecting SAE {COLLECTION_MODE} ===")
for i in tqdm(range(0, MAX_BATCHES, BATCH_SIZE), desc="Batches"):
    batch = dataset[i : i + BATCH_SIZE]
    texts_batch = batch["text"][:2000] 

    try:
        if COLLECTION_MODE == "activations":
            activations_per_expert, count_per_expert = process_texts_activations(
                texts_batch, activations_per_expert, count_per_expert
            )
        elif COLLECTION_MODE == "statistics":
            sum_activations, sum_squared_activations, count_per_expert = process_texts_statistics(
                texts_batch, sum_activations, sum_squared_activations, count_per_expert
            )
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print(f"⚠️ OOM on batch {i}, skipping...")
            torch.cuda.empty_cache()
            gc.collect()
            continue
        else:
            raise

    del batch, texts_batch
    torch.cuda.empty_cache()
    gc.collect()

    # Проверяем условие остановки
    if COLLECTION_MODE == "activations":
        min_count = min(count_per_expert.values())
        if min_count >= MAX_ACTIVATIONS_PER_EXPERT:
            print(f"\n✅ Reached {MAX_ACTIVATIONS_PER_EXPERT} activations for all experts")
            break

    # Промежуточное сохранение
    if i % SAVE_INTERVAL == 0 and i > 0:
        print(f"\n💾 Saving intermediate results at batch {i}")
        print(f"Current counts per expert: {count_per_expert}")
        if COLLECTION_MODE == "activations":
            save_activations(activations_per_expert, suffix=f"_batch_{i}")
        elif COLLECTION_MODE == "statistics":
            save_statistics(sum_activations, sum_squared_activations, count_per_expert, suffix=f"_batch_{i}")


# === 11. FINAL SAVE ===
print("\n=== Saving final results ===")
if COLLECTION_MODE == "activations":
    save_activations(activations_per_expert)
elif COLLECTION_MODE == "statistics":
    save_statistics(sum_activations, sum_squared_activations, count_per_expert)

# Сохраняем статистику
stats = {
    "collection_mode": COLLECTION_MODE,
    "num_experts": num_experts,
    "num_latents": num_latents,
    "latent_indices": LATENT_INDICES,
    "num_saved_latents": len(LATENT_INDICES),
    "counts_per_expert": count_per_expert,
    "total_samples": sum(count_per_expert.values())
}

stats_file = os.path.join(OUTPUT_DIR, "collection_stats.npy")
np.save(stats_file, stats)

print("\n✅ Done. SAE {} saved to '{}'".format(COLLECTION_MODE, OUTPUT_DIR))
print(f"Final counts per expert: {count_per_expert}")
print(f"Total samples processed: {sum(count_per_expert.values())}")
print(f"Total activations collected: {sum(count_per_expert.values())}")
