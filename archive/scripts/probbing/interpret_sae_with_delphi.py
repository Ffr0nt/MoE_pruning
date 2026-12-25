#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Interpret SAE features listed in `sae_indexes` using delphi.

Pipeline:
1) Cache activations only for selected latents
2) Build examples & generate explanations with delphi
3) Print explanations from disk
"""

from __future__ import annotations
from pathlib import Path as _EnvPath
import sys as _env_sys
for _env_parent in _EnvPath(__file__).resolve().parents:
    if (_env_parent / "load_env.py").is_file():
        _env_sys.path.insert(0, str(_env_parent))
        break
import load_env  # noqa: E402

import os
import json
import asyncio
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from delphi.config import CacheConfig, ConstructorConfig, SamplerConfig, RunConfig
from delphi.sparse_coders import load_hooks_sparse_coders
from delphi.latents import LatentCache
from delphi.utils import load_tokenized_data
from delphi.__main__ import process_cache


# ---- EDIT THESE ----
sae_indexes = [0]
model_id = "Qwen/Qwen1.5-MoE-A2.7B"
hook_layer = 15
hookpoints = [f"layers.{hook_layer}"]
sparse_model = "ffront/moe_intrepebility_1"

# Explainer settings
explainer_provider = "openrouter"  # "openrouter" or "offline"
explainer_model = "openai/gpt-4o-mini"
explainer_model_max_len = 4096

# Cache / sampling settings (increase for better quality)
cache_cfg = CacheConfig(
    dataset_repo="DKYoon/SlimPajama-6B",
    dataset_split="train[:0.1%]",
    dataset_name="",
    dataset_column="text",
    batch_size=4,
    cache_ctx_len=128,
    n_tokens=20_000,
    n_splits=2,
)
constructor_cfg = ConstructorConfig(
    example_ctx_len=32,
    min_examples=20,
    n_non_activating=20,
    center_examples=True,
    non_activating_source="random",
)
sampler_cfg = SamplerConfig(
    n_examples_train=12,
    n_examples_test=12,
    n_quantiles=6,
    train_type="quantiles",
)

run_cfg = RunConfig(
    cache_cfg=cache_cfg,
    constructor_cfg=constructor_cfg,
    sampler_cfg=sampler_cfg,
    model=model_id,
    sparse_model=sparse_model,
    hookpoints=hookpoints,
    explainer_provider=explainer_provider,
    explainer_model=explainer_model,
    explainer_model_max_len=explainer_model_max_len,
    explainer="default",
    scorers=["fuzz"],
    verbose=True,
    num_gpus=1,
    seed=22,
)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    device = pick_device()

    if explainer_provider == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "Нужен OPENROUTER_API_KEY для explainer_provider='openrouter'"
        )

    # ---- load model + tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model = model.to(device)
    model.eval()

    # ---- load SAE hooks ----
    hookpoint_to_sparse_encode, transcode = load_hooks_sparse_coders(
        model, run_cfg, compile=False
    )

    # ---- filter only selected latents ----
    selected_latents = torch.tensor(sae_indexes, dtype=torch.int64)
    filters = {hp: selected_latents for hp in hookpoint_to_sparse_encode.keys()}

    # ---- cache activations ----
    tokens = load_tokenized_data(
        cache_cfg.cache_ctx_len,
        tokenizer,
        cache_cfg.dataset_repo,
        cache_cfg.dataset_split,
        cache_cfg.dataset_name,
        cache_cfg.dataset_column,
        run_cfg.seed,
    )

    cache = LatentCache(
        model,
        hookpoint_to_sparse_encode,
        batch_size=cache_cfg.batch_size,
        transcode=transcode,
        filters=filters,
    )
    cache.run(cache_cfg.n_tokens, tokens)

    base_path = Path("results") / "sae_interpret_sae_indexes"
    latents_path = base_path / "latents"
    explanations_path = base_path / "explanations"
    scores_path = base_path / "scores"
    latents_path.mkdir(parents=True, exist_ok=True)
    explanations_path.mkdir(parents=True, exist_ok=True)
    scores_path.mkdir(parents=True, exist_ok=True)

    cache.save_splits(n_splits=cache_cfg.n_splits, save_dir=latents_path)
    cache.save_config(save_dir=latents_path, cfg=cache_cfg, model_name=run_cfg.model)

    # ---- generate explanations ----
    latent_range = selected_latents
    asyncio.run(
        process_cache(
            run_cfg,
            latents_path,
            explanations_path,
            scores_path,
            list(hookpoint_to_sparse_encode.keys()),
            tokenizer,
            latent_range,
        )
    )

    # ---- print explanations ----
    hookpoint_name = list(hookpoint_to_sparse_encode.keys())[0]
    for idx in sae_indexes:
        latent_name = f"{hookpoint_name}_latent{idx}"
        p = explanations_path / f"{latent_name}.txt"
        if p.exists():
            print(idx, json.loads(p.read_text()))
        else:
            print(idx, "— нет файла объяснения")


if __name__ == "__main__":
    main()
