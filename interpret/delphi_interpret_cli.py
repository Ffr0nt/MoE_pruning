#!/usr/bin/env python3
"""CLI for end-to-end SAE feature interpretation with Delphi.

Workflow:
1. Load model and SAE hooks from Hugging Face
2. Read layer -> feature indices mapping from YAML
3. Cache activations only for selected indices per layer
4. Run Delphi interpretation and scoring
5. Save an aggregated summary report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

for _parent in Path(__file__).resolve().parents:
    if (_parent / "load_env.py").is_file():
        sys.path.insert(0, str(_parent))
        break
import load_env  # noqa: E402  # loads repo .env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interpret selected SAE features with Delphi (multi-layer)."
    )

    parser.add_argument("--model-id", required=True, help="HF model id for base model")
    parser.add_argument(
        "--sae-repo-id",
        required=True,
        help="HF repo id (or local path) with SAE weights supported by Delphi",
    )
    parser.add_argument(
        "--layers-indices-yaml",
        required=True,
        help=(
            "Path to YAML mapping layer->indices, "
            "example: {15: [1, 7], 'layers.16': [3, 9]}"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="results/interpret_cli",
        help="Output directory for latents/explanations/scores",
    )

    parser.add_argument("--dataset-repo", default="DKYoon/SlimPajama-6B")
    parser.add_argument("--dataset-split", default="train[:1%]")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--dataset-column", default="text")

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-ctx-len", type=int, default=256)
    parser.add_argument("--n-tokens", type=int, default=10_000_000)
    parser.add_argument("--n-splits", type=int, default=5)

    parser.add_argument("--example-ctx-len", type=int, default=32)
    parser.add_argument("--min-examples", type=int, default=200)
    parser.add_argument("--n-non-activating", type=int, default=50)
    parser.add_argument(
        "--non-activating-source",
        choices=["random", "neighbours", "FAISS"],
        default="random",
    )

    parser.add_argument("--n-examples-train", type=int, default=40)
    parser.add_argument("--n-examples-test", type=int, default=50)
    parser.add_argument("--n-quantiles", type=int, default=10)
    parser.add_argument(
        "--train-type",
        choices=["top", "random", "quantiles", "mix"],
        default="quantiles",
    )

    parser.add_argument(
        "--explainer-provider",
        choices=["offline", "openrouter"],
        default="openrouter",
    )
    parser.add_argument("--explainer-model", default="openai/gpt-4o-mini")
    parser.add_argument("--explainer-model-max-len", type=int, default=5120)
    parser.add_argument(
        "--scorers",
        nargs="+",
        default=["fuzz", "detection"],
        choices=["fuzz", "detection", "simulation"],
    )
    parser.add_argument("--pipeline-num-proc", type=int, default=1)
    parser.add_argument("--num-gpus", type=int, default=1)

    parser.add_argument("--hf-token", default=None, help="HF token (optional)")
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument(
        "--device", choices=["auto", "cuda", "mps", "cpu"], default="auto"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already generated explanations",
    )
    parser.add_argument(
        "--skip-cache-if-exists",
        action="store_true",
        help="Do not rebuild cache if latents directory already has files",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    return parser.parse_args()


def log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg)


def normalize_hookpoint_key(raw_key: object) -> str:
    if isinstance(raw_key, int):
        if raw_key < 0:
            raise ValueError(f"Layer key must be >= 0, got: {raw_key}")
        return f"layers.{raw_key}"

    if isinstance(raw_key, str):
        key = raw_key.strip()
        if not key:
            raise ValueError("Layer key must not be empty")
        if key.isdigit():
            return f"layers.{int(key)}"
        if key.startswith("layers."):
            suffix = key.split(".")[-1]
            if suffix.isdigit() and int(suffix) >= 0:
                return key
            raise ValueError(
                f"Layer key '{raw_key}' must end with non-negative integer"
            )
        raise ValueError(
            f"Unsupported layer key '{raw_key}'. Use integer (15) or layers.N"
        )

    raise ValueError(
        f"Unsupported layer key type: {type(raw_key).__name__}. Use int or str"
    )


def validate_indices_list(raw_value: object, hookpoint: str) -> list[int]:
    if not isinstance(raw_value, list):
        raise ValueError(
            f"Value for {hookpoint} must be list[int], got {type(raw_value).__name__}"
        )

    deduped: list[int] = []
    seen: set[int] = set()
    for item in raw_value:
        if not isinstance(item, int):
            raise ValueError(
                f"All indices for {hookpoint} must be integers, got: {item!r}"
            )
        if item < 0:
            raise ValueError(f"Indices for {hookpoint} must be >= 0, got: {item}")
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    if not deduped:
        raise ValueError(f"Indices list for {hookpoint} is empty after validation")

    return deduped


def read_layers_indices_yaml(path: Path) -> dict[str, list[int]]:
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")

    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency 'pyyaml'. Install it to use --layers-indices-yaml"
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "YAML must be a non-empty mapping: layer -> list[int], "
            "example: {15: [1, 7], 'layers.16': [3, 9]}"
        )

    normalized: dict[str, list[int]] = {}
    for raw_key, raw_value in raw.items():
        hookpoint = normalize_hookpoint_key(raw_key)
        normalized[hookpoint] = validate_indices_list(raw_value, hookpoint)

    return normalized


def pick_device(device_flag: str) -> str:
    import torch

    if device_flag != "auto":
        return device_flag
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_provider_env(args: argparse.Namespace) -> None:
    if args.explainer_provider == "openrouter" and not os.environ.get(
        "OPENROUTER_API_KEY"
    ):
        raise RuntimeError(
            "OPENROUTER_API_KEY is required when --explainer-provider openrouter"
        )


def maybe_set_hf_token(token: str | None) -> None:
    if token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = token


def make_run_config(args: argparse.Namespace, hookpoints: list[str]) -> Any:
    from delphi.config import CacheConfig, ConstructorConfig, RunConfig, SamplerConfig

    cache_cfg = CacheConfig(
        dataset_repo=args.dataset_repo,
        dataset_split=args.dataset_split,
        dataset_name=args.dataset_name,
        dataset_column=args.dataset_column,
        batch_size=args.batch_size,
        cache_ctx_len=args.cache_ctx_len,
        n_tokens=args.n_tokens,
        n_splits=args.n_splits,
    )

    constructor_cfg = ConstructorConfig(
        example_ctx_len=args.example_ctx_len,
        min_examples=args.min_examples,
        n_non_activating=args.n_non_activating,
        center_examples=True,
        non_activating_source=args.non_activating_source,
    )

    sampler_cfg = SamplerConfig(
        n_examples_train=args.n_examples_train,
        n_examples_test=args.n_examples_test,
        n_quantiles=args.n_quantiles,
        train_type=args.train_type,
    )

    return RunConfig(
        cache_cfg=cache_cfg,
        constructor_cfg=constructor_cfg,
        sampler_cfg=sampler_cfg,
        model=args.model_id,
        sparse_model=args.sae_repo_id,
        hookpoints=hookpoints,
        explainer_provider=args.explainer_provider,
        explainer_model=args.explainer_model,
        explainer_model_max_len=args.explainer_model_max_len,
        explainer="default",
        scorers=args.scorers,
        verbose=not args.quiet,
        num_gpus=args.num_gpus,
        pipeline_num_proc=args.pipeline_num_proc,
        seed=args.seed,
        hf_token=args.hf_token,
    )


def infer_num_latents(sparse_encoder: Any) -> int | None:
    import torch

    cfg = getattr(sparse_encoder, "cfg", None)
    if cfg is not None:
        num_latents = getattr(cfg, "num_latents", None)
        if isinstance(num_latents, int):
            return num_latents

    w_dec = getattr(sparse_encoder, "W_dec", None)
    if isinstance(w_dec, torch.Tensor) and w_dec.ndim >= 1:
        return int(w_dec.shape[0])

    return None


def validate_indices_in_range(indices: list[int], num_latents: int | None) -> None:
    if num_latents is None:
        return
    max_idx = max(indices)
    if max_idx >= num_latents:
        raise ValueError(
            f"Feature index {max_idx} is out of range for SAE with {num_latents} latents"
        )


def cache_exists(latents_path: Path) -> bool:
    if not latents_path.exists():
        return False
    return any(latents_path.rglob("*.safetensors"))


def existing_explanations(explanations_path: Path, hookpoint: str) -> set[int]:
    explained: set[int] = set()
    if not explanations_path.exists():
        return explained

    prefix = f"{hookpoint}_latent"
    for path in explanations_path.glob(f"{prefix}*.txt"):
        name = path.stem
        latent_part = name.replace(prefix, "", 1)
        if latent_part.isdigit():
            explained.add(int(latent_part))
    return explained


def build_summary(
    output_dir: Path,
    requested_by_hook: dict[str, list[int]],
    processed_by_hook: dict[str, list[int]],
    quiet: bool,
) -> Path:
    explanations_path = output_dir / "explanations"

    layers_summary: dict[str, Any] = {}
    total_requested = 0
    total_processed = 0
    total_found = 0

    for hookpoint, requested_indices in requested_by_hook.items():
        processed_indices = set(processed_by_hook.get(hookpoint, []))
        explained_now = existing_explanations(explanations_path, hookpoint)

        rows: list[dict[str, Any]] = []
        for idx in requested_indices:
            rows.append(
                {
                    "feature_index": idx,
                    "requested": True,
                    "processed": idx in processed_indices,
                    "explanation_exists": idx in explained_now,
                    "explanation_file": str(
                        explanations_path / f"{hookpoint}_latent{idx}.txt"
                    ),
                }
            )

        found = sum(1 for r in rows if r["explanation_exists"])
        layers_summary[hookpoint] = {
            "requested_count": len(requested_indices),
            "processed_count": len(processed_indices),
            "explanations_found": found,
            "rows": rows,
        }

        total_requested += len(requested_indices)
        total_processed += len(processed_indices)
        total_found += found

    summary = {
        "requested_layers": sorted(requested_by_hook.keys()),
        "requested_count": total_requested,
        "processed_count": total_processed,
        "explanations_found": total_found,
        "layers": layers_summary,
    }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log(f"[done] summary saved to: {summary_path}", quiet)
    return summary_path


def main() -> int:
    args = parse_args()
    maybe_set_hf_token(args.hf_token)
    ensure_provider_env(args)

    requested_by_hook = read_layers_indices_yaml(Path(args.layers_indices_yaml).resolve())
    hookpoints = sorted(requested_by_hook.keys())

    output_dir = Path(args.output_dir).resolve()
    latents_path = output_dir / "latents"
    explanations_path = output_dir / "explanations"
    scores_path = output_dir / "scores"

    to_process_by_hook: dict[str, list[int]] = {}
    if args.resume:
        for hookpoint, requested_indices in requested_by_hook.items():
            already_done = existing_explanations(explanations_path, hookpoint)
            to_process_by_hook[hookpoint] = [
                idx for idx in requested_indices if idx not in already_done
            ]
    else:
        for hookpoint, requested_indices in requested_by_hook.items():
            to_process_by_hook[hookpoint] = list(requested_indices)

    total_to_process = sum(len(v) for v in to_process_by_hook.values())

    if args.dry_run:
        per_layer = {
            hookpoint: {
                "requested_count": len(requested_by_hook[hookpoint]),
                "to_process_count": len(to_process_by_hook[hookpoint]),
            }
            for hookpoint in hookpoints
        }
        payload = {
            "model_id": args.model_id,
            "sae_repo_id": args.sae_repo_id,
            "hookpoints": hookpoints,
            "requested_count": sum(len(v) for v in requested_by_hook.values()),
            "to_process_count": total_to_process,
            "per_layer": per_layer,
            "output_dir": str(output_dir),
            "device": pick_device(args.device),
            "resume": args.resume,
            "skip_cache_if_exists": args.skip_cache_if_exists,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if total_to_process == 0:
        log("[skip] all requested features already have explanations", args.quiet)
        output_dir.mkdir(parents=True, exist_ok=True)
        build_summary(output_dir, requested_by_hook, {}, args.quiet)
        return 0

    device = pick_device(args.device)
    run_cfg = make_run_config(args, hookpoints)

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        from delphi.__main__ import process_cache
        from delphi.latents import LatentCache
        from delphi.sparse_coders import load_hooks_sparse_coders
        from delphi.utils import load_tokenized_data
    except ModuleNotFoundError as exc:
        module_name = getattr(exc, "name", "")
        if module_name == "vllm":
            raise RuntimeError(
                "Missing dependency 'vllm'. Current Delphi package imports the Offline "
                "client at module init, so vllm is required even with --explainer-provider openrouter. "
                "Install vllm in this environment or patch delphi.clients.__init__."
            ) from exc
        raise RuntimeError(
            f"Missing dependency: {module_name or exc}. Install required Delphi runtime packages."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    latents_path.mkdir(parents=True, exist_ok=True)
    explanations_path.mkdir(parents=True, exist_ok=True)
    scores_path.mkdir(parents=True, exist_ok=True)

    log(f"[info] device: {device}", args.quiet)
    log("[step] loading tokenizer and model", args.quiet)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=args.hf_token)
    model = AutoModel.from_pretrained(args.model_id, token=args.hf_token)
    model = model.to(device)
    model.eval()
    model_device = next(model.parameters()).device

    log("[step] loading SAE hooks", args.quiet)
    hookpoint_to_sparse_encode, transcode = load_hooks_sparse_coders(
        model,
        run_cfg,
        compile=False,
    )

    active_hookpoints = list(hookpoint_to_sparse_encode.keys())
    if not active_hookpoints:
        raise RuntimeError("No hookpoints resolved by Delphi sparse coder loader")

    missing_hookpoints = [hp for hp in hookpoints if hp not in active_hookpoints]
    if missing_hookpoints:
        raise RuntimeError(
            "Some requested hookpoints were not resolved: "
            f"{missing_hookpoints}. Available: {active_hookpoints}"
        )

    for hookpoint in hookpoints:
        indices = to_process_by_hook.get(hookpoint, [])
        if not indices:
            continue
        num_latents = infer_num_latents(hookpoint_to_sparse_encode[hookpoint])
        validate_indices_in_range(indices, num_latents)

    filters: dict[str, Any] = {}
    for hookpoint in hookpoints:
        indices = to_process_by_hook.get(hookpoint, [])
        if indices:
            filters[hookpoint] = torch.tensor(
                indices,
                dtype=torch.int64,
                device=model_device,
            )

    should_build_cache = True
    if args.skip_cache_if_exists and cache_exists(latents_path):
        should_build_cache = False
        log("[skip] latents cache exists, cache generation skipped", args.quiet)

    if should_build_cache and filters:
        log("[step] tokenizing dataset", args.quiet)
        tokens = load_tokenized_data(
            run_cfg.cache_cfg.cache_ctx_len,
            tokenizer,
            run_cfg.cache_cfg.dataset_repo,
            run_cfg.cache_cfg.dataset_split,
            run_cfg.cache_cfg.dataset_name,
            run_cfg.cache_cfg.dataset_column,
            run_cfg.seed,
        )

        if not isinstance(tokens, torch.Tensor):
            raise TypeError(
                "Expected token tensor from load_tokenized_data, "
                f"got {type(tokens).__name__}"
            )

        log("[step] building latent cache", args.quiet)
        cache = LatentCache(
            model,
            hookpoint_to_sparse_encode,
            batch_size=run_cfg.cache_cfg.batch_size,
            transcode=transcode,
            filters=filters,
        )
        cache.run(run_cfg.cache_cfg.n_tokens, tokens)

        log("[step] saving cache", args.quiet)
        try:
            cache.save_splits(
                n_splits=run_cfg.cache_cfg.n_splits,
                save_dir=latents_path,
            )
        except ValueError as exc:
            if "zero-size array to reduction operation maximum" not in str(exc):
                raise

            log(
                "[warn] cache save_splits hit an empty split; retrying with n_splits=1",
                args.quiet,
            )
            cache.save_splits(n_splits=1, save_dir=latents_path)

        cache.save_config(
            save_dir=latents_path,
            cfg=run_cfg.cache_cfg,
            model_name=run_cfg.model,
        )

    for hookpoint in hookpoints:
        indices = to_process_by_hook.get(hookpoint, [])
        if not indices:
            continue
        log(
            f"[step] running interpretation for {hookpoint} ({len(indices)} features)",
            args.quiet,
        )
        selected_latents = torch.tensor(indices, dtype=torch.int64)
        asyncio.run(
            process_cache(
                run_cfg,
                latents_path,
                explanations_path,
                scores_path,
                [hookpoint],
                tokenizer,
                selected_latents,
            )
        )

    build_summary(output_dir, requested_by_hook, to_process_by_hook, args.quiet)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        raise SystemExit(130)
