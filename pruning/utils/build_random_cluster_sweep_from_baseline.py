#!/usr/bin/env python3
"""Строит сетку random_cluster-планов поверх готового baseline (count_based) плана.

Фаза 1 (load-based удаление) берётся из уже посчитанного pruning_plan.json
(например, baseline/baseline_XX/layer_{N}/pruning_plan.json) — либо как есть,
либо обнуляется флагом --zero-phase1, если нужного baseline_XX не существует.
Фаза 2 (random_cluster) использует только labels.npy с кластерами и не требует
ни collect-статистик, ни profile/anchor.

Для каждого значения из --collapse-ratios строится:
  {output_root}/count_{count_label}_random_{ratio}/pruning_choice/layer_{N}/pruning_plan.json
  {output_root}/count_{count_label}_random_{ratio}/pruning_choice/pruned_experts_by_layer.yaml

Второй файл — агрегат по всем слоям в том же формате, что и
baseline/baseline_XX/pruned_experts_by_layer.yaml (переиспользует
aggregate_pruning_plans.aggregate_plans/write_yaml).

Usage examples:
  python -m pruning.utils.build_random_cluster_sweep_from_baseline \\
    --baseline-dir data/pruning_data/pruning_plans/baseline/baseline_10 \\
    --clustering-dir data/clustering_data/clustering \\
    --output-root data/pruning_data/pruning_plans/finqa_removal_random \\
    --count-label 0 --zero-phase1

  python -m pruning.utils.build_random_cluster_sweep_from_baseline \\
    --baseline-dir data/pruning_data/pruning_plans/baseline/baseline_30 \\
    --clustering-dir data/clustering_data/clustering \\
    --output-root data/pruning_data/pruning_plans/gsm8k_removal_random \\
    --count-label 30
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np

from pruning.src.config import PruningChoiceConfig, RandomClusteredPruningChoiceConfig
from pruning.src.pipeline_artifact_store import save_pruning_plan
from pruning.src.pruning_choice import build_random_cluster_keep_mask_from_active_set
from pruning.utils.aggregate_pruning_plans import aggregate_plans, write_yaml


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Строит сетку random_cluster-планов (фиксированная фаза 1 из baseline, "
            "меняющийся collapse_cluster_ratio) поверх готовых labels.npy."
        )
    )
    parser.add_argument(
        "--baseline-dir",
        required=True,
        help=(
            "Папка вида baseline_XX с подпапками layer_*/pruning_plan.json — "
            "источник фазы 1 (load-based удаление)."
        ),
    )
    parser.add_argument(
        "--clustering-dir",
        required=True,
        help="Папка с подпапками layer_*/labels.npy.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Куда писать count_{label}_random_{ratio}/pruning_choice/...",
    )
    parser.add_argument(
        "--count-label",
        required=True,
        help="Строка для имени папки count_{label}_random_{ratio} (например '0' или '30').",
    )
    parser.add_argument(
        "--zero-phase1",
        action="store_true",
        help=(
            "Игнорировать фактический experts_to_remove_by_layer из baseline-плана и "
            "считать, что фаза 1 удалила 0 экспертов (используется, когда baseline_0 "
            "не существует)."
        ),
    )
    parser.add_argument(
        "--collapse-ratios",
        default="10,20,30,40,50,60,70,80,90",
        help="Сетка collapse_cluster_ratio в процентах, через запятую.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Seed для random_clustered (один и тот же для всех точек сетки).",
    )
    return parser.parse_args()


def _parse_ratio_grid(raw: str) -> list[float]:
    percents = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not percents:
        raise ValueError(f"Пустая сетка collapse-ratios: {raw!r}")
    for p in percents:
        if not 0.0 <= p <= 100.0:
            raise ValueError(f"collapse-ratio {p} должен быть в диапазоне [0, 100]")
    return percents


def _discover_layers(clustering_dir: str) -> list[int]:
    layers = []
    for name in sorted(os.listdir(clustering_dir)):
        if name.startswith("layer_") and os.path.isdir(os.path.join(clustering_dir, name)):
            layers.append(int(name.split("_", 1)[1]))
    if not layers:
        raise FileNotFoundError(f"Не найдено layer_* подпапок в: {clustering_dir}")
    return sorted(layers)


def _load_phase1_active_mask(
    baseline_dir: str, hook_layer: int, num_experts: int, *, zero_phase1: bool
) -> np.ndarray:
    active_mask = np.ones(num_experts, dtype=bool)
    if zero_phase1:
        return active_mask

    import json

    plan_path = os.path.join(baseline_dir, f"layer_{hook_layer}", "pruning_plan.json")
    if not os.path.exists(plan_path):
        raise FileNotFoundError(f"Не найден baseline pruning_plan.json: {plan_path}")

    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    removed = plan["experts_to_remove_by_layer"].get(str(hook_layer), [])
    active_mask[np.array(removed, dtype=np.int64)] = False
    return active_mask


def run(args: argparse.Namespace) -> None:
    ratio_grid_percent = _parse_ratio_grid(args.collapse_ratios)
    layers = _discover_layers(args.clustering_dir)

    logger.info(
        "[sweep] baseline_dir=%s zero_phase1=%s count_label=%s layers=%s ratios(%%)=%s seed=%s",
        args.baseline_dir,
        args.zero_phase1,
        args.count_label,
        layers,
        ratio_grid_percent,
        args.random_seed,
    )

    output_dirs_by_ratio: dict[float, str] = {}

    for hook_layer in layers:
        labels_path = os.path.join(args.clustering_dir, f"layer_{hook_layer}", "labels.npy")
        labels = np.load(labels_path)
        num_experts = int(labels.shape[0])

        active_mask = _load_phase1_active_mask(
            args.baseline_dir, hook_layer, num_experts, zero_phase1=args.zero_phase1
        )
        phase1_removed = int((~active_mask).sum())

        for ratio_percent in ratio_grid_percent:
            pruning_choice = PruningChoiceConfig(
                strategy="random_cluster",
                random_clustered=RandomClusteredPruningChoiceConfig(
                    use=True,
                    collapse_cluster_ratio=ratio_percent / 100.0,
                    random_seed=args.random_seed,
                ),
            )
            rng = np.random.default_rng(args.random_seed)

            keep_mask, cluster_debug = build_random_cluster_keep_mask_from_active_set(
                labels=labels,
                active_mask=active_mask,
                pruning_choice=pruning_choice,
                rng=rng,
            )
            experts_to_remove = np.where(~keep_mask)[0].astype(np.int64).tolist()

            diagnostics = {
                "phase1_count_based": {
                    "source": "baseline_zeroed" if args.zero_phase1 else "baseline_plan",
                    "baseline_dir": args.baseline_dir,
                    "removed": phase1_removed,
                },
                "phase2_random_cluster": {
                    "clustered": {
                        "enabled": True,
                        "criterion": "random_cluster_selection+random_representative",
                        "collapse_cluster_ratio": ratio_percent / 100.0,
                        "random_seed": args.random_seed,
                        "clusters": cluster_debug,
                    },
                    "unclustered": {
                        "enabled": False,
                        "criterion": "kept_as_is_no_anchor",
                    },
                },
                "totals": {
                    "num_experts": num_experts,
                    "kept": int(keep_mask.sum()),
                    "removed": int((~keep_mask).sum()),
                    "removed_ratio": float((~keep_mask).sum() / max(1, num_experts)),
                },
            }

            config_dir_name = f"count_{args.count_label}_random_{int(round(ratio_percent)):02d}"
            output_dir = os.path.join(
                args.output_root, config_dir_name, "pruning_choice", f"layer_{hook_layer}"
            )
            plan_path = save_pruning_plan(
                output_dir=output_dir,
                target_layer=hook_layer,
                hook_layer=hook_layer,
                strategy="random_cluster",
                experts_to_remove=experts_to_remove,
                diagnostics=diagnostics,
            )
            output_dirs_by_ratio[ratio_percent] = os.path.join(
                args.output_root, config_dir_name, "pruning_choice"
            )

            logger.info(
                "[sweep][layer=%s][collapse_ratio=%.0f%%] %s (removed=%s/%s)",
                hook_layer,
                ratio_percent,
                plan_path,
                diagnostics["totals"]["removed"],
                num_experts,
            )

    for ratio_percent, plans_root in output_dirs_by_ratio.items():
        from pathlib import Path

        aggregated = aggregate_plans(plans_root=Path(plans_root), strict=True)
        yaml_path = Path(plans_root) / "pruned_experts_by_layer.yaml"
        write_yaml(output_path=yaml_path, data=aggregated)
        logger.info(
            "[sweep][collapse_ratio=%.0f%%] Агрегированный YAML: %s", ratio_percent, yaml_path
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
