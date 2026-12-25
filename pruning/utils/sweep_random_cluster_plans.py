#!/usr/bin/env python3
"""Строит сетку pruning-планов для strategy=random_cluster.

Фаза 1 (count_based, доля load-based удалённых экспертов) берётся из
pruning_choice.yaml и остаётся фиксированной для всей сетки. Меняется только
random_clustered.collapse_cluster_ratio (доля кластеров, схлопываемых до
1 случайного эксперта) — по сетке значений, например 10, 20, ..., 90 (%).

Требует config/pruning_choice.yaml со strategy: random_cluster и
run_sequential: true (иначе фазы 1 просто не будет и удаление по загруженности
не будет зафиксировано).

Использует уже существующие артефакты collect/cluster/profile — ничего не
пересчитывает, только строит новые pruning_plan.json для каждой точки сетки.

Usage examples:
  python -m pruning.utils.sweep_random_cluster_plans
  python -m pruning.utils.sweep_random_cluster_plans --collapse-ratios 10,30,50,70,90
  python -m pruning.utils.sweep_random_cluster_plans --global-removal-percent 20 --random-seed 42
"""

from __future__ import annotations

import argparse
import copy
import logging
import os

import numpy as np

from pruning.src.config import (
    ProjectConfig,
    get_layer_profile_dir,
    get_layer_pruning_choice_dir,
    load_project_config,
)
from pruning.src.expert_statistics_loader import load_expert_statistics
from pruning.src.pipeline_artifact_store import save_pruning_plan
from pruning.src.pruning_choice import build_pruning_choice_decision
from pruning.src.workflow_steps import (
    validate_clustering_artifacts,
    validate_collection_artifacts,
)


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Строит сетку pruning-планов strategy=random_cluster с фиксированной "
            "фазой 1 (count_based) и меняющимся collapse_cluster_ratio."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Путь к папке config/ (по умолчанию pruning/config/).",
    )
    parser.add_argument(
        "--collapse-ratios",
        default="10,20,30,40,50,60,70,80,90",
        help=(
            "Сетка значений collapse_cluster_ratio в процентах, через запятую "
            "(по умолчанию: 10,20,...,90)."
        ),
    )
    parser.add_argument(
        "--global-removal-percent",
        type=float,
        default=None,
        help=(
            "Переопределить pruning_choice.global_removal_percent (фаза 1, "
            "фиксированная доля load-based удаления). По умолчанию берётся из конфига."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help=(
            "Переопределить random_clustered.random_seed. Один и тот же seed "
            "используется для всех точек сетки, чтобы менялась только доля "
            "коллапсируемых кластеров. По умолчанию берётся из конфига."
        ),
    )
    parser.add_argument(
        "--layers",
        default=None,
        help=(
            "Подмножество hook_layers через запятую (по умолчанию: все слои из "
            "config.collection.hook_layers)."
        ),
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


def _prepare_base_config(config: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    if config.pruning_choice.strategy != "random_cluster":
        raise ValueError(
            "Ожидалась pruning_choice.strategy == 'random_cluster', получено "
            f"{config.pruning_choice.strategy!r}. Задайте strategy: random_cluster "
            "в config/pruning_choice.yaml."
        )
    if not config.pruning_choice.run_sequential:
        raise ValueError(
            "Ожидался pruning_choice.run_sequential == true, чтобы фаза 1 "
            "(count_based, фиксированная доля load-based удаления) была включена. "
            "Задайте run_sequential: true в config/pruning_choice.yaml."
        )

    if args.global_removal_percent is not None:
        config.pruning_choice.global_removal_percent = float(args.global_removal_percent)
    if args.random_seed is not None:
        config.pruning_choice.random_clustered.random_seed = int(args.random_seed)

    return config


def _load_layer_inputs(config: ProjectConfig, hook_layer: int):
    collection_dir = validate_collection_artifacts(config, hook_layer)
    clustering_dir = validate_clustering_artifacts(config, hook_layer)
    profile_dir = get_layer_profile_dir(config, hook_layer)

    labels = np.load(os.path.join(clustering_dir, "labels.npy"))
    reduced_data = np.load(os.path.join(clustering_dir, "reduced_data.npy"))

    anchor_filename = (
        f"dataset_profile_{config.pruning_choice.anchor_dataset_tag}_mean"
        f"{config.pruning_choice.anchor_file_suffix}.npy"
    )
    anchor_path = os.path.join(profile_dir, anchor_filename)
    if not os.path.exists(anchor_path):
        raise FileNotFoundError(
            f"Не найден профиль датасета для anchor: {anchor_path}. "
            "Сначала запустите: python -m pruning.main --stage profile"
        )
    anchor_vector = np.load(anchor_path).astype(np.float64)

    stats = load_expert_statistics(
        collection_dir,
        num_experts=config.pipeline.num_experts,
        suffix=config.pipeline.collection_suffix,
    )
    return labels, reduced_data, anchor_vector, stats


def run_sweep(config: ProjectConfig, ratio_grid_percent: list[float], layers: list[int]) -> None:
    for hook_layer in layers:
        logger.info("[sweep][layer=%s] Загрузка входных артефактов...", hook_layer)
        labels, reduced_data, anchor_vector, stats = _load_layer_inputs(config, hook_layer)

        for ratio_percent in ratio_grid_percent:
            pruning_choice = copy.deepcopy(config.pruning_choice)
            pruning_choice.random_clustered.collapse_cluster_ratio = ratio_percent / 100.0

            decision = build_pruning_choice_decision(
                labels=labels,
                reduced_data=reduced_data,
                stats=stats,
                pruning_choice=pruning_choice,
                anchor_vector=anchor_vector,
                hook_layer=hook_layer,
            )

            target_layer = pruning_choice.target_layer
            if target_layer is None:
                target_layer = hook_layer

            output_dir = os.path.join(
                get_layer_pruning_choice_dir(config, hook_layer),
                f"random_cluster_collapse{int(round(ratio_percent)):03d}",
            )
            plan_path = save_pruning_plan(
                output_dir=output_dir,
                target_layer=target_layer,
                hook_layer=hook_layer,
                strategy=pruning_choice.strategy,
                experts_to_remove=decision.experts_to_remove,
                diagnostics=decision.diagnostics,
            )

            totals = decision.diagnostics["totals"]
            logger.info(
                "[sweep][layer=%s][collapse_ratio=%.0f%%] План сохранён: %s "
                "(removed=%s/%s, removed_ratio=%.3f)",
                hook_layer,
                ratio_percent,
                plan_path,
                totals["removed"],
                totals["num_experts"],
                totals["removed_ratio"],
            )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    args = parse_args()
    config = load_project_config(args.config, stage="pruning_choice")
    config = _prepare_base_config(config, args)

    ratio_grid_percent = _parse_ratio_grid(args.collapse_ratios)
    layers = (
        [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        if args.layers
        else list(config.collection.hook_layers)
    )

    logger.info(
        "[sweep] strategy=random_cluster, global_removal_percent(phase1)=%s, "
        "random_seed=%s, layers=%s, collapse_ratios(%%)=%s",
        config.pruning_choice.global_removal_percent,
        config.pruning_choice.random_clustered.random_seed,
        layers,
        ratio_grid_percent,
    )

    run_sweep(config, ratio_grid_percent, layers)


if __name__ == "__main__":
    main()
