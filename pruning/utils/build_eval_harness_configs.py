#!/usr/bin/env python3
"""Строит lm-eval-harness конфиги из уже готовых pruned_experts_by_layer.yaml.

Берёт агрегированные YAML вида
  {source_root}/count_{X}_random_{Y}/pruning_choice/pruned_experts_by_layer.yaml
(формат pruning.utils.aggregate_pruning_plans) и оборачивает список удалённых
экспертов по слоям в конфиг формата model/model_args для lm-eval-harness,
записывая по одному плоскому YAML-файлу на конфигурацию:
  {output_dir}/count_{X}_random_{Y}.yaml

Usage:
  python -m pruning.utils.build_eval_harness_configs \\
    --source-root data/pruning_data/pruning_plans/finqa_removal_random \\
    --output-dir data/finqa_removal_random
"""

from __future__ import annotations

import argparse
import glob
import os

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Строит lm-eval-harness конфиги из pruned_experts_by_layer.yaml."
    )
    parser.add_argument(
        "--source-root",
        required=True,
        help=(
            "Папка с подпапками count_*/pruning_choice/pruned_experts_by_layer.yaml "
            "(например, вывод build_random_cluster_sweep_from_baseline)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Куда писать плоские {config_name}.yaml конфиги.",
    )
    parser.add_argument(
        "--pretrained",
        default="ffront/qwen1_5_moe_pruned",
        help="model_args.pretrained.",
    )
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen1.5-MoE-A2.7B",
        help="model_args.tokenizer.",
    )
    return parser.parse_args()


def build_eval_config(
    pruned_experts_by_layer: dict[str, list[int]],
    pretrained: str,
    tokenizer: str,
) -> dict:
    return {
        "model": "hf",
        "model_args": {
            "pretrained": pretrained,
            "trust_remote_code": True,
            "pruned_experts_by_layer": pruned_experts_by_layer,
            "tokenizer": tokenizer,
        },
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    pattern = os.path.join(args.source_root, "count_*", "pruning_choice", "pruned_experts_by_layer.yaml")
    source_files = sorted(glob.glob(pattern))
    if not source_files:
        raise FileNotFoundError(f"Не найдено ни одного файла по маске: {pattern}")

    for source_path in source_files:
        config_name = os.path.basename(os.path.dirname(os.path.dirname(source_path)))

        with open(source_path, "r", encoding="utf-8") as f:
            source_data = yaml.safe_load(f)
        pruned_experts_by_layer = source_data["pruned_experts_by_layer"]

        eval_config = build_eval_config(
            pruned_experts_by_layer=pruned_experts_by_layer,
            pretrained=args.pretrained,
            tokenizer=args.tokenizer,
        )

        output_path = os.path.join(args.output_dir, f"{config_name}.yaml")
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(eval_config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
