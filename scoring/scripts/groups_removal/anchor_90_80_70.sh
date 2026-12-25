#!/bin/bash

_d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [ "$_d" != "/" ]; do
  if [ -f "$_d/scripts/load_env.sh" ]; then
    # shellcheck disable=SC1091
    . "$_d/scripts/load_env.sh"
    break
  fi
  _d="$(dirname "$_d")"
done
unset _d
cd /home/jovyan/f.zakharov/scoring

source /home/jovyan/f.zakharov/zakh_env/bin/activate

pip install lm-eval -qq
pip install "huggingface-hub>=0.34.0,<1.0"  -qq

: "${HF_TOKEN:?HF_TOKEN must be set in the environment}"
export HF_TOKEN
export CURRENT_CUDA_VISIBLE_DEVICES=4

hf auth login --token $HF_TOKEN

export HF_ALLOW_CODE_EVAL=1

CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
  --config /home/jovyan/f.zakharov/scoring/base_tasks/groups_removal/anchor_70.yaml \
  --tasks "gsm8k" \
  --include_path /home/jovyan/f.zakharov/scoring/base_tasks/dataset_configs \
  --num_fewshot 5 \
  --batch_size auto \
  --device cuda:0 \
  --output_path /home/jovyan/f.zakharov/scoring/results/groups_removal/anchor_70_exp \
  --confirm_run_unsafe_code

  CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
  --config /home/jovyan/f.zakharov/scoring/base_tasks/groups_removal/anchor_80.yaml \
  --tasks "gsm8k" \
  --include_path /home/jovyan/f.zakharov/scoring/base_tasks/dataset_configs \
  --num_fewshot 5 \
  --batch_size auto \
  --device cuda:0 \
  --output_path /home/jovyan/f.zakharov/scoring/results/groups_removal/anchor_80_exp \
  --confirm_run_unsafe_code

  CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
  --config /home/jovyan/f.zakharov/scoring/base_tasks/groups_removal/anchor_90.yaml \
  --tasks "gsm8k" \
  --include_path /home/jovyan/f.zakharov/scoring/base_tasks/dataset_configs \
  --num_fewshot 5 \
  --batch_size auto \
  --device cuda:0 \
  --output_path /home/jovyan/f.zakharov/scoring/results/groups_removal/anchor_90_exp \
  --confirm_run_unsafe_code

  # --tasks "pubmedqa,gsm8k,humaneval,finqa_custom,mmlu" \
  # --tasks "pubmedqa,gsm8k,humaneval,mmlu" \