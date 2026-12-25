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
export CURRENT_CUDA_VISIBLE_DEVICES=5

hf auth login --token $HF_TOKEN

export HF_ALLOW_CODE_EVAL=1

# CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
#   --model hf \
#   --model_args pretrained=Qwen/Qwen1.5-MoE-A2.7B \
#   --tasks "pubmedqa,gsm8k,humaneval,mmlu" \
#   --include_path /home/jovyan/f.zakharov/scoring/base_tasks/dataset_configs \
#   --num_fewshot 5 \
#   --batch_size auto \
#   --device cuda:0 \
#   --output_path /home/jovyan/f.zakharov/scoring/results/bench_exp \
#   --confirm_run_unsafe_code

CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
  --model hf \
  --model_args pretrained=Qwen/Qwen1.5-MoE-A2.7B \
  --tasks finqa_custom \
  --include_path /home/jovyan/f.zakharov/scoring/base_tasks/dataset_configs \
  --num_fewshot 5 \
  --batch_size auto \
  --device cuda:0 \
  --output_path /home/jovyan/f.zakharov/scoring/results/bench_exp \
  --confirm_run_unsafe_code \
  # --log_samples \
  # --limit 5

# CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
#   --model hf \
#   --model_args pretrained=Qwen/Qwen1.5-MoE-A2.7B \
#   --tasks "mbpp" \
#   --num_fewshot 3 \
#   --include_path /home/jovyan/f.zakharov/scoring/base_tasks/dataset_configs \
#   --batch_size auto \
#   --device cuda:0 \
#   --output_path /home/jovyan/f.zakharov/scoring/results/bench_exp \
#   --confirm_run_unsafe_code \


# all datasets
# https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks


# tmux new -s sae_collection
# mkdir -p logs
# chmod +x run_train.sh
# run_train.sh > logs/out.log 2> logs/err.log 
# tmux detach

# tmux ls - проверка сессий
# tmux kill-session -t sae_collection - аккуратно убивает всю сессию
# tmux attach -t sae_collection - снова зайти в tmux сессию
# tmux detach -s sae_collection - отсоединить извне
# ниже запуск в новой сессии
# tmux new -d -s sae_collection "mkdir -p logs && bash sae_trainig_2/run_train.sh > logs/out.log 2> logs/err.log"

# tmux attach -t sae_collection