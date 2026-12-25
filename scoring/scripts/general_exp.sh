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
export CURRENT_CUDA_VISIBLE_DEVICES=2

hf auth login --token $HF_TOKEN

CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
    --config ./base_tasks/mmlu_task.yaml

CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
    --config ./base_tasks/pubmedqa_task.yaml

CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
    --config ./base_tasks/gsm8k_task.yaml

export HF_ALLOW_CODE_EVAL=1
CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
    --config ./base_tasks/human_eval_task.yaml \
    --confirm_run_unsafe_code

CUDA_VISIBLE_DEVICES=$CURRENT_CUDA_VISIBLE_DEVICES lm-eval run \
    --config ./base_tasks/finqa_task.yaml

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