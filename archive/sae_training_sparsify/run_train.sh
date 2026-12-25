#! /bin/bash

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
WORKDIR=/home/jovyan/f.zakharov/sae_trainig_2
NODES_NUM=2
K=100
: "${HF_TOKEN:?HF_TOKEN must be set in the environment}"
PORT=$((29000 + RANDOM % 2000))

export HF_TOKEN=$HF_TOKEN
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pip install -U tensorboard huggingface-hub eai-sparsify

cd $WORKDIR

CUDA_VISIBLE_DEVICES=6,7  python -m torch.distributed.run --master_port=$PORT --nproc_per_node=$NODES_NUM  tb_wrapped_sae_train.py \
    Qwen/Qwen1.5-MoE-A2.7B \
    DKYoon/SlimPajama-6B  \
    --split train \
    --ctx_len 1024 \
    --shuffle_seed 21 \
    --data_preprocessing_num_proc 24 \
    --activation topk \
    --k $K \
    --expansion_factor 32 \
    --normalize_decoder true \
    --batch_size 8 \
    --max_example 4000000 \
    --loss_fn fvu \
    --optimizer adam \
    --layers 12 13 14 15 16 17 18 19 20 21 22 23 \
    --run_name Qwen1.5_SlimPajama_6B \
    --save_every 2500 \
    --hf_token $HF_TOKEN


# tmux new -s sae_train
# mkdir -p logs
# chmod +x run_train.sh
# run_train.sh > logs/out.log 2> logs/err.log 
# tmux detach

# tmux ls - проверка сессий
# tmux kill-session -t sae_train - аккуратно убивает всю сессию
# tmux attach -t sae_train - снова зайти в tmux сессию
# tmux detach -s sae_train - отсоединить извне
# ниже запуск в новой сессии
# tmux new -d -s sae_train "mkdir -p logs && bash sae_trainig_2/run_train.sh > logs/out.log 2> logs/err.log"