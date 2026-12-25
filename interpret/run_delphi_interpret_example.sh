#!/usr/bin/env bash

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
set -euo pipefail

# Активация виртуального окружения
source /home/jovyan/f.zakharov/zakh_env/bin/activate

# Установка зависимостей (тихий режим)
pip install lm-eval -qq
pip install "huggingface-hub>=0.34.0,<1.0" -qq
pip install "transformers>=4.40" -qq
pip install "torch>=2.2" -qq
pip install pyyaml -qq
pip install httpx -qq
pip install vllm -qq

pip install "numpy<2.0" -qq
pip install --force-reinstall pandas scikit-learn -qq 

# Экспорт токена и настройка GPU
# ВАЖНО: задайте токены в окружении :
: "${HF_TOKEN:?HF_TOKEN must be set in the environment}"
export HF_TOKEN
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY must be set in the environment}"
export OPENROUTER_API_KEY


hf auth login --token "$HF_TOKEN"

# export HF_ALLOW_CODE_EVAL=1

# Переход в корень проекта (если скрипт запускается из другого места)
PROJECT_ROOT="/home/jovyan/f.zakharov/interpret"
cd "$PROJECT_ROOT"

# Параметры запуска CLI
export CURRENT_CUDA_VISIBLE_DEVICES=5

MODEL_ID="Qwen/Qwen1.5-MoE-A2.7B"
SAE_REPO_ID="ffront/moe_sae_2"
DATASET_REPO="DKYoon/SlimPajama-6B"
# DATASET_SPLIT="train[:1%]"
DATASET_SPLIT="test[:100%]"

LAYERS_INDICES_YAML="${PROJECT_ROOT}/data/layers_indices.yaml"
OUTPUT_DIR="${PROJECT_ROOT}/data/results"

EXPLAINER_PROVIDER="openrouter"
EXPLAINER_MODEL="openai/gpt-4o-mini"

# Запуск CLI
# Ожидается YAML формата:
# 15: [12, 104, 268]
# 16: [7, 88]
CUDA_VISIBLE_DEVICES="$CURRENT_CUDA_VISIBLE_DEVICES" \
python delphi_interpret_cli.py \
  --model-id "$MODEL_ID" \
  --sae-repo-id "$SAE_REPO_ID" \
  --layers-indices-yaml "$LAYERS_INDICES_YAML" \
  --output-dir "$OUTPUT_DIR" \
  --explainer-provider "$EXPLAINER_PROVIDER" \
  --explainer-model "$EXPLAINER_MODEL" \
  --dataset-repo "$DATASET_REPO" \
  --dataset-split "$DATASET_SPLIT" \
  --resume