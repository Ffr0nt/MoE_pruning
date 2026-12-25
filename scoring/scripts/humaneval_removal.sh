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

# Переход в рабочую директорию
cd /home/jovyan/f.zakharov/scoring || exit 1

# Активация виртуального окружения
source /home/jovyan/f.zakharov/zakh_env/bin/activate

# Установка зависимостей (тихий режим)
pip install lm-eval -qq
pip install "huggingface-hub>=0.34.0,<1.0" -qq

# Экспорт токена и настройка GPU
: "${HF_TOKEN:?HF_TOKEN must be set in the environment}"
export HF_TOKEN
export CURRENT_CUDA_VISIBLE_DEVICES=6

hf auth login --token "$HF_TOKEN"

export HF_ALLOW_CODE_EVAL=1

# Массив значений для прунинга
PRUNING_NUM_VALUES=(10 20 30 40 50 60 70 80 90)

for PRUNING_NUM in "${PRUNING_NUM_VALUES[@]}"; do
    echo "Запуск для human_eval_${PRUNING_NUM}..."

    # Формирование путей с правильной подстановкой переменной
    CONFIG_PATH="/home/jovyan/f.zakharov/scoring/base_tasks/human_eval_removal/${PRUNING_NUM}_anchor.yaml"
    OUTPUT_PATH="/home/jovyan/f.zakharov/scoring/results/human_eval_removal/anchor_${PRUNING_NUM}_exp"

    # Проверка существования конфига (опционально, но полезно для отладки)
    if [ ! -f "$CONFIG_PATH" ]; then
        echo "Ошибка: Конфиг не найден: $CONFIG_PATH"
        continue
    fi

    # Запуск оценки
    CUDA_VISIBLE_DEVICES="$CURRENT_CUDA_VISIBLE_DEVICES" lm-eval run \
        --config "$CONFIG_PATH" \
        --tasks humaneval \
        --num_fewshot 5 \
        --batch_size auto \
        --device cuda:0 \
        --output_path "$OUTPUT_PATH" \
        --confirm_run_unsafe_code

    echo "Завершено для humaneval_${PRUNING_NUM}"
    echo "-----------------------------"
done