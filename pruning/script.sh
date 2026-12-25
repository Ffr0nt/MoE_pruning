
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
# CUDA_VISIBLE_DEVICES=7 python -m pruning.main --stage collect --config pruning/config

# for layer in 12 13 14 15 16 17 18 19 20 21 22 23; do
#   python recover_collection_stats.py \
#     --collection-dir ./data/collection/layer_${layer} \
#     --num-experts 60 \
#     --latent-indices-path ./data/unique_indices.json \
#     --repair-missing \
#     --write-stats \
#     --overwrite
# done

# CUDA_VISIBLE_DEVICES=6 python -m pruning.main --stage cluster --config pruning/config

# CUDA_VISIBLE_DEVICES=6 python -m pruning.main --stage profile

# python -m pruning.main --stage pruning_choice

# Настройки (не меняются в цикле)
DATASET_NAME="mbpp_0"

GLOBAL_COUNT=0
BASE_SOURCE="/home/jovyan/f.zakharov/pruning/data/pruning_choice"
BASE_TARGET="/home/jovyan/f.zakharov/pruning/data/pruning_plans"
BASE_CONFIG="/home/jovyan/f.zakharov/pruning/config/pruning_choice.yaml"  
TARGET_MODEL_FOLD="/home/jovyan/f.zakharov/scoring/base_tasks/${DATASET_NAME}_removal"

# # 🔢 Список значений anchor для перебора
ANCHOR_VALUES=(10 20 30 40 50 60 70 80 90)

for RATIO in "${ANCHOR_VALUES[@]}"; do
    echo "🔄 Запуск для ANCHOR=${RATIO}..."

    python /home/jovyan/f.zakharov/pruning/utils/update_ratio_in_config.py "$BASE_CONFIG" --ratio "$RATIO"

    echo "Старт pruning_choice"
    python -m pruning.main --stage pruning_choice

    echo "Старт aggregate_pruning_plans"
    python /home/jovyan/f.zakharov/pruning/utils/aggregate_pruning_plans.py --plans-root "$BASE_SOURCE"

    TARGET_DIR="${BASE_TARGET}/${DATASET_NAME}_removal/count_${GLOBAL_COUNT}_anchor_${RATIO}"
    # TARGET_DIR="${BASE_TARGET}/${DATASET_NAME}/baseline_${RATIO}"

    mkdir -p "$TARGET_DIR"
    echo "Старт mv"
    mv "$BASE_SOURCE" "$TARGET_DIR/"

    TARGET_MODEL_DIR="${TARGET_MODEL_FOLD}/${RATIO}_anchor.yaml"

    echo "Старт convert_pruning_plan"
    python /home/jovyan/f.zakharov/pruning/utils/convert_pruning_plan.py "$TARGET_DIR/pruning_choice/pruned_experts_by_layer.yaml" "$TARGET_MODEL_DIR"
    # python /home/jovyan/f.zakharov/pruning/utils/convert_pruning_plan.py "$TARGET_DIR/pruned_experts_by_layer.yaml" "$TARGET_MODEL_DIR"

    echo "✅ Готово: перемещено в $TARGET_DIR"
    
done

# echo "🎉 Перебор значений завершён!"



# /home/jovyan/f.zakharov/pruning/data/profile/human_eval/layer_12/dataset_profile_humaneval_mean.npy
# /home/jovyan/f.zakharov/pruning/data/profile/human_eval/layer_12/dataset_profile_human_eval_mean.npy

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


