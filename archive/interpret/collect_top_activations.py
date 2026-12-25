from pathlib import Path as _EnvPath
import sys as _env_sys
for _env_parent in _EnvPath(__file__).resolve().parents:
    if (_env_parent / "load_env.py").is_file():
        _env_sys.path.insert(0, str(_env_parent))
        break
import load_env  # noqa: E402
import os
import torch
from huggingface_hub import hf_hub_download
import safetensors.torch as st
from transformers import AutoTokenizer, AutoModelForCausalLM

import os
import httpx
from openai import OpenAI, AsyncOpenAI

# === Константы ===
MODEL_NAME = "Qwen/Qwen1.5-MoE-A2.7B"
SAE_REPO_ID = "ffront/moe_sae_leans"
SAE_LAYER_ID = "layers.15"
SAE_WEIGHTS_FILENAME = "sae_weights.safetensors"
OPENAI_API_KEY = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPEN_ROUTER_API_KEY")
FEATURE_IDS_TO_INTERPRET = ... # ЗАМЕНИТЕ НА ВАШИ ID
# [42, 128, 256, 512, 1024]  

NUM_PROMPTS = 50
CONTEXT_SIZE = 128
BATCH_SIZE = 4
DATASET_NAME = "wiki_simple_facts"
OUTPUT_DIR = "autointerp_results"





# 1. Настройка окружения для AutoInterp
def setup_autointerp_environment(openrouter_api_key):
    """Настройка окружения для AutoInterp через OpenRouter с прокси"""

    # Базовые параметры для OpenRouter
    client_kwargs = {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": openrouter_api_key.strip(),
    }
    client_kwargs_async = client_kwargs.copy()

    # === Proxy настройка (1-в-1 как у твоего научрука) ===
    if os.environ.get("PROXY_USER"):
        proxy_url = load_env.proxy_url()
        client_kwargs["http_client"] = httpx.Client(proxy=proxy_url)
        client_kwargs_async["http_client"] = httpx.AsyncClient(proxy=proxy_url)

    # === Инициализация sync и async клиентов (тоже 1-в-1) ===
    sync_client = OpenAI(**client_kwargs)
    async_client = AsyncOpenAI(**client_kwargs_async)

    print("OpenRouter API key и клиенты с прокси настроены для AutoInterp")

    # Возвращаем, если AutoInterp захочет использовать клиентов
    return sync_client, async_client

# 2. Загрузка модели Qwen1.5-MoE-A2.7B
def load_qwen_model():
    """Загрузка модели Qwen1.5-MoE-A2.7B"""
    print("Загрузка модели Qwen1.5-MoE-A2.7B...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Важно: использовать trust_remote_code=True для Qwen MoE
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        use_cache=False
    )
    
    print(f"Модель загружена успешно. Устройство: {next(model.parameters()).device}")
    return model, tokenizer, MODEL_NAME

# 3. Загрузка Custom SAE для интеграции с SAEBench
def load_custom_sae_for_saebench(layer_id=SAE_LAYER_ID, feature_ids=None):
    """Загрузка Custom SAE для интеграции с SAEBench"""
    from sae_bench.custom_saes.dictionary_learning_sae import DictionaryLearningSAE
    
    print(f"Загрузка SAE для слоя {layer_id} из репозитория {SAE_REPO_ID}...")
    
    # Скачивание весов SAE
    sae_path = f"{layer_id}/{SAE_WEIGHTS_FILENAME}"
    
    local_path = hf_hub_download(
        repo_id=SAE_REPO_ID,
        filename=sae_path,
        local_dir="./sae_weights"
    )
    
    # Загрузка весов
    weights = st.load_file(local_path)
    
    # Создание SAE объекта для SAEBench
    sae = DictionaryLearningSAE(
        d_in=weights["W_enc"].shape[0],  # Input dimension
        d_sae=weights["W_enc"].shape[1],  # SAE dimension
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Загрузка весов в SAE
    sae.load_state_dict({
        "W_enc": weights["W_enc"],
        "W_dec": weights["W_dec"],
        "b_enc": weights.get("b_enc", torch.zeros(weights["W_enc"].shape[1])),
        "b_dec": weights.get("b_dec", torch.zeros(weights["W_enc"].shape[0]))
    })
    
    # Фильтрация по указанным feature_ids если заданы
    if feature_ids is not None:
        print(f"Фильтрация SAE для {len(feature_ids)} указанных фичей")
        sae.feature_ids = feature_ids
    
    sae.layer_id = layer_id
    sae.repo_id = SAE_REPO_ID
    
    print(f"SAE загружен успешно. Размерность: {sae.d_sae}, Устройство: {sae.W_enc.device}")
    return sae

# 4. Запуск AutoInterp evaluation через SAEBench
def run_autointerp_with_saebench(model, tokenizer, model_name, sae, feature_ids=None, 
                                dataset_name=DATASET_NAME, num_prompts=NUM_PROMPTS, 
                                context_size=CONTEXT_SIZE, batch_size=BATCH_SIZE):
    """Запуск AutoInterp evaluation через SAEBench"""
    from sae_bench.evals.auto_interp.main import run_eval
    from sae_bench.eval_config import AutoInterpEvalConfig
    
    print("Запуск AutoInterp evaluation через SAEBench...")
    
    # Настройка конфигурации
    eval_config = AutoInterpEvalConfig(
        model_name=model_name,
        dataset_name=dataset_name,
        context_size=context_size,
        num_prompts=num_prompts,
        batch_size=batch_size,
        feature_sample_size=len(feature_ids) if feature_ids else 10,  # Количество фичей для интерпретации
        device=str(sae.W_enc.device)
    )
    
    # Если указаны конкретные feature_ids, используем их
    if feature_ids:
        eval_config.feature_sample_size = len(feature_ids)
    
    # Запуск evaluation
    results = run_eval(
        model=model,
        tokenizer=tokenizer,
        sae=sae,
        config=eval_config,
        feature_indices=feature_ids  # Передаем конкретные индексы фичей
    )
    
    print("AutoInterp evaluation успешно завершена!")
    return results

# 5. Сохранение и анализ результатов
def save_and_analyze_results(results, output_dir=OUTPUT_DIR):
    """Сохранение и анализ результатов AutoInterp"""
    import json
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Сохранение сырых результатов
    results_path = os.path.join(output_dir, "autointerp_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Анализ результатов
    print("\n=== Анализ результатов AutoInterp ===")
    if "feature_interpretations" in results:
        interpretations = results["feature_interpretations"]
        print(f"Проинтерпретировано фичей: {len(interpretations)}")
        
        # Вывод топ интерпретаций
        for i, (feature_id, interp) in enumerate(interpretations.items()):
            if i < 5:  # Показать первые 5
                print(f"\nФича {feature_id}:")
                print(f"Описание: {interp.get('description', 'N/A')}")
                print(f"Confidence: {interp.get('confidence', 'N/A')}")
                print(f"Примеры активаций: {len(interp.get('examples', []))}")
    
    print(f"\nПолные результаты сохранены в: {results_path}")
    return results_path

# 6. Основная функция
def main():
    """Основная функция для запуска AutoInterp через SAEBench"""
    print("=== AutoInterp для Qwen1.5-MoE-A2.7B Layer 15 через SAEBench ===")
    
    # 1. Настройка OpenAI API key
    setup_autointerp_environment()
    
    # 2. Загрузка модели
    model, tokenizer, model_name = load_qwen_model()
    
    # 3. Загрузка Custom SAE для SAEBench
    sae = load_custom_sae_for_saebench(
        layer_id=SAE_LAYER_ID,
        feature_ids=FEATURE_IDS_TO_INTERPRET
    )
    
    # 4. Запуск AutoInterp через SAEBench
    results = run_autointerp_with_saebench(
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        sae=sae,
        feature_ids=FEATURE_IDS_TO_INTERPRET
    )
    
    # 5. Сохранение и анализ результатов
    results_path = save_and_analyze_results(results)
    
    print("\n✅ AutoInterp успешно завершен!")
    print(f"Результаты сохранены в: {results_path}")

if __name__ == "__main__":
    main()