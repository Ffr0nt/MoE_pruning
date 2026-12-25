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
import httpx
from openai import OpenAI, AsyncOpenAI
import json

# === Константы ===
MODEL_NAME = "Qwen/Qwen1.5-MoE-A2.7B"
SAE_REPO_ID = "ffront/moe_sae_leans"
SAE_LAYER_ID = "layers.15"
SAE_WEIGHTS_FILENAME = "sae_weights.safetensors"
FEATURES_NUMS_PATH = "/home/jovyan/f.zakharov/exp_1/features_ids/centered_low_criteria_feature_ids.json"
FEATURE_IDS_TO_INTERPRET = json.load(open(FEATURES_NUMS_PATH, "r"))
NUM_PROMPTS = 50
CONTEXT_SIZE = 128
BATCH_SIZE = 4
OUTPUT_DIR = "autointerp_results"
RANDOM_SEED = 21

# === Настройки окружения ===



# === Настройки железа ===

# ограничивай переменные для запуска
# CUDA_VISIBLE_DEVICES=6 python exp_1_interpter/sae_interpret_2.py
# CUDA_VISIBLE_DEVICES="" python exp_1_interpter/sae_interpret_2.py
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# === Setup OpenRouter с прокси ===
def setup_openrouter_clients():
    client_kwargs = {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": os.environ.get('OPEN_ROUTER_API_KEY').strip(),
    }
    client_kwargs_async = client_kwargs.copy()

    if os.environ.get("PROXY_USER"):
        proxy_url = load_env.proxy_url()
        client_kwargs["http_client"] = httpx.Client(proxy=proxy_url)
        client_kwargs_async["http_client"] = httpx.AsyncClient(proxy=proxy_url)

    sync_client = OpenAI(**client_kwargs)
    async_client = AsyncOpenAI(**client_kwargs_async)

    print("OpenRouter API key и клиенты с прокси настроены")
    return sync_client, async_client

# === Запуск AutoInterp через SAE Bench ===
def run_autointerp(feature_ids=None):
    from sae_bench.evals.autointerp.eval_config import AutoInterpEvalConfig
    from sae_bench.evals.autointerp.main import run_eval

    cfg = AutoInterpEvalConfig( 
        model_name=MODEL_NAME,
        n_latents=None, 
        hook_layer=15,
        hook_name=SAE_LAYER_ID,
        override_latents=feature_ids,
        llm_dtype="bfloat16",
        llm_batch_size=BATCH_SIZE,
        seed=RANDOM_SEED

        )

    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)
    save_logs_path = output_path / "logs.txt"

    results = run_eval(
        cfg,
        selected_saes=[(SAE_REPO_ID, SAE_LAYER_ID)],
        device=str(device),
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        output_path=str(output_path),
        save_logs_path=str(save_logs_path)
    )

    print("AutoInterp завершен")
    return results

# === Сохранение результатов ===
def save_results(results):
    import json
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    results_path = Path(OUTPUT_DIR) / "autointerp_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Результаты сохранены в {results_path}")
    return results_path

# === Основная функция ===
def main():
    # setup_openrouter_clients()
    results = run_autointerp(feature_ids=FEATURE_IDS_TO_INTERPRET)
    save_results(results)

if __name__ == "__main__":
    main()