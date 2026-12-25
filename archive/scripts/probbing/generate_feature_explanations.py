from pathlib import Path as _EnvPath
import sys as _env_sys
for _env_parent in _EnvPath(__file__).resolve().parents:
    if (_env_parent / "load_env.py").is_file():
        _env_sys.path.insert(0, str(_env_parent))
        break
import load_env  # noqa: E402
import os
import json
import numpy as np
import asyncio
from pathlib import Path
import numpy as np
import httpx


# from delphi import logger
from delphi.pipeline import Pipeline, process_wrapper
from delphi.explainers import DefaultExplainer
from delphi.clients import OpenRouter
from delphi.latents import LatentRecord, Latent, ActivatingExample


DATA_PATH = "/home/jovyan/f.zakharov/delphi_data/delphi_feature_contexts.npy"
OUT_DIR = "/home/jovyan/f.zakharov/delphi_data/explanations"
proxy_url = load_env.proxy_url()

TOP_K = 25
MODEL_NAME = "gpt-4o-mini"

OPENROUTER_API_KEY = os.environ["OPEN_ROUTER_API_KEY"]
N_PROCESSES = 1

MISSED_IDS_PATH = "/home/jovyan/f.zakharov/exp_1/features_ids/missed_ides.json"

with open(MISSED_IDS_PATH, "r") as f:
    MISSED_FEATURE_IDS = set(json.load(f))


import torch
import numpy as np
from typing import Generator
from transformers import PreTrainedTokenizer
from delphi.latents.latents import Latent, LatentRecord, ActivatingExample


class PrecomputedSAELoader:
    def __init__(
        self,
        data_path: str,
        top_k: int,
        tokenizer: PreTrainedTokenizer,
        allowed_feature_ids: set[int],
        max_length: int = 1048,
    ):
        self.data = np.load(data_path, allow_pickle=True).item()
        self.top_k = top_k
        self.tokenizer = tokenizer
        self.allowed_feature_ids = allowed_feature_ids
        self.max_length = max_length

    def __call__(self) -> Generator[LatentRecord, None, None]:
        for feature_id, examples in self.data.items():

            feature_id = int(feature_id)

            # --- КЛЮЧЕВАЯ ФИЛЬТРАЦИЯ ---
            if feature_id not in self.allowed_feature_ids:
                continue

            if not examples:
                continue

            latent = Latent(
                module_name="custom_sae",
                latent_index=feature_id,
            )

            top_examples = sorted(
                examples, key=lambda x: x["activation"], reverse=True
            )[:self.top_k]

            activating_examples = []

            for ex in top_examples:
                if ex["position"] >= self.max_length:
                    continue

                text = ex["text"]
                activation_value = ex["activation"]

                enc = self.tokenizer(
                    text,
                    truncation=True,
                    max_length=self.max_length,
                    return_attention_mask=False,
                    return_tensors="pt",
                )

                token_ids = enc["input_ids"].squeeze(0).tolist()
                str_tokens = [
                    self.tokenizer.decode([tid], clean_up_tokenization_spaces=False)
                    for tid in token_ids
                ]

                activations = torch.zeros(len(token_ids))
                activations[ex["position"]] = activation_value

                normalized_activations = torch.zeros(len(token_ids))
                normalized_activations[ex["position"]] = 10

                activating_examples.append(
                    ActivatingExample(
                        tokens=token_ids,
                        activations=activations,
                        str_tokens=str_tokens,
                        normalized_activations=normalized_activations,
                    )
                )

            if not activating_examples:
                continue

            yield LatentRecord(
                latent=latent,
                examples=activating_examples,
                not_active=[],
            )



# /////

from transformers import AutoTokenizer
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
print(f"Будет интерпретировано фичей: {len(MISSED_FEATURE_IDS)}")

loader = PrecomputedSAELoader(
    DATA_PATH,
    TOP_K,
    tokenizer,
    allowed_feature_ids=MISSED_FEATURE_IDS,
)


async_client = httpx.AsyncClient(proxy=proxy_url, timeout=httpx.Timeout(60.0))

# Создаём OpenRouter клиента
client = OpenRouter(
    model=MODEL_NAME,
    api_key=os.environ.get("OPEN_ROUTER_API_KEY"),
)
client.client = async_client


explainer = DefaultExplainer(
    client=client,
)


# postprocess функция для сохранения объяснений
def explainer_postprocess(result):
    out_path = Path(OUT_DIR) / f"{result.record.latent.latent_index}.txt"
    # print(result)
    with open(out_path, "w") as f:
        f.write(result.explanation)
    return result

explainer_pipe = process_wrapper(
    explainer,
    postprocess=explainer_postprocess,
)


pipeline = Pipeline(
    loader,
    explainer_pipe,
)

import asyncio 

asyncio.run(pipeline.run(1))