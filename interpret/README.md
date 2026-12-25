# Delphi SAE Interpret CLI

CLI for end-to-end interpretation of SAE features with Delphi across multiple LLM layers in one run.

## What this script does

1. Loads a base model from Hugging Face via --model-id
2. Loads SAE from Hugging Face or local path via --sae-repo-id
3. Reads layer-to-feature mapping from YAML via --layers-indices-yaml
4. Builds activation cache only for selected features per layer
5. Runs Delphi interpretation and scoring layer by layer
6. Saves aggregated summary in summary.json

## Input format (YAML)

The file passed to --layers-indices-yaml must be a mapping:

- key: layer number (15) or hookpoint string (layers.15)
- value: list of integer feature indices

Example:

```yaml
15: [12, 104, 268]
16:
  - 7
  - 88
"layers.20": [3, 9]
```

Validation rules:

- mapping must be non-empty
- all indices must be integers >= 0
- duplicates are removed
- empty list for any layer is invalid

## Output layout

- OUTPUT_DIR/latents/ - cached latent activations
- OUTPUT_DIR/explanations/ - explanation files per hookpoint/latent
- OUTPUT_DIR/scores/ - scorer outputs
- OUTPUT_DIR/summary.json - aggregated status by layer and feature

## Requirements

- Python env with delphi, transformers, torch
- Access to HF model/SAE repos
- pyyaml package for YAML input parsing
- For --explainer-provider openrouter: OPENROUTER_API_KEY

Important caveat for this Delphi build:

- Some environments still require vllm import because delphi clients import Offline on module init.
- If runtime fails with ModuleNotFoundError: vllm, install vllm or patch Delphi package imports.

Optional:

- HF_TOKEN env var, or pass --hf-token

## Quick start

```bash
python interpret/delphi_interpret_cli.py \
  --model-id Qwen/Qwen1.5-MoE-A2.7B \
  --sae-repo-id ffront/moe_intrepebility_1 \
  --layers-indices-yaml interpret/layers_indices.yaml \
  --output-dir results/interpret_cli_run \
  --explainer-provider openrouter \
  --explainer-model openai/gpt-4o-mini
```

## Useful flags

- --resume: skip indices that already have explanation files
- --skip-cache-if-exists: reuse existing latents cache if present
- --dry-run: print resolved config and exit
- --device auto|cuda|mps|cpu: force runtime device
- --quiet: reduce console output

## Optional dataset/cache tuning

- --dataset-repo, --dataset-split, --dataset-name, --dataset-column
- --batch-size, --cache-ctx-len, --n-tokens, --n-splits

## Optional interpretation tuning

- --example-ctx-len, --min-examples, --n-non-activating
- --non-activating-source random|neighbours|FAISS
- --n-examples-train, --n-examples-test, --n-quantiles, --train-type
- --scorers fuzz|detection|simulation
- --pipeline-num-proc, --num-gpus

## Dry run example

```bash
python interpret/delphi_interpret_cli.py \
  --model-id Qwen/Qwen1.5-MoE-A2.7B \
  --sae-repo-id ffront/moe_intrepebility_1 \
  --layers-indices-yaml interpret/layers_indices.yaml \
  --dry-run
```

## Troubleshooting

- OPENROUTER_API_KEY is required
  - export OPENROUTER_API_KEY=...
  - or use --explainer-provider offline

- Missing dependency: pyyaml
  - pip install pyyaml

- Feature index out of range for SAE
  - ensure layer/hookpoint and indices correspond to selected SAE

- Requested hookpoint not resolved
  - check that YAML keys match hookpoints supported by the SAE for this model
