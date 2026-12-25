# Inventory of SAE-MoE traces

Imported 25.12.2026 onto `feat/import-legacy`. Sources were not deleted.

## Paper

- Zip: `/Users/fedor/Desktop/SAE_MoE.zip` → `paper/`
- PDF copy: `~/Desktop/память_моя.память/SAE_MoE.pdf`
- Claim in the abstract: SAE expert vectors ≈ 0.8 cosine with routing importance; SAE-guided pruning keeps up to 2× FinQA and 4× GSM8K vs load baseline at the same removal budget.
- ARR 2026 May Submission 13449 (ответы рецензентам): `paper/arr-2026-may.md`

## Code that landed here

| here | from |
|---|---|
| `pruning/` | `~/Desktop/projects/masters diploma/diploma/pruning` (newer than the server git copy: random-cluster sweep utils) plus `convert_pruning_plan.py` / `update_ratio_in_config.py` / `script.sh` from the server archive |
| `interpret/` | diploma `interpret/` |
| `scoring/` | diploma `scoring/` (scripts + `base_tasks/`, not `results/`) |
| `analytics/` | `clustering.ipynb`, `post_analytics.ipynb`, `unique_features_per_expert.json` |
| `archive/sae_training_sparsify/` | server `.sae_moe_archive/archive/sae_trainig_2/` (typo in the original folder name) |
| `archive/sae_training/` | server aggregation + `features_ids/` |
| `archive/scripts/`, `archive/interpret/` | diploma `archive/` |
| `archive/hf_pruned_wrapper/` | diploma `archive/HF/` → Hub `ffront/qwen1_5_moe_pruned` |

Secrets (`HF_TOKEN`, `OPENROUTER_API_KEY`, proxy) live in repo-root `.env` (gitignored). Launchers load it via `load_env.py` / `scripts/load_env.sh`. Rotate the old Hugging Face and OpenRouter keys: they were hardcoded in diploma scripts and still sit in those copies.

## Left on disk (not in git)

### Mac — `~/Desktop/projects/masters diploma/diploma/`

- `data/` (~3.3G): SAE weights, merged expert statistics, clustering arrays, Delphi dumps
- `analytics/data/`: `top500_ratio.npz`, probing `X.npy` / `y.npy` / `SAE_index.npy`
- `pruning/data/` (~12M): collection / cluster / plan artifacts
- `scoring/results/` (~13M): lm-eval JSON for FinQA / GSM8K / MMLU / PubMedQA / HumanEval / MBPP removal sweeps
- `pruning/.git` still tracks `Ffr0nt/MoE_pruning` (`master`, also `expert-pruning`)

### Cluster — `~/f.zakharov/.sae_moe_archive/` (snapshot 31.07.2026)

- `archive/sae_trainig_2/checkpoints/Qwen1.5_SlimPajama_6B/layers.{12..23}/sae.safetensors` plus optimizer `state.pt`
- `archive/sae_trainig_2/checkpoints_2/` — SAELens-format `sae_weights.safetensors`
- `archive/sae_trainig_2/tensorboard/sparsify/Qwen1.5_SlimPajama_6B/`
- `archive/sae_training/sae_distributions_data/*.npy`, `raw_data/all_gate_logits.npy`
- `data/` — collection, probing, `sae_leans_wieghts`, eval PNGs used in the paper
- `scoring/results/`
- `pruning/` — older git checkout (`master` / `local` / `temp`)
- `zakh_env/` — old venv, do not reuse; new clones use `uv` inside this repo
- `~/f.zakharov/test_file.ipynb` — leftover notebook next to the archive

Hub copies of the trained SAE: `ffront/moe_intrepebility_1`.

## Training recipe (do not start on GPU from the assistant)

From `archive/sae_training_sparsify/run_train.sh` / `train_config.json`:

- `eai-sparsify` TopK SAE, FVU loss, Adam
- model `Qwen/Qwen1.5-MoE-A2.7B`, data `DKYoon/SlimPajama-6B`, `ctx_len=1024`
- `k=100`, `expansion_factor=32`, `batch_size=8`, `max_examples=4000000`
- layers 12–23, `shuffle_seed=21`, `save_every=2500`
- 2-proc `torch.distributed.run` on CUDA 6,7 in the original run
- wandb patched to TensorBoard in `tb_wrapped_sae_train.py`

`cfg.layers.15.json`: `d_in=2048`, TopK, expansion 32, k=100. Layer 15 is the layer used in the paper plots.

## Analytics notebooks

- `analytics/clustering.ipynb` — PCA + HDBSCAN / k-means quality, seed 21, originally loaded `all_experts_mean.npy`
- `analytics/post_analytics.ipynb` — eval curves vs removal budget (the FinQA / GSM8K figures)
- `archive/sae_training/sae_distribution.ipynb` — latent histograms after collection

Paths inside notebooks still point at `/Users/fedor/Desktop/diploma/...` or `/home/jovyan/f.zakharov/...`. Point them at local `data/` or the server archive when re-running.
