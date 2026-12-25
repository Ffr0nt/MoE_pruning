# sae-moe

ACL draft *SAE-Based Representations for MoE Experts*: represent Qwen1.5-MoE experts in SAE feature space, cluster them, prune by semantic redundancy.

**Isolation.** `main` tracks `MoE_pruning` `master`. All new work stays on `feat/import-legacy` (or a branch cut from it). Secrets live in `.env` (gitignored).

## Layout

| path | what |
|---|---|
| `paper/` | ACL LaTeX, figures, bib (from `SAE_MoE.zip`) |
| `pruning/` | collect → profile → cluster → pruning_choice |
| `interpret/` | Delphi CLI for SAE feature explanations |
| `scoring/` | lm-eval launchers and task YAMLs |
| `analytics/` | clustering / post-hoc notebooks |
| `archive/sae_training_sparsify/` | TopK SAE training via `eai-sparsify` |
| `archive/sae_training/` | per-expert aggregation and feature-id maps |
| `archive/scripts/` | earlier probing / collection scripts |
| `archive/hf_pruned_wrapper/` | HF `trust_remote_code` wrapper that masks experts at routing |

Weights, `.npy` activations, and eval dumps are **not** in git. They live locally under `~/Desktop/projects/masters diploma/diploma/` and on the cluster at `~/f.zakharov/.sae_moe_archive/`. See `NOTES.md`.

## Experiment (as run)

- Model: `Qwen/Qwen1.5-MoE-A2.7B` (60 experts / layer, layers 12–23)
- SAE: TopK, `k=100`, expansion 32, SlimPajama-6B, seed 21 → `ffront/moe_intrepebility_1`
- Paper layer in the draft: 15
- Pruning: load filter + HDBSCAN cluster collapse vs load-only baseline
- Eval: FinQA, GSM8K, MMLU, PubMedQA, HumanEval, MBPP

## Setup

```bash
cd ~/Desktop/disser/sae-moe
git checkout feat/import-legacy
uv sync
cp .env.example .env   # tokens and proxy; never commit .env
```

Structural checks on Mac: `TORCH_DEVICE=meta`. Training, collection, and lm-eval on the cluster, GPU only when you start the job.

```bash
python -m pruning.main --stage collect
python -m pruning.main --stage profile
python -m pruning.main --stage cluster
python -m pruning.main --stage pruning_choice
```

Old pruning-only GitHub repo: `https://github.com/Ffr0nt/MoE_pruning.git`. This tree is a fresh umbrella (paper + training + analytics + pruning), not a continuation of that history.
