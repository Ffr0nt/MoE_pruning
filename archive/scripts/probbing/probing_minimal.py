"""
Minimal probing script based on the "Probbing" section in analytics/post_analytics.ipynb.

Steps:
- Load required arrays (means, sum of squares, counts)
- Use imported function to find N important features
- Train Logistic Regression on selected feature subset (as in notebook)
- Save report JSON in the same format as the notebook

Usage:
    python scripts/probing_minimal.py --top-k 100 \
        --mean-path /path/to/all_experts_mean.npy \
        --sum-sq-path /path/to/all_experts_sum_squared.npy \
        --count-path /path/to/all_experts_count.npy \
        --X-path /path/to/X.npy \
        --y-path /path/to/y.npy \
        --out-dir data/probbing

Notes:
- The original notebook uses LogisticRegression (classification). We follow the same.
- The report format matches the notebook keys and structure.
"""

import os
import json
import argparse
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

# Allow imports from the local scripts package when run from repo root
import sys
repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.append(os.path.join(repo_root, "scripts"))

from archive.scripts.statistics_funcs import (
    calculate_fold_change,
    calculate_normalized_mean_difference,
    get_specific_features,
)


def compute_top_feature_indices(
    mean_path: str,
    sum_sq_path: str,
    count_path: str,
    top_k: int,
    metric: str = "nmd",  # "nmd" (normalized mean difference) or "fold_change"
) -> List[int]:
    """Compute unique top-k feature indices across experts using the chosen metric."""
    mean_act = np.load(mean_path)  # shape: (num_experts, num_latents)
    if metric == "nmd":
        sum_sq = np.load(sum_sq_path)  # shape: (num_experts, num_latents)
        count = np.load(count_path)    # shape: (num_experts,)
        scores = calculate_normalized_mean_difference(mean_act, sum_sq, count)
    elif metric == "fold_change":
        scores = calculate_fold_change(mean_act)
    else:
        raise ValueError("metric must be 'nmd' or 'fold_change'")

    # Collect top_k per expert
    top_per_expert = get_specific_features(scores, top_k=top_k)

    # Stack all indices from all experts and take unique
    indices_all = []
    for _, (idxs, _scores) in top_per_expert.items():
        indices_all.extend(idxs.tolist())
    unique_indices = sorted(set(int(i) for i in indices_all))
    return unique_indices


def create_mask_for_subset(
    sae_index: np.ndarray,
    subset_indices: List[int],
) -> np.ndarray:
    """
    Create boolean mask for subset_indices within sae_index.
    Uses np.isin to find which positions in sae_index match subset_indices.
    
    Args:
        sae_index: Array of indices (e.g., top-100 SAE feature indices)
        subset_indices: List of indices to select (e.g., top-N from full 32768 space)
    
    Returns:
        Boolean mask of length len(sae_index), True where sae_index matches subset_indices
    """
    mask = np.isin(sae_index, subset_indices)
    return mask


def train_logreg_on_features(
    X_path: str,
    y_path: str,
    sae_index_path: str,
    feature_indices: List[int],
    model=None,
    model_name: str = "logistic",
    test_size: float = 0.2,
    random_state: int = 21,
) -> Tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    """Train model on selected feature columns using mask.
    
    Args:
        X_path: Path to X.npy
        y_path: Path to y.npy
        sae_index_path: Path to SAE_index.npy
        feature_indices: List of feature indices to select
        model: sklearn model instance (default: LogisticRegression)
        model_name: Name of the model for logging
        test_size: Test set fraction
        random_state: Random seed
    
    Returns:
        (y_test, y_pred, metrics, mask)
    """
    if model is None:
        model = LogisticRegression(max_iter=1000, n_jobs=-1)
    
    X = np.load(X_path)
    y = np.load(y_path)
    sae_index = np.load(sae_index_path)

    if X.ndim != 2:
        raise ValueError("X must be 2D array of shape (n_samples, n_features)")
    
    if len(sae_index) != X.shape[1]:
        raise ValueError(
            f"SAE_index length ({len(sae_index)}) must match X features ({X.shape[1]})"
        )

    # Create mask for selected features within sae_index
    mask = create_mask_for_subset(sae_index, feature_indices)
    
    if not mask.any():
        raise ValueError("Mask selects no features")
    
    # Apply mask to select features
    X_sub = X[:, mask]
    
    print(f"  {model_name}: Using {mask.sum()} features out of {len(mask)} available")

    X_train, X_test, y_train, y_test = train_test_split(
        X_sub, y, test_size=test_size, shuffle=True, stratify=y, random_state=random_state
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "micro_f1": float(f1_score(y_test, y_pred, average="micro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    return y_test, y_pred, metrics, mask


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def main():
    parser = argparse.ArgumentParser(description="Minimal probing workflow with multiple models")
    parser.add_argument("--top-k", type=int, default=100, help="Top-K features per expert (if not iterating)")
    parser.add_argument("--iterate-top-k", action="store_true", default=True,
                        help="Iterate top-k from 100 to 10 with step 10 (default: True)")
    parser.add_argument("--metric", type=str, default="fold_change", choices=["nmd", "fold_change"],
                        help="Specificity metric to use")
    parser.add_argument("--mean-path", default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_mean.npy", type=str,
                        help="Path to all_experts_mean.npy")
    parser.add_argument("--sum-sq-path", default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_sum_squared.npy", type=str,
                        help="Path to all_experts_sum_squared.npy (required for nmd)")
    parser.add_argument("--count-path",default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_count.npy",  type=str,
                        help="Path to all_experts_count.npy (required for nmd)")
    parser.add_argument("--X-path",default="/home/jovyan/f.zakharov/data/probbing/X.npy", type=str,  help="Path to X.npy")
    parser.add_argument("--y-path", default="/home/jovyan/f.zakharov/data/probbing/y.npy",type=str, help="Path to y.npy")
    parser.add_argument("--sae-index-path", default="/home/jovyan/f.zakharov/data/probbing/SAE_index.npy", type=str,
                        help="Path to SAE_index.npy (top-100 feature indices)")
    parser.add_argument("--out-dir", type=str, default="/home/jovyan/f.zakharov/data/probbing/reports/fold_change",
                        help="Output directory for indices and reports")

    args = parser.parse_args()

    # Compute top feature indices
    if args.metric == "nmd" and (args.sum_sq_path is None or args.count_path is None):
        raise ValueError("--sum-sq-path and --count-path are required when metric='nmd'")

    # List of top-k values to iterate
    if args.iterate_top_k:
        top_k_list = list(range(1, 0, -1))  # [100, 90, 80, ..., 10]
    else:
        top_k_list = [args.top_k]

    # Models to train
    models_config = [
        ("logistic", LogisticRegression(max_iter=1000, n_jobs=-1)),
        # ("gbm", GradientBoostingClassifier(n_estimators=100, random_state=21, n_iter_no_change=5)),
        # ("rf", RandomForestClassifier(n_estimators=100, random_state=21, n_jobs=-1)),
    ]

    print(f"Computing features using {args.metric} metric...")
    
    # Main loop over top-k values
    for top_k in top_k_list:
        print(f"\n{'='*60}")
        print(f"Processing top-{top_k} features")
        print(f"{'='*60}")
        
        # Compute indices once per top-k
        feature_indices = compute_top_feature_indices(
            mean_path=args.mean_path,
            sum_sq_path=args.sum_sq_path or "",
            count_path=args.count_path or "",
            top_k=top_k,
            metric=args.metric,
        )
        print(f"Found {len(feature_indices)} unique indices")

        # Train each model
        for model_name, model in models_config:
            print(f"\nTraining {model_name.upper()}...")
            _, _, metrics, mask = train_logreg_on_features(
                X_path=args.X_path,
                y_path=args.y_path,
                sae_index_path=args.sae_index_path,
                feature_indices=feature_indices,
                model=model,
                model_name=model_name,
            )

            # Save report with model prefix
            reports_dir = os.path.join(args.out_dir, "reports")
            report_path = os.path.join(reports_dir, f"{top_k}_{model_name}.json")
            save_json(metrics, report_path)

            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Macro F1: {metrics['macro_f1']:.4f}")
            print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
            print(f"  Saved to: {report_path}")

        # Save mask and indices once per top-k (same for all models)
        indices_dir = os.path.join(args.out_dir, "indices")
        mask_path = os.path.join(indices_dir, f"mask_{top_k}.npy")
        indices_path = os.path.join(indices_dir, f"unique_indices_{top_k}.json")
        save_json(feature_indices, indices_path)
        np.save(mask_path, mask)
        
    print(f"\n{'='*60}")
    print("All models trained and saved!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
