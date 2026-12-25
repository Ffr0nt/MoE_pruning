"""
Probing script variant: reuses feature selection from probing_minimal,
but augments training features with cosine distances to class SAE representations.
"""
import os
import argparse
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

# Reuse everything except the training routine from probing_minimal
from archive.scripts.probbing.probing_minimal import (
    compute_top_feature_indices,
    create_mask_for_subset,
    save_json,
)

def _cosine_distance_matrix(tokens: np.ndarray, class_repr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute cosine distance (1 - cosine similarity) between each token vector and each class vector."""
    tokens_norm = tokens / (np.linalg.norm(tokens, axis=1, keepdims=True) + eps)
    class_norm = class_repr / (np.linalg.norm(class_repr, axis=1, keepdims=True) + eps)
    cosine_sim = tokens_norm @ class_norm.T
    return 1.0 - cosine_sim


def train_with_class_sae(
    X_path: str,
    y_path: str,
    sae_index_path: str,
    feature_indices: List[int],
    class_sae_path: str,
    model=None,
    model_name: str = "logistic",
    test_size: float = 0.2,
    random_state: int = 21,
) -> Tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    """Train model on masked features augmented with cosine distances to class SAE vectors."""
    if model is None:
        model = LogisticRegression(max_iter=1000, n_jobs=-1)

    X = np.load(X_path)
    y = np.load(y_path)
    sae_index = np.load(sae_index_path)
    class_repr_full = np.load(class_sae_path)

    if X.ndim != 2:
        raise ValueError("X must be 2D array of shape (n_samples, n_features)")

    if len(sae_index) != X.shape[1]:
        raise ValueError(
            f"SAE_index length ({len(sae_index)}) must match X features ({X.shape[1]})"
        )

    # Mask features
    mask = create_mask_for_subset(sae_index, feature_indices)
    if not mask.any():
        raise ValueError("Mask selects no features")

    X_sub = X[:, mask]
    class_repr = class_repr_full[:, mask]
    if class_repr.ndim != 2:
        raise ValueError("class_sae must be 2D: (num_classes, n_features)")
    if class_repr.shape[1] != X_sub.shape[1]:
        raise ValueError(
            f"class_sae feature dim ({class_repr.shape[1]}) must match masked X dim ({X_sub.shape[1]})"
        )

    # Augment with cosine distances to each class representation
    dist = _cosine_distance_matrix(X_sub, class_repr)
    X_aug = np.hstack([X_sub, dist])

    print(f"  {model_name}: Using {X_sub.shape[1]} masked features + {dist.shape[1]} distance features")

    X_train, X_test, y_train, y_test = train_test_split(
        X_aug, y, test_size=test_size, shuffle=True, stratify=y, random_state=random_state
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


def main():
    parser = argparse.ArgumentParser(description="Probing with class SAE distances")
    parser.add_argument("--top-k", type=int, default=100, help="Top-K features per expert")
    parser.add_argument("--iterate-top-k", action="store_true", help="Iterate top-k from 100 to 10 step 10")
    parser.add_argument("--mean-path", default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_mean.npy", type=str, help="Path to all_experts_mean.npy")
    parser.add_argument("--sum-sq-path", default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_sum_squared.npy", type=str, help="Path to all_experts_sum_squared.npy (for nmd)")
    parser.add_argument("--count-path", default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_count.npy", type=str, help="Path to all_experts_count.npy (for nmd)")
    parser.add_argument("--X-path", default="/home/jovyan/f.zakharov/data/probbing/X.npy", type=str, help="Path to X.npy")
    parser.add_argument("--y-path", default="/home/jovyan/f.zakharov/data/probbing/y.npy", type=str, help="Path to y.npy")
    parser.add_argument("--sae-index-path", default="/home/jovyan/f.zakharov/data/probbing/SAE_index.npy", type=str, help="Path to SAE_index.npy")
    parser.add_argument("--class-sae-path", default="/home/jovyan/f.zakharov/data/probbing/expert_profiles_reduced.npy", type=str, help="Path to class SAE representations (.npy)")
    parser.add_argument("--out-dir", default="/home/jovyan/f.zakharov/data/probbing/reports/linear_distnce_nmd", type=str, help="Output directory for reports and indices")
    args = parser.parse_args()

    top_k_list = list(range(90,20,-10)) if args.iterate_top_k else [args.top_k]

    models_config = [
        ("logistic", LogisticRegression(max_iter=1000, n_jobs=-1)),
    ]

    for top_k in top_k_list:
        print(f"\n{'='*60}")
        print(f"Processing top-{top_k} features")
        print(f"{'='*60}")

        feature_indices = compute_top_feature_indices(
            mean_path=args.mean_path,
            sum_sq_path=args.sum_sq_path,
            count_path=args.count_path,
            top_k=top_k,
            metric="nmd",
        )
        print(f"Found {len(feature_indices)} unique indices")

        for model_name, model in models_config:
            print(f"\nTraining {model_name.upper()}...")
            _, _, metrics, mask = train_with_class_sae(
                X_path=args.X_path,
                y_path=args.y_path,
                sae_index_path=args.sae_index_path,
                feature_indices=feature_indices,
                class_sae_path=args.class_sae_path,
                model=model,
                model_name=model_name,
            )

            reports_dir = os.path.join(args.out_dir, "reports")
            report_path = os.path.join(reports_dir, f"{top_k}_{model_name}.json")
            save_json(metrics, report_path)

            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Macro F1: {metrics['macro_f1']:.4f}")
            print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
            print(f"  Saved to: {report_path}")

    print(f"\n{'='*60}")
    print("All models trained and saved!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
