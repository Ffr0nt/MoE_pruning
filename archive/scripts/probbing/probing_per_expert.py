"""
Per-expert probing script: Train logistic regression for each expert separately.

Steps:
- Load required arrays (X, y, means, sum of squares, counts)
- For each expert:
  - Get top-N important features using NMD metric (from all available features)
  - Create balanced dataset: all tokens assigned to this expert + equal number of tokens from other experts
  - Train Logistic Regression on selected features
  - Save report JSON with metrics

Usage:
    python scripts/probing_per_expert.py \
        --mean-path /home/jovyan/f.zakharov/data/merged_statistics/all_experts_mean.npy \
        --sum-sq-path /home/jovyan/f.zakharov/data/merged_statistics/all_experts_sum_squared.npy \
        --count-path /home/jovyan/f.zakharov/data/merged_statistics/all_experts_count.npy \
        --X-path /home/jovyan/f.zakharov/data/probbing/X.npy \
        --y-path /home/jovyan/f.zakharov/data/probbing/y.npy \
        --sae-index-path /home/jovyan/f.zakharov/data/probbing/SAE_index.npy \
        --out-dir data/probbing/per_expert

Notes:
- The script trains separate models for each expert (binary classification: expert vs others)
- Features are selected using NMD metric from all available features
- Training data is balanced: equal number of positive (expert) and negative (others) examples
"""

import os
import json
import argparse
from typing import List, Tuple, Dict
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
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

from archive.scripts.statistics_funcs import calculate_normalized_mean_difference


def compute_nmd_scores(
    mean_path: str,
    sum_sq_path: str,
    count_path: str,
) -> np.ndarray:
    """Compute NMD (Normalized Mean Difference) scores for all experts and features.
    
    Returns:
        nmd_scores: Array of shape (num_experts, num_latents) with NMD values
    """
    mean_act = np.load(mean_path)  # shape: (num_experts, num_latents)
    sum_sq = np.load(sum_sq_path)  # shape: (num_experts, num_latents)
    count = np.load(count_path)    # shape: (num_experts,)
    
    nmd_scores = calculate_normalized_mean_difference(mean_act, sum_sq, count)
    return nmd_scores


def get_top_features_for_expert(
    expert_id: int,
    nmd_scores: np.ndarray,
    top_n: int,
) -> List[int]:
    """Select top-N features for an expert based on NMD scores.
    
    Args:
        expert_id: ID of the expert
        nmd_scores: Array of shape (num_experts, num_latents) with NMD values
        top_n: Number of top features to select
    
    Returns:
        List of top-N feature indices with highest NMD scores
    """
    # Get NMD scores for this expert (all features)
    expert_scores = nmd_scores[expert_id]
    
    # Get indices that would sort the scores in descending order
    sorted_indices = np.argsort(-expert_scores)  # Negative for descending order
    
    # Select top-N features
    top_features = sorted_indices[:top_n].tolist()
    
    return top_features


def create_balanced_dataset(
    X: np.ndarray,
    y: np.ndarray,
    expert_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create balanced binary dataset for expert classification.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Labels array of shape (n_samples,) containing expert IDs
        expert_id: ID of the target expert
    
    Returns:
        (X_balanced, y_balanced) with balanced positive (expert_id) and negative (others) examples
    """
    # Find indices for positive (expert_id) and negative (others) examples
    positive_idx = np.where(y == expert_id)[0]
    negative_idx = np.where(y != expert_id)[0]
    
    # Balance the dataset: take min count of both classes
    min_count = min(len(positive_idx), len(negative_idx))
    
    # Randomly select min_count examples from each class
    positive_selected = np.random.choice(positive_idx, size=min_count, replace=False)
    negative_selected = np.random.choice(negative_idx, size=min_count, replace=False)
    
    # Combine and create balanced dataset
    balanced_indices = np.concatenate([positive_selected, negative_selected])
    X_balanced = X[balanced_indices]
    y_balanced = np.concatenate([
        np.ones(min_count, dtype=int),  # 1 for expert_id
        np.zeros(min_count, dtype=int)  # 0 for others
    ])
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(balanced_indices))
    X_balanced = X_balanced[shuffle_idx]
    y_balanced = y_balanced[shuffle_idx]
    
    return X_balanced, y_balanced


def create_mask_for_subset(
    sae_index: np.ndarray,
    subset_indices: List[int],
) -> np.ndarray:
    """Create boolean mask for subset_indices within sae_index.
    
    Args:
        sae_index: Array of indices (e.g., top-100 SAE feature indices)
        subset_indices: List of indices to select
    
    Returns:
        Boolean mask where True indicates selected features
    """
    mask = np.isin(sae_index, subset_indices)
    return mask


def train_logreg_for_expert(
    X: np.ndarray,
    y: np.ndarray,
    sae_index: np.ndarray,
    expert_id: int,
    feature_indices: List[int],
    test_size: float = 0.2,
    random_state: int = 21,
) -> Tuple[dict, int]:
    """Train logistic regression for expert vs others classification.
    
    Args:
        X: Feature matrix
        y: Labels (expert IDs)
        sae_index: Array of feature indices in X
        expert_id: Target expert ID
        feature_indices: List of feature indices to use
        test_size: Test set fraction
        random_state: Random seed
    
    Returns:
        (metrics dict, num_features_used)
    """
    # Create balanced dataset
    X_balanced, y_balanced = create_balanced_dataset(X, y, expert_id)
    
    # Create mask for selected features
    mask = create_mask_for_subset(sae_index, feature_indices)
    
    if not mask.any():
        return None, 0
    
    # Apply mask to select features
    X_sub = X_balanced[:, mask]
    num_features_used = mask.sum()
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_sub, y_balanced, test_size=test_size, shuffle=True, stratify=y_balanced, 
        random_state=random_state
    )
    
    # Train model
    model = LogisticRegression(max_iter=1000, n_jobs=-1, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Compute metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "micro_f1": float(f1_score(y_test, y_pred, average="micro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "num_features_used": int(num_features_used),
        "num_samples": int(len(X_balanced)),
    }
    
    return metrics, num_features_used


def save_json(obj, path: str) -> None:
    """Save object to JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Per-expert probing workflow: train logistic regression for each expert"
    )
    parser.add_argument(
        "--top-n-values",
        type=int,
        nargs="+",
        default=list(range(100,20,-10))+list(range(20,0,-1)),
        help="List of top-N feature counts to iterate over"
    )
    parser.add_argument(
        "--mean-path",
        default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_mean.npy",
        type=str,
        help="Path to all_experts_mean.npy"
    )
    parser.add_argument(
        "--sum-sq-path",
        default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_sum_squared.npy",
        type=str,
        help="Path to all_experts_sum_squared.npy"
    )
    parser.add_argument(
        "--count-path",
        default="/home/jovyan/f.zakharov/data/merged_statistics/all_experts_count.npy",
        type=str,
        help="Path to all_experts_count.npy"
    )
    parser.add_argument(
        "--X-path",
        default="/home/jovyan/f.zakharov/data/probbing/X.npy",
        type=str,
        help="Path to X.npy"
    )
    parser.add_argument(
        "--y-path",
        default="/home/jovyan/f.zakharov/data/probbing/y.npy",
        type=str,
        help="Path to y.npy"
    )
    parser.add_argument(
        "--sae-index-path",
        default="/home/jovyan/f.zakharov/data/probbing/SAE_index.npy",
        type=str,
        help="Path to SAE_index.npy"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/probbing/per_expert",
        help="Output directory for reports"
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=21,
        help="Random seed for reproducibility"
    )

    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.random_seed)
    
    print("=" * 80)
    print("PER-EXPERT PROBING WORKFLOW")
    print("=" * 80)
    
    # Load data
    print("\nLoading data...")
    X = np.load(args.X_path)
    y = np.load(args.y_path)
    sae_index = np.load(args.sae_index_path)
    
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  SAE_index shape: {sae_index.shape}")
    print(f"  Unique experts in y: {np.unique(y)}")
    
    # Compute NMD scores
    print("\nComputing NMD scores...")
    nmd_scores = compute_nmd_scores(args.mean_path, args.sum_sq_path, args.count_path)
    print(f"  NMD scores shape: {nmd_scores.shape}")
    
    # Get list of all experts from labels
    unique_experts = np.unique(y)
    print(f"\nFound {len(unique_experts)} experts in dataset")
    
    # Main loop: iterate over experts and top-N values
    print(f"\n{'='*80}")
    print(f"Training models for each expert")
    print(f"{'='*80}")
    
    # Create summary statistics
    summary_stats = {}
    
    for expert_id in sorted(unique_experts):
        print(f"\n{'─'*80}")
        print(f"Expert {expert_id}")
        print(f"  Tokens assigned to expert: {(y == expert_id).sum()}")
        
        # Skip experts with very few tokens
        if (y == expert_id).sum() < 10:
            print(f"  SKIPPED: insufficient tokens")
            continue
        
        summary_stats[expert_id] = {}
        
        # Iterate over top-N values
        for top_n in sorted(args.top_n_values):
            print(f"\n  Top-{top_n}:")
            
            # Get top features for this expert
            top_features = get_top_features_for_expert(
                expert_id, nmd_scores, top_n
            )
            
            # Train model
            try:
                metrics, num_features = train_logreg_for_expert(
                    X, y, sae_index, expert_id, top_features, random_state=args.random_seed
                )
                
                if metrics is None:
                    print(f"    FAILED: Could not create valid feature subset")
                    continue
                
                # Save report
                report_dir = os.path.join(args.out_dir, f"expert_{expert_id}")
                report_path = os.path.join(report_dir, f"top_{top_n}.json")
                save_json(metrics, report_path)
                
                # Store in summary
                summary_stats[expert_id][top_n] = {
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "num_features_used": metrics["num_features_used"],
                }
                
                print(f"    Accuracy: {metrics['accuracy']:.4f}")
                print(f"    Macro F1: {metrics['macro_f1']:.4f}")
                print(f"    Features used: {num_features}")
                
            except Exception as e:
                print(f"    ERROR: {str(e)}")
                continue
    
    # Save summary statistics
    summary_path = os.path.join(args.out_dir, "summary.json")
    save_json(summary_stats, summary_path)
    
    print(f"\n{'='*80}")
    print("Per-expert training completed!")
    print(f"Results saved to: {args.out_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
