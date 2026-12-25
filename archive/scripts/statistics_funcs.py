# Feature specificity metrics library

import numpy as np
from typing import Tuple, Dict, Optional


def calculate_fold_change(
    mean_activations: np.ndarray,
    epsilon: float = 1e-8
) -> Tuple[np.ndarray, Dict]:
    """
    Calculate fold change (диапазон изменения) for SAE features per expert.
    
    Fold change measures how much a feature's activation for a specific expert
    differs from the average activation across all other experts.
    
    Formula:
        S(f, e) = μ_e / (mean_{k≠e} μ_k + ε)
    
    where:
        - μ_e: mean activation of feature f for tokens routed to expert e
        - mean_{k≠e} μ_k: average of mean activations across all other experts
        - ε: small constant for numerical stability
    
    Interpretation:
        - Value > 1: feature is more active for this expert
        - Value >> 1: strong specificity to this expert
        - Value < 1: feature is less active for this expert
    
    Args:
        mean_activations: Array of shape (num_experts, num_latents) containing
                         mean activation values for each expert and feature
        epsilon: Small constant for numerical stability (default: 1e-8)
    
    Returns:
        fold_change: Array of shape (num_experts, num_latents) with fold change values
        stats: Dictionary containing summary statistics:
            - 'min': minimum fold change value
            - 'max': maximum fold change value
            - 'mean': average fold change value
            - 'median': median fold change value
            - 'features_gt_1_per_expert': count of features with fold change > 1 per expert
            - 'features_gt_2_per_expert': count of features with fold change > 2 per expert
    
    Example:
        >>> mean_act = np.load('all_experts_mean.npy')  # shape: (60, 32768)
        >>> fold_change, stats = calculate_fold_change(mean_act)
    """
    num_experts, num_latents = mean_activations.shape
    
    # Calculate sum of means across all experts for each feature
    total_sum = mean_activations.sum(axis=0)  # shape: (num_latents,)
    
    # Initialize fold change array
    fold_change = np.zeros_like(mean_activations)
    
    # Calculate fold change for each expert
    for e in range(num_experts):
        # Mean activation for expert e
        mu_e = mean_activations[e]
        
        # Average activation across all other experts
        sum_others = total_sum - mu_e
        mean_others = sum_others / (num_experts - 1)
        
        # Fold change: S(f, e) = μ_e / (mean_{k≠e} μ_k + ε)
        fold_change[e] = mu_e / (mean_others + epsilon)
    
    return fold_change

def calculate_normalized_mean_difference(
    mean_activations: np.ndarray,
    sum_squared_activations: np.ndarray,
    count_per_expert: np.ndarray,
    epsilon: float = 1e-8
) -> np.ndarray:
    """
    Calculate normalized mean difference (Cohen's d) for SAE features per expert.

    For each sparse autoencoder (SAE) feature, this metric quantifies how much its
    mean activation for a given expert deviates from the global mean activation,
    normalized by the global standard deviation of that feature across all tokens.

    Formula (computed independently for each feature f):
        D(f, e) = (μ_e,f - μ_global,f) / (σ_global,f + ε)

    where:
        - μ_e,f: mean activation of feature f for tokens routed to expert e
        - μ_global,f: global mean activation of feature f (weighted by expert token counts)
        - σ_global,f: global standard deviation of feature f across all tokens
        - ε: small constant for numerical stability

    Interpretation:
        - Analogous to Cohen's d effect size, computed per feature
        - Indicates how many standard deviations a feature's expert-specific mean
          is from its global mean
        - D(f, e) > 0: feature f is more active for expert e than average
        - D(f, e) < 0: feature f is less active for expert e than average
        - |D| > 0.2: small/noticeable effect; |D| > 0.8: large effect (conventional thresholds)

    Args:
        mean_activations: Array of shape (num_experts, num_latents) containing
                          mean activation values for each (expert, feature) pair.
        sum_squared_activations: Array of shape (num_experts, num_latents) containing
                                 the sum of squared activations for each (expert, feature).
                                 Note: This is the raw sum (not mean), i.e.,
                                 sum_{tokens in expert e} activation_f^2.
        count_per_expert: Array of shape (num_experts,) with the number of tokens
                          routed to each expert.
        epsilon: Small positive constant to avoid division by zero
                 (default: 1e-8).

    Returns:
        normalized_diff: Array of shape (num_experts, num_latents) where each entry
                         D[e, f] represents the normalized mean difference (Cohen's d)
                         for feature f and expert e.

    Example:
        >>> mean_act = np.load('all_experts_mean.npy')          # shape: (60, 32768)
        >>> sum_sq = np.load('all_experts_sum_squared.npy')     # shape: (60, 32768)
        >>> count = np.load('all_experts_count.npy')            # shape: (60,)
        >>> nmd = calculate_normalized_mean_difference(mean_act, sum_sq, count)
        >>> print(f"Expert 0, Feature 100: {nmd[0, 100]:.3f} σ from global mean")
    """
    total_count = count_per_expert.sum()
    
    # 1. Compute global mean per feature (weighted by token counts per expert)
    weighted_sum = (mean_activations * count_per_expert[:, np.newaxis]).sum(axis=0)
    global_mean = weighted_sum / total_count  # Shape: (num_latents,)
    
    # 2. Compute global variance per feature
    # Note: sum_squared_activations already contains sum(x^2) per (expert, feature)
    total_sum_sq = sum_squared_activations.sum(axis=0)  # Shape: (num_latents,)
    global_variance = (total_sum_sq / total_count) - (global_mean ** 2)
    global_std = np.sqrt(np.maximum(global_variance, 0.0))  # Shape: (num_latents,)
    
    # 3. Compute normalized mean difference per (expert, feature)
    normalized_diff = (mean_activations - global_mean) / (global_std + epsilon)
    
    return normalized_diff

def get_specific_features(
    specificity_scores: np.ndarray,
    expert_ids: Optional[np.ndarray] = None,
    top_k: Optional[int] = None,
    threshold: Optional[float] = None,
    descending: bool = True
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    Extract features with high specificity scores for given experts.
    
    This function can filter features in two ways:
    1. Top-k: Select k features with highest/lowest scores
    2. Threshold: Select all features above/below a threshold
    
    At least one of top_k or threshold must be specified.
    
    Args:
        specificity_scores: Array of shape (num_experts, num_latents) containing
                          specificity scores for each expert-feature pair
        expert_ids: Array of expert indices to process. If None, processes all experts.
                   (default: None, meaning all experts)
        top_k: Number of top features to return per expert. If None, uses threshold.
              (default: None)
        threshold: Minimum/maximum score threshold. Features with scores above (if descending=True)
                  or below (if descending=False) this value are selected.
                  (default: None)
        descending: If True, sort by score descending (higher is better).
                   If False, sort ascending (lower is better).
                   (default: True)
    
    Returns:
        results: Dictionary mapping expert_id -> (feature_indices, feature_scores)
                where feature_indices are sorted by specificity score
    
    Raises:
        ValueError: If neither top_k nor threshold is specified
    
    Examples:
        # Get top 50 features for all experts
        >>> results = get_specific_features(fold_change, top_k=50)
        >>> for expert_id, (indices, scores) in results.items():
        ...     print(f"Expert {expert_id}: top feature {indices[0]} = {scores[0]:.2f}")
        
        # Get all features with fold change > 2 for experts 0, 5, 10
        >>> results = get_specific_features(
        ...     fold_change, 
        ...     expert_ids=np.array([0, 5, 10]),
        ...     threshold=2.0
        ... )
        
        # Get top 100 features with fold change > 1.5 for expert 0
        >>> results = get_specific_features(
        ...     fold_change,
        ...     expert_ids=np.array([0]),
        ...     top_k=100,
        ...     threshold=1.5
        ... )
    """
    if top_k is None and threshold is None:
        raise ValueError("At least one of 'top_k' or 'threshold' must be specified")
    
    num_experts, num_latents = specificity_scores.shape
    
    # Determine which experts to process
    if expert_ids is None:
        import numpy as np
        expert_ids = np.arange(num_experts)
    
    results = {}
    
    for expert_id in expert_ids:
        scores = specificity_scores[expert_id]
        
        # Apply threshold filter if specified
        if threshold is not None:
            if descending:
                mask = scores >= threshold
            else:
                mask = scores <= threshold
            
            valid_indices = np.where(mask)[0]
            valid_scores = scores[mask]
        else:
            valid_indices = np.arange(num_latents)
            valid_scores = scores
        
        # Sort by score
        if descending:
            sorted_idx = np.argsort(valid_scores)[::-1]  # Descending
        else:
            sorted_idx = np.argsort(valid_scores)  # Ascending
        
        feature_indices = valid_indices[sorted_idx]
        feature_scores = valid_scores[sorted_idx]
        
        # Apply top-k filter if specified
        if top_k is not None:
            feature_indices = feature_indices[:top_k]
            feature_scores = feature_scores[:top_k]
        
        results[int(expert_id)] = (feature_indices, feature_scores)
    
    return results


def get_top_k_index_mask(
    mean_activations: np.ndarray,
    sum_squared_activations: np.ndarray,
    count_per_expert: np.ndarray,
    n_features: int,
    sae_index: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get a boolean mask for SAE representation based on top-k features per expert.

    Computes normalized mean difference (NMD) specificity scores, selects top-k
    features per expert, and returns a boolean mask over sae_index identifying all
    unique top-k feature indices across all experts.

    Args:
        mean_activations: Array of shape (num_experts, num_latents) with mean
                         activation values per expert.
        sum_squared_activations: Array of shape (num_experts, num_latents) with
                                 sum of squared activations per expert.
        count_per_expert: Array of shape (num_experts,) with token counts per expert.
        n_features: Number of top features to select per expert (top_k).
        sae_index: Array of shape (num_features,) with SAE feature indices to filter.
                   If None, uses np.arange(num_latents) — i.e. indices 0..num_latents-1.

    Returns:
        mask: Boolean array of shape (num_features,) — True for features whose index
              appears in the union of top-k indices across all experts.
        subset_indices: Integer array of unique selected feature indices.

    Example:
        >>> mean_act = np.load('all_experts_mean.npy')       # (60, 32768)
        >>> sum_sq   = np.load('all_experts_sum_squared.npy')# (60, 32768)
        >>> count    = np.load('all_experts_count.npy')      # (60,)
        >>> sae_idx  = np.load('SAE_index.npy')
        >>> mask, subset_indices = get_top_k_index_mask(mean_act, sum_sq, count, n_features=50, sae_index=sae_idx)
        >>> # Without sae_index — uses 0..num_latents-1
        >>> mask, subset_indices = get_top_k_index_mask(mean_act, sum_sq, count, n_features=50)
        >>> X_subset = X[:, mask]
        >>> sae_indexes_subset = sae_idx[mask]
    """
    if sae_index is None:
        sae_index = np.arange(mean_activations.shape[1])

    nmd = calculate_normalized_mean_difference(
        mean_activations, sum_squared_activations, count_per_expert
    )
    d_nmd = get_specific_features(nmd, top_k=n_features)
    tensor = np.stack(
        [np.stack(v, axis=0) for v in d_nmd.values()],
        axis=0
    )
    subset_indices = np.unique(tensor[:, 0, :]).astype(int)
    mask = np.isin(sae_index, subset_indices)
    return mask, subset_indices


def compute_specificity_stats(specificity_scores):
    """
    Вычисляет статистики по матрице specificity_scores (num_experts x num_latents).
    
    Args:
        specificity_scores (np.ndarray): Матрица значений специфичности.
        num_experts (int): Количество экспертов.
        num_latents (int): Количество латентных признаков.
        epsilon (float): Малая константа, использованная при вычислении специфичности.
    
    Returns:
        dict: Словарь со статистиками.
    """
    return {
        'min': float(specificity_scores.min()),
        'max': float(specificity_scores.max()),
        'mean': float(specificity_scores.mean()),
        'median': float(np.median(specificity_scores)),
        'features_gt_1_per_expert': (specificity_scores > 1).sum(axis=1),
        'features_gt_10_per_expert': (specificity_scores > 10).sum(axis=1),
    }