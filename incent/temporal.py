"""
temporal.py — Cross-Timepoint Normalization
=============================================

When aligning slices from different developmental time points, gene
expression profiles and cell-type compositions may shift.  This module
provides three biologically grounded normalization strategies:

1. **Rank-based harmonization** — removes batch / temporal effects by
   mapping each gene to a common rank distribution.  This is non-
   parametric and makes no assumptions about the shape of expression
   changes.

2. **Cell-type frequency re-weighting** — down-weights rare or
   time-point-specific cell types so they don't dominate the coupling.
   Uses the harmonic mean of type frequencies across slices.

3. **Temporal-tolerant cost blending** — automatically blends raw
   expression cost with rank-correlation cost based on the observed
   cross-slice expression agreement.  If expression is well-correlated,
   trust it; if not, rely more on spatial/topology features.

Public API
----------
  rank_harmonize         — rank-based expression normalization
  celltype_weights       — per-cell marginal adjustments
  temporal_cost_blend   — automatic cosine / rank-correlation blending
"""

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import rankdata
from typing import Tuple
from numpy.typing import NDArray


# ─────────────────────────────────────────────────────────────────────────────
# 1. Rank-based harmonization
# ─────────────────────────────────────────────────────────────────────────────

def _to_dense(X) -> np.ndarray:
    """Convert sparse or array-like to dense float64."""
    import scipy.sparse as sp
    if sp.issparse(X):
        return X.toarray().astype(np.float64)
    return np.asarray(X, dtype=np.float64)


def rank_harmonize(
    adataA: AnnData,
    adataB: AnnData,
) -> Tuple[AnnData, AnnData]:
    """
    Rank-transform gene expression within each slice, then map to a
    common quantile distribution (the mean of the two rank-CDFs).

    This removes monotone batch effects without assuming a parametric
    model and is robust to the expression-level shifts expected across
    developmental time points.

    Returns copies of the AnnData objects with harmonized .X matrices.
    Only shared genes are kept.
    """
    shared_genes = adataA.var_names.intersection(adataB.var_names)
    if len(shared_genes) == 0:
        raise ValueError("No shared genes for harmonization.")

    A = adataA[:, shared_genes].copy()
    B = adataB[:, shared_genes].copy()

    X_A = _to_dense(A.X)
    X_B = _to_dense(B.X)

    n_A, n_genes = X_A.shape
    n_B = X_B.shape[0]

    # Rank-transform each gene within each slice
    R_A = np.zeros_like(X_A)
    R_B = np.zeros_like(X_B)
    for g in range(n_genes):
        R_A[:, g] = rankdata(X_A[:, g], method='average') / n_A
        R_B[:, g] = rankdata(X_B[:, g], method='average') / n_B

    # Target quantiles: average of the two rank distributions
    # For each gene, sort both, average, then map back
    for g in range(n_genes):
        sorted_A = np.sort(X_A[:, g])
        sorted_B = np.sort(X_B[:, g])

        # Interpolate to common grid
        n_common = max(n_A, n_B)
        q_A = np.interp(
            np.linspace(0, 1, n_common),
            np.linspace(0, 1, n_A),
            sorted_A
        )
        q_B = np.interp(
            np.linspace(0, 1, n_common),
            np.linspace(0, 1, n_B),
            sorted_B
        )
        q_mean = (q_A + q_B) / 2.0

        # Map ranks to target quantiles
        X_A[:, g] = np.interp(R_A[:, g], np.linspace(0, 1, n_common), q_mean)
        X_B[:, g] = np.interp(R_B[:, g], np.linspace(0, 1, n_common), q_mean)

    A.X = X_A
    B.X = X_B

    return A, B


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cell-type frequency re-weighting
# ─────────────────────────────────────────────────────────────────────────────

def celltype_weights(
    adataA: AnnData,
    adataB: AnnData,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute per-cell marginal weights that down-weight rare or
    time-point-specific cell types.

    For each cell type c present in both slices, the weight is the
    harmonic mean of its frequency in A and B.  Cell types present in
    only one slice receive a small floor weight (1e-4).

    Returns marginal distributions (sum to 1) for A and B.
    """
    ct_A = np.asarray(adataA.obs['cell_type_annot'].astype(str))
    ct_B = np.asarray(adataB.obs['cell_type_annot'].astype(str))

    all_types = np.union1d(np.unique(ct_A), np.unique(ct_B))

    freq_A = {}
    freq_B = {}
    for c in all_types:
        freq_A[c] = np.sum(ct_A == c) / len(ct_A)
        freq_B[c] = np.sum(ct_B == c) / len(ct_B)

    # Harmonic mean of frequencies (0 if absent → floor)
    type_weight = {}
    floor = 1e-4
    for c in all_types:
        fA = freq_A.get(c, 0)
        fB = freq_B.get(c, 0)
        if fA > 0 and fB > 0:
            type_weight[c] = 2.0 * fA * fB / (fA + fB)
        else:
            type_weight[c] = floor

    # Assign per-cell weights
    w_A = np.array([type_weight[c] for c in ct_A], dtype=np.float64)
    w_B = np.array([type_weight[c] for c in ct_B], dtype=np.float64)

    # Normalise to sum to 1
    w_A /= w_A.sum()
    w_B /= w_B.sum()

    return w_A, w_B


# ─────────────────────────────────────────────────────────────────────────────
# 3. Temporal-tolerant cost blending
# ─────────────────────────────────────────────────────────────────────────────

def _rank_distance_matrix(X_A: np.ndarray, X_B: np.ndarray) -> np.ndarray:
    """
    Pairwise Spearman-rank distance between rows of X_A and X_B.

    For each pair (i, j), compute 1 - Spearman_corr(X_A[i], X_B[j]).
    Uses the efficient formula via ranked data.
    """
    # Rank each row
    R_A = np.apply_along_axis(rankdata, 1, X_A)
    R_B = np.apply_along_axis(rankdata, 1, X_B)

    # Standardise ranks to zero mean, unit variance per row
    R_A = (R_A - R_A.mean(axis=1, keepdims=True))
    std_A = R_A.std(axis=1, keepdims=True)
    std_A[std_A < 1e-12] = 1.0
    R_A /= std_A

    R_B = (R_B - R_B.mean(axis=1, keepdims=True))
    std_B = R_B.std(axis=1, keepdims=True)
    std_B[std_B < 1e-12] = 1.0
    R_B /= std_B

    # Correlation as dot product of standardised ranks / d
    d = X_A.shape[1]
    corr = (R_A @ R_B.T) / d

    # Distance = 1 - correlation, clipped to [0, 2]
    return np.clip(1.0 - corr, 0.0, 2.0)


def temporal_cost_blend(
    expr_cost: NDArray[np.float64],
    adataA: AnnData,
    adataB: AnnData,
) -> NDArray[np.float64]:
    """
    Blend expression-based cost with rank-correlation cost, with the
    blending ratio determined automatically from the data.

    If cross-slice expression is well-correlated → trust expr_cost.
    If poorly correlated (temporal drift) → rely more on rank cost.

    Parameters
    ----------
    expr_cost : (n_A, n_B) pre-computed expression cost (e.g. cosine distance)
    adataA, adataB : AnnData with shared genes

    Returns
    -------
    blended : (n_A, n_B) cost matrix
    """
    shared_genes = adataA.var_names.intersection(adataB.var_names)
    X_A = _to_dense(adataA[:, shared_genes].X)
    X_B = _to_dense(adataB[:, shared_genes].X)

    # Rank distance matrix
    rank_cost = _rank_distance_matrix(X_A, X_B)

    # Normalise both to [0, 1]
    e_max = expr_cost.max()
    r_max = rank_cost.max()
    if e_max > 1e-12:
        expr_norm = expr_cost / e_max
    else:
        expr_norm = expr_cost

    if r_max > 1e-12:
        rank_norm = rank_cost / r_max
    else:
        rank_norm = rank_cost

    # Estimate cross-slice agreement: median correlation across random
    # subsets of cells.  High agreement → trust expression more.
    n_sample = min(200, X_A.shape[0], X_B.shape[0])
    rng = np.random.RandomState(42)
    idxA = rng.choice(X_A.shape[0], n_sample, replace=True)
    idxB = rng.choice(X_B.shape[0], n_sample, replace=True)

    # Per-gene correlation between sampled mean profiles
    mean_A = X_A[idxA].mean(axis=0)
    mean_B = X_B[idxB].mean(axis=0)
    if mean_A.std() < 1e-12 or mean_B.std() < 1e-12:
        agreement = 0.5
    else:
        agreement = float(np.corrcoef(mean_A, mean_B)[0, 1])
        agreement = np.clip(agreement, 0.0, 1.0)

    # Blend: high agreement → more weight on expression cost
    # w_expr = agreement, w_rank = 1 - agreement
    blended = agreement * expr_norm + (1.0 - agreement) * rank_norm

    return blended
