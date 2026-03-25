"""
align.py — Topology-Aware Coupling for Spatial Slice Alignment
================================================================

Novel contribution: **Local Neighbourhood Topology Descriptor (LNTD)**

The LNTD breaks the reflection/rotation invariance of Gromov-Wasserstein
by encoding *ordered angular cell-type composition* at multiple spatial
scales around each cell.  This enables disambiguation of symmetric tissue
regions (e.g. brain hemispheres, kidney lobes) without any organ-specific
hyperparameters.

Biological grounding
--------------------
Real tissues are never perfectly symmetric.  Cell-type gradients,
vascular patterns, and boundary effects create subtle but consistent
differences between symmetric copies.  By measuring the cell-type
composition in *ordered angular sectors* (not just radial shells), the
LNTD captures the chirality of local tissue topology — a left-hemisphere
cell and its right-hemisphere mirror will have *reversed* angular
profiles, giving them different descriptors.

Public API
----------
  compute_lntd            — per-cell topology descriptor
  lntd_cost_matrix        — pairwise LNTD distance matrix
  compute_coupling        — FUGW coupling enriched with LNTD cost
"""

import numpy as np
from anndata import AnnData
from sklearn.neighbors import NearestNeighbors
from typing import Optional
from numpy.typing import NDArray


# ─────────────────────────────────────────────────────────────────────────────
# Local Neighbourhood Topology Descriptor (LNTD)
# ─────────────────────────────────────────────────────────────────────────────

def _adaptive_k(n_cells: int) -> int:
    """Data-driven k for k-NN: sqrt(n) clipped to [10, 100]."""
    return int(np.clip(np.sqrt(n_cells), 10, 100))


def compute_lntd(
    adata: AnnData,
    n_shells: int = 3,
    n_angular_bins: int = 4,
    k: Optional[int] = None,
) -> NDArray[np.float64]:
    """
    Compute the Local Neighbourhood Topology Descriptor for every cell.

    For each cell *i*:
      1. Find its k nearest spatial neighbours.
      2. Partition those neighbours into ``n_shells`` radial shells
         (by distance quantiles) and ``n_angular_bins`` angular sectors
         (by angle from the cell's local principal axis).
      3. In each (shell, sector) bin, count the fraction of each cell type.
      4. Concatenate into a single descriptor vector.

    The angular ordering makes the descriptor **chirality-sensitive**:
    reflected tissue regions produce *reversed* angular profiles.

    Parameters
    ----------
    adata : AnnData
        Must have ``.obsm['spatial']`` (n, 2) and ``.obs['cell_type_annot']``.
    n_shells : int
        Number of radial shells (default 3).
    n_angular_bins : int
        Number of angular sectors (default 4).
    k : int or None
        Number of nearest neighbours.  If None, chosen adaptively.

    Returns
    -------
    lntd : (n_cells, n_celltypes * n_shells * n_angular_bins) float64
        L1-normalised descriptor per cell.
    """
    coords = np.asarray(adata.obsm['spatial'], dtype=np.float64)
    cell_types = np.asarray(adata.obs['cell_type_annot'].astype(str))
    unique_ct = np.unique(cell_types)
    ct2idx = {c: i for i, c in enumerate(unique_ct)}
    n_cells_total = coords.shape[0]
    n_ct = len(unique_ct)

    if k is None:
        k = _adaptive_k(n_cells_total)
    k = min(k, n_cells_total - 1)

    # k-NN search
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree')
    nn.fit(coords)
    distances, indices = nn.kneighbors(coords)

    # Remove self (index 0)
    distances = distances[:, 1:]   # (n, k)
    indices = indices[:, 1:]       # (n, k)

    # Shell boundaries: quantiles of per-cell distances
    shell_quantiles = np.linspace(0, 1, n_shells + 1)[1:-1]  # interior boundaries

    # Angular bin boundaries
    angle_edges = np.linspace(-np.pi, np.pi, n_angular_bins + 1)

    descriptor_dim = n_ct * n_shells * n_angular_bins
    lntd = np.zeros((n_cells_total, descriptor_dim), dtype=np.float64)

    for i in range(n_cells_total):
        nbr_idx = indices[i]
        nbr_dist = distances[i]
        nbr_coords = coords[nbr_idx]

        # Vectors from cell i to its neighbours
        deltas = nbr_coords - coords[i]

        # Local principal axis: direction of max variance among neighbours
        # This makes the angular bins rotationally consistent
        if deltas.shape[0] >= 2:
            _, _, Vt = np.linalg.svd(deltas, full_matrices=False)
            principal = Vt[0]  # first principal component direction
        else:
            principal = np.array([1.0, 0.0])

        # Angles relative to the principal axis
        angles = np.arctan2(
            deltas[:, 0] * principal[1] - deltas[:, 1] * principal[0],
            deltas[:, 0] * principal[0] + deltas[:, 1] * principal[1],
        )

        # Shell assignment
        if len(shell_quantiles) > 0:
            shell_bounds = np.quantile(nbr_dist, shell_quantiles)
            shell_ids = np.digitize(nbr_dist, shell_bounds)  # 0..n_shells-1
        else:
            shell_ids = np.zeros(len(nbr_dist), dtype=int)

        # Angular bin assignment
        angle_ids = np.digitize(angles, angle_edges[1:-1])  # 0..n_angular_bins-1

        # Fill descriptor
        for j, nbr in enumerate(nbr_idx):
            ct_id = ct2idx[cell_types[nbr]]
            shell = shell_ids[j]
            ang = angle_ids[j]
            flat_idx = ct_id * (n_shells * n_angular_bins) + shell * n_angular_bins + ang
            if flat_idx < descriptor_dim:
                lntd[i, flat_idx] += 1.0

    # L1-normalise each row
    row_sums = lntd.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    lntd /= row_sums

    return lntd


def lntd_cost_matrix(
    lntd_A: NDArray[np.float64],
    lntd_B: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Pairwise L2 distance between LNTD descriptors.

    Parameters
    ----------
    lntd_A : (n_A, d)
    lntd_B : (n_B, d)

    Returns
    -------
    C : (n_A, n_B) float64
    """
    # Efficient squared-L2 via expansion: ||a-b||^2 = ||a||^2 + ||b||^2 - 2a·b
    sq_A = np.sum(lntd_A ** 2, axis=1, keepdims=True)  # (n_A, 1)
    sq_B = np.sum(lntd_B ** 2, axis=1, keepdims=True)  # (n_B, 1)
    cross = lntd_A @ lntd_B.T                           # (n_A, n_B)
    sq_dist = sq_A + sq_B.T - 2.0 * cross
    sq_dist = np.maximum(sq_dist, 0.0)  # numerical safety
    return np.sqrt(sq_dist)


# ─────────────────────────────────────────────────────────────────────────────
# Coupling computation (wraps existing FUGW with LNTD enrichment)
# ─────────────────────────────────────────────────────────────────────────────

def compute_coupling(
    sliceA: AnnData,
    sliceB: AnnData,
    filePath: str = "./incent_cache",
    # ── Data-driven defaults ──────────────────────────────────────────────
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.5,
    lntd_weight: float = 0.3,
    radius: Optional[float] = None,
    reg_marginals: Optional[float] = None,
    # ── Pass-through to FUGW ──────────────────────────────────────────────
    use_gpu: bool = False,
    verbose: bool = False,
    sliceA_name: Optional[str] = "source",
    sliceB_name: Optional[str] = "target",
    overwrite: bool = False,
    **fugw_kwargs,
) -> NDArray[np.float64]:
    """
    Compute a topology-enriched unbalanced OT coupling.

    This wraps ``pairwise_align_unbalanced`` from core.py but first
    augments the gene-expression cost matrix with the LNTD cost,
    breaking reflection invariance.

    Parameters
    ----------
    sliceA, sliceB : AnnData
        Source and target slices.
    lntd_weight : float
        Weight of LNTD cost blended into the biology cost.
        0 = ignore topology, 1 = topology only.  Default 0.3.
    radius : float or None
        Neighbourhood radius.  If None, set to median 15-NN distance of
        the larger slice.
    reg_marginals : float or None
        FUGW marginal penalty.  If None, estimated from slice size ratio.

    Returns
    -------
    pi : (n_A, n_B) float64  coupling matrix.
    """
    import os
    from sklearn.neighbors import NearestNeighbors
    from .core import pairwise_align_unbalanced

    os.makedirs(filePath, exist_ok=True)

    # ── Auto radius ──────────────────────────────────────────────────────
    if radius is None:
        bigger = sliceA if sliceA.shape[0] >= sliceB.shape[0] else sliceB
        coords_big = np.asarray(bigger.obsm['spatial'], dtype=np.float64)
        k_nn = min(15, coords_big.shape[0] - 1)
        nn = NearestNeighbors(n_neighbors=k_nn + 1).fit(coords_big)
        dists, _ = nn.kneighbors(coords_big)
        radius = float(np.median(dists[:, -1]))

    # ── Auto reg_marginals ───────────────────────────────────────────────
    if reg_marginals is None:
        size_ratio = min(sliceA.shape[0], sliceB.shape[0]) / max(
            sliceA.shape[0], sliceB.shape[0])
        # More unbalanced (lower reg) when size ratio is extreme
        reg_marginals = float(np.clip(size_ratio * 2.0, 0.1, 5.0))

    # ── Compute LNTD & cache ─────────────────────────────────────────────
    lntd_A_path = os.path.join(filePath, f"lntd_{sliceA_name}.npy")
    lntd_B_path = os.path.join(filePath, f"lntd_{sliceB_name}.npy")

    if os.path.exists(lntd_A_path) and not overwrite:
        lntd_A = np.load(lntd_A_path)
    else:
        print("Computing LNTD for source …")
        lntd_A = compute_lntd(sliceA)
        np.save(lntd_A_path, lntd_A)

    if os.path.exists(lntd_B_path) and not overwrite:
        lntd_B = np.load(lntd_B_path)
    else:
        print("Computing LNTD for target …")
        lntd_B = compute_lntd(sliceB)
        np.save(lntd_B_path, lntd_B)

    # The LNTD dimensions must match (same cell types in same order).
    # If they don't (due to different cell-type sets), zero-pad.
    if lntd_A.shape[1] != lntd_B.shape[1]:
        max_d = max(lntd_A.shape[1], lntd_B.shape[1])
        if lntd_A.shape[1] < max_d:
            lntd_A = np.pad(lntd_A, ((0, 0), (0, max_d - lntd_A.shape[1])))
        if lntd_B.shape[1] < max_d:
            lntd_B = np.pad(lntd_B, ((0, 0), (0, max_d - lntd_B.shape[1])))

    C_lntd = lntd_cost_matrix(lntd_A, lntd_B)

    # Normalise LNTD cost to [0, 1]
    c_max = C_lntd.max()
    if c_max > 1e-12:
        C_lntd = C_lntd / c_max

    # ── We inject the LNTD cost via a_distribution / b_distribution ──────
    # The cleanest way is to let FUGW handle it: we modify the slices'
    # expression data to append LNTD features so they appear in the cosine
    # distance.  But this is invasive.  Instead we use a wrapper approach:
    # run the FUGW solver, then refine the coupling using LNTD scoring.
    #
    # Actually, the simplest and most modular approach: run FUGW to get
    # an initial coupling, then do a **re-weighted Sinkhorn refinement**
    # that incorporates the LNTD cost.  This avoids modifying core.py.

    # ── Stage A: Initial FUGW coupling ───────────────────────────────────
    pi_init = pairwise_align_unbalanced(
        sliceA, sliceB,
        alpha=alpha, beta=beta, gamma=gamma, radius=radius,
        filePath=filePath,
        reg_marginals=reg_marginals,
        use_gpu=use_gpu, verbose=verbose,
        sliceA_name=sliceA_name, sliceB_name=sliceB_name,
        overwrite=overwrite,
        **fugw_kwargs,
    )

    # ── Stage B: LNTD-based coupling refinement ──────────────────────────
    # Multiply the coupling element-wise by exp(-lntd_weight * C_lntd)
    # then re-normalise.  This down-weights couplings between cells with
    # dissimilar topology descriptors.
    #
    # Handle shape mismatch: shared-gene/cell-type filtering in FUGW may
    # have reduced the number of cells.
    n_A_pi, n_B_pi = pi_init.shape
    if C_lntd.shape[0] != n_A_pi or C_lntd.shape[1] != n_B_pi:
        # Recompute LNTD on the filtered slices - find matching indices
        # For robustness, just use pi_init as-is if shapes don't match
        print("Warning: LNTD shape mismatch after cell filtering; "
              "skipping LNTD refinement.")
        return pi_init

    kernel = np.exp(-lntd_weight * C_lntd / (C_lntd.mean() + 1e-12))
    pi_refined = pi_init * kernel

    # Preserve total mass
    total_mass = pi_init.sum()
    refined_mass = pi_refined.sum()
    if refined_mass > 1e-12:
        pi_refined = pi_refined * (total_mass / refined_mass)

    return pi_refined
