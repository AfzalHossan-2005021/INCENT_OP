"""
pipeline.py — End-to-End Spatial Slice Alignment Orchestrator
==============================================================

Single entry point ``align_slices()`` that runs the full pipeline:

  1. (Optional) Cross-timepoint normalization
  2. Topology-enriched unbalanced OT coupling
  3. Rigid transformation recovery via weighted Procrustes
  4. Coordinate mapping

All hyperparameters have data-driven defaults.  The user only needs to
specify ``cross_timepoint=True`` when slices are from different time
points.

Public API
----------
  align_slices      — main function
  AlignmentResult   — result container
"""

import numpy as np
from anndata import AnnData
from typing import Optional, NamedTuple
from numpy.typing import NDArray

from .align import compute_coupling, compute_lntd, lntd_cost_matrix
from .transform import recover_transform, apply_transform, RigidTransform
from .temporal import rank_harmonize, celltype_weights


class AlignmentResult(NamedTuple):
    """Container for alignment outputs."""
    pi: NDArray[np.float64]                # (n_A, n_B) coupling matrix
    R: NDArray[np.float64]                 # (2, 2) rotation/reflection matrix
    t: NDArray[np.float64]                 # (2,) translation vector
    transformed_coords: NDArray[np.float64] # (n_A, 2) source coords in target frame
    score: float                           # alignment quality (lower = better)
    is_reflected: bool                     # whether the best transform includes reflection
    pi_mass: float                         # total coupling mass (< 1 → partial overlap)


def align_slices(
    source: AnnData,
    target: AnnData,
    cross_timepoint: bool = False,
    filePath: str = "./incent_cache",
    # ── Advanced (rarely needed) ─────────────────────────────────────────
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.5,
    lntd_weight: float = 0.3,
    radius: Optional[float] = None,
    reg_marginals: Optional[float] = None,
    use_gpu: bool = False,
    verbose: bool = False,
    source_name: Optional[str] = "source",
    target_name: Optional[str] = "target",
    overwrite: bool = False,
    **kwargs,
) -> AlignmentResult:
    """
    Align a source spatial slice to a target, recovering the absolute
    rigid transformation (rotation, translation, reflection).

    This is the main entry point of INCENT-Align.  It combines:

    1. **LNTD topology descriptor** — breaks GW reflection invariance by
       encoding ordered angular cell-type composition.
    2. **Unbalanced FUGW** — handles partial overlap without specifying
       the overlap fraction.
    3. **Weighted Procrustes SVD** — recovers the rigid transform from
       the coupling.
    4. **Cross-timepoint normalization** (optional) — rank-based
       expression harmonization + cell-type re-weighting.

    Parameters
    ----------
    source : AnnData
        Source slice with ``.obsm['spatial']`` (n, 2),
        ``.obs['cell_type_annot']``, and gene expression in ``.X``.
    target : AnnData
        Target slice (same format).
    cross_timepoint : bool
        Set True when slices are from different developmental time points.
        Activates rank harmonization and temporal cost blending.
    filePath : str
        Cache directory for intermediate results.

    Returns
    -------
    AlignmentResult
        - ``pi``: (n_A, n_B) coupling matrix
        - ``R``: (2, 2) rotation/reflection matrix
        - ``t``: (2,) translation vector
        - ``transformed_coords``: source coordinates mapped to target frame
        - ``score``: weighted Procrustes residual (lower = better)
        - ``is_reflected``: whether the transform includes reflection
        - ``pi_mass``: total coupling mass (< 1 indicates partial overlap)
    """
    import os
    os.makedirs(filePath, exist_ok=True)

    # ── Validate inputs ──────────────────────────────────────────────────
    for name, ad in [("source", source), ("target", target)]:
        if not hasattr(ad, 'obsm') or 'spatial' not in ad.obsm:
            raise ValueError(f"{name} AnnData must have .obsm['spatial']")
        if 'cell_type_annot' not in ad.obs.columns:
            raise ValueError(
                f"{name} AnnData must have .obs['cell_type_annot']")

    # ── Stage 0: Cross-timepoint normalization (optional) ────────────────
    if cross_timepoint:
        print("── Stage 0: Cross-timepoint normalization ──")
        source_h, target_h = rank_harmonize(source, target)

        # Compute cell-type-aware marginal weights
        w_A, w_B = celltype_weights(source, target)
    else:
        source_h, target_h = source.copy(), target.copy()
        w_A, w_B = None, None

    # ── Stage 1: Topology-enriched FUGW coupling ─────────────────────────
    print("── Stage 1: Computing topology-enriched coupling ──")
    pi = compute_coupling(
        source_h, target_h,
        filePath=filePath,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        lntd_weight=lntd_weight,
        radius=radius,
        reg_marginals=reg_marginals,
        use_gpu=use_gpu,
        verbose=verbose,
        sliceA_name=source_name,
        sliceB_name=target_name,
        overwrite=overwrite,
        a_distribution=w_A,
        b_distribution=w_B,
        **kwargs,
    )

    pi_mass = float(pi.sum())
    print(f"   Coupling mass: {pi_mass:.4f}  "
          f"({'partial overlap' if pi_mass < 0.95 else 'full overlap'})")

    # ── Stage 2: Rigid transform recovery ────────────────────────────────
    print("── Stage 2: Recovering rigid transform ──")

    # Use the ORIGINAL (not harmonized) spatial coordinates
    coords_A = np.asarray(source.obsm['spatial'], dtype=np.float64)
    coords_B = np.asarray(target.obsm['spatial'], dtype=np.float64)

    # Handle potential cell filtering by FUGW (shared genes/cell types)
    # The coupling may be smaller than the original coordinate arrays.
    n_pi_A, n_pi_B = pi.shape
    if n_pi_A != coords_A.shape[0] or n_pi_B != coords_B.shape[0]:
        # The FUGW preprocessor filters to shared cell types.
        # We need to find which cells survived.
        shared_ct = (set(source.obs['cell_type_annot'].astype(str))
                     & set(target.obs['cell_type_annot'].astype(str)))
        mask_A = source.obs['cell_type_annot'].astype(str).isin(shared_ct).values
        mask_B = target.obs['cell_type_annot'].astype(str).isin(shared_ct).values
        coords_A_filtered = coords_A[mask_A]
        coords_B_filtered = coords_B[mask_B]

        # Further safety check
        if coords_A_filtered.shape[0] != n_pi_A:
            coords_A_filtered = coords_A[:n_pi_A]
        if coords_B_filtered.shape[0] != n_pi_B:
            coords_B_filtered = coords_B[:n_pi_B]
    else:
        coords_A_filtered = coords_A
        coords_B_filtered = coords_B

    transform = recover_transform(coords_A_filtered, coords_B_filtered, pi)

    print(f"   Score: {transform.score:.6f}")
    print(f"   Reflected: {transform.is_reflected}")

    # ── Stage 3: Apply transform to ALL source coordinates ───────────────
    transformed = apply_transform(coords_A, transform.R, transform.t)

    print("── Alignment complete ──")

    return AlignmentResult(
        pi=pi,
        R=transform.R,
        t=transform.t,
        transformed_coords=transformed,
        score=transform.score,
        is_reflected=transform.is_reflected,
        pi_mass=pi_mass,
    )
