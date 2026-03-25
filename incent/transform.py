"""
transform.py — Rigid Transformation Recovery from OT Coupling
==============================================================

Given a (partial) optimal-transport coupling π between source and target
spatial coordinates, recover the rigid transformation (rotation R,
translation t, optional reflection) that maps source into target space.

The method uses **weighted Procrustes analysis via SVD**, where the
weights are derived from the coupling matrix (higher coupling mass →
more confident correspondence).

For symmetric tissue regions, we enumerate all candidate transforms
including reflections and select the one with lowest weighted residual.

Public API
----------
  recover_transform       — main entry: coupling → best (R, t)
  apply_transform         — apply recovered transform to coordinates
  weighted_procrustes     — SVD-based Procrustes for a single candidate
  enumerate_candidates    — generate all (R, t, reflection) candidates
"""

import numpy as np
from typing import Tuple, List, NamedTuple, Optional
from numpy.typing import NDArray


class RigidTransform(NamedTuple):
    """Result of rigid transform recovery."""
    R: NDArray[np.float64]          # (2, 2) rotation/reflection matrix
    t: NDArray[np.float64]          # (2,)   translation vector
    score: float                    # weighted residual (lower = better)
    is_reflected: bool              # True if R includes a reflection


# ─────────────────────────────────────────────────────────────────────────────
# Core: weighted Procrustes via SVD
# ─────────────────────────────────────────────────────────────────────────────

def weighted_procrustes(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    w: NDArray[np.float64],
    allow_reflection: bool = False,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """
    Solve the weighted Procrustes problem:

        min_{R, t}  Σ_i  w_i ‖ R x_i + t − y_i ‖²

    where R is orthogonal (rotation or rotation+reflection).

    Parameters
    ----------
    X : (n, 2)  source points
    Y : (n, 2)  target points (matched by row to X)
    w : (n,)    non-negative weights
    allow_reflection : bool
        If True, R may include a reflection component.

    Returns
    -------
    R : (2, 2)
    t : (2,)
    score : weighted residual
    """
    w = np.asarray(w, dtype=np.float64)
    w_sum = w.sum()
    if w_sum < 1e-15:
        return np.eye(2), np.zeros(2), np.inf

    w_norm = w / w_sum

    # Weighted centroids
    cx = w_norm @ X        # (2,)
    cy = w_norm @ Y        # (2,)

    # Centre
    Xc = X - cx
    Yc = Y - cy

    # Weighted cross-covariance: H = Xc^T diag(w_norm) Yc
    H = (Xc * w_norm[:, None]).T @ Yc   # (2, 2)

    U, S, Vt = np.linalg.svd(H)

    # Determine rotation (det=+1) or reflection (det=-1)
    d = np.linalg.det(U @ Vt)
    if not allow_reflection and d < 0:
        # Force proper rotation: flip sign of last column of U
        U[:, -1] *= -1

    R = U @ Vt
    t = cy - R @ cx

    # Weighted residual
    residuals = (R @ X.T).T + t - Y    # (n, 2)
    score = float(np.sum(w * np.sum(residuals ** 2, axis=1)))

    return R, t, score


# ─────────────────────────────────────────────────────────────────────────────
# Coupling → matched point sets
# ─────────────────────────────────────────────────────────────────────────────

def _coupling_to_correspondences(
    coords_A: NDArray[np.float64],
    coords_B: NDArray[np.float64],
    pi: NDArray[np.float64],
    mass_threshold: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Convert a soft coupling π into weighted point correspondences.

    For each source cell i, the "target position" is the π-weighted
    average of target coordinates:  y_i = Σ_j  π_{ij} * coords_B[j] / Σ_j π_{ij}

    Cells with negligible total coupling (< mass_threshold) are excluded.

    Returns
    -------
    X : (m, 2)  source points
    Y : (m, 2)  projected target points
    w : (m,)    weights (row-sums of π)
    """
    row_mass = pi.sum(axis=1)  # (n_A,)

    # Project target coords through coupling
    # y_i = (pi[i, :] @ coords_B) / row_mass[i]
    Y_proj = pi @ coords_B  # (n_A, 2)

    # Mask cells with negligible mass
    if mass_threshold > 0:
        mask = row_mass > mass_threshold
    else:
        mask = row_mass > 1e-15

    X = coords_A[mask]
    w = row_mass[mask]

    # Normalise projection
    Y = Y_proj[mask] / w[:, None]

    return X, Y, w


# ─────────────────────────────────────────────────────────────────────────────
# Candidate enumeration (handles reflections and 180° ambiguity)
# ─────────────────────────────────────────────────────────────────────────────

def enumerate_candidates(
    coords_A: NDArray[np.float64],
    coords_B: NDArray[np.float64],
    pi: NDArray[np.float64],
) -> List[RigidTransform]:
    """
    Enumerate candidate rigid transforms including reflections.

    In 2D, there are 4 reflection variants to consider:
      1. No reflection  (pure rotation)
      2. Reflect about x-axis
      3. Reflect about y-axis
      4. Reflect about both axes (= 180° rotation, but treated separately
         in case the Procrustes finds a different local minimum)

    For each variant, we solve a weighted Procrustes problem and record
    the result.

    Returns list of RigidTransform candidates sorted by score (ascending).
    """
    X, Y, w = _coupling_to_correspondences(coords_A, coords_B, pi)

    if len(X) < 2:
        return [RigidTransform(np.eye(2), np.zeros(2), np.inf, False)]

    reflection_matrices = [
        (np.array([[1, 0], [0, 1]], dtype=np.float64), False),   # identity
        (np.array([[-1, 0], [0, 1]], dtype=np.float64), True),   # reflect x
        (np.array([[1, 0], [0, -1]], dtype=np.float64), True),   # reflect y
        (np.array([[-1, 0], [0, -1]], dtype=np.float64), True),  # reflect both
    ]

    candidates = []
    for F, is_ref in reflection_matrices:
        # Apply reflection to source, then find best rotation
        X_ref = (F @ X.T).T
        R_proc, t_proc, score = weighted_procrustes(X_ref, Y, w,
                                                     allow_reflection=False)
        # Composite transform: first reflect, then rotate
        R_total = R_proc @ F
        t_total = t_proc

        # Recompute score with the composite transform on original X
        residuals = (R_total @ X.T).T + t_total - Y
        score = float(np.sum(w * np.sum(residuals ** 2, axis=1)))

        det = np.linalg.det(R_total)
        candidates.append(RigidTransform(R_total, t_total, score,
                                          det < 0))

    candidates.sort(key=lambda c: c.score)
    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def recover_transform(
    coords_A: NDArray[np.float64],
    coords_B: NDArray[np.float64],
    pi: NDArray[np.float64],
) -> RigidTransform:
    """
    Recover the best rigid transform mapping source → target coordinates,
    given an OT coupling matrix.

    Parameters
    ----------
    coords_A : (n_A, 2) source spatial coordinates
    coords_B : (n_B, 2) target spatial coordinates
    pi       : (n_A, n_B) coupling matrix from FUGW

    Returns
    -------
    RigidTransform with R, t, score, is_reflected
    """
    coords_A = np.asarray(coords_A, dtype=np.float64)
    coords_B = np.asarray(coords_B, dtype=np.float64)
    pi = np.asarray(pi, dtype=np.float64)

    candidates = enumerate_candidates(coords_A, coords_B, pi)
    return candidates[0]  # best (lowest score)


def apply_transform(
    coords: NDArray[np.float64],
    R: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Apply a rigid transform to coordinates:  y = R x + t

    Parameters
    ----------
    coords : (n, 2)
    R : (2, 2)
    t : (2,)

    Returns
    -------
    transformed : (n, 2)
    """
    coords = np.asarray(coords, dtype=np.float64)
    return (R @ coords.T).T + t
