"""Structure of a sensitivity matrix G (n policies x d design parameters).

Row i of G is policy i's sensitivity g_i ~ grad_e J(pi_i, e). PLAN §8 (T2, T3) and §10.7 use
three summaries:

- pairwise cosine between rows (the Gate G1 metric is the mean off-diagonal cosine),
- SVD energy captured by the top-r right singular vectors (Gate G2 uses r = 3),
- the conflict score  kappa = max_{d in span(basis), ||d|| = 1}  min_i g_i . d.

The conflict score is computed exactly, without sampling directions. Write A = G B for an
orthonormal basis B of the search span, so that kappa = max_{||c|| = 1} min_i a_i . c.
- If 0 is not in conv{a_i} (checked with a linear program), a common improving direction
  exists. By convex duality kappa = min_{lambda in simplex} ||A^T lambda|| > 0. This is the
  min-norm point of the convex hull (the MGDA direction), solved as a small QP.
- If 0 is in conv{a_i} and the a_i span the search space, kappa = -(distance from 0 to the hull
  boundary) <= 0, read off the hull's facets (Qhull). If they do not span it, a direction
  orthogonal to every a_i exists and kappa = 0.
On the unit sphere this matches PLAN §8/§9. With ||d|| <= 1 the value could never be negative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull

Array = NDArray[np.float64]


def _as_matrix(G: Array) -> Array:
    G = np.asarray(G, dtype=float)
    if G.ndim != 2 or G.shape[0] < 1 or G.shape[1] < 1:
        raise ValueError("G must be a non-empty (n policies x d parameters) matrix.")
    if not np.all(np.isfinite(G)):
        raise ValueError("G contains non-finite values.")
    return G


# --------------------------------------------------------------------------- cosine


@dataclass(frozen=True)
class CosineResult:
    matrix: Array  # n x n; NaN where a row has zero norm
    mean_off_diagonal: float  # mean over finite off-diagonal entries (NaN if none)


def pairwise_cosine(G: Array) -> CosineResult:
    """Cosine similarity between every pair of policy sensitivity vectors."""
    G = _as_matrix(G)
    norms = np.linalg.norm(G, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = G / norms[:, None]
    unit[norms == 0] = np.nan
    cos = np.clip(unit @ unit.T, -1.0, 1.0)
    off = cos[~np.eye(len(G), dtype=bool)]
    off = off[np.isfinite(off)]
    return CosineResult(cos, float(off.mean()) if off.size else float("nan"))


# --------------------------------------------------------------------------- SVD energy


@dataclass(frozen=True)
class EnergyResult:
    singular_values: Array  # descending
    energy: Array  # energy[r-1] = sum_{i<=r} s_i^2 / sum_i s_i^2, r = 1..min(n, d)
    right_vectors: Array  # rows are right singular vectors (min(n, d) x d)


def svd_energy(G: Array) -> EnergyResult:
    """Fraction of ||G||_F^2 captured by the top-r right singular vectors, for each r.

    G is not centred: a direction shared by all policies is exactly the structure of interest.
    """
    G = _as_matrix(G)
    _, s, vt = np.linalg.svd(G, full_matrices=False)
    total = float(np.sum(s**2))
    if total == 0.0:
        raise ValueError("G is all zeros; the energy is undefined.")
    return EnergyResult(s, np.cumsum(s**2) / total, vt)


def choose_rank(G: Array, energy: float) -> int:
    """Smallest r whose top-r energy is at least `energy` (0 < energy <= 1)."""
    if not 0.0 < energy <= 1.0:
        raise ValueError("energy must be in (0, 1].")
    e = svd_energy(G).energy
    return int(np.searchsorted(e, energy - 1e-12) + 1)


# --------------------------------------------------------------------------- conflict score


@dataclass(frozen=True)
class ConflictResult:
    kappa: float  # min_i g_i . direction (the value achieved by `direction`)
    direction: Array  # unit vector in R^d inside span(basis)
    case: str  # "common_ascent" (kappa > 0), "orthogonal" (kappa = 0) or "conflict" (< 0)
    span_dim: int  # dimension of the search span


def _orthonormal_basis(G: Array, basis: Array | None, tol: float) -> Array:
    if basis is None:
        _, s, vt = np.linalg.svd(G, full_matrices=False)
        keep = s > tol * max(1.0, float(s[0]) if s.size else 1.0)
        return vt[keep].T
    B = np.asarray(basis, dtype=float)
    if B.ndim == 1:
        B = B[:, None]
    if B.shape[0] != G.shape[1]:
        raise ValueError("basis must have d rows (one column per basis vector).")
    q, r = np.linalg.qr(B)
    keep = np.abs(np.diag(r)) > tol
    return q[:, keep]


def _zero_in_hull(A: Array) -> bool:
    """LP feasibility: is there lambda >= 0, sum lambda = 1, A^T lambda = 0?"""
    n = A.shape[0]
    res = linprog(
        np.zeros(n),
        A_eq=np.vstack([A.T, np.ones((1, n))]),
        b_eq=np.r_[np.zeros(A.shape[1]), 1.0],
        bounds=[(0, None)] * n,
        method="highs",
    )
    return bool(res.status == 0)


def _min_norm_point(A: Array) -> Array:
    """argmin_{lambda in simplex} ||A^T lambda||^2 (convex QP)."""
    n = A.shape[0]
    Q = A @ A.T
    res = minimize(
        lambda lam: float(lam @ Q @ lam),
        np.full(n, 1.0 / n),
        jac=lambda lam: 2.0 * Q @ lam,
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            {"type": "eq", "fun": lambda lam: lam.sum() - 1.0, "jac": lambda lam: np.ones(n)}
        ],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    lam = np.clip(res.x, 0.0, None)
    return A.T @ (lam / lam.sum())


def conflict_score(G: Array, basis: Array | None = None, tol: float = 1e-9) -> ConflictResult:
    """kappa = max over unit d in span(basis) of min_i g_i . d (exact; see module docstring).

    basis=None searches the row space of G. Directions orthogonal to every g_i have no
    first-order effect on any policy, so including them would only clamp kappa at 0.
    """
    G = _as_matrix(G)
    B = _orthonormal_basis(G, basis, tol)
    k = B.shape[1]
    if k == 0:
        raise ValueError("The search span is empty (G is zero or the basis is degenerate).")
    A = G @ B
    if k == 1:
        a = A[:, 0]
        up, down = float(a.min()), float((-a).min())
        sign = 1.0 if up >= down else -1.0
        kappa = max(up, down)
        case = "common_ascent" if kappa > tol else ("conflict" if kappa < -tol else "orthogonal")
        return ConflictResult(kappa, B[:, 0] * sign, case, 1)

    if not _zero_in_hull(A):
        p = _min_norm_point(A)
        c = p / np.linalg.norm(p)
        return ConflictResult(float((A @ c).min()), B @ c, "common_ascent", k)

    if np.linalg.matrix_rank(A, tol=tol * max(1.0, np.abs(A).max())) < k:
        _, _, vt = np.linalg.svd(A)
        c = vt[-1]  # orthogonal to every row of A
        return ConflictResult(float((A @ c).min()), B @ c, "orthogonal", k)

    hull = ConvexHull(A)
    normals, offsets = hull.equations[:, :-1], hull.equations[:, -1]  # n.x + b <= 0 inside
    j = int(np.argmax(offsets))
    c = -normals[j] / np.linalg.norm(normals[j])
    return ConflictResult(float((A @ c).min()), B @ c, "conflict", k)
