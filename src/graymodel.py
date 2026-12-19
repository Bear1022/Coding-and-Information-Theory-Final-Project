from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DualGrayModelResult:
    """Dual 2D linear grayscale plane fit result for a single candidate tag."""

    valid_model: bool               # False if plane fitting failed (and fallback disallowed)
    plane_fallback_flag: bool       # True if at least one border fell back to constant mean
    low_contrast_flag: bool         # True if any cell has A_j < a_min or inverted polarity (A_j <= 0)
    mu0_cells: np.ndarray           # shape (36,) predicted black intensity at data cell centers
    mu1_cells: np.ndarray           # shape (36,) predicted white intensity at data cell centers
    tau_cells: np.ndarray           # shape (36,) local threshold (mu1 + mu0) / 2
    A_cells: np.ndarray             # shape (36,) raw half-contrast (mu1 - mu0) / 2
    A_safe_cells: np.ndarray        # shape (36,) max(A_cells, a_min)
    sigma_border: float             # Border-residual noise estimate std (>= sigma_min)
    coef_b0: np.ndarray             # (a0, b0, c0) for black plane
    coef_b1: np.ndarray             # (a1, b1, c1) for white plane
    n_valid_b0: int
    n_valid_b1: int


def _fit_single_plane(
    xs: np.ndarray,
    ys: np.ndarray,
    vals: np.ndarray,
    valid: np.ndarray,
    cond_max: float = 1e5,
    allow_fallback: bool = True,
) -> tuple[bool, bool, np.ndarray, np.ndarray, int]:
    """Fit z = a*x + b*y + c with strict non-collinearity rank check.

    Returns:
        ok: True if plane (or allowed fallback) succeeded.
        fallback_used: True if constant-mean fallback was triggered.
        coef: shape (3,) array [a, b, c].
        residuals: 1D array of residuals on valid samples.
        dof_used: number of fitted parameters (3 for plane, 1 for constant fallback).
    """
    mask = np.asarray(valid, dtype=bool) & np.isfinite(vals)
    xv = np.asarray(xs, dtype=np.float64)[mask]
    yv = np.asarray(ys, dtype=np.float64)[mask]
    zv = np.asarray(vals, dtype=np.float64)[mask]
    n = xv.size

    if n >= 3:
        X = np.column_stack([xv, yv, np.ones(n, dtype=np.float64)])
        rank = int(np.linalg.matrix_rank(X))
        cond = float(np.linalg.cond(X)) if rank == 3 else np.inf
        if rank == 3 and cond < cond_max:
            coef, _, _, _ = np.linalg.lstsq(X, zv, rcond=None)
            residuals = zv - (X @ coef)
            return True, False, coef.astype(np.float64), residuals, 3

    # Non-collinearity check failed (e.g., clipped outer white border with <3 non-collinear points)
    if allow_fallback and n >= 1:
        mean_val = float(np.mean(zv))
        coef = np.array([0.0, 0.0, mean_val], dtype=np.float64)
        residuals = zv - mean_val
        return True, True, coef, residuals, 1

    return False, False, np.full(3, np.nan, dtype=np.float64), np.empty(0, dtype=np.float64), 0


def fit_dual_gray_planes(
    border_samples: dict[str, np.ndarray],
    bit_x: np.ndarray,
    bit_y: np.ndarray,
    a_min: float = 10.0,
    sigma_min: float = 2.0,
    cond_max: float = 1e5,
    allow_fallback: bool = True,
) -> DualGrayModelResult:
    """Fit separate 2D linear planes to black border (mu0) and white border (mu1) samples.

    Includes V2.4 safeguards:
        - Requires >= 3 non-collinear points (matrix_rank == 3, cond < cond_max) per plane;
          otherwise rejects or uses explicit constant-mean fallback with `plane_fallback_flag=True`.
        - Estimates `sigma_border` strictly as Border-residual noise estimate (floored at `sigma_min`).
        - Flags `low_contrast_flag=True` whenever any data cell has A_j < a_min or inverted polarity.
    """
    ok0, fb0, c0, res0, p0 = _fit_single_plane(
        border_samples["b0_x"],
        border_samples["b0_y"],
        border_samples["b0_vals"],
        border_samples["b0_valid"],
        cond_max=cond_max,
        allow_fallback=allow_fallback,
    )
    ok1, fb1, c1, res1, p1 = _fit_single_plane(
        border_samples["b1_x"],
        border_samples["b1_y"],
        border_samples["b1_vals"],
        border_samples["b1_valid"],
        cond_max=cond_max,
        allow_fallback=allow_fallback,
    )

    n0 = int(res0.size)
    n1 = int(res1.size)
    cx = np.asarray(bit_x, dtype=np.float64) + 0.5
    cy = np.asarray(bit_y, dtype=np.float64) + 0.5

    if not (ok0 and ok1):
        nan36 = np.full(cx.shape, np.nan, dtype=np.float64)
        return DualGrayModelResult(
            valid_model=False,
            plane_fallback_flag=(fb0 or fb1),
            low_contrast_flag=True,
            mu0_cells=nan36,
            mu1_cells=nan36,
            tau_cells=nan36,
            A_cells=nan36,
            A_safe_cells=nan36,
            sigma_border=float(sigma_min),
            coef_b0=c0,
            coef_b1=c1,
            n_valid_b0=n0,
            n_valid_b1=n1,
        )

    mu0_cells = c0[0] * cx + c0[1] * cy + c0[2]
    mu1_cells = c1[0] * cx + c1[1] * cy + c1[2]
    tau_cells = 0.5 * (mu1_cells + mu0_cells)
    A_cells = 0.5 * (mu1_cells - mu0_cells)
    A_safe_cells = np.maximum(A_cells, float(a_min))
    low_contrast_flag = bool(np.any(A_cells < float(a_min)))

    rss = float(np.sum(res0 ** 2) + np.sum(res1 ** 2))
    dof = max(1, (n0 + n1) - (p0 + p1))
    sigma_border = float(np.sqrt(max(float(sigma_min) ** 2, rss / dof)))

    return DualGrayModelResult(
        valid_model=True,
        plane_fallback_flag=(fb0 or fb1),
        low_contrast_flag=low_contrast_flag,
        mu0_cells=mu0_cells,
        mu1_cells=mu1_cells,
        tau_cells=tau_cells,
        A_cells=A_cells,
        A_safe_cells=A_safe_cells,
        sigma_border=sigma_border,
        coef_b0=c0,
        coef_b1=c1,
        n_valid_b0=n0,
        n_valid_b1=n1,
    )


def compute_model3_per_bit_sigma(
    sigma_border: float | np.ndarray,
    cell_var: np.ndarray,
    alpha: float = 1.0,
    sigma_min: float = 2.0,
    sigma_max: float = 60.0,
) -> np.ndarray:
    """Model 3 heuristic local-variance per-bit std:
        sigma_j^2 = max(sigma_min^2, sigma_border^2 + alpha * min(cell_var_j, sigma_max^2))
    Note: cell_var is a heuristic indicator of local spatial heterogeneity (blur, edge bleed,
    occlusion boundary, texture), NOT an unbiased estimator of pure channel noise variance.
    """
    sb_sq = np.asarray(sigma_border, dtype=np.float64) ** 2
    cv_capped = np.minimum(np.maximum(np.asarray(cell_var, dtype=np.float64), 0.0), float(sigma_max) ** 2)
    sigma_sq = np.maximum(float(sigma_min) ** 2, sb_sq + float(alpha) * cv_capped)
    return np.sqrt(sigma_sq)