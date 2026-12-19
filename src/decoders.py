from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.codebook import Tag36h11Codebook


@dataclass(frozen=True)
class DecodeBatchResult:
    """Batch decoding output across B observations."""

    accepted: np.ndarray        # shape (B,), bool
    pred_hyp_idx: np.ndarray    # shape (B,), int32 (-1 where rejected)
    best_score: np.ndarray      # shape (B,), float64 (lower is better: Hamming dist or NLL/weighted dist)
    second_score: np.ndarray    # shape (B,), float64 (second-best full hypothesis score)
    n_ties: np.ndarray          # shape (B,), int32 (number of hypotheses tied for best_score)


def _broadcast_params(
    Y: np.ndarray,
    mu0: float | np.ndarray,
    mu1: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Y_f = np.asarray(Y, dtype=np.float64)
    if Y_f.ndim == 1:
        Y_f = Y_f[None, :]
    if Y_f.ndim != 2:
        raise ValueError(f"Expected Y shape (B, nbits) or (nbits,), got {Y_f.shape}")
    mu0_arr = np.broadcast_to(np.asarray(mu0, dtype=np.float64), Y_f.shape)
    mu1_arr = np.broadcast_to(np.asarray(mu1, dtype=np.float64), Y_f.shape)
    return Y_f, mu0_arr, mu1_arr


def _select_top2_min(
    scores: np.ndarray,
    rng: np.random.Generator | None = None,
    tie_atol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select best index, best score, second-best score, and tie count along axis=1.

    If tie_atol >= 0 and multiple hypotheses achieve the minimum score, breaks ties uniformly
    at random when `rng` is provided (preventing systematic bias toward lower tag IDs).
    """
    part_idx = np.argpartition(scores, kth=1, axis=1)[:, :2]
    row_idx = np.arange(scores.shape[0])
    s0 = scores[row_idx, part_idx[:, 0]]
    s1 = scores[row_idx, part_idx[:, 1]]

    swap = s1 < s0
    best_idx = np.where(swap, part_idx[:, 1], part_idx[:, 0]).astype(np.int32)
    best_score = np.where(swap, s1, s0).astype(np.float64)
    second_score = np.where(swap, s0, s1).astype(np.float64)

    if tie_atol == 0.0:
        tie_mask = scores == best_score[:, None]
    else:
        tie_mask = np.abs(scores - best_score[:, None]) <= tie_atol
    n_ties = tie_mask.sum(axis=1).astype(np.int32)

    if rng is not None:
        tied_rows = np.flatnonzero(n_ties > 1)
        for r in tied_rows:
            candidates = np.flatnonzero(tie_mask[r])
            best_idx[r] = int(rng.choice(candidates))

    return best_idx, best_score, second_score, n_ties


def decode_hard_bdd(
    cb: Tag36h11Codebook,
    Y: np.ndarray,
    mu0: float | np.ndarray = 50.0,
    mu1: float | np.ndarray = 210.0,
    max_hamming: int = 2,
) -> DecodeBatchResult:
    """E1-A: Hard-Decision Bounded-Distance Decoding (accept iff unique minimum d_H <= max_hamming)."""
    Y_f, mu0_arr, mu1_arr = _broadcast_params(Y, mu0, mu1)
    tau = 0.5 * (mu0_arr + mu1_arr)

    v_hat = (Y_f >= tau).astype(np.float64)
    v_bip = 2.0 * v_hat - 1.0
    hyp_bip = cb.hyp_bipolar.astype(np.float64)

    # Exact integer Hamming distance via bipolar dot product
    dots = v_bip @ hyp_bip.T
    d_h = np.rint((cb.nbits - dots) / 2.0).astype(np.int32)

    best_idx, best_score, second_score, n_ties = _select_top2_min(d_h.astype(np.float64), rng=None, tie_atol=0.0)
    accepted = (best_score <= float(max_hamming)) & (n_ties == 1)
    pred_hyp_idx = np.where(accepted, best_idx, -1).astype(np.int32)

    return DecodeBatchResult(
        accepted=accepted,
        pred_hyp_idx=pred_hyp_idx,
        best_score=best_score,
        second_score=second_score,
        n_ties=n_ties,
    )


def decode_hard_nn(
    cb: Tag36h11Codebook,
    Y: np.ndarray,
    mu0: float | np.ndarray = 50.0,
    mu1: float | np.ndarray = 210.0,
    rng: np.random.Generator | None = None,
) -> DecodeBatchResult:
    """E1-B: Unbounded Hard Nearest-Neighbor ML Decoder (always accepts; uniform random tie-break)."""
    Y_f, mu0_arr, mu1_arr = _broadcast_params(Y, mu0, mu1)
    tau = 0.5 * (mu0_arr + mu1_arr)

    v_hat = (Y_f >= tau).astype(np.float64)
    v_bip = 2.0 * v_hat - 1.0
    hyp_bip = cb.hyp_bipolar.astype(np.float64)

    dots = v_bip @ hyp_bip.T
    d_h = np.rint((cb.nbits - dots) / 2.0).astype(np.int32)

    best_idx, best_score, second_score, n_ties = _select_top2_min(d_h.astype(np.float64), rng=rng, tie_atol=0.0)
    accepted = np.ones(Y_f.shape[0], dtype=bool)

    return DecodeBatchResult(
        accepted=accepted,
        pred_hyp_idx=best_idx,
        best_score=best_score,
        second_score=second_score,
        n_ties=n_ties,
    )


def decode_gaussian_soft_ml(
    cb: Tag36h11Codebook,
    Y: np.ndarray,
    mu0: float | np.ndarray = 50.0,
    mu1: float | np.ndarray = 210.0,
    sigma: float | np.ndarray = 20.0,
    rng: np.random.Generator | None = None,
) -> DecodeBatchResult:
    """E1-C: Unbounded Plug-in Gaussian Soft-ML Decoder (Model 2).

    Minimizes exact negative log-likelihood term:
        D_2(c) = sum_j (y_j - mu_{c_j, j})^2 / (2 * sigma_j^2)
    Works identically for scalar sigma (homoscedastic) or per-bit sigma_j (heteroscedastic).
    """
    Y_f, mu0_arr, mu1_arr = _broadcast_params(Y, mu0, mu1)
    sigma_arr = np.broadcast_to(np.asarray(sigma, dtype=np.float64), Y_f.shape)
    if np.any(sigma_arr <= 0.0):
        raise ValueError("sigma must be strictly positive")

    denom = 2.0 * (sigma_arr ** 2)
    cost0 = ((Y_f - mu0_arr) ** 2) / denom  # cost when c_j = 0 (black)
    cost1 = ((Y_f - mu1_arr) ** 2) / denom  # cost when c_j = 1 (white)

    # Exact identity: sum_j [(1 - c_j)*cost0_j + c_j*cost1_j] = sum_j cost0_j + (cost1 - cost0) @ C_bin^T
    hyp_bin = cb.hyp_bits.astype(np.float64)
    scores = cost0.sum(axis=1, keepdims=True) + (cost1 - cost0) @ hyp_bin.T

    best_idx, best_score, second_score, n_ties = _select_top2_min(scores, rng=rng, tie_atol=1e-12)
    accepted = np.ones(Y_f.shape[0], dtype=bool)

    return DecodeBatchResult(
        accepted=accepted,
        pred_hyp_idx=best_idx,
        best_score=best_score,
        second_score=second_score,
        n_ties=n_ties,
    )


def decode_model1_weighted_hamming(
    cb: Tag36h11Codebook,
    Y: np.ndarray,
    mu0: float | np.ndarray = 50.0,
    mu1: float | np.ndarray = 210.0,
    a_min: float = 1e-6,
    r_max: float | None = None,
    rng: np.random.Generator | None = None,
) -> DecodeBatchResult:
    """E1-D: Heuristic Normalized Soft Reliability Score Decoder (Model 1).

    Computes r_j = (y_j - tau_j) / max(A_j, a_min), optionally clipped to [-r_max, +r_max],
    and minimizes weighted Hamming distance:
        D_1(c) = sum_j |r_j| * 1[v_hat_j != c_j]
    """
    Y_f, mu0_arr, mu1_arr = _broadcast_params(Y, mu0, mu1)
    tau = 0.5 * (mu0_arr + mu1_arr)
    A_safe = np.maximum(0.5 * (mu1_arr - mu0_arr), float(a_min))

    r = (Y_f - tau) / A_safe
    if r_max is not None:
        r = np.clip(r, -float(r_max), float(r_max))

    w = np.abs(r)
    v_hat = (Y_f >= tau).astype(np.float64)

    # Exact identity: 1[v_hat_j != c_j] = v_hat_j + c_j * (1 - 2 * v_hat_j)
    hyp_bin = cb.hyp_bits.astype(np.float64)
    base_cost = (w * v_hat).sum(axis=1, keepdims=True)
    delta_cost = w * (1.0 - 2.0 * v_hat)
    scores = base_cost + delta_cost @ hyp_bin.T

    best_idx, best_score, second_score, n_ties = _select_top2_min(scores, rng=rng, tie_atol=1e-12)
    accepted = np.ones(Y_f.shape[0], dtype=bool)

    return DecodeBatchResult(
        accepted=accepted,
        pred_hyp_idx=best_idx,
        best_score=best_score,
        second_score=second_score,
        n_ties=n_ties,
    )
def decode_weighted_hamming_custom(
    cb: Tag36h11Codebook,
    Y: np.ndarray,
    mu0: float | np.ndarray,
    mu1: float | np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator | None = None,
) -> DecodeBatchResult:
    """Weighted Hamming decoder with arbitrary non-negative per-bit weights (e.g., Model 3b: w_j = 1/sigma_j^2).

    Minimizes:
        D_w(c) = sum_j w_j * 1[v_hat_j != c_j]
    """
    Y_f, mu0_arr, mu1_arr = _broadcast_params(Y, mu0, mu1)
    w = np.broadcast_to(np.asarray(weights, dtype=np.float64), Y_f.shape)
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative")

    tau = 0.5 * (mu0_arr + mu1_arr)
    v_hat = (Y_f >= tau).astype(np.float64)

    hyp_bin = cb.hyp_bits.astype(np.float64)
    base_cost = (w * v_hat).sum(axis=1, keepdims=True)
    delta_cost = w * (1.0 - 2.0 * v_hat)
    scores = base_cost + delta_cost @ hyp_bin.T

    best_idx, best_score, second_score, n_ties = _select_top2_min(scores, rng=rng, tie_atol=1e-12)
    accepted = np.ones(Y_f.shape[0], dtype=bool)

    return DecodeBatchResult(
        accepted=accepted,
        pred_hyp_idx=best_idx,
        best_score=best_score,
        second_score=second_score,
        n_ties=n_ties,
    )