from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.codebook import Tag36h11Codebook
from src.decoders import _broadcast_params


@dataclass(frozen=True)
class EAEDecodeBatchResult:
    """Batch decoding output for B3 Error-and-Erasure Decoding (2*S(c) + E <= T_EA, unique candidate)."""

    accepted: np.ndarray          # shape (B,), bool (True iff n_valid == 1)
    pred_hyp_idx: np.ndarray      # shape (B,), int32 (-1 where rejected)
    erasure_count: np.ndarray     # shape (B,), int32 E = |{j : |r_j| < gamma_e}|
    best_s: np.ndarray            # shape (B,), int32 min non-erased Hamming error S(c)
    best_metric: np.ndarray       # shape (B,), int32 min (2*S(c) + E)
    n_valid: np.ndarray           # shape (B,), int32 count of hypotheses with 2*S(c) + E <= t_ea


def decode_error_and_erasure(
    cb: Tag36h11Codebook,
    Y: np.ndarray,
    mu0: float | np.ndarray = 50.0,
    mu1: float | np.ndarray = 210.0,
    gamma_e: float = 0.25,
    t_ea: int = 10,
    a_min: float = 10.0,
) -> EAEDecodeBatchResult:
    """B3: Error-and-Erasure Decoding over all 2,348 rotated tag36h11 hypotheses.

    Algorithm:
        1. Compute r_j = (y_j - tau_j) / max(A_j, a_min).
        2. Mark erasure set E_set = {j : |r_j| < gamma_e}, with count E = |E_set|.
        3. For every hypothesis c in C_rot, compute non-erased Hamming error:
               S(c) = sum_{j not in E_set} 1[v_hat_j != c_j]
        4. Filter candidates satisfying 2*S(c) + E <= t_ea (theoretical unique-decoding bound
           is d_min - 1 = 10; smaller t_ea in {6, 8} acts as a conservative acceptance threshold).
        5. Accept ONLY IF exactly one candidate satisfies the bound (`n_valid == 1`).
    """
    if gamma_e < 0.0:
        raise ValueError(f"gamma_e must be >= 0, got {gamma_e}")
    if t_ea < 0:
        raise ValueError(f"t_ea must be >= 0, got {t_ea}")

    Y_f, mu0_arr, mu1_arr = _broadcast_params(Y, mu0, mu1)
    tau = 0.5 * (mu0_arr + mu1_arr)
    A_safe = np.maximum(0.5 * (mu1_arr - mu0_arr), float(a_min))

    r = (Y_f - tau) / A_safe
    erasure_mask = np.abs(r) < float(gamma_e)         # shape (B, 36), bool
    E = erasure_mask.sum(axis=1).astype(np.int32)     # shape (B,)

    keep = (~erasure_mask).astype(np.float64)         # shape (B, 36), 1 if kept, 0 if erased
    v_hat = (Y_f >= tau).astype(np.float64)

    # Exact vectorized S(c) = sum_j keep_j * (v_hat_j + c_j * (1 - 2*v_hat_j))
    hyp_bin = cb.hyp_bits.astype(np.float64)
    base_s = (keep * v_hat).sum(axis=1, keepdims=True)
    delta_s = keep * (1.0 - 2.0 * v_hat)
    S_mat = np.rint(base_s + delta_s @ hyp_bin.T).astype(np.int32)  # shape (B, 2348)

    metric_mat = 2 * S_mat + E[:, None]
    valid_mask = metric_mat <= int(t_ea)
    n_valid = valid_mask.sum(axis=1).astype(np.int32)

    # Strict uniqueness enforcement: accept iff exactly 1 valid candidate
    accepted = n_valid == 1
    unique_idx = np.argmax(valid_mask, axis=1).astype(np.int32)
    pred_hyp_idx = np.where(accepted, unique_idx, -1).astype(np.int32)

    best_s = S_mat.min(axis=1).astype(np.int32)
    best_metric = (2 * best_s + E).astype(np.int32)

    return EAEDecodeBatchResult(
        accepted=accepted,
        pred_hyp_idx=pred_hyp_idx,
        erasure_count=E,
        best_s=best_s,
        best_metric=best_metric,
        n_valid=n_valid,
    )