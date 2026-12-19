from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from src.codebook import Tag36h11Codebook


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Compute proportion p_hat and 95% Wilson score confidence interval (p_hat, low, high)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k={k} out of bounds for n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def evaluate_decode_outcomes(
    cb: Tag36h11Codebook,
    true_hyp_idx: np.ndarray,
    accepted: np.ndarray,
    pred_hyp_idx: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate positive-tag decoding outcomes with strict ID+orientation correctness.

    Definitions:
        - Correct: accepted AND predicted (ID, rot) == true (ID, rot)
        - Wrong:   accepted AND (wrong ID OR wrong orientation)
        - Reject:  not accepted
        - FER_failure = P(Wrong) + P(Reject) = 1 - P(Correct)
    """
    true_h = np.asarray(true_hyp_idx, dtype=np.int32)
    acc = np.asarray(accepted, dtype=bool)
    pred_h = np.asarray(pred_hyp_idx, dtype=np.int32)
    n = true_h.size

    is_correct = acc & (pred_h == true_h)
    is_reject = ~acc
    is_wrong = acc & (pred_h != true_h)

    # Sub-breakdown of Wrong events: wrong ID vs. right ID with wrong orientation
    true_id = cb.hyp_id[true_h]
    pred_id_safe = np.where(acc, cb.hyp_id[np.maximum(pred_h, 0)], -1)
    is_wrong_id = is_wrong & (pred_id_safe != true_id)
    is_right_id_wrong_rot = is_wrong & (pred_id_safe == true_id)

    n_correct = int(is_correct.sum())
    n_wrong = int(is_wrong.sum())
    n_reject = int(is_reject.sum())
    n_fail = n_wrong + n_reject
    assert n_correct + n_wrong + n_reject == n

    p_corr, corr_lo, corr_hi = wilson_ci(n_correct, n)
    p_wrong, wrong_lo, wrong_hi = wilson_ci(n_wrong, n)
    p_rej, rej_lo, rej_hi = wilson_ci(n_reject, n)
    fer, fer_lo, fer_hi = wilson_ci(n_fail, n)

    return {
        "n_trials": n,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "n_wrong_id": int(is_wrong_id.sum()),
        "n_right_id_wrong_rot": int(is_right_id_wrong_rot.sum()),
        "n_reject": n_reject,
        "p_correct": p_corr,
        "p_correct_ci_lo": corr_lo,
        "p_correct_ci_hi": corr_hi,
        "p_wrong": p_wrong,
        "p_wrong_ci_lo": wrong_lo,
        "p_wrong_ci_hi": wrong_hi,
        "p_reject": p_rej,
        "p_reject_ci_lo": rej_lo,
        "p_reject_ci_hi": rej_hi,
        "fer": fer,
        "fer_ci_lo": fer_lo,
        "fer_ci_hi": fer_hi,
    }


def mcnemar_paired_comparison(
    correct_baseline: np.ndarray,
    correct_proposed: np.ndarray,
    z: float = 1.959963984540054,
) -> dict[str, float | int]:
    """Paired McNemar exact test & paired FER-difference 95% CI (baseline minus proposed).

    Positive `fer_diff` means proposed has LOWER failure rate than baseline.
    """
    a = np.asarray(correct_baseline, dtype=bool)
    b = np.asarray(correct_proposed, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    n = a.size

    both_correct = int(np.sum(a & b))
    baseline_only = int(np.sum(a & ~b))   # baseline right, proposed wrong
    proposed_only = int(np.sum(~a & b))   # proposed right, baseline wrong
    both_wrong = int(np.sum(~a & ~b))

    n_discordant = baseline_only + proposed_only
    if n_discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(min(baseline_only, proposed_only), n_discordant, 0.5, alternative="two-sided").pvalue)

    # Paired difference: FER_baseline - FER_proposed = P(proposed_only) - P(baseline_only)
    p10 = proposed_only / n
    p01 = baseline_only / n
    diff = p10 - p01
    se = float(np.sqrt(max(0.0, (p10 + p01 - diff * diff) / n)))
    ci_lo = diff - z * se
    ci_hi = diff + z * se

    return {
        "n_trials": n,
        "both_correct": both_correct,
        "proposed_only_wins": proposed_only,
        "baseline_only_wins": baseline_only,
        "both_wrong": both_wrong,
        "mcnemar_p_value": p_value,
        "fer_diff_base_minus_prop": float(diff),
        "fer_diff_ci_lo": float(ci_lo),
        "fer_diff_ci_hi": float(ci_hi),
    }