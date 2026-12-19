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
def compute_far_triad(
    accepted_flags: np.ndarray,
    quad_image_ids: np.ndarray,
    all_neg_image_ids: list[str] | np.ndarray,
) -> dict[str, float | int]:
    """Compute all three V2.4 false-accept metrics strictly conditioned on the candidate proposer.

    Metrics:
        - micro_per_quad_far:           total FP / total proposed quads
        - macro_per_image_far_all:      mean over ALL negative images (0-quad images contribute 0.0)
        - macro_per_image_far_nonempty: mean over negative images that produced >= 1 proposed quad
        - per_image_any_fa_rate:        fraction of ALL negative images having >= 1 false accept
    """
    acc = np.asarray(accepted_flags, dtype=bool)
    q_imgs = np.asarray(quad_image_ids)
    all_imgs = np.asarray(all_neg_image_ids)
    if acc.size != q_imgs.size:
        raise ValueError(f"Length mismatch: accepted={acc.size}, quad_image_ids={q_imgs.size}")

    img_to_idx = {img_id: i for i, img_id in enumerate(all_imgs.tolist())}
    n_imgs = all_imgs.size
    n_quads_per_img = np.zeros(n_imgs, dtype=np.int64)
    n_fp_per_img = np.zeros(n_imgs, dtype=np.int64)

    for is_fp, img_id in zip(acc.tolist(), q_imgs.tolist()):
        if img_id not in img_to_idx:
            raise ValueError(f"quad_image_id {img_id!r} not found in all_neg_image_ids")
        idx = img_to_idx[img_id]
        n_quads_per_img[idx] += 1
        if is_fp:
            n_fp_per_img[idx] += 1

    total_quads = int(n_quads_per_img.sum())
    total_fp = int(n_fp_per_img.sum())
    nonempty = n_quads_per_img > 0
    n_nonempty = int(nonempty.sum())

    micro_far = float(total_fp / total_quads) if total_quads > 0 else 0.0
    per_img_rates_all = np.where(nonempty, n_fp_per_img / np.maximum(n_quads_per_img, 1), 0.0)
    macro_all = float(per_img_rates_all.mean()) if n_imgs > 0 else 0.0
    macro_nonempty = float(per_img_rates_all[nonempty].mean()) if n_nonempty > 0 else 0.0
    any_fa_rate = float(np.mean(n_fp_per_img > 0)) if n_imgs > 0 else 0.0

    # Exact independent-trial 95% upper bound when total_fp == 0 (explicit caveat: assumes i.i.d. quads!)
    indep_zero_upper = float(1.0 - (0.05 ** (1.0 / total_quads))) if (total_fp == 0 and total_quads > 0) else float("nan")

    return {
        "n_neg_images": n_imgs,
        "n_nonempty_images": n_nonempty,
        "n_total_quads": total_quads,
        "n_total_fp": total_fp,
        "micro_per_quad_far": micro_far,
        "macro_per_image_far_all": macro_all,
        "macro_per_image_far_nonempty": macro_nonempty,
        "per_image_any_fa_rate": any_fa_rate,
        "indep_zero_fp_upper95_caveat": indep_zero_upper,
    }


def image_level_cluster_bootstrap(
    accepted_flags: np.ndarray,
    quad_image_ids: np.ndarray,
    all_neg_image_ids: list[str] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Image-level cluster bootstrap 95% CIs (resamples whole images, preserving within-image quad correlation)."""
    acc = np.asarray(accepted_flags, dtype=bool)
    q_imgs = np.asarray(quad_image_ids)
    all_imgs = np.asarray(all_neg_image_ids)
    n_imgs = all_imgs.size
    if n_imgs == 0:
        raise ValueError("all_neg_image_ids cannot be empty")

    img_to_idx = {img_id: i for i, img_id in enumerate(all_imgs.tolist())}
    n_quads = np.zeros(n_imgs, dtype=np.float64)
    n_fp = np.zeros(n_imgs, dtype=np.float64)
    for is_fp, img_id in zip(acc.tolist(), q_imgs.tolist()):
        idx = img_to_idx[img_id]
        n_quads[idx] += 1.0
        if is_fp:
            n_fp[idx] += 1.0

    nonempty = n_quads > 0
    rates_all = np.where(nonempty, n_fp / np.maximum(n_quads, 1.0), 0.0)
    any_fa = (n_fp > 0).astype(np.float64)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_imgs, size=(n_boot, n_imgs))

    b_quads = n_quads[boot_idx]
    b_fp = n_fp[boot_idx]
    b_rates = rates_all[boot_idx]
    b_nonempty = nonempty[boot_idx]
    b_any = any_fa[boot_idx]

    sum_q = b_quads.sum(axis=1)
    micro_samples = np.where(sum_q > 0, b_fp.sum(axis=1) / np.maximum(sum_q, 1.0), 0.0)
    macro_all_samples = b_rates.mean(axis=1)
    cnt_ne = b_nonempty.sum(axis=1)
    macro_ne_samples = np.where(cnt_ne > 0, (b_rates * b_nonempty).sum(axis=1) / np.maximum(cnt_ne, 1.0), 0.0)
    any_fa_samples = b_any.mean(axis=1)

    def ci95(arr: np.ndarray) -> tuple[float, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "micro_per_quad_far_ci95": ci95(micro_samples),
        "macro_per_image_far_all_ci95": ci95(macro_all_samples),
        "macro_per_image_far_nonempty_ci95": ci95(macro_ne_samples),
        "per_image_any_fa_rate_ci95": ci95(any_fa_samples),
    }