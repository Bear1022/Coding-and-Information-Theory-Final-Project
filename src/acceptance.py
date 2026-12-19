from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.codebook import Tag36h11Codebook
from src.graymodel import DualGrayModelResult
from src.sampler import bilinear_sample, compute_homography_from_quad, project_canonical_points


def sharpen_tag_values_10x10(values_10x10: np.ndarray, decode_sharpening: float = 0.25) -> np.ndarray:
    """Exact reproduction of upstream AprilRobotics/apriltag apriltag.c `sharpen()`.

    Uses 3x3 4-neighbor Laplacian kernel [[0, -1, 0], [-1, 4, -1], [0, -1, 0]] with zero-boundary padding:
        values_out = values + decode_sharpening * laplacian(values)
    """
    vals = np.asarray(values_10x10, dtype=np.float64)
    if vals.shape != (10, 10):
        raise ValueError(f"Expected (10, 10) values grid, got {vals.shape}")
    if decode_sharpening == 0.0:
        return vals.copy()

    padded = np.pad(vals, pad_width=1, mode="constant", constant_values=0.0)
    lap = (
        4.0 * vals
        - padded[0:10, 1:11]  # up
        - padded[2:12, 1:11]  # down
        - padded[1:11, 0:10]  # left
        - padded[1:11, 2:12]  # right
    )
    return vals + float(decode_sharpening) * lap


def compute_b2a_official_decision_margin(
    cb: Tag36h11Codebook,
    img: np.ndarray,
    quad_corners: np.ndarray,
    gm: DualGrayModelResult,
    decode_sharpening: float = 0.25,
) -> tuple[float, np.ndarray]:
    """B2a: Faithful reproduction of upstream apriltag.c decision_margin calculation.

    Follows upstream quad_decode():
        1. Sample full 10x10 canonical cell centers (-0.5..8.5) and subtract dual-plane threshold tau(x, y).
        2. Apply upstream `sharpen(values, 10, decode_sharpening)`.
           (Pass 0.25 for upstream C default, or 0.0 to match pupil-apriltags int-truncation behavior.)
        3. Initialize white_score_count = 1.0, black_score_count = 1.0 (official pseudocounts!).
        4. Accumulate v > 0 into white_score, else -v into black_score over bit_index = 0..35.
        5. Return min(white_score / white_score_count, black_score / black_score_count) and sharpened v_36.
    """
    if not gm.valid_model:
        return -1.0, np.zeros(cb.nbits, dtype=np.float64)

    H = compute_homography_from_quad(quad_corners, width_at_border=float(cb.width_at_border))
    # Full 10x10 canonical cell centers: gx, gy in {-0.5, 0.5, ..., 8.5}
    coords = np.arange(10, dtype=np.float64) - 0.5
    gx, gy = np.meshgrid(coords, coords)  # gx=x, gy=y, shape (10, 10)
    ix, iy = project_canonical_points(H, gx.ravel(), gy.ravel())
    sampled, valid = bilinear_sample(img, ix, iy)
    sampled_10 = sampled.reshape(10, 10)
    valid_10 = valid.reshape(10, 10)

    c0, c1 = gm.coef_b0, gm.coef_b1
    mu0_10 = c0[0] * gx + c0[1] * gy + c0[2]
    mu1_10 = c1[0] * gx + c1[1] * gy + c1[2]
    tau_10 = 0.5 * (mu0_10 + mu1_10)

    values_10 = np.where(valid_10, sampled_10 - tau_10, 0.0)
    sharp_10 = sharpen_tag_values_10x10(values_10, decode_sharpening=decode_sharpening)

    v_36 = sharp_10[cb.bit_y + 1, cb.bit_x + 1]

    # Exact upstream apriltag.c pseudocount initialization (= 1.0)
    white_score = 0.0
    black_score = 0.0
    white_count = 1.0
    black_count = 1.0
    for v in v_36:
        if v > 0.0:
            white_score += float(v)
            white_count += 1.0
        else:
            black_score -= float(v)
            black_count += 1.0

    margin = float(min(white_score / white_count, black_score / black_count))
    return margin, v_36


def compute_b2b_quality_stats(
    Y: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    a_min: float = 10.0,
    r_max: float = 1.5,
    low_gamma: float = 0.25,
) -> dict[str, np.ndarray]:
    """Compute Layer 1 absolute quality statistics & B2b pipeline-native normalized reliability stats.

    Returns dict of shape (B,) arrays:
        - R_mean: mean(|r_j|) over 36 bits (also serves as B2b custom normalized margin)
        - R_low:  fraction of bits with |r_j| < low_gamma
        - min_A:  min_j A_j across the 36 cells
    """
    Y_f = np.asarray(Y, dtype=np.float64)
    if Y_f.ndim == 1:
        Y_f = Y_f[None, :]
    mu0_arr = np.broadcast_to(np.asarray(mu0, dtype=np.float64), Y_f.shape)
    mu1_arr = np.broadcast_to(np.asarray(mu1, dtype=np.float64), Y_f.shape)

    tau = 0.5 * (mu0_arr + mu1_arr)
    A = 0.5 * (mu1_arr - mu0_arr)
    A_safe = np.maximum(A, float(a_min))
    r = np.clip((Y_f - tau) / A_safe, -float(r_max), float(r_max))
    abs_r = np.abs(r)

    return {
        "R_mean": abs_r.mean(axis=1),
        "R_low": (abs_r < float(low_gamma)).mean(axis=1),
        "min_A": A.min(axis=1),
    }


@dataclass(frozen=True)
class HypothesisMarginStats:
    """Separates ID+orientation-level margin from ID-only-level margin (V2.4 requirement)."""

    best_idx: np.ndarray              # shape (B,), int32
    D1: np.ndarray                    # shape (B,), float64 best full-hypothesis score
    D2_id_orient: np.ndarray          # shape (B,), float64 2nd best across all 2,348 (ID, rot)
    D2_id_only: np.ndarray            # shape (B,), float64 2nd best strictly from a DIFFERENT tag ID
    raw_margin_id_orient: np.ndarray  # D2_id_orient - D1
    norm_margin_id_orient: np.ndarray # (D2_id_orient - D1) / (D1 + eps)
    raw_margin_id_only: np.ndarray    # D2_id_only - D1
    norm_margin_id_only: np.ndarray   # (D2_id_only - D1) / (D1 + eps)


def compute_id_and_orient_margins(
    cb: Tag36h11Codebook,
    scores_2348: np.ndarray,
    eps: float = 1e-6,
) -> HypothesisMarginStats:
    """Compute both ID+orientation-level and ID-only-level margins from a (B, 2348) score matrix (lower=better)."""
    S = np.asarray(scores_2348, dtype=np.float64)
    if S.ndim == 1:
        S = S[None, :]
    B, n_hyp = S.shape
    if n_hyp != cb.ncodes * 4:
        raise ValueError(f"Expected {cb.ncodes * 4} hypotheses, got {n_hyp}")

    row_idx = np.arange(B)

    # 1. ID + orientation level (top-2 across all 2,348 hypotheses)
    part2 = np.argpartition(S, kth=1, axis=1)[:, :2]
    s0 = S[row_idx, part2[:, 0]]
    s1 = S[row_idx, part2[:, 1]]
    swap = s1 < s0
    best_idx = np.where(swap, part2[:, 1], part2[:, 0]).astype(np.int32)
    D1 = np.where(swap, s1, s0)
    D2_id_orient = np.where(swap, s0, s1)

    # 2. ID-only level: collapse each ID to its best rotation -> shape (B, 587), then take 2nd smallest
    S_per_id = S.reshape(B, cb.ncodes, 4).min(axis=2)  # shape (B, 587)
    part2_id = np.argpartition(S_per_id, kth=1, axis=1)[:, :2]
    id_s0 = S_per_id[row_idx, part2_id[:, 0]]
    id_s1 = S_per_id[row_idx, part2_id[:, 1]]
    D2_id_only = np.maximum(id_s0, id_s1)

    raw_io = D2_id_orient - D1
    norm_io = raw_io / (D1 + eps)
    raw_id = D2_id_only - D1
    norm_id = raw_id / (D1 + eps)

    return HypothesisMarginStats(
        best_idx=best_idx,
        D1=D1,
        D2_id_orient=D2_id_orient,
        D2_id_only=D2_id_only,
        raw_margin_id_orient=raw_io,
        norm_margin_id_orient=norm_io,
        raw_margin_id_only=raw_id,
        norm_margin_id_only=norm_id,
    )


def apply_two_layer_acceptance(
    valid_model: np.ndarray,
    low_contrast_flag: np.ndarray,
    R_mean: np.ndarray,
    R_low: np.ndarray,
    D1: np.ndarray,
    margin: np.ndarray,
    tau_R: float = 0.35,
    tau_low: float = 0.40,
    tau_D: float = np.inf,
    tau_margin: float = 0.0,
) -> np.ndarray:
    """Joint Two-Layer Decoder Acceptance Rule (logical AND; does NOT assume statistical independence).

    Layer 1 (Absolute Observation Quality): valid_model & ~low_contrast & R_mean >= tau_R & R_low <= tau_low
    Layer 2 (Relative Hypothesis Confidence): D1 <= tau_D & margin >= tau_margin
    """
    layer1 = (
        np.asarray(valid_model, dtype=bool)
        & (~np.asarray(low_contrast_flag, dtype=bool))
        & (np.asarray(R_mean, dtype=np.float64) >= float(tau_R))
        & (np.asarray(R_low, dtype=np.float64) <= float(tau_low))
    )
    layer2 = (
        (np.asarray(D1, dtype=np.float64) <= float(tau_D))
        & (np.asarray(margin, dtype=np.float64) >= float(tau_margin))
    )
    return layer1 & layer2