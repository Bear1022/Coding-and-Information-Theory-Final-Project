from pathlib import Path
import cv2
import numpy as np
import pytest

from src.acceptance import (
    apply_two_layer_acceptance,
    compute_b2a_official_decision_margin,
    compute_b2b_quality_stats,
    compute_id_and_orient_margins,
    sharpen_tag_values_10x10,
)
from src.codebook import Tag36h11Codebook
from src.decoders import decode_gaussian_soft_ml
from src.graymodel import fit_dual_gray_planes
from src.metrics import compute_far_triad, image_level_cluster_bootstrap, wilson_ci
from src.quad_proposer import (
    QuadProposerConfig,
    convex_quad_iou,
    match_quad_to_gt,
    order_quad_corners_canonical,
    propose_quads,
)
from src.sampler import sample_border_pixels, sample_data_bits
from src.simulator import render_tag_image


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")


@pytest.fixture(scope="module")
def cb() -> Tag36h11Codebook:
    return Tag36h11Codebook.from_c_source(UPSTREAM_PATH)


def test_quad_proposer_clean_and_warped_dedup_and_decode(cb: Tag36h11Codebook) -> None:
    """Quad proposer must detect & deduplicate clean and warped tags, and recover exact ID."""
    img, gt_corners = render_tag_image(cb, tag_id=23, rot=1, black_val=30.0, white_val=230.0, cell_px=16, pad_cells=2)

    # 1. Clean tag
    quads = propose_quads(img)
    assert len(quads) >= 1
    best_idx, best_iou = match_quad_to_gt(quads, gt_corners, iou_thresh=0.85)
    assert best_idx >= 0 and best_iou >= 0.90

    # Ensure NMS did NOT keep duplicate inner/outer black-border quads with IoU >= 0.70
    for i in range(len(quads)):
        for j in range(i + 1, len(quads)):
            assert convex_quad_iou(quads[i], quads[j]) < QuadProposerConfig().nms_iou_thresh

    # 2. Perspective-warped tag -> propose -> sample -> Soft-ML recovers exact ID=23
    dst_corners = np.array([[70.0, 50.0], [230.0, 65.0], [245.0, 225.0], [55.0, 210.0]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(gt_corners.astype(np.float32), dst_corners)
    warped = cv2.warpPerspective(img, M, (300, 300), flags=cv2.INTER_LINEAR, borderValue=230.0)

    w_quads = propose_quads(warped)
    w_idx, w_iou = match_quad_to_gt(w_quads, dst_corners.astype(np.float64), iou_thresh=0.80)
    assert w_idx >= 0 and w_iou >= 0.85

    y, valid = sample_data_bits(warped, w_quads[w_idx], cb.bit_x, cb.bit_y)
    assert np.all(valid)
    res = decode_gaussian_soft_ml(cb, y[None, :], mu0=30.0, mu1=230.0, sigma=10.0)
    assert int(cb.hyp_id[res.pred_hyp_idx[0]]) == 23


def test_order_quad_corners_canonical_invariance() -> None:
    """Any permutation of a square's 4 corners must map to identical clockwise top-left-first order."""
    base = np.array([[10.0, 20.0], [90.0, 20.0], [90.0, 100.0], [10.0, 100.0]])
    for perm in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 2, 0]):
        ordered = order_quad_corners_canonical(base[list(perm)])
        assert np.allclose(ordered, base)


def test_b2a_official_sharpen_and_decision_margin(cb: Tag36h11Codebook) -> None:
    """Verify upstream Laplacian sharpen math, pseudocount=1, and clean > low-contrast B2a margin."""
    # Exact Laplacian check on single central impulse
    impulse = np.zeros((10, 10), dtype=np.float64)
    impulse[5, 5] = 10.0
    out = sharpen_tag_values_10x10(impulse, decode_sharpening=0.25)
    assert np.isclose(out[5, 5], 10.0 + 0.25 * 40.0)
    assert np.isclose(out[4, 5], -2.5) and np.isclose(out[6, 5], -2.5)
    assert np.isclose(out[5, 4], -2.5) and np.isclose(out[5, 6], -2.5)

    # Clean high-contrast tag vs low-contrast tag
    img_hi, corners = render_tag_image(cb, 7, 0, black_val=40.0, white_val=220.0, cell_px=12, pad_cells=1)
    img_lo, _ = render_tag_image(cb, 7, 0, black_val=115.0, white_val=145.0, cell_px=12, pad_cells=1)

    gm_hi = fit_dual_gray_planes(sample_border_pixels(img_hi, corners), cb.bit_x, cb.bit_y)
    gm_lo = fit_dual_gray_planes(sample_border_pixels(img_lo, corners), cb.bit_x, cb.bit_y)

    m_hi_025, _ = compute_b2a_official_decision_margin(cb, img_hi, corners, gm_hi, decode_sharpening=0.25)
    m_hi_000, _ = compute_b2a_official_decision_margin(cb, img_hi, corners, gm_hi, decode_sharpening=0.0)
    m_lo_025, _ = compute_b2a_official_decision_margin(cb, img_lo, corners, gm_lo, decode_sharpening=0.25)

    assert m_hi_025 > m_lo_025 * 4.0
    assert m_hi_000 > 70.0  # A=90, pseudocount=1 slightly pulls below 90


def test_id_vs_orientation_margin_and_two_layer_acceptance(cb: Tag36h11Codebook) -> None:
    """Verify ID-only margin >= ID+orientation margin, and two-layer acceptance enforces both layers."""
    scores = np.full((1, cb.ncodes * 4), 100.0, dtype=np.float64)
    # Best: ID=5, rot=0 (score 2.0); 2nd best overall: SAME ID=5, rot=1 (score 5.0); 2nd best diff ID: ID=9, rot=2 (score 12.0)
    scores[0, cb.get_hypothesis_index(5, 0)] = 2.0
    scores[0, cb.get_hypothesis_index(5, 1)] = 5.0
    scores[0, cb.get_hypothesis_index(9, 2)] = 12.0

    ms = compute_id_and_orient_margins(cb, scores)
    assert int(ms.best_idx[0]) == cb.get_hypothesis_index(5, 0)
    assert np.isclose(ms.raw_margin_id_orient[0], 3.0)
    assert np.isclose(ms.raw_margin_id_only[0], 10.0)
    assert ms.raw_margin_id_only[0] > ms.raw_margin_id_orient[0]

    # Two-layer acceptance test
    stats = compute_b2b_quality_stats(np.full((2, 36), 210.0), np.full((2, 36), 50.0), np.full((2, 36), 210.0))
    acc = apply_two_layer_acceptance(
        valid_model=np.array([True, True]),
        low_contrast_flag=np.array([False, True]),  # 2nd sample fails Layer 1
        R_mean=stats["R_mean"],
        R_low=stats["R_low"],
        D1=np.array([2.0, 2.0]),
        margin=np.array([5.0, 5.0]),
        tau_R=0.35,
        tau_low=0.40,
        tau_D=10.0,
        tau_margin=2.0,
    )
    assert list(acc) == [True, False]


def test_far_triad_and_cluster_bootstrap_width() -> None:
    """Cluster bootstrap must yield a much wider 95% CI than naive independent Wilson CI under heavy clustering."""
    all_imgs = [f"img_{i:03d}" for i in range(100)]
    # Image 0 has 50 quads ALL false accepts; images 1..99 each have 50 quads ALL rejected (Micro FAR = 1%)
    quad_imgs = np.repeat(all_imgs, 50)
    accepted = np.zeros(5000, dtype=bool)
    accepted[:50] = True

    triad = compute_far_triad(accepted, quad_imgs, all_imgs)
    assert np.isclose(triad["micro_per_quad_far"], 0.01)
    assert np.isclose(triad["macro_per_image_far_all"], 0.01)
    assert np.isclose(triad["per_image_any_fa_rate"], 0.01)

    boot = image_level_cluster_bootstrap(accepted, quad_imgs, all_imgs, n_boot=1000, seed=42)
    b_lo, b_hi = boot["micro_per_quad_far_ci95"]
    _, w_lo, w_hi = wilson_ci(50, 5000)

    # Clustered CI width (~0.03) MUST be far wider than naive i.i.d. Wilson CI width (~0.0055)!
    assert (b_hi - b_lo) > 3.0 * (w_hi - w_lo)

    # Zero-FP case checks exact independent upper bound caveat (~3 / 5000 = 6e-4)
    triad_zero = compute_far_triad(np.zeros(5000, dtype=bool), quad_imgs, all_imgs)
    assert triad_zero["n_total_fp"] == 0
    assert np.isclose(triad_zero["indep_zero_fp_upper95_caveat"], 1.0 - 0.05 ** (1.0 / 5000), rtol=1e-6)