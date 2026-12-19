from pathlib import Path
import numpy as np
import pytest

from src.codebook import Tag36h11Codebook
from src.decoders import decode_gaussian_soft_ml, decode_weighted_hamming_custom
from src.eae_decoder import decode_error_and_erasure
from src.graymodel import compute_model3_per_bit_sigma, fit_dual_gray_planes
from src.sampler import sample_border_pixels, sample_data_cells_subpixel
from src.simulator import render_tag_image


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")


@pytest.fixture(scope="module")
def cb() -> Tag36h11Codebook:
    return Tag36h11Codebook.from_c_source(UPSTREAM_PATH)


def test_border_sampling_and_dual_plane_affine_illumination(cb: Tag36h11Codebook) -> None:
    """Under exact affine illumination Y = b(x,y) + g(x,y)*X, dual planes must recover local mu0, mu1 & A_j."""
    black_val, white_val = 50.0, 210.0
    img_clean, corners = render_tag_image(
        cb, tag_id=7, rot=1, black_val=black_val, white_val=white_val, cell_px=16, pad_cells=1
    )
    H_img, W_img = img_clean.shape
    yy, xx = np.meshgrid(np.arange(H_img, dtype=np.float64), np.arange(W_img, dtype=np.float64), indexing="ij")
    xn = xx / (W_img - 1.0)
    yn = yy / (H_img - 1.0)

    # Apply spatially varying offset b(x,y) AND multiplicative gain g(x,y)
    b_map = 15.0 + 25.0 * xn - 10.0 * yn
    g_map = 1.0 - 0.55 * xn  # left side full contrast (1.0), right side low contrast (0.45)
    img_affine = b_map + g_map * img_clean

    border = sample_border_pixels(img_affine, corners, width_at_border=8)
    assert border["b0_vals"].shape == (28,) and np.all(border["b0_valid"])
    assert border["b1_vals"].shape == (36,) and np.all(border["b1_valid"])

    gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=10.0, sigma_min=2.0)
    assert gm.valid_model is True
    assert gm.plane_fallback_flag is False
    assert gm.low_contrast_flag is False

    # Verify contrast A_j matches exact analytical affine gain across left vs right cells!
    left_mask = cb.bit_x == 1
    right_mask = cb.bit_x == 6
    x_left_px = (1 + 2.5) * 16 - 0.5   # 55.5
    x_right_px = (1 + 7.5) * 16 - 0.5  # 135.5
    expected_A_left = (1.0 - 0.55 * (x_left_px / (W_img - 1.0))) * 0.5 * (white_val - black_val)
    expected_A_right = (1.0 - 0.55 * (x_right_px / (W_img - 1.0))) * 0.5 * (white_val - black_val)
    assert np.isclose(gm.A_cells[left_mask].mean(), expected_A_left, atol=1e-6)
    assert np.isclose(gm.A_cells[right_mask].mean(), expected_A_right, atol=1e-6)
    assert gm.A_cells[left_mask].mean() > gm.A_cells[right_mask].mean() + 18.0

    # Verify subpixel cell mean matches clean predicted mu0/mu1 at all 36 cells
    y_mean, cell_var, valid = sample_data_cells_subpixel(img_affine, corners, cb.bit_x, cb.bit_y)
    assert np.all(valid)
    true_bits = cb.hyp_bits[cb.get_hypothesis_index(7, 1)]
    expected_mu = np.where(true_bits == 1, gm.mu1_cells, gm.mu0_cells)
    assert np.allclose(y_mean, expected_mu, atol=1.0)


def test_dual_plane_collinear_border_rejection_and_fallback(cb: Tag36h11Codebook) -> None:
    """When outer white border has only collinear points (e.g., clipped image), rank check must trigger."""
    img, corners = render_tag_image(cb, tag_id=0, rot=0, black_val=50.0, white_val=210.0, cell_px=12, pad_cells=1)
    border = sample_border_pixels(img, corners, width_at_border=8)

    # Artificially invalidate all white border points except 5 points on the top line y = -0.5 (collinear!)
    collinear_valid = border["b1_y"] == -0.5
    border["b1_valid"] = collinear_valid

    # Mode 1: disallow fallback -> must reject model
    gm_strict = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, allow_fallback=False)
    assert gm_strict.valid_model is False

    # Mode 2: allow fallback -> valid but plane_fallback_flag MUST be True
    gm_fb = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, allow_fallback=True)
    assert gm_fb.valid_model is True
    assert gm_fb.plane_fallback_flag is True
    assert np.allclose(gm_fb.mu1_cells, 210.0)


def test_eae_decoder_uniqueness_and_bruteforce_match(cb: Tag36h11Codebook) -> None:
    """Verify B3 (EAE) matches brute-force S(c), honors 2S+E <= T_EA, and strictly enforces uniqueness."""
    mu0, mu1 = 50.0, 210.0
    tau = 0.5 * (mu0 + mu1)
    true_h = cb.get_hypothesis_index(tag_id=12, rot=3)
    bits = cb.hyp_bits[true_h].copy()
    y = np.where(bits == 1, mu1, mu0).astype(np.float64)

    # Case 1: 6 erasures (at threshold tau -> r=0) + 2 hard errors -> 2*2 + 6 = 10
    y[[0, 1, 2, 3, 4, 5]] = tau
    y[10] = mu0 if bits[10] == 1 else mu1
    y[11] = mu0 if bits[11] == 1 else mu1

    # At theoretical unique-decoding bound T_EA = 10 -> MUST accept uniquely!
    res10 = decode_error_and_erasure(cb, y[None, :], mu0, mu1, gamma_e=0.25, t_ea=10)
    assert int(res10.erasure_count[0]) == 6
    assert int(res10.best_s[0]) == 2
    assert int(res10.n_valid[0]) == 1
    assert bool(res10.accepted[0]) is True
    assert int(res10.pred_hyp_idx[0]) == true_h

    # At conservative T_EA = 8 -> 10 > 8 -> MUST reject (n_valid == 0)!
    res8 = decode_error_and_erasure(cb, y[None, :], mu0, mu1, gamma_e=0.25, t_ea=8)
    assert int(res8.n_valid[0]) == 0
    assert bool(res8.accepted[0]) is False
    assert int(res8.pred_hyp_idx[0]) == -1

    # Case 2: All 36 erased -> E=36 > 10 -> MUST reject!
    y_gray = np.full((1, 36), tau, dtype=np.float64)
    res_gray = decode_error_and_erasure(cb, y_gray, mu0, mu1, gamma_e=0.25, t_ea=10)
    assert int(res_gray.erasure_count[0]) == 36
    assert bool(res_gray.accepted[0]) is False

    # Case 3: Ambiguity test — intentionally relax t_ea beyond d_rot-1 so >=2 candidates pass -> MUST reject!
    res_ambig = decode_error_and_erasure(cb, y[None, :], mu0, mu1, gamma_e=0.25, t_ea=30)
    assert int(res_ambig.n_valid[0]) >= 2
    assert bool(res_ambig.accepted[0]) is False
    assert int(res_ambig.pred_hyp_idx[0]) == -1


def test_model3_sigma_bounds_and_m3b_decoder(cb: Tag36h11Codebook) -> None:
    """Verify Model 3a sigma clamping [sigma_min, ...] and Model 3b weighted Hamming run cleanly without NaN."""
    extreme_var = np.array([0.0, 1e9] + [25.0] * 34, dtype=np.float64)
    sig = compute_model3_per_bit_sigma(sigma_border=2.0, cell_var=extreme_var, alpha=1.0, sigma_min=2.0, sigma_max=60.0)
    assert np.all(np.isfinite(sig))
    assert np.isclose(sig[0], 2.0)
    assert np.isclose(sig[1], np.sqrt(4.0 + 3600.0))

    true_h = cb.get_hypothesis_index(5, 0)
    y = np.where(cb.hyp_bits[true_h] == 1, 210.0, 50.0)[None, :]
    res_m3a = decode_gaussian_soft_ml(cb, y, mu0=50.0, mu1=210.0, sigma=sig[None, :])
    res_m3b = decode_weighted_hamming_custom(cb, y, mu0=50.0, mu1=210.0, weights=(1.0 / (sig ** 2))[None, :])
    assert int(res_m3a.pred_hyp_idx[0]) == true_h
    assert int(res_m3b.pred_hyp_idx[0]) == true_h