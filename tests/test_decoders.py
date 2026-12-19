from pathlib import Path
import numpy as np
import pytest

from src.codebook import Tag36h11Codebook
from src.decoders import (
    decode_gaussian_soft_ml,
    decode_hard_bdd,
    decode_hard_nn,
    decode_model1_weighted_hamming,
)
from src.metrics import evaluate_decode_outcomes, mcnemar_paired_comparison, wilson_ci
from src.simulator import snr_cell_db_to_sigma


UPSTREAM_TAG36H11_PATH = Path("data/upstream/tag36h11.c")


@pytest.fixture(scope="module")
def cb() -> Tag36h11Codebook:
    return Tag36h11Codebook.from_c_source(UPSTREAM_TAG36H11_PATH)


def test_vectorized_decoders_match_bruteforce_exact(cb: Tag36h11Codebook) -> None:
    """Verify fast matrix-multiplied Soft-ML and Model 1 match explicit brute-force formulas to 1e-11."""
    rng = np.random.default_rng(123)
    B = 20
    mu0 = rng.uniform(30.0, 70.0, size=(B, 36))
    mu1 = rng.uniform(180.0, 230.0, size=(B, 36))
    sigma = rng.uniform(10.0, 40.0, size=(B, 36))
    Y = rng.uniform(0.0, 255.0, size=(B, 36))

    # 1. Exact Gaussian Soft-ML vs brute force
    res_ml = decode_gaussian_soft_ml(cb, Y, mu0=mu0, mu1=mu1, sigma=sigma)
    for b in range(B):
        mu_c = np.where(cb.hyp_bits == 1, mu1[b], mu0[b])
        bf_scores = np.sum(((Y[b] - mu_c) ** 2) / (2.0 * (sigma[b] ** 2)), axis=1)
        bf_sorted = np.sort(bf_scores)
        assert np.isclose(res_ml.best_score[b], bf_sorted[0], atol=1e-11)
        assert np.isclose(res_ml.second_score[b], bf_sorted[1], atol=1e-11)
        assert res_ml.pred_hyp_idx[b] == int(np.argmin(bf_scores))

    # 2. Model 1 Weighted Hamming vs brute force
    res_m1 = decode_model1_weighted_hamming(cb, Y, mu0=mu0, mu1=mu1, r_max=1.5)
    tau = 0.5 * (mu0 + mu1)
    A = 0.5 * (mu1 - mu0)
    for b in range(B):
        r = np.clip((Y[b] - tau[b]) / A[b], -1.5, 1.5)
        v_hat = (Y[b] >= tau[b]).astype(np.uint8)
        bf_scores = np.sum(np.abs(r)[None, :] * (cb.hyp_bits != v_hat[None, :]), axis=1)
        bf_sorted = np.sort(bf_scores)
        assert np.isclose(res_m1.best_score[b], bf_sorted[0], atol=1e-11)
        assert np.isclose(res_m1.second_score[b], bf_sorted[1], atol=1e-11)
        assert res_m1.pred_hyp_idx[b] == int(np.argmin(bf_scores))


def test_hard_bdd_t2_exact_boundary(cb: Tag36h11Codebook) -> None:
    """Hard-BDD (t=2) must accept <=2 bit flips and reject 3 bit flips."""
    mu0, mu1 = 50.0, 210.0
    true_h = cb.get_hypothesis_index(tag_id=7, rot=2)
    clean_bits = cb.hyp_bits[true_h].copy()

    # 2 flips -> MUST accept with exact hypothesis
    bits_2err = clean_bits.copy()
    bits_2err[[0, 15]] ^= 1
    Y2 = np.where(bits_2err == 1, mu1, mu0)[None, :]
    r2 = decode_hard_bdd(cb, Y2, mu0=mu0, mu1=mu1, max_hamming=2)
    assert bool(r2.accepted[0]) is True
    assert int(r2.pred_hyp_idx[0]) == true_h
    assert r2.best_score[0] == 2.0

    # 3 flips -> Hard-BDD (t=2) MUST reject, Hard-NN MUST still recover exact hypothesis (since d_rot=11 >= 2*3+1)
    bits_3err = clean_bits.copy()
    bits_3err[[0, 15, 35]] ^= 1
    Y3 = np.where(bits_3err == 1, mu1, mu0)[None, :]
    r3_bdd = decode_hard_bdd(cb, Y3, mu0=mu0, mu1=mu1, max_hamming=2)
    r3_nn = decode_hard_nn(cb, Y3, mu0=mu0, mu1=mu1)
    assert bool(r3_bdd.accepted[0]) is False
    assert int(r3_bdd.pred_hyp_idx[0]) == -1
    assert bool(r3_nn.accepted[0]) is True
    assert int(r3_nn.pred_hyp_idx[0]) == true_h


def test_proposition_model1_equals_model2_under_uniform_contrast(cb: Tag36h11Codebook) -> None:
    """Verify V2.3 Proposition: under uniform A, uniform sigma, and no clipping, Model 1 == Model 2 (100% agreement)."""
    rng = np.random.default_rng(42)
    mu0, mu1 = 50.0, 210.0
    sigma = snr_cell_db_to_sigma(0.0, black_val=mu0, white_val=mu1)

    true_h = rng.integers(0, cb.hyp_bits.shape[0], size=500, dtype=np.int32)
    clean_mu = np.where(cb.hyp_bits[true_h] == 1, mu1, mu0)
    Y = clean_mu + rng.normal(0.0, sigma, size=clean_mu.shape)

    res_m2 = decode_gaussian_soft_ml(cb, Y, mu0=mu0, mu1=mu1, sigma=sigma)
    res_m1 = decode_model1_weighted_hamming(cb, Y, mu0=mu0, mu1=mu1, r_max=None)

    agreement = float(np.mean(res_m2.pred_hyp_idx == res_m1.pred_hyp_idx))
    assert agreement == 1.0


def test_metrics_wrong_orientation_and_mcnemar(cb: Tag36h11Codebook) -> None:
    """Ensure right-ID-wrong-orientation is counted as Wrong (not Correct), and McNemar runs cleanly."""
    h_id0_r0 = cb.get_hypothesis_index(0, 0)
    h_id0_r1 = cb.get_hypothesis_index(0, 1)  # same ID, wrong rotation!
    h_id1_r0 = cb.get_hypothesis_index(1, 0)  # wrong ID!

    true_h = np.array([h_id0_r0, h_id0_r0, h_id0_r0, h_id0_r0], dtype=np.int32)
    accepted = np.array([True, True, True, False], dtype=bool)
    pred_h = np.array([h_id0_r0, h_id0_r1, h_id1_r0, -1], dtype=np.int32)

    m = evaluate_decode_outcomes(cb, true_h, accepted, pred_h)
    assert m["n_correct"] == 1
    assert m["n_wrong"] == 2
    assert m["n_right_id_wrong_rot"] == 1
    assert m["n_wrong_id"] == 1
    assert m["n_reject"] == 1
    assert np.isclose(m["fer"], 0.75)

    p, lo, hi = wilson_ci(0, 100)
    assert p == 0.0 and 0.0 <= lo <= hi <= 1.0

    mc = mcnemar_paired_comparison(
        np.array([True, False, False, False, False, False, False, False, False, False]),
        np.array([True, True, True, True, True, True, True, True, True, False]),
    )
    assert mc["proposed_only_wins"] == 8
    assert mc["baseline_only_wins"] == 0
    assert mc["mcnemar_p_value"] < 0.01