from __future__ import annotations

import csv
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from experiments.exp_false_accept import _score_all_methods, calibrate_threshold_on_val
from src.acceptance import compute_id_and_orient_margins
from src.codebook import Tag36h11Codebook
from src.decoders import (
    decode_gaussian_soft_ml,
    decode_hard_bdd,
    decode_hard_nn,
    decode_model1_weighted_hamming,
)
from src.eae_decoder import decode_error_and_erasure
from src.graymodel import compute_model3_per_bit_sigma
from src.metrics import compute_far_triad, image_level_cluster_bootstrap, wilson_ci
from src.simulator import render_tag_image, snr_cell_db_to_sigma


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")
CACHE_DIR = Path("data/cache")
TAB_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")


def _save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_zero_fp_analysis(
    cb: Tag36h11Codebook,
    neg_val: dict[str, np.ndarray],
    neg_test: dict[str, np.ndarray],
    pos_test: dict[str, np.ndarray],
) -> tuple[list[dict], dict, dict]:
    """Item 1a: Evaluate B4-M1/M2/M3a under strict Val 0-FP calibration (blind) and Test 0-FP (diagnostic)."""
    val_neg_res = _score_all_methods(cb, neg_val)
    test_neg_res = _score_all_methods(cb, neg_test)
    test_pos_res = _score_all_methods(cb, pos_test)
    true_h_test = pos_test["true_h"]

    rows: list[dict] = []
    soft_names = [
        "B4-M1: Norm Score",
        "B4-M2: Gaussian Soft-ML",
        "B4-M3a: Gauss+LocVar",
    ]

    print("=== Item 1a: Strict 0-FP Comparison on Cached COCO Splits ===")
    for name in soft_names:
        val_s = val_neg_res[name]["score"]
        test_neg_s = test_neg_res[name]["score"]
        test_pos_s = test_pos_res[name]["score"]
        pos_ok = test_pos_res[name]["pred"] == true_h_test

        # 1. Blind evaluation: threshold frozen strictly at 0 FP on Validation set
        tau_val_0 = calibrate_threshold_on_val(val_s, target_far=0.0)
        acc_neg_blind = test_neg_s >= tau_val_0
        acc_pos_blind = test_pos_s >= tau_val_0
        corr_blind = int(np.sum(acc_pos_blind & pos_ok))
        rec_b, rec_b_lo, rec_b_hi = wilson_ci(corr_blind, true_h_test.size)
        triad_b = compute_far_triad(acc_neg_blind, neg_test["quad_image_ids"], neg_test["all_image_ids"])
        boot_b = image_level_cluster_bootstrap(
            acc_neg_blind, neg_test["quad_image_ids"], neg_test["all_image_ids"], n_boot=1000, seed=42
        )

        rows.append(
            {
                "method": name,
                "calibration_mode": "blind_val_0fp",
                "threshold": tau_val_0,
                "test_pos_recall": rec_b,
                "test_pos_recall_ci95_lo": rec_b_lo,
                "test_pos_recall_ci95_hi": rec_b_hi,
                **triad_b,
                "micro_far_boot_ci95_lo": boot_b["micro_per_quad_far_ci95"][0],
                "micro_far_boot_ci95_hi": boot_b["micro_per_quad_far_ci95"][1],
                "per_img_any_fa_boot_ci95_lo": boot_b["per_image_any_fa_rate_ci95"][0],
                "per_img_any_fa_boot_ci95_hi": boot_b["per_image_any_fa_rate_ci95"][1],
            }
        )
        print(
            f"  [BLIND Val 0-FP] {name:24s} | tau={tau_val_0:.4f} | "
            f"Test Recall={rec_b:.4f} [{rec_b_lo:.4f}, {rec_b_hi:.4f}] | "
            f"Test FP={triad_b['n_total_fp']} | Micro FAR={triad_b['micro_per_quad_far']:.4e}"
        )

        # 2. Diagnostic (non-blind): exact threshold for 0 FP on Test set
        finite_test = test_neg_s[np.isfinite(test_neg_s)]
        tau_test_0 = float(np.max(finite_test) + 1e-6)
        acc_neg_diag = test_neg_s >= tau_test_0
        acc_pos_diag = test_pos_s >= tau_test_0
        corr_diag = int(np.sum(acc_pos_diag & pos_ok))
        rec_d, rec_d_lo, rec_d_hi = wilson_ci(corr_diag, true_h_test.size)
        triad_d = compute_far_triad(acc_neg_diag, neg_test["quad_image_ids"], neg_test["all_image_ids"])
        boot_d = image_level_cluster_bootstrap(
            acc_neg_diag, neg_test["quad_image_ids"], neg_test["all_image_ids"], n_boot=1000, seed=42
        )

        rows.append(
            {
                "method": name,
                "calibration_mode": "diagnostic_test_0fp_nonblind",
                "threshold": tau_test_0,
                "test_pos_recall": rec_d,
                "test_pos_recall_ci95_lo": rec_d_lo,
                "test_pos_recall_ci95_hi": rec_d_hi,
                **triad_d,
                "micro_far_boot_ci95_lo": boot_d["micro_per_quad_far_ci95"][0],
                "micro_far_boot_ci95_hi": boot_d["micro_per_quad_far_ci95"][1],
                "per_img_any_fa_boot_ci95_lo": boot_d["per_image_any_fa_rate_ci95"][0],
                "per_img_any_fa_boot_ci95_hi": boot_d["per_image_any_fa_rate_ci95"][1],
            }
        )
        print(
            f"  [DIAG Test 0-FP] {name:24s} | tau={tau_test_0:.4f} | "
            f"Test Recall={rec_d:.4f} [{rec_d_lo:.4f}, {rec_d_hi:.4f}] | "
            f"Test FP={triad_d['n_total_fp']} (non-blind reference)"
        )

    _save_csv(rows, TAB_DIR / "e5_zero_fp_supplement.csv")
    return rows, test_neg_res, test_pos_res


def run_latency_benchmark(cb: Tag36h11Codebook, neg_test: dict[str, np.ndarray]) -> list[dict]:
    """Item 1b: Benchmark per-quad (B=1) and batched (B=2000) decoding latency with precomputed float64 codebook."""
    vm = neg_test["valid_model"].astype(bool)
    idx_valid = np.flatnonzero(vm)[:2000]
    Y_all = neg_test["Y"][idx_valid].astype(np.float64)
    cv_all = neg_test["cell_var"][idx_valid].astype(np.float64)
    mu0_all = neg_test["mu0"][idx_valid].astype(np.float64)
    mu1_all = neg_test["mu1"][idx_valid].astype(np.float64)
    sb_all = np.maximum(neg_test["sigma_border"][idx_valid].astype(np.float64), 2.0)

    # Precast codebook matrices identically for all methods (reflecting real-time deployment)
    hyp_bip = cb.hyp_bipolar.astype(np.float64)  # (2348, 36)
    hyp_bin = cb.hyp_bits.astype(np.float64)     # (2348, 36)
    nbits = float(cb.nbits)

    def single_b0(y: np.ndarray, m0: np.ndarray, m1: np.ndarray) -> int:
        v_bip = np.where(y >= 0.5 * (m0 + m1), 1.0, -1.0)
        d_h = np.rint((nbits - (hyp_bip @ v_bip)) * 0.5)
        part = np.argpartition(d_h, 1)[:2]
        s0, s1 = d_h[part[0]], d_h[part[1]]
        best_i, best_d, sec_d = (part[1], s1, s0) if s1 < s0 else (part[0], s0, s1)
        if best_d <= 2.0 and sec_d > best_d:
            return int(best_i)
        return -1

    def single_b3(y: np.ndarray, m0: np.ndarray, m1: np.ndarray) -> int:
        tau = 0.5 * (m0 + m1)
        a_safe = np.maximum(0.5 * (m1 - m0), 10.0)
        erased = np.abs((y - tau) / a_safe) < 0.25
        E = int(erased.sum())
        keep = (~erased).astype(np.float64)
        v_hat = (y >= tau).astype(np.float64)
        base_s = float(np.dot(keep, v_hat))
        delta_s = keep * (1.0 - 2.0 * v_hat)
        S_vec = np.rint(base_s + (hyp_bin @ delta_s))
        valid = (2.0 * S_vec + E) <= 10.0
        if int(valid.sum()) == 1:
            return int(np.argmax(valid))
        return -1

    def single_b4_m1(y: np.ndarray, m0: np.ndarray, m1: np.ndarray) -> tuple[int, float]:
        tau = 0.5 * (m0 + m1)
        a_safe = np.maximum(0.5 * (m1 - m0), 10.0)
        w = np.abs(np.clip((y - tau) / a_safe, -1.5, 1.5))
        v_hat = (y >= tau).astype(np.float64)
        scores = float(np.dot(w, v_hat)) + (hyp_bin @ (w * (1.0 - 2.0 * v_hat)))
        part = np.argpartition(scores, 1)[:2]
        s0, s1 = scores[part[0]], scores[part[1]]
        best_i, d1, d2 = (part[1], s1, s0) if s1 < s0 else (part[0], s0, s1)
        return int(best_i), float((d2 - d1) / (d1 + 1e-6))

    def single_b4_m2(y: np.ndarray, m0: np.ndarray, m1: np.ndarray, sb: float) -> tuple[int, float]:
        inv_2s2 = 0.5 / (sb * sb)
        c0 = ((y - m0) ** 2) * inv_2s2
        c1 = ((y - m1) ** 2) * inv_2s2
        scores = float(c0.sum()) + (hyp_bin @ (c1 - c0))
        part = np.argpartition(scores, 1)[:2]
        s0, s1 = scores[part[0]], scores[part[1]]
        best_i, d1, d2 = (part[1], s1, s0) if s1 < s0 else (part[0], s0, s1)
        return int(best_i), float((d2 - d1) / (d1 + 1e-6))

    def single_b4_m3a(y: np.ndarray, m0: np.ndarray, m1: np.ndarray, sb: float, cv: np.ndarray) -> tuple[int, float]:
        sig = compute_model3_per_bit_sigma(sb, cv, alpha=1.0, sigma_min=2.0, sigma_max=60.0)
        denom = 2.0 * (sig ** 2)
        c0 = ((y - m0) ** 2) / denom
        c1 = ((y - m1) ** 2) / denom
        scores = float(c0.sum()) + (hyp_bin @ (c1 - c0))
        part = np.argpartition(scores, 1)[:2]
        s0, s1 = scores[part[0]], scores[part[1]]
        best_i, d1, d2 = (part[1], s1, s0) if s1 < s0 else (part[0], s0, s1)
        return int(best_i), float((d2 - d1) / (d1 + 1e-6))

    # Sanity check: verify single-quad functions match src/ decoders exactly on first 50 quads
    ref_b0 = decode_hard_bdd(cb, Y_all[:50], mu0_all[:50], mu1_all[:50], max_hamming=2)
    ref_b3 = decode_error_and_erasure(cb, Y_all[:50], mu0_all[:50], mu1_all[:50], gamma_e=0.25, t_ea=10, a_min=10.0)
    ref_m1 = decode_model1_weighted_hamming(cb, Y_all[:50], mu0_all[:50], mu1_all[:50], a_min=10.0, r_max=1.5)
    ref_m2 = decode_gaussian_soft_ml(cb, Y_all[:50], mu0_all[:50], mu1_all[:50], sigma=sb_all[:50, None])
    sig_ref = compute_model3_per_bit_sigma(sb_all[:50, None], cv_all[:50], alpha=1.0, sigma_min=2.0, sigma_max=60.0)
    ref_m3a = decode_gaussian_soft_ml(cb, Y_all[:50], mu0_all[:50], mu1_all[:50], sigma=sig_ref)

    for k in range(50):
        assert single_b0(Y_all[k], mu0_all[k], mu1_all[k]) == int(ref_b0.pred_hyp_idx[k])
        assert single_b3(Y_all[k], mu0_all[k], mu1_all[k]) == int(ref_b3.pred_hyp_idx[k])
        assert single_b4_m1(Y_all[k], mu0_all[k], mu1_all[k])[0] == int(ref_m1.pred_hyp_idx[k])
        assert single_b4_m2(Y_all[k], mu0_all[k], mu1_all[k], float(sb_all[k]))[0] == int(ref_m2.pred_hyp_idx[k])
        assert single_b4_m3a(Y_all[k], mu0_all[k], mu1_all[k], float(sb_all[k]), cv_all[k])[0] == int(ref_m3a.pred_hyp_idx[k])

    # Warm-up BLAS
    _ = hyp_bin @ Y_all[0]

    n_single = 1000
    n_batch_reps = 20
    n_batch = Y_all.shape[0]
    rows: list[dict] = []

    print(f"\n=== Item 1b: Decoder Latency Benchmark (Single B=1 x {n_single}, Batched B={n_batch} x {n_batch_reps}) ===")

    single_specs = [
        ("B0: Hard-BDD (t<=2)", lambda k: single_b0(Y_all[k], mu0_all[k], mu1_all[k])),
        ("B3: EAE (T=10)", lambda k: single_b3(Y_all[k], mu0_all[k], mu1_all[k])),
        ("B4-M1: Norm Score + Margin", lambda k: single_b4_m1(Y_all[k], mu0_all[k], mu1_all[k])),
        ("B4-M2: Gaussian Soft-ML + Margin", lambda k: single_b4_m2(Y_all[k], mu0_all[k], mu1_all[k], float(sb_all[k]))),
        ("B4-M3a: Gauss+LocVar + Margin", lambda k: single_b4_m3a(Y_all[k], mu0_all[k], mu1_all[k], float(sb_all[k]), cv_all[k])),
    ]

    def batch_b4(model: str) -> None:
        if model == "M1":
            tau = 0.5 * (mu0_all + mu1_all)
            a_safe = np.maximum(0.5 * (mu1_all - mu0_all), 10.0)
            w = np.abs(np.clip((Y_all - tau) / a_safe, -1.5, 1.5))
            v_hat = (Y_all >= tau).astype(np.float64)
            scores = (w * v_hat).sum(axis=1, keepdims=True) + (w * (1.0 - 2.0 * v_hat)) @ hyp_bin.T
        elif model == "M2":
            denom = 2.0 * (sb_all[:, None] ** 2)
            c0 = ((Y_all - mu0_all) ** 2) / denom
            c1 = ((Y_all - mu1_all) ** 2) / denom
            scores = c0.sum(axis=1, keepdims=True) + (c1 - c0) @ hyp_bin.T
        else:
            sig = compute_model3_per_bit_sigma(sb_all[:, None], cv_all, alpha=1.0, sigma_min=2.0, sigma_max=60.0)
            denom = 2.0 * (sig ** 2)
            c0 = ((Y_all - mu0_all) ** 2) / denom
            c1 = ((Y_all - mu1_all) ** 2) / denom
            scores = c0.sum(axis=1, keepdims=True) + (c1 - c0) @ hyp_bin.T
        _ = compute_id_and_orient_margins(cb, scores, eps=1e-6)

    batch_specs = {
        "B0: Hard-BDD (t<=2)": lambda: decode_hard_bdd(cb, Y_all, mu0_all, mu1_all, max_hamming=2),
        "B3: EAE (T=10)": lambda: decode_error_and_erasure(cb, Y_all, mu0_all, mu1_all, gamma_e=0.25, t_ea=10, a_min=10.0),
        "B4-M1: Norm Score + Margin": lambda: batch_b4("M1"),
        "B4-M2: Gaussian Soft-ML + Margin": lambda: batch_b4("M2"),
        "B4-M3a: Gauss+LocVar + Margin": lambda: batch_b4("M3a"),
    }

    for name, fn_single in single_specs:
        times_s = np.empty(n_single, dtype=np.float64)
        for k in range(n_single):
            t0 = time.perf_counter()
            fn_single(k)
            times_s[k] = time.perf_counter() - t0

        fn_batch = batch_specs[name]
        fn_batch()  # warm-up
        bt0 = time.perf_counter()
        for _ in range(n_batch_reps):
            fn_batch()
        batch_sec_per_quad = (time.perf_counter() - bt0) / (n_batch_reps * n_batch)

        row = {
            "method": name,
            "single_n_quads": n_single,
            "single_mean_ms": float(times_s.mean() * 1e3),
            "single_median_ms": float(np.median(times_s) * 1e3),
            "single_p95_ms": float(np.percentile(times_s, 95) * 1e3),
            "single_mean_us": float(times_s.mean() * 1e6),
            "batched_B": n_batch,
            "batched_reps": n_batch_reps,
            "batched_mean_ms_per_quad": float(batch_sec_per_quad * 1e3),
            "batched_mean_us_per_quad": float(batch_sec_per_quad * 1e6),
        }
        rows.append(row)
        print(
            f"  {name:32s} | Single (B=1): mean={row['single_mean_ms']:.4f} ms "
            f"(median={row['single_median_ms']:.4f} ms, P95={row['single_p95_ms']:.4f} ms) | "
            f"Batched (B={n_batch}): {row['batched_mean_ms_per_quad']:.4f} ms/quad ({row['batched_mean_us_per_quad']:.1f} us/quad)"
        )

    _save_csv(rows, TAB_DIR / "e5_decoder_latency.csv")
    return rows


def regenerate_fixed_figures(
    cb: Tag36h11Codebook,
    neg_test: dict[str, np.ndarray],
    pos_test: dict[str, np.ndarray],
    test_neg_res: dict,
    test_pos_res: dict,
) -> None:
    """Item 3: Regenerate fig1c, fig1d (tight bounding box, no title clipping) and fig3a (lexsort, no sawtooth)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.3})

    # --- 1. Fix fig1c from saved e1_awgn_unclipped.csv ---
    snrs, agrees = [], []
    with (TAB_DIR / "e1_awgn_unclipped.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == "Gaussian Soft-ML":
                snrs.append(float(r["snr_cell_db"]))
                agrees.append(float(r["m1_m2_ranking_agreement"]) * 100.0)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(snrs, agrees, "o-", color="#009E73", linewidth=2, markersize=6)
    ax.set_ylim(95.0, 101.0)
    ax.set_xlabel(r"Cell-Level $\mathrm{SNR}_{\mathrm{cell}}$ (dB)")
    ax.set_ylabel("Best-Hypothesis Agreement (%)")
    ax.set_title("Proposition Check: Unclipped Model 1 vs. Model 2 (Uniform Contrast)", fontsize=10.8, pad=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1c_model1_vs_model2_agreement.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / "fig1c_model1_vs_model2_agreement.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # --- 2. Fix fig1d (exact same RNG=2026 case ID=377, rot=2, with tight bbox and ample top padding) ---
    black_val, white_val = 50.0, 210.0
    rng_vis = np.random.default_rng(2026)
    vis_snr = 0.0
    vis_sigma = snr_cell_db_to_sigma(vis_snr, black_val=black_val, white_val=white_val)
    tau = 0.5 * (black_val + white_val)
    A = 0.5 * (white_val - black_val)

    cand_h = rng_vis.integers(0, cb.hyp_bits.shape[0], size=400, dtype=np.int32)
    clean_mu = np.where(cb.hyp_bits[cand_h] == 1, white_val, black_val)
    Y_vis = clean_mu + rng_vis.normal(0.0, vis_sigma, size=clean_mu.shape)

    ra = decode_hard_bdd(cb, Y_vis, black_val, white_val, max_hamming=2)
    rb = decode_hard_nn(cb, Y_vis, black_val, white_val, rng=rng_vis)
    rc = decode_gaussian_soft_ml(cb, Y_vis, black_val, white_val, sigma=vis_sigma, rng=rng_vis)

    ideal = np.flatnonzero((~ra.accepted) & (rb.pred_hyp_idx != cand_h) & (rc.pred_hyp_idx == cand_h))
    pick = int(ideal[0])
    h_true = int(cand_h[pick])
    tid, rot = int(cb.hyp_id[h_true]), int(cb.hyp_rot[h_true])
    y_sample = Y_vis[pick]
    true_bits = cb.hyp_bits[h_true]
    hard_bits = (y_sample >= tau).astype(np.uint8)
    bit_err_mask = (hard_bits != true_bits).astype(np.float64)
    r_vals = (y_sample - tau) / A

    clean_img, _ = render_tag_image(cb, tid, rot=rot, black_val=black_val, white_val=white_val, cell_px=12, pad_cells=0)
    noisy_canvas10 = cb.bits_to_canvas10x10(true_bits, black_val=black_val, white_val=white_val)
    noisy_canvas10[cb.bit_y + 1, cb.bit_x + 1] = np.clip(y_sample, 0.0, 255.0)
    noisy_img = np.repeat(np.repeat(noisy_canvas10, 12, axis=0), 12, axis=1)

    grid_err = cb.values_to_grid6x6(bit_err_mask)
    grid_rel = cb.values_to_grid6x6(np.abs(r_vals))

    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.9))
    axes[0].imshow(clean_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Clean Tag\nID={tid}, rot={rot}", fontsize=10.5, pad=8)
    axes[1].imshow(noisy_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Noisy Cells (SNR={vis_snr:.0f} dB)\n{int(bit_err_mask.sum())} hard bit errors", fontsize=10.5, pad=8)
    axes[2].imshow(grid_err, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(
        f"Hard Errors (6x6)\nBDD: REJ | NN: ID={cb.hyp_id[rb.pred_hyp_idx[pick]]},r={cb.hyp_rot[rb.pred_hyp_idx[pick]]}",
        fontsize=10.5,
        pad=8,
    )
    im = axes[3].imshow(grid_rel, cmap="viridis", vmin=0, vmax=1.5)
    axes[3].set_title(
        f"Soft Reliability |r_j|\nSoft-ML: ID={cb.hyp_id[rc.pred_hyp_idx[pick]]},r={cb.hyp_rot[rc.pred_hyp_idx[pick]]} (OK)",
        fontsize=10.5,
        pad=8,
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1d_visual_case_study.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / "fig1d_visual_case_study.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # --- 3. Fix fig3a (use np.lexsort((recs, fars)) to remove sawtooth on tied FAR values) ---
    true_h_test = pos_test["true_h"]
    n_test_quads = len(neg_test["quad_image_ids"])

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    curve_styles = [
        ("B2a: Hard(t<=4)+OffMargin(0.25)", "--", "#D55E00"),
        ("B2a: Hard(t<=4)+OffMargin(0.00)", ":", "#E69F00"),
        ("B2b: Hard(t<=4)+R_mean", "-.", "#0072B2"),
        ("B4-M1: Norm Score", "-", "#56B4E9"),
        ("B4-M2: Gaussian Soft-ML", "-", "#009E73"),
        ("B4-M3a: Gauss+LocVar", "--", "#333333"),
    ]
    for name, ls, color in curve_styles:
        neg_s = test_neg_res[name]["score"]
        pos_s = test_pos_res[name]["score"]
        pos_ok = test_pos_res[name]["pred"] == true_h_test

        finite_neg = neg_s[np.isfinite(neg_s)]
        if finite_neg.size == 0:
            continue
        quantiles = np.unique(np.concatenate([np.linspace(0.0, 0.99, 60), np.linspace(0.99, 0.9999, 60)]))
        taus = np.unique(np.quantile(finite_neg, quantiles))

        fars, recs = [], []
        for t in taus:
            far = float(np.mean(neg_s >= t))
            rec = float(np.mean((pos_s >= t) & pos_ok))
            if far > 0:
                fars.append(far)
                recs.append(rec)
        if fars:
            fars_arr = np.array(fars)
            recs_arr = np.array(recs)
            # Primary sort by FAR ascending, secondary sort by Recall ascending -> eliminates sawtooth
            order = np.lexsort((recs_arr, fars_arr))
            ax.plot(fars_arr[order], recs_arr[order], linestyle=ls, color=color, linewidth=2.1, label=name)

    point_styles = [
        ("B0: Hard-BDD (t<=2)", "s", "#D55E00", 8),
        ("B1: Hard-BDD (t<=3)", "^", "#CC79A7", 8),
        ("B1: Hard-BDD (t<=4)", "v", "#882255", 8),
        ("B3: EAE (T=6, g=0.25)", "P", "#E69F00", 9),
        ("B3: EAE (T=10, g=0.25)", "*", "#AA4499", 11),
    ]
    for name, mk, color, ms in point_styles:
        acc_neg = test_neg_res[name]["fixed_acc"]
        acc_pos = test_pos_res[name]["fixed_acc"]
        n_fp = int(acc_neg.sum())
        far_val = n_fp / n_test_quads
        rec_val = float(np.mean(acc_pos & (test_pos_res[name]["pred"] == true_h_test)))
        x_val = max(far_val, 1.0 / (2.0 * n_test_quads))
        lbl = name + (" (0 FP)" if n_fp == 0 else "")
        ax.plot(x_val, rec_val, marker=mk, color=color, markersize=ms, linestyle="None", label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(max(1e-5, 1.0 / (2.5 * n_test_quads)), 0.25)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel(r"Held-out Test Micro Per-Quad False-Accept Rate $P(\mathrm{FA} \mid Q_{\mathrm{Python}})$ (log scale)")
    ax.set_ylabel(r"Held-out Test Positive Recall $P(\mathrm{Correct} \mid Q_{\mathrm{Python}})$")
    ax.set_title("E5: ROC Curve on Real COCO val2017 Background Quads (Blind Test)")
    ax.legend(loc="lower right", fontsize=8.3, ncol=1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3a_roc_natural_clutter.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / "fig3a_roc_natural_clutter.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    print(f"\n=== Item 3: Regenerated fig1c, fig1d, and fig3a cleanly in '{FIG_DIR}' ===")


def main() -> None:
    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)
    neg_val = dict(np.load(CACHE_DIR / "neg_val_quads.npz", allow_pickle=True))
    neg_test = dict(np.load(CACHE_DIR / "neg_test_quads.npz", allow_pickle=True))
    pos_test = dict(np.load(CACHE_DIR / "pos_test_quads.npz", allow_pickle=True))

    _, test_neg_res, test_pos_res = run_zero_fp_analysis(cb, neg_val, neg_test, pos_test)
    run_latency_benchmark(cb, neg_test)
    regenerate_fixed_figures(cb, neg_test, pos_test, test_neg_res, test_pos_res)


if __name__ == "__main__":
    main()