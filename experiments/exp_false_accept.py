from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.acceptance import (
    compute_b2a_official_decision_margin,
    compute_b2b_quality_stats,
    compute_id_and_orient_margins,
)
from src.codebook import Tag36h11Codebook
from src.decoders import decode_hard_bdd
from src.eae_decoder import decode_error_and_erasure
from src.graymodel import compute_model3_per_bit_sigma, fit_dual_gray_planes
from src.metrics import compute_far_triad, image_level_cluster_bootstrap, wilson_ci
from src.quad_proposer import QuadProposerConfig, match_quad_to_gt, propose_quads
from src.sampler import sample_border_pixels, sample_data_cells_subpixel
from src.simulator import render_tag_image, snr_cell_db_to_sigma


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")
CACHE_DIR = Path("data/cache")
FIG_DIR = Path("results/figures")
TAB_DIR = Path("results/tables")


def _sample_contiguous_cells(k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    start = (int(rng.integers(0, 6)), int(rng.integers(0, 6)))
    chosen = [start]
    chosen_set = {start}
    while len(chosen) < k:
        frontier = [
            (r + dr, c + dc)
            for r, c in chosen
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= r + dr < 6 and 0 <= c + dc < 6 and (r + dr, c + dc) not in chosen_set
        ]
        nxt = frontier[int(rng.integers(0, len(frontier)))]
        chosen.append(nxt)
        chosen_set.add(nxt)
    return chosen


def build_positive_quad_cache(
    cb: Tag36h11Codebook,
    n_per_regime: int,
    seed: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Generate independent degraded positive tags in the geometry-valid, decoding-limited regime.

    All positive tags pass through the EXACT same Python Quad Proposer as COCO negatives so
    positive and negative feature distributions share an identical frontend.
    """
    rng = np.random.default_rng(seed)
    cfg = QuadProposerConfig()
    cell_px, pad_cells = 12, 2  # 168x168 px

    regimes = ["blur", "affine_low_contrast", "occlusion", "awgn"]
    true_h_list: list[int] = []
    regime_list: list[str] = []
    Y_list, cv_list, mu0_list, mu1_list = [], [], [], []
    sb_list, vm_list, lc_list = [], [], []
    b2a_m025_list, b2a_m000_list = [], []
    b2a_v025_list, b2a_v000_list = [], []
    rmean_list, rlow_list = [], []

    n_attempted = 0
    n_quad_matched = 0

    for reg in regimes:
        for _ in range(n_per_regime):
            n_attempted += 1
            h_true = int(rng.integers(0, cb.hyp_bits.shape[0]))
            tid, rot = int(cb.hyp_id[h_true]), int(cb.hyp_rot[h_true])
            img, gt_corners = render_tag_image(cb, tid, rot, 50.0, 210.0, cell_px=cell_px, pad_cells=pad_cells)

            if reg == "blur":
                sb = float(rng.uniform(3.2, 6.2))
                img = cv2.GaussianBlur(img, (0, 0), sigmaX=sb, sigmaY=sb, borderType=cv2.BORDER_REPLICATE)
                img = img + rng.normal(0.0, 6.0, size=img.shape)
            elif reg == "affine_low_contrast":
                H_i, W_i = img.shape
                yy, xx = np.meshgrid(np.arange(H_i, dtype=np.float64), np.arange(W_i, dtype=np.float64), indexing="ij")
                c0, c1 = float(gt_corners[0, 0]), float(gt_corners[1, 0])
                tx = (xx - c0) / (c1 - c0)
                ty = (yy - c0) / (c1 - c0)
                g_r = float(rng.uniform(0.15, 0.50))
                b_map = 15.0 + 35.0 * tx - 15.0 * ty
                g_map = 1.0 - (1.0 - g_r) * tx
                img = b_map + g_map * (0.65 * img + 20.0) + rng.normal(0.0, 45.0, size=img.shape)
            elif reg == "occlusion":
                k_occ = int(rng.integers(3, 7))  # 3..6 contiguous cells
                mask_val = float(rng.choice([50.0, 130.0, 210.0]))
                for r, c in _sample_contiguous_cells(k_occ, rng):
                    y0 = (pad_cells + 2 + r) * cell_px
                    x0 = (pad_cells + 2 + c) * cell_px
                    img[y0 : y0 + cell_px, x0 : x0 + cell_px] = mask_val
                img = img + rng.normal(0.0, 6.0, size=img.shape)
            else:  # awgn (cell-level SNR ~ 0..4 dB after 3x3 averaging)
                snr_db = float(rng.uniform(-0.5, 4.0))
                sigma_cell = snr_cell_db_to_sigma(snr_db, 50.0, 210.0)
                # Keep outer black border slightly cleaner or add pixel noise so quad remains detectable
                noise_full = rng.normal(0.0, sigma_cell * 2.5, size=img.shape)
                # Apply full noise inside data region; moderate noise on border to stay in geometry-valid regime
                data_start = (pad_cells + 2) * cell_px
                data_end = (pad_cells + 8) * cell_px
                img = img + rng.normal(0.0, 12.0, size=img.shape)
                img[data_start:data_end, data_start:data_end] += noise_full[data_start:data_end, data_start:data_end]

            img = np.clip(img, 0.0, 255.0)
            quads = propose_quads(img, cfg=cfg)
            q_idx, _ = match_quad_to_gt(quads, gt_corners, iou_thresh=0.70)
            if q_idx < 0:
                continue
            q = quads[q_idx]
            # Verify corner 0 aligns with top-left gt_corners[0] so true_h orientation matches
            if np.linalg.norm(q[0] - gt_corners[0]) > cell_px * 2.5:
                continue
            n_quad_matched += 1

            border = sample_border_pixels(img, q, width_at_border=8)
            gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=10.0, sigma_min=2.0, allow_fallback=True)
            y_m, c_v, v_cells = sample_data_cells_subpixel(img, q, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)
            ok = gm.valid_model and bool(np.all(v_cells))

            if ok:
                m025, v025 = compute_b2a_official_decision_margin(cb, img, q, gm, decode_sharpening=0.25)
                m000, v000 = compute_b2a_official_decision_margin(cb, img, q, gm, decode_sharpening=0.0)
                qs = compute_b2b_quality_stats(y_m, gm.mu0_cells, gm.mu1_cells, a_min=10.0, r_max=1.5, low_gamma=0.25)
                r_mean, r_low = float(qs["R_mean"][0]), float(qs["R_low"][0])
            else:
                m025, m000 = -1.0, -1.0
                v025 = np.zeros(36, dtype=np.float64)
                v000 = np.zeros(36, dtype=np.float64)
                r_mean, r_low = 0.0, 1.0

            true_h_list.append(h_true)
            regime_list.append(reg)
            Y_list.append(np.nan_to_num(y_m, nan=0.0).astype(np.float32))
            cv_list.append(np.nan_to_num(c_v, nan=0.0).astype(np.float32))
            mu0_list.append(np.nan_to_num(gm.mu0_cells, nan=0.0).astype(np.float32))
            mu1_list.append(np.nan_to_num(gm.mu1_cells, nan=255.0).astype(np.float32))
            sb_list.append(float(gm.sigma_border))
            vm_list.append(ok)
            lc_list.append(bool(gm.low_contrast_flag))
            b2a_m025_list.append(float(m025))
            b2a_m000_list.append(float(m000))
            b2a_v025_list.append(v025.astype(np.float32))
            b2a_v000_list.append(v000.astype(np.float32))
            rmean_list.append(r_mean)
            rlow_list.append(r_low)

    print(f"[{label}] Attempted={n_attempted}, Quad-Matched={n_quad_matched} (Pos Quad Recall={n_quad_matched/n_attempted:.3f})")
    return {
        "true_h": np.array(true_h_list, dtype=np.int32),
        "regime": np.array(regime_list, dtype=object),
        "Y": np.array(Y_list, dtype=np.float32),
        "cell_var": np.array(cv_list, dtype=np.float32),
        "mu0": np.array(mu0_list, dtype=np.float32),
        "mu1": np.array(mu1_list, dtype=np.float32),
        "sigma_border": np.array(sb_list, dtype=np.float32),
        "valid_model": np.array(vm_list, dtype=bool),
        "low_contrast_flag": np.array(lc_list, dtype=bool),
        "b2a_margin_025": np.array(b2a_m025_list, dtype=np.float32),
        "b2a_margin_000": np.array(b2a_m000_list, dtype=np.float32),
        "b2a_v36_025": np.array(b2a_v025_list, dtype=np.float32),
        "b2a_v36_000": np.array(b2a_v000_list, dtype=np.float32),
        "R_mean": np.array(rmean_list, dtype=np.float32),
        "R_low": np.array(rlow_list, dtype=np.float32),
    }


def _compute_soft_margins_batched(
    cb: Tag36h11Codebook,
    data: dict[str, np.ndarray],
    model: str,
    batch_size: int = 2000,
) -> dict[str, np.ndarray]:
    """Memory-safe batched scoring for B4-M1, B4-M2, B4-M3a returning best_idx, D1, and margins."""
    Y_all = data["Y"].astype(np.float64)
    cv_all = data["cell_var"].astype(np.float64)
    mu0_all = data["mu0"].astype(np.float64)
    mu1_all = data["mu1"].astype(np.float64)
    sb_all = data["sigma_border"].astype(np.float64)
    B = Y_all.shape[0]

    hyp_bin = cb.hyp_bits.astype(np.float64)
    best_idx = np.empty(B, dtype=np.int32)
    D1 = np.empty(B, dtype=np.float64)
    raw_io = np.empty(B, dtype=np.float64)
    norm_io = np.empty(B, dtype=np.float64)
    norm_id = np.empty(B, dtype=np.float64)

    for s in range(0, B, batch_size):
        e = min(B, s + batch_size)
        Y = Y_all[s:e]
        mu0 = mu0_all[s:e]
        mu1 = mu1_all[s:e]
        sb = np.maximum(sb_all[s:e], 2.0)[:, None]

        if model == "M1":
            tau = 0.5 * (mu0 + mu1)
            A_safe = np.maximum(0.5 * (mu1 - mu0), 10.0)
            w = np.abs(np.clip((Y - tau) / A_safe, -1.5, 1.5))
            v_hat = (Y >= tau).astype(np.float64)
            scores = (w * v_hat).sum(axis=1, keepdims=True) + (w * (1.0 - 2.0 * v_hat)) @ hyp_bin.T
        elif model == "M2":
            denom = 2.0 * (sb ** 2)
            c0 = ((Y - mu0) ** 2) / denom
            c1 = ((Y - mu1) ** 2) / denom
            scores = c0.sum(axis=1, keepdims=True) + (c1 - c0) @ hyp_bin.T
        elif model == "M3a":
            sig = compute_model3_per_bit_sigma(sb, cv_all[s:e], alpha=1.0, sigma_min=2.0, sigma_max=60.0)
            denom = 2.0 * (sig ** 2)
            c0 = ((Y - mu0) ** 2) / denom
            c1 = ((Y - mu1) ** 2) / denom
            scores = c0.sum(axis=1, keepdims=True) + (c1 - c0) @ hyp_bin.T
        else:
            raise ValueError(f"Unknown model {model}")

        ms = compute_id_and_orient_margins(cb, scores, eps=1e-6)
        best_idx[s:e] = ms.best_idx
        D1[s:e] = ms.D1
        raw_io[s:e] = ms.raw_margin_id_orient
        norm_io[s:e] = ms.norm_margin_id_orient
        norm_id[s:e] = ms.norm_margin_id_only

    return {
        "best_idx": best_idx,
        "D1": D1,
        "raw_margin_io": raw_io,
        "norm_margin_io": norm_io,
        "norm_margin_id": norm_id,
    }


def _score_all_methods(cb: Tag36h11Codebook, data: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Compute predictions & 1D acceptance confidence scores for all B0..B4 methods on a cached split."""
    vm = data["valid_model"].astype(bool)
    lc = data["low_contrast_flag"].astype(bool)
    layer1_base = vm & (~lc) & (data["R_mean"] >= 0.25) & (data["R_low"] <= 0.55)

    Y = data["Y"].astype(np.float64)
    mu0 = data["mu0"].astype(np.float64)
    mu1 = data["mu1"].astype(np.float64)

    # Hard-BDD operating points (B0: t<=2, B1: t<=3, t<=4)
    hb2 = decode_hard_bdd(cb, Y, mu0, mu1, max_hamming=2)
    hb3 = decode_hard_bdd(cb, Y, mu0, mu1, max_hamming=3)
    hb4 = decode_hard_bdd(cb, Y, mu0, mu1, max_hamming=4)

    # B2a: Hard-BDD (t<=4) on sharpened v_36 (threshold = 0.0 -> mu0=-1, mu1=+1)
    hb4_s025 = decode_hard_bdd(cb, data["b2a_v36_025"].astype(np.float64), -1.0, 1.0, max_hamming=4)
    hb4_s000 = decode_hard_bdd(cb, data["b2a_v36_000"].astype(np.float64), -1.0, 1.0, max_hamming=4)

    out: dict[str, dict[str, np.ndarray]] = {
        "B0: Hard-BDD (t<=2)": {"pred": hb2.pred_hyp_idx, "fixed_acc": hb2.accepted & vm & (~lc)},
        "B1: Hard-BDD (t<=3)": {"pred": hb3.pred_hyp_idx, "fixed_acc": hb3.accepted & vm & (~lc)},
        "B1: Hard-BDD (t<=4)": {"pred": hb4.pred_hyp_idx, "fixed_acc": hb4.accepted & vm & (~lc)},
        "B2a: Hard(t<=4)+OffMargin(0.25)": {
            "pred": hb4_s025.pred_hyp_idx,
            "score": np.where(hb4_s025.accepted & vm & (~lc), data["b2a_margin_025"].astype(np.float64), -np.inf),
        },
        "B2a: Hard(t<=4)+OffMargin(0.00)": {
            "pred": hb4_s000.pred_hyp_idx,
            "score": np.where(hb4_s000.accepted & vm & (~lc), data["b2a_margin_000"].astype(np.float64), -np.inf),
        },
        "B2b: Hard(t<=4)+R_mean": {
            "pred": hb4.pred_hyp_idx,
            "score": np.where(hb4.accepted & vm & (~lc), data["R_mean"].astype(np.float64), -np.inf),
        },
    }

    # B3: Error-and-Erasure discrete operating points (gamma_e=0.25, T_EA in {6, 8, 10})
    for t_ea in (6, 8, 10):
        eae = decode_error_and_erasure(cb, Y, mu0, mu1, gamma_e=0.25, t_ea=t_ea, a_min=10.0)
        out[f"B3: EAE (T={t_ea}, g=0.25)"] = {
            "pred": eae.pred_hyp_idx,
            "fixed_acc": eae.accepted & layer1_base,
        }

    # B4: Soft-ML (M1, M2, M3a) with Layer 1 + Layer 2 scale-invariant normalized margin (ID+orient)
    for m_key, m_label in [("M1", "B4-M1: Norm Score"), ("M2", "B4-M2: Gaussian Soft-ML"), ("M3a", "B4-M3a: Gauss+LocVar")]:
        sm = _compute_soft_margins_batched(cb, data, model=m_key)
        out[m_label] = {
            "pred": sm["best_idx"],
            "score": np.where(layer1_base, sm["norm_margin_io"], -np.inf),
            "score_id_only": np.where(layer1_base, sm["norm_margin_id"], -np.inf),
            "D1": sm["D1"],
        }

    return out


def calibrate_threshold_on_val(neg_scores: np.ndarray, target_far: float) -> float:
    """Pick smallest threshold tau on Validation negatives such that mean(neg_scores >= tau) <= target_far."""
    n = neg_scores.size
    max_fp = int(np.floor(target_far * n))
    finite = np.sort(neg_scores[np.isfinite(neg_scores)])
    if finite.size <= max_fp:
        return -1e12  # Even accepting all finite candidates meets target_far
    if max_fp == 0:
        return float(finite[-1] + 1e-6)
    # Index of the (max_fp + 1)-th largest score -> threshold strictly above it guarantees <= max_fp FPs
    cutoff = finite[-max_fp - 1]
    return float(np.nextafter(cutoff, np.inf))


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2B E5: Natural Clutter FAR Calibration (Val) & Blind ROC (Test)")
    parser.add_argument("--coco_dir", type=Path, default=Path("data/negative_images/val2017"))
    parser.add_argument("--n_pos_per_regime", type=int, default=300, help="Positive tags per regime (x4 regimes)")
    parser.add_argument("--rebuild_pos", action="store_true")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)

    neg_val_path = CACHE_DIR / "neg_val_quads.npz"
    neg_test_path = CACHE_DIR / "neg_test_quads.npz"
    if not (neg_val_path.is_file() and neg_test_path.is_file()):
        raise FileNotFoundError("Missing COCO quad caches. Please run `python -m tools.audit_negatives` first!")

    neg_val = dict(np.load(neg_val_path, allow_pickle=True))
    neg_test = dict(np.load(neg_test_path, allow_pickle=True))
    print(f"Loaded COCO caches: Neg-Val={len(neg_val['quad_image_ids'])} quads ({len(neg_val['all_image_ids'])} imgs), "
          f"Neg-Test={len(neg_test['quad_image_ids'])} quads ({len(neg_test['all_image_ids'])} imgs).")

    pos_val_path = CACHE_DIR / "pos_val_quads.npz"
    pos_test_path = CACHE_DIR / "pos_test_quads.npz"
    if args.rebuild_pos or not (pos_val_path.is_file() and pos_test_path.is_file()):
        pos_val = build_positive_quad_cache(cb, args.n_pos_per_regime, seed=7001, label="POS_VAL")
        pos_test = build_positive_quad_cache(cb, args.n_pos_per_regime, seed=8001, label="POS_TEST")
        np.savez_compressed(pos_val_path, **pos_val)
        np.savez_compressed(pos_test_path, **pos_test)
    else:
        pos_val = dict(np.load(pos_val_path, allow_pickle=True))
        pos_test = dict(np.load(pos_test_path, allow_pickle=True))

    print("\n=== Scoring all methods on Validation & Held-out Test splits ===")
    val_neg_res = _score_all_methods(cb, neg_val)
    test_neg_res = _score_all_methods(cb, neg_test)
    test_pos_res = _score_all_methods(cb, pos_test)
    true_h_test = pos_test["true_h"]

    # Determine statistically supported target FAR operating points
    n_test_quads = len(neg_test["quad_image_ids"])
    target_fars = [1e-2, 1e-3]
    if n_test_quads >= 30_000:
        target_fars.append(1e-4)

    frozen_thresholds: dict[str, dict[str, float]] = {}
    blind_rows: list[dict] = []

    print(f"\n=== Calibrating thresholds strictly on VAL, then running SINGLE BLIND TEST (N_test_quads={n_test_quads}) ===")
    for name, val_entry in val_neg_res.items():
        test_n_entry = test_neg_res[name]
        test_p_entry = test_pos_res[name]

        if "fixed_acc" in val_entry:
            acc_neg = test_n_entry["fixed_acc"]
            acc_pos = test_p_entry["fixed_acc"]
            corr_pos = int(np.sum(acc_pos & (test_p_entry["pred"] == true_h_test)))
            rec, rec_lo, rec_hi = wilson_ci(corr_pos, true_h_test.size)
            triad = compute_far_triad(acc_neg, neg_test["quad_image_ids"], neg_test["all_image_ids"])
            boot = image_level_cluster_bootstrap(acc_neg, neg_test["quad_image_ids"], neg_test["all_image_ids"], n_boot=1000, seed=42)
            blind_rows.append(
                {
                    "method": name,
                    "target_val_far": "fixed_rule",
                    "val_threshold": float("nan"),
                    "test_pos_recall": rec,
                    "test_pos_recall_ci95_lo": rec_lo,
                    "test_pos_recall_ci95_hi": rec_hi,
                    **triad,
                    "micro_far_boot_ci95_lo": boot["micro_per_quad_far_ci95"][0],
                    "micro_far_boot_ci95_hi": boot["micro_per_quad_far_ci95"][1],
                    "per_img_any_fa_boot_ci95_lo": boot["per_image_any_fa_rate_ci95"][0],
                    "per_img_any_fa_boot_ci95_hi": boot["per_image_any_fa_rate_ci95"][1],
                }
            )
            print(
                f"  [FIXED] {name:34s} | Test Recall={rec:.4f} | "
                f"Micro FAR={triad['micro_per_quad_far']:.4e} "
                f"(95% Boot CI [{boot['micro_per_quad_far_ci95'][0]:.2e}, {boot['micro_per_quad_far_ci95'][1]:.2e}]) | "
                f"FP={triad['n_total_fp']}"
            )
            continue

        frozen_thresholds[name] = {}
        for tfar in target_fars:
            tau = calibrate_threshold_on_val(val_entry["score"], tfar)
            frozen_thresholds[name][f"{tfar:.0e}"] = tau

            acc_neg = test_n_entry["score"] >= tau
            acc_pos = test_p_entry["score"] >= tau
            corr_pos = int(np.sum(acc_pos & (test_p_entry["pred"] == true_h_test)))
            rec, rec_lo, rec_hi = wilson_ci(corr_pos, true_h_test.size)
            triad = compute_far_triad(acc_neg, neg_test["quad_image_ids"], neg_test["all_image_ids"])
            boot = image_level_cluster_bootstrap(acc_neg, neg_test["quad_image_ids"], neg_test["all_image_ids"], n_boot=1000, seed=42)
            blind_rows.append(
                {
                    "method": name,
                    "target_val_far": f"{tfar:.0e}",
                    "val_threshold": tau,
                    "test_pos_recall": rec,
                    "test_pos_recall_ci95_lo": rec_lo,
                    "test_pos_recall_ci95_hi": rec_hi,
                    **triad,
                    "micro_far_boot_ci95_lo": boot["micro_per_quad_far_ci95"][0],
                    "micro_far_boot_ci95_hi": boot["micro_per_quad_far_ci95"][1],
                    "per_img_any_fa_boot_ci95_lo": boot["per_image_any_fa_rate_ci95"][0],
                    "per_img_any_fa_boot_ci95_hi": boot["per_image_any_fa_rate_ci95"][1],
                }
            )
            print(
                f"  [FAR<={tfar:.0e}] {name:32s} | Test Recall={rec:.4f} | "
                f"Test Micro FAR={triad['micro_per_quad_far']:.4e} "
                f"(95% Boot CI [{boot['micro_per_quad_far_ci95'][0]:.2e}, {boot['micro_per_quad_far_ci95'][1]:.2e}]) | "
                f"FP={triad['n_total_fp']}"
            )

    (TAB_DIR / "e5_val_thresholds.json").write_text(json.dumps(frozen_thresholds, indent=2), encoding="utf-8")
    with (TAB_DIR / "e5_iso_far_test_blind.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(blind_rows[0].keys()))
        writer.writeheader()
        writer.writerows(blind_rows)

    # --- Fig 3a: Continuous Test ROC Curves (Log-X Micro Per-Quad FAR | Q_Python) ---
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.3})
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
            order = np.argsort(fars)
            ax.plot(np.array(fars)[order], np.array(recs)[order], linestyle=ls, color=color, linewidth=2.1, label=name)

    # Overlay discrete operating points (B0, B1, B3)
    point_styles = [
        ("B0: Hard-BDD (t<=2)", "s", "#D55E00", 8),
        ("B1: Hard-BDD (t<=3)", "^", "#CC79A7", 8),
        ("B1: Hard-BDD (t<=4)", "v", "#882255", 8),
        ("B3: EAE (T=6, g=0.25)", "P", "#E69F00", 9),
        ("B3: EAE (T=10, g=0.25)", "*", "#AA4499", 11),
    ]
    for name, mk, color, ms in point_styles:
        row = [r for r in blind_rows if r["method"] == name][0]
        x_val = max(row["micro_per_quad_far"], 1.0 / (2.0 * n_test_quads))
        lbl = name + (" (0 FP)" if row["n_total_fp"] == 0 else "")
        ax.plot(x_val, row["test_pos_recall"], marker=mk, color=color, markersize=ms, linestyle="None", label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(max(1e-5, 1.0 / (2.5 * n_test_quads)), 0.25)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel(r"Held-out Test Micro Per-Quad False-Accept Rate $P(\mathrm{FA} \mid Q_{\mathrm{Python}})$ (log scale)")
    ax.set_ylabel(r"Held-out Test Positive Recall $P(\mathrm{Correct} \mid Q_{\mathrm{Python}})$")
    ax.set_title("E5: ROC Curve on Real COCO val2017 Background Quads (Blind Test)")
    ax.legend(loc="lower right", fontsize=8.3, ncol=1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3a_roc_natural_clutter.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG_DIR / "fig3a_roc_natural_clutter.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # --- Fig 3b: Real COCO Background False-Accept Failure Cases (B4-M2 top scoring negatives) ---
    m2_scores = test_neg_res["B4-M2: Gaussian Soft-ML"]["score"]
    m2_preds = test_neg_res["B4-M2: Gaussian Soft-ML"]["pred"]
    finite_idx = np.flatnonzero(np.isfinite(m2_scores))
    top_k = finite_idx[np.argsort(m2_scores[finite_idx])[::-1][:6]]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
    for ax, q_i in zip(axes.ravel(), top_k):
        fname = str(neg_test["quad_image_ids"][q_i])
        q_corners = neg_test["corners"][q_i]
        img_bgr = cv2.imread(str(args.coco_dir / fname))
        if img_bgr is None:
            ax.axis("off")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H_i, W_i = img_rgb.shape[:2]
        pad = 25
        x0 = max(0, int(q_corners[:, 0].min()) - pad)
        y0 = max(0, int(q_corners[:, 1].min()) - pad)
        x1 = min(W_i, int(q_corners[:, 0].max()) + pad)
        y1 = min(H_i, int(q_corners[:, 1].max()) + pad)
        crop = img_rgb[y0:y1, x0:x1].copy()
        poly = (q_corners - np.array([x0, y0])).astype(np.int32)
        cv2.polylines(crop, [poly], isClosed=True, color=(255, 0, 0), thickness=2)
        ax.imshow(crop)
        pid = int(cb.hyp_id[m2_preds[q_i]])
        ax.set_title(f"{fname}\nFake ID={pid}, Margin={m2_scores[q_i]:.2f}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Top-6 Hardest Real COCO Natural Background Quads (Highest B4-M2 Margin)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3b_false_accept_failure_cases.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG_DIR / "fig3b_false_accept_failure_cases.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"\nDone! Saved tables in '{TAB_DIR}' and figures (fig3a, fig3b) in '{FIG_DIR}'.")


if __name__ == "__main__":
    main()