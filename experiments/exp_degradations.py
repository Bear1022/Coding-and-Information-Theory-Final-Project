from __future__ import annotations

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.codebook import Tag36h11Codebook
from src.decoders import (
    decode_gaussian_soft_ml,
    decode_hard_bdd,
    decode_hard_nn,
    decode_model1_weighted_hamming,
    decode_weighted_hamming_custom,
)
from src.eae_decoder import decode_error_and_erasure
from src.graymodel import compute_model3_per_bit_sigma, fit_dual_gray_planes
from src.metrics import evaluate_decode_outcomes
from src.sampler import (
    bilinear_sample,
    compute_homography_from_quad,
    get_border_canonical_coords,
    project_canonical_points,
    sample_border_pixels,
    sample_data_cells_subpixel,
)
from src.simulator import render_tag_image


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")
FIG_DIR = Path("results/figures")
TAB_DIR = Path("results/tables")

BLACK_VAL = 50.0
WHITE_VAL = 210.0
CELL_PX = 10
PAD_CELLS = 1  # 12x12 cells -> 120x120 px so outer white border is fully inside bounds


def _save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _sample_contiguous_cells_6x6(k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Sample k contiguous (4-connected) cell coordinates (r, c) inside the 6x6 data grid."""
    if k <= 0:
        return []
    start = (int(rng.integers(0, 6)), int(rng.integers(0, 6)))
    chosen = [start]
    chosen_set = {start}
    while len(chosen) < k:
        frontier: list[tuple[int, int]] = []
        for r, c in chosen:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 6 and 0 <= nc < 6 and (nr, nc) not in chosen_set:
                    frontier.append((nr, nc))
        nxt = frontier[int(rng.integers(0, len(frontier)))]
        chosen.append(nxt)
        chosen_set.add(nxt)
    return chosen


def _evaluate_paired_batch(
    cb: Tag36h11Codebook,
    true_h: np.ndarray,
    Y: np.ndarray,
    cell_var: np.ndarray,
    mu0_mat: np.ndarray,
    mu1_mat: np.ndarray,
    sigma_border: np.ndarray,
    valid_model: np.ndarray,
    rng: np.random.Generator,
    extra_global_mu: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, dict], dict[str, float]]:
    """Run all Level 2A decoders (B0, Hard-NN, B3-10, B3-6, M1, M2, M3a, M3b) on identical paired inputs."""
    B = Y.shape[0]
    vm = valid_model.astype(bool)

    # Guard invalid dual-plane fits with safe placeholder values before masking accepted &= vm
    mu0_s = np.where(vm[:, None], mu0_mat, BLACK_VAL)
    mu1_s = np.where(vm[:, None], mu1_mat, WHITE_VAL)
    sb_s = np.where(vm, sigma_border, 2.0)[:, None]  # (B, 1)

    res_b0 = decode_hard_bdd(cb, Y, mu0=mu0_s, mu1=mu1_s, max_hamming=2)
    res_nn = decode_hard_nn(cb, Y, mu0=mu0_s, mu1=mu1_s, rng=rng)
    res_eae10 = decode_error_and_erasure(cb, Y, mu0=mu0_s, mu1=mu1_s, gamma_e=0.25, t_ea=10, a_min=5.0)
    res_eae6 = decode_error_and_erasure(cb, Y, mu0=mu0_s, mu1=mu1_s, gamma_e=0.25, t_ea=6, a_min=5.0)

    res_m1 = decode_model1_weighted_hamming(cb, Y, mu0=mu0_s, mu1=mu1_s, a_min=5.0, r_max=1.5, rng=rng)
    res_m2 = decode_gaussian_soft_ml(cb, Y, mu0=mu0_s, mu1=mu1_s, sigma=sb_s, rng=rng)

    sig_m3 = compute_model3_per_bit_sigma(sb_s, cell_var, alpha=1.0, sigma_min=2.0, sigma_max=60.0)
    res_m3a = decode_gaussian_soft_ml(cb, Y, mu0=mu0_s, mu1=mu1_s, sigma=sig_m3, rng=rng)
    res_m3b = decode_weighted_hamming_custom(cb, Y, mu0=mu0_s, mu1=mu1_s, weights=1.0 / (sig_m3 ** 2), rng=rng)

    outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "Hard-BDD (t=2)": (res_b0.accepted & vm, np.where(vm, res_b0.pred_hyp_idx, -1)),
        "Hard-NN": (res_nn.accepted & vm, np.where(vm, res_nn.pred_hyp_idx, -1)),
        "B3: EAE (T=10)": (res_eae10.accepted & vm, np.where(vm, res_eae10.pred_hyp_idx, -1)),
        "B3: EAE (T=6)": (res_eae6.accepted & vm, np.where(vm, res_eae6.pred_hyp_idx, -1)),
        "M1: Norm Score": (res_m1.accepted & vm, np.where(vm, res_m1.pred_hyp_idx, -1)),
        "M2: Gaussian ML": (res_m2.accepted & vm, np.where(vm, res_m2.pred_hyp_idx, -1)),
        "M3a: Gauss+LocVar": (res_m3a.accepted & vm, np.where(vm, res_m3a.pred_hyp_idx, -1)),
        "M3b: LocVar Only": (res_m3b.accepted & vm, np.where(vm, res_m3b.pred_hyp_idx, -1)),
    }

    if extra_global_mu is not None:
        g_mu0, g_mu1 = extra_global_mu
        res_m2_glob = decode_gaussian_soft_ml(cb, Y, mu0=g_mu0[:, None], mu1=g_mu1[:, None], sigma=sb_s, rng=rng)
        outputs["M2 (Global Mean)"] = (res_m2_glob.accepted & vm, np.where(vm, res_m2_glob.pred_hyp_idx, -1))

    metrics_by_method = {
        name: evaluate_decode_outcomes(cb, true_h, acc, pred)
        for name, (acc, pred) in outputs.items()
    }

    # Extra diagnostics: M1 vs M2 Ranking Agreement + B3 EAE candidate-count breakdown
    valid_both = vm
    m1_m2_agree = float(np.mean(res_m1.pred_hyp_idx[valid_both] == res_m2.pred_hyp_idx[valid_both])) if np.any(valid_both) else 0.0
    diag = {
        "m1_m2_ranking_agreement": m1_m2_agree,
        "valid_model_rate": float(np.mean(vm)),
        "eae10_mean_E": float(np.mean(res_eae10.erasure_count)),
        "eae10_frac_0valid": float(np.mean(res_eae10.n_valid == 0)),
        "eae10_frac_1valid": float(np.mean(res_eae10.n_valid == 1)),
        "eae10_frac_multi_valid": float(np.mean(res_eae10.n_valid >= 2)),
        "eae6_frac_0valid": float(np.mean(res_eae6.n_valid == 0)),
        "eae6_frac_1valid": float(np.mean(res_eae6.n_valid == 1)),
        "eae6_frac_multi_valid": float(np.mean(res_eae6.n_valid >= 2)),
    }
    return metrics_by_method, diag


def _extract_batch_features(
    cb: Tag36h11Codebook,
    imgs: list[np.ndarray],
    corners: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract subpixel cell stats, dual-plane graymodel, and global border means for a batch of images."""
    B = len(imgs)
    Y = np.empty((B, 36), dtype=np.float64)
    cell_var = np.empty((B, 36), dtype=np.float64)
    mu0_mat = np.empty((B, 36), dtype=np.float64)
    mu1_mat = np.empty((B, 36), dtype=np.float64)
    sigma_border = np.empty(B, dtype=np.float64)
    valid_model = np.empty(B, dtype=bool)
    g_mu0 = np.empty(B, dtype=np.float64)
    g_mu1 = np.empty(B, dtype=np.float64)

    for idx, img in enumerate(imgs):
        border = sample_border_pixels(img, corners, width_at_border=8)
        gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=5.0, sigma_min=2.0, allow_fallback=True)
        y_m, c_v, v_cells = sample_data_cells_subpixel(img, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

        Y[idx] = y_m
        cell_var[idx] = c_v
        mu0_mat[idx] = gm.mu0_cells
        mu1_mat[idx] = gm.mu1_cells
        sigma_border[idx] = gm.sigma_border
        valid_model[idx] = gm.valid_model and bool(np.all(v_cells))
        g_mu0[idx] = float(np.nanmean(border["b0_vals"][border["b0_valid"]]))
        g_mu1[idx] = float(np.nanmean(border["b1_vals"][border["b1_valid"]]))

    return Y, cell_var, mu0_mat, mu1_mat, sigma_border, valid_model, g_mu0, g_mu1


def run_e2_gaussian_blur(cb: Tag36h11Codebook, n_trials: int) -> list[dict]:
    print("\n=== Running E2: Gaussian Blur (Single-Factor, Fixed Geometry) ===")
    sigma_blurs = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    noise_floor = 5.0
    rows: list[dict] = []

    _, corners = render_tag_image(cb, 0, 0, BLACK_VAL, WHITE_VAL, cell_px=CELL_PX, pad_cells=PAD_CELLS)

    for idx, sb in enumerate(sigma_blurs):
        rng = np.random.default_rng(1000 + idx)
        true_h = rng.integers(0, cb.hyp_bits.shape[0], size=n_trials, dtype=np.int32)
        imgs: list[np.ndarray] = []
        for h in true_h:
            tid, rot = int(cb.hyp_id[h]), int(cb.hyp_rot[h])
            img, _ = render_tag_image(cb, tid, rot, BLACK_VAL, WHITE_VAL, cell_px=CELL_PX, pad_cells=PAD_CELLS)
            if sb > 0.0:
                img = cv2.GaussianBlur(img, (0, 0), sigmaX=sb, sigmaY=sb, borderType=cv2.BORDER_REPLICATE)
            img = img + rng.normal(0.0, noise_floor, size=img.shape)
            imgs.append(img)

        Y, cv_arr, mu0, mu1, sig_b, vm, _, _ = _extract_batch_features(cb, imgs, corners)
        m_dict, diag = _evaluate_paired_batch(cb, true_h, Y, cv_arr, mu0, mu1, sig_b, vm, rng)
        for method, m in m_dict.items():
            rows.append({"sigma_blur_px": sb, "method": method, **diag, **m})

        print(
            f"Blur sigma={sb:3.1f}px | P(Correct): BDD={m_dict['Hard-BDD (t=2)']['p_correct']:.3f}, "
            f"NN={m_dict['Hard-NN']['p_correct']:.3f}, EAE10={m_dict['B3: EAE (T=10)']['p_correct']:.3f}, "
            f"M1={m_dict['M1: Norm Score']['p_correct']:.3f}, M2={m_dict['M2: Gaussian ML']['p_correct']:.3f}, "
            f"M3a={m_dict['M3a: Gauss+LocVar']['p_correct']:.3f}"
        )
    return rows


def _sample_border_subpixel(
    img: np.ndarray,
    corners: np.ndarray,
    width_at_border: int = 8,
    margin: float = 0.2,
    grid_n: int = 3,
) -> dict[str, np.ndarray]:
    """Sample 3x3 subpixel means on the 28 black-border and 36 white-border cells (matching data-cell filtering)."""
    H = compute_homography_from_quad(corners, width_at_border=float(width_at_border))
    (bx0, by0), (bx1, by1) = get_border_canonical_coords(width_at_border=width_at_border)
    offsets = np.linspace(margin - 0.5, 0.5 - margin, grid_n, dtype=np.float64)
    ox, oy = np.meshgrid(offsets, offsets)
    ox_f, oy_f = ox.ravel(), oy.ravel()

    def sample_group(cx: np.ndarray, cy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = cx[:, None] + ox_f[None, :]
        gy = cy[:, None] + oy_f[None, :]
        ix, iy = project_canonical_points(H, gx.ravel(), gy.ravel())
        vals, val_ok = bilinear_sample(img, ix, iy)
        vals = vals.reshape(cx.size, -1)
        ok = np.all(val_ok.reshape(cx.size, -1), axis=1)
        means = np.full(cx.size, np.nan, dtype=np.float64)
        if np.any(ok):
            means[ok] = np.mean(vals[ok], axis=1)
        return means, ok

    v0, ok0 = sample_group(bx0, by0)
    v1, ok1 = sample_group(bx1, by1)
    return {
        "b0_x": bx0, "b0_y": by0, "b0_vals": v0, "b0_valid": ok0,
        "b1_x": bx1, "b1_y": by1, "b1_vals": v1, "b1_valid": ok1,
    }


def run_e3_affine_illumination(cb: Tag36h11Codebook, n_trials: int) -> list[dict]:
    print("\n=== Running E3: Affine Illumination Gradient Y = b(x,y) + g(x,y)*X + n (Recalibrated SNR) ===")
    # Low-light base contrast (A0=40) + pixel noise 95 (effective cell noise ~31.7 after 3x3 avg -> +2.0 dB at g=1.0)
    b0_base, w0_base = 40.0, 120.0
    g_rights = [1.0, 0.60, 0.40, 0.25, 0.15, 0.10]
    noise_std = 95.0
    rows: list[dict] = []

    sample_img, corners = render_tag_image(cb, 0, 0, b0_base, w0_base, cell_px=CELL_PX, pad_cells=PAD_CELLS)
    H_img, W_img = sample_img.shape
    yy, xx = np.meshgrid(np.arange(H_img, dtype=np.float64), np.arange(W_img, dtype=np.float64), indexing="ij")
    c0, c1 = float(corners[0, 0]), float(corners[1, 0])
    # Strictly linear across entire 10x10 tag (no clipping -> zero plane-model mismatch!)
    tx = (xx - c0) / (c1 - c0)
    ty = (yy - c0) / (c1 - c0)

    for idx, g_r in enumerate(g_rights):
        rng = np.random.default_rng(2000 + idx)
        true_h = rng.integers(0, cb.hyp_bits.shape[0], size=n_trials, dtype=np.int32)
        b_map = 0.0 if g_r == 1.0 else (10.0 + 45.0 * tx - 20.0 * ty)
        g_map = 1.0 - (1.0 - g_r) * tx

        B = n_trials
        Y = np.empty((B, 36), dtype=np.float64)
        cv_arr = np.empty((B, 36), dtype=np.float64)
        mu0_mat = np.empty((B, 36), dtype=np.float64)
        mu1_mat = np.empty((B, 36), dtype=np.float64)
        sig_b = np.empty(B, dtype=np.float64)
        vm = np.empty(B, dtype=bool)
        g_mu0 = np.empty(B, dtype=np.float64)
        g_mu1 = np.empty(B, dtype=np.float64)

        for i_t, h in enumerate(true_h):
            tid, rot = int(cb.hyp_id[h]), int(cb.hyp_rot[h])
            img, _ = render_tag_image(cb, tid, rot, b0_base, w0_base, cell_px=CELL_PX, pad_cells=PAD_CELLS)
            img_deg = b_map + g_map * img + rng.normal(0.0, noise_std, size=img.shape)

            border = _sample_border_subpixel(img_deg, corners, width_at_border=8)
            gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=2.0, sigma_min=2.0, allow_fallback=True)
            y_m, c_v, v_cells = sample_data_cells_subpixel(img_deg, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

            Y[i_t] = y_m
            cv_arr[i_t] = c_v
            mu0_mat[i_t] = gm.mu0_cells
            mu1_mat[i_t] = gm.mu1_cells
            sig_b[i_t] = gm.sigma_border
            vm[i_t] = gm.valid_model and bool(np.all(v_cells))
            g_mu0[i_t] = float(np.nanmean(border["b0_vals"][border["b0_valid"]]))
            g_mu1[i_t] = float(np.nanmean(border["b1_vals"][border["b1_valid"]]))

        m_dict, diag = _evaluate_paired_batch(
            cb, true_h, Y, cv_arr, mu0_mat, mu1_mat, sig_b, vm, rng, extra_global_mu=(g_mu0, g_mu1)
        )
        for method, m in m_dict.items():
            rows.append({"g_right": g_r, "noise_std": noise_std, "method": method, **diag, **m})

        print(
            f"g_right={g_r:4.2f} | M1=M2 Agree={diag['m1_m2_ranking_agreement']*100:6.2f}% | "
            f"P(Correct): BDD={m_dict['Hard-BDD (t=2)']['p_correct']:.3f}, "
            f"NN={m_dict['Hard-NN']['p_correct']:.3f}, "
            f"M1={m_dict['M1: Norm Score']['p_correct']:.3f}, "
            f"M2={m_dict['M2: Gaussian ML']['p_correct']:.3f}, "
            f"M2(Glob)={m_dict['M2 (Global Mean)']['p_correct']:.3f}"
        )
    return rows

def run_e4_local_occlusion(cb: Tag36h11Codebook, n_trials: int) -> list[dict]:
    print("\n=== Running E4: Local 2D Contiguous Occlusion (Mid-Gray / Black / White) ===")
    k_list = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    mask_types = {
        "mid_gray": 0.5 * (BLACK_VAL + WHITE_VAL),  # 130.0 (right on threshold tau)
        "black": BLACK_VAL,                         # 50.0
        "white": WHITE_VAL,                         # 210.0 (tests M3a uniform-patch counterexample!)
    }
    noise_floor = 5.0
    rows: list[dict] = []

    _, corners = render_tag_image(cb, 0, 0, BLACK_VAL, WHITE_VAL, cell_px=CELL_PX, pad_cells=PAD_CELLS)

    for m_idx, (m_name, m_val) in enumerate(mask_types.items()):
        print(f"--- Mask Type: {m_name} (intensity={m_val:.1f}) ---")
        for k_idx, k in enumerate(k_list):
            rng = np.random.default_rng(3000 + m_idx * 100 + k_idx)
            true_h = rng.integers(0, cb.hyp_bits.shape[0], size=n_trials, dtype=np.int32)
            imgs: list[np.ndarray] = []

            for h in true_h:
                tid, rot = int(cb.hyp_id[h]), int(cb.hyp_rot[h])
                img, _ = render_tag_image(cb, tid, rot, BLACK_VAL, WHITE_VAL, cell_px=CELL_PX, pad_cells=PAD_CELLS)
                if k > 0:
                    occ_cells = _sample_contiguous_cells_6x6(k, rng)
                    for r, c in occ_cells:
                        # In padded 12x12 grid, data cell (r, c) sits at grid index (pad+2+r, pad+2+c)
                        y0 = (PAD_CELLS + 2 + r) * CELL_PX
                        x0 = (PAD_CELLS + 2 + c) * CELL_PX
                        img[y0 : y0 + CELL_PX, x0 : x0 + CELL_PX] = m_val
                img = img + rng.normal(0.0, noise_floor, size=img.shape)
                imgs.append(img)

            Y, cv_arr, mu0, mu1, sig_b, vm, _, _ = _extract_batch_features(cb, imgs, corners)
            m_dict, diag = _evaluate_paired_batch(cb, true_h, Y, cv_arr, mu0, mu1, sig_b, vm, rng)
            for method, m in m_dict.items():
                rows.append({"mask_type": m_name, "k_occluded": k, "method": method, **diag, **m})

            print(
                f"  k={k} | P(Correct): BDD={m_dict['Hard-BDD (t=2)']['p_correct']:.3f}, "
                f"NN={m_dict['Hard-NN']['p_correct']:.3f}, "
                f"EAE10={m_dict['B3: EAE (T=10)']['p_correct']:.3f}, "
                f"EAE6={m_dict['B3: EAE (T=6)']['p_correct']:.3f}, "
                f"M2={m_dict['M2: Gaussian ML']['p_correct']:.3f}, "
                f"M3a={m_dict['M3a: Gauss+LocVar']['p_correct']:.3f}"
            )
    return rows


def plot_level2a_figures(e2_rows: list[dict], e3_rows: list[dict], e4_rows: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.3})

    method_styles = [
        ("Hard-BDD (t=2)", "s--", "#D55E00"),
        ("Hard-NN", "^-.", "#0072B2"),
        ("B3: EAE (T=10)", "v:", "#CC79A7"),
        ("B3: EAE (T=6)", "P:", "#E69F00"),
        ("M1: Norm Score", "d-", "#56B4E9"),
        ("M2: Gaussian ML", "o-", "#009E73"),
        ("M3a: Gauss+LocVar", "x--", "#333333"),
        ("M3b: LocVar Only", "1:", "#999999"),
    ]

    # --- Fig 2a: E2 Gaussian Blur ---
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for name, fmt, color in method_styles:
        sub = [r for r in e2_rows if r["method"] == name]
        xs = [r["sigma_blur_px"] for r in sub]
        ys = [r["p_correct"] for r in sub]
        ax.plot(xs, ys, fmt, color=color, linewidth=1.9, markersize=5.5, label=name)
    ax.set_xlabel(r"Gaussian Blur $\sigma_{\mathrm{blur}}$ (px, cell width = 10 px)")
    ax.set_ylabel("Conditional Decode Rate P(Correct | Q)")
    ax.set_title("E2: Gaussian Blur Degradation (Fixed Geometry)")
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower left", fontsize=8.8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2a_e2_gaussian_blur.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG_DIR / "fig2a_e2_gaussian_blur.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # --- Fig 2b: E3 Affine Illumination (Left: P(Correct), Right: M1 vs M2 Ranking Agreement) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    e3_styles = [
        ("Hard-BDD (t=2)", "s--", "#D55E00"),
        ("Hard-NN", "^-.", "#0072B2"),
        ("M2 (Global Mean)", "X:", "#AA4499"),
        ("M1: Norm Score", "d-", "#56B4E9"),
        ("M2: Gaussian ML", "o-", "#009E73"),
        ("M3a: Gauss+LocVar", "x--", "#333333"),
    ]
    for name, fmt, color in e3_styles:
        sub = [r for r in e3_rows if r["method"] == name]
        xs = [r["g_right"] for r in sub]
        ys = [r["p_correct"] for r in sub]
        ax1.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=6, label=name)
    ax1.invert_xaxis()
    ax1.set_xlabel(r"Right-Side Illumination Gain $g_{\mathrm{right}}$ (1.0 = Uniform $\rightarrow$ 0.08 = Severe)")
    ax1.set_ylabel("Conditional Decode Rate P(Correct | Q)")
    ax1.set_title(r"E3: Affine Illumination $Y = b(x,y) + g(x,y)X + n$")
    ax1.set_ylim(-0.02, 1.04)
    ax1.legend(loc="lower left", fontsize=8.8)

    sub_m2 = [r for r in e3_rows if r["method"] == "M2: Gaussian ML"]
    xs_ag = [r["g_right"] for r in sub_m2]
    ys_ag = [r["m1_m2_ranking_agreement"] * 100.0 for r in sub_m2]
    ax2.plot(xs_ag, ys_ag, "o-", color="#009E73", linewidth=2.2, markersize=6)
    ax2.invert_xaxis()
    ax2.set_xlabel(r"Right-Side Illumination Gain $g_{\mathrm{right}}$")
    ax2.set_ylabel("M1 vs. M2 Best-Hypothesis Agreement (%)")
    ax2.set_title("Divergence of M1 vs. M2 under Non-Uniform Contrast")
    ax2.set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2b_e3_affine_illumination.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG_DIR / "fig2b_e3_affine_illumination.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # --- Fig 2c: E4 Local 2D Occlusion (3 panels: Mid-Gray / Pure Black / Pure White) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), sharey=True)
    panel_titles = [
        ("mid_gray", "Mid-Gray Occlusion (val = tau)"),
        ("black", "Pure Black Occlusion (val = mu0)"),
        ("white", "Pure White Occlusion (val = mu1)"),
    ]
    for ax, (m_key, title) in zip(axes, panel_titles):
        for name, fmt, color in method_styles:
            sub = [r for r in e4_rows if r["mask_type"] == m_key and r["method"] == name]
            xs = [r["k_occluded"] for r in sub]
            ys = [r["p_correct"] for r in sub]
            ax.plot(xs, ys, fmt, color=color, linewidth=1.8, markersize=5, label=name)
        ax.set_xlabel("Contiguous Occluded Cells k (out of 36)")
        ax.set_title(title)
        ax.set_xticks(range(0, 9))
        ax.set_ylim(-0.02, 1.04)
    axes[0].set_ylabel("Conditional Decode Rate P(Correct | Q)")
    axes[0].legend(loc="lower left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2c_e4_local_occlusion.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG_DIR / "fig2c_e4_local_occlusion.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2A Single-Factor Visual Degradation Experiments (E2, E3, E4)")
    parser.add_argument("--mode", choices=["debug", "full"], default="full")
    parser.add_argument("--only", choices=["all", "e3"], default="all")
    args = parser.parse_args()

    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)
    n_trials = 200 if args.mode == "debug" else 1000

    if args.only == "e3":
        e3_rows = run_e3_affine_illumination(cb, n_trials=n_trials)
        _save_csv(e3_rows, TAB_DIR / "e3_affine_illumination.csv")
        # Reload saved E2 & E4 so all figures stay synced, or plot fig2b directly
        #import pandas as pd  # noqa: F401  (fallback to csv module below)
        def _load_csv(p: Path) -> list[dict]:
            with p.open("r", encoding="utf-8") as f:
                out = []
                for row in csv.DictReader(f):
                    for k in row:
                        if k not in ("method", "mask_type"):
                            try:
                                row[k] = float(row[k])
                            except ValueError:
                                pass
                    out.append(row)
                return out
        plot_level2a_figures(
            _load_csv(TAB_DIR / "e2_gaussian_blur.csv"),
            e3_rows,
            _load_csv(TAB_DIR / "e4_local_occlusion.csv"),
        )
        print("Done! Updated e3_affine_illumination.csv and fig2b_e3_affine_illumination.png.")
        return

    e2_rows = run_e2_gaussian_blur(cb, n_trials=n_trials)
    _save_csv(e2_rows, TAB_DIR / "e2_gaussian_blur.csv")

    e3_rows = run_e3_affine_illumination(cb, n_trials=n_trials)
    _save_csv(e3_rows, TAB_DIR / "e3_affine_illumination.csv")

    e4_rows = run_e4_local_occlusion(cb, n_trials=n_trials)
    _save_csv(e4_rows, TAB_DIR / "e4_local_occlusion.csv")

    print("\n=== Generating Level 2A Figures (fig2a, fig2b, fig2c) ===")
    plot_level2a_figures(e2_rows, e3_rows, e4_rows)
    print(f"Done! Tables in '{TAB_DIR}', figures in '{FIG_DIR}'.")

if __name__ == "__main__":
    main()