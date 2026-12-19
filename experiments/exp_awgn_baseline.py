from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.codebook import Tag36h11Codebook
from src.decoders import (
    decode_gaussian_soft_ml,
    decode_hard_bdd,
    decode_hard_nn,
    decode_model1_weighted_hamming,
)
from src.metrics import evaluate_decode_outcomes, mcnemar_paired_comparison, wilson_ci
from src.simulator import render_tag_image, snr_cell_db_to_sigma


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")
FIG_DIR = Path("results/figures")
TAB_DIR = Path("results/tables")

SNR_GRID_DB = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
BLACK_VAL = 50.0
WHITE_VAL = 210.0


def run_awgn_sweep(
    cb: Tag36h11Codebook,
    snr_grid: list[float],
    min_trials: int,
    max_trials: int,
    target_soft_errors: int,
    batch_size: int,
    clip_0_255: bool,
    base_seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Run Paired Adaptive Monte Carlo across SNR_cell (dB) for E1-A/B/C/D."""
    n_hyp = cb.hyp_bits.shape[0]
    tau = 0.5 * (BLACK_VAL + WHITE_VAL)

    summary_rows: list[dict] = []
    mcnemar_rows: list[dict] = []

    for snr_idx, snr_db in enumerate(snr_grid):
        sigma = snr_cell_db_to_sigma(snr_db, black_val=BLACK_VAL, white_val=WHITE_VAL)
        rng = np.random.default_rng(base_seed + snr_idx * 1000)

        all_true_h: list[np.ndarray] = []
        all_bit_errors = 0
        all_total_bits = 0

        acc_a, pred_a = [], []
        acc_b, pred_b = [], []
        acc_c, pred_c = [], []
        pred_d = []

        total_trials = 0
        soft_errors = 0

        while total_trials < max_trials:
            cur_b = min(batch_size, max_trials - total_trials)
            true_h = rng.integers(0, n_hyp, size=cur_b, dtype=np.int32)
            true_bits = cb.hyp_bits[true_h]
            clean_mu = np.where(true_bits == 1, WHITE_VAL, BLACK_VAL)

            noise = rng.normal(0.0, sigma, size=clean_mu.shape)
            Y = clean_mu + noise
            if clip_0_255:
                Y = np.clip(Y, 0.0, 255.0)

            hard_bits = (Y >= tau).astype(np.uint8)
            all_bit_errors += int(np.sum(hard_bits != true_bits))
            all_total_bits += int(true_bits.size)

            # Paired evaluation on the exact same observation matrix Y
            res_a = decode_hard_bdd(cb, Y, mu0=BLACK_VAL, mu1=WHITE_VAL, max_hamming=2)
            res_b = decode_hard_nn(cb, Y, mu0=BLACK_VAL, mu1=WHITE_VAL, rng=rng)
            res_c = decode_gaussian_soft_ml(cb, Y, mu0=BLACK_VAL, mu1=WHITE_VAL, sigma=sigma, rng=rng)
            res_d = decode_model1_weighted_hamming(cb, Y, mu0=BLACK_VAL, mu1=WHITE_VAL, r_max=None, rng=rng)

            all_true_h.append(true_h)
            acc_a.append(res_a.accepted)
            pred_a.append(res_a.pred_hyp_idx)
            acc_b.append(res_b.accepted)
            pred_b.append(res_b.pred_hyp_idx)
            acc_c.append(res_c.accepted)
            pred_c.append(res_c.pred_hyp_idx)
            pred_d.append(res_d.pred_hyp_idx)

            soft_errors += int(np.sum(res_c.pred_hyp_idx != true_h))
            total_trials += cur_b

            if total_trials >= min_trials and soft_errors >= target_soft_errors:
                break

        true_h_all = np.concatenate(all_true_h)
        acc_a_all, pred_a_all = np.concatenate(acc_a), np.concatenate(pred_a)
        acc_b_all, pred_b_all = np.concatenate(acc_b), np.concatenate(pred_b)
        acc_c_all, pred_c_all = np.concatenate(acc_c), np.concatenate(pred_c)
        pred_d_all = np.concatenate(pred_d)

        ber, ber_lo, ber_hi = wilson_ci(all_bit_errors, all_total_bits)
        ranking_agreement = float(np.mean(pred_c_all == pred_d_all))

        m_a = evaluate_decode_outcomes(cb, true_h_all, acc_a_all, pred_a_all)
        m_b = evaluate_decode_outcomes(cb, true_h_all, acc_b_all, pred_b_all)
        m_c = evaluate_decode_outcomes(cb, true_h_all, acc_c_all, pred_c_all)

        for method_name, m in [("Hard-BDD (t=2)", m_a), ("Hard-NN (Unbounded)", m_b), ("Gaussian Soft-ML", m_c)]:
            summary_rows.append(
                {
                    "clip_0_255": clip_0_255,
                    "snr_cell_db": snr_db,
                    "sigma": sigma,
                    "method": method_name,
                    "ber": ber,
                    "ber_ci_lo": ber_lo,
                    "ber_ci_hi": ber_hi,
                    "m1_m2_ranking_agreement": ranking_agreement,
                    **m,
                }
            )

        # Paired McNemar test: Hard-NN (E1-B) vs Gaussian Soft-ML (E1-C)
        corr_b = acc_b_all & (pred_b_all == true_h_all)
        corr_c = acc_c_all & (pred_c_all == true_h_all)
        mc = mcnemar_paired_comparison(corr_b, corr_c)
        mcnemar_rows.append(
            {
                "clip_0_255": clip_0_255,
                "snr_cell_db": snr_db,
                "sigma": sigma,
                "m1_m2_ranking_agreement": ranking_agreement,
                **mc,
            }
        )

        print(
            f"[clip={str(clip_0_255):5s}] SNR={snr_db:4.1f} dB (N={total_trials:6d}) | "
            f"BER={ber:.4f} | FER: BDD={m_a['fer']:.4e}, NN={m_b['fer']:.4e}, Soft={m_c['fer']:.4e} | "
            f"M1=M2: {ranking_agreement*100:.2f}% | McNemar p={mc['mcnemar_p_value']:.2e}"
        )

    return summary_rows, mcnemar_rows


def _save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _estimate_snr_at_fer(snrs: np.ndarray, fers: np.ndarray, target_fer: float = 1e-2) -> float | None:
    """Log-linear interpolation of SNR (dB) where FER crosses target_fer."""
    for i in range(len(snrs) - 1):
        f0, f1 = fers[i], fers[i + 1]
        if f0 >= target_fer >= f1 and f0 > 0 and f1 > 0:
            lf0, lf1, lt = np.log10(f0), np.log10(f1), np.log10(target_fer)
            alpha = (lt - lf0) / (lf1 - lf0)
            return float(snrs[i] + alpha * (snrs[i + 1] - snrs[i]))
    return None


def plot_level1_figures(cb: Tag36h11Codebook, summary_rows: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

    def get_series(method: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        sub = [r for r in summary_rows if r["method"] == method]
        snrs = np.array([r["snr_cell_db"] for r in sub], dtype=np.float64)
        keys = ["ber", "fer", "fer_ci_lo", "fer_ci_hi", "p_wrong", "p_reject", "m1_m2_ranking_agreement"]
        return snrs, {k: np.array([r[k] for r in sub], dtype=np.float64) for k in keys}

    snrs, s_bdd = get_series("Hard-BDD (t=2)")
    _, s_nn = get_series("Hard-NN (Unbounded)")
    _, s_soft = get_series("Gaussian Soft-ML")

    # --- Fig 1a: BER vs SNR_cell ---
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    pos = s_bdd["ber"] > 0
    ax.semilogy(snrs[pos], s_bdd["ber"][pos], "o-", linewidth=2, markersize=6, label="Empirical Cell BER")
    ax.set_xlabel(r"Cell-Level $\mathrm{SNR}_{\mathrm{cell}}$ (dB)")
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.set_title("tag36h11 AWGN Channel: Hard-Decision Bit Error Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1a_ber_vs_snr.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1a_ber_vs_snr.pdf")
    plt.close(fig)

    # --- Fig 1b: Main E1 Three-Curve FER vs SNR_cell + E1-A Breakdown ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    styles = [
        ("E1-A: Hard-BDD ($t\\leq 2$)", s_bdd, "s--", "#D55E00"),
        ("E1-B: Hard-NN (Unbounded)", s_nn, "^-.", "#0072B2"),
        ("E1-C: Gaussian Soft-ML", s_soft, "o-", "#009E73"),
    ]
    for label, s, fmt, color in styles:
        mask = s["fer"] > 0
        y = s["fer"][mask]
        yerr_lo = np.maximum(0.0, y - np.maximum(s["fer_ci_lo"][mask], 1e-7))
        yerr_hi = np.maximum(0.0, s["fer_ci_hi"][mask] - y)
        ax1.errorbar(
            snrs[mask], y, yerr=[yerr_lo, yerr_hi], fmt=fmt, color=color,
            linewidth=2, markersize=6, capsize=3, label=label,
        )

    snr_nn_1e2 = _estimate_snr_at_fer(snrs, s_nn["fer"], 1e-2)
    snr_soft_1e2 = _estimate_snr_at_fer(snrs, s_soft["fer"], 1e-2)
    if snr_nn_1e2 is not None and snr_soft_1e2 is not None:
        gain_db = snr_nn_1e2 - snr_soft_1e2
        ax1.axhline(1e-2, color="gray", linestyle=":", linewidth=1.2)
        ax1.annotate(
            f"Soft vs. Hard-NN\n~{gain_db:.2f} dB @ FER=1e-2",
            xy=(snr_soft_1e2, 1e-2),
            xytext=(snr_soft_1e2 - 2.6, 2.5e-3),
            arrowprops={"arrowstyle": "->", "color": "black"},
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "gray"},
            fontsize=9.5,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(1e-5, 1.2)
    ax1.set_xlabel(r"Cell-Level $\mathrm{SNR}_{\mathrm{cell}}$ (dB)")
    ax1.set_ylabel(r"Total Failure Rate $\mathrm{FER}_{\mathrm{failure}}$")
    ax1.set_title("E1: Hard-BDD vs. Hard-NN vs. Gaussian Soft-ML")
    ax1.legend(loc="lower left")

    # Right panel: E1-A failure decomposition (Wrong vs. Reject)
    ax2.plot(snrs, s_bdd["p_reject"], "s--", color="#E69F00", linewidth=2, label="E1-A: P(Reject)")
    ax2.plot(snrs, s_bdd["p_wrong"], "d-", color="#CC79A7", linewidth=2, label="E1-A: P(Wrong ID or Rot)")
    ax2.plot(snrs, s_nn["p_wrong"], "^-.", color="#0072B2", linewidth=1.8, label="E1-B: P(Wrong) [Reject=0]")
    ax2.plot(snrs, s_soft["p_wrong"], "o-", color="#009E73", linewidth=1.8, label="E1-C: P(Wrong) [Reject=0]")
    ax2.set_xlabel(r"Cell-Level $\mathrm{SNR}_{\mathrm{cell}}$ (dB)")
    ax2.set_ylabel("Probability")
    ax2.set_title("Failure Breakdown: Wrong vs. Rejection")
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1b_fer_vs_snr.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1b_fer_vs_snr.pdf")
    plt.close(fig)

    # --- Fig 1c: Proposition Verification (Model 1 vs Model 2 Ranking Agreement) ---
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(snrs, s_soft["m1_m2_ranking_agreement"] * 100.0, "o-", color="#009E73", linewidth=2, markersize=6)
    ax.set_ylim(95.0, 101.0)
    ax.set_xlabel(r"Cell-Level $\mathrm{SNR}_{\mathrm{cell}}$ (dB)")
    ax.set_ylabel("Best-Hypothesis Agreement (%)")
    ax.set_title("Proposition Check: Unclipped Model 1 vs. Model 2 (Uniform Contrast)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1c_model1_vs_model2_agreement.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1c_model1_vs_model2_agreement.pdf")
    plt.close(fig)

    # --- Fig 1d: Visual Case Study (Hard-BDD rejects, Hard-NN fails, Soft-ML rescues!) ---
    rng_vis = np.random.default_rng(2026)
    vis_snr = 0.0
    vis_sigma = snr_cell_db_to_sigma(vis_snr, black_val=BLACK_VAL, white_val=WHITE_VAL)
    tau = 0.5 * (BLACK_VAL + WHITE_VAL)
    A = 0.5 * (WHITE_VAL - BLACK_VAL)

    cand_h = rng_vis.integers(0, cb.hyp_bits.shape[0], size=400, dtype=np.int32)
    clean_mu = np.where(cb.hyp_bits[cand_h] == 1, WHITE_VAL, BLACK_VAL)
    Y_vis = clean_mu + rng_vis.normal(0.0, vis_sigma, size=clean_mu.shape)

    ra = decode_hard_bdd(cb, Y_vis, BLACK_VAL, WHITE_VAL, max_hamming=2)
    rb = decode_hard_nn(cb, Y_vis, BLACK_VAL, WHITE_VAL, rng=rng_vis)
    rc = decode_gaussian_soft_ml(cb, Y_vis, BLACK_VAL, WHITE_VAL, sigma=vis_sigma, rng=rng_vis)

    ideal = np.flatnonzero((~ra.accepted) & (rb.pred_hyp_idx != cand_h) & (rc.pred_hyp_idx == cand_h))
    fallback = np.flatnonzero((~ra.accepted) & (rc.pred_hyp_idx == cand_h))
    pick = int(ideal[0]) if ideal.size > 0 else int(fallback[0])

    h_true = int(cand_h[pick])
    tid, rot = int(cb.hyp_id[h_true]), int(cb.hyp_rot[h_true])
    y_sample = Y_vis[pick]
    true_bits = cb.hyp_bits[h_true]
    hard_bits = (y_sample >= tau).astype(np.uint8)
    bit_err_mask = (hard_bits != true_bits).astype(np.float64)
    r_vals = (y_sample - tau) / A

    clean_img, _ = render_tag_image(cb, tid, rot=rot, black_val=BLACK_VAL, white_val=WHITE_VAL, cell_px=12, pad_cells=0)
    # Build cell-wise noisy display image for clarity
    noisy_canvas10 = cb.bits_to_canvas10x10(true_bits, black_val=BLACK_VAL, white_val=WHITE_VAL)
    noisy_canvas10[cb.bit_y + 1, cb.bit_x + 1] = np.clip(y_sample, 0.0, 255.0)
    noisy_img = np.repeat(np.repeat(noisy_canvas10, 12, axis=0), 12, axis=1)

    grid_err = cb.values_to_grid6x6(bit_err_mask)
    grid_rel = cb.values_to_grid6x6(np.abs(r_vals))

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.5))
    axes[0].imshow(clean_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Clean Tag\nID={tid}, rot={rot}")
    axes[1].imshow(noisy_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Noisy Cells (SNR={vis_snr:.0f} dB)\n{int(bit_err_mask.sum())} hard bit errors")

    axes[2].imshow(grid_err, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(
        f"Hard Errors (6x6)\nBDD: REJ | NN: ID={cb.hyp_id[rb.pred_hyp_idx[pick]]},r={cb.hyp_rot[rb.pred_hyp_idx[pick]]}"
    )
    im = axes[3].imshow(grid_rel, cmap="viridis", vmin=0, vmax=1.5)
    axes[3].set_title(
        f"Soft Reliability |r_j|\nSoft-ML: ID={cb.hyp_id[rc.pred_hyp_idx[pick]]},r={cb.hyp_rot[rc.pred_hyp_idx[pick]]} (OK)"
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1d_visual_case_study.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1d_visual_case_study.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 1 E1: AWGN Paired Monte Carlo (Hard-BDD vs Hard-NN vs Soft-ML)")
    parser.add_argument("--mode", choices=["debug", "full"], default="full")
    args = parser.parse_args()

    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)
    if args.mode == "debug":
        min_trials, max_trials, target_err, batch_size = 1000, 1000, 1000, 500
    else:
        min_trials, max_trials, target_err, batch_size = 10_000, 100_000, 100, 2000

    print("=== Running E1 Primary: Unclipped Pure Gaussian Channel ===")
    rows_unclipped, mc_unclipped = run_awgn_sweep(
        cb, SNR_GRID_DB, min_trials, max_trials, target_err, batch_size, clip_0_255=False, base_seed=42
    )
    _save_csv(rows_unclipped, TAB_DIR / "e1_awgn_unclipped.csv")
    _save_csv(mc_unclipped, TAB_DIR / "e1_mcnemar_paired_unclipped.csv")

    print("\n=== Running E1 Secondary: 8-bit Sensor Clipped [0, 255] Channel ===")
    rows_clipped, mc_clipped = run_awgn_sweep(
        cb, SNR_GRID_DB, min_trials, max_trials, target_err, batch_size, clip_0_255=True, base_seed=42
    )
    _save_csv(rows_clipped, TAB_DIR / "e1_awgn_clipped255.csv")
    _save_csv(mc_clipped, TAB_DIR / "e1_mcnemar_paired_clipped255.csv")

    print("\n=== Generating Level 1 Publication Figures ===")
    plot_level1_figures(cb, rows_unclipped)
    print(f"Done! Tables saved in '{TAB_DIR}', figures saved in '{FIG_DIR}'.")


if __name__ == "__main__":
    main()