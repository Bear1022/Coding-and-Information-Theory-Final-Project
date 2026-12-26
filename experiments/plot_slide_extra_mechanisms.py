from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.codebook import Tag36h11Codebook
from src.decoders import decode_gaussian_soft_ml
from src.eae_decoder import decode_error_and_erasure
from src.graymodel import compute_model3_per_bit_sigma, fit_dual_gray_planes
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


def setup_chinese_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Taipei Sans TC Beta", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10.5


def _sample_border_subpixel(
    img: np.ndarray,
    corners: np.ndarray,
    width_at_border: int = 8,
    margin: float = 0.2,
    grid_n: int = 3,
) -> dict[str, np.ndarray]:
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


def _sample_contiguous_cells_6x6(k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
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


def plot_extra_a_tag_anatomy(cb: Tag36h11Codebook) -> None:
    """新圖 A (P2)：10x10 tag36h11 構造拆解（官方非列優先編號）＋ 硬切 vs 抹除 vs 軟判決概念圖。"""
    tid, rot = 7, 0
    h_idx = cb.get_hypothesis_index(tid, rot)
    bits = cb.hyp_bits[h_idx]
    canvas = cb.bits_to_canvas10x10(bits, black_val=45.0, white_val=235.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.25]})

    ax1.imshow(canvas, cmap="gray", vmin=0, vmax=255)
    ax1.add_patch(Rectangle((-0.48, -0.48), 9.96, 9.96, fill=False, edgecolor="#0072B2", linewidth=2.5))
    ax1.add_patch(Rectangle((0.5, 0.5), 8.0, 8.0, fill=False, edgecolor="#E69F00", linewidth=2.5, linestyle="--"))
    ax1.add_patch(Rectangle((1.5, 1.5), 6.0, 6.0, fill=False, edgecolor="#009E73", linewidth=2.5))

    for i in range(cb.nbits):
        gx = int(cb.bit_x[i]) + 1
        gy = int(cb.bit_y[i]) + 1
        txt_color = "#111111" if bits[i] == 1 else "#FFFFFF"
        ax1.text(gx, gy, str(i), ha="center", va="center", fontsize=7.5, color=txt_color, fontweight="bold")

    ax1.set_title(
        "tag36h11 結構（10×10 格，ID=7）\n藍框:外白邊(36格)｜橘虛線:內黑框(28格)｜綠框:6×6資料(官方非列優先編號)",
        fontsize=9.5,
        pad=10,
    )
    ax1.set_xticks([])
    ax1.set_yticks([])

    y_axis = np.linspace(30.0, 230.0, 400)
    tau, A = 130.0, 80.0
    r = (y_axis - tau) / A

    hard_w = np.ones_like(y_axis)
    eae_w = np.where(np.abs(r) < 0.25, 0.0, 1.0)
    soft_w = np.clip(np.abs(r), 0.0, 1.25)

    ax2.plot(y_axis, hard_w, "--", color="#D55E00", linewidth=2.4, label="原版硬判決：不管多灰，一律給滿 1 票")
    ax2.plot(y_axis, eae_w, "-.", color="#CC79A7", linewidth=2.4, label="抹除解碼：中間灰色區直接跳過 (0 票)")
    ax2.plot(y_axis, soft_w, "-", color="#009E73", linewidth=2.8, label="軟判決：越靠黑白兩端越大聲，中間灰越小聲")
    ax2.axvspan(tau - 0.25 * A, tau + 0.25 * A, color="#CC79A7", alpha=0.14, label="低可靠度中灰地帶 (|r| < 0.25)")
    ax2.axvline(tau, color="gray", linestyle=":", linewidth=1.3)
    ax2.text(50, 1.32, "純黑 (μ0=50)", ha="center", fontsize=9.5, color="#333333")
    ax2.text(130, 1.32, "門檻 (τ=130)", ha="center", fontsize=9.5, color="#555555")
    ax2.text(210, 1.32, "純白 (μ1=210)", ha="center", fontsize=9.5, color="#333333")

    ax2.set_xlim(30, 230)
    ax2.set_ylim(-0.08, 1.44)
    ax2.set_xlabel("單格觀測灰階值 y_j")
    ax2.set_ylabel("該格在解碼時的相對投票權重")
    ax2.set_title("為什麼原版一糊就掛？三種解碼對「中間灰」的處理差異", fontsize=10.5, pad=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    out = FIG_DIR / "slide_extra_a_tag_anatomy.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved -> {out}")


def plot_extra_b_e2_var_trap(cb: Tag36h11Codebook) -> None:
    """新圖 B (P10)：實驗 E2 重度模糊 (σ=6 px) 單例破案（已加入 m_err < m_ok 防自打臉條件）。"""
    rng = np.random.default_rng(2026)
    sb = 6.0
    chosen = None
    fallback = None

    for _ in range(500):
        h_true = int(rng.integers(0, cb.hyp_bits.shape[0]))
        tid, rot = int(cb.hyp_id[h_true]), int(cb.hyp_rot[h_true])
        img, corners = render_tag_image(cb, tid, rot, 50.0, 210.0, cell_px=10, pad_cells=1)
        deg = cv2.GaussianBlur(img, (0, 0), sigmaX=sb, sigmaY=sb, borderType=cv2.BORDER_REPLICATE)
        deg = deg + rng.normal(0.0, 5.0, size=deg.shape)

        border = sample_border_pixels(deg, corners, width_at_border=8)
        gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=5.0, sigma_min=2.0, allow_fallback=True)
        y_m, c_v, _ = sample_data_cells_subpixel(deg, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

        r_m2 = decode_gaussian_soft_ml(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], sigma=gm.sigma_border)
        sig_m3 = compute_model3_per_bit_sigma(gm.sigma_border, c_v[None, :], alpha=1.0, sigma_min=2.0, sigma_max=60.0)
        r_m3a = decode_gaussian_soft_ml(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], sigma=sig_m3)

        if int(r_m2.pred_hyp_idx[0]) == h_true and int(r_m3a.pred_hyp_idx[0]) != h_true:
            hard_err = ((y_m >= gm.tau_cells).astype(np.uint8) != cb.hyp_bits[h_true])
            if np.any(hard_err) and np.any(~hard_err):
                cell_std = np.sqrt(np.maximum(c_v, 0.0))
                m_err = float(np.mean(cell_std[hard_err]))
                m_ok = float(np.mean(cell_std[~hard_err]))
                cand = (tid, rot, h_true, deg, gm, y_m, c_v, int(r_m3a.pred_hyp_idx[0]), m_err, m_ok)
                if fallback is None:
                    fallback = cand
                if m_err < m_ok:
                    chosen = cand
                    break

    if chosen is None:
        chosen = fallback
    assert chosen is not None, "Could not find an M2=OK / M3a=FAIL blur case."

    tid, rot, h_true, deg, gm, y_m, c_v, pred_m3a, mean_std_err, mean_std_ok = chosen
    true_bits = cb.hyp_bits[h_true]
    hard_err = ((y_m >= gm.tau_cells).astype(np.uint8) != true_bits)
    err_grid = cb.values_to_grid6x6(hard_err.astype(np.float64))
    std_grid = cb.values_to_grid6x6(np.sqrt(np.maximum(c_v, 0.0)))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    axes[0].imshow(np.clip(deg, 0, 255), cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"重度模糊 σ=6 px（ID={tid}, rot={rot}）\n單純高斯 M2: 成功｜加變異數 M3a: 誤判成 ID={cb.hyp_id[pred_m3a]}",
        fontsize=9.8,
        pad=8,
    )

    axes[1].imshow(err_grid, cmap="Reds", vmin=0, vmax=1)
    axes[1].set_title(f"6×6 硬判決錯位格（共錯 {int(hard_err.sum())} 格）\n紅格＝被相鄰顏色吃掉而翻轉", fontsize=9.8, pad=8)

    im = axes[2].imshow(std_grid, cmap="viridis")
    for r_i in range(6):
        for c_i in range(6):
            if err_grid[r_i, c_i] > 0.5:
                axes[2].add_patch(Rectangle((c_i - 0.48, r_i - 0.48), 0.96, 0.96, fill=False, edgecolor="#FF3333", linewidth=2.2))

    suffix = "（錯格反而更平坦！）" if mean_std_err < mean_std_ok else "（錯格未能有效降權）"
    axes[2].set_title(
        f"6×6 格內標準差 √(s_cell²)（紅框＝錯誤格）\n錯格平均 {mean_std_err:.1f} vs. 正確格 {mean_std_ok:.1f}{suffix}",
        fontsize=9.5,
        pad=8,
    )
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("實驗 E2 破案：為什麼加局部變異數（M3a）在重度模糊反而變差？", fontsize=12.5, y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "slide_extra_b_e2_var_trap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved -> {out} (ID={tid}, err_cells={int(hard_err.sum())}, err_std={mean_std_err:.2f}, ok_std={mean_std_ok:.2f})")


def plot_extra_c_e3_m1_vs_m2_weights(cb: Tag36h11Codebook) -> None:
    """新圖 C (P13)：實驗 E3 斜向光照 (g_right=0.10) 下 M1 與 M2 逐格權重 6x6 熱圖直觀對比。"""
    tid, rot = 7, 0
    b0, w0 = 40.0, 120.0
    clean_img, corners = render_tag_image(cb, tid, rot, b0, w0, cell_px=10, pad_cells=1)
    H_i, W_i = clean_img.shape
    yy, xx = np.meshgrid(np.arange(H_i, dtype=np.float64), np.arange(W_i, dtype=np.float64), indexing="ij")
    c0, c1 = float(corners[0, 0]), float(corners[1, 0])
    tx = (xx - c0) / (c1 - c0)
    ty = (yy - c0) / (c1 - c0)

    g_r = 0.10
    b_map = 10.0 + 45.0 * tx - 20.0 * ty
    g_map = 1.0 - (1.0 - g_r) * tx
    rng = np.random.default_rng(303)
    deg = b_map + g_map * clean_img + rng.normal(0.0, 95.0, size=clean_img.shape)

    border = _sample_border_subpixel(deg, corners, width_at_border=8)
    gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=2.0, sigma_min=2.0, allow_fallback=True)
    y_m, _, _ = sample_data_cells_subpixel(deg, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

    w_m1 = np.abs(np.clip((y_m - gm.tau_cells) / gm.A_safe_cells, -1.5, 1.5))
    w_m2 = 2.0 * np.maximum(gm.A_cells, 0.0) * np.abs(y_m - gm.tau_cells) / (gm.sigma_border ** 2)

    g_m1 = cb.values_to_grid6x6(w_m1 / max(float(w_m1.max()), 1e-9))
    g_m2 = cb.values_to_grid6x6(w_m2 / max(float(w_m2.max()), 1e-9))

    m1_l, m1_r = float(g_m1[:, :3].mean()), float(g_m1[:, 3:].mean())
    m2_l, m2_r = float(g_m2[:, :3].mean()), float(g_m2[:, 3:].mean())

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    axes[0].imshow(np.clip(deg, 0, 255), cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("斜向光照 g_right=0.10 ＋ 雜訊\n左側清楚 (g=1.0) → 右側極暗 (g=0.1)", fontsize=9.8, pad=8)

    im1 = axes[1].imshow(g_m1, cmap="magma", vmin=0, vmax=1)
    axes[1].set_title(
        f"M1 權重 |y - τ| / A_j（相對比例）\n左半均 {m1_l:.2f} vs. 右半均 {m1_r:.2f}（暗區反被放大！）",
        fontsize=9.6,
        pad=8,
    )
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(g_m2, cmap="magma", vmin=0, vmax=1)
    axes[2].set_title(
        f"M2 權重 A_j |y - τ| / σ²（相對比例）\n左半均 {m2_l:.2f} vs. 右半均 {m2_r:.2f}（自動壓暗右半！）",
        fontsize=9.6,
        pad=8,
    )
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("實驗 E3 機制破案：為何非均勻光照下，高斯 M2 比正規化 M1 更懂得「少聽暗處的話」？", fontsize=12.2, y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "slide_extra_c_e3_m1_vs_m2_weights.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved -> {out} (M1 L={m1_l:.2f}/R={m1_r:.2f} | M2 L={m2_l:.2f}/R={m2_r:.2f})")


def plot_extra_d_e4_erasure_blindspot(cb: Tag36h11Codebook) -> None:
    """新圖 D (P16)：實驗 E4 抹除解碼死穴對比——同位置 8 格遮蔽，中灰全抓到 (E=8) vs 純白全漏抓 (E=0)。"""
    tid, rot = 7, 0
    b0, w0 = 50.0, 210.0
    cell_px, pad_cells = 10, 1
    clean_img, corners = render_tag_image(cb, tid, rot, b0, w0, cell_px=cell_px, pad_cells=pad_cells)

    rng = np.random.default_rng(404)
    occ_cells = _sample_contiguous_cells_6x6(8, rng)
    noise_base = rng.normal(0.0, 5.0, size=clean_img.shape)

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.6))
    row_specs = [
        ("中灰遮蔽 (130)：半透明／灰紙", 130.0),
        ("純白遮蔽 (210)：反光高光／白紙", 210.0),
    ]

    for row_idx, (row_lbl, m_val) in enumerate(row_specs):
        deg = clean_img.copy()
        for r_c, c_c in occ_cells:
            y0 = (pad_cells + 2 + r_c) * cell_px
            x0 = (pad_cells + 2 + c_c) * cell_px
            deg[y0 : y0 + cell_px, x0 : x0 + cell_px] = m_val
        deg = deg + noise_base

        border = sample_border_pixels(deg, corners, width_at_border=8)
        gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=5.0, sigma_min=2.0, allow_fallback=True)
        y_m, _, _ = sample_data_cells_subpixel(deg, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

        r_vals = (y_m - gm.tau_cells) / gm.A_safe_cells
        erased = (np.abs(r_vals) < 0.25).astype(np.float64)
        erased_grid = cb.values_to_grid6x6(erased)
        re = decode_error_and_erasure(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], gamma_e=0.25, t_ea=10, a_min=5.0)
        n_e = int(re.erasure_count[0])

        axes[row_idx, 0].imshow(np.clip(deg, 0, 255), cmap="gray", vmin=0, vmax=255)
        axes[row_idx, 0].set_title(f"{row_lbl}\n（連續遮蔽 8 格）", fontsize=10.2, pad=8)

        axes[row_idx, 1].imshow(erased_grid, cmap="Reds", vmin=0, vmax=1)
        for r_c, c_c in occ_cells:
            axes[row_idx, 1].add_patch(
                Rectangle((c_c - 0.48, r_c - 0.48), 0.96, 0.96, fill=False, edgecolor="#0072B2", linewidth=2.0, linestyle="--")
            )
        verdict = "全部抓出跳過！" if n_e == 8 else "完全看不出被遮（誤當正常格）！"
        axes[row_idx, 1].set_title(
            f"6×6 抹除偵測結果（紅格＝標為 E｜藍虛線＝真實遮蔽區）\n實際抓到 E = {n_e} 格 → {verdict}",
            fontsize=9.8,
            pad=8,
        )

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("實驗 E4 機制破案：為何抹除解碼「怕純色遮蔽」？", fontsize=12.8, y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "slide_extra_d_e4_erasure_blindspot.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved -> {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_chinese_matplotlib()
    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)

    plot_extra_a_tag_anatomy(cb)
    plot_extra_b_e2_var_trap(cb)
    plot_extra_c_e3_m1_vs_m2_weights(cb)
    plot_extra_d_e4_erasure_blindspot(cb)


if __name__ == "__main__":
    main()