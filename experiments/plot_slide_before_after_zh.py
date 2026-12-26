from __future__ import annotations

import csv
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

from experiments.exp_false_accept import _score_all_methods
from src.codebook import Tag36h11Codebook
from src.decoders import decode_gaussian_soft_ml, decode_hard_bdd
from src.eae_decoder import decode_error_and_erasure
from src.graymodel import fit_dual_gray_planes
from src.quad_proposer import QuadProposerConfig, propose_quads
from src.sampler import (
    bilinear_sample,
    compute_homography_from_quad,
    get_border_canonical_coords,
    project_canonical_points,
    sample_border_pixels,
    sample_data_cells_subpixel,
)
from src.simulator import render_tag_image, snr_cell_db_to_sigma


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")
COCO_DIR = Path("data/negative_images/val2017")
CACHE_DIR = Path("data/cache")
TAB_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")


def setup_chinese_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Taipei Sans TC Beta", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10.5


def _status_text(accepted: bool, pred_h: int, true_h: int) -> str:
    if not accepted:
        return "拒絕"
    return "成功" if pred_h == true_h else "誤判"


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


def _warp_quad_to_10x10_patch(gray_u8: np.ndarray, quad_corners: np.ndarray, out_px: int = 100) -> np.ndarray:
    """Warp detected 8x8 black-border quad into [10, 90]^2 inside a 100x100 10x10 tag patch."""
    c0 = out_px * 0.1
    c1 = out_px * 0.9
    dst = np.array([[c0, c0], [c1, c0], [c1, c1], [c0, c1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad_corners.astype(np.float32), dst)
    return cv2.warpPerspective(gray_u8, M, (out_px, out_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _save_4_gray_panels(
    imgs: list[np.ndarray],
    titles: list[str],
    suptitle: str,
    out_stem: str,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.9))
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(np.clip(img, 0, 255), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(suptitle, fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved -> {FIG_DIR / f'{out_stem}.png'}")


def plot_e1_awgn_4panel(cb: Tag36h11Codebook) -> None:
    tid, rot = 7, 0
    h_true = cb.get_hypothesis_index(tid, rot)
    true_bits = cb.hyp_bits[h_true]
    b0, w0 = 50.0, 210.0
    tau = 0.5 * (b0 + w0)
    clean_mu = np.where(true_bits == 1, w0, b0)

    rng = np.random.default_rng(101)
    # Use one base unit-normal noise vector scaled across SNRs so visual progression is direct
    z_unit = rng.normal(0.0, 1.0, size=36)

    specs: list[tuple[str, float | None]] = [
        ("處理前：原圖 (無雜訊)", None),
        ("處理後：SNR = 4 dB", 4.0),
        ("處理後：SNR = 0 dB", 0.0),
        ("處理後：SNR = -2 dB", -2.0),
    ]

    imgs: list[np.ndarray] = []
    titles: list[str] = []
    for label, snr_db in specs:
        if snr_db is None:
            y = clean_mu.copy()
            sigma = 2.0
        else:
            sigma = snr_cell_db_to_sigma(snr_db, black_val=b0, white_val=w0)
            y = clean_mu + sigma * z_unit

        canvas10 = cb.bits_to_canvas10x10(true_bits, black_val=b0, white_val=w0)
        canvas10[cb.bit_y + 1, cb.bit_x + 1] = np.clip(y, 0.0, 255.0)
        img = np.repeat(np.repeat(canvas10, 12, axis=0), 12, axis=1)

        n_err = int(np.sum((y >= tau).astype(np.uint8) != true_bits))
        ra = decode_hard_bdd(cb, y[None, :], b0, w0, max_hamming=2)
        rc = decode_gaussian_soft_ml(cb, y[None, :], b0, w0, sigma=sigma)

        s_bdd = _status_text(bool(ra.accepted[0]), int(ra.pred_hyp_idx[0]), h_true)
        s_m2 = _status_text(bool(rc.accepted[0]), int(rc.pred_hyp_idx[0]), h_true)

        imgs.append(img)
        titles.append(f"{label}\n硬錯 {n_err} 格｜原版:{s_bdd}｜軟判決:{s_m2}")

    _save_4_gray_panels(
        imgs,
        titles,
        suptitle=f"實驗 E1：純高斯雜訊（AWGN）處理前後對比（tag36h11 ID={tid}）",
        out_stem="slide_e1_awgn_4panel",
    )


def plot_e2_blur_4panel(cb: Tag36h11Codebook) -> None:
    tid, rot = 7, 0
    h_true = cb.get_hypothesis_index(tid, rot)
    true_bits = cb.hyp_bits[h_true]
    b0, w0 = 50.0, 210.0
    clean_img, corners = render_tag_image(cb, tid, rot, b0, w0, cell_px=10, pad_cells=1)

    rng = np.random.default_rng(202)
    noise_base = rng.normal(0.0, 5.0, size=clean_img.shape)
    specs = [
        ("處理前：原圖 (0 px)", 0.0),
        ("處理後：輕度模糊 (σ=3 px)", 3.0),
        ("處理後：重度模糊 (σ=6 px)", 6.0),
        ("處理後：極端模糊 (σ=8 px)", 8.0),
    ]

    imgs: list[np.ndarray] = []
    titles: list[str] = []
    for label, sb in specs:
        if sb == 0.0:
            deg_img = clean_img.copy()
        else:
            deg_img = cv2.GaussianBlur(clean_img, (0, 0), sigmaX=sb, sigmaY=sb, borderType=cv2.BORDER_REPLICATE) + noise_base

        border = sample_border_pixels(deg_img, corners, width_at_border=8)
        gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=5.0, sigma_min=2.0, allow_fallback=True)
        y_m, _, _ = sample_data_cells_subpixel(deg_img, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

        n_err = int(np.sum((y_m >= gm.tau_cells).astype(np.uint8) != true_bits))
        ra = decode_hard_bdd(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], max_hamming=2)
        rc = decode_gaussian_soft_ml(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], sigma=gm.sigma_border)

        s_bdd = _status_text(bool(ra.accepted[0]), int(ra.pred_hyp_idx[0]), h_true)
        s_m2 = _status_text(bool(rc.accepted[0]), int(rc.pred_hyp_idx[0]), h_true)

        imgs.append(deg_img)
        titles.append(f"{label}\n硬錯 {n_err} 格｜原版:{s_bdd}｜軟判決:{s_m2}")

    _save_4_gray_panels(
        imgs,
        titles,
        suptitle=f"實驗 E2：高斯模糊處理前後對比（格寬 10 px，tag36h11 ID={tid}）",
        out_stem="slide_e2_blur_4panel",
    )


def plot_e3_affine_4panel(cb: Tag36h11Codebook) -> None:
    tid, rot = 7, 0
    h_true = cb.get_hypothesis_index(tid, rot)
    true_bits = cb.hyp_bits[h_true]
    b0, w0 = 40.0, 120.0
    clean_img, corners = render_tag_image(cb, tid, rot, b0, w0, cell_px=10, pad_cells=1)

    H_img, W_img = clean_img.shape
    yy, xx = np.meshgrid(np.arange(H_img, dtype=np.float64), np.arange(W_img, dtype=np.float64), indexing="ij")
    c0, c1 = float(corners[0, 0]), float(corners[1, 0])
    tx = (xx - c0) / (c1 - c0)
    ty = (yy - c0) / (c1 - c0)

    rng = np.random.default_rng(303)
    noise_base = rng.normal(0.0, 95.0, size=clean_img.shape)

    specs: list[tuple[str, float | None]] = [
        ("處理前：原圖 (均勻對比)", None),
        ("處理後：斜光 g=0.40 + 雜訊", 0.40),
        ("處理後：斜光 g=0.25 + 雜訊", 0.25),
        ("處理後：斜光 g=0.10 + 雜訊", 0.10),
    ]

    imgs: list[np.ndarray] = []
    titles: list[str] = []
    for label, g_r in specs:
        if g_r is None:
            deg_img = clean_img.copy()
        else:
            b_map = 10.0 + 45.0 * tx - 20.0 * ty
            g_map = 1.0 - (1.0 - g_r) * tx
            deg_img = b_map + g_map * clean_img + noise_base

        border = _sample_border_subpixel(deg_img, corners, width_at_border=8)
        gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=2.0, sigma_min=2.0, allow_fallback=True)
        y_m, _, _ = sample_data_cells_subpixel(deg_img, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

        n_err = int(np.sum((y_m >= gm.tau_cells).astype(np.uint8) != true_bits))
        ra = decode_hard_bdd(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], max_hamming=2)
        rc = decode_gaussian_soft_ml(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], sigma=gm.sigma_border)

        s_bdd = _status_text(bool(ra.accepted[0]), int(ra.pred_hyp_idx[0]), h_true)
        s_m2 = _status_text(bool(rc.accepted[0]), int(rc.pred_hyp_idx[0]), h_true)

        imgs.append(deg_img)
        titles.append(f"{label}\n硬錯 {n_err} 格｜原版:{s_bdd}｜軟判決:{s_m2}")

    _save_4_gray_panels(
        imgs,
        titles,
        suptitle=f"實驗 E3：斜向仿射光照（左亮右暗）處理前後對比（tag36h11 ID={tid}）",
        out_stem="slide_e3_affine_4panel",
    )


def plot_e4_occlusion_4panel(cb: Tag36h11Codebook) -> None:
    tid, rot = 7, 0
    h_true = cb.get_hypothesis_index(tid, rot)
    true_bits = cb.hyp_bits[h_true]
    b0, w0 = 50.0, 210.0
    cell_px, pad_cells = 10, 1
    clean_img, corners = render_tag_image(cb, tid, rot, b0, w0, cell_px=cell_px, pad_cells=pad_cells)

    rng = np.random.default_rng(404)
    occ_cells = _sample_contiguous_cells_6x6(8, rng)
    noise_base = rng.normal(0.0, 5.0, size=clean_img.shape)

    specs: list[tuple[str, float | None]] = [
        ("處理前：原圖 (無遮蔽)", None),
        ("處理後：中灰遮蔽 (8 格)", 130.0),
        ("處理後：純黑遮蔽 (8 格)", 50.0),
        ("處理後：純白遮蔽 (8 格)", 210.0),
    ]

    imgs: list[np.ndarray] = []
    titles: list[str] = []
    for label, m_val in specs:
        deg_img = clean_img.copy()
        if m_val is not None:
            for r, c in occ_cells:
                y0 = (pad_cells + 2 + r) * cell_px
                x0 = (pad_cells + 2 + c) * cell_px
                deg_img[y0 : y0 + cell_px, x0 : x0 + cell_px] = m_val
            deg_img = deg_img + noise_base

        border = sample_border_pixels(deg_img, corners, width_at_border=8)
        gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=5.0, sigma_min=2.0, allow_fallback=True)
        y_m, _, _ = sample_data_cells_subpixel(deg_img, corners, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)

        ra = decode_hard_bdd(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], max_hamming=2)
        re = decode_error_and_erasure(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], gamma_e=0.25, t_ea=10, a_min=5.0)
        rc = decode_gaussian_soft_ml(cb, y_m[None, :], gm.mu0_cells[None, :], gm.mu1_cells[None, :], sigma=gm.sigma_border)

        s_bdd = _status_text(bool(ra.accepted[0]), int(ra.pred_hyp_idx[0]), h_true)
        s_eae = _status_text(bool(re.accepted[0]), int(re.pred_hyp_idx[0]), h_true)
        s_m2 = _status_text(bool(rc.accepted[0]), int(rc.pred_hyp_idx[0]), h_true)

        imgs.append(deg_img)
        titles.append(f"{label}\n原版:{s_bdd}｜抹除:{s_eae}｜軟判決:{s_m2}")

    _save_4_gray_panels(
        imgs,
        titles,
        suptitle=f"實驗 E4：局部連續遮蔽（同區域 8 格）處理前後對比（tag36h11 ID={tid}）",
        out_stem="slide_e4_occlusion_4panel",
    )


def _load_m2_0fp_threshold() -> float:
    path = TAB_DIR / "e5_zero_fp_supplement.csv"
    if path.is_file():
        for r in csv.DictReader(path.open("r", encoding="utf-8")):
            if r["method"] == "B4-M2: Gaussian Soft-ML" and r["calibration_mode"] == "blind_val_0fp":
                return float(r["threshold"])
    return 0.4144


def plot_e5_coco_before_after(cb: Tag36h11Codebook) -> None:
    neg_test = dict(np.load(CACHE_DIR / "neg_test_quads.npz", allow_pickle=True))
    test_neg_res = _score_all_methods(cb, neg_test)
    m2_scores = test_neg_res["B4-M2: Gaussian Soft-ML"]["score"]
    tau_0fp = _load_m2_0fp_threshold()

    # 4 representative COCO Test background images from the hardest cases
    target_cases = [
        ("000000334977.jpg", "手機介面"),
        ("000000322864.jpg", "大樓窗格"),
        ("000000225532.jpg", "公路路牌"),
        ("000000267946.jpg", "指示標誌"),
    ]

    # --- E5-1: 4 COCO images Before (red quad on original) vs After (warped 10x10 patch) ---
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 6.8))
    quad_imgs_arr = neg_test["quad_image_ids"]
    selected_info: dict[str, tuple[np.ndarray, float]] = {}

    for col, (fname, zh_desc) in enumerate(target_cases):
        idxs = np.flatnonzero(quad_imgs_arr == fname)
        best_q_i = int(idxs[np.argmax(m2_scores[idxs])])
        q_corners = neg_test["corners"][best_q_i].astype(np.float64)
        margin_val = float(m2_scores[best_q_i])
        selected_info[fname] = (q_corners, margin_val)

        img_bgr = cv2.imread(str(COCO_DIR / fname))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Top row: original photo with detected red quad (slightly cropped around quad for clarity)
        vis_top = img_rgb.copy()
        poly = np.rint(q_corners).astype(np.int32)
        cv2.polylines(vis_top, [poly], isClosed=True, color=(255, 40, 40), thickness=3)

        warped = _warp_quad_to_10x10_patch(img_gray, q_corners, out_px=100)

        axes[0, col].imshow(vis_top)
        axes[0, col].set_title(f"處理前：{zh_desc}\n({fname})", fontsize=10.2, pad=6)
        axes[1, col].imshow(warped, cmap="gray", vmin=0, vmax=255)
        verdict = "拒絕" if margin_val < tau_0fp else "誤報"
        axes[1, col].set_title(
            f"處理後：拉正為候選方塊\nM2 Margin={margin_val:.2f} (<{tau_0fp:.2f} {verdict})",
            fontsize=10.0,
            pad=6,
        )
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    fig.suptitle("實驗 E5-1：COCO 自然背景四組對比（上排：原圖偵測紅框｜下排：透視拉正後之候選圖）", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "slide_e5_1_coco_4pairs.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / "slide_e5_1_coco_4pairs.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved -> {FIG_DIR / 'slide_e5_1_coco_4pairs.png'}")

    # --- E5-2: Single COCO image 4-step pipeline (Original -> Adaptive Thresh -> All Quads -> Warped Patch) ---
    fname_demo = "000000334977.jpg"
    q_top, m_top = selected_info[fname_demo]
    img_bgr = cv2.imread(str(COCO_DIR / fname_demo))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    cfg = QuadProposerConfig()
    binary = cv2.adaptiveThreshold(
        img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, cfg.thresh_c
    )
    all_quads = propose_quads(img_gray, cfg=cfg)
    vis_quads = img_rgb.copy()
    for q in all_quads:
        cv2.polylines(vis_quads, [np.rint(q).astype(np.int32)], True, (255, 220, 0), 2)
    cv2.polylines(vis_quads, [np.rint(q_top).astype(np.int32)], True, (255, 30, 30), 4)
    warped_top = _warp_quad_to_10x10_patch(img_gray, q_top, out_px=100)

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 4.1))
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"步驟 1：原始自然照片\n({fname_demo})", fontsize=10.2, pad=8)

    axes[1].imshow(binary, cmap="gray")
    axes[1].set_title("步驟 2：自適應二值化\n(提取暗色封閉邊緣)", fontsize=10.2, pad=8)

    axes[2].imshow(vis_quads)
    axes[2].set_title(f"步驟 3：偵測凸四邊形\n共 {len(all_quads)} 個框 (紅框為最高分)", fontsize=10.2, pad=8)

    axes[3].imshow(warped_top, cmap="gray", vmin=0, vmax=255)
    axes[3].set_title(f"步驟 4：透視拉正送入解碼\nM2 Margin={m_top:.2f} → 拒絕", fontsize=10.2, pad=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("實驗 E5-2：單張自然背景影像之四步驟前端處理與解碼拒收流程", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "slide_e5_2_coco_4steps.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG_DIR / "slide_e5_2_coco_4steps.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved -> {FIG_DIR / 'slide_e5_2_coco_4steps.png'}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_chinese_matplotlib()
    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)

    plot_e1_awgn_4panel(cb)
    plot_e2_blur_4panel(cb)
    plot_e3_affine_4panel(cb)
    plot_e4_occlusion_4panel(cb)
    plot_e5_coco_before_after(cb)


if __name__ == "__main__":
    main()