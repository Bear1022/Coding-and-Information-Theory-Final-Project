from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from pupil_apriltags import Detector

from src.acceptance import compute_b2a_official_decision_margin, compute_b2b_quality_stats
from src.codebook import Tag36h11Codebook
from src.graymodel import fit_dual_gray_planes
from src.quad_proposer import QuadProposerConfig, propose_quads
from src.sampler import sample_border_pixels, sample_data_cells_subpixel


UPSTREAM_PATH = Path("data/upstream/tag36h11.c")
SPLIT_DIR = Path("data/splits")
CACHE_DIR = Path("data/cache")


def extract_quad_features_for_images(
    cb: Tag36h11Codebook,
    img_dir: Path,
    image_names: list[str],
    cfg: QuadProposerConfig,
    split_label: str,
) -> dict[str, np.ndarray]:
    """Run controlled Python Quad Proposer and extract all shared features for B0..B4."""
    quad_img_ids: list[str] = []
    corners_list: list[np.ndarray] = []
    Y_list: list[np.ndarray] = []
    cv_list: list[np.ndarray] = []
    mu0_list: list[np.ndarray] = []
    mu1_list: list[np.ndarray] = []
    sb_list: list[float] = []
    vm_list: list[bool] = []
    lc_list: list[bool] = []
    fb_list: list[bool] = []
    b2a_m025_list: list[float] = []
    b2a_m000_list: list[float] = []
    b2a_v025_list: list[np.ndarray] = []
    b2a_v000_list: list[np.ndarray] = []
    rmean_list: list[float] = []
    rlow_list: list[float] = []
    mina_list: list[float] = []

    t0 = time.perf_counter()
    n_total = len(image_names)
    for idx, fname in enumerate(image_names, 1):
        img = cv2.imread(str(img_dir / fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_f = img.astype(np.float64)
        quads = propose_quads(img, cfg=cfg)

        for q in quads:
            border = sample_border_pixels(img_f, q, width_at_border=8)
            gm = fit_dual_gray_planes(border, cb.bit_x, cb.bit_y, a_min=10.0, sigma_min=2.0, allow_fallback=True)
            y_m, c_v, v_cells = sample_data_cells_subpixel(img_f, q, cb.bit_x, cb.bit_y, margin=0.2, grid_n=3)
            ok = gm.valid_model and bool(np.all(v_cells))

            if ok:
                m025, v025 = compute_b2a_official_decision_margin(cb, img_f, q, gm, decode_sharpening=0.25)
                m000, v000 = compute_b2a_official_decision_margin(cb, img_f, q, gm, decode_sharpening=0.0)
                qs = compute_b2b_quality_stats(y_m, gm.mu0_cells, gm.mu1_cells, a_min=10.0, r_max=1.5, low_gamma=0.25)
                r_mean, r_low, min_a = float(qs["R_mean"][0]), float(qs["R_low"][0]), float(qs["min_A"][0])
            else:
                m025, m000 = -1.0, -1.0
                v025 = np.zeros(36, dtype=np.float64)
                v000 = np.zeros(36, dtype=np.float64)
                r_mean, r_low, min_a = 0.0, 1.0, -1.0

            quad_img_ids.append(fname)
            corners_list.append(q.astype(np.float32))
            Y_list.append(np.nan_to_num(y_m, nan=0.0).astype(np.float32))
            cv_list.append(np.nan_to_num(c_v, nan=0.0).astype(np.float32))
            mu0_list.append(np.nan_to_num(gm.mu0_cells, nan=0.0).astype(np.float32))
            mu1_list.append(np.nan_to_num(gm.mu1_cells, nan=255.0).astype(np.float32))
            sb_list.append(float(gm.sigma_border))
            vm_list.append(ok)
            lc_list.append(bool(gm.low_contrast_flag))
            fb_list.append(bool(gm.plane_fallback_flag))
            b2a_m025_list.append(float(m025))
            b2a_m000_list.append(float(m000))
            b2a_v025_list.append(v025.astype(np.float32))
            b2a_v000_list.append(v000.astype(np.float32))
            rmean_list.append(r_mean)
            rlow_list.append(r_low)
            mina_list.append(min_a)

        if idx % 250 == 0 or idx == n_total:
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            eta = (n_total - idx) / max(rate, 1e-6)
            print(
                f"  [{split_label}] {idx:4d}/{n_total} imgs | quads={len(quad_img_ids):6d} | "
                f"{rate:.1f} img/s | ETA={eta:.0f}s"
            )

    n_q = len(quad_img_ids)
    return {
        "all_image_ids": np.array(image_names, dtype=object),
        "quad_image_ids": np.array(quad_img_ids, dtype=object),
        "corners": np.array(corners_list, dtype=np.float32) if n_q else np.empty((0, 4, 2), dtype=np.float32),
        "Y": np.array(Y_list, dtype=np.float32) if n_q else np.empty((0, 36), dtype=np.float32),
        "cell_var": np.array(cv_list, dtype=np.float32) if n_q else np.empty((0, 36), dtype=np.float32),
        "mu0": np.array(mu0_list, dtype=np.float32) if n_q else np.empty((0, 36), dtype=np.float32),
        "mu1": np.array(mu1_list, dtype=np.float32) if n_q else np.empty((0, 36), dtype=np.float32),
        "sigma_border": np.array(sb_list, dtype=np.float32),
        "valid_model": np.array(vm_list, dtype=bool),
        "low_contrast_flag": np.array(lc_list, dtype=bool),
        "plane_fallback_flag": np.array(fb_list, dtype=bool),
        "b2a_margin_025": np.array(b2a_m025_list, dtype=np.float32),
        "b2a_margin_000": np.array(b2a_m000_list, dtype=np.float32),
        "b2a_v36_025": np.array(b2a_v025_list, dtype=np.float32) if n_q else np.empty((0, 36), dtype=np.float32),
        "b2a_v36_000": np.array(b2a_v000_list, dtype=np.float32) if n_q else np.empty((0, 36), dtype=np.float32),
        "R_mean": np.array(rmean_list, dtype=np.float32),
        "R_low": np.array(rlow_list, dtype=np.float32),
        "min_A": np.array(mina_list, dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit COCO val2017 negatives, split 50/50 by image, and cache quads.")
    parser.add_argument("--img_dir", type=Path, default=Path("data/negative_images/val2017"))
    parser.add_argument("--max_images", type=int, default=5000, help="Use 5000 for full COCO val2017, or e.g. 2000 for faster run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    all_jpgs = sorted([p.name for p in args.img_dir.glob("*.jpg")])
    if not all_jpgs:
        raise FileNotFoundError(f"No .jpg images found in {args.img_dir}. Please download COCO val2017 first.")

    rng = np.random.default_rng(args.seed)
    if args.max_images < len(all_jpgs):
        chosen_idx = np.sort(rng.choice(len(all_jpgs), size=args.max_images, replace=False))
        selected = [all_jpgs[int(i)] for i in chosen_idx]
    else:
        selected = all_jpgs

    print(f"=== Phase 1: Auditing {len(selected)} COCO images for accidental AprilTag markers ===")
    detector = Detector(families="tag36h11", nthreads=4, quad_decimate=1.0)
    flagged: list[dict] = []
    clean_images: list[str] = []

    t0 = time.perf_counter()
    for idx, fname in enumerate(selected, 1):
        img = cv2.imread(str(args.img_dir / fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        dets = detector.detect(img)
        if len(dets) > 0:
            flagged.append(
                {
                    "image": fname,
                    "detections": [
                        {"tag_id": int(d.tag_id), "hamming": int(d.hamming), "margin": float(d.decision_margin)}
                        for d in dets
                    ],
                }
            )
        else:
            clean_images.append(fname)
        if idx % 500 == 0 or idx == len(selected):
            print(f"  [Audit] {idx:4d}/{len(selected)} | flagged={len(flagged)} | elapsed={time.perf_counter()-t0:.1f}s")

    audit_log = {
        "img_dir": str(args.img_dir),
        "seed": args.seed,
        "n_scanned": len(selected),
        "n_clean": len(clean_images),
        "n_flagged_excluded": len(flagged),
        "flagged_details": flagged,
    }
    (SPLIT_DIR / "audit_log.json").write_text(json.dumps(audit_log, indent=2), encoding="utf-8")
    print(f"Audit complete: {len(clean_images)} clean images, {len(flagged)} flagged & excluded.")

    # Phase 2: Strict image-level 50/50 Val / Test split
    perm = rng.permutation(len(clean_images))
    shuffled = [clean_images[int(i)] for i in perm]
    mid = len(shuffled) // 2
    val_imgs = sorted(shuffled[:mid])
    test_imgs = sorted(shuffled[mid:])

    (SPLIT_DIR / "neg_val_images.json").write_text(json.dumps(val_imgs, indent=2), encoding="utf-8")
    (SPLIT_DIR / "neg_test_images.json").write_text(json.dumps(test_imgs, indent=2), encoding="utf-8")
    print(f"Saved strict image-level 50/50 split: Val={len(val_imgs)} imgs, Test={len(test_imgs)} imgs.")

    # Phase 3: Extract & cache Q_Python quad features for Val & Test
    cb = Tag36h11Codebook.from_c_source(UPSTREAM_PATH)
    cfg = QuadProposerConfig()

    print("\n=== Phase 2: Extracting & Caching Val Negative Quads (Q_Python) ===")
    val_cache = extract_quad_features_for_images(cb, args.img_dir, val_imgs, cfg, split_label="NEG_VAL")
    np.savez_compressed(CACHE_DIR / "neg_val_quads.npz", **val_cache)

    print("\n=== Phase 3: Extracting & Caching Test Negative Quads (Q_Python) ===")
    test_cache = extract_quad_features_for_images(cb, args.img_dir, test_imgs, cfg, split_label="NEG_TEST")
    np.savez_compressed(CACHE_DIR / "neg_test_quads.npz", **test_cache)

    print(
        f"\nDone! Cached Val={len(val_cache['quad_image_ids'])} quads, "
        f"Test={len(test_cache['quad_image_ids'])} quads in '{CACHE_DIR}'."
    )


if __name__ == "__main__":
    main()