from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class QuadProposerConfig:
    """Fixed, deterministic configuration for the controlled Python OpenCV Quad Proposer.

    Note: All decoders (B0..B4) receive the exact same candidate list produced by this config.
    False-accept rates measured on these candidates are strictly P(FA | Q_Python), NOT official C99 FPR.
    """

    block_sizes: tuple[int, ...] = (15, 31)
    thresh_c: float = 5.0
    poly_eps_frac: float = 0.04
    min_area: float = 256.0
    max_area_frac: float = 0.80
    min_side_px: float = 14.0
    max_side_ratio: float = 4.0
    min_angle_deg: float = 30.0
    max_angle_deg: float = 150.0
    nms_iou_thresh: float = 0.70


def order_quad_corners_canonical(pts: np.ndarray) -> np.ndarray:
    """Order 4 quad corners clockwise in image coords (x right, y down), starting at min(x + y).

    V2.4 safeguard:
        1. Sort around centroid by atan2(y - cy, x - cx) ascending (clockwise in image coords)
           and verify positive 2D Shoelace signed area.
        2. Cyclically shift so corner 0 is uniquely the vertex minimizing (x + y) (top-left-most).
    """
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    centroid = p.mean(axis=0)
    angles = np.arctan2(p[:, 1] - centroid[1], p[:, 0] - centroid[0])
    p = p[np.argsort(angles)]

    # Shoelace signed area in image coords (x right, y down): > 0 means clockwise
    x, y = p[:, 0], p[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0.0:
        p = p[::-1].copy()

    start_idx = int(np.argmin(p[:, 0] + p[:, 1]))
    return np.roll(p, -start_idx, axis=0)


def convex_quad_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute exact intersection-over-union (IoU) between two convex 4-point polygons."""
    p1 = np.asarray(q1, dtype=np.float32).reshape(4, 2)
    p2 = np.asarray(q2, dtype=np.float32).reshape(4, 2)

    # Fast AABB rejection before exact polygon intersection
    if (
        p1[:, 0].max() < p2[:, 0].min()
        or p2[:, 0].max() < p1[:, 0].min()
        or p1[:, 1].max() < p2[:, 1].min()
        or p2[:, 1].max() < p1[:, 1].min()
    ):
        return 0.0

    area1 = float(cv2.contourArea(p1))
    area2 = float(cv2.contourArea(p2))
    if area1 <= 0.0 or area2 <= 0.0:
        return 0.0

    inter_area, _ = cv2.intersectConvexConvex(p1, p2)
    union_area = area1 + area2 - float(inter_area)
    if union_area <= 0.0:
        return 0.0
    return float(inter_area) / union_area


def _is_valid_quad_geometry(quad: np.ndarray, cfg: QuadProposerConfig, max_area: float) -> tuple[bool, float]:
    area = float(cv2.contourArea(quad.astype(np.float32)))
    if area < cfg.min_area or area > max_area:
        return False, area

    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    min_len = float(lengths.min())
    max_len = float(lengths.max())
    if min_len < cfg.min_side_px or (max_len / max(min_len, 1e-6)) > cfg.max_side_ratio:
        return False, area

    # Interior angle check at all 4 vertices
    for i in range(4):
        v1 = quad[(i - 1) % 4] - quad[i]
        v2 = quad[(i + 1) % 4] - quad[i]
        cos_ang = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9))
        ang_deg = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
        if ang_deg < cfg.min_angle_deg or ang_deg > cfg.max_angle_deg:
            return False, area

    return True, area


def propose_quads(
    img: np.ndarray,
    cfg: QuadProposerConfig | None = None,
) -> list[np.ndarray]:
    """Extract deduplicated, canonically ordered convex candidate quads from a grayscale image.

    Returns:
        List of float64 arrays of shape (4, 2) in image (x=col, y=row) coordinates.
    """
    if cfg is None:
        cfg = QuadProposerConfig()

    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    img_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr

    h, w = img_u8.shape
    max_area = cfg.max_area_frac * float(h * w)
    raw_candidates: list[tuple[float, np.ndarray]] = []

    for bsize in cfg.block_sizes:
        # Ensure odd block size >= 3 and smaller than image
        bs = int(bsize) | 1
        if bs < 3 or bs >= min(h, w):
            continue
        binary = cv2.adaptiveThreshold(
            img_u8,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            bs,
            cfg.thresh_c,
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cnt.shape[0] < 4:
                continue
            area_raw = float(cv2.contourArea(cnt))
            if area_raw < cfg.min_area or area_raw > max_area:
                continue
            peri = float(cv2.arcLength(cnt, True))
            approx = cv2.approxPolyDP(cnt, cfg.poly_eps_frac * peri, True)
            if approx.shape[0] != 4 or not cv2.isContourConvex(approx):
                continue
            quad = order_quad_corners_canonical(approx.reshape(4, 2))
            ok, area = _is_valid_quad_geometry(quad, cfg, max_area)
            if ok:
                raw_candidates.append((area, quad))

    # Sort descending by area so outer black border is preferred over inner black border during NMS
    raw_candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[np.ndarray] = []
    for _, quad in raw_candidates:
        if all(convex_quad_iou(quad, prev) < cfg.nms_iou_thresh for prev in kept):
            kept.append(quad)

    return kept


def match_quad_to_gt(
    proposed_quads: list[np.ndarray],
    gt_corners: np.ndarray,
    iou_thresh: float = 0.70,
) -> tuple[int, float]:
    """Find the proposed quad with highest IoU against ground-truth corners.

    Returns:
        (best_idx, best_iou), where best_idx is -1 if no candidate reaches `iou_thresh`.
    """
    best_idx = -1
    best_iou = 0.0
    for idx, q in enumerate(proposed_quads):
        iou = convex_quad_iou(q, gt_corners)
        if iou > best_iou:
            best_iou = iou
            best_idx = idx
    if best_iou < iou_thresh:
        return -1, best_iou
    return best_idx, best_iou