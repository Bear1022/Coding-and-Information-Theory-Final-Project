from __future__ import annotations

import numpy as np


def compute_homography_from_quad(
    quad_corners: np.ndarray,
    width_at_border: float = 8.0,
) -> np.ndarray:
    """Compute exact float64 homography H mapping canonical [0, width_at_border]^2 -> image (x, y).

    Args:
        quad_corners: shape (4, 2) image (x=col, y=row) corners ordered clockwise corresponding to
                      canonical [(0, 0), (W, 0), (W, W), (0, W)].
        width_at_border: 8.0 for tag36h11.

    Returns:
        H: shape (3, 3) float64 homography matrix with H[2, 2] == 1.0.
    """
    dst = np.asarray(quad_corners, dtype=np.float64)
    if dst.shape != (4, 2):
        raise ValueError(f"Expected quad_corners shape (4, 2), got {dst.shape}")

    w = float(width_at_border)
    src = np.array(
        [
            [0.0, 0.0],
            [w, 0.0],
            [w, w],
            [0.0, w],
        ],
        dtype=np.float64,
    )

    # Solve exact 8x8 linear system with H[2, 2] = 1
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for k in range(4):
        u, v = src[k]
        x, y = dst[k]
        A[2 * k] = [u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v]
        b[2 * k] = x
        A[2 * k + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v]
        b[2 * k + 1] = y

    h = np.linalg.solve(A, b)
    H = np.array(
        [
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0],
        ],
        dtype=np.float64,
    )
    return H


def project_canonical_points(H: np.ndarray, canon_x: np.ndarray, canon_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project canonical (x, y) coordinates through 3x3 homography H to image (x=col, y=row)."""
    cx = np.asarray(canon_x, dtype=np.float64)
    cy = np.asarray(canon_y, dtype=np.float64)
    denom = H[2, 0] * cx + H[2, 1] * cy + H[2, 2]
    img_x = (H[0, 0] * cx + H[0, 1] * cy + H[0, 2]) / denom
    img_y = (H[1, 0] * cx + H[1, 1] * cy + H[1, 2]) / denom
    return img_x, img_y


def bilinear_sample(
    img: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample a 2D grayscale image (converted to float64) at continuous (x=col, y=row).

    Note the explicit convention:
        - xs = column index (horizontal, OpenCV x)
        - ys = row index (vertical, OpenCV y)
        - NumPy indexing is img[row, col] = img[y, x]

    Returns:
        values: float64 sampled intensities (np.nan where out of image bounds).
        valid:  boolean mask where 0 <= x <= W - 1 and 0 <= y <= H - 1.
    """
    img_f = np.asarray(img, dtype=np.float64)
    if img_f.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img_f.shape}")
    h, w = img_f.shape

    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)

    valid = (xs_arr >= 0.0) & (xs_arr <= (w - 1.0)) & (ys_arr >= 0.0) & (ys_arr <= (h - 1.0))
    values = np.full(xs_arr.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return values, valid

    xv = xs_arr[valid]
    yv = ys_arr[valid]

    x0 = np.floor(xv).astype(np.int64)
    y0 = np.floor(yv).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = xv - x0
    wy = yv - y0

    v00 = img_f[y0, x0]
    v10 = img_f[y0, x1]
    v01 = img_f[y1, x0]
    v11 = img_f[y1, x1]

    values[valid] = (
        (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10)
        + wy * ((1.0 - wx) * v01 + wx * v11)
    )
    return values, valid


def sample_data_bits(
    img: np.ndarray,
    quad_corners: np.ndarray,
    bit_x: np.ndarray,
    bit_y: np.ndarray,
    width_at_border: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the 36 data cells in official bit_index = 0..35 order using Coordinate System B.

    Coordinate System B (8x8 black-border outer edge is [0, 8]^2):
        cell center for bit_index i is (bit_x[i] + 0.5, bit_y[i] + 0.5), where bit_x, bit_y in 1..6.

    Returns:
        y:     float64 array of shape (36,) sampled grayscale intensities.
        valid: bool array of shape (36,) indicating in-bounds sampling.
    """
    H = compute_homography_from_quad(quad_corners, width_at_border=width_at_border)
    canon_x = np.asarray(bit_x, dtype=np.float64) + 0.5
    canon_y = np.asarray(bit_y, dtype=np.float64) + 0.5
    img_x, img_y = project_canonical_points(H, canon_x, canon_y)
    return bilinear_sample(img, img_x, img_y)