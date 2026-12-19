from __future__ import annotations

import numpy as np


def compute_homography_from_quad(
    quad_corners: np.ndarray,
    width_at_border: float = 8.0,
) -> np.ndarray:
    """Compute exact float64 homography H mapping canonical [0, width_at_border]^2 -> image (x, y)."""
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
    """Bilinearly sample a 2D grayscale image (converted to float64) at continuous (x=col, y=row)."""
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
    """Sample the 36 data cell centers in official bit_index = 0..35 order (Coordinate System B)."""
    H = compute_homography_from_quad(quad_corners, width_at_border=width_at_border)
    canon_x = np.asarray(bit_x, dtype=np.float64) + 0.5
    canon_y = np.asarray(bit_y, dtype=np.float64) + 0.5
    img_x, img_y = project_canonical_points(H, canon_x, canon_y)
    return bilinear_sample(img, img_x, img_y)


def get_border_canonical_coords(width_at_border: int = 8) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return canonical (x, y) centers for inner black border (28 cells) and outer white border (36 cells).

    Coordinate System B ([0, 8]^2 is 8x8 black-border outer edge):
        - Inner black border: x or y in {0.5, 7.5} within [0.5, 7.5]^2 (28 cells)
        - Outer white border: x or y in {-0.5, 8.5} within [-0.5, 8.5]^2 (36 cells)
    """
    w = int(width_at_border)
    # Inner black border (28 cells for w=8)
    b0_pts: list[tuple[float, float]] = []
    for k in range(w):
        b0_pts.append((k + 0.5, 0.5))
        b0_pts.append((k + 0.5, w - 0.5))
    for k in range(1, w - 1):
        b0_pts.append((0.5, k + 0.5))
        b0_pts.append((w - 0.5, k + 0.5))

    # Outer white border (36 cells for w=8)
    b1_pts: list[tuple[float, float]] = []
    for k in range(-1, w + 1):
        b1_pts.append((k + 0.5, -0.5))
        b1_pts.append((k + 0.5, w + 0.5))
    for k in range(0, w):
        b1_pts.append((-0.5, k + 0.5))
        b1_pts.append((w + 0.5, k + 0.5))

    b0_arr = np.array(b0_pts, dtype=np.float64)
    b1_arr = np.array(b1_pts, dtype=np.float64)
    return (b0_arr[:, 0], b0_arr[:, 1]), (b1_arr[:, 0], b1_arr[:, 1])


def sample_border_pixels(
    img: np.ndarray,
    quad_corners: np.ndarray,
    width_at_border: int = 8,
) -> dict[str, np.ndarray]:
    """Sample inner black border (28 centers) and outer white border (36 centers) in canonical coords."""
    H = compute_homography_from_quad(quad_corners, width_at_border=float(width_at_border))
    (bx0, by0), (bx1, by1) = get_border_canonical_coords(width_at_border=width_at_border)

    ix0, iy0 = project_canonical_points(H, bx0, by0)
    vals0, valid0 = bilinear_sample(img, ix0, iy0)

    ix1, iy1 = project_canonical_points(H, bx1, by1)
    vals1, valid1 = bilinear_sample(img, ix1, iy1)

    return {
        "b0_x": bx0,
        "b0_y": by0,
        "b0_vals": vals0,
        "b0_valid": valid0,
        "b1_x": bx1,
        "b1_y": by1,
        "b1_vals": vals1,
        "b1_valid": valid1,
    }


def sample_data_cells_subpixel(
    img: np.ndarray,
    quad_corners: np.ndarray,
    bit_x: np.ndarray,
    bit_y: np.ndarray,
    width_at_border: float = 8.0,
    margin: float = 0.2,
    grid_n: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a grid_n x grid_n central sub-pixel patch inside each of the 36 data cells.

    Avoids the outer `margin` fraction on each side of a unit cell (default 0.2 -> central [0.2, 0.8]^2)
    to reduce cell-boundary color bleeding.

    Returns:
        cell_mean: shape (36,) float64 mean intensity per cell.
        cell_var:  shape (36,) float64 sample variance (ddof=1) per cell.
        valid:     shape (36,) bool True iff all grid_n^2 sub-samples in the cell are in bounds.
    """
    if not (0.0 <= margin < 0.5):
        raise ValueError(f"margin must be in [0, 0.5), got {margin}")
    if grid_n < 2:
        raise ValueError(f"grid_n must be >= 2 for variance estimation, got {grid_n}")

    H = compute_homography_from_quad(quad_corners, width_at_border=width_at_border)
    offsets = np.linspace(margin - 0.5, 0.5 - margin, grid_n, dtype=np.float64)
    ox, oy = np.meshgrid(offsets, offsets)
    ox_flat = ox.ravel()  # shape (K,)
    oy_flat = oy.ravel()

    cx = (np.asarray(bit_x, dtype=np.float64) + 0.5)[:, None] + ox_flat[None, :]  # (36, K)
    cy = (np.asarray(bit_y, dtype=np.float64) + 0.5)[:, None] + oy_flat[None, :]  # (36, K)

    img_x, img_y = project_canonical_points(H, cx.ravel(), cy.ravel())
    vals_flat, valid_flat = bilinear_sample(img, img_x, img_y)

    vals = vals_flat.reshape(len(bit_x), -1)
    valid_sub = valid_flat.reshape(len(bit_x), -1)
    valid = np.all(valid_sub, axis=1)

    cell_mean = np.full(len(bit_x), np.nan, dtype=np.float64)
    cell_var = np.full(len(bit_x), np.nan, dtype=np.float64)
    if np.any(valid):
        cell_mean[valid] = np.mean(vals[valid], axis=1)
        cell_var[valid] = np.var(vals[valid], axis=1, ddof=1)

    return cell_mean, cell_var, valid