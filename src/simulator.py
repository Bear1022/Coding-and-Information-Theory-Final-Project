from __future__ import annotations

import numpy as np

from src.codebook import Tag36h11Codebook


def snr_cell_db_to_sigma(snr_cell_db: float, black_val: float = 50.0, white_val: float = 210.0) -> float:
    """Convert cell-level contrast-to-noise ratio SNR_cell (dB) to Gaussian noise std sigma.

    Definition:
        SNR_cell = 10 * log10( (mu_1 - mu_0)^2 / (4 * sigma^2) )
        => sigma = (mu_1 - mu_0) / (2 * 10^(SNR_cell / 20))
    """
    contrast = white_val - black_val
    if contrast <= 0:
        raise ValueError(f"white_val ({white_val}) must be greater than black_val ({black_val})")
    return float(contrast / (2.0 * (10.0 ** (snr_cell_db / 20.0))))


def render_tag_image(
    cb: Tag36h11Codebook,
    tag_id: int,
    rot: int = 0,
    black_val: float = 50.0,
    white_val: float = 210.0,
    cell_px: int = 16,
    pad_cells: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a clean float64 tag36h11 grayscale image and exact 8x8 black-border outer corners.

    Uses Coordinate System A (10x10 canvas with optional outer white quiet-zone padding):
        - canvas[0, :] / canvas[9, :] / canvas[:, 0] / canvas[:, 9] = white_val
        - canvas[1:9, 1:9] border = black_val
        - data cells at canvas[bit_y[i] + 1, bit_x[i] + 1]

    Returns:
        img: float64 2D grayscale image of shape ((10 + 2*pad_cells)*cell_px, (10 + 2*pad_cells)*cell_px)
        quad_corners: float64 array of shape (4, 2) in image (x=col, y=row) coordinates,
                      ordered clockwise matching canonical [0, 8]^2 corners:
                      [(0,0), (8,0), (8,8), (0,8)].
    """
    if cell_px < 1:
        raise ValueError(f"cell_px must be >= 1, got {cell_px}")
    if pad_cells < 0:
        raise ValueError(f"pad_cells must be >= 0, got {pad_cells}")

    hyp_idx = cb.get_hypothesis_index(tag_id, rot)
    bits_36 = cb.hyp_bits[hyp_idx]
    canvas10 = cb.bits_to_canvas10x10(bits_36, black_val=black_val, white_val=white_val)

    if pad_cells > 0:
        padded = np.pad(canvas10, pad_width=pad_cells, mode="constant", constant_values=white_val)
    else:
        padded = canvas10

    img = np.repeat(np.repeat(padded, cell_px, axis=0), cell_px, axis=1).astype(np.float64)

    # Pixel center convention: integer pixel k covers [k - 0.5, k + 0.5).
    # Black border spans grid indices [pad_cells + 1, pad_cells + 9) in the padded grid.
    c0 = (pad_cells + 1) * cell_px - 0.5
    c1 = (pad_cells + 9) * cell_px - 0.5
    quad_corners = np.array(
        [
            [c0, c0],  # canonical (0, 0) - top-left of 8x8 black border
            [c1, c0],  # canonical (8, 0) - top-right
            [c1, c1],  # canonical (8, 8) - bottom-right
            [c0, c1],  # canonical (0, 8) - bottom-left
        ],
        dtype=np.float64,
    )
    return img, quad_corners