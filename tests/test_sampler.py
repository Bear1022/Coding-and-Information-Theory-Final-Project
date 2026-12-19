from pathlib import Path
import cv2
import numpy as np
import pytest
from pupil_apriltags import Detector

from src.codebook import Tag36h11Codebook, pack_code_bits
from src.sampler import sample_data_bits
from src.simulator import render_tag_image


UPSTREAM_TAG36H11_PATH = Path("data/upstream/tag36h11.c")


@pytest.fixture(scope="module")
def cb() -> Tag36h11Codebook:
    return Tag36h11Codebook.from_c_source(UPSTREAM_TAG36H11_PATH)


def infer_rot_from_pupil_corners(corners: np.ndarray) -> int:
    """Derive 90-deg CCW rotation index (0, 1, 2, 3) from pupil-apriltags detection.corners.

    pupil-apriltags Detection does NOT expose a `.rotation` attribute.
    For an upright tag (rot=0), the edge vector v = corners[1] - corners[0] points right (+x).
    Rotating the tag 90 deg CCW (rot=1) rotates v to point up (-y in image coords), etc.
    """
    v = corners[1] - corners[0]
    vx, vy = float(v[0]), float(v[1])
    # Convert image (x right, y down) to standard math CCW angle (x right, -y up)
    angle_deg = float(np.degrees(np.arctan2(-vy, vx)) % 360.0)
    return int(np.rint(angle_deg / 90.0)) % 4


def test_zero_noise_all_2348_hypotheses_exact_sampling(cb: Tag36h11Codebook) -> None:
    """Verify Coordinate System A (10x10 renderer) <-> Coordinate System B (8x8 sampler) across ALL 2,348 hypotheses."""
    black_val, white_val = 50.0, 210.0
    tau = 0.5 * (black_val + white_val)

    for tag_id in range(cb.ncodes):
        for rot in range(4):
            img, corners = render_tag_image(
                cb, tag_id, rot=rot, black_val=black_val, white_val=white_val, cell_px=4, pad_cells=0
            )
            y, valid = sample_data_bits(img, corners, cb.bit_x, cb.bit_y, width_at_border=8.0)
            assert np.all(valid)

            hyp_idx = cb.get_hypothesis_index(tag_id, rot)
            expected_bits = cb.hyp_bits[hyp_idx]
            expected_mu = np.where(expected_bits == 1, white_val, black_val)

            # 1. Exact grayscale value match (zero half-pixel drift)
            assert np.allclose(y, expected_mu, atol=1e-9)
            # 2. Signed observation polarity match
            signed_obs = np.where(y - tau > 0, 1, -1)
            assert np.array_equal(signed_obs, cb.hyp_bipolar[hyp_idx].astype(int))
            # 3. Official bit-packing recovery
            assert pack_code_bits((y >= tau).astype(np.uint8)) == int(cb.hyp_codes_u64[hyp_idx])


def test_cell_px_1_boundary_alignment(cb: Tag36h11Codebook) -> None:
    """Even at extreme resolution cell_px=1 (1 pixel per cell), renderer & sampler must align with zero offset."""
    black_val, white_val = 40.0, 220.0
    for rot in range(4):
        img, corners = render_tag_image(
            cb, tag_id=7, rot=rot, black_val=black_val, white_val=white_val, cell_px=1, pad_cells=1
        )
        y, valid = sample_data_bits(img, corners, cb.bit_x, cb.bit_y)
        assert np.all(valid)
        hyp_idx = cb.get_hypothesis_index(7, rot)
        expected_mu = np.where(cb.hyp_bits[hyp_idx] == 1, white_val, black_val)
        assert np.allclose(y, expected_mu, atol=1e-9)


def test_perspective_warped_tag_sampling(cb: Tag36h11Codebook) -> None:
    """Verify homography sampling handles tilted/rotated perspective-warped quads accurately."""
    black_val, white_val = 40.0, 220.0
    tau = 0.5 * (black_val + white_val)

    img, src_corners = render_tag_image(
        cb, tag_id=42, rot=1, black_val=black_val, white_val=white_val, cell_px=20, pad_cells=2
    )
    # Warp the 4 corners onto a tilted trapezoid in a 320x320 canvas
    dst_corners = np.array(
        [
            [65.0, 45.0],
            [245.0, 70.0],
            [260.0, 255.0],
            [50.0, 230.0],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_corners.astype(np.float32), dst_corners)
    warped = cv2.warpPerspective(
        img, M, (320, 320), flags=cv2.INTER_LINEAR, borderValue=white_val
    )

    y, valid = sample_data_bits(warped, dst_corners.astype(np.float64), cb.bit_x, cb.bit_y)
    assert np.all(valid)

    hyp_idx = cb.get_hypothesis_index(42, 1)
    expected_bits = cb.hyp_bits[hyp_idx]
    assert np.array_equal((y >= tau).astype(np.uint8), expected_bits)
    assert np.all(np.abs(y - tau) > 70.0)  # Deep inside cell centers, no boundary bleed


def test_official_pupil_apriltags_id_orientation_and_signed_obs(cb: Tag36h11Codebook) -> None:
    """Cross-verify rendered tags + sampler against installed pupil-apriltags across 50 IDs x 4 rotations."""
    detector = Detector(families="tag36h11", nthreads=1, quad_decimate=1.0, decode_sharpening=0.25)

    # 50 representative IDs covering boundaries and evenly spaced codes across 0..586
    test_ids = sorted(set([0, 1, 2, 7, 42, 100, 250, 400, 585, 586] + np.linspace(0, 586, 40, dtype=int).tolist()))
    black_val, white_val = 30.0, 230.0
    tau = 0.5 * (black_val + white_val)

    printed_sample = False
    for tag_id in test_ids:
        for rot in range(4):
            img, corners = render_tag_image(
                cb, tag_id, rot=rot, black_val=black_val, white_val=white_val, cell_px=16, pad_cells=2
            )
            img_u8 = np.rint(img).astype(np.uint8)
            dets = detector.detect(img_u8)

            assert len(dets) == 1, f"Expected 1 detection for ID={tag_id}, rot={rot}, got {len(dets)}"
            det = dets[0]
            assert det.tag_id == tag_id
            assert det.hamming == 0

            det_rot = infer_rot_from_pupil_corners(det.corners)
            if not printed_sample and tag_id == 0:
                print(
                    f"\n[pupil-apriltags check] ID=0, gt_rot={rot}, inferred_rot={det_rot}, "
                    f"corners[0]={det.corners[0].round(1)}, corners[1]={det.corners[1].round(1)}"
                )
                if rot == 3:
                    printed_sample = True

            assert det_rot == rot, (
                f"Rotation mismatch for ID={tag_id}: expected rot={rot}, inferred {det_rot} "
                f"from corners={det.corners}"
            )

            # Verify our sampler's signed observation matches the exact same (tag_id, rot) hypothesis
            y, valid = sample_data_bits(img, corners, cb.bit_x, cb.bit_y)
            assert np.all(valid)
            hyp_idx = cb.get_hypothesis_index(tag_id, rot)
            signed_obs = np.where(y - tau > 0, 1, -1)
            assert np.array_equal(signed_obs, cb.hyp_bipolar[hyp_idx].astype(int))