from pathlib import Path
import numpy as np
import pytest

from src.codebook import (
    Tag36h11Codebook,
    pack_code_bits,
    rotate90,
    unpack_code_bits,
)


UPSTREAM_TAG36H11_PATH = Path("data/upstream/tag36h11.c")


@pytest.fixture(scope="module")
def cb() -> Tag36h11Codebook:
    assert UPSTREAM_TAG36H11_PATH.is_file(), (
        f"找不到 {UPSTREAM_TAG36H11_PATH}，請先完成 Stage 0 下載官方 tag36h11.c！"
    )
    return Tag36h11Codebook.from_c_source(UPSTREAM_TAG36H11_PATH)


def test_metadata_and_codeword_uniqueness(cb: Tag36h11Codebook) -> None:
    assert cb.ncodes == 587
    assert cb.nbits == 36
    assert cb.width_at_border == 8
    assert cb.total_width == 10
    assert cb.declared_h == 11

    # 全部碼字皆只使用最低 36 bits，且 587 個完全唯一
    assert np.all((cb.base_codes_u64 >> np.uint64(36)) == 0)
    assert np.unique(cb.base_codes_u64).size == 587


def test_bit_coordinates_cover_6x6_without_duplicates(cb: Tag36h11Codebook) -> None:
    assert cb.bit_x.shape == (36,)
    assert cb.bit_y.shape == (36,)
    assert int(cb.bit_x.min()) == 1 and int(cb.bit_x.max()) == 6
    assert int(cb.bit_y.min()) == 1 and int(cb.bit_y.max()) == 6

    coords = set(zip(cb.bit_x.tolist(), cb.bit_y.tolist()))
    expected_coords = {(x, y) for x in range(1, 7) for y in range(1, 7)}
    assert len(coords) == 36
    assert coords == expected_coords

    # 順便驗證官方 bit_x/bit_y 的四組 9-bit 旋轉三角形結構確實不是普通 Row-major
    row_major_x = [x for _ in range(1, 7) for x in range(1, 7)]
    assert cb.bit_x.tolist() != row_major_x


def test_pack_unpack_roundtrip_all_base_codes(cb: Tag36h11Codebook) -> None:
    for w_u64 in cb.base_codes_u64:
        w = int(w_u64)
        bits = unpack_code_bits(w, nbits=36)
        assert bits.shape == (36,)
        assert pack_code_bits(bits) == w


def test_rotate90_4x_identity_and_2d_grid_consistency(cb: Tag36h11Codebook) -> None:
    # 檢查每組碼字轉 4 次回原值，且 9-bit 循環左移與 6x6 實體圖案逆時針轉 90 度 (np.rot90 k=1) 100% 吻合
    for tag_id in range(cb.ncodes):
        w0 = int(cb.base_codes_u64[tag_id])
        w1 = rotate90(w0, 36)
        w2 = rotate90(w1, 36)
        w3 = rotate90(w2, 36)
        w4 = rotate90(w3, 36)
        assert w4 == w0

        g0 = cb.values_to_grid6x6(unpack_code_bits(w0, 36))
        g1 = cb.values_to_grid6x6(unpack_code_bits(w1, 36))
        g2 = cb.values_to_grid6x6(unpack_code_bits(w2, 36))
        g3 = cb.values_to_grid6x6(unpack_code_bits(w3, 36))

        assert np.array_equal(g1, np.rot90(g0, k=1))
        assert np.array_equal(g2, np.rot90(g0, k=2))
        assert np.array_equal(g3, np.rot90(g0, k=3))


def test_canvas10x10_border_and_offset(cb: Tag36h11Codebook) -> None:
    # 驗證 Coordinate System A：0,9 為白邊、1,8 為黑框、2..7 為資料區且與 6x6 子陣列完全吻合
    bits0 = cb.hyp_bits[0]
    canvas = cb.bits_to_canvas10x10(bits0, black_val=50.0, white_val=210.0)
    assert canvas.shape == (10, 10)
    assert canvas.dtype == np.float64

    # 外圍白邊 (row/col 0 & 9)
    assert np.all(canvas[0, :] == 210.0) and np.all(canvas[9, :] == 210.0)
    assert np.all(canvas[:, 0] == 210.0) and np.all(canvas[:, 9] == 210.0)

    # 內圈黑框 (row/col 1 & 8, 範圍 1..8)
    assert np.all(canvas[1, 1:9] == 50.0) and np.all(canvas[8, 1:9] == 50.0)
    assert np.all(canvas[1:9, 1] == 50.0) and np.all(canvas[1:9, 8] == 50.0)

    # 中央 6x6 (indices 2..7) 必須與 values_to_grid6x6 一致
    expected_inner = np.where(cb.values_to_grid6x6(bits0) == 1, 210.0, 50.0)
    assert np.array_equal(canvas[2:8, 2:8], expected_inner)


def test_2348_hypotheses_uniqueness_and_exact_min_distance(cb: Tag36h11Codebook) -> None:
    stats = cb.compute_distance_stats()
    print("\n[Codebook Distance Verification Stats]", stats)

    assert cb.hyp_codes_u64.shape == (2348,)
    assert stats["n_base_unique"] == 587
    assert stats["n_hyp_unique"] == 2348
    assert stats["d_rot_min"] == 11
    assert stats["d_base_min"] >= 11
    assert stats["d_self_rot_min"] >= 11