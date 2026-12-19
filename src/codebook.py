from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np


MASK36 = (1 << 36) - 1


def rotate90(code: int, nbits: int = 36) -> int:
    """Official AprilTag 90-degree rotation for tag36h11 (36-bit circular left shift by 9 bits).

    Matches upstream apriltag.c rotate90(w, 36):
        R_90(w) = ((w << 9) | (w >> 27)) & (2^36 - 1)
    """
    if nbits != 36:
        raise ValueError(f"rotate90 is implemented specifically for nbits=36, got {nbits}")
    if code < 0 or (code >> nbits) != 0:
        raise ValueError(f"code out of 36-bit unsigned range: {hex(code)}")
    return ((code << 9) | (code >> 27)) & MASK36


def unpack_code_bits(code: int, nbits: int = 36) -> np.ndarray:
    """Unpack a uint64 codeword into an ordered length-nbits array matching official bit_index order.

    In upstream apriltag.c, bits are read for i = 0 .. nbits-1 with:
        rcode = (rcode << 1) | bit_i
    Therefore bit_index=0 is bit (nbits - 1) [MSB], and bit_index=(nbits - 1) is bit 0 [LSB].
    Polarity: 1 = white, 0 = black.
    """
    if code < 0 or (code >> nbits) != 0:
        raise ValueError(f"code out of {nbits}-bit unsigned range: {hex(code)}")
    shifts = np.arange(nbits - 1, -1, -1, dtype=np.uint64)
    return ((np.uint64(code) >> shifts) & np.uint64(1)).astype(np.uint8)


def pack_code_bits(bits: np.ndarray) -> int:
    """Pack an ordered 0/1 array (bit_index = 0 .. nbits-1) back into a Python int via (rcode << 1) | bit."""
    bits_arr = np.asarray(bits, dtype=np.uint8)
    if bits_arr.ndim != 1:
        raise ValueError(f"Expected 1D bit array, got shape {bits_arr.shape}")
    rcode = 0
    for b in bits_arr:
        if b not in (0, 1):
            raise ValueError(f"Bit values must be 0 or 1, got {b}")
        rcode = (rcode << 1) | int(b)
    return rcode


def _parse_int_field(text: str, field_name: str) -> int:
    match = re.search(rf"->{field_name}\s*=\s*(\d+)\s*;", text)
    if not match:
        raise ValueError(f"Could not find field '->{field_name}' in tag36h11.c")
    return int(match.group(1))


def _parse_bit_coord_array(text: str, array_name: str, nbits: int) -> np.ndarray:
    """Parse tf->bit_x[i] = val; (or array initializer fallback) into an int32 array of length nbits."""
    # Primary format in upstream AprilRobotics/apriltag tag36h11.c
    assigns = re.findall(rf"->{array_name}\s*\[\s*(\d+)\s*\]\s*=\s*(-?\d+)\s*;", text)
    if assigns:
        coord_map: dict[int, int] = {}
        for idx_str, val_str in assigns:
            idx = int(idx_str)
            if idx in coord_map:
                raise ValueError(f"Duplicate assignment for {array_name}[{idx}]")
            coord_map[idx] = int(val_str)
        missing = [i for i in range(nbits) if i not in coord_map]
        if missing or len(coord_map) != nbits:
            raise ValueError(
                f"Incomplete {array_name} assignments: got {len(coord_map)}, missing={missing[:5]}"
            )
        return np.array([coord_map[i] for i in range(nbits)], dtype=np.int32)

    # Fallback format: static ... bit_x[36] = { ... };
    block_match = re.search(rf"{array_name}\s*\[\s*\d*\s*\]\s*=\s*\{{(.*?)\}};", text, re.S)
    if block_match:
        vals = [int(v) for v in re.findall(r"-?\d+", block_match.group(1))]
        if len(vals) != nbits:
            raise ValueError(f"Expected {nbits} values for {array_name}, got {len(vals)}")
        return np.array(vals, dtype=np.int32)

    raise ValueError(f"Could not parse coordinate array '{array_name}' from tag36h11.c")


def _parse_codedata(text: str, ncodes: int) -> np.ndarray:
    block_match = re.search(r"codedata\s*\[\s*\d*\s*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not block_match:
        raise ValueError("Could not find 'codedata' array in tag36h11.c")
    hex_tokens = re.findall(r"0x([0-9a-fA-F]+)", block_match.group(1))
    if len(hex_tokens) != ncodes:
        raise ValueError(f"Expected {ncodes} hex codewords in codedata, parsed {len(hex_tokens)}")
    return np.array([int(tok, 16) for tok in hex_tokens], dtype=np.uint64)


@dataclass(frozen=True)
class Tag36h11Codebook:
    """Parsed official tag36h11 codebook with all 4-way rotated hypotheses h = (ID, rot).

    All decoding operations MUST index bits using official bit_index = 0..35 (matching bit_x, bit_y),
    NOT a Row-major flattening of the 6x6 spatial grid.
    """

    source_path: Path
    ncodes: int
    nbits: int
    width_at_border: int
    total_width: int
    declared_h: int

    # Base codewords (rot = 0), shape (587,)
    base_codes_u64: np.ndarray
    # Official bit coordinates in 8x8 border-relative grid (values in 1..6), shape (36,)
    bit_x: np.ndarray
    bit_y: np.ndarray

    # Expanded full hypotheses h = (ID, rot), length 4 * 587 = 2348
    hyp_codes_u64: np.ndarray   # shape (2348,), uint64
    hyp_bits: np.ndarray        # shape (2348, 36), uint8 in {0, 1}, 1=white, 0=black
    hyp_bipolar: np.ndarray     # shape (2348, 36), float32 in {-1.0, +1.0}, +1=white, -1=black
    hyp_id: np.ndarray          # shape (2348,), int32 in 0..586
    hyp_rot: np.ndarray         # shape (2348,), int32 in 0..3

    @classmethod
    def from_c_source(cls, c_path: str | Path) -> Tag36h11Codebook:
        path = Path(c_path)
        if not path.is_file():
            raise FileNotFoundError(f"Upstream codebook file not found: {path}")

        text = path.read_text(encoding="utf-8")

        ncodes = _parse_int_field(text, "ncodes")
        nbits = _parse_int_field(text, "nbits")
        width_at_border = _parse_int_field(text, "width_at_border")
        total_width = _parse_int_field(text, "total_width")
        declared_h = _parse_int_field(text, "h")

        base_codes_u64 = _parse_codedata(text, ncodes=ncodes)
        bit_x = _parse_bit_coord_array(text, "bit_x", nbits=nbits)
        bit_y = _parse_bit_coord_array(text, "bit_y", nbits=nbits)

        # Expand all 4 rotations: rot = 0, 1, 2, 3
        n_hyp = ncodes * 4
        hyp_codes_u64 = np.empty(n_hyp, dtype=np.uint64)
        hyp_bits = np.empty((n_hyp, nbits), dtype=np.uint8)
        hyp_id = np.empty(n_hyp, dtype=np.int32)
        hyp_rot = np.empty(n_hyp, dtype=np.int32)

        idx = 0
        for tag_id in range(ncodes):
            w = int(base_codes_u64[tag_id])
            for rot in range(4):
                hyp_codes_u64[idx] = np.uint64(w)
                hyp_bits[idx] = unpack_code_bits(w, nbits=nbits)
                hyp_id[idx] = tag_id
                hyp_rot[idx] = rot
                idx += 1
                w = rotate90(w, nbits=nbits)

        hyp_bipolar = (2.0 * hyp_bits.astype(np.float32) - 1.0)

        return cls(
            source_path=path,
            ncodes=ncodes,
            nbits=nbits,
            width_at_border=width_at_border,
            total_width=total_width,
            declared_h=declared_h,
            base_codes_u64=base_codes_u64,
            bit_x=bit_x,
            bit_y=bit_y,
            hyp_codes_u64=hyp_codes_u64,
            hyp_bits=hyp_bits,
            hyp_bipolar=hyp_bipolar,
            hyp_id=hyp_id,
            hyp_rot=hyp_rot,
        )

    def get_hypothesis_index(self, tag_id: int, rot: int) -> int:
        if not (0 <= tag_id < self.ncodes):
            raise ValueError(f"tag_id must be in [0, {self.ncodes - 1}], got {tag_id}")
        if rot not in (0, 1, 2, 3):
            raise ValueError(f"rot must be in {{0, 1, 2, 3}}, got {rot}")
        return tag_id * 4 + rot

    def values_to_grid6x6(self, values_36: np.ndarray) -> np.ndarray:
        """Scatter a length-36 array (ordered by official bit_index) into a 6x6 spatial grid for display.

        Uses Coordinate System A (6x6 subarray): data[bit_y[i] - 1, bit_x[i] - 1] = values_36[i].
        """
        arr = np.asarray(values_36)
        if arr.shape != (self.nbits,):
            raise ValueError(f"Expected shape ({self.nbits},), got {arr.shape}")
        grid = np.empty((6, 6), dtype=arr.dtype)
        grid[self.bit_y - 1, self.bit_x - 1] = arr
        return grid

    def bits_to_canvas10x10(
        self,
        bits_36: np.ndarray,
        black_val: float = 0.0,
        white_val: float = 1.0,
    ) -> np.ndarray:
        """Scatter 36 binary bits (1=white, 0=black) into the full 10x10 tag canvas (float64).

        Coordinate System A (10x10 canvas, NumPy indices 0..9):
            - Outer white border: rows/cols 0 and 9
            - Inner black border: rows/cols 1 and 8
            - Data cells (6x6):   canvas[bit_y[i] + 1, bit_x[i] + 1] (indices 2..7)
        """
        arr = np.asarray(bits_36, dtype=np.uint8)
        if arr.shape != (self.nbits,):
            raise ValueError(f"Expected shape ({self.nbits},), got {arr.shape}")
        canvas = np.full((10, 10), white_val, dtype=np.float64)
        canvas[1:9, 1:9] = black_val
        cell_vals = np.where(arr == 1, white_val, black_val)
        canvas[self.bit_y + 1, self.bit_x + 1] = cell_vals
        return canvas

    def compute_distance_stats(self) -> dict[str, int]:
        """Directly compute exact pairwise Hamming distance statistics across all 2,348 hypotheses."""
        # For bipolar a, b in {-1, +1}^n: a . b = n - 2 * d_H  =>  d_H = (n - a . b) / 2
        dots = self.hyp_bipolar @ self.hyp_bipolar.T
        dist_mat = np.rint((self.nbits - dots) / 2.0).astype(np.int32)

        n_hyp = dist_mat.shape[0]
        if not np.all(np.diag(dist_mat) == 0):
            raise RuntimeError("Self-distance diagonal is not zero!")

        # 1. Global minimum distance across all 2,348 distinct (ID, rot) hypotheses
        dist_offdiag = dist_mat.copy()
        np.fill_diagonal(dist_offdiag, self.nbits + 1)
        d_rot_min = int(dist_offdiag.min())

        # 2. Minimum distance among the 587 base codewords (rot = 0)
        base_idx = np.arange(0, n_hyp, 4)
        base_mat = dist_offdiag[np.ix_(base_idx, base_idx)]
        d_base_min = int(base_mat.min())

        # 3. Minimum self-rotation distance (same ID, different rotations)
        self_rot_mins = []
        for tag_id in range(self.ncodes):
            s = tag_id * 4
            block = dist_offdiag[s : s + 4, s : s + 4]
            self_rot_mins.append(int(block.min()))
        d_self_rot_min = min(self_rot_mins)

        return {
            "n_base_unique": int(np.unique(self.base_codes_u64).size),
            "n_hyp_unique": int(np.unique(self.hyp_codes_u64).size),
            "d_rot_min": d_rot_min,
            "d_base_min": d_base_min,
            "d_self_rot_min": d_self_rot_min,
        }