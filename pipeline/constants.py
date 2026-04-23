"""Canonical constants shared by all milestones."""

from __future__ import annotations

# ML-KEM-512 dimensions.
K = 2
N = 256
COEFF_COUNT = K * N  # 512 coefficients total.

# Fixed attack encoding uses 3 bits per coefficient.
BITS_PER_COEFF = 3
BIT_COUNT = COEFF_COUNT * BITS_PER_COEFF  # 1536 encoded bits.

# Valid coefficient domain before reduction mod q.
COEFF_MIN = -3
COEFF_MAX = 3
VALID_COEFFICIENTS = tuple(range(COEFF_MIN, COEFF_MAX + 1))

# Fixed non-negotiable offset-binary map.
OFFSET_BINARY_ENCODING: dict[int, str] = {
    -3: "000",
    -2: "001",
    -1: "010",
    0: "011",
    1: "100",
    2: "101",
    3: "110",
}

# The codeword "111" is invalid in this encoding.
INVALID_CODEWORD = "111"

