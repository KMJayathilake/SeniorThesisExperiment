"""Fixed 3-bit encoding for ML-KEM-512 secret coefficients."""

from __future__ import annotations

from typing import Iterable

from pipeline.constants import INVALID_CODEWORD, OFFSET_BINARY_ENCODING, VALID_COEFFICIENTS

_DECODE_MAP: dict[tuple[int, int, int], int] = {
    tuple(int(b) for b in codeword): coeff for coeff, codeword in OFFSET_BINARY_ENCODING.items()
}


def encode_coefficient(value: int) -> tuple[int, int, int]:
    """Encode one coefficient in [-3, 3] to (b2, b1, b0)."""
    if value not in VALID_COEFFICIENTS:
        raise ValueError(f"coefficient must be in [-3, 3], got {value}")
    codeword = OFFSET_BINARY_ENCODING[value]
    return tuple(int(b) for b in codeword)  # type: ignore[return-value]


def decode_codeword(bits: tuple[int, int, int]) -> int:
    """Decode (b2, b1, b0) to coefficient value; rejects invalid 111."""
    _validate_bits(bits)
    if bits not in _DECODE_MAP:
        if bits == (1, 1, 1):
            raise ValueError(f"invalid codeword {INVALID_CODEWORD} is not decodable")
        raise ValueError(f"unsupported codeword: {bits}")
    return _DECODE_MAP[bits]


def is_valid_codeword(bits: tuple[int, int, int]) -> bool:
    """Return True iff codeword is one of the valid 7 symbols."""
    try:
        _validate_bits(bits)
    except ValueError:
        return False
    return bits in _DECODE_MAP


def encode_vector(coefficients: Iterable[int]) -> list[tuple[int, int, int]]:
    """Encode a coefficient iterable with the fixed mapping."""
    return [encode_coefficient(v) for v in coefficients]


def decode_vector(codewords: Iterable[tuple[int, int, int]]) -> list[int]:
    """Decode an iterable of codewords."""
    return [decode_codeword(bits) for bits in codewords]


def _validate_bits(bits: tuple[int, int, int]) -> None:
    if len(bits) != 3:
        raise ValueError(f"codeword must contain exactly 3 bits, got length {len(bits)}")
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError(f"codeword bits must be 0/1, got {bits}")

