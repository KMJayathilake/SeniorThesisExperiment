from __future__ import annotations

import pytest

from oracle.encoding import decode_codeword, decode_vector, encode_coefficient, encode_vector, is_valid_codeword


def test_encode_decode_round_trip_full_domain() -> None:
    coeffs = [-3, -2, -1, 0, 1, 2, 3]
    encoded = encode_vector(coeffs)
    decoded = decode_vector(encoded)
    assert decoded == coeffs


def test_invalid_codeword_111_rejected() -> None:
    assert not is_valid_codeword((1, 1, 1))
    with pytest.raises(ValueError, match="invalid codeword"):
        decode_codeword((1, 1, 1))


def test_out_of_range_coefficient_rejected() -> None:
    with pytest.raises(ValueError, match="coefficient must be in"):
        encode_coefficient(4)


def test_non_binary_codeword_rejected() -> None:
    with pytest.raises(ValueError, match="0/1"):
        decode_codeword((0, 2, 1))

