"""LLR initialization and channel reliability utilities for BP."""

from __future__ import annotations

import math

import numpy as np

from pipeline.constants import BIT_COUNT
from pipeline.indexing import bit_coordinate

# CBD3-induced bit marginals under fixed offset-binary encoding.
# bit_plane: 0 -> x0, 1 -> x1, 2 -> x2
_BIT_ONE_PROB = {
    0: 1.0 / 2.0,
    1: 9.0 / 16.0,
    2: 11.0 / 32.0,
}


def prior_bit_one_probability(bit_plane: int) -> float:
    """Return Pr[x=1] for the requested bit plane."""
    if bit_plane not in _BIT_ONE_PROB:
        raise ValueError(f"bit_plane must be in (0,1,2), got {bit_plane}")
    return _BIT_ONE_PROB[bit_plane]


def prior_llr_for_bit_plane(bit_plane: int) -> float:
    """Return prior LLR log(P[x=0]/P[x=1]) for one bit plane."""
    p = prior_bit_one_probability(bit_plane)
    return math.log((1.0 - p) / p)


def prior_llr_vector(bit_count: int = BIT_COUNT) -> np.ndarray:
    """Build per-bit prior LLR vector using canonical global indexing."""
    if bit_count != BIT_COUNT:
        raise ValueError(f"bit_count must be {BIT_COUNT}, got {bit_count}")
    llr = np.zeros(bit_count, dtype=np.float64)
    for j in range(bit_count):
        plane = bit_coordinate(j).bit_plane
        llr[j] = prior_llr_for_bit_plane(plane)
    return llr


def check_channel_reliability(error_rate: float) -> tuple[float, float]:
    """Return (Lch, rho) for BSC(error_rate), where rho = 1 - 2e."""
    if not (0.0 <= error_rate < 0.5):
        raise ValueError(f"error_rate must be in [0, 0.5), got {error_rate}")
    if error_rate == 0.0:
        return float("inf"), 1.0
    lch = math.log((1.0 - error_rate) / error_rate)
    rho = 1.0 - 2.0 * error_rate
    return lch, rho

