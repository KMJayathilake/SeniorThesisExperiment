"""Canonical bit indexing for the flattened secret representation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import BIT_COUNT, BITS_PER_COEFF, K, N


@dataclass(frozen=True)
class BitCoordinate:
    """Coordinate of one encoded secret bit.

    `bit_plane` uses {2, 1, 0} for (MSB, middle, LSB) of `bin3(v + 3)`.
    """

    poly_idx: int
    coeff_idx: int
    bit_plane: int


def flat_bit_index(poly_idx: int, coeff_idx: int, bit_plane: int) -> int:
    """Map (poly, coeff, plane) -> global bit index in [0, 1536)."""
    _validate_coordinate(poly_idx=poly_idx, coeff_idx=coeff_idx, bit_plane=bit_plane)
    intra = 2 - bit_plane
    return ((poly_idx * N) + coeff_idx) * BITS_PER_COEFF + intra


def bit_coordinate(flat_index: int) -> BitCoordinate:
    """Map global bit index in [0, 1536) back to (poly, coeff, plane)."""
    if not 0 <= flat_index < BIT_COUNT:
        raise ValueError(f"flat_index must be in [0, {BIT_COUNT}), got {flat_index}")

    coeff_global, intra = divmod(flat_index, BITS_PER_COEFF)
    poly_idx, coeff_idx = divmod(coeff_global, N)
    bit_plane = 2 - intra
    return BitCoordinate(poly_idx=poly_idx, coeff_idx=coeff_idx, bit_plane=bit_plane)


def _validate_coordinate(poly_idx: int, coeff_idx: int, bit_plane: int) -> None:
    if not 0 <= poly_idx < K:
        raise ValueError(f"poly_idx must be in [0, {K}), got {poly_idx}")
    if not 0 <= coeff_idx < N:
        raise ValueError(f"coeff_idx must be in [0, {N}), got {coeff_idx}")
    if bit_plane not in (0, 1, 2):
        raise ValueError(f"bit_plane must be one of (2, 1, 0), got {bit_plane}")


@dataclass(frozen=True)
class ResidualIndexing:
    """Mapping between residual indices u and global indices j_u."""

    global_indices: np.ndarray

    def validate(self) -> None:
        if self.global_indices.ndim != 1:
            raise ValueError(f"global_indices must be 1D, got {self.global_indices.shape}")
        if not np.issubdtype(self.global_indices.dtype, np.integer):
            raise ValueError(f"global_indices must be integer dtype, got {self.global_indices.dtype}")
        if self.global_indices.size and (
            self.global_indices.min() < 0 or self.global_indices.max() >= BIT_COUNT
        ):
            raise ValueError(f"global_indices must lie in [0, {BIT_COUNT})")
        if np.unique(self.global_indices).size != self.global_indices.size:
            raise ValueError("global_indices must be unique")

    def to_global(self, residual_index: int) -> int:
        self.validate()
        if not 0 <= residual_index < self.global_indices.size:
            raise ValueError(
                f"residual_index must be in [0, {self.global_indices.size}), got {residual_index}"
            )
        return int(self.global_indices[residual_index])

    def to_residual(self, global_index: int) -> int:
        self.validate()
        hits = np.where(self.global_indices == global_index)[0]
        if hits.size == 0:
            raise ValueError(f"global index {global_index} is not in residual set")
        return int(hits[0])

