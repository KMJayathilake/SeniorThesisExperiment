# Phase 1 Interface Contract (Locked)

This document freezes the canonical interfaces between front-end calibration, BP, residualization, and QUBO stages.

## Global dimensions

- `K = 2`
- `N = 256`
- coefficients: `K * N = 512`
- bits per coefficient: `3`
- global bit count: `1536`

Defined in `pipeline/constants.py`.

## Fixed encoding (non-negotiable)

Offset-binary mapping:

- `-3 -> 000`
- `-2 -> 001`
- `-1 -> 010`
- `0 -> 011`
- `1 -> 100`
- `2 -> 101`
- `3 -> 110`

`111` is invalid.

## Canonical bit indexing

Defined in `pipeline/indexing.py`.

- coordinate: `(poly_idx, coeff_idx, bit_plane)`
- ranges: `poly_idx in {0,1}`, `coeff_idx in [0,255]`, `bit_plane in {2,1,0}`
- flattening order per coefficient is `(b2, b1, b0)`:
  - `intra = 2 - bit_plane`
  - `flat = ((poly_idx * 256) + coeff_idx) * 3 + intra`

This gives a unique and reversible mapping for all 1536 bits.

Residual indexing is also frozen:

- residual set `J = {j_1, ..., j_r}` is stored as an ordered `residual_index_map`
- local residual variable `u` maps to global bit index `j_u`
- this mapping is represented by `ResidualIndexing`

QUBO indexing is frozen through `QUBOVariableDescriptor` entries:

- each QUBO index maps to a variable kind:
  - `residual_bit`
  - `chain_ancilla`
  - `product_ancilla`
  - `encoding_ancilla`
- and a local index within that kind

## Stage contracts

Defined in `pipeline/contracts.py`.

- `SparseParityRow`
  - one GF(2) row: `XOR_{j in support} x_j = rhs`
  - `support` is sorted, unique, and in `[0, 1536)`
- `SparseParitySystem`
  - tuple of sparse rows (canonical `M(i)` row supports)
  - tuple of canonical column supports `N(j)`
  - one derivation path: `N(j)` is derived from `M(i)` and consistency-validated
  - optional `estimated_bsc_error in [0, 0.5)`
- `ProblemInstance`
  - bundles `(H, y, e)` as `parity_system` + reproducibility metadata
- `BPResult`
  - `posterior_llr`: length-1536 float vector
  - `hard_bits` (`x_hat`): length-1536 binary vector
  - `fixed_indices` (`F`) and `residual_indices` (`J`) are disjoint and partition all indices
  - includes reduced system `(H', y')` via `reduced_system`
  - includes residual statistics (`r`, `m'`, average residual row weight, unsatisfied metrics)
- `ResidualSystem`
  - reduced sparse rows indexed over local residual variables
  - `residual_index_map`: local->global index map
  - singleton outcomes tracked in `unary_fixes`
- `ResidualQUBOInstance`
  - frozen interface from residual parity problem to QUBO variable space

## Sparse representation policy

Canonical storage:

- row supports `M(i)` and column supports `N(j)` are both stored
- `N(j)` is derived from `M(i)` via one utility function in `pipeline/sparse.py`
- validation checks `M(i)` and `N(j)` consistency at boundaries

This matches BP update rules directly and prevents drift between row/column views.

## Verification API (frozen in Phase 1)

Defined in `pipeline/verify.py`.

- verify full parity system against `(H, y)`
- verify reduced parity system against `(H', y')`
- compute syndrome/unsatisfied-check metrics
- lift residual solution back to full 1536-bit vector
- verify 3-bit encoding validity and reject `111`

## Validation policy

Each contract object exposes `validate()` and must be validated at module boundaries.

This prevents silent drift of GF(2) semantics, index mapping, and BP->QUBO handoff assumptions.

Invariant tests include:

- `len(x) == 1536`
- row/column index bounds
- `F ∩ J = ∅` and `F ∪ J = {0, ..., 1535}`
- `H'`/`y'` local indexing is consistent with `J`
- residual lifting writes only mapped global indices

