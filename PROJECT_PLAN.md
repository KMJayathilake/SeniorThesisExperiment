# ML-KEM-512 Thesis Pipeline Plan (Python + D-Wave Ocean)

This plan follows the milestone contract in `PROJECT_MILESTONES.md` and keeps math-sensitive logic isolated and test-first.

## Stack

- Language: Python 3.12
- Scientific: NumPy, SciPy, Pandas, Matplotlib, NetworkX
- CLI/UX: Typer, Rich
- Testing: Pytest, Pytest-Cov, Hypothesis
- Quantum/Annealing: D-Wave Ocean SDK (simulated and QPU workflows)

## Milestone A (Encoding + Synthetic Data)

Target modules:
- `oracle/encoding.py`
- `oracle/synthetic.py`
- `tests/test_encoding.py`
- `tests/test_synthetic.py`

Implement:
- Fixed coefficient encoder/decoder for `-3..3` using:
  - `-3->000`, `-2->001`, `-1->010`, `0->011`, `1->100`, `2->101`, `3->110`
- Explicit validity checking for invalid `111`
- Synthetic secret generator (CBD3-inspired or exact discrete PMF option)
- Toy sparse parity-row generator over GF(2)

Exit criteria:
- Round-trip encode/decode tests pass
- `111` rejected consistently
- Generated parity rows are sparse and index-safe

## Milestone B (BP Only)

Target modules:
- `bp/sparse.py`
- `bp/llr.py`
- `bp/decoder.py`
- `tests/test_bp_core.py`

Implement:
- Sparse representation of `H` (row/col neighbor lists + optional SciPy sparse)
- LLR priors from encoding marginals
- Variable-to-check and check-to-variable updates
- Damping
- Hard decisions
- Confidence split into `F` and `J`

Exit criteria:
- Unit tests for each update equation
- Convergence sanity checks on toy systems
- `F/J` split deterministic for fixed seeds

## Milestone C (Residualization Only)

Target modules:
- `qubo/residualize.py`
- `tests/test_residualize.py`

Implement:
- Adjusted RHS `y'` using fixed bits `F`
- Drop rows with zero residual support
- Simplify singleton rows
- Build reduced `(H', y')` and residual index map

Exit criteria:
- Shape/index invariants hold
- Residual system matches direct GF(2) evaluation

## Milestone D (QUBO After A-C Tests Pass)

Target modules:
- `qubo/gadgets.py`
- `qubo/build.py`
- `anneal/solve.py`
- `anneal/verify.py`
- `tests/test_qubo_gadgets.py`
- `tests/test_anneal_verify.py`

Implement:
- 2-bit XOR gadget
- Ancilla-chain decomposition for higher-weight XOR checks
- Rosenberg product ancillas
- Invalid-codeword penalty for `111`
- Bias terms from BP LLRs
- Post-solve verification against original residual XOR constraints

Exit criteria:
- Gadget truth-table tests pass
- Naive `(sum - t)^2` is not used for XOR constraints
- Solver outputs are accepted only after XOR verification

## Suggested execution workflow

1. Build Milestone A and tests
2. Build Milestone B and tests
3. Build Milestone C and tests
4. Run all tests (`pytest -q`)
5. Only then build Milestone D

## D-Wave usage model

- Simulated annealing first for local debugging and regression (`neal`/Ocean samplers)
- QPU runs only after parity verification pipeline is in place
- Keep solver adapter thin so the same QUBO can run on:
  - local simulated samplers
  - hybrid samplers
  - QPU samplers
