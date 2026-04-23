# Project Milestones (Execution Contract)

This document is the main milestone plan for the thesis pipeline and should be used as the implementation order for future work.

## Milestone A: Encoding + Synthetic Data

Implement only:

- Coefficient encoder/decoder
- Validity check for the unused `111` codeword
- Synthetic secret generator
- Toy sparse parity-row generator

Rationale:
- This is the safest foundation because the whole pipeline relies on the bit representation of the secret.
- The theory pipeline defines the fixed 3-bit encoding and `111` exclusion explicitly.

## Milestone B: BP Only

Implement only:

- Sparse matrix representation of `H`
- LLR initialization
- Variable-to-check update
- Check-to-variable update
- Damping
- Hard decisions
- Confidence split into `F` and `J`

Rationale:
- The theory pipeline defines the BP structure, including priors, LLR updates, damping, and residual split.

## Milestone C: Residualization Only

Implement only:

- Compute adjusted right-hand side
- Drop zero-residual rows
- Simplify singleton rows
- Construct reduced `H'`, `y'`, and residual index map

Rationale:
- This stage is cross-file but testable and is the formal interface to the QUBO stage.

## Milestone D: QUBO Only After Tests Pass

Implement only after A-C tests pass:

- 2-bit XOR gadget
- Ancilla-chain decomposition for higher-weight checks
- Rosenberg product ancillas
- Invalid-codeword penalty
- Bias terms from BP
- Verification after solving

Rationale:
- This is the most error-prone section and should be done last.
- Naive `(sum - t)^2` penalties are incorrect for GF(2) parity; use XOR-preserving ancilla decomposition and quadratization.

## Guardrails

- Do not mix milestones in one implementation pass.
- Finish tests for the current milestone before moving to the next.
- Keep GF(2) XOR semantics intact throughout all stages.
