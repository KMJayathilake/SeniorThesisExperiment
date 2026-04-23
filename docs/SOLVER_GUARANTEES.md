# Solver Guarantees and Acceptance Policy

This project uses two solver modes for residual QUBO:

- **Exhaustive search** (`method=exhaustive`) for tiny instances.
- **Simulated annealing** (`method=simulated`) for larger instances.

## What is guaranteed

- Exhaustive mode is a correctness oracle on small enough variable counts.
- Simulated annealing is heuristic and does not guarantee global optimality.
- A sample is accepted only after verification checks, not by QUBO energy alone.

## Required verification path

For each candidate sample:

1. Verify reduced residual XOR constraints.
2. Verify unary residual constraints.
3. Lift assignment back to the full vector.
4. Verify encoding-validity handling (`111` rejection when required).
5. Compute full-system parity metrics for reporting.

## Reporting metrics

Track these rates in experiments:

- raw minimum-energy sample rate
- reduced XOR verification pass rate
- full acceptance rate
- encoding-filter drop rate

This keeps results aligned with the thesis requirement that parity correctness dominates heuristic solver output.

