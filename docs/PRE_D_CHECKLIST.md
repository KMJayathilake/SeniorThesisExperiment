# Pre-Milestone-D Checklist

Run the golden gate command before QUBO work:

- `powershell -ExecutionPolicy Bypass -File "scripts/pre_d_gate.ps1"`

This gate enforces:

- encoding round-trip and invalid `111` checks
- synthetic GF(2) row-generation checks
- BP core sanity checks
- residualization equivalence checks
- fixture-bank presence and lifting consistency checks

Fixture bank location:

- `experiments/fixtures/tiny.json`
- `experiments/fixtures/medium.json`
- `experiments/fixtures/stress.json`

Each fixture stores:

- full `(H, y, e)` rows
- BP outputs (`hard_bits`, `posterior_llr`, `F`, `J`, stats)
- reduced system `(H', y')` style rows and index map
- verification statistics for reduced and lifted checks

