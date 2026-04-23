# Local Two-Tier Plan (No Alpine)

This run order is the default local strategy when cluster access is unavailable.

## Goal

Produce defensible, verification-based evidence with limited local compute.

## Tier A: Oracle-Gated (correctness anchor)

Use an oracle residual bank source with a hard post-build gate on `qubo_N_total` and ancilla totals.

1. Generate oracle residual bank:

```bash
python -m runner.generate_oracle_residual_bank --config "configs/generate_oracle_residual_bank_ultra_tiny.json"
```

2. Benchmark local exhaustive limit once:

```bash
python -m runner.benchmark_exhaustive_threshold --sizes 16 18 20 22 --repeats 2 --out "experiments/results/csv/benchmark_exhaustive_threshold.csv"
```

3. Run Tier A1 true-oracle sweep (exhaustive + SA, hard gate):

```bash
python -m runner.run_qubo_sweep_frozen --config "configs/sweep_qubo_penalty_frozen_tier_a1_oracle.json"
```

4. Summarize SA-vs-exhaustive agreement:

```bash
python -m analysis.solver_agreement --csv "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a1_oracle.csv" --out "experiments/results/json/sweep_qubo_penalty_frozen_tier_a1_oracle_solver_agreement.json"
```

5. Build figures/tables:

```bash
python -m analysis.make_figures --csv "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a1_oracle.csv" --out "experiments/results/figures/sweep_qubo_penalty_frozen_tier_a1_oracle"
python -m analysis.make_tables --csv "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a1_oracle.csv" --out "experiments/results/tables/sweep_qubo_penalty_frozen_tier_a1_oracle"
```

### Promotion criteria from Tier A to Tier B

Promote only settings with:

- nonzero `accepted` rate,
- nonzero `reduced_verify_pass`,
- acceptable `full_syndrome_unsat_rate`,
- stable behavior across seeds,
- SA-vs-exhaustive agreement on overlapping oracle-eligible instances.

## Tier A2: Near-Oracle (SA only)

Run after Tier A1 to test whether promoted settings remain stable.

1. Run Tier A2 near-oracle sweep:

```bash
python -m runner.run_qubo_sweep_frozen --config "configs/sweep_qubo_penalty_frozen_tier_a2_near_oracle.json"
```

2. Build figures/tables:

```bash
python -m analysis.make_figures --csv "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv" --out "experiments/results/figures/sweep_qubo_penalty_frozen_tier_a2_near_oracle"
python -m analysis.make_tables --csv "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv" --out "experiments/results/tables/sweep_qubo_penalty_frozen_tier_a2_near_oracle"
```

## Tier B: Medium Practical (SA only)

Use promoted settings only after Tier A1 and Tier A2 are stable.

## Required reporting focus

Prefer verified metrics over raw energy:

- `accepted`
- `reduced_verify_pass`
- `encoding_verify_pass`
- `full_syndrome_unsat_rate`
- `hamming_to_x_true`
- `r`, `m_prime`, `qubo_Achain`, `qubo_Axor`, `qubo_Aenc`, `qubo_N_total`

## Notes

- Do not mix BP calibration and QUBO penalty sweeps in one run.
- Freeze full BP tuples before QUBO sweeps.
- Judge feasibility after ancilla expansion (`N_total`), not from `r` alone.
- Review `*_oracle_rejected.csv` and `*_solver_skipped.csv` as feasibility evidence.

