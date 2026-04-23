# Direct-QPU Baseline Checkpoint

- Generated (UTC): `2026-04-20T10:23:35.463241+00:00`
- Decision: **Direct QPU deprioritized for full promoted practical family.**

## Promoted Practical Default

- `lambda_xor=12`, `lambda_unary=10`, `mu_xor=24`
- `lambda_encoding=12`, `mu_encoding=12`
- `bias_gamma=0.0`, `bias_llr_clip=6.0`

## Key Summary Signals

- QPU tuning rows: `4`
- Chain-break diagnostic rows: `36`
- QPU vs SA sample count: `9`
- Easy replay sample count: `5`

## Direct-QPU Outcome Snapshot

- Mean delta accept (QPU-SA): `-0.9985185185185185`
- Mean delta reduced-pass (QPU-SA): `-0.9962962962962963`
- Mean delta unsat (QPU-SA): `0.4229995025550581`
- Easy replay mean delta accept: `-1.0`

## Immutable Artifacts

- `experiments/results/json/qpu_pilot_tuning_summary.json` (size=557 bytes)
- `experiments/results/json/qpu_chainbreak_diagnostics_summary.json` (size=758 bytes)
- `experiments/results/json/qpu_vs_sa_per_bank_summary.json` (size=334 bytes)
- `experiments/results/json/qpu_vs_sa_per_bank_easy_subset_replay_summary.json` (size=307 bytes)
- `experiments/results/csv/qpu_pilot_results_tuning.csv` (size=12488 bytes)
- `experiments/results/csv/qpu_pilot_tuning_summary.csv` (size=664 bytes)
- `experiments/results/csv/qpu_chainbreak_per_chain.csv` (size=672 bytes)
- `experiments/results/csv/qpu_chainbreak_bins.csv` (size=437 bytes)
- `experiments/results/csv/qpu_chainbreak_per_bank.csv` (size=1582 bytes)
- `experiments/results/csv/qpu_vs_sa_per_bank.csv` (size=1813 bytes)
- `experiments/results/csv/qpu_easy_subset_bank.csv` (size=938 bytes)
- `experiments/results/csv/qpu_pilot_results_easy_subset_replay.csv` (size=3907 bytes)
- `experiments/results/csv/qpu_vs_sa_per_bank_easy_subset_replay.csv` (size=1063 bytes)

## Interpretation

- Direct QPU workflow is operational and reproducible.
- Verified-quality performance remains below local SA on the promoted practical family.
- This checkpoint is frozen as the baseline for chain-aware and hybrid follow-on tracks.
