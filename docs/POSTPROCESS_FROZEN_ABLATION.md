# Postprocessing Frozen Ablation (Thesis Evidence)

## Purpose

This document records a controlled postprocessing ablation on the QPU pilot pipeline and freezes the default stack decision for thesis experiments.

## Controlled Experiment Design

All ablation arms were run with fixed settings for:

- same frozen bank set
- same seeds / instances
- same QPU reads
- same chain-strength policy
- same SRT / gauge setting
- same verifier and acceptance logic
- same ranking rule

Only the postprocessing stack changed between arms.

## Ablation Arms

1. `raw`
2. `chain_repair_only`
3. `steepest`
4. `mqc`
5. `rmqc5`

## Main Results

From `experiments/results/csv/postprocess_frozen_ablation_summary.csv`:

| Arm | Feasible rate | Mean runtime (ms) | Mean winner energy |
|---|---:|---:|---:|
| raw | 0.000 | 1.12 | 231.85 |
| chain_repair_only | 0.000 | 1.08 | 216.00 |
| steepest | 0.407 | 12.18 | 16.15 |
| mqc | 0.519 | 526.95 | 11.19 |
| rmqc5 | 0.370 | 2662.37 | 13.48 |

Additional signals from the same summary:

- `mqc_improved_over_steepest_count = 3` (out of 27 runs in the `mqc` arm)
- `rmqc_improved_over_mqc_count = 0` (no net feasibility gain in the `rmqc5` arm)

## Decision (Frozen Default Stack)

The frozen thesis default is:

- **`chain repair + steepest + MQC`**

Rationale:

- `steepest` provides the primary feasibility jump over raw.
- `mqc` provides additional feasibility and lower winner energy.
- `rmqc5` increases runtime substantially without improving feasibility in this experiment.

## Thesis Interpretation

Postprocessing is essential for converting raw QPU samples into verified candidates. In this controlled setting, steepest descent provides the dominant local cleanup, while deterministic MQC contributes additional feasible recoveries and energy refinement. RMQC(5) does not improve the feasibility/runtime tradeoff and is therefore not selected as default.

## Reproducibility Artifacts

- Frozen summary table: `experiments/results/csv/postprocess_frozen_ablation_summary.csv`
- Frozen summary JSON: `experiments/results/json/postprocess_frozen_ablation_summary.json`
- Tradeoff figure: `experiments/results/figures/postprocess_ablation/fig_postprocess_frozen_ablation_tradeoff.png`
- Arm configs:
  - `configs/postprocess_ablation/qpu_pilot_arm_raw.json`
  - `configs/postprocess_ablation/qpu_pilot_arm_chain_repair_only.json`
  - `configs/postprocess_ablation/qpu_pilot_arm_steepest.json`
  - `configs/postprocess_ablation/qpu_pilot_arm_mqc.json`
  - `configs/postprocess_ablation/qpu_pilot_arm_rmqc5.json`

