# A2 Milestone Checkpoint

This checkpoint freezes the current thesis-safe milestone state before additional experiments.

## Conclusions frozen at this checkpoint

- `A1_easy`, `A1_mixed`, and `A1_hard_small` show perfect verified exhaustive/SA agreement.
- `A2_near_oracle` is the first tier with shared degradation.
- No solver divergence appears yet on overlap-tested tiers.
- Current promoted near-oracle setting:
  - `lambda_check=12`
  - `mu_xor=24`
  - `mu_enc=12`
  - `gamma_bias=0.0`
  - `llr_clip=6`

## Practical default decision (head-to-head, fixed bank)

- **B (promoted default):**
  - `lambda_check=12`
  - `mu_xor=24`
  - `mu_enc=12`
  - `gamma_bias=0.0`
  - `llr_clip=6`
- **A (tied-quality fallback):**
  - `lambda_check=12`
  - `mu_xor=12`
  - `mu_enc=12`
  - `gamma_bias=0.0`
  - `llr_clip=6`
- **C (retired):**
  - `lambda_check=12`
  - `mu_xor=24`
  - `mu_enc=12`
  - `gamma_bias=0.1`
  - `llr_clip=6`

## Frozen artifacts (path + short SHA256)

- `experiments/results/csv/oracle_milestone_summary_easy_mixed_hard_a2.csv` `feb56ef69a81`
- `experiments/results/csv/a2_near_oracle_setting_ranking.csv` `d5abd7d7b728`
- `experiments/results/json/sweep_qubo_penalty_frozen_tier_a2_overlap_slice_solver_agreement.json` `86fd7a43081e`
- `experiments/results/analysis/a2_degradation/a2_structure_by_bank.csv` `e082f4321586`
- `experiments/results/analysis/a2_degradation/a2_feature_correlation.csv` `531a3b45b833`
- `configs/generate_oracle_residual_bank_a2_near_oracle.json` `9e46c47edb04`
- `configs/sweep_qubo_penalty_frozen_tier_a2_near_oracle.json` `d08b39251f88`
- `configs/generate_oracle_residual_bank_a2_overlap_slice.json` `5650a6496de1`
- `configs/sweep_qubo_penalty_frozen_tier_a2_overlap_slice.json` `d850a98b49c2`

## Regression gate (must remain stable)

- `A1_easy`
- `A1_mixed`
- `A1_hard_small`
- `A2_overlap_slice`

## Pre-QPU status

- Promoted practical default confirmed (B).
- Larger practical-bank baseline recorded.
- Pre-QPU feasibility screening passed.
- QPU pilot authorized on a limited representative subset only.

