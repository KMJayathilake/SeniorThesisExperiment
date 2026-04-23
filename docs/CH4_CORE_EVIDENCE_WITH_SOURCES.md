# Chapter 4 Core Evidence (A-E) with All Source Files and Results

This version lists A-E in order and, for each section, includes every source result file used plus a concise summary.

## A) Oracle-tier results

### Requested summary

From the frozen oracle milestone table:

- `A1_easy`: bank `30`, `N_total=4/5.0/6`, exhaustive rows `240`, SA rows `240`, accepted `1.0`, reduced pass `1.0`, full unsat `0.0`, overlap `240`, acceptance agreement `1.0`, reduced-verify agreement `1.0`, median Hamming gap `0.0`.
- `A1_mixed`: bank `12`, `N_total=7/9.5/11`, exhaustive rows `96`, SA rows `96`, accepted `1.0`, reduced pass `1.0`, full unsat `0.0`, overlap `96`, acceptance agreement `1.0`, reduced-verify agreement `1.0`, median Hamming gap `0.0`.
- `A1_hard_small`: bank `4`, `N_total=16/19.0/20`, exhaustive rows `32`, SA rows `32`, accepted `1.0`, reduced pass `1.0`, full unsat `0.0`, overlap `32`, acceptance agreement `1.0`, reduced-verify agreement `1.0`, median Hamming gap `0.0`.

### Source files and per-file result summary

1. `experiments/results/csv/oracle_milestone_summary_easy_mixed_hard_a2.csv`
   - frozen tier-level summary table containing all requested A1 metrics (bank size, `N_total` range, row counts, agreement rates, Hamming gap, accepted/full-unsat rates).

### Source printout

```csv
tier,bank_size,bank_qubo_n_min,bank_qubo_n_median,bank_qubo_n_max,rows_exhaustive,rows_sa,overlap_count,acceptance_agreement_rate,reduced_verify_agreement_rate,median_abs_hamming_gap,first_disagreement_count,first_nonzero_violation_count,accepted_rate_exhaustive,accepted_rate_sa,full_unsat_rate_exhaustive,full_unsat_rate_sa,first_tier_with_nonperfect_agreement,first_tier_with_nonzero_violation,first_tier_with_acceptance_drop,first_tier_with_solver_divergence,first_tier_with_shared_degradation
A1_easy,30,4,5.0,6,240,240,240,1.0,1.0,0.0,0,0,1.0,1.0,0.0,0.0,none,A2_near_oracle,A2_near_oracle,none,A2_near_oracle
A1_mixed,12,7,9.5,11,96,96,96,1.0,1.0,0.0,0,0,1.0,1.0,0.0,0.0,none,A2_near_oracle,A2_near_oracle,none,A2_near_oracle
A1_hard_small,4,16,19.0,20,32,32,32,1.0,1.0,0.0,0,0,1.0,1.0,0.0,0.0,none,A2_near_oracle,A2_near_oracle,none,A2_near_oracle
A2_near_oracle,12,28,33.5,37,0,96,0,0.0,0.0,0.0,0,27,,0.71875,,0.017714533730158723,none,A2_near_oracle,A2_near_oracle,none,A2_near_oracle
```

---

## B) A2 near-oracle results

### Requested summary

- bank size: `12`
- `N_total` min/median/max: `28 / 33.5 / 37`
- accepted rate: `0.71875` (SA)
- reduced pass rate: `0.75` (SA from row-level sweep)
- mean full unsat rate: `0.0177145337301587` (SA)
- exhaustive overlap: none (`rows_exhaustive=0`, `overlap_count=0`)

### Source files and per-file result summary

1. `experiments/results/csv/oracle_milestone_summary_easy_mixed_hard_a2.csv`
   - provides frozen `A2_near_oracle` bank size, `N_total` range, SA accepted/full-unsat rates, and `rows_exhaustive=0`.
2. `experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv`
   - row-level SA run records used to compute reduced pass rate (`0.75`) and verify no exhaustive rows exist.
3. `experiments/results/json/sweep_qubo_penalty_frozen_tier_a2_near_oracle_solver_agreement.json`
   - confirms no overlap-based agreement statistics are available (`overlap_count=0`).
4. `experiments/results/csv/oracle_residual_bank_a2_near_oracle_summary.csv`
   - bank structure table for the 12-bank near-oracle family (`r`, `m_prime`, `Achain`, `Axor`, `Aenc`, `N_total`).

### Source printouts

```json
{
  "overlap_count": 0,
  "acceptance_agreement_rate": 0.0,
  "reduced_verify_agreement_rate": 0.0,
  "both_accepted_rate": 0.0,
  "exhaustive_only_accepted_rate": 0.0,
  "sa_only_accepted_rate": 0.0
}
```

```csv
bank_id,instance_source_type,family_id,seed,r,m_prime,avg_residual_weight,qubo_Achain,qubo_Axor,qubo_Aenc,qubo_N_total
a2_near_oracle-seed414985979,oracle_residual_generator,a2_near_oracle,414985979,16,12,2.3333333333333335,4,4,4,28
a2_near_oracle-seed89009602,oracle_residual_generator,a2_near_oracle,89009602,15,16,2.375,6,6,4,31
...
a2_near_oracle-seed2082805887,oracle_residual_generator,a2_near_oracle,2082805887,21,12,2.5,6,6,4,37
a2_near_oracle-seed1280242640,oracle_residual_generator,a2_near_oracle,1280242640,19,14,2.5,7,7,4,37
```

---

## C) A2 overlap slice / boundary results

### Requested summary

- bank size: `2`
- `N_total` boundary min/median/max: `20 / 21.0 / 22`
- exhaustive rows: `16`
- SA rows: `16`
- accepted rate: `0.5` (both)
- reduced pass rate: `0.75` (both)
- mean full unsat rate: `0.03125` (both)
- overlap count: `16`
- acceptance agreement: `1.0`
- reduced-verify agreement: `1.0`
- median Hamming gap: `0.0`

### Source files and per-file result summary

1. `experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_overlap_slice.csv`
   - row-level exhaustive+SA boundary runs used for row counts, rates, and `N_total` boundary statistics.
2. `experiments/results/json/sweep_qubo_penalty_frozen_tier_a2_overlap_slice_solver_agreement.json`
   - overlap agreement summary (`overlap_count=16`, perfect acceptance/reduced agreement, median Hamming gap `0.0`).
3. `experiments/results/csv/oracle_residual_bank_a2_overlap_slice_summary.csv`
   - structural composition of the two overlap banks (one at `N_total=20`, one at `N_total=22`).

### Source printouts

```json
{
  "overlap_count": 16,
  "acceptance_agreement_rate": 1.0,
  "reduced_verify_agreement_rate": 1.0,
  "both_accepted_rate": 0.5,
  "exhaustive_only_accepted_rate": 0.0,
  "sa_only_accepted_rate": 0.0,
  "median_abs_hamming_gap": 0.0
}
```

```csv
bank_id,instance_source_type,family_id,seed,r,m_prime,avg_residual_weight,qubo_Achain,qubo_Axor,qubo_Aenc,qubo_N_total
a2_overlap_slice-seed603209932,oracle_residual_generator,a2_overlap_slice,603209932,11,8,2.375,3,3,3,20
a2_overlap_slice-seed842316905,oracle_residual_generator,a2_overlap_slice,842316905,11,11,2.3636363636363638,4,4,3,22
```

---

## D) Practical default selection result

### Requested summary

Finalist settings compared on fixed-bank near-oracle ranking:

- **C (retired):** `12,24,12,0.1,6`
  - accepted `0.75`, reduced pass `0.9166666666666666`, mean unsat `0.0059523809523809`, mean solve time `20.76445826666168 s`.
- **A (fallback):** `12,12,12,0.0,6`
  - accepted `0.75`, reduced pass `0.75`, mean unsat `0.0167162698412698`, mean solve time `18.915307066657988 s`.
- **B (promoted no-bias default):** `12,24,12,0.0,6`
  - accepted `0.75`, reduced pass `0.75`, mean unsat `0.0167162698412698`, mean solve time `20.419172841667507 s`.

Frozen decision:

- promoted default: **B**
- fallback: **A**
- retired: **C**

### Source files and per-file result summary

1. `experiments/results/csv/a2_near_oracle_setting_ranking.csv`
   - fixed-bank ranking table used directly for finalist metrics (accepted/reduced/unsat/runtime).
2. `experiments/results/analysis/a2_degradation/a2_setting_ranking.csv`
   - analysis mirror of the same ranking values (`median_hamming_to_x_true` naming variant).
3. `docs/MILESTONE_CHECKPOINT_A2.md`
   - frozen thesis decision text for promoted/fallback/retired settings.

### Source printouts

```md
- Practical default decision (head-to-head, fixed bank):
  - B (promoted default): lambda_check=12, mu_xor=24, mu_enc=12, gamma_bias=0.0, llr_clip=6
  - A (tied-quality fallback): lambda_check=12, mu_xor=12, mu_enc=12, gamma_bias=0.0, llr_clip=6
  - C (retired): lambda_check=12, mu_xor=24, mu_enc=12, gamma_bias=0.1, llr_clip=6
```

---

## E) Structure/degradation analysis

### Requested summary

- `m_prime` vs accepted rate: `-0.4665694748158435`
- `Achain` vs mean full unsat rate: `+0.4345240946267408`
- `Axor` vs mean full unsat rate: `+0.4345240946267408`
- `Achain` vs reduced pass rate: `-0.4345240946267408`
- `Axor` vs reduced pass rate: `-0.4345240946267408`
- `Aenc`: not informative in this slice (NaN correlations)

Thesis-safe sentence:

Shared structural hardness appears before solver divergence: as structural load (`Achain`, `Axor`, `m_prime`) increases, quality degrades, while overlap-tested exhaustive-vs-SA agreement remains perfect at the boundary.

### Source files and per-file result summary

1. `experiments/results/analysis/a2_degradation/a2_feature_correlation.csv`
   - direct correlation matrix used for the quantitative claims above.
2. `experiments/results/analysis/a2_degradation/a2_structure_by_bank.csv`
   - per-bank joined structure+quality table showing where higher structural load co-occurs with worse outcome.
3. `experiments/results/analysis/a2_degradation/a2_promoted_setting_rows.csv`
   - row-level promoted-setting records used to derive/verify the structure-by-bank aggregate.

### Source printouts

```csv
feature,outcome,pearson_corr,sample_count
avg_residual_weight,accepted_rate,0.20379920403136526,12
r,accepted_rate,0.17538407320066007,12
qubo_N_total,accepted_rate,0.05652334189442214,12
qubo_Achain,accepted_rate,-0.09245003270420486,12
qubo_Axor,accepted_rate,-0.09245003270420486,12
m_prime,accepted_rate,-0.4665694748158435,12
qubo_Aenc,accepted_rate,,12
qubo_Achain,mean_full_unsat_rate,0.43452409462674085,12
qubo_Axor,mean_full_unsat_rate,0.43452409462674085,12
...
```
