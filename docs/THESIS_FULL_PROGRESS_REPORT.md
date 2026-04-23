# Thesis Experiment Comprehensive Progress Report

Date: 2026-04-20

## Scope and Source of Truth

This report consolidates the current frozen state of the thesis pipeline, including:

- setup and execution environment
- end-to-end pipeline architecture
- milestone-wise implementation status
- practical/QPU experimental tracks
- section-level outcomes and conclusions
- visualization inventory by section

The report is based on the frozen project documents and final comparison artifacts in `docs/` and `experiments/results/`.

## 1) Setup and Execution Infrastructure

### 1.1 Environment setup completed

From `ENVIRONMENT.md`, the project setup is standardized and reproducible:

- Python virtual environment created and activated
- dependencies installed from `requirements.txt`
- D-Wave token workflow defined (`.env` and optional `dwave config create`)
- quick sanity checks included for scientific + Ocean stack imports and `pytest`

### 1.2 Alpine/HPC execution path completed

From `README_ALPINE.md`, the large-sweep HPC workflow is defined end-to-end:

- upload/sync process to Alpine
- module/venv and conda environment options
- smoke-test gate before long jobs
- chunked runs policy (regime/seed/penalty slicing)
- Slurm templates and array job path
- explicit output layout (`csv`, `json`, `figures`, `tables`)
- post-run analysis entrypoints

### 1.3 Section conclusion

Setup and execution are stable and reproducible on both local and cluster workflows, with clear failure gates before expensive runs.

## 2) Pipeline Architecture and Contract

### 2.1 Final pipeline contract

The stable chain is:

`BP -> residual -> QUBO -> verify`

From `docs/QPU_CHAIN_AWARE_NEXT_STEPS_PLAN.md` and `docs/EXPERIMENT_RUNNER.md`, per-run stages are:

1. synthetic instance generation
2. BP decoding
3. residualization
4. QUBO build
5. solver execution
6. verification and acceptance

### 2.2 Core non-negotiables enforced

From `.cursor/rules/thesis-mlkem512-nonnegotiables.mdc`:

- residual parity checks are GF(2) XOR constraints
- no naive `(sum - t)^2` substitution for XOR unless explicitly requested
- fixed 3-bit encoding and invalid `111` handling are preserved
- BP fixes only high-confidence `F`; residual `J` is passed to QUBO
- every annealer output must be verified on original residual XOR constraints before acceptance

### 2.3 Section conclusion

The implementation is correctness-first and verification-gated, with mathematical guardrails preserved through all solver tracks.

## 3) Milestone Progression (A to D)

### 3.1 Milestone A: Encoding + synthetic data

Completed per plan (`PROJECT_PLAN.md`, `PROJECT_MILESTONES.md`):

- fixed 3-bit mapping for `-3..3`
- explicit invalid `111` rejection
- synthetic secret and sparse parity row generation foundations

### 3.2 Milestone B: BP stage

Completed:

- sparse `H` representation and LLR initialization
- check/variable update mechanics with damping
- deterministic confidence split into `F` and `J`

### 3.3 Milestone C: Residualization stage

Completed:

- adjusted RHS after fixed-bit substitution
- row simplification and reduced system construction
- residual index mapping as QUBO interface

### 3.4 Milestone D: QUBO + solver + verify

Completed after earlier-stage stabilization:

- XOR gadgets and ancilla decomposition route
- invalid codeword penalties and BP-bias integration
- post-solve verification against residual XOR constraints

### 3.5 Section conclusion

The planned A->D progression is complete with staged discipline; risky QUBO logic was integrated only after upstream correctness stabilized.

## 4) Oracle and Pre-Practical Validation

### 4.1 A1/A2 checkpoint findings

From `docs/MILESTONE_CHECKPOINT_A2.md`:

- `A1_easy`, `A1_mixed`, `A1_hard_small`: perfect verified exhaustive/SA agreement
- `A2_near_oracle`: first tier where degradation appears
- overlap-tested tiers did not yet show solver divergence

### 4.2 Practical defaults freeze

Promoted practical default (B) frozen:

- `lambda_check=12`
- `mu_xor=24`
- `mu_enc=12`
- `gamma_bias=0.0`
- `llr_clip=6`

Fallback A retained as tied-quality alternative; C retired.

### 4.3 Section conclusion

The project established a clean correctness-to-difficulty transition: first shared structural degradation, then later solver-specific effects.

## 5) Direct QPU Baseline (Frozen Negative Baseline)

### 5.1 What was done

From `docs/QPU_DIRECT_BASELINE_CHECKPOINT.md`:

- direct QPU runs on promoted practical family
- tuning and chain-break diagnostics
- QPU vs SA comparisons
- easy-subset replay validation

### 5.2 Results

Frozen decision: direct QPU is deprioritized for full promoted practical family.

Key signals:

- mean delta accept (QPU-SA): `-0.9985`
- mean delta reduced-pass (QPU-SA): `-0.9963`
- mean delta unsat (QPU-SA): `+0.4230`
- easy replay mean delta accept: `-1.0`

### 5.3 Section conclusion

Direct QPU is operational and reproducible but quality-dominated by SA under the final verification contract.

## 6) Chain-Aware Branching Track

### 6.1 What was done

From `docs/QPU_CHAIN_AWARE_NEXT_STEPS_PLAN.md`:

- chain-aware feature extraction and dominant-variable logic
- branch-and-solve implementation (`c=1`, `c=2`)
- greedy restricted branching variant
- aligned-bank cost-quality and overlap analyses

Status in the same document reports steps 1-12 completed on aligned 5-bank benchmark.

### 6.2 Results (postprocessed direct-QPU branch family)

From `docs/CHAIN_AWARE_COST_QUALITY_POST.md`:

- direct_qpu composite: `-0.441788`
- chain_aware_c1 composite: `-0.390343`
- chain_aware_c2 composite: `-0.360424` (best quality within direct-QPU branch family)
- chain_aware_greedy composite: `-0.4074`

Cost profile:

- submissions/bank: direct `2`, c1 `4`, greedy `4`, c2 `8`
- runtime/bank (s): direct `0.201`, c1 `0.689`, greedy `0.537`, c2 `1.188`

### 6.3 Section conclusion

Workload shaping improves direct-QPU behavior relative to direct baseline. `c=2` gives strongest branch-family quality but with higher cost; `c=1`/greedy are lower-cost variants.

## 7) Postprocessing Ablation and Frozen Stack

### 7.1 What was done

From `docs/POSTPROCESS_FROZEN_ABLATION.md`:

- controlled ablation with all non-postprocess factors fixed
- five arms evaluated: `raw`, `chain_repair_only`, `steepest`, `mqc`, `rmqc5`

### 7.2 Results

Main summary:

- `raw`: feasible `0.000`, runtime `1.12 ms`, energy `231.85`
- `chain_repair_only`: feasible `0.000`, runtime `1.08 ms`, energy `216.00`
- `steepest`: feasible `0.407`, runtime `12.18 ms`, energy `16.15`
- `mqc`: feasible `0.519`, runtime `526.95 ms`, energy `11.19`
- `rmqc5`: feasible `0.370`, runtime `2662.37 ms`, energy `13.48`

Decision frozen:

- default stack = `chain repair + steepest + MQC`
- RMQC(5) not selected (large runtime increase without feasibility gain)

### 7.3 Section conclusion

Postprocessing is not optional; it is a primary performance lever, and the frozen stack has evidence-based justification.

## 8) Hybrid Fallback Track

### 8.1 What was done

From `docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`:

- aligned-benchmark comparison between hybrid and chain-aware postprocessed variants

### 8.2 Results

Hybrid row (5 banks):

- mean accept `1.0`
- mean reduced `1.0`
- mean unsat `0.0`
- mean hamming `3.2`
- submissions/bank `1`
- runtime/bank `3.79389 s`

Interpretation in frozen docs:

- hybrid is strongest on quality metrics in this benchmark
- runtime profile differs and is higher than direct-QPU branch variants
- retained as fallback route (separate track), not a replacement framing for direct-QPU branch hierarchy

### 8.3 Section conclusion

Hybrid is the strongest quantum-assisted fallback quality route, with a different cost/runtime operating profile.

## 9) Final Method Hierarchy and Thesis Positioning

### 9.1 Frozen hierarchy

From `docs/FINAL_PIPELINE_HIERARCHY.md` and `docs/CHAIN_AWARE_BASELINE_HIERARCHY.md`:

1. local SA (strongest practical baseline)
2. oracle exhaustive (correctness anchor)
3. direct QPU (negative baseline)
4. chain-aware `c=1 + post` (promoted direct-QPU improvement)
5. greedy + post (budget-aware variant)
6. full `c=2 + post` (explored reference)
7. hybrid fallback (strongest practical quantum-assisted fallback)

### 9.2 Final comparison table (Table A)

From `docs/QPU_FINAL_METHOD_COMPARISON_TABLE_A.md`:

- local SA composite quality: `1.50755`
- hybrid fallback: `2.0`
- direct QPU: `-0.441788`
- chain-aware variants occupy intermediate quality-cost roles, with `c=2` best among branch variants on quality and higher cost.

### 9.3 Section conclusion

The thesis narrative is role-based, not winner-take-all: SA anchors classical practicality, direct QPU is a baseline, chain-aware methods shape QPU tradeoffs, and hybrid is fallback.

## 10) Visualization Inventory (Section-wise)

### 10.1 Postprocessing section visuals

- `experiments/results/figures/postprocess_ablation/fig_postprocess_frozen_ablation_tradeoff.png`
  - scatter of feasible rate vs mean runtime across ablation arms
- `experiments/results/figures/postprocess_ablation/fig_postprocess_quality_vs_runtime_tradeoff.png`
  - branch-smoke vs pilot quality/runtime trajectories by arm

### 10.2 Final chain-aware/hybrid comparison visuals

- `experiments/results/figures/chain_aware_final/fig_final_quality_metrics_by_mode.png`
  - grouped quality metrics by method (accepted/reduced/1-unsat)
- `experiments/results/figures/chain_aware_final/fig_final_cost_metrics_by_mode.png`
  - submissions and runtime profile by mode
- `experiments/results/figures/chain_aware_final/fig_final_quality_vs_runtime_frontier.png`
  - quality-runtime frontier for final postprocessed modes

### 10.3 Chapter-packaging visuals

From `docs/FINAL_FIGURE_CAPTIONS.md` and final packaging checklist:

- `fig_qpu_quality_vs_budget_table_b.png`
- `fig_qpu_degradation_timeline_table_c.png`
- `fig_qpu_method_scorecard_heatmap.png`
- `fig_qpu_all_method_pareto.png`
- `fig_qpu_postprocessing_uplift.png`

These figures provide: budget-quality tradeoff, degradation timeline, multi-metric scorecard, Pareto-style all-method view, and explicit postprocessing uplift.

### 10.4 Section conclusion

Visual evidence is complete and aligned with the final thesis hierarchy: degradation story, shaping gains, postprocessing uplift, and final operating frontiers.

## 11) Section-wise Conclusions (Compact)

- **Setup/infrastructure:** reproducible local + HPC execution with smoke gates.
- **Pipeline contract:** correctness-first GF(2) + verify-first acceptance is consistently enforced.
- **Milestones A-D:** complete in staged order with preserved math semantics.
- **Oracle/A2 validation:** degradation onset localized before broad solver divergence.
- **Direct QPU baseline:** reproducible but dominated by SA; frozen as negative baseline.
- **Chain-aware track:** improved direct-QPU behavior; c2 strongest branch-quality, c1/greedy are cost-aware variants.
- **Postprocessing:** major quality lever; frozen default is chain repair + steepest + MQC.
- **Hybrid track:** strongest quantum-assisted quality fallback, separate cost profile.
- **Final hierarchy:** role-based and thesis-safe; avoids overclaiming direct-QPU competitiveness.

## 12) Final Conclusion

The project successfully delivered a full, reproducible thesis pipeline from encoding/BP/residualization through QUBO solving and strict verification, with mathematically consistent GF(2) handling and frozen defaults. Experimental evidence supports an honest final narrative: direct QPU on full practical residuals is a negative baseline; chain-aware workload shaping and postprocessing materially improve QPU-facing outcomes; and hybrid provides the strongest quantum-assisted fallback quality under a distinct runtime profile. The final chapter package (tables, figures, frozen decisions, and reproducibility checklist) is in place and ready for thesis write-up integration.
