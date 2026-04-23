# QPU Chain-Aware Next Steps Plan

## Current status

The project now has four stable findings:

- The classical and hybrid-ready pipeline is stable (`BP -> residual -> QUBO -> verify`).
- Oracle tiers are validated (A1 agreement on verified outcomes).
- Near-oracle degradation appears before solver divergence in overlap slices.
- Direct QPU on promoted practical regime is operational but uniformly dominated by local SA, including easy-subset replay.

This changes the main question from "more direct-QPU tuning?" to:
"how should the QPU-facing workload be reshaped to improve verified outcomes?"

## Strategy tracks (priority order)

1. Freeze the direct-QPU negative result as immutable baseline.
2. Build chain-aware decomposition / skipping (primary new route).
3. Compare against D-Wave hybrid as fallback quantum-assisted route.

## Track 1: Freeze direct-QPU baseline

### Goals

- Preserve one final direct-QPU checkpoint.
- Lock benchmark artifacts so later improvements are interpretable.

### Required checkpoint content

- Promoted practical default parameters:
  - `lambda_xor=12`, `mu_xor=24`, `mu_encoding=12`, `bias_gamma=0.0`, `bias_llr_clip=6`
- Practical-bank baseline and pre-QPU feasibility context.
- QPU tuning summary.
- Chain-break diagnostics summary.
- Easy-subset replay summary.
- Decision statement: direct QPU deprioritized for full promoted practical family.

## Track 2: Chain-aware decomposition / skipping

### Core hypothesis

Directly sending full residual practical BQMs to QPU is structurally unfavorable.
If we branch on a very small number of dominant variables and solve smaller subproblems, verified QPU quality may improve over direct QPU.

### Phase 2A: chain-aware features

For each practical-bank instance, compute and store:

- `r`, `m_prime`, `qubo_Achain`, `qubo_Axor`, `qubo_Aenc`, `qubo_N_total`
- chain-break metrics from QPU runs
- embedding/chain metrics when available (`max_chain_length`, `mean_chain_length`, long-chain count)

Construct a dominant-variable or dominant-region score from:

- chain risk (break fraction, long-chain exposure)
- QUBO structural load (degree/ancilla/check participation proxies)

### Phase 2B: branch-and-solve mode

Implement Skipper-style branching with small branch count:

- Start with `c=1` (2 branches), then optional `c=2` (4 branches)
- For each branch:
  - substitute fixed variable assignment
  - rebuild reduced sub-BQM
  - solve on QPU
  - lift to full assignment and verify using existing verify-first contract
- Select best branch by verified outcome, not raw energy.

### First pilot comparison

Use same practical family and same verification criteria on 3-5 instances:

- Mode 1: local SA on original BQM
- Mode 2: direct QPU on original BQM
- Mode 3: chain-aware branched QPU (`c=1`, optional `c=2`)

Primary metrics:

- accepted rate
- reduced verify pass
- full unsat rate
- hamming to `x_true`
- runtime and QPU calls

## Track 3: D-Wave hybrid comparison

If chain-aware direct QPU remains weak, evaluate hybrid on same instances/subproblems:

- local SA vs direct QPU vs chain-aware direct QPU vs D-Wave hybrid
- same verification metrics and reporting contract

## Decision gates

### Gate A (chain-aware direct QPU)

Continue if chain-aware direct QPU materially improves verified metrics vs direct QPU.
Stop if it shows no measurable improvement.

### Gate B (hybrid)

Continue if hybrid materially improves vs direct QPU or is competitive on a subfamily.
Stop if hybrid is also uniformly poor.

## What not to prioritize now

- more broad chain-strength sweeps on unchanged full practical family
- no-scale vs auto-scale exploration loops
- advanced anneal schedule tuning before workload shaping
- larger new pilot banks without changing QPU-facing problem shape

## Execution order

1. Freeze baseline artifacts and checkpoint report.
2. Add chain-structure feature extraction and dominant-score outputs.
3. Implement branch-and-solve prototype (`c=1` and `c=2` via `branch_depth` in config).
4. Run chain-aware pilot and compare to SA/direct QPU.
5. **Cost vs quality:** run `analysis/chain_aware_cost_quality_summary.py` to compare direct QPU vs chain-aware `c=1` vs `c=2` (mean accepted/reduced/unsat, Hamming, submissions, runtime per bank).
6. **c=1 branch analysis:** run `analysis/chain_aware_c1_branch_analysis.py` for per-bank chosen variable, winning branch values, sub-BQM size vs direct QPU, and deltas.
7. **`c=2` smoke (2 banks)** then **`c=2` pilot (3–5 banks)** with the same promoted default and QPU shortlist; decide if quality gain justifies roughly doubled QPU cost vs `c=1`.
8. **Freeze hierarchy** (direct = negative baseline; **c=1 = promoted** chain-aware QPU; **c=2 = explored**): see `docs/CHAIN_AWARE_BASELINE_HIERARCHY.md`. **Do not prioritize c=3** unless new evidence appears.
9. **Mine `c=2` branch logs** for winner patterns: `python -m analysis.chain_aware_c2_branch_mining --per-branch-csv ... --out-json ... [--out-pair-counts-csv ...]`
10. **Greedy restricted branching (structural top-k of four `c=2` candidates):** `python -m runner.run_qpu_chain_aware_greedy --config configs/qpu_chain_aware_greedy_pilot.json` — keep `greedy_log_pruned_rows=true` for interpretability, then refresh the four-way cost table (direct, c=1, c=2, greedy) on aligned bank IDs.
11. **Greedy retention metric:** compute whether greedy kept and/or matched the full c=2 winner per bank: `python -m analysis.chain_aware_greedy_vs_c2_overlap --c2-per-branch-csv ... --greedy-per-branch-csv ... --out-csv ... --out-json ...`
12. Run hybrid comparison on the same benchmark set when needed.

### Status (current)

- Steps **1-12 completed** on the aligned 5-bank benchmark.
- Postprocessing stack is frozen per `docs/POSTPROCESS_FROZEN_ABLATION.md`.
- Final comparison artifacts are available:
  - `docs/CHAIN_AWARE_COST_QUALITY_POST.md`
  - `docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`
  - `docs/CHAIN_AWARE_BASELINE_HIERARCHY.md`

### Frozen outcome

- For direct-QPU branching variants with frozen postprocessing, **`c=2`** is the quality leader.
- `c=1` and greedy remain cost-aware variants.
- Hybrid is a fallback route and should be interpreted in a separate track.

### Further steps (optional)

1. Optional holdout robustness run on one extra 3-5 bank subset (no method changes).
2. Add confidence intervals/error bars to final thesis plots.
3. Lock thesis tables/figures and freeze experiment code path.

### Reference commands

- `python -m analysis.chain_aware_c1_branch_analysis --per-bank-csv ... --direct-qpu-csv ... --out-csv ... --out-json ...`
- `python -m analysis.chain_aware_cost_quality_summary --direct-qpu-csv ... --chainaware-c1-per-bank-csv ... [--chainaware-c2-per-bank-csv ...] [--chainaware-greedy-per-bank-csv ...] [--greedy-chain-aware-mode greedy_score_top_k] --out-csv ... --out-json ... --out-md ...`
- `python -m analysis.chain_aware_c2_branch_mining --per-branch-csv experiments/results/csv/chain_aware_c2_branch_results_per_branch.csv --out-json experiments/results/json/chain_aware_c2_branch_mining.json`
- `python -m analysis.chain_aware_greedy_vs_c2_overlap --c2-per-branch-csv experiments/results/csv/chain_aware_c2_branch_results_per_branch.csv --greedy-per-branch-csv experiments/results/csv/chain_aware_greedy_branch_results_per_branch.csv --out-csv experiments/results/csv/chain_aware_greedy_vs_c2_overlap.csv --out-json experiments/results/json/chain_aware_greedy_vs_c2_overlap.json`
- `python -m runner.run_qpu_hybrid_pilot --config configs/qpu_hybrid_pilot_easy_subset_post.json`
- `python -m analysis.hybrid_vs_chainaware_summary --hybrid-csv experiments/results/csv/qpu_hybrid_results_easy_subset_post.csv --chainaware-c1-per-bank-csv experiments/results/csv/chain_aware_branch_post_results_per_bank.csv --chainaware-c2-per-bank-csv experiments/results/csv/chain_aware_c2_branch_post_results_per_bank.csv --chainaware-greedy-per-bank-csv experiments/results/csv/chain_aware_greedy_branch_post_results_per_bank.csv --out-csv experiments/results/csv/hybrid_vs_chainaware_post_summary.csv --out-json experiments/results/json/hybrid_vs_chainaware_post_summary.json --out-md docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`
- `python -m runner.run_qpu_chain_aware_branch --config configs/qpu_chain_aware_branch_c2_smoke.json`
- `python -m runner.run_qpu_chain_aware_branch --config configs/qpu_chain_aware_branch_c2_pilot.json`
- `python -m runner.run_qpu_chain_aware_greedy --config configs/qpu_chain_aware_greedy_pilot.json`

