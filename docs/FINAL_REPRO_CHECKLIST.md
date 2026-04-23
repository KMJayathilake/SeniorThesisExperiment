# Final Reproducibility Checklist

Use this checklist to re-run final thesis artifacts end-to-end.

## 1) Environment

- Python virtual environment activated
- Required packages installed
- `DWAVE_API_TOKEN` exported in the active shell

## 2) Frozen configs

- `configs/qpu_chain_aware_branch_post_pilot.json`
- `configs/qpu_chain_aware_greedy_post_pilot.json`
- `configs/qpu_chain_aware_branch_c2_post_pilot.json`
- `configs/qpu_hybrid_pilot_easy_subset_post.json`

## 3) Core experiment commands

- `python -m runner.run_qpu_chain_aware_branch --config configs/qpu_chain_aware_branch_post_pilot.json`
- `python -m runner.run_qpu_chain_aware_greedy --config configs/qpu_chain_aware_greedy_post_pilot.json`
- `python -m runner.run_qpu_chain_aware_branch --config configs/qpu_chain_aware_branch_c2_post_pilot.json`
- `python -m runner.run_qpu_hybrid_pilot --config configs/qpu_hybrid_pilot_easy_subset_post.json`

## 4) Core analysis commands

- `python -m analysis.chain_aware_cost_quality_summary --direct-qpu-csv experiments/results/csv/qpu_pilot_results_easy_subset_replay.csv --chainaware-c1-per-bank-csv experiments/results/csv/chain_aware_branch_post_results_per_bank.csv --chainaware-c2-per-bank-csv experiments/results/csv/chain_aware_c2_branch_post_results_per_bank.csv --chainaware-greedy-per-bank-csv experiments/results/csv/chain_aware_greedy_branch_post_results_per_bank.csv --out-csv experiments/results/csv/chain_aware_cost_quality_summary_post.csv --out-json experiments/results/json/chain_aware_cost_quality_summary_post.json --out-md docs/CHAIN_AWARE_COST_QUALITY_POST.md`
- `python -m analysis.chain_aware_greedy_vs_c2_overlap --c2-per-branch-csv experiments/results/csv/chain_aware_c2_branch_post_results_per_branch.csv --greedy-per-branch-csv experiments/results/csv/chain_aware_greedy_branch_post_results_per_branch.csv --out-csv experiments/results/csv/chain_aware_greedy_vs_c2_overlap_post.csv --out-json experiments/results/json/chain_aware_greedy_vs_c2_overlap_post.json`
- `python -m analysis.hybrid_vs_chainaware_summary --hybrid-csv experiments/results/csv/qpu_hybrid_results_easy_subset_post.csv --chainaware-c1-per-bank-csv experiments/results/csv/chain_aware_branch_post_results_per_bank.csv --chainaware-c2-per-bank-csv experiments/results/csv/chain_aware_c2_branch_post_results_per_bank.csv --chainaware-greedy-per-bank-csv experiments/results/csv/chain_aware_greedy_branch_post_results_per_bank.csv --out-csv experiments/results/csv/hybrid_vs_chainaware_post_summary.csv --out-json experiments/results/json/hybrid_vs_chainaware_post_summary.json --out-md docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`

## 4b) All-techniques × all-situations (matrix figures)

1) Normalize all available results to one long-form table + coverage matrix:

- `python -m analysis.normalize_all_techniques_all_situations --out-dir experiments/results/analysis/all_techniques_all_situations`

2) Build the chapter figures:

- `python -m analysis.plot_all_techniques_all_situations_heatmap --coverage-csv experiments/results/analysis/all_techniques_all_situations/coverage_matrix.csv --out-png experiments/results/figures/chain_aware_final/fig_all_techniques_all_situations_heatmap.png`
- `python -m analysis.plot_all_techniques_all_situations_facets --long-csv experiments/results/analysis/all_techniques_all_situations/normalized_metrics_long.csv --out-png experiments/results/figures/chain_aware_final/fig_all_techniques_all_situations_facets.png`
- Optional split panels (writes 5 additional PNGs next to the combined figure): add `--split-panels` to the command above. Outputs look like `experiments/results/figures/chain_aware_final/fig_all_techniques_all_situations_facets__accepted_rate.png`, `...__reduced_pass_rate.png`, `...__full_unsat_rate.png`, `...__runtime_sec_per_bank.png`, `...__submissions_per_bank.png` (legends are placed outside the plot area to reduce occlusion).
- Optional even cleaner lines: add `--split-panels-extra` alongside `--split-panels` to also write `...__<metric>_no_legend.png` for each metric plus `...__legend_only.png`.

3) Optional: fill missing QPU cells (requires `DWAVE_API_TOKEN`) then rerun normalization + plots:

- `python -m scripts.run_all_situations_qpu_jobs --manifest configs/all_situations/manifest.json`

## 5) Final chapter packaging command

- `python -m analysis.final_qpu_chapter_packaging --chainaware-cost-post-csv experiments/results/csv/chain_aware_cost_quality_summary_post.csv --hybrid-vs-chainaware-csv experiments/results/csv/hybrid_vs_chainaware_post_summary.csv --sa-practical-csv experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_practical_default_large.csv --chainaware-cost-pre-csv experiments/results/csv/chain_aware_cost_quality_summary.csv --out-table-csv experiments/results/csv/qpu_final_method_comparison_table_a.csv --out-table-md docs/QPU_FINAL_METHOD_COMPARISON_TABLE_A.md --out-table-json experiments/results/json/qpu_final_method_comparison_table_a.json --out-fig-budget-png experiments/results/figures/chain_aware_final/fig_qpu_quality_vs_budget_table_b.png --out-fig-timeline-png experiments/results/figures/chain_aware_final/fig_qpu_degradation_timeline_table_c.png --out-fig-scorecard-png experiments/results/figures/chain_aware_final/fig_qpu_method_scorecard_heatmap.png --out-fig-pareto-png experiments/results/figures/chain_aware_final/fig_qpu_all_method_pareto.png --out-fig-post-uplift-png experiments/results/figures/chain_aware_final/fig_qpu_postprocessing_uplift.png`

## 6) Frozen outputs to verify

- `docs/QPU_FINAL_METHOD_COMPARISON_TABLE_A.md`
- `docs/CHAIN_AWARE_BASELINE_HIERARCHY.md`
- `docs/QPU_CHAIN_AWARE_FINAL_DECISION.md`
- `docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`
- `docs/FINAL_PIPELINE_HIERARCHY.md`
- `docs/FINAL_PROMOTED_DEFAULTS.md`
- `docs/QPU_CHAPTER_DRAFT_BLOCKS.md`
- `experiments/results/figures/chain_aware_final/*.png`
