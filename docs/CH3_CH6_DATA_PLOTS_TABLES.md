# Chapter 3-6 Data, Tables, and Plots

This pack adds thesis-ready quantitative artifacts for Chapters 3-6, generated directly from frozen result CSV files in `experiments/results/`.

## Added Tables

- `experiments/results/tables/thesis_ch3_ch6/table_ch3_setting_ranking.csv`
- `experiments/results/tables/thesis_ch3_ch6/table_ch4_oracle_milestone_summary.csv`
- `experiments/results/tables/thesis_ch3_ch6/table_ch4_practical_method_comparison.csv`
- `experiments/results/tables/thesis_ch3_ch6/table_ch4_tier_acceptance_timeline.csv`

## Added Figures

- `experiments/results/figures/thesis_ch3_ch6/fig_ch4_practical_quality_metrics.png`
- `experiments/results/figures/thesis_ch3_ch6/fig_ch4_quality_runtime_frontier.png`
- `experiments/results/figures/thesis_ch3_ch6/fig_ch4_tier_degradation_timeline.png`
- `experiments/results/figures/thesis_ch3_ch6/fig_ch3_setting_tradeoff.png`

## Chapter Integration Guide

### Chapter 3 (Methodology)

- Use `table_ch3_setting_ranking.csv` to justify promoted default and fallback settings.
- Use `fig_ch3_setting_tradeoff.png` to show the runtime/unsat tradeoff among candidate settings.

### Chapter 4 (Results)

- Use `table_ch4_oracle_milestone_summary.csv` for A1/A2 transition evidence.
- Use `table_ch4_practical_method_comparison.csv` and `fig_ch4_practical_quality_metrics.png` for practical-family method comparison.
- Use `fig_ch4_tier_degradation_timeline.png` for difficulty progression narrative.
- Use `fig_ch4_quality_runtime_frontier.png` for quality-runtime operating frontier.

### Chapter 5 (Discussion)

- Interpret the frontier and tier timeline together to discuss quality-cost roles (baseline, branch variants, fallback).

### Chapter 6 (Conclusion)

- Summarize with top composite methods and their runtime implications.

## Top-3 Methods on Practical Promoted (by composite quality)


| technique      | accepted_rate | full_unsat_rate | reduced_pass_rate | runtime_sec_per_bank | submissions_per_bank | composite_quality |
| -------------- | ------------- | --------------- | ----------------- | -------------------- | -------------------- | ----------------- |
| hybrid         | 1             | 0               | 1                 | 3.7939               | 1                    | 2                 |
| local_sa       | 0.708333      | 0.0132788       | 0.8125            | 34.0867              | nan                  | 1.50755           |
| chain_aware_c2 | 0.0096        | 0.380424        | 0.0104            | 1.1875               | 8                    | -0.360424         |
