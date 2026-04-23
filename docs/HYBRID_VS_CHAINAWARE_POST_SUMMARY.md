# Hybrid vs chain-aware (postprocessed)

| mode | mean accept | mean reduced | mean unsat | mean hamming | submissions/bank | runtime s/bank | post accept rate | post found rate | banks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | 1 | 1 | 0 | 3.2 | 1 | 3.79389 | 1 | 1 | 5 |
| chain_aware_c1_post | 0.0008 | 0.0028 | 0.393943 | 8 | 4 | 0.688741 | 0.2 | 0.2 | 5 |
| chain_aware_c2_post | 0.0096 | 0.0104 | 0.380424 | 3.8 | 8 | 1.18753 | 1 | 1 | 5 |
| chain_aware_greedy_post | 0.0016 | 0.002 | 0.411 | 6 | 4 | 0.53744 | 0.4 | 0.4 | 5 |

## Interpretation

- Hybrid is strongest on quality metrics on this aligned benchmark.
- Among direct-QPU branch variants, `c2_post` remains the quality leader.
- `c1_post` and `greedy_post` are lower-cost variants with weaker quality.
- Hybrid runtime is substantially higher than the direct-QPU branch variants; report it as
  a fallback route with a different cost profile.

## Final visualizations

- `experiments/results/figures/chain_aware_final/fig_final_quality_metrics_by_mode.png`
- `experiments/results/figures/chain_aware_final/fig_final_cost_metrics_by_mode.png`
- `experiments/results/figures/chain_aware_final/fig_final_quality_vs_runtime_frontier.png`
