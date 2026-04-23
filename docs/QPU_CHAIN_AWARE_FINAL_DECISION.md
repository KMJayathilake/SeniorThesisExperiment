# QPU Chain-aware Final Decision (Post + Hybrid)

This note freezes the final interpretation for thesis writing after completing the
chain-aware and hybrid comparisons on the aligned 5-bank benchmark.

## Final ranking (by role)

1. **Promoted direct-QPU improvement:** `c=1 + frozen postprocess`
2. **Budget-aware variant:** `greedy(top-k=2) + frozen postprocess`
3. **Explored reference (not promoted):** `c=2 + frozen postprocess`
4. **Fallback quantum-assisted route:** D-Wave hybrid + frozen postprocess
5. **Negative baseline:** direct QPU on full practical residual BQM

## What the evidence says

- Postprocessing materially improved all QPU-facing methods and changed the quality frontier.
- In the direct-QPU branching family, `c=1 + postprocess` is promoted as the practical
  operating baseline, while `greedy` and `c=2` are retained as variants/reference.
- Greedy provides cost control and partial retention of full `c=2` winners.
- Hybrid is strong and competitive, but is reported as a separate route (different
  optimization flow and runtime characteristics), not as a replacement for the
  direct-QPU branch comparison itself.

## Thesis-ready conclusion paragraph

With the postprocessing stack frozen to chain repair + steepest + MQC, the direct-QPU
branching comparison supports a practical hierarchy centered on `c=1 + postprocess` as
the promoted direct-QPU improvement, with greedy as a budget-aware variant and `c=2`
as explored reference. In parallel, D-Wave hybrid is treated as the strongest practical
quantum-assisted fallback route and reported separately from direct-QPU branching.
This yields a defensible structure: direct QPU as negative baseline, `c=1+post` as the
operating direct-QPU method, budgeted branch variants for constrained settings, and
hybrid as fallback.

## Frozen artifacts

- `docs/CHAIN_AWARE_COST_QUALITY_POST.md`
- `docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`
- `docs/CHAIN_AWARE_BASELINE_HIERARCHY.md`
- `experiments/results/json/chain_aware_cost_quality_summary_post.json`
- `experiments/results/json/hybrid_vs_chainaware_post_summary.json`
- `experiments/results/figures/chain_aware_final/fig_final_quality_metrics_by_mode.png`
- `experiments/results/figures/chain_aware_final/fig_final_cost_metrics_by_mode.png`
- `experiments/results/figures/chain_aware_final/fig_final_quality_vs_runtime_frontier.png`
