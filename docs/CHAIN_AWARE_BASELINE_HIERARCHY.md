# Chain-aware QPU baseline hierarchy (frozen)

This document fixes how QPU-facing methods are named in the thesis and what is
**promoted** vs **reported variant** for final write-up.

## Hierarchy

| Role | Method | Status |
|------|--------|--------|
| Negative baseline | **Direct QPU** on the full practical residual BQM | Frozen: dominated by SA on promoted practical family |
| **Promoted direct-QPU improvement** | **Chain-aware c=1 + frozen postprocess stack** | Best practical direct-QPU-side method under fixed budget discipline; stable and interpretable branch-and-verify workflow |
| Budget-aware variant | **Chain-aware greedy (`top_k=2`) + frozen postprocess stack** | Middle-ground cost profile; useful when limiting QPU budget while retaining chain-aware structure |
| Explored, not promoted | **Chain-aware c=2 + frozen postprocess stack** | Explored as deeper branching reference; higher branch cost and not selected as default operating method |
| Hybrid fallback reference | **D-Wave hybrid BQM + frozen postprocess stack** | Strong practical quantum-assisted fallback; report as separate route from direct-QPU branch shaping |
| Not pursued | **c=3** (eight branches) | Deprioritized for direct-QPU branching path |

## Thesis-safe statements

- Branching and postprocessing both matter; postprocessing changes the operating regime.
- The promoted direct-QPU method for thesis operations is `c=1 + postprocess`.
- Greedy is a budget-aware variant, `c=2` remains explored reference, and hybrid is fallback.
- Do not expand raw direct-QPU search (`c=3`, generic broad tuning/sweeps) on this family.

## Artifacts (reference paths)

- Direct baseline checkpoint: `docs/QPU_DIRECT_BASELINE_CHECKPOINT.md`, `experiments/results/json/qpu_direct_baseline_manifest.json`
- Postprocessed branch variants:
  - `experiments/results/csv/chain_aware_branch_post_results_per_bank.csv`
  - `experiments/results/csv/chain_aware_c2_branch_post_results_per_bank.csv`
  - `experiments/results/csv/chain_aware_greedy_branch_post_results_per_bank.csv`
- Postprocessed cost table: `docs/CHAIN_AWARE_COST_QUALITY_POST.md`
- Hybrid comparison: `docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`

## Current frozen decision snapshot

Using aligned-bank summaries from:

- `experiments/results/json/chain_aware_cost_quality_summary_post.json`
- `experiments/results/json/chain_aware_greedy_vs_c2_overlap_post.json`
- `experiments/results/json/hybrid_vs_chainaware_post_summary.json`

Decision:

- Promote **`c=1 + postprocess`** as the direct-QPU improvement baseline.
- Keep **greedy + postprocess** as budget-aware variant.
- Keep **`c=2 + postprocess`** as explored-but-not-promoted reference.
- Keep **hybrid** as fallback reference route in a separate track.

## Next experiment (if additional budget exists)

1. Optional robustness holdout: rerun the same stack on one additional 3-5 bank holdout subset.
2. Keep method fixed (no new heuristics) and report variance/CI only.
