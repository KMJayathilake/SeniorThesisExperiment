# Final Pipeline Hierarchy (Thesis Freeze)

This page is the single top-level hierarchy for the final thesis write-up.

## Method hierarchy

1. **Local SA** — strongest practical baseline.
2. **Oracle exhaustive** — correctness anchor only (not practical deployment mode).
3. **Direct QPU** — negative baseline on promoted practical family.
4. **Chain-aware c=1 + postprocessing** — promoted direct-QPU improvement.
5. **Greedy + postprocessing** — budget-aware chain-aware variant.
6. **Full c=2 + postprocessing** — explored reference, not promoted.
7. **Hybrid fallback** — strongest quantum-assisted practical reference route.

## Why this hierarchy is frozen

- It reflects the full evidence path from baseline to chain-aware and hybrid fallback.
- It avoids overclaiming a single QPU success narrative.
- It preserves practical operating choices (promoted, variant, explored, fallback).

## Linked evidence

- `docs/QPU_FINAL_METHOD_COMPARISON_TABLE_A.md`
- `docs/CHAIN_AWARE_BASELINE_HIERARCHY.md`
- `docs/HYBRID_VS_CHAINAWARE_POST_SUMMARY.md`
- `docs/QPU_CHAIN_AWARE_FINAL_DECISION.md`
