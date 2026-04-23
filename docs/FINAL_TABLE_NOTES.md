# Final Table Notes (Table A)

Use these notes below `QPU_FINAL_METHOD_COMPARISON_TABLE_A` in the thesis chapter.

## direct_qpu

Direct QPU on the promoted practical family is retained as a negative baseline. It provides a reference point for QPU-facing improvements but is not performance-competitive with SA under the final verification contract.

## chain_aware_c1_post_promoted

`c=1 + postprocessing` is the promoted direct-QPU improvement because it provides a stable and interpretable branch-and-verify operating mode with moderate budget requirements. It is the default direct-QPU-side method in the final hierarchy.

## chain_aware_greedy_post_budget

Greedy + postprocessing is retained as a budget-aware variant. It is useful when submission/runtime limits are strict, while accepting weaker quality than the strongest branch reference on this benchmark.

## chain_aware_c2_post_explored

`c=2 + postprocessing` is kept as explored-but-not-promoted. It serves as a deeper branching reference and informs overlap/retention analyses, but it is not selected as the default operating method in the final pipeline hierarchy.

## hybrid_fallback

Hybrid is the strongest practical quantum-assisted fallback in this study and is reported as a separate route from direct-QPU branch shaping. It provides strong quality with a different runtime profile and should be interpreted as fallback/reference, not as the direct-QPU baseline replacement in the same branch family.

## local_sa

Local SA is the strongest practical classical baseline and anchors the final comparison. It is used to calibrate what practical competitiveness looks like under the same verification-first reporting framework.

## Suggested paragraph (optional)

Taken together, Table A supports a role-based interpretation rather than a single-method winner: SA anchors practical classical performance, direct QPU remains a negative baseline, `c=1+post` is the promoted direct-QPU improvement, greedy is the budget-aware variant, `c=2+post` is an explored branch reference, and hybrid is the strongest quantum-assisted fallback.
