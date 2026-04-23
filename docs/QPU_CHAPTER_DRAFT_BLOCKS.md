# QPU Chapter Draft Blocks

Use these blocks directly in the thesis results chapter and adjust wording minimally.

## QPU results summary

Direct QPU on the promoted practical family underperforms the local SA baseline on verified outcome quality. Chain-aware workload shaping improves direct-QPU behavior, and postprocessing materially changes the operating regime by turning weak raw samples into stronger verified candidates. Among direct-QPU branch variants, `c=1 + postprocessing` is selected as the promoted practical method, while greedy is retained as a budget-aware variant and full `c=2` is retained as explored reference.

## Chain-aware subsection

Branch-aware decomposition confirms that workload structure matters for QPU-facing performance. Small controlled branching improves practical verification outcomes relative to direct QPU, while deeper exhaustive branching increases cost substantially and is not adopted as the default operating mode. Greedy restricted branching retains part of the full-branch signal at lower cost, supporting a budget-aware interpretation rather than a universal quality gain claim.

## Why direct QPU underperformed

- Chain breaks contribute to degradation, but are not the only cause.
- Degradation appears first as shared structural hardness before clear solver divergence.
- Higher structural load (`Achain`, `Axor`, `m_prime`) is associated with weaker verified quality.
- Practical direct-QPU submission is embedding-feasible but not performance-competitive against SA.
- Improvements from chain-aware shaping indicate that workload structure is a primary lever.

## What actually helped

- BP calibration and frozen regime discipline.
- Oracle-tier validation before practical scaling.
- Verification-first acceptance contract.
- No-bias practical default (`gamma=0`).
- Chain-aware branching (`c=1`) and budget-aware variant (greedy).
- Frozen postprocessing stack (chain repair + steepest + MQC).
- Hybrid fallback route for strongest quantum-assisted practical performance.

## Final conclusion paragraph

The final pipeline demonstrates correctness and reproducibility across oracle and practical settings while maintaining an honest solver narrative: direct QPU is a negative baseline, chain-aware shaping improves direct-QPU behavior, postprocessing is essential, and hybrid is the strongest practical quantum-assisted fallback. This supports a robust thesis claim focused on pipeline validity, structural hardness interpretation, and cost-quality tradeoff management rather than a simplistic “QPU beats SA” framing.
