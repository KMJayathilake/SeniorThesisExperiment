# Final Figure Captions (Thesis-ready)

Use these captions directly in the thesis, or with minor wording edits for your style guide.

## Figure: `fig_qpu_quality_vs_budget_table_b.png`

**Caption:** Quality-versus-budget tradeoff for direct-QPU branch variants on the practical family. The x-axis reports mean QPU submissions per bank, and the y-axis reports composite verified quality (`accepted + reduced - unsat`). Direct QPU is the weakest baseline. Chain-aware shaping improves the operating point, with `c=1` and greedy occupying lower-budget regions and `c=2` providing a higher-quality but higher-cost branch reference.

## Figure: `fig_qpu_degradation_timeline_table_c.png`

**Caption:** Degradation timeline across tiers (`A1 easy -> A1 mixed -> A1 hard-small -> A2 near-oracle -> A2 overlap -> practical promoted`), with practical-stage quantum method markers. The curve shows SA acceptance trends across structural difficulty tiers. Practical-stage markers compare direct QPU, chain-aware variants, and hybrid under the same verification contract, highlighting the shift from correctness-dominated tiers to practical cost-quality tradeoffs.

## Figure: `fig_qpu_method_scorecard_heatmap.png`

**Caption:** Normalized scorecard heatmap across final methods (higher is better after metric-direction normalization). Rows summarize acceptance, reduced verification pass, unsat quality term, hamming term, and runtime term. The heatmap provides a compact multi-metric view showing that no single method dominates all objectives; instead, methods occupy distinct quality-cost roles.

## Figure: `fig_qpu_all_method_pareto.png`

**Caption:** Pareto-style view of composite verified quality versus runtime per bank across all final methods (`direct`, chain-aware variants, hybrid, and SA). This figure emphasizes practical operating choices: direct QPU as negative baseline, chain-aware modes as direct-QPU improvements/variants, and hybrid as a high-quality quantum-assisted fallback with different runtime characteristics.

## Figure: `fig_qpu_postprocessing_uplift.png`

**Caption:** Composite-quality uplift from postprocessing (`post - pre`) for direct-QPU and chain-aware methods. Positive bars indicate quality improvement after applying the frozen postprocessing stack (chain repair + steepest + MQC). The plot isolates postprocessing as a causal lever and shows method-dependent uplift magnitude.

## Figure: `fig_final_quality_metrics_by_mode.png`

**Caption:** Final postprocessed quality metrics by mode: mean accepted rate, mean reduced-pass rate, and `(1 - mean full unsat rate)`. This grouped comparison gives an at-a-glance quality profile for direct QPU, chain-aware variants, and hybrid on the aligned benchmark banks.

## Figure: `fig_final_cost_metrics_by_mode.png`

**Caption:** Final postprocessed cost profile by mode using mean submissions per bank and mean runtime per bank. The figure complements quality results by making budget and wall-clock implications explicit for each method.

## Figure: `fig_final_quality_vs_runtime_frontier.png`

**Caption:** Quality-versus-runtime frontier using composite verified quality against mean runtime per bank. This frontier view summarizes final operating tradeoffs and supports the role-based hierarchy (promoted method, budget variant, explored reference, and fallback route).

## Figure: `fig_all_techniques_all_situations_heatmap.png`

**Caption:** Technique-by-situation matrix summarizing which methods were evaluated in each tier/situation and the corresponding accepted-rate values where available. The left panel shows coverage (present vs missing), and the right panel shows accepted rate, making gaps explicit when a technique was not run for a situation.

## Figure: `fig_all_techniques_all_situations_facets.png`

**Caption:** Faceted summary of key metrics across situations for each technique: accepted rate, reduced verification pass rate, full unsat rate, runtime per bank, and (where applicable) submissions per bank. Missing points indicate technique–situation combinations that were not evaluated under the current artifacts.
