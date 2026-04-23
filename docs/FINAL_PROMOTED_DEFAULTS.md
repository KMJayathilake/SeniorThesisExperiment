# Final Promoted Defaults (Frozen)

This page freezes exact defaults used for final reported results.

## Practical residual/QUBO defaults

- `lambda_xor = 12`
- `mu_xor = 24`
- `mu_encoding = 12`
- `bias_gamma = 0.0`
- `bias_llr_clip = 6`

## Frozen postprocessing stack

- chain repair: `minimize_energy`
- steepest descent: enabled
- MQC: enabled
- RMQC: disabled

## Method defaults by role

- **Promoted direct-QPU improvement:** `chain-aware c=1 + postprocessing`
- **Budget-aware variant:** `greedy(top_k=2) + postprocessing`
- **Explored reference:** `chain-aware c=2 + postprocessing`
- **Fallback:** `hybrid + postprocessing`

## Reproducible config references

- `configs/qpu_chain_aware_branch_post_pilot.json`
- `configs/qpu_chain_aware_greedy_post_pilot.json`
- `configs/qpu_chain_aware_branch_c2_post_pilot.json`
- `configs/qpu_hybrid_pilot_easy_subset_post.json`
