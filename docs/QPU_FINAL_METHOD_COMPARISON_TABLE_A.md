# Table A: Final Method Comparison


| method                         | accepted rate | reduced verify pass | full unsat | hamming | submissions/bank | runtime/bank (s) | composite quality | role in thesis                  |
| ------------------------------ | ------------- | ------------------- | ---------- | ------- | ---------------- | ---------------- | ----------------- | ------------------------------- |
| direct_qpu                     | 0             | 0.0002              | 0.441988   |         | 2                | 0.201015         | -0.441788         | negative baseline               |
| chain_aware_c1_post_promoted   | 0.0008        | 0.0028              | 0.393943   | 8       | 4                | 0.688741         | -0.390343         | promoted direct-QPU improvement |
| chain_aware_greedy_post_budget | 0.0016        | 0.002               | 0.411      | 6       | 4                | 0.53744          | -0.4074           | budget-aware variant            |
| chain_aware_c2_post_explored   | 0.0096        | 0.0104              | 0.380424   | 3.8     | 8                | 1.18753          | -0.360424         | explored, not promoted          |
| hybrid_fallback                | 1             | 1                   | 0          | 3.2     | 1                | 3.79389          | 2                 | quantum-assisted fallback       |
| local_sa                       | 0.708333      | 0.8125              | 0.0132788  | 5.58333 |                  | 34.0867          | 1.50755           | strongest practical baseline    |
