# Chain-aware cost vs quality

Composite quality (same for all modes): mean accept + mean reduced pass − mean full unsat (higher is better).
Cost-normalized proxies: composite ÷ mean QPU submissions per bank, and composite ÷ mean QPU seconds per bank.
Primary bar for new methods is **vs chain-aware c=1** (and vs c=2 on cost), not only vs direct QPU.
Rows are aligned on the same bank IDs before aggregation when alignment is enabled.

| mode | mean accept | mean reduced | mean unsat | mean Hamming | subs/bank | s/bank | composite | q/sub | q/s | banks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct_qpu | 0 | 0.0002 | 0.441988 |  | 2 | 0.201015 | -0.441788 | -0.220894 | -2.19779 | 5 |
| chain_aware_c1 | 0.0008 | 0.0028 | 0.393943 | 8 | 4 | 0.688741 | -0.390343 | -0.0975857 | -0.566748 | 5 |
| chain_aware_c2 | 0.0096 | 0.0104 | 0.380424 | 3.8 | 8 | 1.18753 | -0.360424 | -0.045053 | -0.303508 | 5 |
| chain_aware_greedy | 0.0016 | 0.002 | 0.411 | 6 | 4 | 0.53744 | -0.4074 | -0.10185 | -0.758038 | 5 |
