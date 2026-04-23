# Chain-aware cost vs quality

Composite quality (same for all modes): mean accept + mean reduced pass − mean full unsat (higher is better).
Cost-normalized proxies: composite ÷ mean QPU submissions per bank, and composite ÷ mean QPU seconds per bank.
Primary bar for new methods is **vs chain-aware c=1** (and vs c=2 on cost), not only vs direct QPU.
Rows are aligned on the same bank IDs before aggregation when alignment is enabled.
When composite values are negative, cost-normalized proxy rankings should be read as secondary context; rely on the
raw means (accepted, reduced, unsat), submissions/bank, and runtime/bank as primary evidence.

| mode | mean accept | mean reduced | mean unsat | mean Hamming | subs/bank | s/bank | composite | q/sub | q/s | banks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct_qpu | 0 | 0.0002 | 0.441988 |  | 2 | 0.201015 | -0.441788 | -0.220894 | -2.19779 | 5 |
| chain_aware_c1 | 0.0088 | 0.014 | 0.36019 | 4.5 | 4 | 0.426923 | -0.33739 | -0.0843476 | -0.790284 | 5 |
| chain_aware_c2 | 0.004 | 0.0056 | 0.414176 | 3 | 8 | 1.02657 | -0.404576 | -0.050572 | -0.394105 | 5 |
| chain_aware_greedy | 0.0004 | 0.0232 | 0.345948 | 3 | 4 | 0.568625 | -0.322348 | -0.0805869 | -0.566889 | 5 |
