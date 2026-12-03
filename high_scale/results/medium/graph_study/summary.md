# Graph vs flat vs no memory (medium; seeds {'full_graph': [0, 1, 2, 3, 4], 'full': [0, 1, 2, 3, 4], 'no_memory': [0, 1, 2, 3, 4]})

| metric | graph | flat | none | graph - flat (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| Accepted (%) | 91.8 ± 1.5 | 91.2 ± 1.4 | 90.5 ± 1.7 | 0.6 ± 0.6 | 0.046 (0.23) |
| Completed (%) | 89.9 ± 1.0 | 89.0 ± 1.3 | 88.0 ± 1.4 | 1.0 ± 0.5 | 0.00708 |
| Completed, correct type (%) | 80.5 ± 0.2 | 79.0 ± 1.6 | 78.9 ± 0.5 | 1.5 ± 1.6 | 0.066 (0.251) |
| New types accepted (%) | 93.2 ± 4.1 | 92.8 ± 4.4 | 93.0 ± 4.0 | 0.3 ± 1.5 | 0.589 (1) |
| Accepted, phase A (%) | 98.2 ± 0.8 | 98.0 ± 0.7 | 98.1 ± 0.8 | 0.1 ± 0.4 | 0.376 |
| Accepted, phase B (%) | 92.0 ± 1.4 | 91.4 ± 1.5 | 90.8 ± 1.7 | 0.6 ± 0.6 | 0.0449 |
| Accepted, phase C (%) | 87.8 ± 3.4 | 87.0 ± 4.0 | 85.9 ± 4.3 | 0.8 ± 1.5 | 0.203 |
| Accepted, high priority (%) | 84.7 ± 2.0 | 83.7 ± 2.1 | 84.3 ± 1.9 | 1.1 ± 1.7 | 0.155 |
| Accepted, critical priority (%) | 93.8 ± 2.4 | 93.6 ± 2.0 | 93.7 ± 1.9 | 0.2 ± 0.9 | 0.532 |
| Locality violations (%) | 0.6 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.2 | 0.0 ± 0.1 | 0.288 |
| Lost after acceptance (%) | 2.0 ± 1.0 | 2.5 ± 0.9 | 2.7 ± 0.8 | -0.4 ± 0.2 | 0.00675 |
| Model calls / req | 0.124 ± 0.012 | 0.139 ± 0.016 | 0.424 ± 0.027 | -0.015 ± 0.009 | 0.0106 |
| LLM calls / req | 0.085 ± 0.012 | 0.100 ± 0.015 | 0.385 ± 0.027 | -0.015 ± 0.009 | 0.0106 (0.0633) |
| LLM calls / escalation | 0.198 ± 0.016 | 0.227 ± 0.016 | 0.881 ± 0.029 | -0.029 ± 0.018 | 0.012 |
| Escalations decided by memory (%) | 60.5 ± 2.1 | 56.7 ± 2.6 | 0.0 ± 0.0 | 3.8 ± 1.9 | 0.00508 |
| Memory: first suggestion succeeds (%) | 79.2 ± 3.0 | 79.4 ± 3.0 | n/a | -0.3 ± 1.4 | 0.644 (1) |
| Memory: any suggestion succeeds (%) | 79.1 ± 3.4 | 79.2 ± 3.3 | n/a | -0.1 ± 1.2 | 0.777 |
| Memory suggestions tried / 100 esc. | 78.7 ± 2.0 | 70.3 ± 3.0 | n/a | 8.442 ± 2.838 | 0.00117 |
| Tokens / req | 128.7 ± 15.9 | 136.5 ± 19.5 | 320.1 ± 21.6 | -7.824 ± 10.621 | 0.11 |
| Setup latency mean (ms) | 79.1 ± 7.8 | 82.6 ± 9.8 | 219.8 ± 18.5 | -3.474 ± 3.769 | 0.0627 (0.251) |
| Setup latency p95 (ms) | 612.0 ± 12.0 | 615.7 ± 13.8 | 695.9 ± 6.8 | -3.706 ± 3.613 | 0.0465 |
| Pre-emptions / 100 req | 13.7 ± 1.8 | 13.9 ± 1.9 | 11.6 ± 1.2 | -0.220 ± 0.479 | 0.271 |
| Degradations / 100 req | 8.277 ± 1.217 | 8.370 ± 1.545 | 10.0 ± 1.4 | -0.093 ± 0.380 | 0.532 |
| Cross-zone placements (%) | 15.7 ± 1.2 | 16.3 ± 1.0 | 14.3 ± 0.8 | -0.6 ± 1.0 | 0.169 |
| Graph lookup (ms, mean) | 0.248 ± 0.009 | n/a | n/a |  |  |
| Graph nodes at end | 102.0 ± 0.9 | n/a | n/a |  |  |
| Graph edges at end | 489.8 ± 27.0 | n/a | n/a |  |  |

## Graph decision trace (graph fast-path placements, all seeds)

| what decided | share |
|---|---|
| direct | 48.0% |
| nearby_origin | 46.5% |
| similar_type | 5.4% |
| fail_penalty_changed_choice | 407 placements |
| rtt_penalty_changed_choice | 238 placements |

## Graph edges at end of run (mean per seed)

| relation | edges |
|---|---|
| HAS_CTX | 80 |
| NEAR | 90 |
| PREEMPTED | 27 |
| PREFERS | 4 |
| ROUTED_TO | 285 |
| SIMILAR_TO | 4 |
