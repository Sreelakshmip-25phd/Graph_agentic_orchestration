# Graph vs flat vs no memory (twoday; seeds {'full_graph': [0, 1, 2, 3, 4], 'full': [0, 1, 2, 3, 4], 'no_memory': [0, 1, 2, 3, 4]})

| metric | graph | flat | none | graph - flat (95% CI) | p (Holm) |
|---|---|---|---|---|---|
| Accepted (%) | 92.5 ± 0.9 | 91.8 ± 0.9 | 91.2 ± 1.0 | 0.7 ± 0.3 | 0.00411 (0.0247) |
| Completed (%) | 90.8 ± 0.9 | 89.9 ± 0.9 | 88.9 ± 1.0 | 1.0 ± 0.3 | 0.000873 |
| Completed, correct type (%) | 79.1 ± 0.3 | 77.8 ± 1.2 | 77.4 ± 0.6 | 1.3 ± 1.0 | 0.0226 (0.0903) |
| New types accepted (%) | 96.5 ± 1.7 | 96.4 ± 1.8 | 96.4 ± 1.5 | 0.1 ± 0.8 | 0.749 (1) |
| Accepted, phase A (%) | 98.0 ± 0.7 | 97.9 ± 0.6 | 97.8 ± 0.7 | 0.1 ± 0.2 | 0.226 |
| Accepted, phase B (%) | 92.4 ± 1.1 | 91.8 ± 1.3 | 91.0 ± 1.3 | 0.6 ± 0.5 | 0.0196 |
| Accepted, phase C (%) | 89.3 ± 1.9 | 88.3 ± 2.6 | 87.5 ± 2.3 | 1.0 ± 1.0 | 0.0515 |
| Accepted, high priority (%) | 84.2 ± 1.0 | 83.1 ± 1.5 | 84.0 ± 1.4 | 1.1 ± 1.1 | 0.0541 |
| Accepted, critical priority (%) | 95.8 ± 1.2 | 95.8 ± 1.0 | 95.9 ± 0.8 | -0.0 ± 0.7 | 0.895 |
| Locality violations (%) | 0.7 ± 0.2 | 0.5 ± 0.1 | 0.7 ± 0.1 | 0.1 ± 0.1 | 0.00728 |
| Lost after acceptance (%) | 1.7 ± 0.5 | 2.1 ± 0.5 | 2.5 ± 0.5 | -0.4 ± 0.1 | 0.00111 |
| Model calls / req | 0.114 ± 0.007 | 0.125 ± 0.009 | 0.441 ± 0.023 | -0.011 ± 0.006 | 0.00857 |
| LLM calls / req | 0.087 ± 0.007 | 0.098 ± 0.008 | 0.414 ± 0.023 | -0.011 ± 0.006 | 0.00857 (0.0429) |
| LLM calls / escalation | 0.199 ± 0.010 | 0.217 ± 0.007 | 0.917 ± 0.016 | -0.018 ± 0.010 | 0.00726 |
| Escalations decided by memory (%) | 62.6 ± 1.5 | 59.9 ± 1.7 | 0.0 ± 0.0 | 2.7 ± 1.3 | 0.00448 |
| Memory: first suggestion succeeds (%) | 80.2 ± 1.7 | 80.1 ± 1.7 | n/a | 0.2 ± 1.5 | 0.778 (1) |
| Memory: any suggestion succeeds (%) | 80.3 ± 1.9 | 80.0 ± 1.8 | n/a | 0.3 ± 1.4 | 0.568 |
| Memory suggestions tried / 100 esc. | 80.8 ± 1.8 | 73.7 ± 1.4 | n/a | 7.095 ± 1.672 | 0.000297 |
| Escalated: completed, correct type (%) | 70.1 ± 1.5 | 68.5 ± 1.7 | 66.7 ± 1.8 | 1.7 ± 0.3 | 0.000178 |
| Escalated: accepted (%) | 81.7 ± 1.9 | 80.5 ± 1.3 | 78.6 ± 1.6 | 1.2 ± 0.9 | 0.0169 |
| Tokens / req | 123.4 ± 10.1 | 129.1 ± 10.8 | 339.6 ± 19.3 | -5.725 ± 7.404 | 0.0983 |
| Tokens / escalation | 261.5 ± 15.5 | 266.1 ± 9.9 | 738.4 ± 13.7 | -4.562 ± 13.061 | 0.387 |
| LLM prompt tokens / call | 1212.0 ± 19.3 | 1138.3 ± 8.3 | 753.4 ± 2.9 | 73.7 ± 14.3 | 0.000139 |
| Rule-authoring tokens / req | 0.139 ± 0.094 | 0.048 ± 0.011 | 0.000 ± 0.000 | 0.091 ± 0.100 | 0.0653 |
| Setup latency mean (ms) | 80.5 ± 4.9 | 81.5 ± 5.6 | 231.4 ± 13.1 | -1.032 ± 2.949 | 0.386 (1) |
| Setup latency p95 (ms) | 616.7 ± 6.3 | 618.9 ± 6.6 | 700.4 ± 2.1 | -2.205 ± 4.197 | 0.218 |
| Setup latency p99 (ms) | 713.3 ± 3.5 | 715.9 ± 7.8 | 752.1 ± 4.4 | -2.531 ± 8.615 | 0.46 |
| Escalated: setup latency mean (ms) | 200.9 ± 4.6 | 201.9 ± 5.2 | 630.9 ± 0.5 | -1.032 ± 5.882 | 0.652 |
| Escalated: setup latency p95 (ms) | 676.7 ± 7.3 | 678.0 ± 2.5 | 733.4 ± 0.4 | -1.248 ± 6.671 | 0.631 |
| Escalated: setup latency p99 (ms) | 749.7 ± 2.8 | 756.8 ± 5.0 | 811.1 ± 3.1 | -7.038 ± 5.171 | 0.0195 |
| Escalated: decision latency p95 (ms) | 576.7 ± 4.3 | 577.8 ± 2.6 | 648.2 ± 1.7 | -1.057 ± 5.307 | 0.61 |
| Esc. decided by memory, first 300 esc. (%) | 53.0 ± 4.8 | 55.7 ± 3.8 | 0.0 ± 0.0 | -2.7 ± 4.5 | 0.166 |
| Esc. decided by memory, after 300 esc. (%) | 63.3 ± 1.4 | 60.2 ± 1.8 | 0.0 ± 0.0 | 3.1 ± 1.4 | 0.0034 |
| LLM calls / escalation, first 300 esc. | 0.252 ± 0.065 | 0.235 ± 0.065 | 0.935 ± 0.100 | 0.017 ± 0.035 | 0.242 |
| LLM calls / escalation, after 300 esc. | 0.196 ± 0.010 | 0.216 ± 0.004 | 0.916 ± 0.015 | -0.020 ± 0.011 | 0.00752 |
| Memory size at end (graph: routes, flat: cases) | 330.0 ± 14.3 | 2483.2 ± 111.7 | 0.000 ± 0.000 |  |  |
| Memory: failed tries / 100 esc. | 15.9 ± 1.7 | 14.7 ± 1.4 | 0.000 ± 0.000 | 1.173 ± 1.283 | 0.064 |
| Memory lookup (ms, mean) | 0.209 ± 0.004 | 0.098 ± 0.004 | n/a | 0.111 ± 0.004 | 1.01e-07 |
| Memory lookup (ms, p95) | 0.518 ± 0.019 | 0.299 ± 0.014 | n/a | 0.219 ± 0.014 | 1.45e-06 |
| Memory overhead / escalation (ms) | 5.274 ± 0.399 | 4.983 ± 0.522 | 0.000 ± 0.000 | 0.291 ± 0.559 | 0.222 |
| Memory overhead share of setup latency (%) | 1.4 ± 0.1 | 1.1 ± 0.1 | 0.0 ± 0.0 | 0.3 ± 0.2 | 0.00548 |
| Pre-emptions / 100 req | 15.0 ± 1.3 | 15.2 ± 1.2 | 13.0 ± 1.0 | -0.198 ± 0.334 | 0.175 |
| Degradations / 100 req | 8.457 ± 1.169 | 8.908 ± 1.143 | 10.3 ± 0.8 | -0.452 ± 0.397 | 0.0343 |
| Cross-zone placements (%) | 16.3 ± 0.8 | 16.6 ± 1.2 | 14.9 ± 0.4 | -0.3 ± 1.1 | 0.501 |
| Graph lookup (ms, mean) | 0.246 ± 0.008 | n/a | n/a |  |  |
| Graph nodes at end | 102.2 ± 0.6 | n/a | n/a |  |  |
| Graph edges at end | 537.6 ± 14.2 | n/a | n/a |  |  |

## Graph decision trace (graph fast-path placements, all seeds)

| what decided | share |
|---|---|
| direct | 46.3% |
| nearby_origin | 48.7% |
| similar_type | 5.0% |
| fail_penalty_changed_choice | 689 placements |
| rtt_penalty_changed_choice | 418 placements |

## Graph edges at end of run (mean per seed)

| relation | edges |
|---|---|
| HAS_CTX | 80 |
| NEAR | 90 |
| PREEMPTED | 30 |
| PREFERS | 4 |
| ROUTED_TO | 330 |
| SIMILAR_TO | 4 |

## Results by case type (requests of each kind; same requests in every system)

### Service-type group

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| core | 7455 | accepted | 91.9 ± 0.7 | 91.3 ± 0.8 | 91.5 ± 0.8 | 0.6 ± 0.6 | 0.05 |
| core | 7455 | completed, correct type | 84.4 ± 1.4 | 83.1 ± 1.7 | 84.1 ± 1.2 | 1.4 ± 1.7 | 0.0857 |
| core | 7455 | escalated: accepted | 75.9 ± 1.8 | 74.4 ± 0.9 | 74.7 ± 1.5 | 1.5 ± 2.0 | 0.109 |
| core | 7455 | LLM calls / escalation | 0.165 ± 0.009 | 0.148 ± 0.008 | 0.813 ± 0.016 | 0.017 ± 0.005 | 0.00101 |
| core | 7455 | esc. decided by memory | 59.5 ± 1.6 | 59.6 ± 1.2 | n/a | -0.0 ± 2.3 | 0.981 |
| core | 7455 | setup p95 (ms) | 573.8 ± 22.3 | 470.7 ± 136.7 | 677.2 ± 9.7 | 103.1 ± 117.9 | 0.0722 |
| introduced_later | 3288 | accepted | 92.3 ± 1.9 | 91.3 ± 1.5 | 88.4 ± 1.8 | 1.0 ± 0.6 | 0.00862 |
| introduced_later | 3288 | completed, correct type | 82.2 ± 2.6 | 80.7 ± 2.3 | 76.9 ± 2.6 | 1.6 ± 0.5 | 0.00102 |
| introduced_later | 3288 | escalated: accepted | 87.3 ± 2.8 | 86.1 ± 2.1 | 81.1 ± 2.2 | 1.3 ± 1.1 | 0.0313 |
| introduced_later | 3288 | LLM calls / escalation | 0.236 ± 0.020 | 0.309 ± 0.016 | 1.046 ± 0.028 | -0.074 ± 0.016 | 0.000192 |
| introduced_later | 3288 | esc. decided by memory | 65.7 ± 3.6 | 58.1 ± 3.1 | n/a | 7.6 ± 1.8 | 0.000283 |
| introduced_later | 3288 | setup p95 (ms) | 645.1 ± 6.0 | 652.3 ± 6.2 | 720.1 ± 2.0 | -7.262 ± 7.859 | 0.0623 |
| new | 1257 | accepted | 96.5 ± 1.7 | 96.4 ± 1.8 | 96.4 ± 1.5 | 0.1 ± 0.8 | 0.749 |
| new | 1257 | completed, correct type | 39.1 ± 3.9 | 39.1 ± 4.1 | 39.1 ± 4.2 | -0.0 ± 0.8 | 0.906 |
| new | 1257 | escalated: accepted | 89.9 ± 4.4 | 89.8 ± 4.3 | 89.4 ± 4.2 | 0.2 ± 2.3 | 0.856 |
| new | 1257 | LLM calls / escalation | 0.233 ± 0.037 | 0.188 ± 0.014 | 0.913 ± 0.042 | 0.045 ± 0.035 | 0.024 |
| new | 1257 | esc. decided by memory | 66.6 ± 2.0 | 70.6 ± 3.7 | n/a | -4.0 ± 3.7 | 0.0372 |
| new | 1257 | setup p95 (ms) | 613.3 ± 15.8 | 595.3 ± 57.7 | 683.2 ± 11.4 | 18.1 ± 55.7 | 0.419 |

### Latency class

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| realtime | 2955 | accepted | 92.3 ± 1.0 | 92.1 ± 0.9 | 92.4 ± 0.9 | 0.2 ± 0.5 | 0.282 |
| realtime | 2955 | completed, correct type | 80.4 ± 1.7 | 80.1 ± 1.9 | 80.4 ± 2.0 | 0.3 ± 0.9 | 0.387 |
| realtime | 2955 | escalated: accepted | 83.0 ± 1.4 | 83.0 ± 0.9 | 83.3 ± 1.2 | 0.1 ± 0.8 | 0.818 |
| realtime | 2955 | LLM calls / escalation | 0.269 ± 0.029 | 0.211 ± 0.005 | 0.860 ± 0.011 | 0.058 ± 0.025 | 0.00319 |
| realtime | 2955 | esc. decided by memory | 56.9 ± 1.9 | 62.0 ± 0.7 | n/a | -5.1 ± 1.8 | 0.00154 |
| realtime | 2955 | setup p95 (ms) | 647.8 ± 4.1 | 642.7 ± 7.3 | 699.1 ± 6.2 | 5.151 ± 5.787 | 0.0689 |
| interactive | 5878 | accepted | 90.9 ± 0.9 | 90.1 ± 0.9 | 89.8 ± 1.0 | 0.8 ± 0.5 | 0.0114 |
| interactive | 5878 | completed, correct type | 77.8 ± 0.9 | 76.4 ± 1.2 | 75.9 ± 1.1 | 1.4 ± 0.6 | 0.00279 |
| interactive | 5878 | escalated: accepted | 78.0 ± 1.9 | 76.3 ± 1.1 | 75.2 ± 1.4 | 1.7 ± 1.5 | 0.0378 |
| interactive | 5878 | LLM calls / escalation | 0.163 ± 0.010 | 0.175 ± 0.011 | 0.849 ± 0.018 | -0.011 ± 0.003 | 0.000624 |
| interactive | 5878 | esc. decided by memory | 61.2 ± 1.5 | 58.7 ± 1.5 | n/a | 2.5 ± 2.1 | 0.0292 |
| interactive | 5878 | setup p95 (ms) | 602.1 ± 10.9 | 596.8 ± 9.5 | 699.6 ± 3.3 | 5.282 ± 6.376 | 0.0829 |
| batch | 3167 | accepted | 95.5 ± 1.0 | 94.8 ± 1.2 | 92.5 ± 1.2 | 0.7 ± 0.3 | 0.00138 |
| batch | 3167 | completed, correct type | 80.2 ± 1.5 | 78.2 ± 4.6 | 77.6 ± 1.4 | 2.0 ± 4.7 | 0.299 |
| batch | 3167 | escalated: accepted | 87.9 ± 2.7 | 86.1 ± 3.3 | 80.0 ± 3.3 | 1.8 ± 0.9 | 0.00483 |
| batch | 3167 | LLM calls / escalation | 0.194 ± 0.008 | 0.312 ± 0.014 | 1.120 ± 0.029 | -0.118 ± 0.011 | 8.59e-06 |
| batch | 3167 | esc. decided by memory | 72.1 ± 3.5 | 59.8 ± 4.2 | n/a | 12.3 ± 1.7 | 3.22e-05 |
| batch | 3167 | setup p95 (ms) | 539.4 ± 107.8 | 618.8 ± 10.6 | 701.9 ± 9.4 | -79.4 ± 98.9 | 0.0896 |

### Priority

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| low | 1884 | accepted | 98.7 ± 0.4 | 98.5 ± 0.4 | 97.8 ± 0.6 | 0.2 ± 0.5 | 0.321 |
| low | 1884 | completed, correct type | 78.4 ± 5.0 | 75.8 ± 7.0 | 78.4 ± 5.0 | 2.6 ± 7.2 | 0.374 |
| low | 1884 | escalated: accepted | 91.6 ± 1.9 | 89.7 ± 3.9 | 85.4 ± 2.8 | 1.9 ± 4.5 | 0.316 |
| low | 1884 | LLM calls / escalation | 0.141 ± 0.041 | 0.248 ± 0.040 | 1.210 ± 0.108 | -0.108 ± 0.017 | 6.15e-05 |
| low | 1884 | esc. decided by memory | 79.3 ± 4.4 | 68.4 ± 5.5 | n/a | 10.9 ± 5.6 | 0.00569 |
| low | 1884 | setup p95 (ms) | 95.3 ± 9.1 | 97.9 ± 15.9 | 645.0 ± 9.0 | -2.574 ± 10.780 | 0.544 |
| normal | 4760 | accepted | 95.2 ± 1.3 | 94.5 ± 1.0 | 92.4 ± 1.2 | 0.7 ± 0.3 | 0.004 |
| normal | 4760 | completed, correct type | 79.9 ± 2.0 | 78.8 ± 1.8 | 76.2 ± 2.0 | 1.1 ± 0.3 | 0.000406 |
| normal | 4760 | escalated: accepted | 88.7 ± 2.7 | 87.2 ± 2.1 | 82.3 ± 2.2 | 1.6 ± 0.9 | 0.00948 |
| normal | 4760 | LLM calls / escalation | 0.183 ± 0.017 | 0.267 ± 0.015 | 1.061 ± 0.029 | -0.085 ± 0.010 | 1.62e-05 |
| normal | 4760 | esc. decided by memory | 71.5 ± 3.2 | 62.5 ± 3.2 | n/a | 9.0 ± 1.2 | 3.15e-05 |
| normal | 4760 | setup p95 (ms) | 589.9 ± 12.6 | 616.8 ± 9.0 | 710.2 ± 2.4 | -26.9 ± 7.2 | 0.000497 |
| high | 3682 | accepted | 84.2 ± 1.0 | 83.1 ± 1.5 | 84.0 ± 1.4 | 1.1 ± 1.1 | 0.0541 |
| high | 3682 | completed, correct type | 79.6 ± 0.5 | 78.1 ± 1.5 | 79.0 ± 1.0 | 1.5 ± 1.1 | 0.0211 |
| high | 3682 | escalated: accepted | 69.5 ± 2.2 | 68.1 ± 1.5 | 69.2 ± 2.2 | 1.4 ± 1.8 | 0.1 |
| high | 3682 | LLM calls / escalation | 0.187 ± 0.012 | 0.150 ± 0.010 | 0.719 ± 0.017 | 0.037 ± 0.004 | 1.09e-05 |
| high | 3682 | esc. decided by memory | 51.3 ± 1.3 | 53.4 ± 1.1 | n/a | -2.1 ± 1.5 | 0.0179 |
| high | 3682 | setup p95 (ms) | 642.1 ± 6.8 | 632.3 ± 5.7 | 701.7 ± 5.8 | 9.788 ± 6.693 | 0.0153 |
| critical | 1674 | accepted | 95.8 ± 1.2 | 95.8 ± 1.0 | 95.9 ± 0.8 | -0.0 ± 0.7 | 0.895 |
| critical | 1674 | completed, correct type | 76.4 ± 3.0 | 76.4 ± 3.4 | 76.6 ± 3.2 | -0.1 ± 0.9 | 0.884 |
| critical | 1674 | escalated: accepted | 90.3 ± 2.3 | 90.6 ± 1.8 | 90.4 ± 1.7 | -0.3 ± 1.7 | 0.659 |
| critical | 1674 | LLM calls / escalation | 0.301 ± 0.036 | 0.244 ± 0.005 | 0.927 ± 0.020 | 0.058 ± 0.036 | 0.0109 |
| critical | 1674 | esc. decided by memory | 61.1 ± 2.7 | 66.4 ± 1.8 | n/a | -5.3 ± 3.1 | 0.00957 |
| critical | 1674 | setup p95 (ms) | 648.4 ± 5.8 | 648.7 ± 9.4 | 699.1 ± 11.1 | -0.339 ± 6.870 | 0.898 |

### Case familiarity

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| repeat | 11550 | accepted | 92.3 ± 1.0 | 91.6 ± 0.9 | 90.9 ± 1.0 | 0.7 ± 0.3 | 0.0044 |
| repeat | 11550 | completed, correct type | 79.4 ± 0.3 | 78.1 ± 1.1 | 77.7 ± 0.6 | 1.3 ± 0.9 | 0.0193 |
| repeat | 11550 | escalated: accepted | 81.5 ± 1.8 | 80.3 ± 1.3 | 78.4 ± 1.6 | 1.2 ± 0.9 | 0.0171 |
| repeat | 11550 | LLM calls / escalation | 0.197 ± 0.010 | 0.215 ± 0.006 | 0.915 ± 0.016 | -0.018 ± 0.009 | 0.00561 |
| repeat | 11550 | esc. decided by memory | 62.8 ± 1.4 | 60.0 ± 1.6 | n/a | 2.8 ± 1.3 | 0.00367 |
| repeat | 11550 | setup p95 (ms) | 617.5 ± 5.9 | 619.7 ± 6.1 | 700.8 ± 2.0 | -2.177 ± 4.336 | 0.236 |
| rare | 360 | accepted | 97.6 ± 0.5 | 97.4 ± 0.6 | 96.9 ± 0.7 | 0.2 ± 0.8 | 0.607 |
| rare | 360 | completed, correct type | 71.0 ± 2.6 | 69.6 ± 4.4 | 69.9 ± 2.4 | 1.4 ± 2.6 | 0.214 |
| rare | 360 | escalated: accepted | 90.2 ± 2.5 | 89.3 ± 4.3 | 86.8 ± 3.3 | 0.9 ± 4.8 | 0.638 |
| rare | 360 | LLM calls / escalation | 0.290 ± 0.066 | 0.302 ± 0.076 | 0.975 ± 0.109 | -0.012 ± 0.085 | 0.711 |
| rare | 360 | esc. decided by memory | 58.6 ± 3.4 | 59.3 ± 5.9 | n/a | -0.6 ± 6.7 | 0.808 |
| rare | 360 | setup p95 (ms) | 569.4 ± 72.6 | 544.3 ± 157.5 | 668.5 ± 19.3 | 25.1 ± 166.1 | 0.696 |
| new_origin | 81 | accepted | 98.0 ± 1.7 | 97.8 ± 2.0 | 97.8 ± 2.3 | 0.2 ± 1.7 | 0.704 |
| new_origin | 81 | completed, correct type | 70.4 ± 3.1 | 70.6 ± 2.9 | 71.1 ± 2.6 | -0.2 ± 1.7 | 0.704 |
| new_origin | 81 | escalated: accepted | 89.5 ± 10.7 | 89.5 ± 9.7 | 90.5 ± 7.9 | 0.0 ± 8.4 | 0.997 |
| new_origin | 81 | LLM calls / escalation | 0.352 ± 0.109 | 0.342 ± 0.074 | 1.035 ± 0.041 | 0.010 ± 0.133 | 0.842 |
| new_origin | 81 | esc. decided by memory | 40.4 ± 11.8 | 44.9 ± 4.5 | n/a | -4.6 ± 11.4 | 0.33 |
| new_origin | 81 | setup p95 (ms) | 523.2 ± 164.3 | 523.8 ± 148.9 | 712.3 ± 70.1 | -0.616 ± 146.226 | 0.991 |
| new_type | 9 | accepted | 97.8 ± 6.2 | 95.6 ± 7.6 | 97.8 ± 6.2 | 2.2 ± 6.2 | 0.374 |
| new_type | 9 | completed, correct type | 71.1 ± 7.6 | 71.1 ± 7.6 | 68.9 ± 6.2 | 0.0 ± 0.0 | 1 |
| new_type | 9 | escalated: accepted | 75.0 ± 79.6 | 70.0 ± 55.5 | 75.0 ± 79.6 | 12.5 ± 100.1 | 0.718 |
| new_type | 9 | LLM calls / escalation | 0.083 ± 0.265 | 0.300 ± 0.555 | 0.750 ± 0.796 | -0.042 ± 0.133 | 0.391 |
| new_type | 9 | esc. decided by memory | 58.3 ± 79.6 | 30.0 ± 55.5 | n/a | 20.8 ± 100.1 | 0.555 |
| new_type | 9 | setup p95 (ms) | 410.5 ± 193.7 | 467.5 ± 224.1 | 585.5 ± 316.1 | -57.0 ± 199.3 | 0.472 |

Familiarity: how often the same (service type, origin zone) arrived before in the workload: repeat >= 5, rare 1-4, new_origin = type seen only from other zones, new_type = first request of its type.

## Results as load rises

### Hourly arrivals (quartile of the day's hours)

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| q1 | 1545 | accepted | 98.2 ± 0.5 | 98.2 ± 0.5 | 98.0 ± 0.5 | -0.0 ± 0.2 | 0.723 |
| q1 | 1545 | completed, correct type | 89.3 ± 1.2 | 88.3 ± 1.1 | 89.0 ± 1.0 | 0.9 ± 2.1 | 0.287 |
| q1 | 1545 | escalated: accepted | 81.9 ± 4.8 | 81.2 ± 6.4 | 81.1 ± 6.9 | 0.7 ± 1.8 | 0.349 |
| q1 | 1545 | LLM calls / escalation | 0.220 ± 0.051 | 0.115 ± 0.016 | 0.897 ± 0.109 | 0.105 ± 0.061 | 0.00909 |
| q1 | 1545 | esc. decided by memory | 59.3 ± 10.0 | 69.4 ± 5.6 | n/a | -10.0 ± 6.2 | 0.011 |
| q1 | 1545 | setup p95 (ms) | 92.0 ± 18.4 | 83.9 ± 11.5 | 609.7 ± 59.7 | 8.047 ± 9.052 | 0.0691 |
| q2 | 2873 | accepted | 93.7 ± 1.3 | 92.7 ± 2.3 | 92.6 ± 2.2 | 1.0 ± 1.4 | 0.109 |
| q2 | 2873 | completed, correct type | 80.5 ± 1.3 | 78.8 ± 1.7 | 79.0 ± 2.1 | 1.7 ± 1.5 | 0.0398 |
| q2 | 2873 | escalated: accepted | 82.7 ± 2.5 | 80.6 ± 4.1 | 79.9 ± 4.0 | 2.2 ± 2.9 | 0.102 |
| q2 | 2873 | LLM calls / escalation | 0.190 ± 0.022 | 0.185 ± 0.014 | 0.910 ± 0.031 | 0.005 ± 0.014 | 0.336 |
| q2 | 2873 | esc. decided by memory | 64.0 ± 4.0 | 62.8 ± 4.9 | n/a | 1.1 ± 2.9 | 0.355 |
| q2 | 2873 | setup p95 (ms) | 602.4 ± 16.4 | 544.3 ± 149.6 | 689.8 ± 12.2 | 58.1 ± 142.9 | 0.322 |
| q3 | 3627 | accepted | 91.0 ± 2.3 | 90.6 ± 2.3 | 89.7 ± 2.5 | 0.4 ± 0.4 | 0.0689 |
| q3 | 3627 | completed, correct type | 76.4 ± 2.3 | 75.6 ± 2.7 | 74.8 ± 2.4 | 0.8 ± 0.8 | 0.0445 |
| q3 | 3627 | escalated: accepted | 80.5 ± 3.3 | 79.8 ± 2.9 | 77.8 ± 3.6 | 0.7 ± 0.8 | 0.0895 |
| q3 | 3627 | LLM calls / escalation | 0.191 ± 0.027 | 0.207 ± 0.020 | 0.914 ± 0.039 | -0.015 ± 0.027 | 0.196 |
| q3 | 3627 | esc. decided by memory | 62.3 ± 2.6 | 60.2 ± 3.5 | n/a | 2.1 ± 2.5 | 0.0791 |
| q3 | 3627 | setup p95 (ms) | 618.6 ± 18.1 | 621.7 ± 19.9 | 704.1 ± 7.4 | -3.119 ± 14.871 | 0.592 |
| q4 | 3955 | accepted | 90.6 ± 1.1 | 89.7 ± 1.6 | 88.7 ± 1.8 | 0.9 ± 0.7 | 0.019 |
| q4 | 3955 | completed, correct type | 76.5 ± 1.6 | 74.9 ± 2.7 | 74.2 ± 1.9 | 1.6 ± 1.2 | 0.0212 |
| q4 | 3955 | escalated: accepted | 82.2 ± 1.8 | 81.0 ± 1.9 | 78.4 ± 2.4 | 1.2 ± 1.1 | 0.0418 |
| q4 | 3955 | LLM calls / escalation | 0.208 ± 0.009 | 0.248 ± 0.008 | 0.925 ± 0.029 | -0.040 ± 0.004 | 8.45e-06 |
| q4 | 3955 | esc. decided by memory | 62.6 ± 2.9 | 57.7 ± 2.7 | n/a | 4.9 ± 1.7 | 0.00144 |
| q4 | 3955 | setup p95 (ms) | 637.7 ± 9.6 | 641.3 ± 5.7 | 711.4 ± 2.7 | -3.680 ± 5.655 | 0.145 |

### Cluster utilisation at arrival

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| lt50 | 862 | accepted | 98.3 ± 0.9 | 98.2 ± 0.9 | 98.3 ± 0.9 | 0.1 ± 0.4 | 0.49 |
| lt50 | 862 | completed, correct type | 96.1 ± 1.5 | 94.3 ± 3.1 | 95.9 ± 1.6 | 1.7 ± 3.8 | 0.272 |
| lt50 | 862 | escalated: accepted | 51.7 ± 12.9 | 45.9 ± 16.5 | 49.6 ± 14.7 | 5.8 ± 12.9 | 0.281 |
| lt50 | 862 | LLM calls / escalation | 0.263 ± 0.150 | 0.222 ± 0.152 | 0.504 ± 0.130 | 0.041 ± 0.051 | 0.0865 |
| lt50 | 862 | esc. decided by memory | 19.3 ± 13.7 | 17.7 ± 11.8 | n/a | 1.6 ± 13.2 | 0.76 |
| lt50 | 862 | setup p95 (ms) | 26.2 ± 42.2 | 11.0 ± 0.1 | 62.0 ± 141.6 | 15.2 ± 42.1 | 0.373 |
| 50_70 | 702 | accepted | 97.6 ± 1.4 | 97.5 ± 1.2 | 97.6 ± 1.4 | 0.1 ± 0.5 | 0.678 |
| 50_70 | 702 | completed, correct type | 88.9 ± 3.9 | 87.2 ± 4.0 | 88.8 ± 4.5 | 1.7 ± 3.4 | 0.224 |
| 50_70 | 702 | escalated: accepted | 74.8 ± 12.8 | 75.5 ± 7.7 | 75.0 ± 14.5 | -0.6 ± 5.6 | 0.765 |
| 50_70 | 702 | LLM calls / escalation | 0.176 ± 0.074 | 0.126 ± 0.028 | 0.801 ± 0.202 | 0.049 ± 0.055 | 0.0686 |
| 50_70 | 702 | esc. decided by memory | 53.0 ± 9.5 | 60.3 ± 7.5 | n/a | -7.2 ± 9.1 | 0.0925 |
| 50_70 | 702 | setup p95 (ms) | 86.0 ± 1.7 | 81.9 ± 3.8 | 596.4 ± 52.6 | 4.145 ± 3.745 | 0.0372 |
| 70_85 | 2061 | accepted | 97.6 ± 0.8 | 97.4 ± 0.6 | 97.2 ± 0.6 | 0.2 ± 0.6 | 0.37 |
| 70_85 | 2061 | completed, correct type | 83.3 ± 3.0 | 82.5 ± 3.8 | 82.3 ± 2.9 | 0.8 ± 1.7 | 0.245 |
| 70_85 | 2061 | escalated: accepted | 87.6 ± 3.8 | 86.8 ± 2.7 | 87.3 ± 3.2 | 0.8 ± 1.9 | 0.305 |
| 70_85 | 2061 | LLM calls / escalation | 0.210 ± 0.008 | 0.153 ± 0.033 | 1.032 ± 0.050 | 0.058 ± 0.037 | 0.0131 |
| 70_85 | 2061 | esc. decided by memory | 66.1 ± 3.3 | 74.0 ± 5.0 | n/a | -7.8 ± 4.1 | 0.00623 |
| 70_85 | 2061 | setup p95 (ms) | 102.1 ± 13.8 | 89.1 ± 2.0 | 662.0 ± 9.0 | 12.9 ± 13.7 | 0.0582 |
| ge85 | 8374 | accepted | 90.2 ± 1.2 | 89.4 ± 1.1 | 88.3 ± 1.4 | 0.8 ± 0.4 | 0.00394 |
| ge85 | 8374 | completed, correct type | 75.5 ± 1.2 | 74.4 ± 1.5 | 73.4 ± 1.6 | 1.2 ± 0.4 | 0.00129 |
| ge85 | 8374 | escalated: accepted | 81.5 ± 1.8 | 80.3 ± 1.4 | 77.8 ± 1.9 | 1.2 ± 0.8 | 0.0107 |
| ge85 | 8374 | LLM calls / escalation | 0.198 ± 0.010 | 0.224 ± 0.006 | 0.908 ± 0.019 | -0.025 ± 0.009 | 0.00171 |
| ge85 | 8374 | esc. decided by memory | 62.8 ± 1.5 | 59.0 ± 1.8 | n/a | 3.7 ± 1.3 | 0.00131 |
| ge85 | 8374 | setup p95 (ms) | 637.1 ± 5.2 | 637.8 ± 3.7 | 711.1 ± 1.6 | -0.789 ± 4.727 | 0.667 |

Arrival quartile: the day's 24 hours ranked by arrivals (q4 = the six busiest hours; identical in every system). Utilisation band: mean zone utilisation at arrival (depends on the system's own placements).

## Warm start: by escalations handled so far

| escalations | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|
| 0-100 | LLM calls / escalation | 0.194 ± 0.086 | 0.158 ± 0.074 | 0.736 ± 0.174 | 0.036 ± 0.044 | 0.0834 |
| 0-100 | esc. decided by memory | 44.8 ± 5.8 | 46.8 ± 4.0 | n/a | -2.0 ± 5.5 | 0.368 |
| 0-100 | escalated: accepted | 68.2 ± 10.7 | 66.6 ± 9.5 | 67.2 ± 11.6 | 1.6 ± 5.4 | 0.456 |
| 100-300 | LLM calls / escalation | 0.281 ± 0.066 | 0.273 ± 0.064 | 1.035 ± 0.067 | 0.008 ± 0.039 | 0.603 |
| 100-300 | esc. decided by memory | 57.1 ± 6.1 | 60.2 ± 4.5 | n/a | -3.1 ± 4.7 | 0.141 |
| 100-300 | escalated: accepted | 85.9 ± 5.9 | 85.8 ± 3.8 | 85.1 ± 3.2 | 0.1 ± 3.4 | 0.94 |
| 300-1000 | LLM calls / escalation | 0.205 ± 0.023 | 0.262 ± 0.026 | 0.936 ± 0.054 | -0.057 ± 0.022 | 0.00198 |
| 300-1000 | esc. decided by memory | 63.1 ± 5.0 | 56.3 ± 4.3 | n/a | 6.9 ± 2.5 | 0.00156 |
| 300-1000 | escalated: accepted | 82.1 ± 3.4 | 81.3 ± 2.8 | 79.1 ± 3.9 | 0.9 ± 0.8 | 0.0385 |
| 1000-2000 | LLM calls / escalation | 0.184 ± 0.032 | 0.217 ± 0.025 | 0.840 ± 0.049 | -0.033 ± 0.031 | 0.0423 |
| 1000-2000 | esc. decided by memory | 59.7 ± 4.1 | 55.8 ± 4.3 | n/a | 3.9 ± 2.4 | 0.0105 |
| 1000-2000 | escalated: accepted | 76.6 ± 5.2 | 76.1 ± 3.4 | 72.9 ± 5.2 | 0.5 ± 1.8 | 0.471 |
| 2000-end | LLM calls / escalation | 0.198 ± 0.010 | 0.205 ± 0.005 | 0.936 ± 0.030 | -0.008 ± 0.012 | 0.144 |
| 2000-end | esc. decided by memory | 64.5 ± 1.8 | 62.5 ± 1.5 | n/a | 2.0 ± 1.3 | 0.0131 |
| 2000-end | escalated: accepted | 83.5 ± 1.9 | 81.9 ± 1.9 | 80.3 ± 2.2 | 1.6 ± 1.1 | 0.0123 |

## Net value of the memory (per seed against the base, then mean ± 95% CI)

| quantity | graph vs none | flat vs none | graph vs flat |
|---|---|---|---|
| LLM calls saved / 1,000 req | 326.4 ± 21.0 (p 1.7e-06) | 315.9 ± 16.6 (p 7.8e-07) | 10.5 ± 6.1 (p 0.0086) |
| Tokens saved / req | 216.2 ± 16.4 (p 3.3e-06) | 210.5 ± 11.2 (p 8e-07) | 5.725 ± 7.404 (p 0.098) |
| Accepted (pp) | 1.3 ± 0.1 (p 7.6e-06) | 0.6 ± 0.3 (p 0.0063) | 0.7 ± 0.3 (p 0.0041) |
| Completed, correct type (pp) | 1.6 ± 0.3 (p 0.00012) | 0.4 ± 0.9 (p 0.35) | 1.3 ± 1.0 (p 0.023) |
| Setup latency saved, mean (ms) | 150.9 ± 9.9 (p 1.8e-06) | 149.9 ± 7.9 (p 7.8e-07) | 1.032 ± 2.949 (p 0.39) |
| Setup latency saved, p95 (ms) | 83.8 ± 5.4 (p 1.8e-06) | 81.6 ± 4.7 (p 1.1e-06) | 2.205 ± 4.197 (p 0.22) |
| Gross: LLM time avoided / req (ms) | 181.7 ± 11.7 (p 1.7e-06) | 175.9 ± 9.3 (p 7.8e-07) | 5.878 ± 3.379 (p 0.0085) |
| Cost: memory overhead / req (ms) | 2.179 ± 0.283 (p 2.8e-05) | 2.094 ± 0.304 (p 4.4e-05) | 0.085 ± 0.245 (p 0.39) |
| Net time saved / req (ms) | 179.6 ± 11.4 (p 1.6e-06) | 173.8 ± 9.2 (p 7.8e-07) | 5.793 ± 3.343 (p 0.0086) |
| Gross saving / memory overhead | 83.8 ± 6.4 | 84.8 ± 11.7 | -6.038 ± 150.657 |
| Cost: failed memory tries / 1,000 req | 84.8 ± 12.2 (p 4.2e-05) | 80.4 ± 10.2 (p 2.5e-05) | 4.433 ± 7.283 (p 0.17) |
| Cost: extra prompt tokens / LLM call | 458.5 ± 17.2 (p 2e-07) | 384.8 ± 5.7 (p 4.9e-09) | 73.7 ± 14.3 (p 0.00014) |
| Cost: rule-authoring tokens / req | 0.139 ± 0.094 (p 0.015) | 0.048 ± 0.011 (p 0.00026) | 0.091 ± 0.100 (p 0.065) |
| Cost: memory size at end (a vs b) | 330.0 ± 14.3 vs 0.000 ± 0.000 | 2483.2 ± 111.7 vs 0.000 ± 0.000 | 330.0 ± 14.3 vs 2483.2 ± 111.7 |

Gross = LLM calls avoided x the base system's mean LLM decision latency. Memory overhead = the memory lookup plus the latency of suggestions that did not fit (needs runs logged with mem_cost_logged; n/a otherwise). Net = gross - overhead. The measured setup-latency saving already includes every cost and is the check on it.

## Two-day scale study: day 1 vs day 2 (same day, same load, same resources)

### Each system per day (mean ± 95% CI over seeds)

| metric | graph day 1 | graph day 2 | flat day 1 | flat day 2 | none day 1 | none day 2 |
|---|---|---|---|---|---|---|
| LLM calls / escalation | 0.199 ± 0.016 | 0.199 ± 0.011 | 0.228 ± 0.016 | 0.207 ± 0.006 | 0.888 ± 0.031 | 0.944 ± 0.031 |
| Esc. decided by memory (pp) | 60.5 ± 2.1 | 64.7 ± 1.5 | 56.7 ± 2.6 | 62.9 ± 1.6 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Completed, correct type (pp) | 80.4 ± 0.2 | 77.7 ± 0.6 | 78.9 ± 1.6 | 76.7 ± 0.8 | 78.8 ± 0.5 | 76.1 ± 0.8 |
| LLM calls / req | 0.085 ± 0.012 | 0.089 ± 0.003 | 0.100 ± 0.015 | 0.095 ± 0.005 | 0.389 ± 0.027 | 0.439 ± 0.031 |
| Tokens / req | 129.1 ± 15.6 | 117.4 ± 5.9 | 137.3 ± 19.4 | 120.8 ± 6.1 | 323.2 ± 21.6 | 356.0 ± 24.4 |
| Setup latency mean (ms) | 79.7 ± 7.8 | 81.2 ± 2.4 | 83.1 ± 9.9 | 80.0 ± 2.8 | 220.4 ± 18.5 | 242.3 ± 13.0 |
| Setup latency p95 (ms) | 612.7 ± 12.1 | 620.9 ± 3.6 | 616.3 ± 14.2 | 620.2 ± 3.3 | 696.4 ± 6.9 | 702.6 ± 3.3 |
| Escalated: completed, correct type (pp) | 67.2 ± 1.8 | 72.9 ± 1.6 | 65.5 ± 2.1 | 71.3 ± 1.5 | 63.5 ± 2.6 | 69.8 ± 1.9 |
| Lost after acceptance (pp) | 2.1 ± 1.0 | 1.4 ± 0.4 | 2.6 ± 0.9 | 1.6 ± 0.3 | 2.9 ± 0.8 | 2.1 ± 0.4 |
| Failed memory tries / 100 esc. | 15.7 ± 2.1 | 16.2 ± 0.9 | 14.3 ± 2.5 | 15.8 ± 1.6 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Accepted (pp) | 91.8 ± 1.5 | 93.1 ± 0.9 | 91.2 ± 1.4 | 92.4 ± 0.7 | 90.5 ± 1.7 | 91.8 ± 1.2 |
| Escalations / req | 0.398 ± 0.038 | 0.426 ± 0.014 | 0.406 ± 0.041 | 0.433 ± 0.015 | 0.397 ± 0.038 | 0.427 ± 0.023 |
| Intent-cache hits (%) | 98.2 ± 0.0 | 99.9 ± 0.0 | 98.2 ± 0.0 | 99.9 ± 0.0 | 98.2 ± 0.0 | 99.9 ± 0.0 |
| Requests | 6000.0 ± 0.0 | 6000.0 ± 0.0 | 6000.0 ± 0.0 | 6000.0 ± 0.0 | 6000.0 ± 0.0 | 6000.0 ± 0.0 |
| Memory size at end of day | 284.8 ± 27.6 | 330.0 ± 14.3 | 1591.0 ± 121.9 | 2483.2 ± 111.7 | 0.000 ± 0.000 | 0.000 ± 0.000 |

### Graph - flat gap on each day, and its change (day 2 - day 1, paired by seed)

Verdict: a significant change (Holm p for H1-H3, else p < 0.05) in graph's favour = 'grows for graph', against = 'shrinks', otherwise 'no clear change'.

| hyp. | metric (graph - flat) | gap day 1 | gap day 2 | change | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|
| H1 | LLM calls / escalation | -0.029 ± 0.018 | -0.008 ± 0.011 | 0.021 ± 0.022 | 0.0536 | 0.111 | no clear change |
| H2 | Esc. decided by memory (pp) | 3.8 ± 1.9 | 1.7 ± 1.2 | -2.1 ± 1.9 | 0.037 | 0.111 | no clear change |
| H3 | Completed, correct type (pp) | 1.5 ± 1.6 | 1.1 ± 0.4 | -0.4 ± 1.3 | 0.427 | 0.427 | no clear change |
| H5 | Net time saved by graph over flat (ms / req) | 8.322 ± 4.971 | 3.731 ± 2.860 | -4.591 ± 5.269 | 0.0728 |  | no clear change |
|  | LLM calls / req | -0.015 ± 0.009 | -0.007 ± 0.005 | 0.008 ± 0.009 | 0.0659 |  | no clear change |
|  | Tokens / req | -8.203 ± 10.424 | -3.428 ± 8.237 | 4.775 ± 11.813 | 0.325 |  | no clear change |
|  | Setup latency mean (ms) | -3.376 ± 3.706 | 1.262 ± 3.223 | 4.638 ± 3.640 | 0.0241 |  | shrinks |
|  | Setup latency p95 (ms) | -3.570 ± 3.586 | 0.639 ± 6.281 | 4.209 ± 4.911 | 0.076 |  | no clear change |
|  | Escalated: completed, correct type (pp) | 1.7 ± 1.0 | 1.6 ± 0.6 | -0.1 ± 1.5 | 0.86 |  | no clear change |
|  | Lost after acceptance (pp) | -0.5 ± 0.2 | -0.3 ± 0.2 | 0.2 ± 0.3 | 0.144 |  | no clear change |
|  | Failed memory tries / 100 esc. | 1.360 ± 1.429 | 0.388 ± 2.161 | -0.972 ± 1.415 | 0.129 |  | no clear change |
|  | Accepted (pp) | 0.6 ± 0.6 | 0.7 ± 0.3 | 0.1 ± 0.6 | 0.624 |  | no clear change |

### H4: memory size and lookup time

| system | size end of day 1 | size end of day 2 | day 2 / day 1 | lookup ms (mean, whole run) |
|---|---|---|---|---|
| graph (routes) | 284.8 ± 27.6 | 330.0 ± 14.3 | 1.162 ± 0.062 | 0.209 ± 0.004 |
| flat (cases) | 1591.0 ± 121.9 | 2483.2 ± 111.7 | 1.563 ± 0.077 | 0.098 ± 0.004 |

Day 1 is the medium day exactly; LLM calls for re-planning a day-1 service after midnight are charged to that (day-1) request, as in every run.

### Day-1 reproduction against medium (largest |difference| over seeds)

| system | acceptance_rate | completed_correct_rate | llm_per_escalation | memory_share_of_escalations | escalation_rate |
|---|---|---|---|---|---|
| graph | 0.0000 | 0.0012 | 0.0031 | 0.0000 | 0.0000 |
| flat | 0.0000 | 0.0017 | 0.0028 | 0.0000 | 0.0000 |
| none | 0.0000 | 0.0022 | 0.0085 | 0.0000 | 0.0000 |
