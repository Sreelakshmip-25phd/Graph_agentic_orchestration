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
| Escalated: completed, correct type (%) | 67.3 ± 1.7 | 65.6 ± 2.0 | 63.7 ± 2.4 | 1.7 ± 1.1 | 0.0127 |
| Escalated: accepted (%) | 79.4 ± 3.0 | 78.4 ± 1.7 | 76.2 ± 2.6 | 1.0 ± 1.7 | 0.163 |
| Tokens / req | 128.7 ± 15.9 | 136.5 ± 19.5 | 320.1 ± 21.6 | -7.824 ± 10.621 | 0.11 |
| Tokens / escalation | 271.1 ± 20.0 | 281.6 ± 22.5 | 709.7 ± 19.5 | -10.5 ± 22.3 | 0.261 |
| LLM prompt tokens / call | 1237.0 ± 22.2 | 1127.5 ± 21.2 | 746.5 ± 5.1 | 109.5 ± 4.2 | 2.12e-07 |
| Rule-authoring tokens / req | 0.148 ± 0.058 | 0.096 ± 0.022 | 0.000 ± 0.000 | 0.052 ± 0.073 | 0.12 |
| Setup latency mean (ms) | 79.1 ± 7.8 | 82.6 ± 9.8 | 219.8 ± 18.5 | -3.474 ± 3.769 | 0.0627 (0.251) |
| Setup latency p95 (ms) | 612.0 ± 12.0 | 615.7 ± 13.8 | 695.9 ± 6.8 | -3.706 ± 3.613 | 0.0465 |
| Setup latency p99 (ms) | 712.9 ± 4.8 | 716.1 ± 9.8 | 768.2 ± 15.9 | -3.226 ± 7.109 | 0.276 |
| Escalated: setup latency mean (ms) | 203.9 ± 5.0 | 211.2 ± 9.8 | 632.0 ± 1.4 | -7.291 ± 8.038 | 0.0655 |
| Escalated: setup latency p95 (ms) | 678.0 ± 10.6 | 681.6 ± 12.6 | 736.1 ± 3.8 | -3.647 ± 9.788 | 0.359 |
| Escalated: setup latency p99 (ms) | 753.1 ± 7.4 | 771.5 ± 21.9 | 919.6 ± 14.3 | -18.4 ± 23.7 | 0.0973 |
| Escalated: decision latency p95 (ms) | 577.4 ± 4.8 | 577.5 ± 5.0 | 641.8 ± 10.1 | -0.107 ± 5.497 | 0.96 |
| Escalations until memory is warm | 320.0 ± 55.5 | 200.0 ± 0.0 | n/a | 120.0 ± 55.5 | 0.00388 |
| Simulated hours until memory is warm | 11.3 ± 0.9 | 10.3 ± 0.6 | n/a | 0.995 ± 0.653 | 0.0134 |
| Memory size at end (cases / routes) | 284.8 ± 27.6 | 1591.0 ± 121.9 | 0.000 ± 0.000 | -1306.2 ± 107.6 | 4.62e-06 |
| Memory: failed tries / 100 esc. | 16.5 ± 3.1 | 14.6 ± 2.9 | 0.000 ± 0.000 | 1.847 ± 1.442 | 0.0236 |
| Memory lookup (ms, mean) | n/a | n/a | n/a |  |  |
| Memory lookup (ms, p95) | n/a | n/a | n/a |  |  |
| Memory overhead / escalation (ms) | n/a | n/a | n/a |  |  |
| Memory overhead share of setup latency (%) | n/a | n/a | n/a |  |  |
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

## Results by case type (requests of each kind; same requests in every system)

### Service-type group

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| core | 4165 | accepted | 92.2 ± 1.1 | 91.7 ± 1.1 | 91.8 ± 1.1 | 0.5 ± 0.8 | 0.155 |
| core | 4165 | completed, correct type | 85.8 ± 1.7 | 84.3 ± 2.4 | 85.5 ± 1.6 | 1.5 ± 2.1 | 0.119 |
| core | 4165 | escalated: accepted | 74.4 ± 3.2 | 73.3 ± 1.1 | 73.3 ± 2.1 | 1.1 ± 3.1 | 0.391 |
| core | 4165 | LLM calls / escalation | 0.150 ± 0.014 | 0.152 ± 0.017 | 0.778 ± 0.022 | -0.002 ± 0.012 | 0.706 |
| core | 4165 | esc. decided by memory | 59.4 ± 2.0 | 57.4 ± 2.3 | n/a | 2.0 ± 3.6 | 0.196 |
| core | 4165 | setup p95 (ms) | 379.9 ± 126.5 | 414.3 ± 163.7 | 666.6 ± 5.9 | -34.4 ± 101.8 | 0.402 |
| introduced_later | 1479 | accepted | 90.4 ± 3.2 | 89.5 ± 2.4 | 86.3 ± 3.5 | 0.9 ± 1.1 | 0.0832 |
| introduced_later | 1479 | completed, correct type | 77.1 ± 3.9 | 75.4 ± 3.4 | 71.5 ± 4.3 | 1.7 ± 1.4 | 0.0252 |
| introduced_later | 1479 | escalated: accepted | 85.4 ± 4.1 | 84.3 ± 2.5 | 78.9 ± 3.9 | 1.1 ± 1.8 | 0.175 |
| introduced_later | 1479 | LLM calls / escalation | 0.256 ± 0.027 | 0.331 ± 0.039 | 1.022 ± 0.040 | -0.075 ± 0.030 | 0.00232 |
| introduced_later | 1479 | esc. decided by memory | 61.8 ± 5.0 | 54.7 ± 5.0 | n/a | 7.1 ± 2.0 | 0.000566 |
| introduced_later | 1479 | setup p95 (ms) | 654.3 ± 15.9 | 655.2 ± 11.1 | 722.7 ± 3.7 | -0.920 ± 12.412 | 0.847 |
| new | 355 | accepted | 93.2 ± 4.1 | 92.8 ± 4.4 | 93.0 ± 4.0 | 0.3 ± 1.5 | 0.589 |
| new | 355 | completed, correct type | 32.1 ± 6.9 | 32.2 ± 7.0 | 32.6 ± 7.1 | -0.1 ± 1.1 | 0.766 |
| new | 355 | escalated: accepted | 84.6 ± 8.0 | 84.1 ± 7.5 | 84.4 ± 7.2 | 0.5 ± 3.2 | 0.699 |
| new | 355 | LLM calls / escalation | 0.242 ± 0.077 | 0.198 ± 0.032 | 0.863 ± 0.063 | 0.044 ± 0.072 | 0.164 |
| new | 355 | esc. decided by memory | 60.8 ± 7.4 | 63.4 ± 6.0 | n/a | -2.5 ± 8.8 | 0.472 |
| new | 355 | setup p95 (ms) | 631.7 ± 16.8 | 616.7 ± 44.7 | 696.3 ± 20.5 | 15.0 ± 41.4 | 0.37 |

### Latency class

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| realtime | 1306 | accepted | 90.2 ± 2.2 | 90.0 ± 1.7 | 90.3 ± 1.7 | 0.3 ± 0.7 | 0.372 |
| realtime | 1306 | completed, correct type | 78.2 ± 2.3 | 77.9 ± 2.0 | 78.5 ± 2.0 | 0.3 ± 1.2 | 0.546 |
| realtime | 1306 | escalated: accepted | 79.4 ± 3.6 | 79.4 ± 2.2 | 79.4 ± 2.5 | 0.0 ± 1.8 | 0.944 |
| realtime | 1306 | LLM calls / escalation | 0.247 ± 0.047 | 0.222 ± 0.018 | 0.819 ± 0.028 | 0.025 ± 0.039 | 0.148 |
| realtime | 1306 | esc. decided by memory | 55.5 ± 4.2 | 57.1 ± 1.7 | n/a | -1.6 ± 3.6 | 0.275 |
| realtime | 1306 | setup p95 (ms) | 645.7 ± 8.8 | 641.3 ± 7.3 | 700.6 ± 9.1 | 4.406 ± 6.101 | 0.115 |
| interactive | 3011 | accepted | 90.5 ± 1.7 | 89.8 ± 1.9 | 89.4 ± 2.2 | 0.7 ± 0.8 | 0.0725 |
| interactive | 3011 | completed, correct type | 81.1 ± 1.3 | 79.8 ± 1.9 | 79.2 ± 1.7 | 1.3 ± 0.9 | 0.0188 |
| interactive | 3011 | escalated: accepted | 76.5 ± 3.0 | 75.3 ± 2.3 | 73.8 ± 3.3 | 1.2 ± 2.3 | 0.216 |
| interactive | 3011 | LLM calls / escalation | 0.163 ± 0.014 | 0.190 ± 0.018 | 0.837 ± 0.045 | -0.027 ± 0.013 | 0.00425 |
| interactive | 3011 | esc. decided by memory | 59.9 ± 1.9 | 56.2 ± 3.5 | n/a | 3.7 ± 2.6 | 0.0155 |
| interactive | 3011 | setup p95 (ms) | 593.0 ± 27.9 | 598.4 ± 25.9 | 697.8 ± 8.7 | -5.446 ± 8.743 | 0.159 |
| batch | 1683 | accepted | 95.3 ± 1.4 | 94.7 ± 1.1 | 92.7 ± 1.2 | 0.6 ± 0.6 | 0.0351 |
| batch | 1683 | completed, correct type | 81.2 ± 3.5 | 78.3 ± 6.4 | 78.8 ± 3.6 | 2.9 ± 6.9 | 0.312 |
| batch | 1683 | escalated: accepted | 85.9 ± 3.7 | 84.0 ± 2.9 | 77.8 ± 3.2 | 1.8 ± 2.0 | 0.0667 |
| batch | 1683 | LLM calls / escalation | 0.223 ± 0.016 | 0.314 ± 0.035 | 1.046 ± 0.019 | -0.091 ± 0.023 | 0.000411 |
| batch | 1683 | esc. decided by memory | 67.0 ± 4.6 | 57.0 ± 5.1 | n/a | 10.0 ± 0.7 | 2.57e-06 |
| batch | 1683 | setup p95 (ms) | 543.6 ± 91.9 | 606.0 ± 19.7 | 683.9 ± 15.4 | -62.4 ± 74.3 | 0.0801 |

### Priority

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| low | 1065 | accepted | 98.6 ± 0.7 | 98.6 ± 0.8 | 98.0 ± 0.8 | -0.0 ± 0.6 | 0.947 |
| low | 1065 | completed, correct type | 81.9 ± 7.3 | 78.4 ± 9.7 | 81.9 ± 7.3 | 3.5 ± 9.8 | 0.374 |
| low | 1065 | escalated: accepted | 89.6 ± 3.6 | 88.6 ± 7.9 | 84.5 ± 4.7 | 1.0 ± 6.2 | 0.674 |
| low | 1065 | LLM calls / escalation | 0.140 ± 0.050 | 0.228 ± 0.046 | 1.054 ± 0.081 | -0.088 ± 0.055 | 0.0115 |
| low | 1065 | esc. decided by memory | 75.5 ± 5.7 | 66.2 ± 8.8 | n/a | 9.3 ± 7.8 | 0.0299 |
| low | 1065 | setup p95 (ms) | 92.3 ± 11.8 | 92.1 ± 13.9 | 631.6 ± 18.9 | 0.150 ± 5.420 | 0.942 |
| normal | 2304 | accepted | 94.4 ± 2.2 | 93.8 ± 1.7 | 91.7 ± 2.3 | 0.6 ± 0.6 | 0.064 |
| normal | 2304 | completed, correct type | 82.6 ± 2.1 | 81.5 ± 1.7 | 79.0 ± 2.2 | 1.1 ± 0.8 | 0.0207 |
| normal | 2304 | escalated: accepted | 87.1 ± 4.2 | 85.9 ± 2.7 | 80.7 ± 4.1 | 1.1 ± 1.7 | 0.133 |
| normal | 2304 | LLM calls / escalation | 0.207 ± 0.022 | 0.281 ± 0.039 | 1.038 ± 0.042 | -0.074 ± 0.025 | 0.00112 |
| normal | 2304 | esc. decided by memory | 67.8 ± 4.9 | 60.0 ± 5.6 | n/a | 7.8 ± 1.5 | 0.000136 |
| normal | 2304 | setup p95 (ms) | 604.0 ± 25.1 | 614.7 ± 21.9 | 709.5 ± 6.0 | -10.7 ± 9.0 | 0.0293 |
| high | 2037 | accepted | 84.7 ± 2.0 | 83.7 ± 2.1 | 84.3 ± 1.9 | 1.1 ± 1.7 | 0.155 |
| high | 2037 | completed, correct type | 80.4 ± 0.8 | 79.1 ± 1.8 | 79.8 ± 1.4 | 1.3 ± 1.8 | 0.113 |
| high | 2037 | escalated: accepted | 67.7 ± 3.9 | 66.5 ± 2.3 | 67.1 ± 2.7 | 1.2 ± 3.1 | 0.349 |
| high | 2037 | LLM calls / escalation | 0.169 ± 0.026 | 0.159 ± 0.016 | 0.693 ± 0.023 | 0.010 ± 0.016 | 0.151 |
| high | 2037 | esc. decided by memory | 51.2 ± 2.3 | 50.8 ± 2.4 | n/a | 0.3 ± 2.9 | 0.779 |
| high | 2037 | setup p95 (ms) | 628.0 ± 8.9 | 627.0 ± 14.6 | 694.9 ± 7.1 | 1.014 ± 9.299 | 0.777 |
| critical | 594 | accepted | 93.8 ± 2.4 | 93.6 ± 2.0 | 93.7 ± 1.9 | 0.2 ± 0.9 | 0.532 |
| critical | 594 | completed, correct type | 70.1 ± 4.3 | 70.0 ± 4.4 | 70.3 ± 4.3 | 0.1 ± 0.9 | 0.769 |
| critical | 594 | escalated: accepted | 87.9 ± 3.9 | 87.7 ± 2.2 | 87.5 ± 2.4 | 0.2 ± 2.4 | 0.822 |
| critical | 594 | LLM calls / escalation | 0.293 ± 0.060 | 0.270 ± 0.018 | 0.902 ± 0.028 | 0.024 ± 0.050 | 0.262 |
| critical | 594 | esc. decided by memory | 59.6 ± 6.1 | 60.5 ± 1.5 | n/a | -0.8 ± 5.5 | 0.694 |
| critical | 594 | setup p95 (ms) | 659.3 ± 11.2 | 653.8 ± 9.8 | 705.0 ± 15.1 | 5.469 ± 14.698 | 0.36 |

### Case familiarity

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| repeat | 5557 | accepted | 91.3 ± 1.6 | 90.7 ± 1.6 | 90.0 ± 1.8 | 0.6 ± 0.6 | 0.0536 |
| repeat | 5557 | completed, correct type | 81.2 ± 0.1 | 79.7 ± 1.5 | 79.6 ± 0.4 | 1.5 ± 1.6 | 0.0589 |
| repeat | 5557 | escalated: accepted | 79.0 ± 3.0 | 77.9 ± 1.8 | 75.7 ± 2.6 | 1.0 ± 1.8 | 0.177 |
| repeat | 5557 | LLM calls / escalation | 0.193 ± 0.015 | 0.223 ± 0.015 | 0.876 ± 0.030 | -0.030 ± 0.018 | 0.00986 |
| repeat | 5557 | esc. decided by memory | 60.7 ± 2.2 | 56.7 ± 2.6 | n/a | 4.0 ± 2.0 | 0.00475 |
| repeat | 5557 | setup p95 (ms) | 613.2 ± 11.6 | 617.3 ± 12.7 | 697.2 ± 5.9 | -4.086 ± 3.604 | 0.0346 |
| rare | 353 | accepted | 97.6 ± 0.5 | 97.4 ± 0.6 | 96.8 ± 0.8 | 0.2 ± 0.8 | 0.606 |
| rare | 353 | completed, correct type | 72.4 ± 2.8 | 71.0 ± 4.7 | 71.3 ± 2.6 | 1.4 ± 2.7 | 0.214 |
| rare | 353 | escalated: accepted | 90.1 ± 2.5 | 89.2 ± 4.2 | 86.7 ± 3.3 | 0.9 ± 4.8 | 0.63 |
| rare | 353 | LLM calls / escalation | 0.292 ± 0.067 | 0.303 ± 0.076 | 0.975 ± 0.110 | -0.011 ± 0.090 | 0.759 |
| rare | 353 | esc. decided by memory | 58.4 ± 3.2 | 59.0 ± 5.6 | n/a | -0.6 ± 6.5 | 0.813 |
| rare | 353 | setup p95 (ms) | 583.3 ± 41.8 | 545.3 ± 157.4 | 668.3 ± 19.4 | 38.0 ± 144.6 | 0.506 |
| new_origin | 81 | accepted | 98.0 ± 1.8 | 97.8 ± 2.0 | 97.8 ± 2.3 | 0.2 ± 1.7 | 0.704 |
| new_origin | 81 | completed, correct type | 70.5 ± 3.2 | 70.8 ± 3.0 | 71.3 ± 2.8 | -0.2 ± 1.7 | 0.708 |
| new_origin | 81 | escalated: accepted | 89.5 ± 10.7 | 89.3 ± 9.9 | 90.5 ± 7.9 | 0.2 ± 8.2 | 0.952 |
| new_origin | 81 | LLM calls / escalation | 0.352 ± 0.109 | 0.346 ± 0.077 | 1.035 ± 0.041 | 0.006 ± 0.136 | 0.908 |
| new_origin | 81 | esc. decided by memory | 40.4 ± 11.8 | 44.3 ± 5.5 | n/a | -3.9 ± 10.4 | 0.352 |
| new_origin | 81 | setup p95 (ms) | 524.6 ± 161.0 | 523.5 ± 148.8 | 711.5 ± 69.0 | 1.124 ± 141.978 | 0.984 |
| new_type | 9 | accepted | 97.8 ± 6.2 | 95.6 ± 7.6 | 97.8 ± 6.2 | 2.2 ± 6.2 | 0.374 |
| new_type | 9 | completed, correct type | 71.1 ± 7.6 | 71.1 ± 7.6 | 68.9 ± 6.2 | 0.0 ± 0.0 | 1 |
| new_type | 9 | escalated: accepted | 75.0 ± 79.6 | 70.0 ± 55.5 | 75.0 ± 79.6 | 12.5 ± 100.1 | 0.718 |
| new_type | 9 | LLM calls / escalation | 0.083 ± 0.265 | 0.300 ± 0.555 | 0.750 ± 0.796 | -0.042 ± 0.133 | 0.391 |
| new_type | 9 | esc. decided by memory | 58.3 ± 79.6 | 30.0 ± 55.5 | n/a | 20.8 ± 100.1 | 0.555 |
| new_type | 9 | setup p95 (ms) | 410.7 ± 193.9 | 467.5 ± 224.4 | 585.0 ± 316.8 | -56.8 ± 199.5 | 0.474 |

Familiarity: how often the same (service type, origin zone) arrived before in the workload: repeat >= 5, rare 1-4, new_origin = type seen only from other zones, new_type = first request of its type.

## Results as load rises

### Hourly arrivals (quartile of the day's hours)

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| q1 | 765 | accepted | 98.4 ± 0.8 | 98.3 ± 0.9 | 98.3 ± 0.9 | 0.1 ± 0.4 | 0.701 |
| q1 | 765 | completed, correct type | 96.1 ± 1.6 | 94.5 ± 2.9 | 96.0 ± 1.6 | 1.7 ± 3.7 | 0.283 |
| q1 | 765 | escalated: accepted | 52.0 ± 9.8 | 47.7 ± 12.6 | 50.7 ± 12.5 | 4.3 ± 12.0 | 0.373 |
| q1 | 765 | LLM calls / escalation | 0.291 ± 0.197 | 0.260 ± 0.182 | 0.515 ± 0.104 | 0.032 ± 0.072 | 0.292 |
| q1 | 765 | esc. decided by memory | 17.0 ± 15.8 | 15.9 ± 11.9 | n/a | 1.1 ± 11.4 | 0.802 |
| q1 | 765 | setup p95 (ms) | 24.7 ± 43.1 | 9.505 ± 0.998 | 65.3 ± 155.6 | 15.2 ± 43.2 | 0.383 |
| q2 | 1427 | accepted | 93.0 ± 2.1 | 91.7 ± 2.9 | 91.8 ± 3.4 | 1.3 ± 2.0 | 0.153 |
| q2 | 1427 | completed, correct type | 81.8 ± 1.6 | 79.6 ± 1.2 | 80.2 ± 2.3 | 2.2 ± 2.1 | 0.0404 |
| q2 | 1427 | escalated: accepted | 80.6 ± 3.1 | 77.9 ± 4.6 | 77.4 ± 6.3 | 2.7 ± 4.6 | 0.175 |
| q2 | 1427 | LLM calls / escalation | 0.182 ± 0.034 | 0.184 ± 0.022 | 0.867 ± 0.073 | -0.002 ± 0.034 | 0.904 |
| q2 | 1427 | esc. decided by memory | 62.6 ± 5.1 | 59.7 ± 5.3 | n/a | 2.9 ± 2.6 | 0.0371 |
| q2 | 1427 | setup p95 (ms) | 560.5 ± 118.9 | 533.2 ± 150.9 | 679.4 ± 11.1 | 27.3 ± 32.9 | 0.0827 |
| q3 | 1812 | accepted | 90.6 ± 2.4 | 89.8 ± 2.2 | 89.1 ± 2.8 | 0.8 ± 0.8 | 0.0586 |
| q3 | 1812 | completed, correct type | 76.8 ± 2.3 | 75.5 ± 2.8 | 75.2 ± 2.5 | 1.3 ± 0.9 | 0.0189 |
| q3 | 1812 | escalated: accepted | 79.5 ± 4.4 | 78.1 ± 3.1 | 76.4 ± 4.6 | 1.4 ± 1.9 | 0.0977 |
| q3 | 1812 | LLM calls / escalation | 0.188 ± 0.037 | 0.215 ± 0.030 | 0.890 ± 0.046 | -0.027 ± 0.048 | 0.192 |
| q3 | 1812 | esc. decided by memory | 62.2 ± 2.7 | 57.6 ± 4.8 | n/a | 4.5 ± 4.8 | 0.0579 |
| q3 | 1812 | setup p95 (ms) | 617.9 ± 20.7 | 621.3 ± 19.3 | 704.0 ± 9.2 | -3.412 ± 18.513 | 0.636 |
| q4 | 1996 | accepted | 89.5 ± 1.8 | 89.3 ± 1.8 | 87.9 ± 2.4 | 0.2 ± 0.8 | 0.575 |
| q4 | 1996 | completed, correct type | 76.8 ± 1.8 | 75.8 ± 3.5 | 74.9 ± 2.5 | 1.0 ± 2.0 | 0.222 |
| q4 | 1996 | escalated: accepted | 79.5 ± 2.4 | 79.6 ± 2.0 | 76.3 ± 2.6 | -0.2 ± 1.4 | 0.776 |
| q4 | 1996 | LLM calls / escalation | 0.211 ± 0.011 | 0.256 ± 0.011 | 0.892 ± 0.052 | -0.045 ± 0.009 | 0.000125 |
| q4 | 1996 | esc. decided by memory | 59.2 ± 2.7 | 55.5 ± 3.7 | n/a | 3.7 ± 2.5 | 0.0144 |
| q4 | 1996 | setup p95 (ms) | 633.6 ± 14.7 | 640.2 ± 9.7 | 710.4 ± 4.7 | -6.603 ± 9.238 | 0.118 |

### Cluster utilisation at arrival

| group | n / seed | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|---|
| lt50 | 862 | accepted | 98.3 ± 0.9 | 98.2 ± 0.9 | 98.3 ± 0.9 | 0.1 ± 0.4 | 0.49 |
| lt50 | 862 | completed, correct type | 96.1 ± 1.5 | 94.3 ± 3.1 | 95.9 ± 1.6 | 1.7 ± 3.8 | 0.272 |
| lt50 | 862 | escalated: accepted | 51.7 ± 12.9 | 45.9 ± 16.5 | 49.6 ± 14.7 | 5.8 ± 12.9 | 0.281 |
| lt50 | 862 | LLM calls / escalation | 0.263 ± 0.150 | 0.222 ± 0.152 | 0.504 ± 0.130 | 0.041 ± 0.051 | 0.0865 |
| lt50 | 862 | esc. decided by memory | 19.3 ± 13.7 | 17.7 ± 11.8 | n/a | 1.6 ± 13.2 | 0.76 |
| lt50 | 862 | setup p95 (ms) | 24.6 ± 43.1 | 9.470 ± 1.030 | 60.6 ± 142.6 | 15.1 ± 43.2 | 0.385 |
| 50_70 | 536 | accepted | 97.3 ± 1.3 | 97.1 ± 1.0 | 97.4 ± 1.3 | 0.2 ± 0.5 | 0.307 |
| 50_70 | 536 | completed, correct type | 91.1 ± 6.6 | 89.5 ± 6.8 | 91.3 ± 6.7 | 1.7 ± 3.3 | 0.231 |
| 50_70 | 536 | escalated: accepted | 71.9 ± 10.8 | 71.3 ± 6.2 | 72.4 ± 12.8 | 0.6 ± 5.7 | 0.792 |
| 50_70 | 536 | LLM calls / escalation | 0.168 ± 0.079 | 0.135 ± 0.033 | 0.769 ± 0.190 | 0.033 ± 0.048 | 0.131 |
| 50_70 | 536 | esc. decided by memory | 49.7 ± 7.9 | 52.8 ± 7.1 | n/a | -3.1 ± 6.1 | 0.237 |
| 50_70 | 536 | setup p95 (ms) | 85.6 ± 2.7 | 81.9 ± 3.7 | 563.2 ± 128.4 | 3.766 ± 4.922 | 0.101 |
| 70_85 | 781 | accepted | 97.2 ± 0.9 | 96.9 ± 0.7 | 96.6 ± 1.3 | 0.2 ± 0.8 | 0.435 |
| 70_85 | 781 | completed, correct type | 86.2 ± 6.2 | 85.1 ± 8.0 | 84.5 ± 6.3 | 1.1 ± 3.0 | 0.376 |
| 70_85 | 781 | escalated: accepted | 85.4 ± 6.7 | 84.9 ± 4.5 | 85.4 ± 5.5 | 0.5 ± 3.9 | 0.73 |
| 70_85 | 781 | LLM calls / escalation | 0.201 ± 0.026 | 0.209 ± 0.063 | 1.026 ± 0.068 | -0.008 ± 0.037 | 0.593 |
| 70_85 | 781 | esc. decided by memory | 65.1 ± 6.8 | 67.7 ± 3.1 | n/a | -2.5 ± 4.4 | 0.183 |
| 70_85 | 781 | setup p95 (ms) | 178.0 ± 135.3 | 160.1 ± 111.8 | 663.9 ± 26.9 | 18.0 ± 32.1 | 0.195 |
| ge85 | 3821 | accepted | 88.5 ± 2.3 | 87.9 ± 2.0 | 86.5 ± 2.8 | 0.7 ± 0.7 | 0.0539 |
| ge85 | 3821 | completed, correct type | 74.6 ± 1.6 | 73.4 ± 1.9 | 72.3 ± 2.1 | 1.2 ± 0.8 | 0.0151 |
| ge85 | 3821 | escalated: accepted | 79.6 ± 2.9 | 78.5 ± 1.9 | 75.8 ± 3.4 | 1.1 ± 1.4 | 0.0985 |
| ge85 | 3821 | LLM calls / escalation | 0.198 ± 0.019 | 0.230 ± 0.014 | 0.875 ± 0.032 | -0.032 ± 0.019 | 0.00911 |
| ge85 | 3821 | esc. decided by memory | 60.9 ± 2.0 | 56.5 ± 2.4 | n/a | 4.4 ± 1.7 | 0.00221 |
| ge85 | 3821 | setup p95 (ms) | 639.6 ± 7.5 | 640.2 ± 8.2 | 712.8 ± 2.6 | -0.586 ± 5.004 | 0.762 |

Arrival quartile: the day's 24 hours ranked by arrivals (q4 = the six busiest hours; identical in every system). Utilisation band: mean zone utilisation at arrival (depends on the system's own placements).

## Warm start: by escalations handled so far

| escalations | metric | graph | flat | none | graph - flat | p |
|---|---|---|---|---|---|---|
| 0-100 | LLM calls / escalation | 0.194 ± 0.086 | 0.158 ± 0.074 | 0.736 ± 0.174 | 0.036 ± 0.044 | 0.0834 |
| 0-100 | esc. decided by memory | 44.8 ± 5.8 | 46.8 ± 4.0 | n/a | -2.0 ± 5.5 | 0.368 |
| 0-100 | escalated: accepted | 68.2 ± 10.7 | 66.6 ± 9.5 | 67.2 ± 11.6 | 1.6 ± 5.4 | 0.456 |
| 100-300 | LLM calls / escalation | 0.279 ± 0.069 | 0.273 ± 0.064 | 1.033 ± 0.072 | 0.006 ± 0.040 | 0.697 |
| 100-300 | esc. decided by memory | 57.1 ± 6.1 | 60.2 ± 4.5 | n/a | -3.1 ± 4.7 | 0.141 |
| 100-300 | escalated: accepted | 85.9 ± 5.9 | 85.8 ± 3.8 | 85.1 ± 3.2 | 0.1 ± 3.4 | 0.94 |
| 300-1000 | LLM calls / escalation | 0.205 ± 0.022 | 0.262 ± 0.026 | 0.933 ± 0.053 | -0.057 ± 0.023 | 0.00248 |
| 300-1000 | esc. decided by memory | 63.1 ± 5.0 | 56.3 ± 4.3 | n/a | 6.9 ± 2.5 | 0.00156 |
| 300-1000 | escalated: accepted | 82.1 ± 3.4 | 81.3 ± 2.8 | 79.1 ± 3.9 | 0.9 ± 0.8 | 0.0385 |
| 1000-2000 | LLM calls / escalation | 0.183 ± 0.031 | 0.216 ± 0.026 | 0.834 ± 0.046 | -0.033 ± 0.031 | 0.0448 |
| 1000-2000 | esc. decided by memory | 59.7 ± 4.1 | 55.8 ± 4.3 | n/a | 3.9 ± 2.4 | 0.0105 |
| 1000-2000 | escalated: accepted | 76.6 ± 5.2 | 76.1 ± 3.4 | 72.9 ± 5.2 | 0.5 ± 1.8 | 0.471 |
| 2000-end | LLM calls / escalation | 0.184 ± 0.028 | 0.194 ± 0.020 | 0.880 ± 0.085 | -0.010 ± 0.034 | 0.467 |
| 2000-end | esc. decided by memory | 64.1 ± 6.1 | 60.4 ± 6.2 | n/a | 3.7 ± 2.2 | 0.00997 |
| 2000-end | escalated: accepted | 81.7 ± 3.8 | 79.3 ± 6.8 | 78.5 ± 7.7 | 2.4 ± 3.9 | 0.165 |

## Net value of the memory (per seed against the base, then mean ± 95% CI)

| quantity | graph vs none | flat vs none | graph vs flat |
|---|---|---|---|
| LLM calls saved / 1,000 req | 299.8 ± 17.0 (p 1.1e-06) | 285.0 ± 13.6 (p 5.2e-07) | 14.8 ± 9.1 (p 0.011) |
| Tokens saved / req | 191.4 ± 10.2 (p 8.1e-07) | 183.6 ± 7.6 (p 3e-07) | 7.824 ± 10.621 (p 0.11) |
| Accepted (pp) | 1.3 ± 0.5 (p 0.0022) | 0.7 ± 0.3 (p 0.0029) | 0.6 ± 0.6 (p 0.046) |
| Completed, correct type (pp) | 1.5 ± 0.4 (p 0.00062) | 0.1 ± 1.6 (p 0.9) | 1.5 ± 1.6 (p 0.066) |
| Setup latency saved, mean (ms) | 140.7 ± 11.0 (p 3.8e-06) | 137.2 ± 9.1 (p 1.9e-06) | 3.474 ± 3.769 (p 0.063) |
| Setup latency saved, p95 (ms) | 83.9 ± 9.4 (p 1.6e-05) | 80.2 ± 11.1 (p 3.6e-05) | 3.706 ± 3.613 (p 0.047) |
| Gross: LLM time avoided / req (ms) | 166.7 ± 9.2 (p 9.3e-07) | 158.5 ± 7.5 (p 5.1e-07) | 8.226 ± 5.018 (p 0.01) |
| Cost: memory overhead / req (ms) | n/a | n/a | n/a |
| Net time saved / req (ms) | n/a | n/a | n/a |
| Gross saving / memory overhead | n/a | n/a | n/a |
| Cost: failed memory tries / 1,000 req | 85.4 ± 22.7 (p 0.00047) | 77.6 ± 20.4 (p 0.00045) | 7.800 ± 7.958 (p 0.053) |
| Cost: extra prompt tokens / LLM call | 490.6 ± 19.6 (p 2.6e-07) | 381.0 ± 18.2 (p 5.2e-07) | 109.5 ± 4.2 (p 2.1e-07) |
| Cost: rule-authoring tokens / req | 0.148 ± 0.058 (p 0.0021) | 0.096 ± 0.022 (p 0.00026) | 0.052 ± 0.073 (p 0.12) |
| Cost: memory size at end | 284.8 ± 27.6 | 1591.0 ± 121.9 | 284.8 ± 27.6 |

Gross = LLM calls avoided x the base system's mean LLM decision latency. Memory overhead = the memory lookup plus the latency of suggestions that did not fit (needs runs logged with mem_cost_logged; n/a otherwise). Net = gross - overhead. The measured setup-latency saving already includes every cost and is the check on it.
