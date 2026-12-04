# High-scale study: graph memory in the extended framework

This folder is a copy of `edge-agentic-orchestration-v2` (the extended
framework behind the journal paper's Experiment 1), with one added system:

| system | what it is |
|---|---|
| `full_graph` | `full` with the global agent's flat memory replaced by graph memory |
| `full` | the extended framework, unchanged (flat memory) |
| `no_memory` | the Experiment 1 ablation: memory, rules and digest off |

The three run on the Experiment 1 workload and settings: `medium` profile,
6,000 requests per simulated 24 h Milan day, 1,200 devices, 10 zones,
5 seeds, Llama-3.2-3B as the SLM and Qwen2.5-7B as the LLM.

## What changes between `full` and `full_graph`

Only the global agent's memory ([src/graph_global_agent.py](src/graph_global_agent.py),
[src/graph_memory.py](src/graph_memory.py)):

| step of the global agent | `full` (flat) | `full_graph` (graph) |
|---|---|---|
| 1. memory | similar-case lookup keyed on (type, latency, priority, size, origin) | graph query: routes per (type, origin), pooled with nearby origins and similar types, scored with capacity, RTT, zone failures and rules |
| 2. rules | one rule per type, authored once | PREFERS edges with the same authoring bar, invalidated when their zone fails and then re-authored |
| 4. LLM prompt | `memory_hints.failed_zones` | the same, plus `graph_memory`: the top-3 zones with success rate, evidence, RTT, recent failure, rule |
| pre-emption victims | lowest priority, then nearest completion | same, with the victim type's past migration success as a tie-break within a priority level |
| learns from | placements and failed probes | the same, plus completions, displacements, zone failures and pre-emption outcomes |

Everything else is inherited unchanged: intent cache, zone agents, digest
scan, option pre-verification, the LLM call with verification and retry, the
rule chain and the 60 s negative-case list.

Fixed before any run (no tuning on this workload):
- Score weights are the setting both earlier studies chose on their dev seeds
  (`history`).
- A zone is reused once it has at least one recent success (decayed
  evidence ≥ 0.5, success rate ≥ 0.6). This is the same bar as the flat
  memory here, which reuses a case after one success.

## Checks done on this machine (smoke profile, mock LLM, not results)

- `full` and `no_memory` give identical non-latency metrics before and after
  the changes, so the copy and the added hooks do not alter Experiment 1's
  systems.
- 47 v2 unit tests plus 5 new graph-memory tests pass.

## Running it on the RTX machine (PowerShell)

Below, `<v2>` is the folder where Experiment 1 was run (the
`edge-agentic-orchestration-v2` checkout with `results\medium`), and `<models>`
is the `local_llm` folder that holds the `.gguf` files.

**1. Get the code** (in `Graph_agentic_orchestration`):
```powershell
git pull
```
```powershell
cd high_scale
```
```powershell
conda activate edge-orch
```
```powershell
python -m pip install -r requirements.txt
```

**2. Reuse Experiment 1's data, scenario and latency file**, so the workloads
are byte-identical to the paper's:
```powershell
python src\data_foundation.py --import-from <v2>
```
```powershell
New-Item -ItemType Directory -Force results\medium
```
```powershell
Copy-Item -Recurse <v2>\results\medium\scenario results\medium\scenario
```
```powershell
Copy-Item <v2>\src\latency_distributions.json src\latency_distributions.json
```

**3. Terminal 1: start the two model servers**, as for Experiment 1:
```powershell
cd <models>
```
```powershell
python start_server.py llama32_3b --port 8080 --also medium --also-port 8081
```

**4. Terminal 2: set the model environment** (inside `high_scale`):
```powershell
$env:LOCAL_LLM_URL_SLM="http://127.0.0.1:8080"; $env:LOCAL_LLM_URL_LLM="http://127.0.0.1:8081"
```
```powershell
$env:SLM_MODEL_LABEL="llama32_3b"; $env:LLM_MODEL_LABEL="medium"
```

**5. Quick check without the GPU** (about a minute):
```powershell
python main.py --profile smoke --systems graph_study --seeds 0
```

**6. The study**: 3 systems × 5 seeds. Phases 1–3 are skipped because step 2
supplied them. The time is not measured yet; from the quick profile it is
roughly 4–7 hours in total. Every finished run is saved, so re-running the
command after an interruption continues where it stopped.
```powershell
python main.py --profile medium --systems graph_study
```

**7. Analysis**, including the check that `full` and `no_memory` reproduce
Experiment 1:
```powershell
python scripts\graph_study.py --profile medium --exp1 <v2>\results\medium\runs
```

**8. Push the results** (the event logs are large and stay local):
```powershell
git add -f results/medium/runs/*/seed*.metrics.json results/medium/runs/*/seed*.graph.json.gz results/medium/graph_study
```
```powershell
git commit -m "High-scale graph study results (medium, Qwen2.5-7B)"; git push
```

## Outputs

`results/medium/graph_study/`:
- `summary.md` / `summary.csv`: every metric per system (mean ± 95% CI over
  seeds), the graph decision trace and graph size.
- `paired.csv`: graph − flat, graph − none and flat − none per metric, with
  paired t-tests and Holm correction over the primary metrics (acceptance,
  correct-type completion, new-type acceptance, LLM calls per request, setup
  latency, memory precision).
- `reproduction.csv`: `full` and `no_memory` here against Experiment 1.
- `fig_llm_over_time.png`, `fig_memory_over_time.png`,
  `fig_acceptance_over_time.png`: hourly curves (the warm-start view).

`results/medium/runs/full_graph/seed<k>.graph.json.gz` holds the graph at the
end of each run.

## Extended metrics (added after the first medium run)

All of them are computed from each run's event log by `src/metrics.py` and
reported by `scripts/graph_study.py`:

| question | where |
|---|---|
| task outcome vs flat and no memory | `summary.md` (accepted, completed, correct type, lost, escalated subset) |
| by case type | `case_split.csv`: service-type group (core / introduced later / new), latency class, priority, case familiarity (repeat, rare, new origin, new type) |
| by scale | `results/scale_study/` from `--scale quick,small,medium` (one row set per workload size) |
| LLM calls, tokens, latency incl. p95 / p99 | `summary.md` (per request, per escalation, prompt tokens per LLM call, setup p95/p99 overall and for escalated requests) |
| warm start as the memory fills | `warm_start.csv`, `fig_warm_start.png` (by escalations handled: 0-100, 100-300, ...), memory share and LLM calls per escalation in the first 300 escalations vs after |
| acceptance as load rises | `load_split.csv`, `fig_acceptance_vs_load.png` (hourly-arrival quartile; cluster utilisation at arrival) |
| cost of the memory and its net value | `net_value.csv` and the last table of `summary.md`: LLM calls, tokens and latency saved against no memory (and graph against flat) minus the memory's own cost (lookup, failed tries, extra prompt tokens, rule tokens, size) |

Case familiarity and the arrival quartiles are defined on the workload only,
so a request is in the same group for every system and the paired tests stay
valid.

**For the medium runs already done (no rerun, no GPU needed).** Everything
above except the memory's per-request overhead (lookup time + failed tries)
can be recomputed from the saved event logs:
```powershell
git pull
```
```powershell
python src\evaluator.py --profile medium --systems graph_study --recompute-metrics
```
```powershell
python scripts\graph_study.py --profile medium --exp1 <v2>\results\medium\runs
```

**The memory-overhead rows need a rerun** (they are logged per request only
by the new code; the logging does not change any decision, checked on the
smoke profile). Only the two systems with memory need it; `no_memory` has
no memory cost. `--from 5` matters: `--force` alone also re-runs phases
1-3 and would rebuild the workload, so it would no longer be Experiment 1's.
With the model servers running as above:
```powershell
python main.py --profile medium --systems full_graph,full --from 5 --force
```
```powershell
python scripts\graph_study.py --profile medium --exp1 <v2>\results\medium\runs
```

**Scale.** Run the same three systems at other workload sizes, then compare
(about 1/6 and 1/3 of the medium run time for quick and small):
```powershell
python main.py --profile quick --systems graph_study
```
```powershell
python main.py --profile small --systems graph_study
```
```powershell
python scripts\graph_study.py --scale quick,small,medium
```

Push the new outputs as before, plus `results/scale_study` and the other
profiles' `seed*.metrics.json` if they were run.

## Scale study: two days (pre-registered 2026-12-04, before any `twoday` run)

**Question.** Does graph memory's advantage over flat memory grow as the
same system handles more requests, with everything else the same?

**Why not more requests in one day.** A `large` profile (10,000 requests in
the 24 h day, 2,000 devices) was built first. Its load check showed the
problem: on a fixed day, more requests means either shorter services or
more load. Calibration gave large K = 64 (greedy acceptance 0.804) against
medium's K = 96 (0.857), and small had K = 1,024 (services about 11x
longer than medium's, 0.813). So a quick / small / medium / large ladder
compares service length and load as much as experience. `large` stays in
`config.py` but is not run.

**Design.** `twoday` = the medium day exactly, then a second day of the
same world; the memories keep everything they learned on day 1.

| | day 1 | day 2 |
|---|---|---|
| requests | medium's workload file, unchanged (6,000) | 6,000, fresh draw (seed + 1000) |
| arrival curve, zone mix, surge | Milan day | the same daily structure |
| devices | 1,200 | the same devices: same home zones, start where day 1 ended, keep their phrasing habits |
| service types | newcomers ramp in during the day | the day-1 newcomers are fully ramped (world hour + 24); crowd_safety stays registered |
| phrasing pools | widen during the day | fully open (continue from the end of day 1) |
| failures | medium's | fresh draw from the same Google-trace model |
| zones, nodes, K, models, memory settings | medium's (copied from `results/medium/scenario`) | the same |

Day 1 is therefore a replay of the medium run: each system's LLM disk cache
starts as a copy of its medium cache, so day 1 costs almost no GPU time and
gives the same answers. `reproduction_day1.csv` checks it. On the smoke
check, acceptance, memory share and escalation rate matched exactly; only
services still running at midnight can differ (a day-2 failure can displace
them, and their re-planning is charged to the day-1 request).

**Hypotheses** (graph - flat gap, day 2 against day 1):

| | prediction |
|---|---|
| H1 | the gap in LLM calls per escalation widens (graph saves more on day 2) |
| H2 | the gap in escalations decided by memory widens |
| H3 | graph's correct-type completion gain is at least as large on day 2 |
| H4 | from end of day 1 to end of day 2, graph memory grows much less than flat (size ratio), and graph lookup stays < 1 ms |
| H5 | graph's net time saved over flat (LLM time avoided minus memory overhead, per request) grows |

**Test.** Per seed: change = gap(day 2) - gap(day 1). Mean, 95% CI and a
paired t-test against 0 over the 5 seeds; Holm over H1-H3. A significant
change in graph's favour = "grows for graph"; otherwise "no clear change"
(the gap holds) or "shrinks". All are reported as found. Acceptance is not
expected to move; secondary metrics (no correction): LLM calls and tokens
per request, setup latency mean and p95, escalated correct completion,
losses after acceptance, failed memory tries, acceptance. Context columns:
escalations per request, intent-cache hit rate, requests per day.

**Run it** (after the medium study; model servers running as in step 3).
Build the two-day workloads (minutes, no model calls; prints the inherited
K, which must be medium's 96):
```powershell
python main.py --profile twoday --systems graph_study --to 3
```
The study (3 systems x 5 seeds; day 1 comes from the medium caches, so
about the GPU time of one medium study, ~5-8 h; resumes after an
interruption):
```powershell
python main.py --profile twoday --systems graph_study
```
Analysis (writes `results/twoday/graph_study/`, including `two_day.csv`,
`reproduction_day1.csv` and `fig_two_day.png`; the two-day tables are at
the end of `summary.md`):
```powershell
python scripts\graph_study.py --profile twoday
```

### Earlier plan, not run: 10,000 requests in one day

Kept for the record (see above for why it was replaced). It would have used
`python main.py --profile large --systems graph_study` and
`python scripts\graph_study.py --scale small,medium,large`; `--scale` and its
trend test (`trend.md`, `fig_gap_vs_scale.png`) remain available.
