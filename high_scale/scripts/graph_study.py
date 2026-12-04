#!/usr/bin/env python3
"""Graph vs flat vs no memory on the extended framework's workload.

Reads results/<profile>/runs/{full_graph,full,no_memory}/seed*.metrics.json
(and the saved graphs) and writes results/<profile>/graph_study/:

  summary.csv / summary.md   mean and 95% CI per system for every metric
  paired.csv                 graph - flat and graph - none per metric:
                             mean difference, 95% CI, paired t-test p,
                             Holm-corrected over the primary metrics
  reproduction.csv           full / no_memory here vs Experiment 1
                             (only with --exp1 <v2 results/medium/runs>)
  case_split.csv             outcome / LLM use / memory share per case type
                             (type group, latency class, priority, familiarity)
  load_split.csv             the same per load level (hourly-arrival quartile,
                             live cluster utilisation band)
  warm_start.csv             the same per block of escalations handled so far
  net_value.csv              what each memory saves against no memory (and graph
                             against flat) minus what the memory itself costs
  fig_llm_over_time.png      LLM calls per request per hour
  fig_memory_over_time.png   share of escalations decided by memory per hour
  fig_acceptance_over_time.png
  fig_warm_start.png         LLM calls and memory share vs escalations handled
  fig_acceptance_vs_load.png acceptance per load level

  With --scale small,medium,large also results/scale_study/:
    scale.csv / scale.md     the main metrics and graph - flat per profile
                             (workload size), plus a load check per profile
                             (K, greedy acceptance, share of requests arriving
                             at >= 85% utilisation, escalations / req, intent
                             cache hits and evictions)
    trend.csv / trend.md     per seed, the slope of the graph - flat gap
                             against log2(requests) (= change per doubling),
                             mean, 95% CI, t-test; Holm over H1-H3; memory
                             growth exponents (H4); net time saved (H5)
    fig_gap_vs_scale.png     the gaps and memory sizes against requests
  Only profiles on the 24 h day enter the trend (quick, a compressed day,
  is listed but not fitted).

  For a multi-day profile (twoday) also, at the end of summary.md:
    two_day.csv              each system per day; the graph - flat gap on
                             day 1 and day 2 and its change (paired by seed,
                             Holm over H1-H3); memory growth (H4)
    reproduction_day1.csv    day 1 against the one-day run it continues
    fig_two_day.png          LLM calls / escalation, memory share, correct
                             completion and memory size, day 1 vs day 2

    python scripts/graph_study.py --profile medium
    python scripts/graph_study.py --profile medium --exp1 ../../Edge-Orch-v2/results/medium/runs
    python scripts/graph_study.py --scale small,medium,large
"""
import argparse
import glob
import gzip
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import results_dir  # noqa: E402

SYSTEMS = ["full_graph", "full", "no_memory"]
LABEL = {"full_graph": "graph", "full": "flat", "no_memory": "none"}
COLOR = {"full_graph": "#2a6fdb", "full": "#e07b39", "no_memory": "#8a8a8a"}

# primary metrics: Holm correction is applied over this family
PRIMARY = ["acceptance_rate", "completed_correct_rate", "new_type_acceptance",
           "llm_invocations_per_req", "lat_setup_mean", "mem_first_precision"]
METRICS = [
    ("acceptance_rate", "Accepted", 100, "%"),
    ("completion_rate", "Completed", 100, "%"),
    ("completed_correct_rate", "Completed, correct type", 100, "%"),
    ("new_type_acceptance", "New types accepted", 100, "%"),
    ("acceptance_A", "Accepted, phase A", 100, "%"),
    ("acceptance_B", "Accepted, phase B", 100, "%"),
    ("acceptance_C", "Accepted, phase C", 100, "%"),
    ("acceptance_prio_high", "Accepted, high priority", 100, "%"),
    ("acceptance_prio_critical", "Accepted, critical priority", 100, "%"),
    ("locality_violation_rate", "Locality violations", 100, "%"),
    ("fail_rate_after_accept", "Lost after acceptance", 100, "%"),
    ("invocations_per_req", "Model calls / req", 1, ""),
    ("llm_invocations_per_req", "LLM calls / req", 1, ""),
    ("llm_per_escalation", "LLM calls / escalation", 1, ""),
    ("memory_share_of_escalations", "Escalations decided by memory", 100, "%"),
    ("mem_first_precision", "Memory: first suggestion succeeds", 100, "%"),
    ("mem_try_precision", "Memory: any suggestion succeeds", 100, "%"),
    ("mem_suggestions_per_100esc", "Memory suggestions tried / 100 esc.", 1, ""),
    ("completed_correct_escalated", "Escalated: completed, correct type", 100, "%"),
    ("escalation_success", "Escalated: accepted", 100, "%"),
    ("tokens_per_req_all", "Tokens / req", 1, ""),
    ("tokens_per_escalation", "Tokens / escalation", 1, ""),
    ("tokens_llm_in_per_call", "LLM prompt tokens / call", 1, ""),
    ("tokens_nonrequest_per_req", "Rule-authoring tokens / req", 1, ""),
    ("lat_setup_mean", "Setup latency mean (ms)", 1, ""),
    ("lat_setup_p95", "Setup latency p95 (ms)", 1, ""),
    ("lat_setup_p99", "Setup latency p99 (ms)", 1, ""),
    ("lat_setup_esc_mean", "Escalated: setup latency mean (ms)", 1, ""),
    ("lat_setup_esc_p95", "Escalated: setup latency p95 (ms)", 1, ""),
    ("lat_setup_esc_p99", "Escalated: setup latency p99 (ms)", 1, ""),
    ("lat_decision_esc_p95", "Escalated: decision latency p95 (ms)", 1, ""),
    ("warm_early_memory_share", "Esc. decided by memory, first 300 esc.", 100, "%"),
    ("warm_late_memory_share", "Esc. decided by memory, after 300 esc.", 100, "%"),
    ("warm_early_llm_per_esc", "LLM calls / escalation, first 300 esc.", 1, ""),
    ("warm_late_llm_per_esc", "LLM calls / escalation, after 300 esc.", 1, ""),
    ("memory_size_end", "Memory size at end (graph: routes, flat: cases)", 1, ""),
    ("mem_failed_tries_per_100esc", "Memory: failed tries / 100 esc.", 1, ""),
    ("mem_lookup_ms_mean", "Memory lookup (ms, mean)", 1, ""),
    ("mem_lookup_ms_p95", "Memory lookup (ms, p95)", 1, ""),
    ("mem_overhead_ms_per_esc", "Memory overhead / escalation (ms)", 1, ""),
    ("mem_overhead_share_of_setup", "Memory overhead share of setup latency", 100, "%"),
    ("preempt_per_100req", "Pre-emptions / 100 req", 1, ""),
    ("degrade_per_100req", "Degradations / 100 req", 1, ""),
    ("cross_zone_share", "Cross-zone placements", 100, "%"),
    ("graph_lookup_ms", "Graph lookup (ms, mean)", 1, ""),
    ("graph_nodes", "Graph nodes at end", 1, ""),
    ("graph_edges", "Graph edges at end", 1, ""),
]


def load(profile):
    runs = {}
    root = os.path.join(results_dir(profile), "runs")
    for s in SYSTEMS:
        for p in sorted(glob.glob(os.path.join(root, s, "seed*.metrics.json"))):
            k = int(os.path.basename(p)[4:].split(".")[0])
            m = json.load(open(p))
            v = dict(m["scalars"])
            st = m.get("meta", {}).get("system_stats", {})
            ft, fo = st.get("g_mem_first_try", 0), st.get("g_mem_first_ok", 0)
            tt, to = st.get("g_mem_try", 0), st.get("g_mem_try_ok", 0)
            esc = st.get("g_escalations", 0)
            v["cache_evictions"] = st.get("cache_evictions")
            v["cache_entries"] = st.get("cache_entries")
            if s != "no_memory":
                v["mem_first_precision"] = fo / ft if ft else None
                v["mem_try_precision"] = to / tt if tt else None
                v["mem_suggestions_per_100esc"] = 100 * tt / esc if esc else None
            gp = p.replace(".metrics.json", ".graph.json.gz")
            if os.path.exists(gp):
                g = json.load(gzip.open(gp, "rt"))
                v["graph_lookup_ms"] = g.get("lookup_ms", {}).get("mean")
                v["graph_nodes"] = g["size"]["nodes"]
                v["graph_edges"] = g["size"]["edges"]
                v["_trace"] = g.get("trace", {})
                v["_edges_by_relation"] = g["size"].get("edges_by_relation", {})
            v["_series"] = m.get("series", {}).get("calls_by_bin", {})
            v["_warm"] = m.get("series", {}).get("warm_curve", {})
            v["_tables"] = {k: m.get("tables", {}).get(k) for k in ("by_case", "by_load", "warm_start")}
            v.update(_early_late(v["_tables"]["warm_start"]))
            runs.setdefault(s, {})[k] = v
    return runs


NOT_PAIRED = {"memory_size_end"}   # routes (graph) vs cases (flat): sizes, not a difference
WARM_SPLIT = 300   # escalations: before = the memory is still filling, after = filled


def _early_late(ws):
    """Memory share and LLM calls per escalation over the first WARM_SPLIT
    escalations of the run and over the rest, weighted by escalations. The
    same cut for every system, unlike a threshold relative to each system's
    own final share."""
    out = {}
    if not ws:
        return out
    for part in ("early", "late"):
        blocks = [g for lab, g in ws.items()
                  if g and (int(lab.split("_")[0]) < WARM_SPLIT) == (part == "early")]
        n = sum(g.get("n") or 0 for g in blocks)
        for key, name in (("memory_share", "memory_share"), ("llm_per_escalation", "llm_per_esc")):
            xs = [(g.get(key), g.get("n") or 0) for g in blocks if g.get(key) is not None]
            w = sum(k for _, k in xs)
            out[f"warm_{part}_{name}"] = (sum(x * k for x, k in xs) / w) if w and n else None
    return out


def ci(xs):
    xs = np.array([x for x in xs if x is not None], float)
    if len(xs) == 0:
        return None, None, 0
    if len(xs) == 1:
        return float(xs[0]), None, 1
    h = stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs))
    return float(xs.mean()), float(h), len(xs)


def holm(ps):
    """Holm step-down adjusted p-values (dict key -> p)."""
    items = sorted((p, k) for k, p in ps.items() if p is not None)
    out, m, run = {}, len(items), 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def fmt(m, h, sc):
    if m is None:
        return "n/a"
    nd = 1 if sc == 100 or abs(m) >= 10 else 3
    s = f"{m * sc:.{nd}f}"
    return s + (f" ± {h * sc:.{nd}f}" if h is not None else "")


def paired(runs, a, b, key):
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    pairs = [(runs[a][k].get(key), runs[b][k].get(key)) for k in seeds]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if len(pairs) < 2:
        return None
    d = np.array([x - y for x, y in pairs], float)
    m, h, n = ci(d)
    p = None if np.allclose(d, d[0]) else float(stats.ttest_rel([x for x, _ in pairs],
                                                                [y for _, y in pairs]).pvalue)
    if p is None:
        p = 1.0 if abs(d[0]) < 1e-12 else 0.0
    return {"diff": m, "ci": h, "n": n, "p": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="medium")
    ap.add_argument("--exp1", default=None,
                    help="Experiment 1 runs folder (v2 results/medium/runs) for the reproduction check")
    ap.add_argument("--scale", default=None,
                    help="comma list of profiles (e.g. quick,small,medium): write results/scale_study/")
    a = ap.parse_args()
    if a.scale:
        _scale([p.strip() for p in a.scale.split(",") if p.strip()])
        return
    runs = load(a.profile)
    present = [s for s in SYSTEMS if runs.get(s)]
    if not present:
        sys.exit(f"no runs under {results_dir(a.profile)}/runs for {SYSTEMS}")
    out = os.path.join(results_dir(a.profile), "graph_study")
    os.makedirs(out, exist_ok=True)

    # --- summary ---------------------------------------------------------------
    rows = []
    for key, lab, sc, unit in METRICS:
        r = {"metric": key, "label": lab}
        for s in present:
            m, h, n = ci([v.get(key) for v in runs[s].values()])
            r[f"{s}_mean"], r[f"{s}_ci95"], r[f"{s}_n"] = (None if m is None else m * sc,
                                                           None if h is None else h * sc, n)
        rows.append(r)
    _csv(os.path.join(out, "summary.csv"), rows)

    # --- paired tests ----------------------------------------------------------------
    prow, praw = [], {}
    for comp in (("full_graph", "full"), ("full_graph", "no_memory"), ("full", "no_memory")):
        if not all(c in present for c in comp):
            continue
        for key, lab, sc, unit in METRICS:
            res = None if key in NOT_PAIRED else paired(runs, *comp, key)
            if res is None:
                continue
            row = {"comparison": f"{LABEL[comp[0]]} - {LABEL[comp[1]]}", "metric": key,
                   "label": lab, "diff": res["diff"] * sc,
                   "ci95": None if res["ci"] is None else res["ci"] * sc,
                   "n_seeds": res["n"], "p": res["p"], "p_holm": None}
            prow.append(row)
            if key in PRIMARY:
                praw[(row["comparison"], key)] = res["p"]
    for comp in {r["comparison"] for r in prow}:
        adj = holm({k: p for (c, k), p in praw.items() if c == comp})
        for r in prow:
            if r["comparison"] == comp and r["metric"] in adj:
                r["p_holm"] = adj[r["metric"]]
    _csv(os.path.join(out, "paired.csv"), prow)

    # --- markdown --------------------------------------------------------------------
    seeds = {s: sorted(runs[s]) for s in present}
    md = [f"# Graph vs flat vs no memory ({a.profile}; seeds {seeds})", "",
          "| metric | " + " | ".join(LABEL[s] for s in present) + " | graph - flat (95% CI) | p (Holm) |",
          "|---|" + "---|" * (len(present) + 2)]
    pidx = {(r["comparison"], r["metric"]): r for r in prow}
    for key, lab, sc, unit in METRICS:
        cells = []
        for s in present:
            m, h, _ = ci([v.get(key) for v in runs[s].values()])
            cells.append(fmt(m, h, sc))
        pr = pidx.get(("graph - flat", key))
        dcell = "" if pr is None else fmt(pr["diff"] / sc, None if pr["ci95"] is None else pr["ci95"] / sc, sc)
        pcell = "" if pr is None else (f"{pr['p']:.3g}" + (f" ({pr['p_holm']:.3g})" if pr["p_holm"] is not None else ""))
        md.append(f"| {lab}{' (' + unit + ')' if unit else ''} | " + " | ".join(cells) + f" | {dcell} | {pcell} |")
    if "full_graph" in present:
        tr, rel = {}, {}
        for v in runs["full_graph"].values():
            for k, x in v.get("_trace", {}).items():
                tr[k] = tr.get(k, 0) + x
            for k, x in v.get("_edges_by_relation", {}).items():
                rel[k] = rel.get(k, 0) + x
        n = len(runs["full_graph"])
        tot = sum(x for k, x in tr.items() if k.startswith("basis_")) or 1
        md += ["", "## Graph decision trace (graph fast-path placements, all seeds)", "",
               "| what decided | share |", "|---|---|"]
        md += [f"| {k[6:]} | {100 * x / tot:.1f}% |" for k, x in sorted(tr.items()) if k.startswith("basis_")]
        md += [f"| {k} | {x} placements |" for k, x in sorted(tr.items()) if not k.startswith("basis_")]
        md += ["", "## Graph edges at end of run (mean per seed)", "",
               "| relation | edges |", "|---|---|"]
        md += [f"| {k} | {x / n:.0f} |" for k, x in sorted(rel.items())]

    # --- reproduction check vs Experiment 1 ---------------------------------------
    if a.exp1:
        rep = []
        for s in ("full", "no_memory"):
            for p in sorted(glob.glob(os.path.join(a.exp1, s, "seed*.metrics.json"))):
                k = int(os.path.basename(p)[4:].split(".")[0])
                if k not in runs.get(s, {}):
                    continue
                e = json.load(open(p))["scalars"]
                h = runs[s][k]
                for key in ("acceptance_rate", "completed_correct_rate", "llm_invocations_per_req",
                            "invocations_per_req", "memory_share_of_escalations"):
                    rep.append({"system": s, "seed": k, "metric": key, "exp1": e.get(key),
                                "here": h.get(key),
                                "abs_diff": None if e.get(key) is None or h.get(key) is None
                                else abs(e[key] - h[key])})
        _csv(os.path.join(out, "reproduction.csv"), rep)

    md += _splits(runs, present, out)
    md += _net_value(runs, present, out)
    from config import PROFILES
    if PROFILES.get(a.profile, {}).get("days", 1) > 1:
        md += _two_day(runs, present, out, a.profile)
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    _figures(runs, present, out)
    _figures_extended(runs, present, out)
    print("\n".join(md))
    print(f"\nwritten to {out}/")


def _csv(path, rows):
    import csv
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _figures(runs, present, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    specs = [("llm_per_request", "LLM calls per request", "fig_llm_over_time.png", 1),
             ("memory_share_of_escalations", "Escalations decided by memory (%)",
              "fig_memory_over_time.png", 100),
             ("acceptance_rate", "Accepted (%)", "fig_acceptance_over_time.png", 100)]
    for key, ylab, fn, sc in specs:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        drawn = False
        for s in present:
            ys = [v["_series"].get(key) for v in runs[s].values() if v["_series"].get(key)]
            if not ys or (s == "no_memory" and key == "memory_share_of_escalations"):
                continue
            ed = next(v["_series"]["edges_s"] for v in runs[s].values() if v["_series"].get("edges_s"))
            x = (np.array(ed[:-1]) + np.array(ed[1:])) / 2 / 3600
            y = np.array([[np.nan if q is None else q for q in r] for r in ys], float) * sc
            mean = np.nanmean(y, axis=0)
            ax.plot(x, mean, color=COLOR[s], lw=2, label=LABEL[s])
            if y.shape[0] > 1:
                sd = np.nanstd(y, axis=0)
                ax.fill_between(x, np.maximum(mean - sd, 0), mean + sd, color=COLOR[s], alpha=0.12, lw=0)
            drawn = True
        if not drawn:
            plt.close(fig)
            continue
        ax.set_xlabel("simulated hour")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, fn), dpi=200)
        plt.close(fig)


# --- splits: case type, load, warm-start -------------------------------------------
SPLIT_METRICS = [("acceptance", "accepted", 100), ("completed_correct", "completed, correct type", 100),
                 ("escalation_success", "escalated: accepted", 100),
                 ("llm_per_escalation", "LLM calls / escalation", 1),
                 ("memory_share", "esc. decided by memory", 100),
                 ("lat_setup_p95", "setup p95 (ms)", 1)]
CASE_DIMS = [("type_group", "Service-type group", ["core", "introduced_later", "new"]),
             ("latency_class", "Latency class", ["realtime", "interactive", "batch"]),
             ("priority", "Priority", ["low", "normal", "high", "critical"]),
             ("familiarity", "Case familiarity", ["repeat", "rare", "new_origin", "new_type"])]
LOAD_DIMS = [("load_arr", "Hourly arrivals (quartile of the day's hours)", ["q1", "q2", "q3", "q4"]),
             ("load_util", "Cluster utilisation at arrival", ["lt50", "50_70", "70_85", "ge85"])]


def _split_rows(runs, present, prefix_of, dims, kind):
    rows, md = [], []
    for dim, title, vals in dims:
        md += ["", f"### {title}", "",
               "| group | n / seed | metric | " + " | ".join(LABEL[s] for s in present)
               + " | graph - flat | p |", "|---|---|---|" + "---|" * (len(present) + 2)]
        for val in vals:
            pre = prefix_of(dim, val)
            nkey = f"{pre}_n"
            nmean = ci([v.get(nkey) for v in runs[present[0]].values()])[0]
            if not nmean:
                continue
            for key, lab, sc in SPLIT_METRICS:
                full = f"{pre}_{key}"
                cells = {s: ci([v.get(full) for v in runs[s].values()]) for s in present}
                if all(c[0] is None for c in cells.values()):
                    continue
                if key == "memory_share" and "no_memory" in cells:
                    cells["no_memory"] = (None, None, 0)
                pr = paired(runs, "full_graph", "full", full) if \
                    {"full_graph", "full"} <= set(present) else None
                row = {"split": kind, "dimension": dim, "group": val, "n_per_seed": nmean,
                       "metric": key}
                for s in present:
                    m, h, _ = cells[s]
                    row[f"{s}_mean"] = None if m is None else m * sc
                    row[f"{s}_ci95"] = None if h is None else h * sc
                row["graph_minus_flat"] = None if pr is None else pr["diff"] * sc
                row["graph_minus_flat_ci95"] = None if pr is None or pr["ci"] is None else pr["ci"] * sc
                row["p"] = None if pr is None else pr["p"]
                rows.append(row)
                md.append(f"| {val} | {nmean:.0f} | {lab} | "
                          + " | ".join(fmt(cells[s][0], cells[s][1], sc) for s in present)
                          + " | " + ("" if pr is None else fmt(pr["diff"], pr["ci"], sc))
                          + " | " + ("" if pr is None else f"{pr['p']:.3g}") + " |")
    return rows, md


def _splits(runs, present, out):
    md = ["", "## Results by case type (requests of each kind; same requests in every system)"]
    rows, m = _split_rows(runs, present, lambda d, v: f"case_{d}_{v}", CASE_DIMS, "case")
    md += m + ["", "Familiarity: how often the same (service type, origin zone) arrived "
               "before in the workload: repeat >= 5, rare 1-4, new_origin = type seen only "
               "from other zones, new_type = first request of its type."]
    _csv(os.path.join(out, "case_split.csv"), rows)
    md += ["", "## Results as load rises"]
    rows, m = _split_rows(runs, present, lambda d, v: f"{d}_{v}", LOAD_DIMS, "load")
    md += m + ["", "Arrival quartile: the day's 24 hours ranked by arrivals (q4 = the six "
               "busiest hours; identical in every system). Utilisation band: mean zone "
               "utilisation at arrival (depends on the system's own placements)."]
    _csv(os.path.join(out, "load_split.csv"), rows)
    # warm start: blocks of escalations handled so far
    md += ["", "## Warm start: by escalations handled so far", "",
           "| escalations | metric | " + " | ".join(LABEL[s] for s in present) + " | graph - flat | p |",
           "|---|---|" + "---|" * (len(present) + 2)]
    wrows = []
    labs = []
    for s in present:
        for v in runs[s].values():
            for lab in (v.get("_tables", {}).get("warm_start") or {}):
                if lab not in labs:
                    labs.append(lab)
    labs.sort(key=lambda x: int(x.split("_")[0]))
    for lab in labs:
        for key, name, sc in (("llm_per_escalation", "LLM calls / escalation", 1),
                              ("memory_share", "esc. decided by memory", 100),
                              ("escalation_success", "escalated: accepted", 100)):
            full = f"warm_{lab}_{key}"
            cells = {s: ci([v.get(full) for v in runs[s].values()]) for s in present}
            if key == "memory_share" and "no_memory" in cells:
                cells["no_memory"] = (None, None, 0)
            pr = paired(runs, "full_graph", "full", full) if {"full_graph", "full"} <= set(present) else None
            row = {"block": lab, "metric": key}
            for s in present:
                row[f"{s}_mean"] = None if cells[s][0] is None else cells[s][0] * sc
                row[f"{s}_ci95"] = None if cells[s][1] is None else cells[s][1] * sc
                sizes = [((v.get("_tables", {}).get("warm_start") or {}).get(lab) or {}).get(
                    "memory_size_at_end") for v in runs[s].values()]
                row[f"{s}_memory_size"] = ci(sizes)[0]
            row["graph_minus_flat"] = None if pr is None else pr["diff"] * sc
            row["p"] = None if pr is None else pr["p"]
            wrows.append(row)
            md.append(f"| {lab.replace('_', '-')} | {name} | "
                      + " | ".join(fmt(cells[s][0], cells[s][1], sc) for s in present) + " | "
                      + ("" if pr is None else fmt(pr["diff"], pr["ci"], sc)) + " | "
                      + ("" if pr is None else f"{pr['p']:.3g}") + " |")
    _csv(os.path.join(out, "warm_start.csv"), wrows)
    return md


# --- net value of the memory --------------------------------------------------------
def _net_value(runs, present, out):
    """Per seed, against a base system: what the memory saves minus what it
    costs. gross_llm_ms = LLM calls avoided x the base's mean LLM decision
    latency; overhead = the memory's own lookup + failed tries (logged
    per request; n/a for runs written before that logging existed)."""
    comps = [(s, "no_memory") for s in ("full_graph", "full")] + [("full_graph", "full")]
    items = [
        ("llm_calls_saved_per_1k_req", "LLM calls saved / 1,000 req", 1),
        ("tokens_saved_per_req", "Tokens saved / req", 1),
        ("acceptance_gain", "Accepted (pp)", 100),
        ("correct_completion_gain", "Completed, correct type (pp)", 100),
        ("setup_saved_ms_mean", "Setup latency saved, mean (ms)", 1),
        ("setup_saved_ms_p95", "Setup latency saved, p95 (ms)", 1),
        ("gross_llm_ms_saved_per_req", "Gross: LLM time avoided / req (ms)", 1),
        ("memory_overhead_ms_per_req", "Cost: memory overhead / req (ms)", 1),
        ("net_ms_saved_per_req", "Net time saved / req (ms)", 1),
        ("benefit_cost_ratio", "Gross saving / memory overhead", 1),
        ("failed_tries_per_1k_req", "Cost: failed memory tries / 1,000 req", 1),
        ("extra_prompt_tokens_per_llm_call", "Cost: extra prompt tokens / LLM call", 1),
        ("rule_tokens_per_req", "Cost: rule-authoring tokens / req", 1),
        ("memory_size_end", "Cost: memory size at end (a vs b)", 1),
    ]
    rows, md = [], ["", "## Net value of the memory (per seed against the base, then mean ± 95% CI)", "",
                    "| quantity | " + " | ".join(f"{LABEL[a]} vs {LABEL[b]}" for a, b in comps) + " |",
                    "|---|" + "---|" * len(comps)]
    vals = {}
    for a, b in comps:
        if a not in present or b not in present:
            continue
        per = {k: [] for k, _, _ in items}
        for k in sorted(set(runs[a]) & set(runs[b])):
            x, y = runs[a][k], runs[b][k]

            def g(d, key):
                return d.get(key)

            def diff(key, sign=1):
                return None if g(x, key) is None or g(y, key) is None else sign * (g(x, key) - g(y, key))
            saved_llm = diff("llm_invocations_per_req", -1)
            llm_ms = g(y, "lat_memory_vs_llm_decision_b_mean") or g(x, "lat_memory_vs_llm_decision_b_mean")
            gross = None if saved_llm is None or llm_ms is None else saved_llm * llm_ms
            over = g(x, "mem_overhead_ms_per_req")
            over_b = g(y, "mem_overhead_ms_per_req") or 0.0 if b != "no_memory" else 0.0
            over_net = None if over is None else over - over_b
            per["llm_calls_saved_per_1k_req"].append(None if saved_llm is None else 1000 * saved_llm)
            per["tokens_saved_per_req"].append(diff("tokens_per_req_all", -1))
            per["acceptance_gain"].append(diff("acceptance_rate"))
            per["correct_completion_gain"].append(diff("completed_correct_rate"))
            per["setup_saved_ms_mean"].append(diff("lat_setup_mean", -1))
            per["setup_saved_ms_p95"].append(diff("lat_setup_p95", -1))
            per["gross_llm_ms_saved_per_req"].append(gross)
            per["memory_overhead_ms_per_req"].append(over_net)
            per["net_ms_saved_per_req"].append(None if gross is None or over_net is None else gross - over_net)
            per["benefit_cost_ratio"].append(None if gross is None or not over_net else gross / over_net)
            per["failed_tries_per_1k_req"].append(diff("mem_failed_tries_per_1k_req"))
            per["extra_prompt_tokens_per_llm_call"].append(diff("tokens_llm_in_per_call"))
            per["rule_tokens_per_req"].append(diff("tokens_nonrequest_per_req"))
            per["memory_size_end"].append(g(x, "memory_size_end"))
            per.setdefault("_memory_size_base", []).append(g(y, "memory_size_end"))
        for key, lab, sc in items:
            xs = [q for q in per[key] if q is not None]
            m, h, n = ci(xs)
            p = None
            if n >= 2 and not np.allclose(xs, xs[0]):
                p = float(stats.ttest_1samp(xs, 0.0).pvalue)
            vals[(a, b, key)] = (m, h, p)
            if key == "memory_size_end":
                vals[(a, b, "_base")] = ci([q for q in per["_memory_size_base"] if q is not None])
            rows.append({"comparison": f"{LABEL[a]} vs {LABEL[b]}", "quantity": key, "label": lab,
                         "mean": None if m is None else m * sc, "ci95": None if h is None else h * sc,
                         "n_seeds": n, "p_vs_zero": p})
    for key, lab, sc in items:
        cells = []
        for a, b in comps:
            m, h, p = vals.get((a, b, key), (None, None, None))
            if key == "memory_size_end":
                bm, bh, _ = vals.get((a, b, "_base"), (None, None, None))
                cells.append(f"{fmt(m, h, sc)} vs {fmt(bm, bh, sc)}")
                continue
            cells.append(fmt(m, h, sc) + ("" if p is None or key == "benefit_cost_ratio"
                                          else f" (p {p:.2g})"))
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    md += ["", "Gross = LLM calls avoided x the base system's mean LLM decision latency. "
           "Memory overhead = the memory lookup plus the latency of suggestions that did not fit "
           "(needs runs logged with mem_cost_logged; n/a otherwise). Net = gross - overhead. "
           "The measured setup-latency saving already includes every cost and is the check on it."]
    _csv(os.path.join(out, "net_value.csv"), rows)
    return md


# --- two-day scale study: day 2 against day 1 ----------------------------------------------
# (suffix of day<d>_<suffix>, label, scale, better, hypothesis)
DAY_METRICS = [
    ("llm_per_escalation", "LLM calls / escalation", 1, "lower", "H1"),
    ("memory_share", "Esc. decided by memory (pp)", 100, "higher", "H2"),
    ("completed_correct", "Completed, correct type (pp)", 100, "higher", "H3"),
    ("_net_ms", "Net time saved by graph over flat (ms / req)", 1, "higher", "H5"),
    ("llm_per_req", "LLM calls / req", 1, "lower", ""),
    ("tokens_per_req", "Tokens / req", 1, "lower", ""),
    ("lat_setup_mean", "Setup latency mean (ms)", 1, "lower", ""),
    ("lat_setup_p95", "Setup latency p95 (ms)", 1, "lower", ""),
    ("completed_correct_escalated", "Escalated: completed, correct type (pp)", 100, "higher", ""),
    ("lost_after_accept", "Lost after acceptance (pp)", 100, "lower", ""),
    ("mem_failed_per_100esc", "Failed memory tries / 100 esc.", 1, "lower", ""),
    ("acceptance", "Accepted (pp)", 100, "higher", ""),
]
DAY_PRIMARY = ["llm_per_escalation", "memory_share", "completed_correct"]
DAY_CONTEXT = [("escalation_rate", "Escalations / req", 1), ("cache_hit_rate", "Intent-cache hits (%)", 100),
               ("n", "Requests", 1), ("memory_size_at_end", "Memory size at end of day", 1)]


def _day_val(v, d, key, base=None):
    """Per-day value of one run; '_net_ms' needs the flat run of the same seed."""
    if key == "_net_ms":
        if base is None:
            return None
        lx, ly = v.get(f"day{d}_llm_per_req"), base.get(f"day{d}_llm_per_req")
        ms = base.get("lat_memory_vs_llm_decision_b_mean") or v.get("lat_memory_vs_llm_decision_b_mean")
        ox, oy = v.get(f"day{d}_mem_overhead_ms_per_req"), base.get(f"day{d}_mem_overhead_ms_per_req")
        if None in (lx, ly, ms, ox, oy):
            return None
        return (ly - lx) * ms - (ox - oy)
    return v.get(f"day{d}_{key}")


def _two_day(runs, present, out, profile):
    """Pre-registered two-day test (GRAPH_STUDY.md): does the graph - flat
    gap grow from day 1 to day 2 (6,000 -> 12,000 requests of experience,
    everything else the same)? Per seed: change = gap(day 2) - gap(day 1);
    mean, 95% CI, paired t-test; Holm over H1-H3."""
    md = ["", "## Two-day scale study: day 1 vs day 2 (same day, same load, same resources)", ""]
    if not {"full_graph", "full"} <= set(present):
        return md + ["(needs graph and flat runs)"]
    G, F = runs["full_graph"], runs["full"]
    seeds = sorted(set(G) & set(F))
    md += ["### Each system per day (mean ± 95% CI over seeds)", "",
           "| metric | " + " | ".join(f"{LABEL[s]} day 1 | {LABEL[s]} day 2" for s in present) + " |",
           "|---|" + "---|" * (2 * len(present))]
    rows = []
    for key, lab, sc, *_ in [m for m in DAY_METRICS if m[0] != "_net_ms"] + DAY_CONTEXT:
        cells = []
        for s in present:
            for d in (1, 2):
                m, h, _ = ci([_day_val(v, d, key) for v in runs[s].values()])
                cells.append(fmt(m, h, sc))
                rows.append({"table": "per_system", "system": LABEL[s], "day": d, "metric": key,
                             "mean": None if m is None else m * sc, "ci95": None if h is None else h * sc})
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    # gap per day and its change
    res = {}
    for key, lab, sc, better, hyp in DAY_METRICS:
        g1 = [_gap_day(G[k], F[k], 1, key) for k in seeds]
        g2 = [_gap_day(G[k], F[k], 2, key) for k in seeds]
        ch = [None if x is None or y is None else y - x for x, y in zip(g1, g2)]
        xs = [c for c in ch if c is not None]
        m, h, n = ci(xs)
        p = float(stats.ttest_1samp(xs, 0.0).pvalue) if n >= 2 and not np.allclose(xs, xs[0]) else None
        res[key] = (g1, g2, m, h, n, p)
    hp = holm({k: res[k][5] for k in DAY_PRIMARY})
    md += ["", "### Graph - flat gap on each day, and its change (day 2 - day 1, paired by seed)", "",
           "Verdict: a significant change (Holm p for H1-H3, else p < 0.05) in graph's favour = "
           "'grows for graph', against = 'shrinks', otherwise 'no clear change'.", "",
           "| hyp. | metric (graph - flat) | gap day 1 | gap day 2 | change | p | p (Holm) | verdict |",
           "|---|---|---|---|---|---|---|---|"]
    for key, lab, sc, better, hyp in DAY_METRICS:
        g1, g2, m, h, n, p = res[key]
        m1, h1, _ = ci(g1)
        m2, h2, _ = ci(g2)
        toward = None if m is None else ((m < 0) if better == "lower" else (m > 0))
        pv = hp.get(key, p)
        verdict = "no clear change" if pv is None or pv >= 0.05 else (
            "grows for graph" if toward else "shrinks")
        md.append(f"| {hyp} | {lab} | {fmt(m1, h1, sc)} | {fmt(m2, h2, sc)} | {fmt(m, h, sc)} | "
                  + ("" if p is None else f"{p:.3g}") + " | "
                  + (f"{hp[key]:.3g}" if key in hp else "") + f" | {verdict} |")
        rows.append({"table": "gap", "hypothesis": hyp, "metric": key, "label": lab,
                     "gap_day1": None if m1 is None else m1 * sc, "gap_day1_ci95": None if h1 is None else h1 * sc,
                     "gap_day2": None if m2 is None else m2 * sc, "gap_day2_ci95": None if h2 is None else h2 * sc,
                     "change": None if m is None else m * sc, "change_ci95": None if h is None else h * sc,
                     "n_seeds": n, "p": p, "p_holm": hp.get(key), "verdict": verdict})
    # H4: memory growth from end of day 1 to end of day 2
    md += ["", "### H4: memory size and lookup time", "",
           "| system | size end of day 1 | size end of day 2 | day 2 / day 1 | lookup ms (mean, whole run) |",
           "|---|---|---|---|---|"]
    for s in ("full_graph", "full"):
        a1 = [v.get("day1_memory_size_at_end") for v in runs[s].values()]
        a2 = [v.get("day2_memory_size_at_end") for v in runs[s].values()]
        ratio = [y / x for x, y in zip(a1, a2) if x and y is not None]
        lk = ci([v.get("mem_lookup_ms_mean") for v in runs[s].values()])
        md.append(f"| {LABEL[s]} ({'routes' if s == 'full_graph' else 'cases'}) | {fmt(*ci(a1)[:2], 1)} | "
                  f"{fmt(*ci(a2)[:2], 1)} | {fmt(*ci(ratio)[:2], 1)} | {fmt(lk[0], lk[1], 1)} |")
        rows.append({"table": "H4", "system": LABEL[s], "size_day1": ci(a1)[0], "size_day2": ci(a2)[0],
                     "growth_ratio": ci(ratio)[0], "growth_ratio_ci95": ci(ratio)[1], "lookup_ms": lk[0]})
    md += ["", "Day 1 is the medium day exactly; LLM calls for re-planning a day-1 service after "
           "midnight are charged to that (day-1) request, as in every run."]
    md += _day1_reproduction(runs, profile, out)
    _csv(os.path.join(out, "two_day.csv"), rows)
    _fig_two_day(runs, present, out)
    return md


def _gap_day(x, y, d, key):
    if key == "_net_ms":
        return _day_val(x, d, key, base=y)
    a, b = _day_val(x, d, key), _day_val(y, d, key)
    return None if a is None or b is None else a - b


def _day1_reproduction(runs, profile, out):
    """Day 1 of the two-day run against the one-day run it continues: every
    day-1 decision is made with the same history, so these should agree
    (up to re-planning after midnight, which only the two-day run has)."""
    from config import PROFILES
    base = PROFILES[profile].get("day1_from")
    if not base:
        return []
    ref = load(base)
    pairs = (("day1_acceptance", "acceptance_rate"), ("day1_completed_correct", "completed_correct_rate"),
             ("day1_llm_per_escalation", "llm_per_escalation"),
             ("day1_memory_share", "memory_share_of_escalations"), ("day1_escalation_rate", "escalation_rate"))
    rows = []
    for s in SYSTEMS:
        for k in sorted(set(runs.get(s, {})) & set(ref.get(s, {}))):
            for a, b in pairs:
                x, y = runs[s][k].get(a), ref[s][k].get(b)
                rows.append({"system": s, "seed": k, "metric": b, f"{base}": y, "day1": x,
                             "abs_diff": None if x is None or y is None else abs(x - y)})
    if not rows:
        return ["", f"(day-1 reproduction: no {base} runs on this machine)"]
    _csv(os.path.join(out, "reproduction_day1.csv"), rows)
    worst = {}
    for r in rows:
        if r["abs_diff"] is not None:
            worst[(r["system"], r["metric"])] = max(worst.get((r["system"], r["metric"]), 0), r["abs_diff"])
    md = ["", f"### Day-1 reproduction against {base} (largest |difference| over seeds)", "",
          "| system | " + " | ".join(b for _, b in pairs) + " |", "|---|" + "---|" * len(pairs)]
    for s in SYSTEMS:
        if any(k[0] == s for k in worst):
            md.append(f"| {LABEL[s]} | " + " | ".join(
                "n/a" if (s, b) not in worst else f"{worst[(s, b)]:.4f}" for _, b in pairs) + " |")
    return md


def _fig_two_day(runs, present, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    panels = [("llm_per_escalation", "LLM calls / escalation", 1),
              ("memory_share", "Esc. decided by memory (%)", 100),
              ("completed_correct", "Completed, correct type (%)", 100),
              ("memory_size_at_end", "Memory size at end of day", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.3))
    for ax, (key, lab, sc) in zip(axes, panels):
        for i, s in enumerate(present):
            if key in ("memory_share", "memory_size_at_end") and s == "no_memory":
                continue
            ms, hs = [], []
            for d in (1, 2):
                m, h, _ = ci([v.get(f"day{d}_{key}") for v in runs[s].values()])
                ms.append(np.nan if m is None else m * sc)
                hs.append(0 if h is None else h * sc)
            ax.errorbar(np.array([1, 2]) + (i - 1) * 0.04, ms, yerr=hs, color=COLOR[s], lw=2,
                        marker="o", capsize=3, label=LABEL[s])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["day 1", "day 2\n(memory carries over)"])
        ax.set_xlim(0.7, 2.3)
        ax.set_ylabel(lab)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_two_day.png"), dpi=200)
    plt.close(fig)


# --- scale: the same study at several workload sizes --------------------------------------
SCALE_METRICS = [("acceptance_rate", "Accepted (%)", 100), ("completed_correct_rate", "Completed, correct type (%)", 100),
                 ("llm_invocations_per_req", "LLM calls / req", 1), ("llm_per_escalation", "LLM calls / escalation", 1),
                 ("memory_share_of_escalations", "Esc. decided by memory (%)", 100),
                 ("tokens_per_req_all", "Tokens / req", 1), ("lat_setup_mean", "Setup mean (ms)", 1),
                 ("lat_setup_p95", "Setup p95 (ms)", 1), ("mem_failed_tries_per_100esc", "Failed memory tries / 100 esc.", 1),
                 ("memory_size_end", "Memory size at end", 1)]


LOAD_BANDS = ["lt50", "50_70", "70_85", "ge85"]


def _calibration(prof):
    p = os.path.join(results_dir(prof), "scenario", "calibration.json")
    if not os.path.exists(p):
        return {}
    c = json.load(open(p))
    return {"K": c.get("K"), "greedy_acceptance": c.get("greedy_acceptance_at_K")}


def _load_check(runs, prof):
    """Is the load comparable across sizes? Per profile: K and the greedy
    acceptance it was calibrated to, and (flat system, mean over seeds) the
    share of requests arriving with the cluster >= 85% busy, escalations per
    request, intent-cache hit rate and evictions."""
    cal = _calibration(prof)
    sysname = "full" if runs.get("full") else next(iter(runs))
    vs = list(runs[sysname].values())

    def busy(v):
        ns = [v.get(f"load_util_{b}_n") for b in LOAD_BANDS]
        if any(n is None for n in ns) or not sum(ns):
            return None
        return ns[-1] / sum(ns)
    out = {"K": cal.get("K"), "greedy_acceptance": cal.get("greedy_acceptance"),
           "busy_share": ci([busy(v) for v in vs])[0],
           "escalations_per_req": ci([v.get("escalation_rate") for v in vs])[0],
           "cache_hit_rate": ci([v.get("cache_hit_rate") for v in vs])[0],
           "cache_evictions": ci([v.get("cache_evictions") for v in vs])[0],
           "seeds": len(vs)}
    return out


def _f(x, nd=3, sc=1):
    return "n/a" if x is None else f"{x * sc:.{nd}f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _scale(profiles):
    from config import PROFILES
    rows, md = [], ["# Graph vs flat vs no memory across workload sizes", ""]
    all_runs, loads = {}, {}
    for prof in profiles:
        runs = load(prof)
        present = [s for s in SYSTEMS if runs.get(s)]
        if not present:
            sys.exit(f"no runs for profile {prof} under {results_dir(prof)}/runs - nothing written "
                     "(run it first, or leave it out of --scale)")
        all_runs[prof] = runs
        cfg = PROFILES.get(prof, {})
        nreq = cfg.get("n_requests")
        md += [f"## {prof} ({nreq} requests, {cfg.get('n_devices')} devices, "
               f"{cfg.get('horizon_s', 0) / 3600:.0f} h day, seeds {sorted(runs[present[0]])})", "",
               "| metric | " + " | ".join(LABEL[s] for s in present) + " | graph - flat | p |",
               "|---|" + "---|" * (len(present) + 2)]
        for key, lab, sc in SCALE_METRICS:
            cells = {s: ci([v.get(key) for v in runs[s].values()]) for s in present}
            pr = paired(runs, "full_graph", "full", key) if {"full_graph", "full"} <= set(present) and key not in NOT_PAIRED else None
            row = {"profile": prof, "n_requests": nreq, "metric": key}
            for s in present:
                row[f"{s}_mean"] = None if cells[s][0] is None else cells[s][0] * sc
                row[f"{s}_ci95"] = None if cells[s][1] is None else cells[s][1] * sc
            row["graph_minus_flat"] = None if pr is None else pr["diff"] * sc
            row["p"] = None if pr is None else pr["p"]
            rows.append(row)
            md.append(f"| {lab} | " + " | ".join(fmt(cells[s][0], cells[s][1], sc) for s in present)
                      + " | " + ("" if pr is None else fmt(pr["diff"], pr["ci"], sc)) + " | "
                      + ("" if pr is None else f"{pr['p']:.3g}") + " |")
        md.append("")
        loads[prof] = _load_check(runs, prof)
        for k, val in loads[prof].items():
            rows.append({"profile": prof, "n_requests": nreq, "metric": f"load_{k}", "full_mean": val})
    if loads:
        md += ["## Load check (is the load comparable across sizes?)", "",
               "| profile | requests | devices | K | greedy acceptance at K | requests arriving at >= 85% "
               "utilisation | escalations / req | intent-cache hit rate | intent-cache evictions |",
               "|---|---|---|---|---|---|---|---|---|"]
        for prof, L in loads.items():
            cfg = PROFILES.get(prof, {})
            md.append(f"| {prof} | {cfg.get('n_requests')} | {cfg.get('n_devices')} | {_f(L['K'], 3)} | "
                      f"{_pct(L['greedy_acceptance'])} | {_pct(L['busy_share'])} | "
                      f"{_f(L['escalations_per_req'])} | {_pct(L['cache_hit_rate'])} | "
                      f"{_f(L['cache_evictions'], 0)} |")
        md += ["", "K = lifetime scale chosen by calibration so that a greedy placer accepts 80-90% "
               "(n/a when results/<profile>/scenario/calibration.json is not on this machine). "
               "Utilisation, escalations and cache columns: flat system, mean over seeds.", ""]
    out = os.path.join(os.path.dirname(results_dir(profiles[0])), "scale_study")
    os.makedirs(out, exist_ok=True)
    md += _trend(all_runs, out)
    _csv(os.path.join(out, "scale.csv"), rows)
    open(os.path.join(out, "scale.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"written to {out}/")


# graph - flat gap against workload size. (key, label, scale, better, hypothesis)
TREND = [
    ("llm_per_escalation", "LLM calls / escalation", 1, "lower", "H1"),
    ("memory_share_of_escalations", "Esc. decided by memory (pp)", 100, "higher", "H2"),
    ("completed_correct_rate", "Completed, correct type (pp)", 100, "higher", "H3"),
    ("_net_ms_vs_flat", "Net time saved by graph over flat (ms / req)", 1, "higher", "H5"),
    ("llm_invocations_per_req", "LLM calls / req", 1, "lower", ""),
    ("warm_late_llm_per_esc", "LLM calls / escalation after 300 esc.", 1, "lower", ""),
    ("warm_late_memory_share", "Esc. decided by memory after 300 esc. (pp)", 100, "higher", ""),
    ("tokens_per_req_all", "Tokens / req", 1, "lower", ""),
    ("lat_setup_mean", "Setup latency mean (ms)", 1, "lower", ""),
    ("lat_setup_p95", "Setup latency p95 (ms)", 1, "lower", ""),
    ("completed_correct_escalated", "Escalated: completed, correct type (pp)", 100, "higher", ""),
    ("fail_rate_after_accept", "Lost after acceptance (pp)", 100, "lower", ""),
    ("mem_failed_tries_per_100esc", "Failed memory tries / 100 esc.", 1, "lower", ""),
    ("acceptance_rate", "Accepted (pp)", 100, "higher", ""),
]
TREND_PRIMARY = ["llm_per_escalation", "memory_share_of_escalations", "completed_correct_rate"]


def _net_vs_flat(x, y):
    """Graph run x against flat run y of the same seed: LLM time avoided
    (calls saved x flat's mean LLM decision latency) minus graph's extra
    memory overhead. Same definition as net_value.csv, graph vs flat."""
    lx, ly = x.get("llm_invocations_per_req"), y.get("llm_invocations_per_req")
    ms = y.get("lat_memory_vs_llm_decision_b_mean") or x.get("lat_memory_vs_llm_decision_b_mean")
    ox, oy = x.get("mem_overhead_ms_per_req"), y.get("mem_overhead_ms_per_req")
    if None in (lx, ly, ms, ox, oy):
        return None
    return (ly - lx) * ms - (ox - oy)


def _gap(x, y, key):
    if key == "_net_ms_vs_flat":
        return _net_vs_flat(x, y)
    a, b = x.get(key), y.get(key)
    return None if a is None or b is None else a - b


def _slope_stats(per_seed):
    """per_seed: {seed: [(log2 n, value), ...]} -> slopes, mean, CI, p."""
    sl = []
    for pts in per_seed.values():
        pts = [(u, w) for u, w in pts if w is not None]
        if len(pts) >= 2 and len({u for u, _ in pts}) >= 2:
            sl.append(float(np.polyfit([u for u, _ in pts], [w for _, w in pts], 1)[0]))
    m, h, n = ci(sl)
    p = float(stats.ttest_1samp(sl, 0.0).pvalue) if n >= 2 and not np.allclose(sl, sl[0]) else None
    return {"slope": m, "ci": h, "n": n, "p": p}


def _trend(all_runs, out):
    """Pre-registered test (GRAPH_STUDY.md): does the graph - flat gap grow
    with the number of requests? Per seed (seeds present at every size, both
    systems), fit gap ~ log2(requests); report the mean slope (= change in the
    gap per doubling of requests), its 95% CI and a one-sample t-test; Holm
    over H1-H3. H4: memory size growth exponent per system (slope of
    log size on log requests; 1 = grows like the requests)."""
    from config import PROFILES, HORIZON_S
    profs = [p for p in all_runs if PROFILES.get(p, {}).get("horizon_s") == HORIZON_S
             and {"full_graph", "full"} <= set(all_runs[p])]
    skipped = [p for p in all_runs if p not in profs]
    md = ["## Trend: does the graph - flat gap grow with workload size?", ""]
    if len(profs) < 2:
        return md + ["(needs at least two 24 h profiles with graph and flat runs)", ""]
    profs.sort(key=lambda p: PROFILES[p]["n_requests"])
    nreq = {p: PROFILES[p]["n_requests"] for p in profs}
    seeds = sorted(set.intersection(*[set(all_runs[p]["full_graph"]) & set(all_runs[p]["full"])
                                      for p in profs]))
    md += [f"Sizes: {', '.join(f'{p} ({nreq[p]})' for p in profs)}; seeds in every size: {seeds}."
           + (f" Not fitted: {', '.join(skipped)} (not the 24 h day, or no graph/flat runs)." if skipped else ""),
           "Slope = change in the graph - flat gap per doubling of requests (fit per seed, then mean "
           "± 95% CI, t-test against 0). Verdict: a significant slope (Holm p for H1-H3, else p < 0.05) "
           "in graph's favour = 'grows for graph', against = 'shrinks', otherwise 'no clear trend'.", "",
           "| hyp. | metric (graph - flat) | " + " | ".join(f"gap at {nreq[p]}" for p in profs)
           + " | slope per doubling | p | p (Holm) | verdict |",
           "|---|---|" + "---|" * (len(profs) + 4)]
    rows, res = [], {}
    for key, lab, sc, better, hyp in TREND:
        gaps = {p: [_gap(all_runs[p]["full_graph"][k], all_runs[p]["full"][k], key) for k in seeds]
                for p in profs}
        per_seed = {k: [(np.log2(nreq[p]), gaps[p][i]) for p in profs] for i, k in enumerate(seeds)}
        st = _slope_stats(per_seed)
        res[key] = (gaps, st)
    hp = holm({k: res[k][1]["p"] for k in TREND_PRIMARY})
    for key, lab, sc, better, hyp in TREND:
        gaps, st = res[key]
        cells = []
        for p in profs:
            m, h, _ = ci(gaps[p])
            cells.append(fmt(m, h, sc))
        toward = None
        if st["slope"] is not None:
            toward = (st["slope"] < 0) if better == "lower" else (st["slope"] > 0)
        pv = hp.get(key, st["p"])
        verdict = ("no clear trend" if pv is None or pv >= 0.05
                   else ("grows for graph" if toward else "shrinks"))
        md.append(f"| {hyp} | {lab} | " + " | ".join(cells) + " | " + fmt(st["slope"], st["ci"], sc)
                  + " | " + ("" if st["p"] is None else f"{st['p']:.3g}") + " | "
                  + (f"{hp[key]:.3g}" if key in hp else "") + " | "
                  + verdict + " |")
        row = {"hypothesis": hyp, "metric": key, "label": lab, "better": better,
               "slope_per_doubling": None if st["slope"] is None else st["slope"] * sc,
               "slope_ci95": None if st["ci"] is None else st["ci"] * sc,
               "n_seeds": st["n"], "p": st["p"], "p_holm": hp.get(key), "toward_graph": toward,
               "verdict": verdict}
        for p in profs:
            m, h, _ = ci(gaps[p])
            row[f"gap_{nreq[p]}"] = None if m is None else m * sc
            row[f"gap_{nreq[p]}_ci95"] = None if h is None else h * sc
        rows.append(row)
    # H4: memory size growth and lookup time
    md += ["", "### H4: memory size and lookup time against workload size", "",
           "| system | " + " | ".join(f"size at {nreq[p]}" for p in profs)
           + " | growth exponent (1 = like the requests) | " + " | ".join(f"lookup ms at {nreq[p]}" for p in profs) + " |",
           "|---|" + "---|" * (2 * len(profs) + 1)]
    for s in ("full_graph", "full"):
        sizes = {p: [all_runs[p][s][k].get("memory_size_end") for k in seeds] for p in profs}
        per_seed = {k: [(np.log2(nreq[p]), None if not sizes[p][i] else float(np.log2(sizes[p][i])))
                        for p in profs] for i, k in enumerate(seeds)}
        st = _slope_stats(per_seed)
        looks = {p: ci([all_runs[p][s][k].get("mem_lookup_ms_mean") for k in seeds]) for p in profs}
        md.append(f"| {LABEL[s]} ({'routes' if s == 'full_graph' else 'cases'}) | "
                  + " | ".join(fmt(*ci(sizes[p])[:2], 1) for p in profs) + " | "
                  + fmt(st["slope"], st["ci"], 1) + " | "
                  + " | ".join(fmt(looks[p][0], looks[p][1], 1) for p in profs) + " |")
        row = {"hypothesis": "H4", "metric": f"memory_growth_exponent_{LABEL[s]}",
               "slope_per_doubling": st["slope"], "slope_ci95": st["ci"], "n_seeds": st["n"], "p": st["p"]}
        for p in profs:
            row[f"size_{nreq[p]}"] = ci(sizes[p])[0]
            row[f"lookup_ms_{nreq[p]}"] = looks[p][0]
        rows.append(row)
    md += ["", "Growth exponent: slope of log2(memory size) on log2(requests), per seed. "
           "H4 expects graph well below flat, and graph lookup under 1 ms at every size.", ""]
    _csv(os.path.join(out, "trend.csv"), rows)
    open(os.path.join(out, "trend.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    _fig_gap(all_runs, profs, nreq, seeds, out)
    return md


def _fig_gap(all_runs, profs, nreq, seeds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    x = np.array([nreq[p] for p in profs], float)
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.3))
    panels = [("llm_per_escalation", "LLM calls / escalation\n(graph - flat)", 1),
              ("memory_share_of_escalations", "Esc. decided by memory, pp\n(graph - flat)", 100),
              ("completed_correct_rate", "Completed, correct type, pp\n(graph - flat)", 100)]
    for ax, (key, lab, sc) in zip(axes, panels):
        g = np.array([[_gap(all_runs[p]["full_graph"][k], all_runs[p]["full"][k], key) or np.nan
                       for p in profs] for k in seeds], float) * sc
        for row in g:
            ax.plot(x, row, color=COLOR["full_graph"], alpha=0.25, lw=1)
        m = np.nanmean(g, axis=0)
        h = np.array([ci(list(g[:, j][~np.isnan(g[:, j])]))[1] or 0 for j in range(len(profs))])
        ax.errorbar(x, m, yerr=h, color=COLOR["full_graph"], lw=2, marker="o", capsize=3)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(v):,}" for v in x])
        ax.set_xlabel("requests per day")
        ax.set_ylabel(lab)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax = axes[3]
    for s, mk in (("full_graph", "o"), ("full", "s")):
        ys = [ci([all_runs[p][s][k].get("memory_size_end") for k in seeds]) for p in profs]
        ax.errorbar(x, [y[0] for y in ys], yerr=[y[1] or 0 for y in ys], color=COLOR[s], lw=2,
                    marker=mk, capsize=3, label=f"{LABEL[s]} ({'routes' if s == 'full_graph' else 'cases'})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v):,}" for v in x])
    ax.set_xlabel("requests per day")
    ax.set_ylabel("memory size at end of day")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_gap_vs_scale.png"), dpi=200)
    plt.close(fig)


def _figures_extended(runs, present, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # warm start: x = escalations handled so far (removes the daily load curve)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    drawn = False
    for ax, key, ylab, sc in ((axes[0], "llm_per_escalation", "LLM calls per escalation", 1),
                              (axes[1], "memory_share", "Escalations decided by memory (%)", 100)):
        for s in present:
            if key == "memory_share" and s == "no_memory":
                continue
            curves = [v["_warm"] for v in runs[s].values() if v.get("_warm", {}).get("escalations")]
            if not curves:
                continue
            L = min(len(c["escalations"]) for c in curves)
            x = np.array(curves[0]["escalations"][:L])
            y = np.array([c[key][:L] for c in curves], float) * sc
            mean = y.mean(axis=0)
            ax.plot(x, mean, color=COLOR[s], lw=2, label=LABEL[s])
            if y.shape[0] > 1:
                sd = y.std(axis=0)
                ax.fill_between(x, np.maximum(mean - sd, 0), mean + sd, color=COLOR[s], alpha=0.12, lw=0)
            drawn = True
        ax.set_xlabel("escalations handled so far")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    if drawn:
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_warm_start.png"), dpi=200)
    plt.close(fig)
    # acceptance as load rises
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    drawn = False
    for ax, (dim, title, vals), xl in ((axes[0], LOAD_DIMS[0], ["Q1\nquietest", "Q2", "Q3", "Q4\nbusiest"]),
                                       (axes[1], LOAD_DIMS[1], ["<50%", "50-70%", "70-85%", ">=85%"])):
        for s in present:
            ms, hs = [], []
            for val in vals:
                m, h, _ = ci([v.get(f"{dim}_{val}_acceptance") for v in runs[s].values()])
                ms.append(np.nan if m is None else 100 * m)
                hs.append(0 if h is None else 100 * h)
            if np.all(np.isnan(ms)):
                continue
            ax.errorbar(range(len(vals)), ms, yerr=hs, color=COLOR[s], lw=2, marker="o", ms=5,
                        capsize=3, label=LABEL[s])
            drawn = True
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(xl)
        ax.set_xlabel("hourly arrivals" if dim == "load_arr" else "cluster utilisation at arrival")
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    axes[0].set_ylabel("Accepted (%)")
    lo = axes[0].get_ylim()[0]
    axes[0].set_ylim(max(lo, 0), 100.5)
    if drawn:
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_acceptance_vs_load.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
