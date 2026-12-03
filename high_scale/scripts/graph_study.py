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
  fig_llm_over_time.png      LLM calls per request per hour (warm-start curve)
  fig_memory_over_time.png   share of escalations decided by memory per hour
  fig_acceptance_over_time.png

    python scripts/graph_study.py --profile medium
    python scripts/graph_study.py --profile medium --exp1 ../../Edge-Orch-v2/results/medium/runs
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
    ("tokens_per_req_all", "Tokens / req", 1, ""),
    ("lat_setup_mean", "Setup latency mean (ms)", 1, ""),
    ("lat_setup_p95", "Setup latency p95 (ms)", 1, ""),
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
            runs.setdefault(s, {})[k] = v
    return runs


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
    a = ap.parse_args()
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
            res = paired(runs, *comp, key)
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
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")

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

    _figures(runs, present, out)
    print("\n".join(md))
    print(f"\nwritten to {out}/")


def _csv(path, rows):
    import csv
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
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
                ax.fill_between(x, mean - sd, mean + sd, color=COLOR[s], alpha=0.12, lw=0)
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


if __name__ == "__main__":
    main()
