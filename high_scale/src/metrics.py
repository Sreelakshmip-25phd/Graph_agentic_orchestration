"""Phase 10 - every metric, computed ONLY from a telemetry.Telemetry log.

compute(tel) -> {"scalars": {flat numeric metrics used for CIs / paired
tests}, "series": {time series}, "tables": {breakdowns}}. It refuses to run
on incomplete records (Telemetry.assert_complete).

The nine target metrics:
 (1) SLM/LLM calls over time          series.calls_by_bin, scalars calls_*
     cumulative + windowed, split cache-hit vs SLM vs LLM, fresh vs disk
 (2) services placed                  scalars acceptance*, tables per phase/zone/priority
 (3) successful completion            scalars completion_rate (never = acceptance)
 (4) execution/placement failures     scalars fail_* by cause
 (5) latency                          scalars lat_* incl. the three comparisons
 (6) multi-model comparison           local_llm/model_compare.py output (not a sim metric)
 (7) escalation & cache-hit over time series.*_by_bin
 (8) pre-emption / degradation        tables.preemption, scalars preempt_*, degrade_*
 (9) token cost per request           scalars tokens_* by role and prompt/completion
plus load balance (utilisation variance across zones / nodes), per-zone
placement counts, translation accuracy, locality violations, and the
call-reduction trend (does per-request model usage fall over time?).

Three outcomes are always kept apart:
  acceptance          placed at all, immediately on arrival
  completion          ran to its natural end (not lost to eviction/failure)
  escalation success  of the requests that needed escalation, share placed
"""
from collections import Counter, defaultdict

import numpy as np

from scenario import PRIORITIES, SERVICE_TYPES, latency_class_of

MEMORY_SOURCES = ("memory",)
LLM_SOURCES = ("llm_fresh", "llm_cached_disk")


def _stats(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    a = np.asarray(xs)
    return {"n": len(xs), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95))}


def _rate(num, den):
    return float(num) / den if den else None


def _slope(y, w=None):
    """Weighted least-squares slope of y over bin index (per bin)."""
    y = np.asarray(y, float)
    x = np.arange(len(y), dtype=float)
    ok = ~np.isnan(y)
    if ok.sum() < 3:
        return None
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    x, y, w = x[ok], y[ok], w[ok]
    if w.sum() == 0:
        return None
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    den = np.sum(w * (x - xm) ** 2)
    return float(np.sum(w * (x - xm) * (y - ym)) / den) if den else None


def invocations(r):
    """SLM + LLM invocations charged to one request (simulated world:
    fresh and disk-cached both count as invocations; errors don't)."""
    c = r.calls
    return (c["slm_fresh"] + c["slm_cached_disk"], c["llm_fresh"] + c["llm_cached_disk"])


def compute(tel, n_bins=24):
    tel.assert_complete()
    R = sorted(tel.requests.values(), key=lambda r: r.send_time)
    n = len(R)
    meta = tel.meta
    horizon = float(meta.get("horizon_s") or (max(r.send_time for r in R) + 1.0))
    edges = np.linspace(0.0, horizon, n_bins + 1)

    def b(t):
        return int(min(max(np.searchsorted(edges, t, side="right") - 1, 0), n_bins - 1))

    S, series, tables = {}, {}, {}

    # --- (2)(3) outcomes -------------------------------------------------------
    acc = np.array([r.accepted for r in R])
    comp = np.array([r.end_cause == "completed" for r in R])
    esc = np.array([r.escalated for r in R])
    st_ok = np.array([bool(r.service_type_correct) for r in R])
    S["n_requests"] = n
    S["acceptance_rate"] = float(acc.mean()) if n else None
    S["completion_rate"] = float(comp.mean()) if n else None
    S["completed_correct_rate"] = float((comp & st_ok).mean()) if n else None
    S["escalation_rate"] = float(esc.mean()) if n else None
    S["escalation_success"] = float(acc[esc].mean()) if esc.any() else None
    S["rejection_rate"] = float(np.mean([r.end_cause == "rejected" for r in R])) if n else None
    for ph in sorted({r.phase for r in R}):
        m = np.array([r.phase == ph for r in R])
        S[f"acceptance_{ph}"] = float(acc[m].mean())
        S[f"completion_{ph}"] = float(comp[m].mean())
    tables["per_origin_zone"] = {z: {"n": int(m.sum()), "acceptance": float(acc[m].mean()),
                                     "completion": float(comp[m].mean())}
                                 for z in sorted({r.origin_zone for r in R})
                                 for m in [np.array([r.origin_zone == z for r in R])]}
    tables["per_priority"] = {p: {"n": int(m.sum()), "acceptance": float(acc[m].mean()),
                                  "completion": float(comp[m].mean())}
                              for p in PRIORITIES
                              for m in [np.array([r.priority_true == p for r in R])] if m.any()}
    for p, v in tables["per_priority"].items():
        S[f"acceptance_prio_{p}"] = v["acceptance"]
    placed_zone = Counter(r.zone_final for r in R if r.accepted)
    tables["placements_per_zone"] = dict(sorted(placed_zone.items()))
    S["cross_zone_share"] = _rate(sum(r.cross_zone for r in R if r.accepted), int(acc.sum()))
    tables["paths"] = dict(Counter(r.path for r in R))
    tables["actions"] = dict(Counter(r.action for r in R))
    tables["decision_sources"] = dict(Counter(r.decision_source for r in R))
    for p, c in tables["paths"].items():
        S[f"path_{p}_share"] = c / n

    # locality: a zone_local service placed outside its origin zone
    viol = [r for r in R if r.accepted and r.locality_true == "zone_local"
            and r.zone_final != r.origin_zone]
    S["locality_violation_rate"] = _rate(len(viol), int(acc.sum()))

    # --- translation accuracy --------------------------------------------------
    S["translation_service_type_acc"] = float(st_ok.mean()) if n else None
    full = [r.translation_correct for r in R if r.translation_correct is not None]
    S["translation_full_acc"] = float(np.mean(full)) if full else None
    by_src = defaultdict(list)
    for r in R:
        by_src[r.translation_source].append(bool(r.service_type_correct))
    tables["translation_acc_by_source"] = {k: {"n": len(v), "acc": float(np.mean(v))}
                                           for k, v in by_src.items()}
    S["cache_hit_translation_acc"] = tables["translation_acc_by_source"].get("cache", {}).get("acc")
    sh = [r for r in R if r.shadow_checked]
    S["shadow_checks"] = len(sh)
    S["shadow_disagree_rate"] = _rate(sum(not r.shadow_agree for r in sh), len(sh))
    novel_true = [r for r in R if r.service_type_true in ("crowd_safety", "ev_charging")]
    S["new_type_requests"] = len(novel_true)
    S["new_type_acceptance"] = _rate(sum(r.accepted for r in novel_true), len(novel_true))
    S["new_type_type_acc"] = _rate(sum(bool(r.service_type_correct) for r in novel_true), len(novel_true))
    tables["type_resolution"] = dict(Counter(r.type_resolution for r in R))

    # --- (1)(7) calls / cache / escalation over time -------------------------------
    keys = ("requests", "slm_fresh", "slm_cached_disk", "llm_fresh", "llm_cached_disk",
            "nonreq_llm_fresh", "nonreq_llm_cached_disk", "cache_hits", "slm_translations",
            "escalations", "llm_stage", "slm_inv", "llm_inv", "llm_inv_esc", "memory_esc")
    bins = {k: np.zeros(n_bins) for k in keys}
    for r in R:
        i = b(r.send_time)
        bins["requests"][i] += 1
        for k in ("slm_fresh", "slm_cached_disk", "llm_fresh", "llm_cached_disk"):
            bins[k][i] += r.calls[k]
        s_inv, l_inv = invocations(r)
        bins["slm_inv"][i] += s_inv
        bins["llm_inv"][i] += l_inv
        bins["cache_hits"][i] += r.translation_source == "cache"
        bins["slm_translations"][i] += r.translation_source in ("slm_fresh", "slm_cached_disk")
        bins["escalations"][i] += r.escalated
        bins["llm_stage"][i] += r.reached_llm_stage
        if r.escalated:
            bins["llm_inv_esc"][i] += l_inv
            bins["memory_esc"][i] += r.decision_source in MEMORY_SOURCES
    for c in tel.llm_calls:
        key = f"nonreq_{c.role}_{c.source}"
        if c.req_id is None and key in bins:          # e.g. procedural-rule authoring
            bins[key][b(c.t)] += 1
    reqs = bins["requests"]
    with np.errstate(invalid="ignore", divide="ignore"):
        per_req = (bins["slm_inv"] + bins["llm_inv"] + bins["nonreq_llm_fresh"]
                   + bins["nonreq_llm_cached_disk"]) / reqs
        series["calls_by_bin"] = {
            "edges_s": edges.tolist(),
            **{k: v.tolist() for k, v in bins.items()},
            "invocations_per_request": np.where(reqs > 0, per_req, np.nan).tolist(),
            "slm_per_request": np.where(reqs > 0, bins["slm_inv"] / reqs, np.nan).tolist(),
            "llm_per_request": np.where(reqs > 0, (bins["llm_inv"] + bins["nonreq_llm_fresh"]
                                                   + bins["nonreq_llm_cached_disk"]) / reqs,
                                        np.nan).tolist(),
            "cache_hit_rate": np.where(reqs > 0, bins["cache_hits"] / reqs, np.nan).tolist(),
            "escalation_rate": np.where(reqs > 0, bins["escalations"] / reqs, np.nan).tolist(),
            "llm_stage_rate": np.where(reqs > 0, bins["llm_stage"] / reqs, np.nan).tolist(),
            # need-normalised: cost per escalation / per translation, which
            # removes the daily load curve from the call-reduction question
            "llm_per_escalation": np.where(bins["escalations"] > 0,
                                           bins["llm_inv_esc"] / bins["escalations"],
                                           np.nan).tolist(),
            "memory_share_of_escalations": np.where(bins["escalations"] > 0,
                                                    bins["memory_esc"] / bins["escalations"],
                                                    np.nan).tolist(),
            "cache_miss_rate": np.where(reqs > 0, 1 - bins["cache_hits"] / reqs, np.nan).tolist(),
            "acceptance_rate": [float(acc[[b(r.send_time) == i for r in R]].mean())
                                if reqs[i] else None for i in range(n_bins)],
        }
    tot_calls = Counter(f"{c.role}_{c.source}" for c in tel.llm_calls)
    for k in ("slm_fresh", "slm_cached_disk", "slm_error", "llm_fresh", "llm_cached_disk",
              "llm_error"):
        S[f"calls_{k}"] = tot_calls.get(k, 0)
        S[f"calls_{k}_per_req"] = tot_calls.get(k, 0) / n if n else None
    S["invocations_per_req"] = (sum(tot_calls.get(k, 0) for k in
                                    ("slm_fresh", "slm_cached_disk", "llm_fresh",
                                     "llm_cached_disk"))) / n if n else None
    S["llm_invocations_per_req"] = (tot_calls.get("llm_fresh", 0) +
                                    tot_calls.get("llm_cached_disk", 0)) / n if n else None
    S["slm_invocations_per_req"] = (tot_calls.get("slm_fresh", 0) +
                                    tot_calls.get("slm_cached_disk", 0)) / n if n else None
    S["fresh_calls_per_req"] = (tot_calls.get("slm_fresh", 0) + tot_calls.get("llm_fresh", 0)) / n
    S["llm_stage_rate"] = float(np.mean([r.reached_llm_stage for r in R])) if n else None
    S["cache_hit_rate"] = float(np.mean([r.translation_source == "cache" for r in R])) if n else None
    # call-reduction trend: per-request invocation rate, first vs last quarter of
    # the day and the weighted slope over bins (negative = falling)
    q = max(n_bins // 4, 1)
    first, last = reqs[:q].sum(), reqs[-q:].sum()
    inv_bins = bins["slm_inv"] + bins["llm_inv"]
    S["inv_per_req_first_quarter"] = _rate(inv_bins[:q].sum(), first)
    S["inv_per_req_last_quarter"] = _rate(inv_bins[-q:].sum(), last)
    S["llm_per_req_first_quarter"] = _rate(bins["llm_inv"][:q].sum(), first)
    S["llm_per_req_last_quarter"] = _rate(bins["llm_inv"][-q:].sum(), last)
    S["inv_per_req_slope_per_bin"] = _slope(
        np.where(reqs > 0, inv_bins / np.maximum(reqs, 1), np.nan), reqs)
    S["cache_hit_first_quarter"] = _rate(bins["cache_hits"][:q].sum(), first)
    S["cache_hit_last_quarter"] = _rate(bins["cache_hits"][-q:].sum(), last)
    # need-normalised versions (the raw per-request rate above rises and falls
    # with the daily load curve: at night almost nothing escalates)
    esc_b = bins["escalations"]
    S["llm_per_escalation"] = _rate(bins["llm_inv_esc"].sum(), esc_b.sum())
    S["llm_per_escalation_first_quarter"] = _rate(bins["llm_inv_esc"][:q].sum(), esc_b[:q].sum())
    S["llm_per_escalation_last_quarter"] = _rate(bins["llm_inv_esc"][-q:].sum(), esc_b[-q:].sum())
    S["llm_per_escalation_slope_per_bin"] = _slope(
        np.where(esc_b > 0, bins["llm_inv_esc"] / np.maximum(esc_b, 1), np.nan), esc_b)
    S["memory_share_of_escalations"] = _rate(bins["memory_esc"].sum(), esc_b.sum())
    busy = np.where(esc_b >= max(esc_b.max() * 0.25, 1))[0]      # hours with real escalation load
    if len(busy) >= 4:
        h = len(busy) // 2
        S["llm_per_escalation_busy_first_half"] = _rate(bins["llm_inv_esc"][busy[:h]].sum(),
                                                        esc_b[busy[:h]].sum())
        S["llm_per_escalation_busy_second_half"] = _rate(bins["llm_inv_esc"][busy[h:]].sum(),
                                                         esc_b[busy[h:]].sum())
    S["cache_miss_first_quarter"] = _rate(first - bins["cache_hits"][:q].sum(), first)
    S["cache_miss_last_quarter"] = _rate(last - bins["cache_hits"][-q:].sum(), last)
    S["cache_hit_shared_rate"] = float(np.mean([bool(r.cache_hit_shared) for r in R])) if n else None
    # cache metrics only exist for a system that has an intent cache (a
    # lookup sets cache_similarity); elsewhere they would read "0% hits /
    # 100% misses", which is not a measurement
    if not any(r.cache_similarity is not None and r.translation_source != "static_rule"
               for r in R):
        for k in ("cache_hit_rate", "cache_hit_first_quarter", "cache_hit_last_quarter",
                  "cache_miss_first_quarter", "cache_miss_last_quarter", "cache_hit_shared_rate"):
            S[k] = None

    # --- (4) failures by cause -----------------------------------------------------
    causes = Counter(r.end_cause for r in R)
    S["fail_node_loss"] = causes.get("node_loss", 0)
    S["fail_preempt_unmigrated"] = causes.get("preempt_unmigrated", 0)
    S["fail_rate_after_accept"] = _rate(S["fail_node_loss"] + S["fail_preempt_unmigrated"],
                                        int(acc.sum()))
    ev = Counter(e.kind for e in tel.events)
    S["node_failures"] = ev.get("node_failure", 0)
    S["interrupted_services"] = sum(r.n_interruptions > 0 for r in R)
    S["interrupted_but_completed"] = sum(r.n_interruptions > 0 and r.end_cause == "completed"
                                         for r in R)
    mig = [e for e in tel.events if e.kind == "migrate"]
    S["replans_after_failure"] = sum(e.data.get("cause") == "node_failure" for e in mig)
    fail_displaced = sum(e.data.get("n_displaced", 0) for e in tel.events if e.kind == "node_failure")
    S["failure_recovery_rate"] = _rate(S["replans_after_failure"], fail_displaced)
    tables["failure_causes"] = dict(causes)

    # --- (5) latency -----------------------------------------------------------------
    # Only the orchestration path is reported: request arrival -> placement
    # committed (network, translation, escalation, decision, cross-zone hop).
    # Service start-up ("deployment") is an assumed per-device constant, not a
    # measurement, so it stays in the event log but out of every metric.
    A = [r for r in R if r.accepted]

    def setup(r):
        return r.total_latency_ms - r.latency_breakdown.get("deployment", 0.0)

    for c in ("transport_in", "translation", "escalation", "decision", "cross_zone"):
        S[f"lat_{c}_mean"] = float(np.mean([r.latency_breakdown.get(c, 0.0) for r in A])) if A else None
    S.update({f"lat_setup_{k}": v for k, v in _stats([setup(r) for r in A]).items() if k != "n"})
    cmp = {
        "zone_vs_cross_zone": (
            _stats([setup(r) for r in A if not r.cross_zone]),
            _stats([setup(r) for r in A if r.cross_zone])),
        "memory_vs_llm_decision": (
            _stats([r.latency_breakdown.get("decision", 0.0) for r in R
                    if r.decision_source in MEMORY_SOURCES]),
            _stats([r.latency_breakdown.get("decision", 0.0) for r in R
                    if r.decision_source in LLM_SOURCES])),
        "cache_vs_slm_translation": (
            _stats([r.latency_breakdown.get("translation", 0.0) for r in R
                    if r.translation_source == "cache"]),
            _stats([r.latency_breakdown.get("translation", 0.0) for r in R
                    if r.translation_source in ("slm_fresh", "slm_cached_disk")])),
    }
    tables["latency_comparisons"] = {k: {"a": a, "b": bb} for k, (a, bb) in cmp.items()}
    for k, (a, bb) in cmp.items():
        S[f"lat_{k}_a_mean"], S[f"lat_{k}_b_mean"] = a["mean"], bb["mean"]
        S[f"lat_{k}_a_p95"], S[f"lat_{k}_b_p95"] = a["p95"], bb["p95"]
    tables["latency_by_path"] = {p: _stats([r.total_latency_ms for r in R if r.path == p and r.accepted])
                                 for p in sorted({r.path for r in R})}

    # --- (8) pre-emption & degradation ---------------------------------------------------
    pre = [e for e in tel.events if e.kind == "preempt"]
    lost = {e.data["req"] for e in tel.events if e.kind == "victim_lost"}
    migrated = {e.data["req"] for e in mig if e.data.get("cause") == "preempted"}
    tp = defaultdict(lambda: {"preemptions": 0, "victim_migrated": 0, "victim_lost": 0})
    for e in pre:
        v = e.data["victim"]
        for key in (f"by:{e.data.get('by_priority')}", f"victim:{e.data.get('victim_priority')}"):
            tp[key]["preemptions"] += 1
            tp[key]["victim_migrated"] += v in migrated
            tp[key]["victim_lost"] += v in lost
    tables["preemption"] = dict(tp)
    S["preemptions"] = len(pre)
    S["preempt_per_100req"] = 100.0 * len(pre) / n if n else None
    S["preempt_victims_migrated"] = len({e.data["victim"] for e in pre} & migrated)
    S["preempt_victims_lost"] = len({e.data["victim"] for e in pre} & lost)
    S["preempt_victim_migrated_rate"] = _rate(S["preempt_victims_migrated"], len(pre))
    deg = [r for r in R if r.degraded]
    S["degradations"] = len(deg)
    S["degrade_per_100req"] = 100.0 * len(deg) / n if n else None
    S["degrade_mean_level"] = float(np.mean([r.degrade_level for r in deg])) if deg else None
    tables["degradation"] = {
        "by_priority": dict(Counter(r.priority_true for r in deg)),
        "by_level": {str(k): v for k, v in Counter(round(r.degrade_level, 2) for r in deg).items()}}

    # --- (9) tokens ----------------------------------------------------------------------
    for role in ("slm", "llm"):
        for io in ("in", "out"):
            S[f"tokens_{role}_{io}_per_req"] = float(np.mean([r.tokens[role][io] for r in R])) if n else None
    nonreq = [c for c in tel.llm_calls if c.req_id is None]
    S["tokens_nonrequest_total"] = sum(c.tokens_in + c.tokens_out for c in nonreq)
    all_tok = sum(c.tokens_in + c.tokens_out for c in tel.llm_calls)
    S["tokens_total"] = all_tok
    S["tokens_per_req_all"] = all_tok / n if n else None
    S["fresh_tokens_per_req"] = sum(c.tokens_in + c.tokens_out for c in tel.llm_calls
                                    if c.source == "fresh") / n if n else None

    # --- load balance ----------------------------------------------------------------------
    zv, nv = [], []
    for s in tel.snapshots:
        u = s.data.get("util_zone")
        if u:
            zv.append(float(np.var(u)))
        if "util_node_var" in s.data:
            nv.append(float(s.data["util_node_var"]))
    S["util_var_zones_mean"] = float(np.mean(zv)) if zv else None
    S["util_var_nodes_mean"] = float(np.mean(nv)) if nv else None
    pz = np.array(list(placed_zone.values()), float)
    S["placement_share_cv"] = float(pz.std() / pz.mean()) if len(pz) and pz.mean() else None

    # --- energy (approximate: allocated share of node power x time held) --------------
    nodes = meta.get("nodes") or {}
    if nodes:
        ej = 0.0
        for r in R:
            if not r.accepted or r.node_final not in nodes:
                continue
            tr = r.transitions
            t0 = next(t for t, s, note in tr if s == "PLACED")
            t1 = tr[-1][0]
            nd = nodes[r.node_final]
            ej += r.cpu_alloc / nd["cpu"] * nd["power_w"] * max(t1 - t0, 0.0)
        S["energy_kwh_alloc_share"] = ej / 3.6e6

    # --- memory/cache growth (for the call-reduction figure) ---------------------------------
    snaps = tel.snapshots
    if snaps:
        step = max(len(snaps) // 200, 1)
        series["growth"] = {"t": [s.t for s in snaps[::step]],
                            **{k: [s.data.get(k, 0) for s in snaps[::step]]
                               for k in ("cache_entries", "memory_cases", "memory_rules",
                                         "slm_fresh", "llm_fresh", "slm_cached_disk",
                                         "llm_cached_disk")}}
    _extended(tel, R, S, series, tables, edges, b, n_bins)
    _by_day(tel, R, S, tables)
    return {"scalars": S, "series": series, "tables": tables}


def _by_day(tel, R, S, tables):
    """Multi-day workloads (twoday profile): the main metrics per simulated
    day, as day<d>_<metric>. A request belongs to the day it was sent on."""
    wm = tel.meta.get("workload") or {}
    days, day_s = int(wm.get("days") or 1), wm.get("day_s")
    if days < 2 or not day_s:
        return
    snaps = tel.snapshots
    st_t = np.array([x.t for x in snaps]) if snaps else np.array([])
    tables["by_day"] = {}
    for d in range(1, days + 1):
        lo, hi = (d - 1) * day_s, d * day_s
        rs = [r for r in R if lo <= r.send_time < hi]
        if not rs:
            continue
        g = _group(rs)
        E = [r for r in rs if r.escalated]
        acc = [r for r in rs if r.accepted]
        n = len(rs)
        g["completion"] = sum(r.end_cause == "completed" for r in rs) / n
        g["escalation_rate"] = len(E) / n
        g["completed_correct_escalated"] = _rate(
            sum(r.end_cause == "completed" and bool(r.service_type_correct) for r in E), len(E))
        g["tokens_per_req"] = float(np.mean([sum(r.tokens[ro][io] for ro in ("slm", "llm")
                                                 for io in ("in", "out")) for r in rs]))
        g["slm_per_req"] = sum(invocations(r)[0] for r in rs) / n
        g["cache_hit_rate"] = sum(r.translation_source == "cache" for r in rs) / n
        g["mem_failed_per_100esc"] = (100.0 * sum(r.mem_failed for r in E) / len(E)) if E else None
        g["mem_overhead_ms_per_req"] = (sum(r.mem_overhead_ms for r in E if r.mem_consulted) / n
                                        if tel.meta.get("mem_cost_logged") else None)
        g["lat_setup_p99"] = _pct([_setup_ms(r) for r in acc], 99)
        if len(st_t):
            i = int(np.searchsorted(st_t, hi, side="right")) - 1
            g["memory_size_at_end"] = float(snaps[max(i, 0)].data.get("memory_cases", 0))
        tables["by_day"][str(d)] = g
        for k, v in g.items():
            S[f"day{d}_{k}"] = v


# ===========================================================================
# Extended study metrics (graph vs flat vs no memory). Only adds keys; every
# metric above is unchanged. All of it is computed from the event log, so
# `main.py --recompute-metrics` adds it to finished runs without new model
# calls. The memory-cost block needs logs written with mem_cost_logged.
# ===========================================================================
WARM_BUCKETS = ((0, 100), (100, 300), (300, 1000), (1000, 2000), (2000, None))
UTIL_BANDS = ((0.0, 0.5, "lt50"), (0.5, 0.7, "50_70"), (0.7, 0.85, "70_85"), (0.85, 9.0, "ge85"))
FAMILIAR_MIN = 5          # prior arrivals of the same (type, origin) for "repeat"


def _setup_ms(r):
    return r.total_latency_ms - r.latency_breakdown.get("deployment", 0.0)


def _pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else None


def type_group(st):
    """core: present from t=0; introduced_later: known type that ramps in
    during the day; new: unseen at t=0 (registered late or never)."""
    spec = SERVICE_TYPES.get(st)
    if spec is None:
        return "other"
    if spec["register_h"] is not None:
        return "new"
    return "core" if spec["intro_h"] is None else "introduced_later"


def familiarity(R):
    """Per request, how often its case (true type, origin zone) arrived
    before it in this workload. Defined on the workload alone, so the same
    request falls in the same class for every system (valid paired tests)."""
    seen_t, seen_to, out = Counter(), Counter(), {}
    for r in R:                                     # R is sorted by send_time
        k = (r.service_type_true, r.origin_zone)
        if seen_t[r.service_type_true] == 0:
            f = "new_type"
        elif seen_to[k] == 0:
            f = "new_origin"
        elif seen_to[k] < FAMILIAR_MIN:
            f = "rare"
        else:
            f = "repeat"
        out[r.req_id] = f
        seen_t[r.service_type_true] += 1
        seen_to[k] += 1
    return out


def _group(rs):
    """Outcome, model use and latency of one group of requests."""
    n = len(rs)
    if not n:
        return {"n": 0}
    acc = [r for r in rs if r.accepted]
    esc = [r for r in rs if r.escalated]
    llm_esc = sum(invocations(r)[1] for r in esc)
    setup = [_setup_ms(r) for r in acc]
    return {
        "n": n,
        "acceptance": len(acc) / n,
        "completed_correct": sum(r.end_cause == "completed" and bool(r.service_type_correct)
                                 for r in rs) / n,
        "lost_after_accept": _rate(sum(r.end_cause in ("node_loss", "preempt_unmigrated")
                                       for r in acc), len(acc)),
        "escalations": len(esc),
        "escalation_success": _rate(sum(r.accepted for r in esc), len(esc)),
        "llm_per_escalation": _rate(llm_esc, len(esc)),
        "memory_share": _rate(sum(r.decision_source in MEMORY_SOURCES for r in esc), len(esc)),
        "llm_per_req": sum(invocations(r)[1] for r in rs) / n,
        "lat_setup_mean": float(np.mean(setup)) if setup else None,
        "lat_setup_p95": _pct(setup, 95),
    }


def _put(S, prefix, g):
    for k in ("n", "acceptance", "completed_correct", "lost_after_accept", "escalations",
              "escalation_success", "llm_per_escalation", "memory_share", "llm_per_req",
              "lat_setup_mean", "lat_setup_p95"):
        if k in g:
            S[f"{prefix}_{k}"] = g[k]


def _extended(tel, R, S, series, tables, edges, b, n_bins):
    n = len(R)
    if not n:
        return
    meta = tel.meta
    E = [r for r in R if r.escalated]
    A = [r for r in R if r.accepted]

    # --- task outcome on escalated requests (where memory acts) ------------------
    S["completed_correct_escalated"] = _rate(
        sum(r.end_cause == "completed" and bool(r.service_type_correct) for r in E), len(E))

    # --- split by case type -----------------------------------------------------------
    splits = {
        "type_group": lambda r: type_group(r.service_type_true),
        "latency_class": lambda r: latency_class_of(
            SERVICE_TYPES.get(r.service_type_true, {}).get("latency_ms", 500)),
        "priority": lambda r: r.priority_true or "none",
        "familiarity": (lambda fam: (lambda r: fam[r.req_id]))(familiarity(R)),
    }
    tables["by_case"] = {}
    for dim, f in splits.items():
        groups = defaultdict(list)
        for r in R:
            groups[f(r)].append(r)
        tables["by_case"][dim] = {}
        for val, rs in sorted(groups.items()):
            g = _group(rs)
            tables["by_case"][dim][val] = g
            _put(S, f"case_{dim}_{val}", g)
    tables["by_service_type"] = {st: _group([r for r in R if r.service_type_true == st])
                                 for st in sorted({r.service_type_true for r in R})}

    # --- load: hourly arrivals (workload-defined) and live utilisation ------------------
    arr = np.zeros(n_bins)
    for r in R:
        arr[b(r.send_time)] += 1
    order = np.argsort(arr, kind="stable")            # quietest hour first
    quart = {}
    for qi, chunk in enumerate(np.array_split(order, 4)):
        for i in chunk:
            quart[int(i)] = f"q{qi + 1}"
    by_q = defaultdict(list)
    for r in R:
        by_q[quart[b(r.send_time)]].append(r)
    tables["by_load"] = {"arrival_quartile": {}, "utilisation": {}}
    for q in ("q1", "q2", "q3", "q4"):
        g = _group(by_q[q])
        g["arrivals_per_hour"] = len(by_q[q]) / max(sum(v == q for v in quart.values()), 1)
        tables["by_load"]["arrival_quartile"][q] = g
        _put(S, f"load_arr_{q}", g)
    snaps = tel.snapshots
    st_t = np.array([s.t for s in snaps]) if snaps else np.array([])
    util = np.array([float(np.mean(s.data.get("util_zone") or [np.nan])) for s in snaps]) \
        if snaps else np.array([])
    if len(snaps):
        def util_at(t):
            i = int(np.searchsorted(st_t, t, side="right")) - 1
            return util[max(i, 0)]
        by_u = defaultdict(list)
        for r in R:
            u = util_at(r.send_time)
            for lo, hi, lab in UTIL_BANDS:
                if lo <= u < hi:
                    by_u[lab].append(r)
                    break
        for _, _, lab in UTIL_BANDS:
            g = _group(by_u[lab])
            tables["by_load"]["utilisation"][lab] = g
            _put(S, f"load_util_{lab}", g)
        ub = np.full(n_bins, np.nan)
        for i in range(n_bins):
            m = (st_t >= edges[i]) & (st_t < edges[i + 1])
            if m.any():
                ub[i] = float(np.nanmean(util[m]))
        series["load_by_bin"] = {"edges_s": edges.tolist(), "arrivals": arr.tolist(),
                                 "util_mean": ub.tolist()}

    # --- latency incl. tails --------------------------------------------------------------
    setup_all = [_setup_ms(r) for r in A]
    S["lat_setup_p99"] = _pct(setup_all, 99)
    setup_esc = [_setup_ms(r) for r in E if r.accepted]
    S["lat_setup_esc_mean"] = float(np.mean(setup_esc)) if setup_esc else None
    S["lat_setup_esc_p95"] = _pct(setup_esc, 95)
    S["lat_setup_esc_p99"] = _pct(setup_esc, 99)
    dec_esc = [r.latency_breakdown.get("decision", 0.0) for r in E]
    S["lat_decision_esc_mean"] = float(np.mean(dec_esc)) if dec_esc else None
    S["lat_decision_esc_p95"] = _pct(dec_esc, 95)

    # --- tokens per LLM call and per escalation --------------------------------------------
    llm_calls = [c for c in tel.llm_calls if c.role == "llm" and c.source != "error"]
    S["tokens_llm_in_per_call"] = float(np.mean([c.tokens_in for c in llm_calls])) if llm_calls else None
    S["tokens_llm_out_per_call"] = float(np.mean([c.tokens_out for c in llm_calls])) if llm_calls else None
    esc_ids = {r.req_id for r in E}
    S["tokens_per_escalation"] = _rate(sum(c.tokens_in + c.tokens_out for c in tel.llm_calls
                                           if c.req_id in esc_ids), len(E))
    S["tokens_nonrequest_per_req"] = S.get("tokens_nonrequest_total", 0) / n

    # --- warm-start: by escalations handled so far ------------------------------------------
    mem_t = np.array([s.data.get("memory_cases", 0) for s in snaps], float) if snaps else None

    def mem_size_at(t):
        if mem_t is None or not len(mem_t):
            return None
        i = int(np.searchsorted(st_t, t, side="right")) - 1
        return float(mem_t[max(i, 0)])
    tables["warm_start"] = {}
    for lo, hi in WARM_BUCKETS:
        seg = E[lo:hi]
        lab = f"{lo}_{hi if hi else 'end'}"
        if not seg:
            continue
        g = _group(seg)
        g["memory_size_at_end"] = mem_size_at(seg[-1].send_time)
        g["sim_hour_at_end"] = seg[-1].send_time / 3600.0
        tables["warm_start"][lab] = g
        for k in ("llm_per_escalation", "memory_share", "escalation_success"):
            S[f"warm_{lab}_{k}"] = g[k]
    win = 200 if len(E) >= 1000 else max(len(E) // 10, 20)   # rolling window of escalations
    step = max(win // 2, 1)
    cx, cl, cm, cs = [], [], [], []
    for st in range(0, max(len(E) - win, 0) + 1, step):
        seg = E[st:st + win]
        if len(seg) < win // 2:
            break
        cx.append(st + len(seg) / 2)
        cl.append(sum(invocations(r)[1] for r in seg) / len(seg))
        cm.append(sum(r.decision_source in MEMORY_SOURCES for r in seg) / len(seg))
        cs.append(mem_size_at(seg[-1].send_time))
    series["warm_curve"] = {"escalations": cx, "llm_per_escalation": cl,
                            "memory_share": cm, "memory_size": cs}
    final = S.get("memory_share_of_escalations") or 0.0
    S["esc_to_warm"] = next((x + win / 2 for x, m in zip(cx, cm) if final and m >= 0.9 * final), None)
    S["hours_to_warm"] = None
    if S["esc_to_warm"] is not None:
        k = min(int(S["esc_to_warm"]) - 1, len(E) - 1)
        S["hours_to_warm"] = E[k].send_time / 3600.0
    S["memory_size_end"] = float(mem_t[-1]) if mem_t is not None and len(mem_t) else None

    # --- cost of the memory itself -------------------------------------------------------------
    st_ = meta.get("system_stats") or {}
    g_esc, g_try, g_ok = st_.get("g_escalations", 0), st_.get("g_mem_try", 0), st_.get("g_mem_try_ok", 0)
    S["mem_failed_tries_per_100esc"] = 100.0 * (g_try - g_ok) / g_esc if g_esc and g_try else (
        0.0 if g_esc else None)
    S["mem_failed_tries_per_1k_req"] = 1000.0 * (g_try - g_ok) / n
    if meta.get("mem_cost_logged"):
        C = [r for r in E if r.mem_consulted]
        S["mem_consulted_share"] = _rate(len(C), len(E))
        lk = [r.mem_lookup_ms for r in C]
        ov = [r.mem_overhead_ms for r in C]
        S["mem_lookup_ms_mean"] = float(np.mean(lk)) if lk else None
        S["mem_lookup_ms_p95"] = _pct(lk, 95)
        S["mem_overhead_ms_per_esc"] = float(np.mean(ov)) if ov else (0.0 if E else None)
        S["mem_overhead_ms_p95"] = _pct(ov, 95)
        S["mem_overhead_ms_per_req"] = sum(ov) / n
        S["mem_overhead_share_of_setup"] = _rate(sum(r.mem_overhead_ms for r in A), sum(setup_all))
        fail_esc = [r for r in C if r.decision_source not in MEMORY_SOURCES]
        S["mem_wasted_ms_on_unresolved"] = float(np.mean([r.mem_overhead_ms for r in fail_esc])) \
            if fail_esc else None
