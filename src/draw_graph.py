#!/usr/bin/env python3
"""fig5: the graph memory learned in one run, drawn from the saved graph
(results_*/eval/graphs/graph_memory_seed<n>.json, written by run_study.py).

(a) zones by region with RTT (NEAR), failed servers per zone and the
phase-C hotspot path; (b) service types with their latency budget and
similarity (SIMILAR_TO); under both, the most frequent preemption outcomes
(PREEMPTED) and learned rules (PREFERS).
(c) the per-origin routes (type@origin -ROUTED_TO-> zone) for the new
types and the familiar types they are similar to. Arrow width = decayed
evidence, colour = success share; a dashed arrow breaks the type's latency
budget.

Usage: python src/draw_graph.py <graph.json> <out.png> [scenario_dir]
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REGION_FILL = {"core": "#e3ebf5", "east": "#e2f1ec", "west": "#f6ece0"}
REGION_EDGE = {"core": "#9fb4cf", "east": "#93c3b1", "west": "#d4b48c"}
OK, MIXED, BAD = "#2e8b57", "#d99a1e", "#c8372d"
SIM, PRE, RULE = "#7b4fb8", "#8a5a2b", "#b8860b"
INTRA_MS = 1.0

ZPOS = {"z0": (-0.17, 0.50), "z1": (0.17, 0.50), "z2": (-0.17, 0.18), "z3": (0.17, 0.18),
        "z4": (0.62, -0.10), "z5": (0.86, -0.36), "z6": (0.58, -0.56),
        "z8": (-0.62, -0.10), "z9": (-0.86, -0.36), "z7": (-0.58, -0.56)}
# panel (b) layout: two groups whose similarity edges do not cross
TPOS = {"ar_session": (0.27, 0.98), "vr_training_session": (0.03, 0.80),
        "drone_control": (0.51, 0.80), "vehicle_teleop": (0.27, 0.62),
        "video_analytics": (0.66, 0.36), "traffic_monitor": (0.40, 0.18),
        "parking_occupancy": (0.92, 0.18), "digital_twin": (0.10, -0.02),
        "iot_aggregator": (0.66, -0.02),
        "federated_ml": (0.85, 0.74), "log_archive_batch": (0.85, 0.58)}
TYPE_ORDER = ["ar_session", "vr_training_session", "vehicle_teleop", "drone_control",
              "federated_ml", "digital_twin", "iot_aggregator", "traffic_monitor",
              "parking_occupancy", "video_analytics", "log_archive_batch"]


def _load(graph_path, scen_dir):
    G = json.load(open(graph_path))
    topo = json.load(open(os.path.join(scen_dir, "topology_stress.json")))
    cat = json.load(open(os.path.join(scen_dir, "service_catalog_stress.json")))["services"]
    rep = json.load(open(os.path.join(scen_dir, "stress_report.json")))
    rtt = {}
    for k, v in topo["inter_zone_rtt_ms"].items():
        a, b = k.split("-")
        rtt[(a, b)] = rtt[(b, a)] = float(v)
    servers = {z["zone_id"]: len(z["nodes"]) for z in topo["zones"]}
    return G, topo, cat, rep, rtt, servers


def _region_of(rep):
    return {z: r for r, zs in rep["regions"].items() for z in zs}


def _route_color(s, f):
    share = s / (s + f) if s + f else 0
    return OK if share >= 0.67 else (BAD if share < 0.34 else MIXED)


def _zone_map(ax, rep, servers, scale=1.0, labels=True, fail=None):
    from matplotlib.patches import Ellipse
    reg = _region_of(rep)
    for r, zs in rep["regions"].items():
        xs = [ZPOS[z][0] for z in zs]
        ys = [ZPOS[z][1] for z in zs]
        cx, cy = np.mean(xs), np.mean(ys)
        w = (max(xs) - min(xs)) + 0.42
        h = (max(ys) - min(ys)) + 0.42
        ax.add_patch(Ellipse((cx, cy), w, h, facecolor=REGION_FILL[r],
                             edgecolor=REGION_EDGE[r], lw=1, zorder=0))
        if labels:
            ty = cy + h / 2 + 0.03 if r == "core" else cy - h / 2 - 0.07
            ax.text(cx, ty, r.capitalize(), ha="center", fontsize=10, color=INK2,
                    fontweight="bold")
    for z, (x, y) in ZPOS.items():
        rad = (0.045 + 0.007 * servers.get(z, 3)) * scale
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(
            (x, y), rad, facecolor="white", edgecolor=REGION_EDGE[reg[z]], lw=1.6, zorder=3))
        ax.text(x, y, z if not labels else f"{z}\n({servers.get(z, '?')})", ha="center",
                va="center", fontsize=8 if labels else 6.5, color=INK, zorder=4)
        if fail and fail.get(z):
            # marker on the side facing away from the region's centre
            zs = rep["regions"][reg[z]]
            c = np.array([np.mean([ZPOS[q][0] for q in zs]), np.mean([ZPOS[q][1] for q in zs])])
            v = np.array([x, y]) - c
            v = v / np.hypot(*v) if np.hypot(*v) > 1e-6 else np.array([0.0, 1.0])
            mx, my = np.array([x, y]) + v * (rad + 0.07)
            ax.text(mx, my, f"✕{fail[z]}", fontsize=8, color=BAD, fontweight="bold",
                    zorder=5, ha="center", va="center")


def _arrow(ax, p, q, color, lw, ls="-", rad=0.15, z=2, alpha=1.0, head=8):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle=f"-|>,head_length={head / 20},head_width={head / 30}",
                                 color=color, lw=lw, ls=ls, alpha=alpha, zorder=z,
                                 shrinkA=9, shrinkB=11))


def draw(graph_path, out_path, scen_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G, topo, cat, rep, rtt, servers = _load(graph_path, scen_dir)
    nodes = {n["id"]: n for n in G["nodes"]}
    edges = defaultdict(list)
    for e in G["edges"]:
        edges[e["rel"]].append(e)
    fail = {n["id"].split(":")[1]: len(n.get("failures", []))
            for n in G["nodes"] if n["kind"] == "zone" and n.get("failures")}
    new_types = list(rep["similar_types"]) + [rep["control_type"]]
    types = [t for t in TYPE_ORDER if f"type:{t}" in nodes] + \
        sorted(n["id"].split(":")[1] for n in G["nodes"]
               if n["kind"] == "type" and n["id"].split(":")[1] not in TYPE_ORDER)

    fig = plt.figure(figsize=(17, 8.6))
    size = G["size"]
    fig.text(0.01, 0.965, f"Graph memory after one Stress run: {size['nodes']} nodes, "
             f"{size['edges']} edges", fontsize=14, fontweight="bold", color=INK)
    rel = ", ".join(f"{k} {v}" for k, v in sorted(size["edges_by_relation"].items()))
    fig.text(0.01, 0.935, f"Edges by relation: {rel}", fontsize=9, color=INK2)

    # ---------------- (a) zones, RTT, failures, hotspot
    ax = fig.add_axes([0.0, 0.17, 0.31, 0.72])
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.02, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.01, 0.905, "(a) Zones (servers), RTT, failed servers, phase-C hotspot",
             fontsize=10, color=INK)
    reg = _region_of(rep)
    seen = set()
    best_cross = {}
    for e in edges["NEAR"]:
        a, b = e["src"].split(":")[1], e["dst"].split(":")[1]
        if (b, a) in seen:
            continue
        seen.add((a, b))
        ra, rb = reg[a], reg[b]
        if ra == rb:
            (x1, y1), (x2, y2) = ZPOS[a], ZPOS[b]
            ax.plot([x1, x2], [y1, y2], color="#9a9893", lw=1, zorder=1)
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{e['rtt_ms']:.0f}", fontsize=7,
                    color=INK2, ha="center", va="center", zorder=2,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.8))
        else:
            k = tuple(sorted((ra, rb)))
            if k not in best_cross or e["rtt_ms"] < best_cross[k][2]:
                best_cross[k] = (a, b, e["rtt_ms"])
    for (a, b, ms) in best_cross.values():
        (x1, y1), (x2, y2) = ZPOS[a], ZPOS[b]
        ax.plot([x1, x2], [y1, y2], color="#9a9893", lw=1, ls=(0, (2, 2)), zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{ms:.0f} ms", fontsize=7, color=INK2,
                ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.8))
    _zone_map(ax, rep, servers, fail=fail)
    hz = [z for z, _ in rep["hotspot"]]
    for a, b in zip(hz, hz[1:]):
        _arrow(ax, ZPOS[a], ZPOS[b], "#d1495b", 2.2, rad=-0.35, z=2, alpha=.8)
    ax.text(0.0, -0.80, "phase-C hotspot:\n" + " → ".join(hz), color="#d1495b",
            ha="center", va="top", fontsize=8.5)

    # ---------------- (b) service types and similarity
    ab = fig.add_axes([0.315, 0.17, 0.205, 0.72])
    ab.set_xlim(-0.08, 1.08)
    ab.set_ylim(-0.12, 1.08)
    ab.axis("off")
    fig.text(0.315, 0.905, "(b) Service types, latency budget, similarity",
             fontsize=10, color=INK)
    tpos = {t: TPOS[t] for t in types if t in TPOS}
    spare = [t for t in types if t not in TPOS]
    for i, t in enumerate(spare):           # types not in the fixed layout
        tpos[t] = (0.85, 0.40 - 0.12 * i)
    done = set()
    for e in edges["SIMILAR_TO"]:
        a, b = e["src"].split(":")[1], e["dst"].split(":")[1]
        if (b, a) in done or a not in tpos or b not in tpos:
            continue
        done.add((a, b))
        (x1, y1), (x2, y2) = tpos[a], tpos[b]
        ab.plot([x1, x2], [y1, y2], color=SIM, lw=0.8 + 6 * max(e["sim"] - 0.55, 0),
                zorder=1, solid_capstyle="round")
        ab.text((x1 + x2) / 2, (y1 + y2) / 2, f"{e['sim']:.2f}", color=SIM, fontsize=7,
                ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    for t, (x, y) in tpos.items():
        new = t in new_types
        budget = cat.get(t, {}).get("latency_ms")
        ab.text(x, y, f"{t}\n{budget} ms" if budget else t, ha="center", va="center",
                fontsize=7.5, color=INK, zorder=3,
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff4e5" if new else "white",
                          ec="#d4874b" if new else "#9fb4cf", lw=1.4 if new else 1))
    alone = [t for t in tpos if not any(t in d for d in done)]
    if alone:
        ab.text(0.85, 0.51, "no similar type\n(" + ", ".join(
                    sorted(t.split("_")[0] for t in alone)) + ")", fontsize=7, color=INK2, ha="center", va="top")
    ab.text(-0.08, -0.12, "orange = new in phase C\nline width and number = similarity",
            fontsize=7.5, color=INK2, va="bottom")

    # preemptions and rules, under both panels
    pre = sorted(edges["PREEMPTED"], key=lambda e: -e["n"])[:4]
    lines = []
    for e in pre:
        v, inc = e["src"].split(":")[1], e["dst"].split(":")[1]
        lines.append(f"{inc} evicted {v}: {e['n']} ({e['migrated']} migrated, "
                     f"{e['displaced']} displaced)")
    rules = [f"{e['src'].split(':', 1)[1]} → {e['dst'].split(':')[1]} "
             f"(conf {e.get('confidence', 0):.2f}{'' if e.get('valid', True) else ', invalid'})"
             for e in edges["PREFERS"]]
    txt = "Preemptions (top 4 PREEMPTED edges):\n  " + "\n  ".join(lines or ["none"])
    txt += "\nLearned rules (PREFERS):\n  " + "\n  ".join(rules or ["none"])
    fig.text(0.01, 0.015, txt, fontsize=7.5, color=INK2, va="bottom", family="monospace")
    fig.text(0.515, 0.015, "✕n = failed servers in the zone\nsolid = RTT within region,"
             " dashed = closest\nlink between regions (ms)",
             fontsize=7.5, color=INK2, va="bottom", ha="right")

    # ---------------- right: routes for new types and their similar types
    show = []
    for t, partner in rep["similar_types"].items():
        show.append((t, partner))
    routes = defaultdict(list)
    for e in edges["ROUTED_TO"]:
        _, st, origin = e["src"].split(":")
        routes[st].append((origin, e["dst"].split(":")[1], e["s"], e["f"]))
    sims = {(e["src"].split(":")[1], e["dst"].split(":")[1]): e["sim"]
            for e in edges["SIMILAR_TO"]}
    fig.text(0.535, 0.905,"(c) Learned routes per origin zone (type@origin → zone): "
             "each new type next to the familiar type it is similar to", fontsize=10,
             color=INK)
    for row, (t, partner) in enumerate(show):
        for col, st in enumerate((t, partner)):
            a = fig.add_axes([0.535 + col * 0.235, 0.60 - row * 0.27, 0.225, 0.245])
            a.set_xlim(-1.1, 1.1)
            a.set_ylim(-0.85, 0.78)
            a.set_aspect("equal")
            a.axis("off")
            _zone_map(a, rep, servers, scale=0.75, labels=False)
            budget = cat.get(st, {}).get("latency_ms")
            n_far = 0
            for origin, zone, s, f in routes.get(st, []):
                if s + f < 0.5:
                    continue
                w = 0.6 + 1.4 * min(s + f, 6) / 6
                if origin == zone:
                    x, y = ZPOS[zone]
                    a.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(
                        (x, y), 0.11, fill=False, ec=_route_color(s, f), lw=w, zorder=2))
                    continue
                far = budget is not None and INTRA_MS + rtt.get((origin, zone), 0) > budget
                n_far += far
                _arrow(a, ZPOS[origin], ZPOS[zone], _route_color(s, f), w,
                       ls="--" if far else "-", rad=0.2, z=2, head=6)
            sim = sims.get((t, partner)) if col else None
            head = f"{st} ({budget} ms)" + (f"  sim {sim:.2f}" if sim else "")
            a.set_title(head, fontsize=8.5, color=INK, loc="left")
            if n_far:
                a.text(1.08, -0.84, f"{n_far} route(s) break the budget (dashed)",
                       fontsize=7, color=BAD, ha="right")
    fig.text(0.535, 0.012, "Ring = placed in its own zone. Width = time-decayed evidence "
             "(successes + failures).\nColour: green ≥ 2/3 successes, amber mixed, "
             "red < 1/3. Routes with < 0.5 evidence left out.", fontsize=7.5, color=INK2)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    scen = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "..", "scenario", "stress")
    draw(sys.argv[1], sys.argv[2], scen)
    print(sys.argv[2])
