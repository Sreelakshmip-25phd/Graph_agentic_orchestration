"""Graph memory for the global agent of the extended framework.

Port of ../src/graph_memory.py (the W-ref / Stress study) to the v2
global agent. It replaces the flat positive case store (CaseMemory.pos)
and the procedural store (ProceduralStore) with a typed graph. The short
negative-case list (60 s blacklist of zones that just failed to fit) is
kept in both conditions, because the digest scan, the rule chain and the
LLM prompt of the v2 agent all read it.

Graph nodes
  ("zone", z)           a zone; keeps its failure history
  ("type", st)          a service type (added the first time it is seen,
                        so types the SLM invents at run time join too)
  ("ctx", st, origin)   "service type st requested from zone origin"
  ("rule", st)          a procedural rule authored on a policy tick

Graph edges
  zone  -NEAR->        zone   rtt_ms                    (topology, static)
  type  -SIMILAR_TO->  type   sim                       (profile + name embedding)
  type  -HAS_CTX->     ctx
  ctx   -ROUTED_TO->   zone   s, f (time-decayed), last_t, and the last
                              successful action / degrade level / victim
                              priority (what the flat case stores)
  type  -PREEMPTED->   type   n, migrated, displaced   (victim -> incoming type)
  rule  -PREFERS->     zone   confidence, valid

Zone score (rank()):
  score(z) = w_hist * p(z) * n/(n+2)      learned success, shrunk when evidence is thin
           + w_cap  * top_cpu_free(z)/max_node_cpu
           + w_rule * rule_confidence(z)
           - w_rtt  * rtt(origin, z)/max_rtt
           - w_fail * failure_risk(z)     decays with FAIL_HALF_LIFE_S
p(z) pools direct evidence for (type, origin) with down-weighted evidence
from the same type at other origins (by proximity) and from similar types
(by similarity).
"""
import time

import networkx as nx
import numpy as np

HALF_LIFE_S = 3600.0        # decay of route evidence (sim seconds)
FAIL_HALF_LIFE_S = 1800.0   # decay of zone failure risk
OTHER_ORIGIN_W = 0.5        # weight of same-type evidence from other origins
SIMILAR_TYPE_W = 0.5        # weight of similar-type evidence
SIM_THRESHOLD = 0.6         # minimum similarity for a SIMILAR_TO edge
SIM_TOP_K = 2               # SIMILAR_TO edges kept per type
# Evidence bar for reusing a zone. The v2 flat memory reuses a case after
# ONE remembered success (W-ref/Stress flat memory needed 3), so the graph
# uses the same bar on its time-decayed evidence: n >= 0.5 is one direct
# success within the last half-life (1 h), or about two successes of a
# nearby origin or similar type; p >= 0.6 (one success alone gives 0.67).
CONFIDENT_N, CONFIDENT_P = 0.5, 0.6
RULE_MIN_N, RULE_MIN_P = 5.0, 0.6    # same bar as flat rule authoring (5 episodes, 60%)

# Chosen on the dev seeds of both earlier studies (W-ref and Stress both
# picked "history"); fixed here before any run, no tuning on this workload.
WEIGHTS = {"w_hist": 1.0, "w_cap": 0.2, "w_rule": 0.2, "w_rtt": 0.1, "w_fail": 0.3}

LATENCY_CLASSES = ["realtime", "interactive", "batch"]
PRIORITY_RANK = {"low": 0, "normal": 1, "high": 2, "critical": 3}


def _decay(t_now, t_then, half_life):
    return 0.5 ** (max(t_now - t_then, 0.0) / half_life)


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class GraphMemory:
    def __init__(s, topo, weights=None, embedder=None):
        s.w = dict(weights or WEIGHTS)
        s.embedder = embedder
        s.g = nx.MultiDiGraph()   # parallel edges keyed by relation
        s.zones = [z["zone_id"] for z in topo["zones"]]
        s.rtt = {}
        for z in s.zones:
            s.g.add_node(("zone", z), kind="zone", failures=[])
        for key, ms in topo["inter_zone_rtt_ms"].items():
            a, b = key.split("-")
            s.rtt[(a, b)] = s.rtt[(b, a)] = float(ms)
            s.g.add_edge(("zone", a), ("zone", b), key="NEAR", rel="NEAR", rtt_ms=float(ms))
            s.g.add_edge(("zone", b), ("zone", a), key="NEAR", rel="NEAR", rtt_ms=float(ms))
        s.max_rtt = max(s.rtt.values()) if s.rtt else 1.0
        s.max_cpu = max((n.get("cpu", n.get("cpu_cap", 1.0)) for z in topo["zones"]
                         for n in z["nodes"]), default=1.0) or 1.0
        s.type_vec = {}      # st -> profile vector (+ name embedding)
        s.placed = {}        # req_id -> (st, origin, zone) for outcome hooks
        s.lookup_ms = []

    # ------------------------------------------------------------ types
    def _vectors(s, st, profile, cpu):
        lc = [1.0 if profile.get("latency_class") == c else 0.0 for c in LATENCY_CLASSES]
        pv = np.array(lc + [1.0 if profile.get("data_locality") == "any" else 0.0,
                            PRIORITY_RANK.get(profile.get("priority"), 1) / 3,
                            min(np.log2(max(cpu, 0.0625) * 4) / 10.0, 1.0)], float)
        ev = None
        if s.embedder is not None:
            try:
                ev = np.asarray(s.embedder.encode([st.replace("_", " ")]))[0]
            except Exception:
                ev = None
        return pv, ev

    def _sim(s, a, b):
        (pa, ea), (pb, eb) = s.type_vec[a], s.type_vec[b]
        v = _cos(pa, pb)
        if ea is not None and eb is not None:
            v = 0.5 * v + 0.5 * _cos(ea, eb)
        return round(v, 3)

    def _relink(s, st):
        """Keep the SIM_TOP_K most similar types (>= SIM_THRESHOLD) as
        SIMILAR_TO edges of st."""
        n = ("type", st)
        for _, nb, k in list(s.g.out_edges(n, keys=True)):
            if k == "SIMILAR_TO":
                s.g.remove_edge(n, nb, key="SIMILAR_TO")
        ranked = sorted(((b, s._sim(st, b)) for b in s.type_vec if b != st),
                        key=lambda x: -x[1])
        for b, v in ranked[:SIM_TOP_K]:
            if v >= SIM_THRESHOLD:
                s.g.add_edge(n, ("type", b), key="SIMILAR_TO", rel="SIMILAR_TO", sim=v)

    def ensure_type(s, st, profile, cpu):
        """Add a service type the first time it is seen and link it to its
        most similar known types; existing types are relinked so a new type
        can become one of their neighbours."""
        if st is None or st in s.type_vec:
            return
        s.type_vec[st] = s._vectors(st, profile or {}, cpu)
        if ("type", st) not in s.g:
            s.g.add_node(("type", st), kind="type")
        for other in list(s.type_vec):
            s._relink(other)

    # ---------------------------------------------------------- writes
    def _ctx(s, st, origin):
        n = ("ctx", st, origin)
        if n not in s.g:
            s.g.add_node(n, kind="ctx")
            if ("type", st) not in s.g:
                s.g.add_node(("type", st), kind="type")
            s.g.add_edge(("type", st), n, key="HAS_CTX", rel="HAS_CTX")
        return n

    def record(s, st, origin, zone, ok, t, action=None, level=None, victim_priority=None):
        """A placement attempt for (st, origin) in zone succeeded/failed."""
        if st is None or zone is None:
            return
        c = s._ctx(st, origin)
        e = s.g.get_edge_data(c, ("zone", zone), key="ROUTED_TO")
        if e is None:
            s.g.add_edge(c, ("zone", zone), key="ROUTED_TO", rel="ROUTED_TO",
                         s=0.0, f=0.0, last_t=t, action="place", level=1.0,
                         victim_priority=None)
            e = s.g.get_edge_data(c, ("zone", zone), key="ROUTED_TO")
        d = _decay(t, e["last_t"], HALF_LIFE_S)
        e["s"], e["f"], e["last_t"] = e["s"] * d, e["f"] * d, t
        e["s" if ok else "f"] += 1.0
        if ok and action is not None:
            e["action"], e["level"], e["victim_priority"] = action, level or 1.0, victim_priority

    def note_placed(s, req_id, st, origin, zone):
        s.placed[req_id] = (st, origin, zone)

    def on_outcome(s, t, req_id, outcome):
        """'completed' or 'displaced'. A displacement counts as a failure
        of that route."""
        info = s.placed.pop(req_id, None)
        if info and outcome == "displaced":
            s.record(info[0], info[1], info[2], False, t)

    def on_zone_failure(s, t, zone):
        if ("zone", zone) not in s.g:
            return
        s.g.nodes[("zone", zone)]["failures"].append(t)
        for r in [n for n in s.g if n[0] == "rule"]:
            e = s.g.get_edge_data(r, ("zone", zone), key="PREFERS")
            if e:
                e["confidence"] *= 0.5
                e["valid"] = e["confidence"] >= RULE_MIN_P

    def on_preempt_outcome(s, victim_type, incoming_type, migrated):
        if victim_type is None or incoming_type is None:
            return
        a, b = ("type", victim_type), ("type", incoming_type)
        for n in (a, b):
            if n not in s.g:
                s.g.add_node(n, kind="type")
        e = s.g.get_edge_data(a, b, key="PREEMPTED")
        if e is None:
            s.g.add_edge(a, b, key="PREEMPTED", rel="PREEMPTED", n=0, migrated=0, displaced=0)
            e = s.g.get_edge_data(a, b, key="PREEMPTED")
        e["n"] += 1
        e["migrated" if migrated else "displaced"] += 1

    def add_rule(s, st, zone, confidence, t):
        r = ("rule", st)
        if r in s.g:
            s.g.remove_node(r)
        s.g.add_node(r, kind="rule", t=t)
        s.g.add_edge(r, ("zone", zone), key="PREFERS", rel="PREFERS",
                     confidence=float(confidence), valid=True)

    def has_valid_rule(s, st):
        r = ("rule", st)
        return r in s.g and any(e.get("valid") for _, _, e in s.g.out_edges(r, data=True))

    def rule_zone(s, st):
        r = ("rule", st)
        if r not in s.g:
            return None
        for _, z, e in s.g.out_edges(r, data=True):
            if e.get("rel") == "PREFERS" and e.get("valid"):
                return z[1]
        return None

    # ----------------------------------------------------------- reads
    def failure_risk(s, zone, t):
        return min(1.0, sum(_decay(t, tf, FAIL_HALF_LIFE_S)
                            for tf in s.g.nodes[("zone", zone)]["failures"] if tf <= t))

    def _route(s, st, origin, zone, t):
        e = s.g.get_edge_data(("ctx", st, origin), ("zone", zone), key="ROUTED_TO")
        if not e:
            return 0.0, 0.0
        d = _decay(t, e["last_t"], HALF_LIFE_S)
        return e["s"] * d, e["f"] * d

    def route_info(s, st, origin, zone):
        return s.g.get_edge_data(("ctx", st, origin), ("zone", zone), key="ROUTED_TO")

    def _rtt(s, a, b):
        return 0.0 if a == b else s.rtt.get((a, b), s.max_rtt)

    def evidence(s, st, origin, zone, t):
        """Pooled (successes, failures) for st from origin into zone,
        split by source so the decision trace can say what decided."""
        parts = {"direct": s._route(st, origin, zone, t)}
        so = fo = 0.0
        for o in s.zones:
            if o == origin:
                continue
            w = OTHER_ORIGIN_W * (1.0 - s._rtt(o, origin) / (2 * s.max_rtt))
            a, b = s._route(st, o, zone, t)
            so, fo = so + w * a, fo + w * b
        parts["nearby_origin"] = (so, fo)
        ss = fs = 0.0
        if ("type", st) in s.g:
            for _, nb, ed in s.g.out_edges(("type", st), data=True):
                if ed.get("rel") != "SIMILAR_TO":
                    continue
                w = SIMILAR_TYPE_W * ed["sim"]
                for o in s.zones:
                    a, b = s._route(nb[1], o, zone, t)
                    po = 1.0 if o == origin else OTHER_ORIGIN_W
                    ss, fs = ss + w * po * a, fs + w * po * b
        parts["similar_type"] = (ss, fs)
        S = sum(v[0] for v in parts.values())
        F = sum(v[1] for v in parts.values())
        return S, F, parts

    def rule_conf(s, st, zone):
        e = s.g.get_edge_data(("rule", st), ("zone", zone), key="PREFERS")
        return e["confidence"] if e and e.get("valid") else 0.0

    def rank(s, st, origin, t, zones, digest_of):
        """Score each zone in `zones`. digest_of(z) -> fresh digest or None.
        Returns dicts sorted by score, best first."""
        t0 = time.perf_counter()
        out = []
        for z in zones:
            S, F, parts = s.evidence(st, origin, z, t)
            n = S + F
            p = (S + 1.0) / (n + 2.0)
            d = digest_of(z)
            cap = min((d or {}).get("top_cpu_free", 0.0) / s.max_cpu, 1.0)
            rtt = s._rtt(origin, z)
            risk = s.failure_risk(z, t)
            rule = s.rule_conf(st, z)
            terms = {"hist": s.w["w_hist"] * p * n / (n + 2.0),
                     "cap": s.w["w_cap"] * cap,
                     "rule": s.w["w_rule"] * rule,
                     "rtt": -s.w["w_rtt"] * rtt / s.max_rtt,
                     "fail": -s.w["w_fail"] * risk}
            out.append({"zone": z, "score": sum(terms.values()), "p": p, "n": n,
                        "rtt_ms": rtt, "risk": risk, "rule": rule,
                        "terms": terms, "parts": parts})
        out.sort(key=lambda c: -c["score"])
        s.lookup_ms.append((time.perf_counter() - t0) * 1000)
        return out

    @staticmethod
    def confident(c):
        return c["n"] >= CONFIDENT_N and c["p"] >= CONFIDENT_P

    @staticmethod
    def basis(c, ranked):
        """Which relationship decided this choice (for the decision trace)."""
        src = max(c["parts"], key=lambda k: sum(c["parts"][k]))
        if sum(c["parts"][src]) == 0:
            src = "rule" if c["rule"] > 0 else "capacity"
        flags = []
        for term in ("rtt", "fail"):
            alt = max(ranked, key=lambda x: x["score"] - x["terms"][term])
            if alt["zone"] != ranked[0]["zone"]:
                flags.append(f"{term}_penalty_changed_choice")
        return src, flags

    @staticmethod
    def llm_hints(ranked, k=3):
        """Compact summary of the top-k zones for the LLM prompt."""
        return [{"zone": c["zone"], "success_rate": round(c["p"], 2),
                 "evidence": round(c["n"], 1), "rtt_ms": round(c["rtt_ms"], 1),
                 "recent_failure": c["risk"] > 0.2, "rule": c["rule"] > 0}
                for c in ranked[:k]]

    def victim_migrate_rate(s, victim_type):
        n = m = 0
        if ("type", victim_type) in s.g:
            for _, _, e in s.g.out_edges(("type", victim_type), data=True):
                if e.get("rel") == "PREEMPTED":
                    n += e["n"]
                    m += e["migrated"]
        return (m + 1.0) / (n + 2.0), n

    def type_totals(s, st, t):
        """(successes, failures) per zone for st over all origins."""
        tot = {}
        for o in s.zones:
            for z in s.zones:
                a, b = s._route(st, o, z, t)
                if a or b:
                    x = tot.setdefault(z, [0.0, 0.0])
                    x[0] += a
                    x[1] += b
        return tot

    def seen_types(s):
        return sorted({n[1] for n in s.g if n[0] == "ctx"})

    def export(s):
        """The whole graph as plain JSON (node ids joined with ':')."""
        def nid(n):
            return ":".join(str(x) for x in n)
        nodes = [{"id": nid(n), "kind": n[0], **{k: v for k, v in d.items() if k != "kind"}}
                 for n, d in s.g.nodes(data=True)]
        edges = [{"src": nid(u), "dst": nid(v), **d} for u, v, d in s.g.edges(data=True)]
        return {"nodes": nodes, "edges": edges, "size": s.size()}

    def size(s):
        rels = {}
        for _, _, e in s.g.edges(data=True):
            rels[e["rel"]] = rels.get(e["rel"], 0) + 1
        return {"nodes": s.g.number_of_nodes(), "edges": s.g.number_of_edges(),
                "edges_by_relation": rels}
