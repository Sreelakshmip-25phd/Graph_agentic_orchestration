"""Global agent of the extended framework with graph memory.

GraphGlobalAgent is the v2 GlobalAgent with its memory swapped:

  step 1 (memory)  the flat similar-case lookup is replaced by a graph
                   query (graph_memory.GraphMemory.rank): routes per
                   (service type, origin zone), pooled with nearby origins
                   and similar types, plus capacity, RTT, zone failures and
                   learned rules. The remembered action of the route
                   (place / degrade at a level / pre-empt) is reused exactly
                   as the flat case is.
  step 2 (rules)   rules are PREFERS edges of the graph, authored on the
                   policy tick from graph evidence with the same bar as the
                   flat rules (>= 5 successes, >= 60% in one zone) and
                   invalidated when their zone fails.
  step 4 (LLM)     the prompt gains "graph_memory": the top-3 zones with
                   success rate, evidence, RTT, recent failure and rule.
  pre-emption      victims of equal priority are ordered by how often
                   their service type migrated successfully after eviction.

Everything else is inherited unchanged: digest scan, option pre-
verification, the LLM call and its verification/retry, the rule chain,
and the 60 s negative-case list (which now also writes route failures
into the graph). So `full` and `full_graph` differ only in memory.
"""
import json
from collections import Counter

from global_agent import (DECIDE_SYS, MEMORY_CANDIDATES, PREEMPT_MIN_PRIORITY,  # noqa: F401
                          RULE_SYS, CaseMemory, GlobalAgent)
from graph_memory import RULE_MIN_N, RULE_MIN_P, WEIGHTS, GraphMemory
from latency_model import measure
from llm_client import LLMUnavailable
from scenario import PRIORITY_RANK
from sim_engine import digest_fits

GRAPH_NOTE = """
"graph_memory" lists the top candidate zones from the coordinator's learned graph memory:
success_rate for this service type and origin (pooled with nearby origins and similar
service types), how much evidence backs it, rtt_ms from the origin, whether the zone failed
recently, and whether a learned rule prefers it. Use it together with the zone digests."""


class GraphCaseMemory(CaseMemory):
    """Keeps only the negative-case list of CaseMemory (positives live in
    the graph); every negative is also a failed route in the graph."""

    def __init__(self, gm):
        super().__init__()
        self.gm = gm

    def record(self, *a, **k):            # positives are stored in the graph
        raise RuntimeError("GraphCaseMemory.record must not be used")

    def record_negative(self, key, zone, t):
        super().record_negative(key, zone, t)
        self.gm.record(key[0], key[4], zone, False, t)

    def candidates(self, *a, **k):
        return []

    def by_type(self):
        return {}


class GraphRules:
    """ProceduralStore interface over the graph's PREFERS edges, so the
    inherited _from_rules step reads graph rules unchanged."""

    def __init__(self, gm):
        self.gm = gm

    def match(self, service_type):
        z = self.gm.rule_zone(service_type)
        return {"action": {"prefer_zone": z}} if z else None

    @property
    def rules(self):
        return {n[1]: 1 for n in self.gm.g if n[0] == "rule" and self.gm.has_valid_rule(n[1])}


class GraphGlobalAgent(GlobalAgent):
    def __init__(self, llm, catalog, zone_ids, *, topo, embedder=None, weights=None, **kw):
        super().__init__(llm, catalog, zone_ids, **kw)
        self.gm = GraphMemory(topo, weights or WEIGHTS, embedder)
        self.mem = GraphCaseMemory(self.gm)
        self.proc = GraphRules(self.gm)
        self.decide_sys = DECIDE_SYS + GRAPH_NOTE
        self.trace = Counter()               # what decided each graph fast-path placement
        self._ranked = None
        self._rid = None
        self._preempt_by = {}                # victim req_id -> incoming service type

    # --- entry: remember which request this escalation is for --------------
    def escalate(self, t, view, rid, origin, profile, demand, allowed, rec, **kw):
        self._rid, self._ranked = rid, None
        return super().escalate(t, view, rid, origin, profile, demand, allowed, rec, **kw)

    def _digest_of(self, t):
        return (lambda z: self._fresh_digest(z, t)) if self.use_digest else (lambda z: None)

    # --- write path -----------------------------------------------------------
    def _remember(self, key, dec, t, profile):
        if self.use_memory and dec.node is not None:
            zone = dec.meta.get("zone")
            st, origin = key[0], key[4]
            self.gm.record(st, origin, zone, True, t, action=dec.action,
                           level=dec.degrade_level, victim_priority=dec.meta.get("victim_priority"))
            self.mem.neg.pop((key, zone), None)
            if self._rid is not None:
                self.gm.note_placed(self._rid, st, origin, zone)
            if dec.action == "preempt":
                for v in dec.victims:
                    self._preempt_by[v] = st
        return dec

    # --- 1. graph fast path ---------------------------------------------------
    def _from_memory(self, t, view, rid, origin, profile, demand, allowed, rec, key, pol):
        if not self.use_memory:
            return None
        st = profile.get("service_type")

        def query():
            self.gm.ensure_type(st, profile, demand["cpu"])
            return self.gm.rank(st, origin, t, allowed, self._digest_of(t))
        ranked, ms = measure(query)
        rec.add_latency("decision", ms)
        self._mem_start(rec, ms)
        self._ranked = ranked
        self._mem_first = True
        tried = 0
        for c in ranked:
            if tried >= MEMORY_CANDIDATES:
                break
            if not self.gm.confident(c):
                continue
            zone = c["zone"]
            if self.mem.is_negative(key, zone, t):
                continue
            info = self.gm.route_info(st, origin, zone) or {}
            act = info.get("action") or "place"
            level = info.get("level") or 1.0
            if act == "place" and zone in self._skip_place:
                continue
            if act in ("preempt", "degrade") and not self.use_pd:
                act, level = "place", 1.0
                if zone in self._skip_place:
                    continue
            want = {**demand, "cpu": demand["cpu"] * level, "mem": demand["mem"] * level} \
                if act == "degrade" else demand
            if self.use_digest and act != "preempt":
                d = self._fresh_digest(zone, t)
                if d is None or not digest_fits(d, want):
                    self.counters["memory_stale"] += 1
                    continue
            tried += 1
            if act == "preempt":
                v = self._pick_victim(view, rec, zone, profile, demand,
                                      max_priority=info.get("victim_priority"))
                self._mem_try(v is not None)
                if v is None:
                    self.counters["memory_stale"] += 1
                    continue
                self._trace(c, ranked)
                self.mem.n_reused += 1
                return self._dec(view, v["node"], "episodic", "memory", profile, demand,
                                 action="preempt", victims=[v["req_id"]],
                                 victim_priority=v["priority"])
            nid = self._probe(view, rec, zone, demand, profile, pol.get(zone))
            action, lvl = "place", 1.0
            if nid is None and act == "degrade":
                nid = self._probe(view, rec, zone, want, profile, pol.get(zone))
                action, lvl = "degrade", level
            self._mem_try(nid is not None)
            if nid is None:
                self.mem.record_negative(key, zone, t)
                self.counters["memory_stale"] += 1
                continue
            self._trace(c, ranked)
            self.mem.n_reused += 1
            return self._dec(view, nid, "episodic", "memory", profile, demand,
                             action=action, level=lvl)
        return None

    def _trace(self, c, ranked):
        src, flags = self.gm.basis(c, ranked)
        self.trace[f"basis_{src}"] += 1
        for f in flags:
            self.trace[f] += 1

    # --- 4. LLM prompt: add the graph's view ------------------------------------
    def _prompt(self, t, view, origin, profile, demand, allowed, options, key, feedback):
        body = json.loads(super()._prompt(t, view, origin, profile, demand, allowed,
                                          options, key, feedback))
        if self.use_memory:
            ranked = self._ranked
            if ranked is None:
                st = profile.get("service_type")
                self.gm.ensure_type(st, profile, demand["cpu"])
                ranked = self.gm.rank(st, origin, t, allowed, self._digest_of(t))
            body["graph_memory"] = self.gm.llm_hints(ranked)
        return json.dumps(body, sort_keys=True)

    # --- pre-emption victims: graph tie-break inside a priority level ----------
    def _victims(self, view, rec, zones, profile, demand, max_priority=None, charge=True):
        out = super()._victims(view, rec, zones, profile, demand, max_priority, charge)
        if self.use_memory and len(out) > 1:
            rate = {v["service_type"]: self.gm.victim_migrate_rate(v["service_type"])[0]
                    for v in out}
            out.sort(key=lambda v: (PRIORITY_RANK.get(v["priority"], 1),
                                    -rate[v["service_type"]], v["remaining_s"]))
        return out

    # --- policy tick: author rules from graph evidence ---------------------------
    def on_policy_tick(self, t, rec_llm_agent="global"):
        if not self.use_procedural:
            return
        for st in self.gm.seen_types():
            if self.gm.has_valid_rule(st):
                continue
            tot = self.gm.type_totals(st, t)
            succ = sum(v[0] for v in tot.values())
            if not tot or succ <= 0:
                continue
            zone = max(tot, key=lambda z: tot[z][0])
            cnt, frac = tot[zone][0], tot[zone][0] / succ
            if cnt < RULE_MIN_N or frac < RULE_MIN_P:
                continue
            rule = None
            if self.use_llm:
                try:
                    res = self.llm.ask(RULE_SYS, json.dumps(
                        {"service_type": st,
                         "successful_zone_counts": {z: round(a, 1) for z, (a, _) in sorted(tot.items())}},
                        sort_keys=True), kind="rule_author", req_id=None)
                    rule = res.data
                except LLMUnavailable:
                    rule = None
            if not isinstance(rule, dict) or (rule.get("action") or {}).get("prefer_zone") != zone:
                self.counters["rule_llm_overridden"] += 1
            self.gm.add_rule(st, zone, frac, t)
            self.counters["rules_authored"] += 1

    # --- outcome hooks (called by the simulator) -----------------------------------
    def on_zone_failure(self, t, zone):
        self.gm.on_zone_failure(t, zone)

    def on_outcome(self, t, req_id, outcome):
        self.gm.on_outcome(t, req_id, outcome)

    def on_preempt_outcome(self, t, victim_id, victim_type, migrated):
        incoming = self._preempt_by.pop(victim_id, None)
        self.gm.on_preempt_outcome(victim_type, incoming, migrated)

    # --- stats / export -------------------------------------------------------------
    def stats(self):
        out = super().stats()
        out["memory_cases"] = sum(1 for _, _, e in self.gm.g.edges(data=True)
                                  if e.get("rel") == "ROUTED_TO")
        out["graph_nodes"] = self.gm.g.number_of_nodes()
        out["graph_lookups"] = len(self.gm.lookup_ms)
        for k, v in self.trace.items():
            out[f"trace_{k}"] = v
        return out

    def export(self):
        g = self.gm.export()
        ms = self.gm.lookup_ms
        g["lookup_ms"] = {"n": len(ms), "mean": (sum(ms) / len(ms)) if ms else None,
                          "max": max(ms) if ms else None}
        g["trace"] = dict(self.trace)
        return g
