"""Graph memory port: scoring, pooling and the flat/graph swap."""
from graph_global_agent import GraphCaseMemory, GraphGlobalAgent
from graph_memory import GraphMemory

TOPO = {"zones": [{"zone_id": z, "nodes": [{"node_id": f"{z}n", "cpu": 8, "mem_gb": 8}]}
                  for z in ("z0", "z1", "z2")],
        "inter_zone_rtt_ms": {"z0-z1": 5.0, "z0-z2": 9.0, "z1-z2": 6.0}}
PROF = {"latency_class": "interactive", "data_locality": "any", "priority": "normal"}


def _gm():
    gm = GraphMemory(TOPO)
    for st in ("video_analytics", "video_analysis", "drone_control"):
        gm.ensure_type(st, PROF if st != "drone_control" else
                       {**PROF, "latency_class": "realtime", "priority": "critical"}, 1.0)
    return gm


def test_direct_success_ranks_first_and_is_confident():
    gm = _gm()
    gm.record("video_analytics", "z0", "z2", True, 10.0, action="place", level=1.0)
    r = gm.rank("video_analytics", "z0", 20.0, ["z0", "z1", "z2"], lambda z: None)
    assert r[0]["zone"] == "z2" and gm.confident(r[0])


def test_similar_type_and_other_origin_evidence_pool():
    gm = _gm()
    for _ in range(4):
        gm.record("video_analytics", "z1", "z2", True, 10.0)
    S, F, parts = gm.evidence("video_analysis", "z0", "z2", 20.0)
    assert parts["direct"] == (0.0, 0.0)
    assert parts["similar_type"][0] > 0 and S > 0


def test_failures_and_zone_failure_lower_the_score():
    gm = _gm()
    gm.record("video_analytics", "z0", "z1", True, 0.0)
    gm.record("video_analytics", "z0", "z2", True, 0.0)
    gm.on_zone_failure(1.0, "z2")
    r = gm.rank("video_analytics", "z0", 2.0, ["z1", "z2"], lambda z: None)
    assert r[0]["zone"] == "z1"


def test_negative_case_is_written_into_the_graph():
    gm = _gm()
    mem = GraphCaseMemory(gm)
    key = ("video_analytics", "interactive", "normal", 2, "z0")
    mem.record_negative(key, "z1", 5.0)
    assert mem.is_negative(key, "z1", 6.0)
    assert gm.route_info("video_analytics", "z0", "z1")["f"] == 1.0


def test_graph_agent_prompt_extends_flat_prompt():
    from global_agent import DECIDE_SYS
    ga = GraphGlobalAgent(None, None, ["z0", "z1", "z2"], topo=TOPO)
    assert ga.decide_sys.startswith(DECIDE_SYS) and "graph_memory" in ga.decide_sys
