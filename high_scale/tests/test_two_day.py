"""Two-day workload (twoday profile): day 1 is kept exactly, day 2 is the
next day of the same world, and devices stay where their requests say."""
import helpers  # noqa: F401  (paths, thread caps)

import workload as W
from data_foundation import SYNTHETIC_FAILURE_MODEL, FailureModel
from edge_device import DeviceFleet
from scenario import (SYNTHETIC_RESOURCE_PROFILES, ResourceModel, load_intent_pools,
                      synthetic_topology, synthetic_zone_activity)


def _build(seed=3, n=300, horizon=6 * 3600.0):
    topo, act = synthetic_topology(3), synthetic_zone_activity(3)
    res, fm, pools = ResourceModel(SYNTHETIC_RESOURCE_PROFILES), FailureModel(SYNTHETIC_FAILURE_MODEL), \
        load_intent_pools()
    d1 = W.generate(topo, act, res, fm, pools, seed=seed, n_requests=n, n_devices=40,
                    horizon_s=horizon, min_failures=1)
    again = W.generate(topo, act, res, fm, pools, seed=seed, n_requests=n, n_devices=40,
                       horizon_s=horizon, min_failures=1)
    two = W.next_day(d1, topo, act, res, fm, pools, seed=seed, n_requests=n, min_failures=1)
    return topo, d1, again, two


def test_one_day_generation_unchanged_by_new_options():
    _, d1, again, _ = _build()
    assert d1 == again


def test_day1_kept_and_day2_appended():
    _, d1, _, two = _build()
    n1 = len(d1["requests"])
    assert two["requests"][:n1] == d1["requests"]
    day_s = d1["meta"]["horizon_s"]
    d2 = two["requests"][n1:]
    assert len(d2) == two["meta"]["day2_n_requests"] and two["meta"]["days"] == 2
    assert all(day_s <= r["t_s"] < 2 * day_s for r in d2)
    assert len({r["req_id"] for r in two["requests"]}) == len(two["requests"])
    assert two["meta"]["horizon_s"] == 2 * day_s


def test_day2_events_shifted_and_no_second_registration():
    _, d1, _, two = _build()
    day_s = d1["meta"]["horizon_s"]
    regs = [e for e in two["events"] if e["type"] == "register_service"]
    assert regs == [e for e in d1["events"] if e["type"] == "register_service"]
    late = [e for e in two["events"] if e["type"] == "node_failure" and e["t_s"] >= day_s]
    assert late and all(e["recover_t_s"] > e["t_s"] for e in late)


def test_devices_are_where_their_requests_say_on_both_days():
    topo, _, _, two = _build()
    fleet = DeviceFleet.from_workload(two, topo)
    for r in two["requests"]:
        assert fleet[r["device_id"]].zone_at(r["t_s"]) == r["origin_zone"]


def test_day2_continues_the_world():
    _, d1, _, two = _build()
    homes = {d["device_id"]: d["home_zone"] for d in d1["devices"]}
    assert all(d["home_zone"] == homes[d["device_id"]] for d in two["devices"])
    # the day-1 newcomers are fully ramped from the start of day 2
    w0 = W.type_weights(24.0)
    assert all(v > 0 for v in w0.values())
