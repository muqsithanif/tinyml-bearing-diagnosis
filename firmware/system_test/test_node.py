"""System test of the firmware in QEMU (pytest-embedded), research question P5.

Run from firmware/ after building (see README):
    pytest system_test --embedded-services idf,qemu --build-dir ~/build/bearing_node \
        --qemu-extra-args="-nic user,model=open_eth"

One session, three phases on the same running node:
  1. equivalence  the node's int8 output for replayed windows vs. the PC TFLite interpreter
  2. link outage  the node's network link is cut for OUTAGE_S seconds while windows keep
                  coming; afterwards every result must arrive (QoS 1 + store-and-forward)
  3. watchdog     the processing task is stalled on purpose; the task watchdog must reset
                  the node and the node must resume publishing
Measurements are written to results/system/system_test.json.
"""
import json
import time

from conftest import RESULTS

OUTAGE_S = 20
TOPIC_CMD = "bearing/node1/cmd"


def wait_until(cond, timeout, step=0.5):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


def keys(diags):
    return [(d["boot"], d["seq"]) for d in diags]


def test_node(dut, link, subscriber, sensor, expected):
    report = {"model": expected["model"]}
    exp = {w["win"]: w for w in expected["windows"]}

    dut.expect("network up", timeout=60)
    # broker and sensor connect concurrently, so wait on the results rather than on log order
    assert wait_until(lambda: subscriber.diagnoses(), 60), "no diagnosis published"

    # Phase 1: equivalence on the first 64 windows
    assert wait_until(lambda: len({d["win"] for d in subscriber.diagnoses()}) >= 64, 240), "too few results"
    first = {}
    for d in subscriber.diagnoses():
        first.setdefault(d["win"], d)
    wins = sorted(first)[:64]
    same_cls = sum(first[w]["cls"] == ["healthy", "outer_race", "inner_race"][exp[w]["pc_cls"]] for w in wins)
    max_dp = max(max(abs(a - b) for a, b in zip(first[w]["p"], exp[w]["pc_p"])) for w in wins)
    report["equivalence"] = {"windows": len(wins), "class_agreement": same_cls / len(wins),
                             "max_abs_prob_diff": round(max_dp, 4)}

    # Phase 2: link outage
    before = len(subscriber.diagnoses())
    t_cut = time.monotonic()
    link.cut()
    dut.expect("broker connection lost", timeout=30)
    time.sleep(OUTAGE_S)
    link.restore()
    dut.expect("connected to broker", timeout=60)
    t_back = time.monotonic()
    # drain: wait until the node reports an empty queue
    assert wait_until(lambda: any(s.get("queue") == 0 and s.get("windows", 0) > 0
                                  for s in subscriber.statuses() if True) and
                      len(subscriber.diagnoses()) > before, 120)
    time.sleep(6)
    diags = subscriber.diagnoses()
    ks = keys(diags)
    seqs = sorted({s for b, s in ks if b == diags[0]["boot"]})
    missing = sorted(set(range(seqs[0], seqs[-1] + 1)) - set(seqs))
    max_queue = max((s.get("queue_max", 0) for s in subscriber.statuses()), default=0)
    report["outage"] = {"seconds": round(t_back - t_cut, 1), "results_total": len(set(ks)),
                        "missing_seq": missing, "duplicates": len(ks) - len(set(ks)),
                        "max_queue_depth_reported": max_queue,
                        "dropped_reported": max((s.get("dropped", 0) for s in subscriber.statuses()), default=0)}
    assert not missing, f"results lost across the outage: {missing}"

    # Phase 3: watchdog recovery
    boot_before = diags[-1]["boot"]
    t_hang = time.monotonic()
    subscriber.publish(TOPIC_CMD, "hang")
    dut.expect("stalling processing task", timeout=30)
    dut.expect("Task watchdog got triggered", timeout=60)
    t_wdt = time.monotonic()
    dut.expect(r"boot (\d+), reset reason (\w+)", timeout=60)
    dut.expect("connected to broker", timeout=60)
    assert wait_until(lambda: any(d["boot"] > boot_before for d in subscriber.diagnoses()), 120), \
        "no results after the watchdog reset"
    t_resume = min(t for t, top, p in subscriber.msgs
                   if top.endswith("/diagnosis") and isinstance(p, dict) and p["boot"] > boot_before)
    assert wait_until(lambda: any(s["boot"] > boot_before for s in subscriber.statuses()), 30)
    st = [s for s in subscriber.statuses() if s["boot"] > boot_before]
    new = [d for d in subscriber.diagnoses() if d["boot"] > boot_before]
    report["watchdog"] = {"stall_to_reset_s": round(t_wdt - t_hang, 1),
                          "stall_to_first_new_result_s": round(t_resume - t_hang, 1),
                          "reset_reason_after": st[0]["reset"] if st else None,
                          "restored_from_rtc": st[0]["restored"] if st else None,
                          "last_seq_before": max(d["seq"] for d in diags if d["boot"] == boot_before),
                          "first_seq_after": min(d["seq"] for d in new)}

    # Resources (last status of the new boot)
    time.sleep(6)
    last = subscriber.statuses()[-1]
    report["resources"] = {k: last.get(k) for k in ("heap_free", "heap_min", "arena_used")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "system_test.json").write_text(json.dumps(report, indent=1))
    (RESULTS / "mqtt_log.jsonl").write_text(
        "\n".join(json.dumps({"t": round(t, 3), "topic": top, "payload": p}) for t, top, p in subscriber.msgs))
    assert report["equivalence"]["class_agreement"] >= 0.95
