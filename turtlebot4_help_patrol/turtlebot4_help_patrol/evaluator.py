#!/usr/bin/env python3
"""evaluator (simulation): scores one run against the scenario's ground truth.

    ros2 run turtlebot4_help_patrol evaluator <run_dir>        -> <run_dir>/scores.json

A ground-truth person "needs attention" if they are on the floor (from the start, or after
fall_at) or are a caller. An event matches the nearest such person within 1.2 m.
  found          person got an event
  time_to_detect event "detected" time - time the person needed help (start of patrol or the fall)
  decision ok    expected outcome given the scripted answer: on the floor, raise_hand -> "ok",
                 otherwise "alert"; caller, raise_hand -> "alert", otherwise "ok"
  approach_err   |distance robot - person when asking - planned distance|
  false events   events matching nobody who needed attention (a normal person, an object)
"""
import json
import math
import os
import sys

APPROACH = {"fallen": 1.9, "sitting_floor": 1.9, "call": 2.8}


def score(run_dir):
    with open(os.path.join(run_dir, "ground_truth.json")) as f:
        gt = json.load(f)
    with open(os.path.join(run_dir, "summary.json")) as f:
        summ = json.load(f)
    t0 = gt.get("t0", 0.0)
    targets = [p for p in gt["people"] if p.get("help_since") is not None or p.get("call")]
    others = [p for p in gt["people"] if p not in targets]
    events = summ["events"]
    matched, false_events, repeats, rows = {}, [], [], []
    for e in events:
        best = min(targets, key=lambda p: math.dist(p["center"], (e["x"], e["y"])), default=None)
        near_target = best is not None and math.dist(best["center"], (e["x"], e["y"])) < 1.2
        if near_target and best["name"] not in matched:
            matched[best["name"]] = e
        elif near_target:
            # the same person checked again after the cooldown (still on the floor): not a false alarm
            repeats.append({"event": e["id"], "person": best["name"], "outcome": e["outcome"]})
        else:
            near = min(others + gt.get("decoys", []), key=lambda o: math.dist(
                o.get("center", (o.get("x", 0), o.get("y", 0))), (e["x"], e["y"])), default=None)
            false_events.append({"event": e["id"], "near": (near or {}).get("name"), "kind": e["kind"],
                                 "outcome": e["outcome"]})
    for p in targets:
        e = matched.get(p["name"])
        row = {"person": p["name"], "posture": p["posture"], "call": p["call"], "answer": p["answer"],
               "found": e is not None}
        if e:
            hist = e["history"]
            det = next((h for h in hist if h["state"] == "detected"), None)
            ask = next((h for h in hist if h["state"] == "asking"), None)
            need_t = 0.0 if p.get("call") else float(p.get("help_since") or 0.0)
            row["time_to_detect"] = round(det["t"] - t0 - need_t, 1) if det else None
            if p["call"]:
                expected = "alert" if p["answer"] == "raise_hand" else "ok"
            else:
                expected = "ok" if p["answer"] == "raise_hand" else "alert"
            row["expected"], row["outcome"] = expected, e["outcome"]
            row["decision_ok"] = e["outcome"] == expected
            if ask and ask.get("robot"):
                d = math.dist(ask["robot"][:2], p["center"])
                row["approach_dist"] = round(d, 2)
                row["approach_err"] = round(abs(d - APPROACH.get(e["kind"], 1.3)), 2)
        rows.append(row)
    found = [r for r in rows if r["found"]]
    out = {"run": os.path.basename(run_dir), "targets": len(targets), "found": len(found),
           "recall": round(len(found) / len(targets), 3) if targets else None,
           "false_events": false_events, "repeats": repeats,
           "precision": round(len(found) / max(1, len(found) + len(false_events)), 3),
           "false_alerts": sum(1 for f in false_events if f["outcome"] == "alert"),
           "false_dismissed": sum(1 for f in false_events if f["outcome"] in ("dismissed", "unconfirmed")),
           "decision_accuracy": round(sum(r.get("decision_ok", False) for r in found) / len(found), 3) if found else None,
           "mean_time_to_detect": round(sum(r["time_to_detect"] for r in found if r.get("time_to_detect") is not None)
                                        / max(1, sum(1 for r in found if r.get("time_to_detect") is not None)), 1),
           "mean_approach_err": round(sum(r.get("approach_err", 0) for r in found) / max(1, len(found)), 2),
           "duration": summ.get("duration"), "path_length": summ.get("path_length"), "people": rows}
    with open(os.path.join(run_dir, "scores.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    print(json.dumps(score(os.path.expanduser(sys.argv[1])), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
