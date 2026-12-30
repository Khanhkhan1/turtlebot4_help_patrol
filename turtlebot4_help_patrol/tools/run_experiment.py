#!/usr/bin/env python3
"""Runs simulation patrols one after the other and scores them (project plan 7, TN2-TN4).

Each run: stop leftovers, launch sim.launch.py (no RViz, no voice) with a scenario and a seed,
wait for <log_dir>/<run>/patrol_done, score it against the ground truth (evaluator), stop.

    python3 tools/run_experiment.py --out ~/tb4_help_logs/exp_tn2 --scenario random \\
        --configs "posture_model:=learned" "posture_model:=geometry" --seeds 1 2 3
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from turtlebot4_help_patrol import evaluator  # noqa: E402

STOP = os.path.join(ROOT, "scripts", "stop_all.sh")


def run_one(out, name, scenario, seed, config, extra, timeout):
    subprocess.run([STOP], capture_output=True)
    time.sleep(3)
    run_dir = os.path.join(out, name)
    os.makedirs(run_dir, exist_ok=True)
    args = ["ros2", "launch", "turtlebot4_help_patrol", "sim.launch.py", "rviz:=false", "tts:=false",
            f"scenario:={scenario}", f"seed:={seed}", f"log_dir:={out}", f"run_name:={name}"] + config + extra
    log = open(os.path.join(run_dir, "launch.log"), "w")
    t0 = time.time()
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    status = "timeout"
    while time.time() - t0 < timeout:
        if os.path.exists(os.path.join(run_dir, "patrol_done")):
            status = "done"
            break
        if proc.poll() is not None:
            status = "launch exited"
            break
        time.sleep(5)
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=20)
    except Exception:
        pass
    subprocess.run([STOP], capture_output=True)
    res = {"name": name, "config": " ".join(config), "seed": seed, "status": status, "wall_s": round(time.time() - t0)}
    try:
        res["scores"] = evaluator.score(run_dir)
    except Exception as e:                             # noqa: BLE001
        res["scores"] = {"error": repr(e)}
    return res


def table(results):
    rows = ["| config | seed | status | targets | found | false events | decisions ok | time to detect (s) | approach err (m) | duration (s) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r.get("scores") or {}
        rows.append(f"| {r['config']} | {r['seed']} | {r['status']} | {s.get('targets')} | {s.get('found')} | "
                    f"{len(s.get('false_events', []))} | {s.get('decision_accuracy')} | {s.get('mean_time_to_detect')} | "
                    f"{s.get('mean_approach_err')} | {s.get('duration')} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenario", default="random")
    ap.add_argument("--configs", nargs="+", default=["posture_model:=learned"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--timeout", type=float, default=1500)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "results.json")
    results = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["config"], r["seed"]) for r in results}
    for seed in a.seeds:
        for cfg in a.configs:
            config = shlex.split(cfg)
            if (" ".join(config), seed) in done:
                continue
            name = f"{'_'.join(c.split(':=')[1] for c in config)}_s{seed}"
            print(f"run {cfg} seed {seed}", flush=True)
            results.append(run_one(out, name, a.scenario, seed, config, a.extra, a.timeout))
            with open(path, "w") as f:
                json.dump(results, f, indent=1)
            print(table(results[-1:]).splitlines()[-1], flush=True)
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write(table(results) + "\n")
    print(table(results))


if __name__ == "__main__":
    main()
