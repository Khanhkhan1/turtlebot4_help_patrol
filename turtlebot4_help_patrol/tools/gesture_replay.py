#!/usr/bin/env python3
"""Replay the keypoints recorded by gesture_trials.py through GestureTracker (new thresholds) and
score each trial as help_manager would: the first gesture after the question is the answer.

    python3 tools/gesture_replay.py [~/tb4_help_data/eval/gesture_webcam_frames.json ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turtlebot4_help_patrol.gestures import GestureTracker  # noqa: E402


def replay(path):
    d = json.load(open(os.path.expanduser(path)))
    by = {}
    for f in d["frames"]:
        by.setdefault(f["trial"], []).append(f)
    rows = []
    for tr, fs in sorted(by.items()):
        g = GestureTracker()
        g.require_raise = True
        ans, t_ans = "none", None
        for f in fs:
            r = g.update(f["t"], np.array(f["kp"]), "normal", f["box"])
            if r != "none":
                ans, t_ans = r, f["t"]
                break
        rows.append({"trial": tr, "expected": d["order"][tr - 1], "recorded": fs[-1]["gesture"] if fs else "none",
                     "replay": ans, "t": t_ans, "frames": len(fs), "until_s": fs[-1]["t"] if fs else 0})
    return rows


def main():
    paths = sys.argv[1:] or ["~/tb4_help_data/eval/gesture_webcam_frames.json"]
    allr = []
    for p in paths:
        allr += replay(p)
    for r in allr:
        print(f"trial {r['trial']}: expected {r['expected']:10s} recorded {r['recorded']:10s} replay {r['replay']:10s} "
              f"t={r['t']}  ({r['frames']} frames, {r['until_s']:.1f} s recorded)")
    ok = sum(r["replay"] == r["expected"] for r in allr)
    print(f"replay: {ok}/{len(allr)} correct")


if __name__ == "__main__":
    main()
