#!/usr/bin/env python3
"""TN1: posture recognition on the simulated test split (project plan 7).

    python3 tools/eval_posture.py --data ~/tb4_help_data/sim_v1 --weights ~/tb4_help_data/models/posture_sim.pt

Compares, on the same images (GT boxes from the depth labels, camera pose from meta.jsonl):
  person_only  YOLO11-pose "person" boxes, no posture: every person would be checked
  geometry     YOLO11-pose boxes + rules on the top height (posture.py), no training
  learned      posture detector trained on sim images, fused with the rules (as people_perception)
Per method: precision / recall of each class, and of "needs attention" (sitting or lying on the
floor) by distance band; latency. Output: <data>/eval/posture_<split>.json + examples.jpg
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from turtlebot4_help_patrol import ground_projection as gp, posture as ps  # noqa: E402

K = gp.intrinsics(640, 480, 1.047)
BANDS = ((0.0, 2.0), (2.0, 3.5), (3.5, 99.0))
NAMES = ps.POSTURES


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_boxes(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * 640, float(cy) * 480, float(w) * 640, float(h) * 480
            out.append((int(c), [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return out


def optical(cam):
    T = np.array(cam)
    O = np.eye(4)
    O[:3, :3] = gp.R_BODY_OPTICAL
    return T @ O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default=os.path.expanduser("~/tb4_help_data/models/posture_sim.pt"))
    ap.add_argument("--pose", default=os.path.expanduser("~/tb4_help_data/models/yolo11n-pose.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="mps" if sys.platform == "darwin" else "")   # "": Ultralytics picks
    ap.add_argument("--conf", type=float, default=0.35)
    a = ap.parse_args()
    from ultralytics import YOLO
    root = os.path.expanduser(a.data)
    pose, det = YOLO(a.pose), YOLO(a.weights) if os.path.exists(a.weights) else None
    meta = {}
    for line in open(os.path.join(root, "meta.jsonl")):
        m = json.loads(line)
        meta[m["image"]] = m
    names = sorted(f[:-4] for f in os.listdir(os.path.join(root, "images", a.split)) if f.endswith(".jpg"))
    methods = ["person_only", "geometry"] + (["learned"] if det else [])
    stats = {m: {"tp": np.zeros(3), "fp": np.zeros(3), "fn": np.zeros(3), "help": np.zeros((len(BANDS), 3)),
                 "ms": []} for m in methods}           # help[band] = tp, fp, fn
    examples = []
    for k, n in enumerate(names):
        img = cv2.imread(os.path.join(root, "images", a.split, n + ".jpg"))
        gts = gt_boxes(os.path.join(root, "labels", a.split, n + ".txt"))
        T = optical(meta[n]["cam"])
        t0 = time.perf_counter()
        r = pose.predict(img, imgsz=640, conf=a.conf, device=a.device, verbose=False)[0]
        t_pose = time.perf_counter() - t0
        pboxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        dets_learned = []
        if det:
            t1 = time.perf_counter()
            q = det.predict(img, imgsz=640, conf=a.conf, device=a.device, verbose=False)[0]
            t_det = time.perf_counter() - t1
            for b, c, cls in zip(q.boxes.xyxy.cpu().numpy(), q.boxes.conf.cpu().numpy(), q.boxes.cls.cpu().numpy()):
                sc = np.full(3, (1 - c) / 2)
                sc[int(cls)] = c
                dets_learned.append((b, sc))
        preds = {"person_only": [], "geometry": [], "learned": []}
        for b in pboxes:
            g = ps.box_geometry(b, K, T, (640, 480))
            preds["person_only"].append((b, "person"))
            if g:
                aspect = (b[2] - b[0]) / max(1, b[3] - b[1])
                preds["geometry"].append((b, ps.decide(ps.geometry_probs(g["top_height"], g["truncated"], aspect))[0]))
        for b, sc in dets_learned:
            g = ps.box_geometry(b, K, T, (640, 480))
            geo = ps.geometry_probs(g["top_height"], g["truncated"], (b[2] - b[0]) / max(1, b[3] - b[1])) if g else None
            preds["learned"].append((b, ps.decide(ps.fuse(geo, sc, 0.6) if geo is not None else sc)[0]))
        for m in methods:
            stats[m]["ms"].append(1000 * (t_pose + (t_det if m == "learned" and det else 0.0)) if m != "learned"
                                  else 1000 * (t_det + t_pose))
            used = set()
            dists = {i: next((p["dist"] for p in meta[n]["people"] if True), 3.0) for i in range(len(gts))}
            infos = meta[n]["people"]
            for gi, (c, gb) in enumerate(gts):
                d = infos[gi]["dist"] if gi < len(infos) else dists[gi]
                band = next(i for i, (lo, hi) in enumerate(BANDS) if lo <= d < hi)
                best = max(range(len(preds[m])), key=lambda j: iou(preds[m][j][0], gb), default=None)
                hit = best is not None and best not in used and iou(preds[m][best][0], gb) >= 0.4
                label = preds[m][best][1] if hit else None
                if hit:
                    used.add(best)
                need = NAMES[c] != "normal"
                pred_need = label in ("sitting_floor", "lying_floor", "person")
                if m != "person_only":
                    if hit and label == NAMES[c]:
                        stats[m]["tp"][c] += 1
                    else:
                        stats[m]["fn"][c] += 1
                        if hit and label in NAMES:
                            stats[m]["fp"][NAMES.index(label)] += 1
                if need and pred_need:
                    stats[m]["help"][band][0] += 1
                elif need:
                    stats[m]["help"][band][2] += 1
                elif pred_need:
                    stats[m]["help"][band][1] += 1
            for j, (b, label) in enumerate(preds[m]):      # predictions on nothing (objects, artefacts)
                if j in used:
                    continue
                if label in ("sitting_floor", "lying_floor", "person"):
                    stats[m]["help"][1][1] += 1
                if m != "person_only" and label in NAMES:
                    stats[m]["fp"][NAMES.index(label)] += 1
        if det and len(examples) < 9 and any(c > 0 for c, _ in gts) and k % 5 == 0:
            vis = img.copy()
            for b, label in preds["learned"]:
                col = {"normal": (60, 200, 60), "sitting_floor": (0, 160, 255), "lying_floor": (40, 40, 255)}[label]
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
                cv2.putText(vis, label, (int(b[0]), max(14, int(b[1]) - 4)), 0, 0.55, col, 2)
            examples.append(cv2.resize(vis, (427, 320)))
    out = {"split": a.split, "images": len(names)}
    for m in methods:
        s = stats[m]
        res = {"latency_ms": round(float(np.mean(s["ms"])), 1)}
        if m != "person_only":
            res["per_class"] = {NAMES[c]: {"precision": round(float(s["tp"][c] / max(1, s["tp"][c] + s["fp"][c])), 3),
                                           "recall": round(float(s["tp"][c] / max(1, s["tp"][c] + s["fn"][c])), 3),
                                           "n": int(s["tp"][c] + s["fn"][c])} for c in range(3)}
        h = s["help"]
        tot = h.sum(0)
        res["needs_attention"] = {"precision": round(float(tot[0] / max(1, tot[0] + tot[1])), 3),
                                  "recall": round(float(tot[0] / max(1, tot[0] + tot[2])), 3),
                                  "by_distance": {f"{lo}-{hi if hi < 50 else 'inf'} m":
                                                  {"recall": round(float(h[i][0] / max(1, h[i][0] + h[i][2])), 3),
                                                   "n": int(h[i][0] + h[i][2])} for i, (lo, hi) in enumerate(BANDS)}}
        out[m] = res
    if det:
        v = det.val(data=os.path.join(root, "data.yaml"), split=a.split, imgsz=640, device=a.device, plots=False,
                    verbose=False, project=os.path.join(root, "eval"), name="val", exist_ok=True)
        out["learned"]["map50"] = round(float(v.box.map50), 3)
        out["learned"]["map50_per_class"] = {NAMES[int(c)]: round(float(v.box.ap50[i]), 3)
                                             for i, c in enumerate(v.box.ap_class_index)}
    os.makedirs(os.path.join(root, "eval"), exist_ok=True)
    with open(os.path.join(root, "eval", f"posture_{a.split}.json"), "w") as f:
        json.dump(out, f, indent=1)
    if examples:
        while len(examples) % 3:
            examples.append(np.zeros_like(examples[0]))
        cv2.imwrite(os.path.join(root, "eval", "examples.jpg"),
                    np.vstack([np.hstack(examples[i:i + 3]) for i in range(0, len(examples), 3)]))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
