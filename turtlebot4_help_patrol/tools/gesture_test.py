#!/usr/bin/env python3
"""Check the gesture recognizer on real video (TN5): webcam or a video file.

    python3 tools/gesture_test.py                       # laptop webcam 0
    python3 tools/gesture_test.py --source clip.mp4     # a recorded clip (e.g. from the robot camera)
    python3 tools/gesture_test.py --source clip.mp4 --posture lying_floor --out res.csv

Shows YOLO11-pose keypoints and the gesture of the largest person (raise_hand / wave / none);
--out writes one line per frame (time, gesture) to compare with what was done in the clip.
q quits. Same code as people_tracker (gestures.GestureTracker).
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from turtlebot4_help_patrol.gestures import GestureTracker, raised_wrists  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--weights", default=os.path.expanduser("~/tb4_help_data/models/yolo11n-pose.pt"))
    ap.add_argument("--posture", default="normal", choices=["normal", "sitting_floor", "lying_floor"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    tracker = GestureTracker()
    writer = csv.writer(open(a.out, "w")) if a.out else None
    t0 = time.time()
    fps_t, n = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) if not a.source.isdigit() else time.time() - t0
        r = model.predict(frame, imgsz=640, conf=0.35, device=a.device, verbose=False)[0]
        gesture = "none"
        if len(r.boxes) and r.keypoints is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
            k = r.keypoints.data.cpu().numpy()[i]
            gesture = tracker.update(t, k, a.posture, boxes[i])
            up = raised_wrists(k, a.posture, boxes[i])
            for u, v, s in k:
                if s > 0.35:
                    cv2.circle(frame, (int(u), int(v)), 4, (0, 255, 255), -1)
            x0, y0, x1, y1 = boxes[i].astype(int)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0), 2)
            cv2.putText(frame, f"raised L/R: {up[0]}/{up[1]}", (10, 60), 0, 0.7, (255, 255, 255), 2)
        col = {"raise_hand": (0, 200, 0), "wave": (0, 0, 255)}.get(gesture, (200, 200, 200))
        cv2.putText(frame, f"gesture: {gesture}", (10, 30), 0, 0.9, col, 2)
        n += 1
        if time.time() - fps_t > 1:
            cv2.setWindowTitle("gesture_test", f"gesture_test {n / (time.time() - fps_t):.1f} fps")
            fps_t, n = time.time(), 0
        if writer:
            writer.writerow([f"{t:.2f}", gesture])
        cv2.imshow("gesture_test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
