#!/usr/bin/env python3
"""TN5 on a webcam: guided trials of the answer gestures, scored the way help_manager does.

    python3 tools/gesture_trials.py [--rounds 3] [--window 10] [--device cpu]

Each trial imitates one question of the robot: the gesture history is cleared (the hand has to go
up after the question), a voice (Linux `espeak-ng`, macOS `say`) asks for one action - raise a hand, wave, or
do nothing - and the first gesture recognised within `--window` seconds is the answer, as in
help_manager.wait_answer. Only the per-trial results are written (no images, no video).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from turtlebot4_help_patrol.gestures import GestureTracker, raised_wrists  # noqa: E402

ACTIONS = {   # expected answer -> (text on screen, spoken request)
    "raise_hand": ("RAISE a hand and hold it", "Are you OK? If you are, please raise your hand."),
    "wave": ("WAVE side to side", "Please wave to call the robot."),
    "none": ("Hands down, do NOTHING", "This time, stand still and do nothing."),
}
FONTS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial Unicode.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size):
    for p in FONTS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_text(frame, lines, f):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for i, (txt, col) in enumerate(lines):
        d.text((16, 12 + i * 44), txt, font=f, fill=col, stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def say(text):
    """English voice: Linux espeak-ng, macOS `say` (none: silent)."""
    for cmd in (["espeak-ng", "-v", "en"], ["say", "-v", "Samantha"]):
        try:
            return subprocess.Popen(cmd + [text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            continue
    return None


def beep():
    for cmd in (["afplay", "/System/Library/Sounds/Tink.aiff"], ["paplay", "/usr/share/sounds/freedesktop/stereo/bell.oga"]):
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            continue


def kp_ok(k, i, thr=0.35):
    return k[i, 2] > thr


def framing_state(r, h):
    """Is the person framed so that a raised hand stays in the image? -> (ok, advice)."""
    if not len(r.boxes) or r.keypoints is None:
        return False, "Nobody in view"
    boxes = r.boxes.xyxy.cpu().numpy()
    j = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    k = r.keypoints.data.cpu().numpy()[j]
    if not (kp_ok(k, 5) and kp_ok(k, 6)):
        return False, "Shoulders not in view"
    if not (kp_ok(k, 9) or kp_ok(k, 10)):
        return False, "Wrists not in view: step back"
    sh_y = min(k[5, 1], k[6, 1])
    span = max(k[5, 1], k[6, 1], k[11, 1] if kp_ok(k, 11) else 0) - sh_y
    # a raised hand reaches about one upper-arm + forearm (~0.6 shoulder-to-hip) above the shoulders
    room = sh_y - max(30.0, 0.9 * max(span, 0.12 * h))
    if room < 0:
        return False, "No room above the head: step back or tilt the screen back"
    return True, "Good, stay there"


def check_framing(cap, model, device, f, timeout):
    t0, t_ok = time.time(), None
    while time.time() - t0 < timeout:
        ok, frame = cap.read()
        if not ok:
            continue
        r = model.predict(frame, imgsz=640, conf=0.35, device=device, verbose=False)[0]
        good, advice = framing_state(r, frame.shape[0])
        now = time.time()
        t_ok = (t_ok or now) if good else None
        view = draw_text(cv2.flip(frame, 1), [("Position check (2-3 m from the laptop)", (255, 255, 255)),
                                              (advice, (0, 255, 120) if good else (255, 160, 0))], f)
        cv2.imshow("TN5 gesture trials", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return None
        if t_ok and now - t_ok > 2.0:
            return {"ok": True, "waited_s": round(now - t0, 1)}
    print("framing check: no good position within the timeout, starting anyway")
    return {"ok": False, "waited_s": round(time.time() - t0, 1)}


def summarize(trials, fps):
    out = {"trials": len(trials), "fps": round(fps, 1), "per_action": {}}
    for exp in ACTIONS:
        ts = [t for t in trials if t["expected"] == exp]
        if not ts:
            continue
        ok = [t for t in ts if t["answer"] == exp]
        lat = [t["t_answer"] for t in ok if t["t_answer"] is not None]
        lat_v = [t["t_after_voice"] for t in ok if t.get("t_after_voice") is not None]
        out["per_action"][exp] = {
            "n": len(ts), "correct": len(ok),
            "answers": {a: sum(1 for t in ts if t["answer"] == a) for a in ACTIONS},
            "mean_time_from_question_s": round(float(np.mean(lat)), 2) if lat else None,
            "mean_time_after_voice_s": round(float(np.mean(lat_v)), 2) if lat_v else None,
        }
    n_ok = sum(1 for t in trials if t["answer"] == t["expected"])
    out["accuracy"] = round(n_ok / len(trials), 3) if trials else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--weights", default=os.path.expanduser("~/tb4_help_data/models/yolo11n-pose.pt"))
    ap.add_argument("--device", default="cpu", help="cpu leaves the GPU to a running simulation")
    ap.add_argument("--rounds", type=int, default=3, help="trials per action")
    ap.add_argument("--window", type=float, default=10.0, help="answer window [s], as ask_timeout")
    ap.add_argument("--prep", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--framing-timeout", type=float, default=90.0)
    ap.add_argument("--out", default=os.path.expanduser("~/tb4_help_data/eval/gesture_webcam.json"))
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    cap = cv2.VideoCapture(a.camera)
    ok, frame = cap.read()
    for _ in range(20):                       # the first frames can be empty while the camera starts
        if ok and frame is not None:
            break
        time.sleep(0.1)
        ok, frame = cap.read()
    if not ok or frame is None:
        print("camera not available (macOS camera permission for the terminal app?)")
        return 2

    order = [k for k in ACTIONS for _ in range(a.rounds)]
    random.Random(a.seed).shuffle(order)
    f_big = font(34)
    tracker = GestureTracker()
    trials, frames, t_run0, log = [], 0, time.time(), []
    cv2.namedWindow("TN5 gesture trials", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("TN5 gesture trials", 960, 540)

    say("Please step back two to three metres, so that your whole body and some space above your head are in view.")
    framing = check_framing(cap, model, a.device, f_big, a.framing_timeout)
    if framing is None:
        cap.release()
        cv2.destroyAllWindows()
        return 1
    say("Good position. Starting now.")
    quit_ = False
    for i, exp in enumerate(order):
        text, request = ACTIONS[exp]
        for phase in ("prep", "ask"):
            t_phase = time.time()
            dur = a.prep if phase == "prep" else a.window
            voice, t_voice_end = None, None
            if phase == "ask":
                tracker.reset()
                tracker.require_raise = True          # as help_manager: the hand goes up after the question
                voice = say(request)
            trial = {"i": i + 1, "expected": exp, "answer": "none", "t_answer": None,
                     "frames": 0, "person": 0, "wrist_seen": 0, "wrist_raised": 0}
            while time.time() - t_phase < dur:
                ok, frame = cap.read()
                if not ok:
                    continue
                now = time.time()
                if voice is not None and t_voice_end is None and voice.poll() is not None:
                    t_voice_end = now
                r = model.predict(frame, imgsz=640, conf=0.35, device=a.device, verbose=False)[0]
                frames += 1
                gesture, up = "none", [False, False]
                if len(r.boxes) and r.keypoints is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    j = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
                    k = r.keypoints.data.cpu().numpy()[j]
                    if phase == "ask":
                        gesture = tracker.update(now, k, "normal", boxes[j])
                    up = raised_wrists(k, "normal", boxes[j])
                    if phase == "ask":
                        log.append({"trial": i + 1, "t": round(now - t_phase, 3), "kp": np.round(k, 2).tolist(),
                                    "box": np.round(boxes[j], 1).tolist(), "gesture": gesture})
                    trial["person"] += 1
                    trial["wrist_seen"] += int(kp_ok(k, 9) or kp_ok(k, 10))
                    trial["wrist_raised"] += int(any(up))
                    for u, v, s in k:
                        if s > 0.35:
                            cv2.circle(frame, (int(u), int(v)), 5, (0, 255, 255), -1)
                    x0, y0, x1, y1 = boxes[j].astype(int)
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0), 2)
                trial["frames"] += 1
                if phase == "ask" and gesture != "none":
                    trial.update(answer=gesture, t_answer=round(now - t_phase, 2),
                                 t_after_voice=round(now - t_voice_end, 2) if t_voice_end else None)
                    beep()
                    break
                left = dur - (now - t_phase)
                head = (f"Trial {i + 1}/{len(order)}: get ready, hands down ({left:.0f} s)" if phase == "prep"
                        else f"Trial {i + 1}/{len(order)}: the robot is asking ({left:.0f} s)")
                view = draw_text(cv2.flip(frame, 1), [
                    (head, (255, 255, 255)),
                    # the action is only told with the question (as with the robot): nothing to prepare
                    ("Hands down, wait for the question" if phase == "prep" else text,
                     (255, 220, 0) if phase == "prep" else (0, 255, 120)),
                    (f"hand up L/R: {up[1]}/{up[0]}   recognised: {gesture}", (230, 230, 230)),
                ], f_big)
                cv2.imshow("TN5 gesture trials", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    quit_ = True
                    break
            if voice is not None and voice.poll() is None:
                voice.terminate()
            if quit_:
                break
            if phase == "ask":
                trials.append(trial)
                print(f"trial {trial['i']}: expected {exp:10s} answer {trial['answer']:10s} "
                      f"t={trial['t_answer']}  frames {trial['frames']} person {trial['person']} "
                      f"wrist seen {trial['wrist_seen']} raised {trial['wrist_raised']}", flush=True)
        if quit_:
            break
    cap.release()
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)
    res = summarize(trials, frames / max(1e-6, time.time() - t_run0))
    res.update({"device": a.device, "window_s": a.window, "camera": "MacBook webcam", "framing": framing,
                "results": trials})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    with open(a.out.replace(".json", "_frames.json"), "w") as f:     # keypoints only, no images
        json.dump({"order": order, "frames": log}, f)
    print(json.dumps({k: res[k] for k in ("trials", "accuracy", "fps", "per_action")}, indent=1, ensure_ascii=False))
    say("All done. Thank you.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
