#!/usr/bin/env python3
"""Report of one patrol / demo run: <run_dir>/report.html (self-contained) + report.md + map.png.

Called by help_manager after each event and at the end; offline:
    ros2 run turtlebot4_help_patrol report_generator <run_dir> [map.yaml]
"""
import base64
import html
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

KIND_TEXT = {"fallen": "person lying on the floor", "sitting_floor": "person sitting on the floor", "call": "person waving"}
STATE_TEXT = {"detected": "detected", "approaching": "approaching", "asking": "asking", "ok": "OK", "alert": "alert",
              "acknowledged": "acknowledged by staff", "timeout": "no acknowledgement", "lost": "could not reach",
              "dismissed": "close look: not on the floor", "unconfirmed": "close look: nobody there"}
OUTCOME_COL = {"ok": (60, 170, 60), "alert": (40, 40, 220), "acknowledged": (40, 40, 220), "timeout": (40, 40, 220),
               "lost": (150, 150, 150), "dismissed": (190, 160, 60), "unconfirmed": (190, 160, 60)}


def outcome(ev):
    states = [h["state"] for h in ev.get("history", [])]
    if "alert" in states:
        return "alert"
    if "ok" in states:
        return "ok"
    if "dismissed" in states:
        return "dismissed"
    if "unconfirmed" in states:
        return "unconfirmed"
    if "lost" in states:
        return "lost"
    return states[-1] if states else "?"


def draw_map(map_yaml, events, path, scale=4):
    with open(map_yaml) as f:
        m = yaml.safe_load(f)
    img = cv2.imread(os.path.join(os.path.dirname(map_yaml), m["image"]), cv2.IMREAD_GRAYSCALE)
    res, (ox, oy) = m["resolution"], m["origin"][:2]
    h, w = img.shape
    base = cv2.cvtColor(cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

    def px(x, y):
        return int(round((x - ox) / res * scale)), int(round((h - (y - oy) / res) * scale))

    if path and len(path) > 1:
        cv2.polylines(base, [np.array([px(*p) for p in path], np.int32)], False, (200, 130, 0), 2, cv2.LINE_AA)
        cv2.circle(base, px(*path[0]), 7, (0, 150, 0), -1)
    for ev in events:
        c = OUTCOME_COL.get(outcome(ev), (0, 140, 255))
        p = px(ev["x"], ev["y"])
        cv2.circle(base, p, 12, c, -1, cv2.LINE_AA)
        cv2.circle(base, p, 12, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(base, f"#{ev['id']}", (p[0] + 14, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return base


def plain_map(events, path):
    """No map (real robot demo, odom frame): events and path on a 1 m grid."""
    pts = [(e["x"], e["y"]) for e in events] + list(path or [])
    if not pts:
        pts = [(0, 0)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs) - 1.5, max(xs) + 1.5, min(ys) - 1.5, max(ys) + 1.5
    s = 120
    W, H = int((x1 - x0) * s), int((y1 - y0) * s)
    img = np.full((H, W, 3), 255, np.uint8)
    px = lambda x, y: (int((x - x0) * s), int((y1 - y) * s))   # noqa: E731
    for gx in np.arange(math.floor(x0), x1, 1.0):
        cv2.line(img, px(gx, y0), px(gx, y1), (225, 225, 225), 1)
    for gy in np.arange(math.floor(y0), y1, 1.0):
        cv2.line(img, px(x0, gy), px(x1, gy), (225, 225, 225), 1)
    if path and len(path) > 1:
        cv2.polylines(img, [np.array([px(*p) for p in path], np.int32)], False, (200, 130, 0), 2, cv2.LINE_AA)
    for ev in events:
        c = OUTCOME_COL.get(outcome(ev), (0, 140, 255))
        cv2.circle(img, px(ev["x"], ev["y"]), 14, c, -1)
        cv2.putText(img, f"#{ev['id']}", (px(ev["x"], ev["y"])[0] + 16, px(ev["x"], ev["y"])[1]), 0, 0.7, (0, 0, 0), 2)
    return img


def b64(path_or_img):
    if isinstance(path_or_img, str):
        with open(path_or_img, "rb") as f:
            return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", path_or_img)[1].tobytes()).decode()


def make_report(run_dir, map_yaml, events, path, t0, t1, mode="patrol"):
    img = draw_map(map_yaml, events, path) if map_yaml and os.path.exists(map_yaml) else plain_map(events, path)
    cv2.imwrite(os.path.join(run_dir, "map.png"), img)
    length = sum(math.dist(a, b) for a, b in zip(path, path[1:])) if path else 0.0
    n = {k: sum(1 for e in events if outcome(e) == k) for k in ("ok", "alert", "lost", "dismissed", "unconfirmed")}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"mode": mode, "duration": round(t1 - t0, 1), "path_length": round(length, 2), "events": [
            {k: e.get(k) for k in ("id", "kind", "person_id", "x", "y", "posture")} | {"outcome": outcome(e),
                                                                                    "history": e.get("history", [])}
            for e in events], "path": path}, f, indent=1)
    md = [f"# Patrol report ({'simulation' if mode == 'patrol' else 'real robot demo'})", "",
          f"- Duration: {t1 - t0:.0f} s, distance {length:.1f} m",
          f"- Events: {len(events)} (OK: {n['ok']}, alert: {n['alert']}, ignored after a close look: {n['dismissed'] + n['unconfirmed']}, "
          f"could not reach: {n['lost']})", "",
          "![map](map.png)", "", "| # | Kind | Position (x, y) m | Outcome | Timeline |", "|---|---|---|---|---|"]
    cards = []
    for e in events:
        hist = e.get("history", [])
        tl = "; ".join(f"{h['t_rel']:.0f} s {STATE_TEXT.get(h['state'], h['state'])}" for h in hist)
        md.append(f"| {e['id']} | {KIND_TEXT.get(e['kind'], e['kind'])} | {e['x']:.2f}, {e['y']:.2f} | "
                  f"{STATE_TEXT.get(outcome(e), outcome(e))} | {tl} |")
        snaps = [os.path.join(run_dir, s) for s in e.get("snapshots", []) if os.path.exists(os.path.join(run_dir, s))]
        pics = "".join(f'<img src="{b64(s)}">' for s in snaps[:2])
        notes = "<br>".join(html.escape(f"{h['t_rel']:.1f} s: {STATE_TEXT.get(h['state'], h['state'])} {h.get('note', '')}")
                            for h in hist)
        col = "#c33" if outcome(e) == "alert" else "#3a3" if outcome(e) == "ok" else "#888"
        cards.append(f'<div class="card"><b>#{e["id"]} {html.escape(KIND_TEXT.get(e["kind"], e["kind"]))}</b> '
                     f'<span style="color:{col}">● {html.escape(STATE_TEXT.get(outcome(e), outcome(e)))}</span><br>'
                     f'position ({e["x"]:.2f}, {e["y"]:.2f}) m<br>{pics}<small>{notes}</small></div>')
    with open(os.path.join(run_dir, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    css = ("body{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:24px;max-width:1100px;color:#222}"
           ".card{border:1px solid #ccc;border-radius:6px;padding:8px;margin:8px 0}.card img{width:48%;margin:4px 1%}"
           ".kpi{display:flex;gap:14px}.kpi div{background:#f4f4f4;padding:8px 14px;border-radius:6px}"
           ".kpi b{font-size:22px;display:block}")
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Patrol report</title>"
            f"<style>{css}</style></head><body><h1>Patrol report</h1>"
            f"<p>Duration {t1 - t0:.0f} s, distance {length:.1f} m.</p><div class='kpi'>"
            f"<div><b>{len(events)}</b>events</div><div><b>{n['alert']}</b>alerts</div><div><b>{n['ok']}</b>OK</div>"
            f"<div><b>{n['dismissed'] + n['unconfirmed']}</b>ignored after a close look</div><div><b>{n['lost']}</b>could not reach</div></div><h2>Map</h2><img src='{b64(img)}' style='max-width:100%'>"
            f"<h2>Events</h2>{''.join(cards)}</body></html>")
    with open(os.path.join(run_dir, "report.html"), "w") as f:
        f.write(page)
    return os.path.join(run_dir, "report.html")


def main():
    run_dir = os.path.expanduser(sys.argv[1])
    map_yaml = sys.argv[2] if len(sys.argv) > 2 else ""
    with open(os.path.join(run_dir, "summary.json")) as f:
        s = json.load(f)
    print(make_report(run_dir, map_yaml, s["events"], s.get("path", []), 0.0, s["duration"], s["mode"]))


if __name__ == "__main__":
    main()
