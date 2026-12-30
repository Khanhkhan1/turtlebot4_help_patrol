#!/usr/bin/env python3
"""Pictures of a running simulation from outside the robot (slides, report).

    python3 tools/overview_shot.py --out DIR [--run-dir RUN] [--asks 2]

Spawns a static camera (no Sensors plugin: the robot's Sensors system renders it), takes an oblique
and a top-down view of the care home, then - if --run-dir is given - waits for help_manager's
"asking" events and takes a close view behind the robot each time it questions someone.
The camera (no visual, invisible to the robot) renders at 1 Hz and stays until the run ends.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turtlebot4_help_patrol import gz_tools  # noqa: E402
from turtlebot4_help_patrol.people_models import rot_matrix  # noqa: E402

WORLD, CAM = "care_home", "overview_cam"


def cam_sdf(w, h, hfov):
    return f"""<?xml version="1.0"?><sdf version="1.8"><model name="{CAM}"><static>true</static><link name="link">
<sensor name="cam" type="camera"><always_on>1</always_on><update_rate>1</update_rate><topic>overview</topic>
<camera><horizontal_fov>{hfov}</horizontal_fov><image><width>{w}</width><height>{h}</height></image>
<clip><near>0.2</near><far>40</far></clip></camera></sensor></link></model></sdf>"""


def pose(x, y, z, pitch, yaw):
    T = np.eye(4)
    T[:3, :3] = rot_matrix(0.0, pitch, yaw)
    T[:3, 3] = (x, y, z)
    return T


def look_at(cx, cy, cz, tx, ty, tz=0.3):
    yaw = math.atan2(ty - cy, tx - cx)
    pitch = math.atan2(cz - tz, math.hypot(tx - cx, ty - cy))
    return pose(cx, cy, cz, pitch, yaw)


class Grab(Node):
    def __init__(self):
        super().__init__("overview_shot")
        self.img, self.n = None, 0
        self.create_subscription(Image, "/overview", self.on_img, 2)

    def on_img(self, m):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
        self.img = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding == "rgb8" else a.copy()
        self.n += 1

    def frame(self, settle=2, timeout=20.0):
        n0, t0 = self.n, time.time()
        while self.n < n0 + settle and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.img if self.n >= n0 + settle else None


def bridge():
    return subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge",
                             "/overview@sensor_msgs/msg/Image[ignition.msgs.Image"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--asks", type=int, default=2, help="close views of this many asking events")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--skip-ids", type=int, nargs="*", default=[], help="events already pictured")
    ap.add_argument("--no-overview", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    node = Grab()
    sdf = os.path.join(tempfile.mkdtemp(), "overview_cam.sdf")
    with open(sdf, "w") as f:
        f.write(cam_sdf(1920, 1080, 1.1))
    shots = [("overview_oblique", look_at(-6.4, -7.0, 10.0, 0.3, 0.2, 0.0)),
             ("overview_top", pose(0.0, 0.0, 14.5, math.pi / 2, math.pi / 2))]
    if not gz_tools.spawn_file(WORLD, sdf, CAM, *shots[0][1][:3, 3]):
        print("camera not spawned (already there?)", flush=True)

    def shoot(name, T):
        # a new pose is only rendered by a fresh subscription: one bridge per picture
        gz_tools.set_pose(WORLD, CAM, T)
        time.sleep(1.0)
        br = bridge()
        try:
            img = node.frame(settle=3)
        finally:
            stop(br)
        if img is not None:
            cv2.imwrite(os.path.join(a.out, f"{name}.png"), img)
            print("saved", name, flush=True)

    try:
        if not a.no_overview:
            for name, T in shots:
                shoot(name, T)
        if a.run_dir:
            done, t0 = set(a.skip_ids), time.time()
            ev_path = os.path.join(a.run_dir, "events.jsonl")
            while len(done) - len(a.skip_ids) < a.asks and time.time() - t0 < a.timeout:
                time.sleep(1.0)
                if not os.path.exists(ev_path):
                    continue
                for line in open(ev_path):
                    e = json.loads(line)
                    if e["state"] != "asking" or e["id"] in done or not e.get("robot"):
                        continue
                    done.add(e["id"])
                    rx, ry, ryaw = e["robot"]
                    # high above and a little behind the robot (over the 2.5 m walls), aimed between
                    # robot and person so that both are in the picture
                    back, side, height = 1.0, 0.5, 4.6
                    cx = rx - back * math.cos(ryaw) - side * math.sin(ryaw)
                    cy = ry - back * math.sin(ryaw) + side * math.cos(ryaw)
                    tx, ty = rx + 0.6 * (e["x"] - rx), ry + 0.6 * (e["y"] - ry)
                    shoot(f"ask_event{e['id']}", look_at(cx, cy, height, tx, ty, 0.0))
                    break
    finally:
        # the camera is left in place: it has no visual, so the robot camera never sees it, and
        # removing a rendering sensor from a running Fortress scene is not worth the risk mid-run
        rclpy.shutdown()


if __name__ == "__main__":
    main()
