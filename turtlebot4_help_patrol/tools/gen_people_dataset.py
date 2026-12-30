#!/usr/bin/env python3
"""Simulated dataset for the posture detector, with automatic labels.

For each scene, people (normal / sitting on the floor / lying on the floor) and look-alike
objects are spawned in a room of the running care-home world; a free-floating copy of the
robot's OAK-D (640x480, HFOV 60 deg, 0.186 m above the floor) is moved to views around them.
Labels come from depth, not from meshes: each view is rendered twice, with the people and with
the people moved away; the pixels whose depth changed belong to people, and each pixel is given
to the nearest person by back-projecting it to the floor. Train/val/test are split by scene.

    ros2 launch turtlebot4_help_patrol datagen.launch.py                  # terminal 1
    python3 tools/gen_people_dataset.py --calibrate                       # once: floor offsets of lying models
    python3 tools/gen_people_dataset.py --out ~/tb4_help_data/sim_v1 --scenes 120 --views 14
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from turtlebot4_help_patrol import ground_projection as gp, gz_tools, people_models as pm  # noqa: E402
from turtlebot4_help_patrol.layout import Layout  # noqa: E402

WORLD = "care_home"
CAM = "datacam"
CAM_H = 0.186
K = gp.intrinsics(640, 480, 1.047)        # Gazebo's camera_info has 320x240 intrinsics: not used
CALIB = os.path.join(ROOT, "config", "people_calib.yaml")
POSTURE_P = {"normal": 0.4, "sitting_floor": 0.22, "lying_floor": 0.38}


def datacam_sdf(render_engine):
    return f"""<?xml version="1.0"?><sdf version="1.8"><model name="{CAM}"><static>true</static><link name="link">
<sensor name="rgbd" type="rgbd_camera"><always_on>1</always_on><update_rate>10</update_rate><topic>{CAM}</topic>
<camera><horizontal_fov>1.047</horizontal_fov><image><width>640</width><height>480</height></image>
<clip><near>0.3</near><far>15</far></clip>
<noise><type>gaussian</type><mean>0</mean><stddev>0.007</stddev></noise></camera></sensor></link>
<plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
<render_engine>{render_engine}</render_engine></plugin></model></sdf>"""


def pose_T(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    T = np.eye(4)
    T[:3, :3] = pm.rot_matrix(roll, pitch, yaw)
    T[:3, 3] = (x, y, z)
    return T


def optical_T(link_T):
    T = np.eye(4)
    T[:3, :3] = gp.R_BODY_OPTICAL
    return link_T @ T


class Grabber(Node):
    def __init__(self):
        super().__init__("gen_people_dataset", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.rgb, self.depth, self.info = {}, {}, False
        self.create_subscription(Image, f"/{CAM}/image", self.on_rgb, 5)
        self.create_subscription(Image, f"/{CAM}/depth_image", self.on_depth, 5)
        self.create_subscription(CameraInfo, f"/{CAM}/camera_info", lambda m: setattr(self, "info", True), 5)

    @staticmethod
    def key(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def on_rgb(self, m):
        self.rgb[self.key(m)] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy()
        for k in sorted(self.rgb)[:-6]:
            del self.rgb[k]

    def on_depth(self, m):
        self.depth[self.key(m)] = np.frombuffer(m.data, np.float32).reshape(m.height, m.width).copy()
        for k in sorted(self.depth)[:-6]:
            del self.depth[k]

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_clock(self, timeout=20.0):
        t0 = time.time()
        while self.now() <= 0.0 and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.now() > 0.0

    def frame_after(self, dt=0.35, timeout=10.0):
        t_min = self.now() + dt
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            common = sorted(k for k in self.rgb if k in self.depth and k >= t_min)
            if common:
                return self.rgb[common[0]], self.depth[common[0]]
        return None

    def wait_sim(self, dt):
        t_end = self.now() + dt
        t0 = time.time()
        while self.now() < t_end and time.time() - t0 < 30:
            rclpy.spin_once(self, timeout_sec=0.05)


def changed_mask(d_with, d_without, tol=0.05):
    a = np.where(np.isfinite(d_with), d_with, 1e3)
    b = np.where(np.isfinite(d_without), d_without, 1e3)
    m = (b - a > tol) & (a < 14.0)                     # something appeared in front
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m.astype(bool)


def backproject(depth, mask, T_map_cam):
    vs, us = np.nonzero(mask)
    z = depth[vs, us]
    rays = gp.pixel_rays(K, np.stack([us + 0.5, vs + 0.5], 1)) * z[:, None]
    pts = rays @ T_map_cam[:3, :3].T + T_map_cam[:3, 3]
    return us, vs, pts


def seg_dist(p, seg):
    a, b = seg
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def label_view(people, depth_with, depth_without, T_map_cam, min_px=120):
    """YOLO boxes (cls, cx, cy, w, h normalised) + per-person info for one view."""
    m = changed_mask(depth_with, depth_without)
    if not m.any():
        return [], []
    us, vs, pts = backproject(depth_with, m, T_map_cam)
    dist = np.stack([seg_dist(pts[:, :2], pm.body_segment(p)) for p in people], 1)
    # a pixel can only belong to a person whose posture allows its height
    zmax = np.array([{"lying_floor": 0.75, "sitting_floor": 1.25}.get(p["posture"], 2.2) for p in people])
    dist[pts[:, 2][:, None] > zmax[None, :]] = 9.9
    owner = np.argmin(dist, 1)
    ok = dist[np.arange(len(owner)), owner] < 0.8
    lines, info = [], []
    h, w = depth_with.shape
    for i, p in enumerate(people):
        sel = ok & (owner == i)
        if sel.sum() < min_px:
            continue
        x0, x1, y0, y1 = us[sel].min(), us[sel].max() + 1, vs[sel].min(), vs[sel].max() + 1
        if sel.sum() < 0.12 * (x1 - x0) * (y1 - y0):        # scattered pixels, not a body
            continue
        cls = pm.POSTURES.index(p["posture"])
        lines.append(f"{cls} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}")
        cam_xy = T_map_cam[:2, 3]
        info.append({"name": p["name"], "posture": p["posture"], "model": p["model"], "px": int(sel.sum()),
                     "dist": round(float(np.min(seg_dist(cam_xy[None], pm.body_segment(p)))), 3),
                     "truncated": bool(y0 <= 1)})
    return lines, info


def free_spot(rng, lay, room, taken, clearance=0.45, spacing=1.1):
    x0, y0, x1, y1 = lay.rooms[room]
    for _ in range(300):
        x, y = rng.uniform(x0 + 0.3, x1 - 0.3), rng.uniform(y0 + 0.3, y1 - 0.3)
        if lay.is_free(x, y, clearance) and all(math.hypot(x - a, y - b) > spacing for a, b in taken):
            return x, y
    return None


def place_scene(rng, lay, idx, calib, mesh_dir):
    room = str(rng.choice([r for r in lay.rooms]))
    taken, people, decoys = [], [], []
    for k in range(int(rng.integers(1, 4))):
        posture = str(rng.choice(list(POSTURE_P), p=list(POSTURE_P.values())))
        person = None
        for _ in range(25):
            p = free_spot(rng, lay, room, taken, clearance=0.5)
            if p is None:
                break
            cand = pm.make_person(rng, posture, f"s{idx}p{k}", p[0], p[1], calib=calib)
            # a lying body must fit in free space along its whole length (arms included)
            seg = pm.body_segment(cand)
            if posture != "lying_floor" or all(lay.is_free(*(seg[0] + t * (seg[1] - seg[0])), 0.4)
                                               for t in np.linspace(-0.05, 1.05, 9)):
                person = cand
                break
        if person is None:
            continue
        people.append(person)
        taken += [tuple(pm.person_center(person))]
    for k in range(int(rng.integers(0, 3))):
        p = free_spot(rng, lay, room, taken, clearance=0.6)
        if p is None:
            continue
        kind = str(rng.choice(pm.DECOY_KINDS, p=[0.15, 0.3, 0.2, 0.15, 0.1, 0.1]))
        decoys.append(pm.make_decoy(rng, kind, f"s{idx}d{k}", p[0], p[1]))
        taken.append(p)
    return room, people, decoys


def sample_view(rng, lay, people):
    for _ in range(300):
        if people and rng.random() < 0.9:
            target = pm.person_center(people[int(rng.integers(len(people)))])
            d = rng.uniform(1.0, 5.0) if rng.random() < 0.8 else rng.uniform(0.8, 1.6)
            b = rng.uniform(-math.pi, math.pi)
            x, y = target[0] - d * math.cos(b), target[1] - d * math.sin(b)
            yaw = b + rng.uniform(-0.4, 0.4)
        else:
            p = lay.sample_free(rng, 0.3)
            x, y, yaw = p[0], p[1], rng.uniform(-math.pi, math.pi)
        if lay.is_free(x, y, 0.22):
            return pose_T(x, y, CAM_H + rng.normal(0, 0.003), rng.normal(0, 0.01), rng.normal(0, 0.015), yaw)
    return None


def spawn_camera(node, render_engine, mesh_dir):
    t0 = time.time()
    while not node.info and time.time() - t0 < 3:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not node.info:                                  # one camera per Gazebo run (Sensors system inside)
        path = os.path.join(mesh_dir, "datacam.sdf")
        with open(path, "w") as f:
            f.write(datacam_sdf(render_engine))
        assert gz_tools.spawn_file(WORLD, path, CAM, z=CAM_H), "cannot spawn the camera: is datagen.launch.py running?"
    assert node.wait_clock(), "no /clock"


def calibrate(node, mesh_dir):
    """Floor offset of each lying model: lay it down 0.3 m above the floor in the common room,
    look at it from the side, take the lowest point of its depth pixels."""
    out = {}
    k = 0
    origin = np.array([-0.5, 2.0])
    for model in pm.LYING_SOURCES:
        for side in ((1,) if model in pm.LIE_ROT else (1, -1)):
            r, p = pm.lying_rotation(model, side)
            v = pm.rot_matrix(r, p, 0.0) @ np.array([0.0, 0.0, 1.0])
            yaw = -math.atan2(v[1], v[0])              # head towards +x
            name = f"calib_{k}"
            k += 1
            person = {"name": name, "model": model, "posture": "lying_floor", "pose": [0.0, 0.0, 0.3, r, p, yaw]}
            path = os.path.join(mesh_dir, f"{name}.sdf")
            with open(path, "w") as f:
                f.write(pm.person_sdf(name, person))
            assert gz_tools.spawn_file(WORLD, path, name, origin[0], origin[1], 0.0, 0.0)
            node.wait_sim(1.5)
            cam = (origin[0] + 0.9, origin[1] + 2.2)
            link = pose_T(cam[0], cam[1], 0.30, 0, 0, -math.pi / 2)
            gz_tools.set_pose(WORLD, CAM, link)
            with_ = node.frame_after(0.5)
            gz_tools.set_pose(WORLD, name, pose_T(origin[0], origin[1], -30.0))
            without = node.frame_after(0.5)
            m = changed_mask(with_[1], without[1])
            _, _, pts = backproject(with_[1], m, optical_T(link))
            zmin = float(np.percentile(pts[:, 2], 1)) if len(pts) > 50 else float("nan")
            out[f"{model}|{side}"] = round(0.3 - zmin + 0.005, 3) if np.isfinite(zmin) else 0.15
            print(model, side, "pixels", int(m.sum()), "lowest", round(zmin, 3), "-> z", out[f"{model}|{side}"], flush=True)
            cv2.imwrite(os.path.join(mesh_dir, f"{name}.jpg"), cv2.cvtColor(with_[0], cv2.COLOR_RGB2BGR))
            gz_tools.remove_model(WORLD, name)
    with open(CALIB, "w") as f:
        yaml.safe_dump(out, f)
    print("wrote", CALIB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/tb4_help_data/sim_v1"))
    ap.add_argument("--scenes", type=int, default=120)
    ap.add_argument("--views", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--debug", type=int, default=40)
    ap.add_argument("--layout", default=os.path.join(ROOT, "config", "world_layout.yaml"))
    ap.add_argument("--render-engine", default=os.environ.get(
        "TB4_OGRE_PLUGIN", os.path.expanduser("~/tb4_ws/ext/render_plugins/libignition-rendering6-ogre.dylib")))
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    mesh_root = os.path.join(out, "_meshes")
    for d in ("images/all", "labels/all", "debug", "_meshes"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    rclpy.init()
    node = Grabber()
    spawn_camera(node, a.render_engine if os.path.exists(a.render_engine) else "ogre", mesh_root)
    if a.calibrate:
        calibrate(node, mesh_root)
        return
    calib = pm.load_calib(CALIB)
    lay = Layout(a.layout)
    rng = np.random.default_rng(a.seed)
    done = [int(f[1:5]) for f in os.listdir(os.path.join(out, "labels", "all")) if f.endswith(".txt")]
    offset = max(done) + 1 if done else 0
    meta = open(os.path.join(out, "meta.jsonl"), "a")
    n_img, n_inst, n_dbg, run = 0, np.zeros(3, int), 0, int(time.time())
    for s in range(a.scenes):
        idx = offset + s
        sdir = os.path.join(mesh_root, f"scene_{idx}_{run}")
        os.makedirs(sdir, exist_ok=True)
        room, people, decoys = place_scene(rng, lay, idx, calib, sdir)
        if not people:
            continue
        with open(os.path.join(sdir, "people.sdf"), "w") as f:
            f.write(pm.group_sdf(f"people_{idx}", people))
        with open(os.path.join(sdir, "decoys.sdf"), "w") as f:
            f.write(pm.decoys_sdf(f"decoys_{idx}", decoys, sdir))
        if not gz_tools.spawn_file(WORLD, os.path.join(sdir, "people.sdf"), f"people_{idx}"):
            print("spawn failed", idx)
            continue
        if decoys:
            gz_tools.spawn_file(WORLD, os.path.join(sdir, "decoys.sdf"), f"decoys_{idx}")
        node.wait_sim(1.0)
        for v in range(a.views):
            link = sample_view(rng, lay, people)
            if link is None:
                continue
            gz_tools.set_pose(WORLD, f"people_{idx}", np.eye(4))
            gz_tools.set_pose(WORLD, CAM, link)
            got = node.frame_after(0.4)
            gz_tools.set_pose(WORLD, f"people_{idx}", pose_T(0, 0, -30.0))
            empty = node.frame_after(0.4)
            if got is None or empty is None:
                continue
            rgb, depth = got
            T = optical_T(link)
            lines, info = label_view(people, depth, empty[1], T)
            name = f"s{idx:04d}_v{v:02d}"
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(out, "images", "all", name + ".jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with open(os.path.join(out, "labels", "all", name + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            meta.write(json.dumps({"image": name, "scene": idx, "room": room, "cam": link.tolist(), "people": info,
                                   "decoys": [d["kind"] for d in decoys]}) + "\n")
            for ln in lines:
                n_inst[int(ln.split()[0])] += 1
            n_img += 1
            if n_dbg < a.debug and lines:
                vis = bgr.copy()
                for ln in lines:
                    c, cx, cy, bw, bh = ln.split()
                    cx, cy, bw, bh = float(cx) * 640, float(cy) * 480, float(bw) * 640, float(bh) * 480
                    col = [(0, 200, 0), (0, 165, 255), (0, 0, 255)][int(c)]
                    cv2.rectangle(vis, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)), col, 2)
                    cv2.putText(vis, pm.POSTURES[int(c)], (int(cx - bw / 2), max(14, int(cy - bh / 2) - 4)), 0, 0.5, col, 2)
                cv2.imwrite(os.path.join(out, "debug", name + ".jpg"), vis)
                n_dbg += 1
        gz_tools.remove_model(WORLD, f"people_{idx}")
        if decoys:
            gz_tools.remove_model(WORLD, f"decoys_{idx}")
        with open(os.path.join(sdir, "scene.json"), "w") as f:
            json.dump({"room": room, "people": people, "decoys": decoys}, f)
        print(f"scene {idx} ({room}): {len(people)} people, {len(decoys)} decoys, {n_img} images, "
              f"normal/sitting/lying = {n_inst.tolist()}", flush=True)
    meta.close()
    split_dataset(out, a.seed)


def split_dataset(out, seed=1, frac=(0.75, 0.1, 0.15)):
    names = sorted(f[:-4] for f in os.listdir(os.path.join(out, "images", "all")) if f.endswith(".jpg"))
    scenes = sorted({n.split("_")[0] for n in names})
    rng = np.random.default_rng(seed)
    rng.shuffle(scenes)
    n_tr, n_va = int(frac[0] * len(scenes)), int(frac[1] * len(scenes))
    part = {s: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, s in enumerate(scenes)}
    for sub in ("train", "val", "test"):
        for kind in ("images", "labels"):
            d = os.path.join(out, kind, sub)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
    for n in names:
        sub = part[n.split("_")[0]]
        os.link(os.path.join(out, "images", "all", n + ".jpg"), os.path.join(out, "images", sub, n + ".jpg"))
        os.link(os.path.join(out, "labels", "all", n + ".txt"), os.path.join(out, "labels", sub, n + ".txt"))
    with open(os.path.join(out, "data.yaml"), "w") as f:
        yaml.safe_dump({"path": out, "train": "images/train", "val": "images/val", "test": "images/test",
                        "names": {i: c for i, c in enumerate(pm.POSTURES)}}, f, sort_keys=False)
    print("split:", {s: sum(1 for n in names if part[n.split("_")[0]] == s) for s in ("train", "val", "test")})


if __name__ == "__main__":
    main()
