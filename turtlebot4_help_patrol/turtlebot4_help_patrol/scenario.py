#!/usr/bin/env python3
"""scenario_runner (simulation only): people and look-alike objects for a patrol, scripted
answers, ground truth.

scenarios/<name>.yaml:
    people:
      - {name: P1, posture: lying_floor, model: Casual female, x: -3.6, y: 3.0, yaw: 0.3, answer: none}
      - {name: P2, posture: sitting_floor, x: 3.4, y: -2.8, answer: raise_hand, answer_delay: 3}
      - {name: P3, posture: normal, model: Scrubs, x: 0.0, y: 0.2, walk: [[0.0, 0.2], [4.5, 0.3]]}
      - {name: P4, posture: normal, model: Standing person, x: 1.0, y: -3.0, fall_at: 60}
      - {name: P5, posture: normal, model: Casual female, x: 4.2, y: 3.6, call: true, answer: raise_hand}
    decoys:
      - {kind: blanket, x: -4.4, y: -2.0, yaw: 0.2}
    random: {seed_people: 3, ...}      # optional, see random_people()

answer = the gesture the person makes when the robot asks: raise_hand ("I am fine" / for a
caller "yes, call staff"), wave, or none. Gazebo people cannot move their arms, so the answer is
published as a scripted gesture on /sim/gesture (people_tracker applies it to the nearest track,
the logs say so). A caller (call: true) "waves" the same way until the robot comes.
fall_at [s after start]: the standing model is replaced by a lying one at the same place.
"""
import json
import math
import os
import time

import numpy as np
import rclpy
import yaml
from help_patrol_msgs.msg import HelpEvent
from rclpy.node import Node
from std_msgs.msg import String

from . import gz_tools
from . import people_models as pm

WORLD = "care_home"


def load(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def waypoints(help_yaml):
    """Patrol waypoints (x, y) of help_manager in config/help.yaml; none if not given."""
    if not help_yaml or not os.path.exists(help_yaml):
        return []
    w = load(help_yaml).get("help_manager", {}).get("ros__parameters", {}).get("waypoints", [])
    return list(zip(w[0::2], w[1::2]))


def random_people(spec, layout, seed, calib, keep_clear=()):
    """Random scenario for experiments: n_help people on the floor (lying / sitting), n_normal
    upright or seated people, n_decoys look-alike objects, each in a random room. Beds and wheelchairs
    stay 0.3 m off the points in `keep_clear` (the patrol waypoints: the robot turns on the spot there)."""
    rng = np.random.default_rng(seed)
    out, decoys, taken = [], [], []

    corridor = layout.rooms.get("corridor")

    def off_corridor(px, py, gap=0.6):
        if corridor is None:
            return True
        dx = max(corridor[0] - px, 0.0, px - corridor[2])
        dy = max(corridor[1] - py, 0.0, py - corridor[3])
        return math.hypot(dx, dy) >= gap

    def spot(clear, door_gap=0.0):
        """Free point in a random room; inside a room (not the corridor) at least `door_gap` from the
        corridor, so that doorways stay passable (TN3 v8r: a bag 0.6 m inside the office door closed it)."""
        for _ in range(400):
            room = str(rng.choice([r for r in layout.rooms]))
            x0, y0, x1, y1 = layout.rooms[room]
            x, y = rng.uniform(x0 + 0.4, x1 - 0.4), rng.uniform(y0 + 0.4, y1 - 0.4)
            if layout.is_free(x, y, clear) and all(math.hypot(x - a, y - b) > 1.5 for a, b in taken) \
                    and math.hypot(x - layout.spawn[0], y - layout.spawn[1]) > 1.5 \
                    and (door_gap <= 0 or layout.room_of(x, y) == "corridor" or off_corridor(x, y, door_gap)):
                return x, y
        return None

    k = 0
    for i in range(int(spec.get("n_help", 2))):
        posture = "lying_floor" if i % 3 != 2 else "sitting_floor"
        person = None
        for _ in range(50):
            p = spot(0.5)
            if p is None:
                continue
            person = pm.make_person(rng, posture, f"H{i + 1}", p[0], p[1], calib=calib)
            seg = pm.body_segment(person)
            if posture == "sitting_floor" or all(layout.is_free(*(seg[0] + t * (seg[1] - seg[0])), 0.4)
                                                 for t in np.linspace(0, 1, 7)):
                break
        if person is None:
            continue
        person["answer"] = str(rng.choice(["raise_hand", "none"]))
        person["answer_delay"] = float(rng.uniform(1.5, 4.0))
        out.append(person)
        taken.append(tuple(pm.person_center(person)))
        k += 1
    def inside_room(person, x, y, clear=0.15):
        """A bed or wheelchair stays on free floor inside one room (not through a wall or a door: TN3
        v8n-v8p, a trolley bed through the office wall; the robot drove under its end in the corridor,
        where the LiDAR sees only the legs, and got wedged) and 0.6 m off the corridor, so that doors
        and the corridor stay passable. Other people: no extra check."""
        if person["model"] not in pm.FOOTPRINT:
            return True
        box = layout.rooms.get(layout.room_of(x, y))
        return box is not None and box is not corridor and all(
            box[0] + clear <= px <= box[2] - clear and box[1] + clear <= py <= box[3] - clear
            and layout.is_free(px, py, clear) and off_corridor(px, py)
            and all(math.hypot(px - wx, py - wy) >= 0.3 for wx, wy in keep_clear) for px, py in pm.footprint_points(person))

    for i in range(int(spec.get("n_normal", 3))):
        person, model = None, None
        for k in range(400):
            p = spot(0.5, 0.9)
            if p is None:
                continue
            cand = pm.make_person(rng, "normal", f"N{i + 1}", p[0], p[1], model=model, calib=calib)
            # keep a bed for 200 tries (only its place and heading are drawn again), then any model
            model = cand["model"] if k < 200 else None
            if model in pm.FOOTPRINT:               # beds and wheelchairs stand square to the walls
                cand["pose"][5] = round(cand["pose"][5] / (math.pi / 2)) * (math.pi / 2)
            if inside_room(cand, p[0], p[1]):
                person = cand
                break
        if person is None:
            continue
        out.append(person)
        taken.append(p)
    for i in range(int(spec.get("n_decoys", 3))):
        p = spot(0.6, 0.9)
        if p is None:
            continue
        kind = str(rng.choice(["blanket", "coat", "bag", "suitcase", "pillow", "box"]))
        decoys.append(pm.make_decoy(rng, kind, f"D{i + 1}", p[0], p[1]))
        taken.append(p)
    return out, decoys


class ScenarioRunner(Node):
    def __init__(self):
        super().__init__("scenario_runner")
        P = self.declare_parameter
        path = P("scenario", "").value
        self.seed = int(P("seed", 0).value)
        root = os.path.expanduser(P("log_dir", "~/tb4_help_logs").value)
        run = P("run_name", "").value or time.strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(root, run)
        self.mesh_dir = os.path.join(self.run_dir, "scenario_meshes")
        os.makedirs(self.mesh_dir, exist_ok=True)
        from .layout import Layout
        layout = Layout(P("layout", "").value)
        calib = pm.load_calib(P("calib", "").value)
        spec = load(path)
        rng = np.random.default_rng(self.seed)
        self.people = []
        for d in spec.get("people", []):
            person = pm.make_person(rng, "normal" if d.get("fall_at") is not None else d["posture"], d["name"],
                                    d["x"], d["y"], d.get("yaw"), d.get("model"), calib, d.get("side"))
            person.update({k: d[k] for k in ("answer", "answer_delay", "walk", "fall_at", "call", "fall_model", "side")
                           if k in d})
            if d.get("fall_at") is not None:
                person["fall_posture"] = d.get("posture", "lying_floor")
            self.people.append(person)
        decoys = [pm.make_decoy(rng, d["kind"], f"D{i + 1}", d["x"], d["y"], d.get("yaw"))
                  for i, d in enumerate(spec.get("decoys", []))]
        if spec.get("random"):
            extra_p, extra_d = random_people(spec["random"], layout, self.seed, calib, waypoints(P("help_config", "").value))
            self.people += extra_p
            decoys += extra_d
        self.calib, self.rng = calib, rng
        self.t0 = None
        self.answered = {}
        self.handled_calls = set()
        self.gt = {"scenario": os.path.basename(path), "seed": self.seed, "people": [], "decoys": decoys,
                   "events": []}
        for p in self.people:
            self.spawn(p)
            self.gt["people"].append({"name": p["name"], "model": p["model"], "posture": p["posture"],
                                      "center": [round(float(v), 3) for v in pm.person_center(p)],
                                      "answer": p.get("answer", "none"), "call": bool(p.get("call")),
                                      "fall_at": p.get("fall_at"), "walk": p.get("walk"),
                                      "help_since": 0.0 if p["posture"] in pm.HELP_POSTURES else None})
        if decoys:
            path_d = os.path.join(self.mesh_dir, "decoys.sdf")
            with open(path_d, "w") as f:
                f.write(pm.decoys_sdf("scenario_decoys", decoys, self.mesh_dir))
            gz_tools.spawn_file(WORLD, path_d, "scenario_decoys")
        self.save_gt()
        self.pub_g = self.create_publisher(String, "/sim/gesture", 10)
        self.create_subscription(HelpEvent, "/help/events", self.on_event, 10)
        self.create_timer(0.2, self.tick)
        self.get_logger().info(f"scenario {self.gt['scenario']}: {len(self.people)} people, {len(decoys)} decoys")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spawn(self, p, suffix=""):
        """One model per person, its frame at the person's (x, y, yaw) so set_pose can walk it."""
        name = f"person_{p['name']}{suffix}"
        path = os.path.join(self.mesh_dir, f"{name}.sdf")
        x, y, z, r, pitch, yaw = p["pose"]
        with open(path, "w") as f:
            f.write(pm.person_sdf(name, dict(p, name=name, pose=[0.0, 0.0, z, r, pitch, 0.0])))
        p["entity"] = name
        return gz_tools.spawn_file(WORLD, path, name, x, y, 0.0, yaw)

    def save_gt(self):
        tmp = os.path.join(self.run_dir, "ground_truth.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.gt, f, indent=1)
        os.replace(tmp, os.path.join(self.run_dir, "ground_truth.json"))

    def gt_of(self, p):
        return next(g for g in self.gt["people"] if g["name"] == p["name"])

    def tick(self):
        t = self.now()
        if t <= 0:
            return
        if self.t0 is None:
            self.t0 = t
            self.gt["t0"] = t
            self.save_gt()
        for p in self.people:
            if p.get("walk") and p["posture"] == "normal":
                a, b = np.array(p["walk"][0], float), np.array(p["walk"][1], float)
                L = float(np.linalg.norm(b - a))
                s = (0.4 * (t - self.t0)) % (2 * L)           # 0.4 m/s back and forth
                u = s / L if s <= L else 2 - s / L
                pos = a + u * (b - a)
                yaw = math.atan2(*(b - a)[::-1]) + (0 if s <= L else math.pi)
                T = np.eye(4)
                T[:3, :3] = pm.rot_matrix(0, 0, yaw)
                T[:3, 3] = (pos[0], pos[1], 0.0)
                gz_tools.set_pose(WORLD, p["entity"], T)
                p["pose"][:2] = [float(pos[0]), float(pos[1])]
            if p.get("fall_at") is not None and not p.get("fallen") and t - self.t0 >= float(p["fall_at"]):
                old = p["entity"]
                lying = pm.make_person(self.rng, p.get("fall_posture", "lying_floor"), p["name"], p["pose"][0],
                                       p["pose"][1], p["pose"][5], p.get("fall_model", p["model"])
                                       if p.get("fall_posture", "lying_floor") == "lying_floor" else None, self.calib,
                                       p.get("side"))
                p.update({k: lying[k] for k in ("model", "posture", "pose", "side")})
                p["fallen"] = True
                self.spawn(p, "_fallen")
                gz_tools.remove_model(WORLD, old)
                g = self.gt_of(p)
                g.update({"posture": p["posture"], "help_since": round(t - self.t0, 2),
                          "center": [round(float(v), 3) for v in pm.person_center(p)]})
                self.gt["events"].append({"t": round(t - self.t0, 2), "person": p["name"], "event": "fall"})
                self.save_gt()
                self.get_logger().info(f"{p['name']} fell at t = {t - self.t0:.1f} s")
            if p.get("call") and p["name"] not in self.handled_calls:
                c = pm.person_center(p)
                self.pub_g.publish(String(data=json.dumps({"x": float(c[0]), "y": float(c[1]), "gesture": "wave",
                                                           "duration": 0.6})))
        for name, (t_ans, gesture, c) in list(self.answered.items()):
            if t >= t_ans:
                self.pub_g.publish(String(data=json.dumps({"x": float(c[0]), "y": float(c[1]), "gesture": gesture,
                                                           "duration": 0.6})))
                if t > t_ans + 3.0:
                    del self.answered[name]

    def on_event(self, ev):
        pos = (ev.position.x, ev.position.y)
        cand = self.people
        if ev.kind == "call":
            # a call event belongs to a person who is calling (the robot came because of a wave)
            cand = [p for p in self.people if p.get("call") and p["name"] not in self.handled_calls] or self.people
        best = min(cand, key=lambda p: math.dist(pm.person_center(p), pos))
        if math.dist(pm.person_center(best), pos) > 1.6:
            return
        if ev.state == "asking":
            self.handled_calls.add(best["name"])
            ans = best.get("answer", "none")
            if ans != "none":
                self.answered[best["name"]] = (self.now() + float(best.get("answer_delay", 2.5)), ans,
                                               pm.person_center(best))
            self.gt["events"].append({"t": round(self.now() - (self.t0 or 0), 2), "person": best["name"],
                                      "event": f"asked, scripted answer: {ans}"})
            self.save_gt()


def main():
    rclpy.init()
    node = ScenarioRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
