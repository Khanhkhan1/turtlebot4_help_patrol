#!/usr/bin/env python3
"""help_manager: patrol + interaction with people who may need help.

    PATROL --(person lying / sitting on the floor, still for a while, or someone waving)-->
    APPROACH (stop ~1.3 m from a person on the floor, ~2.8 m from a standing one, facing them)
    --> VERIFY from close by (still on the floor? nobody there: "unconfirmed", no alarm)
    --> ASK (light, beep, spoken question: feedback node) --> wait for a gesture
          raise_hand            -> OK: thanks, leave, do not ask this person again for a while
          wave / no answer      -> ALERT: red light + siren, photo + position logged, wait for
                                   staff to acknowledge (service ~/acknowledge) or a timeout
    a standing person who waves: "do you need help? raise a hand" -> raise_hand: ALERT, else OK

mode "patrol" (simulation, map + Nav2): room waypoints, a slow 360 deg look at each. When a Nav2
goal fails with the robot pressed against an obstacle (door frame, a bag in the corridor), or the
robot has not moved for stall_time, Nav2's own spin / backup refuse to move and the Create 3 limits
reversing: the robot then turns towards the most open LiDAR direction, creeps forward (never
backwards), lets AMCL settle again (pushing makes the wheels slip) and tries again. A failed
approach tries another viewpoint; the position of a person is refined while verifying close by.
mode "demo" (real robot, simple): no map; the robot stays (or turns slowly), drives straight to
the person with /cmd_vel and stops early if the LiDAR sees anything within 0.45 m ahead.
Every event goes to <log_dir>/<run>/events.jsonl (+ snapshots); the report is written at the end
of the patrol (demo mode: after each event).
"""
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist
from help_patrol_msgs.msg import HelpEvent, PersonArray
from help_patrol_msgs.srv import Acknowledge
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener

from . import report_generator

HELP = {"lying_floor": "fallen", "sitting_floor": "sitting_floor"}
PRIORITY = {"fallen": 0, "sitting_floor": 1, "call": 2}


def scan_ranges(ranges, range_min, range_max):
    """LaserScan ranges for clearance checks: +inf / NaN / 0 (no return, invalid) count as far away,
    -inf (too close, REP 117) as 0; returns below 0.12 m are the robot's own frame and are ignored."""
    r = np.asarray(ranges, np.float32).copy()
    too_close = np.isneginf(r)
    bad = ~np.isfinite(r) | (r <= max(range_min, 0.12))
    r[bad] = range_max
    r[too_close] = 0.0
    return r


def free_heading(ranges, angle_min, angle_inc, range_min, range_max, sector=0.45, step_deg=10):
    """Most open direction of a scan: (heading in the robot frame [rad], clearance [m]), clearance
    being the smallest range within +-sector of the heading. Small turns win near-ties (0.1 m less
    clearance per 180 deg of turn)."""
    r = scan_ranges(ranges, range_min, range_max)
    a = (angle_min + np.arange(len(r)) * angle_inc + math.pi) % (2 * math.pi) - math.pi
    best = None
    for h in np.radians(np.arange(-180, 180, step_deg)):
        sel = np.abs((a - h + math.pi) % (2 * math.pi) - math.pi) <= sector
        c = float(r[sel].min()) if sel.any() else 0.0
        score = c - 0.1 * abs(h) / math.pi
        if best is None or score > best[0]:
            best = (score, float(h), c)
    return best[1], best[2]


class HelpManager(BasicNavigator):
    def __init__(self):
        super().__init__("help_manager")
        P = self.declare_parameter
        self.mode = P("mode", "patrol").value
        self.frame = P("global_frame", "map").value
        wp = list(P("waypoints", [0.0, 0.0]).value)
        self.waypoints = list(zip(wp[::2], wp[1::2]))
        self.rounds = int(P("rounds", 1).value)
        self.scan = P("scan_at_waypoints", True).value
        self.d_floor = P("approach_floor", 1.9).value
        self.d_upright = P("approach_upright", 2.8).value
        self.ask_timeout = P("ask_timeout", 10.0).value
        self.alert_wait = P("alert_wait", 20.0).value
        self.cooldown = P("cooldown", 300.0).value
        self.min_conf = P("min_conf", 0.55).value
        self.min_immobile = P("min_immobile", 2.0).value
        self.verify_time = P("verify_time", 2.5).value
        self.side_look_boxes = P("side_look_boxes", 15).value    # verify loops with a floor box, no keypoints
        # gestures reported in the first second of a question are ignored: the tracker resets its
        # gestures on the "asking" state message, but a tracked_people message sent just before that
        # can still carry a gesture from the verify phase. A real answer needs a 1.2 s hold anyway.
        self.answer_gate = P("answer_gate", 1.0).value
        # closer than this the low camera (0.19 m) sees only legs up to ~0.4 m: no posture to judge
        self.min_det_dist = P("min_det_dist", 0.5).value
        # ... and beyond this the box bottom is too close to the horizon: +-3 px is +-1 m at 6 m. Such a far
        # sighting becomes an event only once the robot is closer (it visits every room anyway)
        self.max_det_dist = P("max_det_dist", 4.5).value
        # unsticking: a failed goal, moved less than unstick_moved, an obstacle within unstick_near
        self.unstick_near = P("unstick_near", 0.4).value
        self.unstick_moved = P("unstick_moved", 0.3).value
        self.unstick_drive = P("unstick_drive", 0.35).value
        # ... or the pose is this close to a wall of the map: the local costmap holds the static map, so a
        # few cm of AMCL error put the footprint "in" a wall and Nav2 refuses to move, LiDAR clear or not
        self.unstick_map_clear = P("unstick_map_clear", 0.25).value
        # ... or the robot moved less than 0.15 m in stall_time while far from the goal (Nav2 retrying its
        # recoveries for minutes in front of a door frame, wheels against something the LiDAR misses)
        self.stall_time = P("stall_time", 25.0).value
        self.demo_turn = P("demo_turn_speed", 0.0).value
        self.map_yaml = P("map_yaml", "").value
        root = os.path.expanduser(P("log_dir", "~/tb4_help_logs").value)
        run = P("run_name", "").value or time.strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(root, run)
        os.makedirs(os.path.join(self.run_dir, "snapshots"), exist_ok=True)
        self.clear_map = None
        if self.map_yaml:
            from .layout_map import load_clearance
            self.clear_map = load_clearance(self.map_yaml)

        self.people = []
        self.debug_img = None
        self.scan_msg = None
        self.ack = False
        self.handled = []                  # (x, y, t): people asked (on the floor, or calling)
        self.cleared = []                  # (x, y, t): detections dismissed, unconfirmed or not reached
        # spots where nobody was seen from close by: an object taken for a person (a suitcase). Objects do not
        # move, so the spot is not visited again in this run (small radius: a person could still fall nearby)
        self.objects = []                  # (x, y)
        self.events = []
        self.path = []
        self.next_event_id = 1
        self.last_nav = None               # result / distance moved / goal distance of the last goal
        self._laser_yaw = None             # LiDAR frame yaw in base_link (TurtleBot 4: +90 deg)
        self.unstick_count = 0
        self.state = "idle"
        self.tf = Buffer(cache_time=Duration(seconds=10.0))
        # TF in a helper node spun by its own thread: transforms keep arriving while this node is
        # busy (YOLO, Nav2 waits). Spinning this node from two executors breaks its action clients.
        self.tf_node = rclpy.create_node(self.get_name() + "_tf", parameter_overrides=[
            Parameter("use_sim_time", value=self.get_parameter("use_sim_time").value)])
        self.tf_listener = TransformListener(self.tf, self.tf_node, spin_thread=True)
        self.create_subscription(PersonArray, "/people", lambda m: setattr(self, "people", m.people), 5)
        self.create_subscription(Image, "/people/debug_image", lambda m: setattr(self, "debug_img", m), 2)
        self.create_subscription(LaserScan, "/scan", lambda m: setattr(self, "scan_msg", m), qos_profile_sensor_data)
        # Nav2's global costmap: the static map plus what the LiDAR has seen (people, a suitcase in the corridor)
        self.costmap = None
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: setattr(self, "costmap", m), 1)
        self.pub_ev = self.create_publisher(HelpEvent, "/help/events", 10)
        self.pub_state = self.create_publisher(String, "/help/state", 10)
        self.pub_target = self.create_publisher(Point, "/help/active_target", 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_initial = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
        self.nomotion = self.create_client(Empty, "request_nomotion_update")
        self.create_service(Acknowledge, "~/acknowledge", self.srv_ack)
        self.create_timer(0.5, self.record_path)
        self.t_start = None

    # ------------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, s):
        t_end = self.now() + s
        while rclpy.ok() and self.now() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def robot_pose(self):
        try:
            tf = self.tf.lookup_transform(self.frame, "base_link", Time(), timeout=Duration(seconds=0.3))
        except Exception:
            return None
        q = tf.transform.rotation
        return (tf.transform.translation.x, tf.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def record_path(self):
        p = self.robot_pose()
        if p and (not self.path or math.hypot(p[0] - self.path[-1][0], p[1] - self.path[-1][1]) > 0.05):
            self.path.append((round(p[0], 3), round(p[1], 3)))

    def set_state(self, s):
        self.state = s
        self.pub_state.publish(String(data=s))

    def srv_ack(self, req, res):
        self.ack = True
        res.success, res.message = True, "acknowledged"
        return res

    def snapshot(self, ev_id, tag):
        m = self.debug_img
        if m is None:
            return ""
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        name = f"snapshots/event{ev_id}_{tag}.jpg"
        cv2.imwrite(os.path.join(self.run_dir, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return name

    def emit(self, ev, state, note=""):
        ev["state"] = state
        t = self.now()
        rp = self.robot_pose()
        rec = {"t": round(t, 2), "t_rel": round(t - (self.t_start or t), 2), "id": ev["id"], "kind": ev["kind"],
               "person_id": ev["person_id"], "state": state, "x": round(ev["x"], 3), "y": round(ev["y"], 3),
               "robot": [round(v, 3) for v in rp] if rp else None, "note": note}
        if state in ("detected", "asking", "alert"):
            rec["snapshot"] = self.snapshot(ev["id"], state)
            if rec["snapshot"]:
                ev.setdefault("snapshots", []).append(rec["snapshot"])
        ev.setdefault("history", []).append(rec)
        with open(os.path.join(self.run_dir, "events.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        msg = HelpEvent()
        msg.id, msg.person_id, msg.kind, msg.state = ev["id"], int(ev["person_id"]), ev["kind"], state
        msg.position = Point(x=float(ev["x"]), y=float(ev["y"]), z=0.0)
        msg.stamp = self.get_clock().now().to_msg()
        msg.snapshot_path = os.path.join(self.run_dir, rec.get("snapshot", "")) if rec.get("snapshot") else ""
        msg.note = note
        self.pub_ev.publish(msg)
        self.get_logger().info(f"event #{ev['id']} {ev['kind']} person #{ev['person_id']} -> {state} {note}")

    # ------------------------------------------------------------------ people
    def in_cooldown(self, x, y, radius=1.2):
        """Someone handled near here recently (a body on the floor is 1.75 m long and is seen at
        a different end from different places: larger radius for people on the floor)."""
        t = self.now()
        return any(math.hypot(x - hx, y - hy) < radius and t - ht < self.cooldown for hx, hy, ht in self.handled)

    def in_cleared(self, x, y, radius=1.2):
        """A detection near here was found wrong from close by (or could not be reached) recently. Smaller
        radius than for a person asked: its logged position can be 1 m off (legs right in front of the
        camera), and a 2 m circle around it hid a person on the floor behind a doorway (TN3 v8q)."""
        t = self.now()
        return any(math.hypot(x - hx, y - hy) < radius and t - ht < self.cooldown for hx, hy, ht in self.cleared)

    def sighted(self, x, y, rp, side=0.25):
        """The camera sees the person, so they are in front of the first wall on the line of sight. A far
        box bottom near the horizon can put them metres behind it, even outside the building. The bearing
        is a few degrees off too: a line that only grazes a door jamb (free when moved `side` metres
        sideways at the person) is a person seen through the doorway, left as it is."""
        if self.clear_map is None or rp is None:
            return x, y
        L = max(math.hypot(x - rp[0], y - rp[1]), 1e-6)
        nx, ny = -(y - rp[1]) / L, (x - rp[0]) / L
        ds = [self.clear_map.first_blocked(rp[0], rp[1], x + o * nx, y + o * ny) for o in (0.0, side, -side)]
        if any(v is None for v in ds):
            return x, y
        d = ds[0]
        k = max(0.0, d - 0.35) / max(math.hypot(x - rp[0], y - rp[1]), 1e-6)
        return rp[0] + k * (x - rp[0]), rp[1] + k * (y - rp[1])

    def candidate(self):
        best = None
        rp = self.robot_pose()
        # right next to someone just handled (within a body length of the middle), the camera sees parts of
        # that body (a raised foot, a hand) as separate boxes, box bottom near the horizon: far, wrong positions
        if rp is not None and self.in_cooldown(rp[0], rp[1], 1.6):
            return None
        for p in self.people:
            kind = None
            if p.posture in HELP and p.posture_conf >= self.min_conf and (p.immobile_s >= self.min_immobile
                                                                          or p.gesture == "wave"):
                kind = HELP[p.posture]
            elif p.gesture == "wave" and p.posture == "normal":
                kind = "call"
            if kind is None:
                continue
            x, y = self.sighted(p.position.x, p.position.y, rp)
            r = 2.0 if kind != "call" else 1.2
            if self.in_cooldown(x, y, r) or self.in_cooldown(p.position.x, p.position.y, r):
                continue
            if self.in_cleared(x, y) or self.in_cleared(p.position.x, p.position.y):
                continue
            if kind != "call" and any(math.hypot(x - ox, y - oy) < 1.0 for ox, oy in self.objects):
                continue
            if kind != "call" and (0.0 < p.distance < self.min_det_dist or p.distance > self.max_det_dist):
                continue
            # a position outside the map or deep in an obstacle is a wrong distance (box near the horizon)
            if self.clear_map is not None and self.clear_map.cell(x, y) is None:
                continue
            if self.clear_map is not None and not self.clear_map.near_free(x, y, 0.3):
                continue
            d = math.hypot(x - rp[0], y - rp[1]) if rp else 0.0
            key = (PRIORITY[kind], d)
            if best is None or key < best[0]:
                best = (key, kind, p, (x, y))
        return None if best is None else best[1:]

    def find_person(self, ev, radius=1.3):
        best = None
        for p in self.people:
            d = math.hypot(p.position.x - ev["x"], p.position.y - ev["y"])
            if p.id == ev["person_id"] and d < 3.0:      # same track (the event may be clipped to the line of sight)
                return p
            if d < radius and (best is None or d < best[0]):
                best = (d, p)
        return best[1] if best else None

    # ------------------------------------------------------------------ motion
    def pose_msg(self, x, y, yaw):
        p = PoseStamped()
        p.header.frame_id = self.frame
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def cost_at(self, x, y):
        """Global costmap value at (x, y): 0 free ... 99 robot touches an obstacle, 100 obstacle (-1 unknown)."""
        m = self.costmap
        if m is None:
            return 0
        i = math.floor((x - m.info.origin.position.x) / m.info.resolution)
        j = math.floor((y - m.info.origin.position.y) / m.info.resolution)
        if 0 <= i < m.info.width and 0 <= j < m.info.height:
            return int(m.data[j * m.info.width + i])
        return 0

    def viewpoint(self, px, py, dist, avoid=(), min_turn=0.0):
        """Free pose `dist` from the person, on the robot's side first, with a clear line of sight;
        not within 0.6 m of the poses in `avoid` (viewpoints that could not be reached), nor near what the
        LiDAR has seen that the map does not have (costmap < 50: about 0.35 m from it). min_turn (rad):
        only poses at least this far around the person from the robot's side (a view from elsewhere)."""
        rp = self.robot_pose()
        if self.clear_map is not None and self.clear_map.clearance(px, py) < 0.05:
            # the estimate is inside an obstacle (far detection, wrong distance): nearest free point
            best = None
            for r in np.arange(0.1, 1.0, 0.1):
                for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                    x, y = px + r * math.cos(a), py + r * math.sin(a)
                    if self.clear_map.clearance(x, y) >= 0.15:
                        best = (x, y)
                        break
                if best:
                    break
            if best:
                px, py = best
        base = math.atan2(rp[1] - py, rp[0] - px) if rp else 0.0
        # first pass: poses the robot can drive to in a straight line (seen from where it is); a pose
        # behind a wall, looking through a doorway, means a detour through narrow doors
        for direct in ((True, False) if rp is not None and self.clear_map is not None else (False,)):
            for da in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                if math.radians(abs(da)) < min_turn:
                    continue
                for d in (dist, dist + 0.3, dist - 0.3, dist + 0.6):
                    a = base + math.radians(da)
                    x, y = px + d * math.cos(a), py + d * math.sin(a)
                    if any(math.hypot(x - ax, y - ay) < 0.6 for ax, ay in avoid):
                        continue
                    if self.cost_at(x, y) >= 50:
                        continue
                    if self.clear_map is None or (self.clear_map.clearance(x, y) >= 0.28 and
                                                  self.clear_map.line_free(x, y, px, py)):
                        if direct and not self.clear_map.line_free(rp[0], rp[1], x, y, stop_short=0.0):
                            continue
                        return x, y, math.atan2(py - y, px - x)
        return None

    def off_people(self, x, y, keep=2.0):
        """A patrol waypoint on (or next to) a person handled recently: instead, the free point within 3 m of
        it that is nearest the robot and at least `keep` from them. Driving onto a body pushes the robot
        against it and blinds the camera; a point on the far side makes it squeeze past the body twice (a
        person lying inside a doorway). The robot has just looked at that spot while handling the person.
        `keep` is a body length plus the usual error of a logged position (up to ~0.75 m)."""
        near = [(hx, hy) for hx, hy, ht in self.handled if self.now() - ht < self.cooldown]
        if not any(math.hypot(x - hx, y - hy) < keep for hx, hy in near):
            return x, y
        rp = self.robot_pose()
        best = None
        for r in np.arange(0.3, 3.01, 0.15):
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                qx, qy = x + r * math.cos(a), y + r * math.sin(a)
                if all(math.hypot(qx - hx, qy - hy) >= keep for hx, hy in near) and \
                        (self.clear_map is None or self.clear_map.clearance(qx, qy) >= 0.35):
                    d = math.hypot(qx - rp[0], qy - rp[1]) if rp is not None else r
                    if best is None or d < best[0]:
                        best = (d, qx, qy)
        if best is None:
            return x, y
        self.get_logger().info(f"waypoint ({x:.1f}, {y:.1f}) is next to a person handled: going to "
                               f"({best[1]:.2f}, {best[2]:.2f}) instead")
        return best[1], best[2]

    def nav_to(self, x, y, yaw, interrupt=None, timeout=120.0):
        """Nav2 goal. interrupt(): returns True to cancel (a person to help was found)."""
        start = self.robot_pose()
        r = self._nav_to(x, y, yaw, interrupt, timeout)
        end = self.robot_pose()
        self.last_nav = {"result": r,
                         "moved": math.hypot(end[0] - start[0], end[1] - start[1]) if start and end else 0.0,
                         "goal_dist": math.hypot(x - start[0], y - start[1]) if start else 0.0}
        return r

    def cancelTask(self):
        """Cancel and wait until the navigator has really ended the goal. It answers the cancel request
        at once but stops the goal a little later, and a goal sent in between is dropped with it
        (nav2 SimpleActionServer terminate_all): the next approach then "failed" instantly."""
        super().cancelTask()
        t0 = time.monotonic()
        while self.result_future and not self.result_future.done() and time.monotonic() - t0 < 3.0:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _nav_to(self, x, y, yaw, interrupt, timeout):
        for attempt in range(3):
            if not self.goToPose(self.pose_msg(x, y, yaw)):
                self.spin_for(0.5)
                continue
            t0 = self.now()
            r = self._wait_nav(x, y, interrupt, timeout)
            if r == "failed" and self.now() - t0 < 1.0 and attempt < 2:
                self.get_logger().info("goal ended at once, sending it again")
                self.spin_for(0.5)
                continue
            return r
        return "failed"

    def _wait_nav(self, x, y, interrupt, timeout):
        t0 = self.now()
        hist = []                                    # (t, x, y) about once a second
        while not self.isTaskComplete():
            rclpy.spin_once(self, timeout_sec=0.05)
            if interrupt and interrupt():
                self.cancelTask()
                return "interrupted"
            t = self.now()
            if t - t0 > timeout:
                self.cancelTask()
                return "timeout"
            if hist and t - hist[-1][0] < 1.0:
                continue
            rp = self.robot_pose()
            if rp is None:
                continue
            hist.append((t, rp[0], rp[1]))
            old = [h for h in hist if t - h[0] >= self.stall_time]
            if old and math.hypot(x - rp[0], y - rp[1]) > 0.5:
                h = old[-1]
                if all(math.hypot(q[1] - h[1], q[2] - h[2]) < 0.15 for q in hist if q[0] >= h[0]):
                    self.cancelTask()
                    return "stalled"
        return "ok" if self.getResult() == TaskResult.SUCCEEDED else "failed"

    def unstick_if_stuck(self):
        """After a failed goal: if the robot hardly moved and an obstacle is within unstick_near (or the
        map puts it against a wall, or it stalled), turn on the spot towards the most open direction
        of the LiDAR scan, creep forward unstick_drive (never backwards: no rear cliff sensors), let
        AMCL settle and clear the costmaps. Returns True if it moved."""
        ln, s = self.last_nav, self.scan_msg
        if self.mode != "patrol" or s is None or ln is None or ln["result"] not in ("failed", "timeout", "stalled"):
            return False
        stalled = ln["result"] == "stalled"
        if (ln["moved"] > self.unstick_moved and not stalled) or ln["goal_dist"] < 0.5:
            return False
        near = float(scan_ranges(s.ranges, s.range_min, s.range_max).min())
        rp0 = self.robot_pose()
        if rp0 is None:
            return False
        wall = self.clear_map.clearance(rp0[0], rp0[1]) if self.clear_map is not None else float("inf")
        if near > self.unstick_near and wall > self.unstick_map_clear and not stalled:
            self.get_logger().info(f"goal {ln['result']}, not unsticking: LiDAR {near:.2f} m, map wall {wall:.2f} m, "
                                   f"moved {ln['moved']:.2f} m")
            return False
        heading, clear = free_heading(s.ranges, s.angle_min + self.laser_yaw(s), s.angle_increment,
                                      s.range_min, s.range_max)        # heading in the robot frame
        target = rp0[2] + heading
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < 10.0:      # turn on the spot
            rclpy.spin_once(self, timeout_sec=0.05)
            rp = self.robot_pose()
            if rp is None:
                continue
            err = (target - rp[2] + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.12:
                break
            cmd = Twist()
            cmd.angular.z = float(math.copysign(min(max(1.5 * abs(err), 0.25), 0.6), err))
            self.pub_cmd.publish(cmd)
        self.pub_cmd.publish(Twist())
        start, t0 = self.robot_pose() or rp0, self.now()
        driven = 0.0
        while rclpy.ok() and self.now() - t0 < 8.0:       # creep forward
            rclpy.spin_once(self, timeout_sec=0.05)
            rp = self.robot_pose()
            if rp is None:
                continue
            driven = math.hypot(rp[0] - start[0], rp[1] - start[1])
            if driven >= self.unstick_drive or not self.front_clear(0.25, 0.35):
                break
            cmd = Twist()
            cmd.linear.x = 0.08
            self.pub_cmd.publish(cmd)
        self.pub_cmd.publish(Twist())
        self.unstick_count += 1
        self.get_logger().info(f"unstuck #{self.unstick_count} at ({rp0[0]:.2f}, {rp0[1]:.2f}) after goal {ln['result']}: "
                               f"LiDAR {near:.2f} m, map wall {wall:.2f} m, turned {math.degrees(heading):.0f} deg "
                               f"towards {clear:.1f} m free, drove {driven:.2f} m")
        self.relocalize()
        try:
            self.clearAllCostmaps()
        except Exception:                            # noqa: BLE001
            pass
        return True

    def relocalize(self, sigma_xy=0.3, sigma_yaw=0.25, updates=8):
        """Spread AMCL's particles around its estimate and let the laser pull them back while standing
        still (nomotion updates). Pushing against an obstacle makes the wheels slip: odometry drifts,
        the tight particle cloud (low motion noise) follows it, and walls seen from the wrong pose are
        marked in the costmap."""
        rp0 = rp = self.robot_pose()
        if rp is None:
            return
        m = self.scan_match(rp)
        if m is not None:
            rp, sigma_xy, sigma_yaw = m, 0.15, 0.1
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose = self.pose_msg(*rp).pose
        cov = [0.0] * 36
        cov[0] = cov[7] = sigma_xy ** 2
        cov[35] = sigma_yaw ** 2
        msg.pose.covariance = cov
        self.pub_initial.publish(msg)
        self.spin_for(0.5)
        if not self.nomotion.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn("AMCL request_nomotion_update not available")
            return
        for _ in range(updates):
            self.nomotion.call_async(Empty.Request())
            self.spin_for(0.4)
        rp1 = self.robot_pose() or rp
        self.get_logger().info(f"relocalized: estimate moved {math.hypot(rp1[0] - rp0[0], rp1[1] - rp0[1]):.2f} m, "
                               f"{math.degrees((rp1[2] - rp0[2] + math.pi) % (2 * math.pi) - math.pi):.0f} deg")

    def scan_match(self, rp, gain=0.08):
        """Pose found by fitting the last scan to the map over all headings (within 0.6 m), when it fits
        clearly better than the estimate and no other heading fits about as well; else None. Turning while pressed against an obstacle makes the
        wheels slip: odometry, and AMCL with it, can be off by 100 deg, too far for AMCL to recover."""
        s = getattr(self, "scan_msg", None)
        if s is None or self.clear_map is None:
            return None
        ly = self.laser_yaw(s)
        r = np.asarray(s.ranges, float)
        a = s.angle_min + np.arange(len(r)) * s.angle_increment
        m = self.clear_map.match_scan(r[::2], a[::2], rp[0], rp[1], rp[2] + ly)
        if m is None or m[3] < max(0.3, m[4] + gain, 1.25 * m[4]):
            return None
        if m[5] < 0.05:                      # another heading fits about as well: clutter, not walls
            self.get_logger().info(f"scan match: ambiguous (fit {m[4]:.2f} -> {m[3]:.2f}, margin {m[5]:.2f}), "
                                   "estimate kept")
            return None
        yaw = math.atan2(math.sin(m[2] - ly), math.cos(m[2] - ly))
        self.get_logger().info(f"scan match: estimate off by {math.hypot(m[0] - rp[0], m[1] - rp[1]):.2f} m, "
                               f"{math.degrees(math.atan2(math.sin(yaw - rp[2]), math.cos(yaw - rp[2]))):.0f} deg "
                               f"(fit {m[4]:.2f} -> {m[3]:.2f})")
        return m[0], m[1], yaw

    def laser_yaw(self, s):
        """Yaw of the scan frame in base_link. The TurtleBot 4 mounts its RPLIDAR turned by +90 deg, so
        scan angle 0 points to the robot's left, not ahead. From TF; pi/2 (the TB4 mount) if missing."""
        if self._laser_yaw is None:
            try:
                tf = self.tf.lookup_transform("base_link", s.header.frame_id, Time(), timeout=Duration(seconds=0.3))
                q = tf.transform.rotation
                self._laser_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                self.get_logger().info(f"scan frame {s.header.frame_id}: yaw {math.degrees(self._laser_yaw):.0f} deg")
            except Exception:                        # noqa: BLE001
                return math.pi / 2
        return self._laser_yaw

    def front_clear(self, dist=0.45, half_angle=0.45):
        """No LiDAR return closer than dist within +-half_angle of the robot's heading."""
        s = self.scan_msg
        if s is None:
            return True
        r = np.asarray(s.ranges, np.float32)
        a = s.angle_min + self.laser_yaw(s) + np.arange(len(r)) * s.angle_increment
        a = (a + math.pi) % (2 * math.pi) - math.pi
        sel = (np.abs(a) < half_angle) & np.isfinite(r) & (r > s.range_min)
        return not np.any(r[sel] < dist)

    def direct_approach(self, ev, dist, timeout=45.0):
        """Demo mode: turn towards the person and drive until `dist` away (no map, no Nav2)."""
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            p = self.find_person(ev)
            if p is not None:
                ev["x"], ev["y"] = p.position.x, p.position.y
            rp = self.robot_pose()
            if rp is None:
                continue
            dx, dy = ev["x"] - rp[0], ev["y"] - rp[1]
            d = math.hypot(dx, dy)
            bearing = (math.atan2(dy, dx) - rp[2] + math.pi) % (2 * math.pi) - math.pi
            cmd = Twist()
            if d <= dist + 0.05 and abs(bearing) < 0.25:
                self.pub_cmd.publish(Twist())
                return "ok"
            cmd.angular.z = float(np.clip(1.2 * bearing, -0.5, 0.5))
            if abs(bearing) < 0.3 and d > dist:
                cmd.linear.x = float(np.clip(0.4 * (d - dist), 0.0, 0.12)) if self.front_clear() else 0.0
            self.pub_cmd.publish(cmd)
        self.pub_cmd.publish(Twist())
        return "timeout"

    def approach(self, ev, upright):
        dist = self.d_upright if upright else self.d_floor
        self.set_state("approaching")
        self.emit(ev, "approaching")
        self.pub_target.publish(Point(x=float(ev["x"]), y=float(ev["y"]), z=0.0))
        if self.mode == "demo":
            return self.direct_approach(ev, dist) == "ok"
        tried = []
        for _ in range(3):
            vp = self.viewpoint(ev["x"], ev["y"], dist, avoid=tried)
            if vp is None:
                return False
            r = self.nav_to(*vp)
            if r == "ok":
                return True
            self.get_logger().info(f"event #{ev['id']}: viewpoint ({vp[0]:.2f}, {vp[1]:.2f}) not reached ({r})")
            tried.append(vp[:2])
            self.unstick_if_stuck()
        return False

    # ------------------------------------------------------------------ interaction
    def face(self, ev, timeout=6.0, offset=0.0):
        """Turn on the spot to look straight at the event position, or `offset` rad to the left of it (the
        Nav2 goal yaw tolerance is loose)."""
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            rp = self.robot_pose()
            if rp is None:
                continue
            err = (math.atan2(ev["y"] - rp[1], ev["x"] - rp[0]) + offset - rp[2] + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.08:
                break
            cmd = Twist()
            cmd.angular.z = float(math.copysign(min(max(1.2 * abs(err), 0.2), 0.5), err))
            self.pub_cmd.publish(cmd)
        self.pub_cmd.publish(Twist())

    @staticmethod
    def body_seen(p, min_kp=3):
        """The pose model found body keypoints in this detection. From close by it finds them on a
        person in any posture; a box from the floor-posture detector alone, without keypoints, can be
        an object (a suitcase read as someone sitting)."""
        k = p.keypoints
        return len(k) >= 51 and sum(1 for i in range(2, 51, 3) if k[i] > 0.3) >= min_kp

    def verify_around(self, ev, side=0.5):
        """verify_posture; if nobody is seen, look again `side` rad to the left, then to the right of the
        logged position (patrol). The position can be 0.7 m off and a body close by runs along the edge of
        the 60 deg view: TN3 v8s, a person on the floor 1.5 m away left "unconfirmed". In demo mode the
        robot does not turn: one more look."""
        x0, y0 = ev["x"], ev["y"]
        verdict = self.verify_posture(ev, self.verify_time)
        for off in ((side, -side) if self.mode == "patrol" else (None,)):
            if verdict != "unseen":
                break
            if off is not None:
                self.face(ev, offset=off)
            verdict = self.verify_posture(ev, self.verify_time)
        if verdict == "help" and self.mode == "patrol" and (ev["x"], ev["y"]) != (x0, y0):
            self.face(ev)                    # the position seen from here: face the person to ask
        if verdict == "unseen" and ev.get("close_body"):
            # first seen from close by with a body (keypoints): a person, not an object. From the viewpoint
            # (1.9 m, a doorway) the body lying along the line of sight showed no keypoints (TN3 v8u, H1):
            # asking costs a question, leaving someone on the floor costs much more
            self.get_logger().info(f"event #{ev['id']}: nobody seen from here, but a body was seen from "
                                   f"{ev['dist']:.1f} m: asking anyway")
            verdict = "help"
        return verdict

    def look_from_side(self, ev):
        """The floor-posture detector kept seeing someone there, but the pose model found no body keypoints:
        a person lying along the line of sight (head or feet towards the camera) looks like that. Demo v4:
        P1 lay head-first towards the robot and was left "unconfirmed". One more look from a viewpoint at
        least 50 deg around the person; an object stays without keypoints from there too."""
        vp = self.viewpoint(ev["x"], ev["y"], self.d_floor, min_turn=math.radians(50))
        self.get_logger().info(f"event #{ev['id']}: {ev['boxes']} floor boxes without keypoints, "
                               + (f"looking from ({vp[0]:.2f}, {vp[1]:.2f})" if vp else "no other viewpoint"))
        if vp is None or self.nav_to(*vp) != "ok":
            return "unseen"
        self.face(ev)
        return self.verify_around(ev)

    def verify_posture(self, ev, seconds, settle=0.6):
        """Votes of the target's posture while standing still in front of it: "normal", "help", or
        "unseen" when nobody is seen there (a far box near the horizon: a person on a trolley, an object;
        only detections with body keypoints vote). The position seen from here (close, still) can
        replace the one from the first sighting."""
        votes = {"normal": 0.0, "help": 0.0}
        pts = []
        boxes = 0
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < seconds:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.now() - t0 < settle:         # tracks from before the turn fade out (publish_age)
                continue
            p = self.find_person(ev)
            if p is not None and not self.body_seen(p) and p.posture in HELP and p.posture_conf >= 0.5:
                boxes += 1                       # floor-posture box without body keypoints
            if p is None or not self.body_seen(p):
                continue
            votes["help" if p.posture in HELP else "normal"] += p.posture_conf
            if p.posture in HELP:
                pts.append((p.position.x, p.position.y))
        ev["boxes"] = ev.get("boxes", 0) + boxes
        self.get_logger().info(f"event #{ev['id']}: verify votes normal {votes['normal']:.1f}, help {votes['help']:.1f}"
                               + (f", {boxes} floor boxes without keypoints" if boxes else ""))
        if votes["normal"] == 0 and votes["help"] == 0:
            return "unseen"
        if votes["normal"] > 1.5 * votes["help"]:
            return "normal"
        if len(pts) >= 5:
            # the error grows with distance: a first sighting from far (>= 1.5 m) is replaced by the view from
            # here when the robot is now clearly closer. Otherwise a difference within the usual noise
            # (0.2 - 0.7 m) keeps the first estimate, and a larger one means it was off (a part of the body)
            x, y = np.median(np.asarray(pts), axis=0)
            rp = self.robot_pose()
            x, y = self.sighted(float(x), float(y), rp)
            moved = math.hypot(x - ev["x"], y - ev["y"])
            first = ev.get("dist", 0.0)
            closer = rp is not None and first >= 1.5 and math.hypot(x - rp[0], y - rp[1]) <= first - 0.5
            if moved > 1.0 or (closer and moved > 0.3):
                self.get_logger().info(f"event #{ev['id']}: position corrected by {moved:.2f} m from close by")
                ev["x"], ev["y"] = float(x), float(y)
        return "help"

    def wait_answer(self, ev, timeout):
        t0 = self.now()
        while rclpy.ok() and self.now() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.now() - t0 < self.answer_gate:
                continue
            p = self.find_person(ev)
            if p is None:
                continue
            if p.gesture in ("raise_hand", "wave"):
                return p.gesture
        return "none"

    def handle_person(self, kind, person, xy=None):
        x, y = xy if xy is not None else (person.position.x, person.position.y)
        ev = {"id": self.next_event_id, "kind": kind, "person_id": person.id,
              "x": float(x), "y": float(y), "posture": person.posture, "dist": float(person.distance),
              "close_body": bool(0.0 < person.distance <= 1.5 and self.body_seen(person, 5))}
        self.next_event_id += 1
        self.events.append(ev)
        self.emit(ev, "detected", f"{person.posture} conf {person.posture_conf:.2f}, still {person.immobile_s:.0f} s, "
                                  f"{person.distance:.1f} m away")
        if not self.approach(ev, upright=(kind == "call")):
            self.emit(ev, "lost", "could not reach a viewpoint")
            self.cleared.append((ev["x"], ev["y"], self.now()))
            self.set_state("patrol")
            return
        if kind != "call":
            # active verification: from close by (whole body in view, no motion), is the person
            # still on the floor? (far-away detections of people in a wheelchair or a bed can be wrong)
            if self.mode == "patrol":
                self.face(ev)
            verdict = self.verify_around(ev)
            if verdict == "unseen" and self.mode == "patrol" and ev.get("boxes", 0) >= self.side_look_boxes:
                verdict = self.look_from_side(ev)
            if verdict in ("normal", "unseen"):
                self.emit(ev, "dismissed" if verdict == "normal" else "unconfirmed",
                          "seen from close by: not on the floor" if verdict == "normal"
                          else "nobody seen there from close by (photo of the first sighting kept)")
                self.cleared.append((ev["x"], ev["y"], self.now()))
                if verdict == "unseen":
                    self.objects.append((ev["x"], ev["y"]))
                self.set_state("patrol")
                self.write_report()
                return
        self.set_state("asking")
        self.emit(ev, "asking")
        answer = self.wait_answer(ev, self.ask_timeout)
        need_help = (answer != "raise_hand") if kind != "call" else (answer == "raise_hand")
        if not need_help:
            self.set_state("ok")
            self.emit(ev, "ok", f"answer: {answer}")
            self.spin_for(2.0)
        else:
            self.set_state("alert")
            self.emit(ev, "alert", f"answer: {answer}")
            self.ack = False
            t0 = self.now()
            while rclpy.ok() and not self.ack and self.now() - t0 < self.alert_wait:
                rclpy.spin_once(self, timeout_sec=0.1)
            self.emit(ev, "acknowledged" if self.ack else "timeout",
                      "staff acknowledged" if self.ack else f"no acknowledgement in {self.alert_wait:.0f} s, resuming")
        self.handled.append((ev["x"], ev["y"], self.now()))
        self.set_state("patrol")
        self.write_report()

    def check_people(self):
        c = self.candidate()
        if c is None:
            return False
        if self.mode == "patrol":
            self.cancelTask()
        self.handle_person(*c)
        return True

    # ------------------------------------------------------------------ main loops
    def write_report(self):
        try:
            report_generator.make_report(self.run_dir, self.map_yaml, self.events, self.path,
                                         self.t_start or 0.0, self.now(), self.mode)
        except Exception as e:                       # noqa: BLE001
            self.get_logger().warn(f"report failed: {e!r}")

    def patrol(self):
        self._waitForNodeToActivate("amcl")
        self._waitForNodeToActivate("bt_navigator")
        self.spin_for(2.0)
        rp = self.robot_pose()
        if self.clear_map is not None and rp is not None:
            self.clear_map.set_region(rp[0], rp[1])
        self.t_start = self.now()
        self.set_state("patrol")
        found = lambda: self.candidate() is not None   # noqa: E731
        for rnd in range(self.rounds):
            self.patrol_round(rnd, found)
        home = self.waypoints[0]
        if self.nav_to(home[0], home[1], 0.0) != "ok" and self.unstick_if_stuck():
            self.nav_to(home[0], home[1], 0.0)
        self.set_state("done")
        self.write_report()
        with open(os.path.join(self.run_dir, "patrol_done"), "w") as f:
            f.write(str(time.time()))
        self.get_logger().info(f"patrol done ({self.unstick_count} unstick manoeuvres), report in {self.run_dir}")

    def patrol_round(self, rnd, found):
        """All waypoints in order; the ones not reached (stuck at a door) are tried once more at the end
        of the round, when the robot comes from elsewhere and the costmap has been cleared."""
        missed = [k for k, (x0, y0) in enumerate(self.waypoints) if not self.visit(rnd, k, x0, y0, found)]
        for k in missed:
            self.get_logger().info(f"round {rnd + 1}: back to waypoint {k + 1} (not reached before)")
            self.visit(rnd, k, self.waypoints[k][0], self.waypoints[k][1], found)

    def visit(self, rnd, k, x0, y0, found):
        """Drive to a waypoint (help people seen on the way, unstick at most twice), look around there.
        True if the waypoint was reached."""
        unstuck = 0
        while True:
            x, y = self.off_people(x0, y0)            # again after each person handled on the way
            rp = self.robot_pose() or (x, y, 0.0)
            r = self.nav_to(x, y, math.atan2(y - rp[1], x - rp[0]), interrupt=found)
            if r == "interrupted":
                self.check_people()
                continue
            if r in ("failed", "timeout", "stalled") and unstuck < 2 and self.unstick_if_stuck():
                unstuck += 1
                continue
            break
        if self.scan:
            for q in range(4):                 # look around in 90 deg steps
                rp = self.robot_pose()
                if rp is None:
                    break
                self.nav_to(rp[0], rp[1], rp[2] + math.pi / 2, interrupt=found, timeout=20.0)
                self.spin_for(2.5)             # stand still: postures settle, gestures readable
                if found():
                    self.check_people()
        self.get_logger().info(f"round {rnd + 1}: waypoint {k + 1}/{len(self.waypoints)} "
                               f"{'done' if r == 'ok' else 'not reached (' + r + ')'}")
        return r == "ok"

    def demo(self):
        self.t_start = self.now()
        self.set_state("watching")
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.check_people():
                self.set_state("watching")
                continue
            if self.demo_turn:
                cmd = Twist()
                cmd.angular.z = float(self.demo_turn)
                self.pub_cmd.publish(cmd)


def main():
    rclpy.init()
    node = HelpManager()
    try:
        node.patrol() if node.mode == "patrol" else node.demo()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub_cmd.publish(Twist())
            node.write_report()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
