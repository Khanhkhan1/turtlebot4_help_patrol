#!/usr/bin/env python3
"""people_tracker: per-frame detections -> people with stable ids on the map.

  association   nearest track within a gate (1.0 m; detections of a person lying on the floor
                move along the body depending on the view)
  posture       exponentially decayed vote of the per-frame postures (one frame does not decide)
  immobile_s    time the track has stayed within 0.35 m (a person who fell does not move)
  gesture       GestureTracker on the keypoints of the track (raise_hand, wave)

Answers in the simulation: Gazebo people cannot move their arms, so a scenario can publish a
scripted gesture on /sim/gesture (std_msgs/String, JSON {"x", "y", "gesture"}); it is applied to
the nearest track and flagged in the log. On the real robot the gesture comes from the camera.
Publishes /people (PersonArray) and /people/markers.
"""
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from help_patrol_msgs.msg import Person, PersonArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from .gestures import GestureTracker
from .posture import POSTURES

RGB = {"normal": (0.2, 0.8, 0.2), "sitting_floor": (1.0, 0.6, 0.0), "lying_floor": (1.0, 0.1, 0.1), "unknown": (0.7, 0.7, 0.7)}


class Track:
    def __init__(self, tid, p, t):
        self.id = tid
        self.x, self.y = p.position.x, p.position.y
        self.anchor = (self.x, self.y)
        self.anchor_t = t
        self.first_seen = self.last_seen = t
        self.votes = np.zeros(len(POSTURES) + 1)
        self.hits = 0
        self.gest = GestureTracker()
        self.gesture = "none"
        self.injected = None                 # (gesture, until)
        self.last = p

    def update(self, p, t, decay=0.85, moving=False):
        a = 0.35
        self.x, self.y = (1 - a) * self.x + a * p.position.x, (1 - a) * self.y + a * p.position.y
        if math.hypot(self.x - self.anchor[0], self.y - self.anchor[1]) > 0.35:
            self.anchor, self.anchor_t = (self.x, self.y), t
        self.votes *= decay
        i = POSTURES.index(p.posture) if p.posture in POSTURES else len(POSTURES)
        self.votes[i] += max(0.2, p.posture_conf)
        self.hits += 1
        self.last_seen = t
        if any(p.keypoints) and not moving:
            self.gesture = self.gest.update(t, np.asarray(p.keypoints).reshape(17, 3), self.posture, p.bbox)
        self.last = p

    @property
    def posture(self):
        if self.votes.sum() <= 0:
            return "unknown"
        i = int(np.argmax(self.votes))
        return POSTURES[i] if i < len(POSTURES) else "unknown"

    @property
    def posture_conf(self):
        s = self.votes.sum()
        return float(self.votes.max() / s) if s > 0 else 0.0

    def current_gesture(self, t):
        if self.injected and t <= self.injected[1]:
            return self.injected[0]
        return self.gesture


class PeopleTracker(Node):
    def __init__(self):
        super().__init__("people_tracker")
        P = self.declare_parameter
        self.gate = P("gate", 1.0).value
        self.max_age = P("max_age", 4.0).value
        # a track not matched for a while is kept (re-association) but not published: its posture and
        # keypoints are old, and its "still" time grows. TN3 v8t: a standing person first seen cut by the
        # image edge (read as sitting) was seen again as a new track; the old one, still published, voted
        # "on the floor" during the close look and the robot asked nobody
        self.publish_age = P("publish_age", 0.6).value
        self.frame = P("global_frame", "map").value
        self.tracks = {}
        self.next_id = 1
        self.pub = self.create_publisher(PersonArray, "/people", 5)
        self.pub_mk = self.create_publisher(MarkerArray, "/people/markers", 5)
        self.create_subscription(PersonArray, "/people/detections", self.on_dets, 5)
        self.create_subscription(String, "/sim/gesture", self.on_injected, 10)
        # gestures are only read while the robot stands still (when it moves or turns, people
        # slide across the image and their wrists seem to swing) and from the moment it asks
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(String, "/help/state", self.on_state, 10)
        self.moving = False
        self.asking = False
        self.create_timer(0.2, self.publish)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_dets(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        free = set(self.tracks)
        pairs = []
        for j, p in enumerate(msg.people):
            for tid in self.tracks:
                tr = self.tracks[tid]
                d = math.hypot(tr.x - p.position.x, tr.y - p.position.y)
                gate = self.gate * (1.3 if p.posture != "normal" or tr.posture != "normal" else 1.0)
                if d < gate:
                    pairs.append((d, j, tid))
        pairs.sort()
        used = set()
        for d, j, tid in pairs:
            if j in used or tid not in free:
                continue
            self.tracks[tid].update(msg.people[j], t, moving=self.moving)
            used.add(j)
            free.discard(tid)
        for j, p in enumerate(msg.people):
            if j not in used and p.confidence >= 0.4:
                tr = Track(self.next_id, p, t)
                tr.gest.require_raise = self.asking
                tr.update(p, t, moving=self.moving)
                self.tracks[self.next_id] = tr
                self.next_id += 1
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_seen > self.max_age]:
            del self.tracks[tid]

    def on_odom(self, msg):
        tw = msg.twist.twist
        moving = abs(tw.angular.z) > 0.12 or abs(tw.linear.x) > 0.04
        if moving:
            for tr in self.tracks.values():
                tr.gest.reset()
                tr.gesture = "none"
        self.moving = moving

    def on_state(self, msg):
        asking = msg.data == "asking"
        for tr in self.tracks.values():
            if asking:
                tr.gest.reset()
                tr.gesture = "none"
            tr.gest.require_raise = asking
        self.asking = asking

    def on_injected(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        t = self.now()
        best = min(self.tracks.values(), key=lambda tr: math.hypot(tr.x - d["x"], tr.y - d["y"]), default=None)
        # 0.9 m: a scripted gesture must not jump to a neighbour (a caller standing 1.6 m from a
        # person in a wheelchair once gave the wheelchair track the wave)
        if best is not None and math.hypot(best.x - d["x"], best.y - d["y"]) < 0.9:
            fresh = not best.injected or best.injected[0] != d["gesture"] or t > best.injected[1]
            best.injected = (d["gesture"], t + float(d.get("duration", 2.0)))
            if fresh:
                self.get_logger().info(f"scripted gesture '{d['gesture']}' applied to person #{best.id} (simulation)")

    def publish(self):
        t = self.now()
        arr = PersonArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.header.frame_id = self.frame
        mk = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        mk.markers.append(clear)
        for tr in self.tracks.values():
            if tr.hits < 2 or t - tr.last_seen > self.publish_age:
                continue
            p = Person()
            src = tr.last
            p.id, p.posture, p.posture_conf = tr.id, tr.posture, tr.posture_conf
            p.gesture = tr.current_gesture(t)
            p.confidence, p.distance, p.top_height, p.truncated = src.confidence, src.distance, src.top_height, src.truncated
            p.position = Point(x=tr.x, y=tr.y, z=0.0)
            p.immobile_s = float(max(0.0, t - tr.anchor_t))
            p.bbox, p.keypoints = src.bbox, src.keypoints
            arr.people.append(p)
            mk.markers += self.markers(tr, p)
        self.pub.publish(arr)
        self.pub_mk.publish(mk)

    def markers(self, tr, p):
        col = RGB.get(p.posture, RGB["unknown"])
        m = Marker()
        m.header.frame_id = self.frame
        m.ns, m.id = "person", tr.id
        lying = p.posture == "lying_floor"
        m.type = Marker.CYLINDER
        m.pose.position.x, m.pose.position.y = tr.x, tr.y
        m.pose.position.z = 0.15 if lying else (0.45 if p.posture == "sitting_floor" else 0.85)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = 0.45
        m.scale.z = 0.3 if lying else (0.9 if p.posture == "sitting_floor" else 1.7)
        m.color.r, m.color.g, m.color.b, m.color.a = *col, 0.6
        txt = Marker()
        txt.header.frame_id = self.frame
        txt.ns, txt.id, txt.type = "person_text", tr.id, Marker.TEXT_VIEW_FACING
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = tr.x, tr.y, m.scale.z + 0.35
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.18
        txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
        g = "" if p.gesture == "none" else f" [{p.gesture}]"
        txt.text = f"#{tr.id} {p.posture}{g} {p.immobile_s:.0f}s"
        return [m, txt]


def main():
    rclpy.init()
    node = PeopleTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
