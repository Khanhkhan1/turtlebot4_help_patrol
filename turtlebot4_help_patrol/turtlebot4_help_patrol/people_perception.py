#!/usr/bin/env python3
"""people_perception: camera image -> people with posture and position on the floor.

  YOLO11-pose (COCO)       boxes + 17 keypoints of upright people (gestures)
  posture detector         YOLO trained on simulated images (normal / sitting_floor / lying_floor),
                           which also finds people lying on the floor that the pose model misses
  geometry (posture.py)    distance from the box bottom on the floor (or the LiDAR ray in that
                           direction), height of the top of the person -> posture rules; a box
                           whose bottom is above the camera is someone on a bed (not on the floor);
                           a person lying on the floor seen from closer than 1 m is placed at the
                           middle of the body, not at the nearest end (box width: side-on or end-on)
posture_model: "geometry" (pose model + rules), "learned" (posture detector fused with the
rules), "person_only" (baseline: a person, no posture).

Publishes /people/detections (help_patrol_msgs/PersonArray, untracked, frame global_frame) and
/people/debug_image (rgb8, throttled). Raw or compressed (real robot) images.
"""
import math
import time

import cv2
import numpy as np
import rclpy
from help_patrol_msgs.msg import Person, PersonArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
from tf2_ros import Buffer, TransformListener

from . import ground_projection as gp
from . import posture as ps

COLORS = {"normal": (60, 200, 60), "sitting_floor": (255, 160, 0), "lying_floor": (255, 40, 40), "unknown": (200, 200, 200)}


def T_from_tf(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    return gp.make_T((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]   # COCO keypoint pairs


def pick_device(name):
    """auto: CUDA GPU, else Apple GPU (MPS), else CPU. An unavailable GPU falls back to the CPU."""
    import torch
    cuda = torch.cuda.is_available()
    mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if name == "auto":
        return "cuda:0" if cuda else ("mps" if mps else "cpu")
    if (name.startswith("cuda") and not cuda) or (name == "mps" and not mps):
        return "cpu"
    return name


class PeoplePerception(Node):
    def __init__(self):
        super().__init__("people_perception")
        P = self.declare_parameter
        self.mode = P("posture_model", "learned").value
        pose_w = P("pose_weights", "yolo11n-pose.pt").value
        post_w = P("posture_weights", "").value
        self.device = pick_device(P("device", "auto").value)
        self.conf = P("conf", 0.35).value
        self.imgsz = P("imgsz", 640).value
        self.global_frame = P("global_frame", "map").value
        self.camera_hfov = P("camera_hfov", 0.0).value      # > 0: K from image size + HFOV (sim)
        self.w_learned = P("w_learned", 0.6).value
        self.max_range = P("max_range", 6.0).value      # beyond this the floor distance is too uncertain
        self.debug_period = 1.0 / max(0.1, P("debug_rate", 4.0).value)
        topic = P("image_topic", "/oakd/rgb/preview/image_raw").value
        self.compressed = P("compressed", False).value
        info_topic = P("camera_info_topic", "/oakd/rgb/preview/camera_info").value
        from ultralytics import YOLO
        self.pose_model = YOLO(pose_w)
        self.post_model = YOLO(post_w) if (self.mode == "learned" and post_w) else None
        if self.mode == "learned" and self.post_model is None:
            self.get_logger().warn("no posture_weights: falling back to posture_model=geometry")
            self.mode = "geometry"
        dummy = np.zeros((480, 640, 3), np.uint8)
        for m in (self.pose_model, self.post_model):
            if m is not None:
                m.predict(dummy, imgsz=self.imgsz, device=self.device, verbose=False)
        self.tf = Buffer(cache_time=Duration(seconds=10.0))
        # TF in a helper node spun by its own thread: transforms keep arriving while this node is
        # busy (YOLO, Nav2 waits). Spinning this node from two executors breaks its action clients.
        self.tf_node = rclpy.create_node(self.get_name() + "_tf", parameter_overrides=[
            Parameter("use_sim_time", value=self.get_parameter("use_sim_time").value)])
        self.tf_listener = TransformListener(self.tf, self.tf_node, spin_thread=True)
        self.K, self.scan = None, None
        self.pub = self.create_publisher(PersonArray, "/people/detections", 5)
        self.pub_dbg = self.create_publisher(Image, "/people/debug_image", 2)
        if self.compressed:
            # image_transport naming: the JPEG stream of <topic> is <topic>/compressed
            if not topic.endswith("/compressed"):
                topic = topic.rstrip("/") + "/compressed"
            self.get_logger().info(f"camera: {topic} (JPEG over the network)")
            self.create_subscription(CompressedImage, topic, self.on_compressed, qos_profile_sensor_data)
        else:
            self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self.on_info, 2)
        self.create_subscription(LaserScan, "/scan", lambda m: setattr(self, "scan", m), qos_profile_sensor_data)
        self.last_dbg, self.times = 0.0, []
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"posture_model={self.mode}, device={self.device}")

    def on_info(self, msg):
        if self.camera_hfov > 0:
            self.K = gp.intrinsics(msg.width, msg.height, self.camera_hfov)
        else:
            self.K = np.array(msg.k, float).reshape(3, 3)

    def on_compressed(self, msg):
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            self.process(bgr, msg.header)

    def on_image(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else np.ascontiguousarray(img)
        self.process(bgr, msg.header)

    def lookup(self, target, source, stamp):
        try:
            return T_from_tf(self.tf.lookup_transform(target, source, stamp, timeout=Duration(seconds=0.1)))
        except Exception:
            return None

    def lidar_range(self, T_cam, bbox):
        """Closest LiDAR return in the direction of the box centre (+-3 deg), if any."""
        s = self.scan
        if s is None or self.K is None:
            return None
        T_l = self.lookup(self.global_frame, s.header.frame_id, Time())
        if T_l is None:
            return None
        ray = gp.pixel_rays(self.K, [[0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])]]) @ T_cam[:3, :3].T
        bearing_map = math.atan2(ray[0, 1], ray[0, 0])
        lyaw = math.atan2(T_l[1, 0], T_l[0, 0])
        rel = (bearing_map - lyaw - s.angle_min) % (2 * math.pi)
        i = int(round(rel / s.angle_increment))
        r = np.asarray(s.ranges, np.float32)
        w = max(1, int(round(math.radians(3) / s.angle_increment)))
        idx = [(i + k) % len(r) for k in range(-w, w + 1)]
        vals = r[idx]
        vals = vals[np.isfinite(vals) & (vals > s.range_min)]
        if not len(vals):
            return None
        # LiDAR measures from its own origin; the camera is a few cm away: close enough here
        return float(vals.min())

    def detect(self, bgr):
        """List of (bbox, conf, keypoints (17,3) or None, learned class scores or None)."""
        out = []
        r = self.pose_model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        kps = r.keypoints.data.cpu().numpy() if (r.keypoints is not None and len(r.boxes)) else None
        for i in range(len(boxes)):
            out.append([boxes[i], float(confs[i]), kps[i] if kps is not None else None, None])
        if self.post_model is not None:
            q = self.post_model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
            for b, c, cls in zip(q.boxes.xyxy.cpu().numpy(), q.boxes.conf.cpu().numpy(), q.boxes.cls.cpu().numpy()):
                scores = np.full(3, (1.0 - c) / 2)
                scores[int(cls)] = c
                best = max(range(len(out)), key=lambda j: iou(out[j][0], b), default=None)
                if best is not None and iou(out[best][0], b) > 0.4:
                    out[best][3] = scores if out[best][3] is None else np.maximum(out[best][3], scores)
                    if cls > 0:                      # the floor box is usually tighter: keep it
                        out[best][0] = b
                else:
                    out.append([b, float(c), None, scores])
        return out

    def process(self, bgr, header):
        if self.K is None:
            return
        t0 = time.perf_counter()
        T_cam = self.lookup(self.global_frame, header.frame_id, Time.from_msg(header.stamp))
        if T_cam is None:                      # image newer than the last TF: use the latest pose
            T_cam = self.lookup(self.global_frame, header.frame_id, Time())
        if T_cam is None:
            self.skipped = getattr(self, "skipped", 0) + 1
            return
        h, w = bgr.shape[:2]
        dets = self.detect(bgr)
        arr = PersonArray()
        arr.header.stamp = header.stamp
        arr.header.frame_id = self.global_frame
        drawn = []
        for bbox, conf, kp, learned in dets:
            g = ps.box_geometry(bbox, self.K, T_cam, (w, h), self.lidar_range(T_cam, bbox))
            if g is None or g["dist"] > self.max_range:
                continue
            aspect = (bbox[2] - bbox[0]) / max(1.0, bbox[3] - bbox[1])
            geom = ps.geometry_probs(g["top_height"], g["truncated"], aspect)
            if self.mode == "person_only":
                label, pconf = "unknown", conf
            else:
                label, pconf = ps.decide(ps.fuse(geom, learned, self.w_learned) if self.mode == "learned" else geom)
                if label != "normal" and ps.raised(g):
                    label = "normal"                # on a bed / trolley: the body is above the floor
                if label != "normal" and ps.upright_close(bbox, g):
                    label = "normal"                # legs of someone standing right in front of the camera
                if label == "lying_floor":          # very close: box bottom = nearest end of the body
                    off = ps.lying_centre_offset(bbox, self.K, g["dist"], w)
                    g["x"], g["y"] = g["x"] + off * g["dir"][0], g["y"] + off * g["dir"][1]
            p = Person()
            p.posture, p.posture_conf, p.confidence = label, float(pconf), float(conf)
            p.position.x, p.position.y = g["x"], g["y"]
            p.distance, p.top_height, p.truncated = float(g["dist"]), float(g["top_height"]), bool(g["truncated"])
            p.bbox = [int(v) for v in bbox]
            if kp is not None:
                p.keypoints = [float(v) for v in np.asarray(kp, float).reshape(-1)]
            arr.people.append(p)
            drawn.append((bbox, label, pconf, g, kp))
        self.pub.publish(arr)
        self.times.append(time.perf_counter() - t0)
        now = time.time()
        if now - self.last_dbg >= self.debug_period and self.pub_dbg.get_subscription_count() > 0:
            self.last_dbg = now
            self.publish_debug(bgr, header, drawn)

    def publish_debug(self, bgr, header, drawn):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for bbox, label, pconf, g, kp in drawn:
            col = COLORS.get(label, COLORS["unknown"])
            x0, y0, x1, y1 = [int(v) for v in bbox]
            cv2.rectangle(rgb, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
            if kp is not None:
                k = np.asarray(kp).reshape(17, 3)
                for a, b in SKELETON:
                    if k[a, 2] > 0.35 and k[b, 2] > 0.35:
                        cv2.line(rgb, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])),
                                 (255, 255, 255), 2, cv2.LINE_AA)
                for u, v, s in k:
                    if s > 0.35:
                        cv2.circle(rgb, (int(u), int(v)), 4, (255, 220, 0), -1, cv2.LINE_AA)
            # label on a filled tag above the box: posture, confidence, distance on the floor
            txt = f"{label} {pconf:.2f} | {g['dist']:.1f} m"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = y0 - 8 if y0 - th - 12 >= 0 else y1 + th + 10
            cv2.rectangle(rgb, (x0 - 1, ty - th - 6), (x0 + tw + 8, ty + 5), col, -1)
            cv2.putText(rgb, txt, (x0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        msg = Image()
        msg.header = header
        msg.height, msg.width = rgb.shape[:2]
        msg.encoding, msg.step = "rgb8", 3 * rgb.shape[1]
        msg.data = rgb.tobytes()
        self.pub_dbg.publish(msg)

    def report(self):
        if self.times:
            ms = 1000 * np.array(self.times)
            self.get_logger().info(f"{len(ms)} frames / 10 s, {ms.mean():.0f} ms mean, {np.percentile(ms, 95):.0f} ms p95")
            self.times = []


def main():
    rclpy.init()
    node = PeoplePerception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
