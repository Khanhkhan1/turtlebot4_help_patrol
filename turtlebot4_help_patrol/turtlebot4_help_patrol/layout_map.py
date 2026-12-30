"""Occupancy map helpers (no ROS): clearance to obstacles and line of sight on the static map."""
import math
import os

import cv2
import numpy as np
import yaml


class ClearanceMap:
    def __init__(self, yaml_path):
        with open(yaml_path) as f:
            m = yaml.safe_load(f)
        img = cv2.imread(os.path.join(os.path.dirname(yaml_path), m["image"]), cv2.IMREAD_GRAYSCALE)[::-1]
        self.res = float(m["resolution"])
        self.ox, self.oy = m["origin"][:2]
        occ = (255 - img.astype(np.float32)) / 255.0
        self.free = occ < m.get("free_thresh", 0.25)
        self.h, self.w = self.free.shape
        self.dist = cv2.distanceTransform(self.free.astype(np.uint8), cv2.DIST_L2, 5) * self.res
        self.image = img[::-1]
        self.region = None                   # free cells reachable from the robot (inside the building)

    def set_region(self, x, y):
        """Keep only the free area connected to (x, y): the map's free margin outside the outer
        walls is not part of the building."""
        rc = self.cell(x, y)
        if rc is None or not self.free[rc]:
            return False
        _, labels = cv2.connectedComponents(self.free.astype(np.uint8), connectivity=4)
        self.region = labels == labels[rc]
        return True

    def cell(self, x, y):
        c, r = math.floor((x - self.ox) / self.res), math.floor((y - self.oy) / self.res)
        return (r, c) if 0 <= r < self.h and 0 <= c < self.w else None

    def inside(self, rc):
        """Free floor of the building (the free margin outside the outer walls does not count)."""
        return rc is not None and bool(self.free[rc]) and (self.region is None or bool(self.region[rc]))

    def clearance(self, x, y):
        rc = self.cell(x, y)
        return float(self.dist[rc]) if self.inside(rc) else 0.0

    def scan_fit(self, px, py, near=0.08):
        """Share of scan end points (map frame) that lie on a wall of the map."""
        c = np.floor((np.asarray(px) - self.ox) / self.res).astype(int)
        r = np.floor((np.asarray(py) - self.oy) / self.res).astype(int)
        ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
        hit = np.zeros(len(c), bool)
        hit[ok] = self.dist[r[ok], c[ok]] < near
        return float(hit.mean()) if len(c) else 0.0

    def match_scan(self, ranges, angles, x, y, yaw, xy=0.6, near=0.08):
        """Pose (x, y, yaw, fit, fit at the start pose, margin over the best fit turned by more than 20 deg)
        of the laser that puts most scan end points on walls, searched within
        +-xy metres and all headings around (x, y, yaw); `angles` are the ray angles in the laser frame.
        Among near-equal fits the smallest turn and shift win (square rooms look alike when turned by
        90 deg). Used after the wheels slipped: odometry can be off by tens of degrees."""
        r, a = np.asarray(ranges, float), np.asarray(angles, float)
        k = np.isfinite(r) & (r > 0.15) & (r < 6.0)
        r, a = r[k], a[k]
        if len(r) < 30:
            return None
        offs = np.arange(-xy, xy + 1e-6, 0.1)
        dx, dy = [v.ravel() for v in np.meshgrid(offs, offs)]
        dist = np.where(self.free, self.dist, 0.0)

        def fits(cx, cy, th):
            ex, ey = r * np.cos(a + th), r * np.sin(a + th)
            c = np.floor((cx[:, None] + ex[None] - self.ox) / self.res).astype(int)
            rr = np.floor((cy[:, None] + ey[None] - self.oy) / self.res).astype(int)
            ok = (rr >= 0) & (rr < self.h) & (c >= 0) & (c < self.w)
            hit = np.zeros(c.shape, bool)
            hit[ok] = dist[rr[ok], c[ok]] < near
            return hit.mean(axis=1)

        f_start = float(fits(np.array([x]), np.array([y]), yaw)[0])
        cand = []
        for dth in np.radians(np.arange(-180, 180, 5)):
            f = fits(x + dx, y + dy, yaw + dth)
            i = int(np.argmax(f))
            cand.append((float(f[i]), float(dx[i]), float(dy[i]), float(dth)))
        best = max(c[0] for c in cand)
        f0, bx, by, bth = min((c for c in cand if c[0] >= best - 0.03),
                              key=lambda c: (abs(c[3]), math.hypot(c[1], c[2])))
        turn = lambda c: abs(math.atan2(math.sin(c[3] - bth), math.cos(c[3] - bth)))   # noqa: E731
        other = max((c[0] for c in cand if turn(c) > math.radians(20)), default=0.0)
        fine = np.arange(-0.1, 0.1 + 1e-6, 0.025)
        fx, fy = [v.ravel() for v in np.meshgrid(fine, fine)]
        out = (f0, bx, by, bth)
        for dth in np.radians(np.arange(-5, 5.1, 1)):
            f = fits(x + bx + fx, y + by + fy, yaw + bth + dth)
            i = int(np.argmax(f))
            if f[i] > out[0]:
                out = (float(f[i]), bx + float(fx[i]), by + float(fy[i]), bth + float(dth))
        return (x + out[1], y + out[2], math.atan2(math.sin(yaw + out[3]), math.cos(yaw + out[3])), out[0],
                f_start, f0 - other)

    def near_free(self, x, y, radius):
        """Some free cell within `radius` of (x, y)."""
        rc = self.cell(x, y)
        if rc is None:
            return False
        k = int(radius / self.res)
        r0, c0 = rc
        area = self.region if self.region is not None else self.free
        win = area[max(0, r0 - k):r0 + k + 1, max(0, c0 - k):c0 + k + 1]
        return bool(win.any())

    def line_free(self, x0, y0, x1, y1, stop_short=0.4):
        """No occupied cell between two points (the last `stop_short` metres are not checked:
        the end point is a person, who stands on free floor)."""
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(L / (self.res / 2)))
        for t in np.linspace(0, max(0.0, 1 - stop_short / max(L, 1e-6)), n):
            if not self.inside(self.cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))):
                return False
        return True

    def first_blocked(self, x0, y0, x1, y1, skip=0.25):
        """Distance from (x0, y0) to the first wall / obstacle cell on the way to (x1, y1), None if the
        line is free (the first `skip` metres are not checked: the robot itself may touch a wall)."""
        L = math.hypot(x1 - x0, y1 - y0)
        for d in np.arange(skip, L, self.res / 2):
            if not self.inside(self.cell(x0 + d / L * (x1 - x0), y0 + d / L * (y1 - y0))):
                return float(d)
        return None


def load_clearance(yaml_path):
    return ClearanceMap(yaml_path)
