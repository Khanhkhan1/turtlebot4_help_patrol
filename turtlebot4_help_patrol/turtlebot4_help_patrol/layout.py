"""World layout (config/world_layout.yaml, written by tools/make_world.py): bounds, obstacle
rectangles, fixed decoys and the spawn pose; free-space tests and sampling (no ROS)."""
import math

import numpy as np
import yaml


class Layout:
    def __init__(self, path):
        with open(path) as f:
            d = yaml.safe_load(f)
        self.world = d["world"]
        self.bounds = d["bounds"]                      # x0, y0, x1, y1 (inner walls)
        self.obstacles = [tuple(o) for o in d["obstacles"]]
        self.decoys = d.get("decoys", [])
        self.spawn = d.get("spawn", [0.0, 0.0, 0.0])
        self.rooms = d.get("rooms", {})

    def room_of(self, x, y):
        for name, (x0, y0, x1, y1) in self.rooms.items():
            if x0 <= x <= x1 and y0 <= y <= y1 and name != "corridor":
                return name
        return "corridor" if "corridor" in self.rooms else ""

    def clearance(self, x, y):
        """Distance from (x, y) to the nearest wall or obstacle (negative inside one)."""
        x0, y0, x1, y1 = self.bounds
        best = min(x - x0, x1 - x, y - y0, y1 - y)
        for (a, b, c, d) in self.obstacles:
            dx = max(a - x, 0.0, x - c)
            dy = max(b - y, 0.0, y - d)
            if dx == 0.0 and dy == 0.0:
                return -min(x - a, c - x, y - b, d - y)
            best = min(best, math.hypot(dx, dy))
        return best

    def is_free(self, x, y, clearance=0.0):
        return self.clearance(x, y) >= clearance

    def sample_free(self, rng, clearance=0.3, near=None, radius=None, tries=500):
        x0, y0, x1, y1 = self.bounds
        for _ in range(tries):
            if near is None:
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            else:
                a, r = rng.uniform(0, 2 * np.pi), radius * math.sqrt(rng.random())
                x, y = near[0] + r * math.cos(a), near[1] + r * math.sin(a)
            if self.is_free(x, y, clearance):
                return x, y
        return None

    def free_area(self, res=0.05, clearance=0.0):
        x0, y0, x1, y1 = self.bounds
        xs = np.arange(x0 + res / 2, x1, res)
        ys = np.arange(y0 + res / 2, y1, res)
        n = sum(self.is_free(x, y, clearance) for x in xs for y in ys)
        return n * res * res
