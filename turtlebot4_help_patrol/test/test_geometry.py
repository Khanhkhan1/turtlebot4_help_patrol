"""Floor projection and automatic labels (pure numpy, no ROS)."""
import math

import numpy as np

from turtlebot4_help_patrol import ground_projection as gp
from turtlebot4_help_patrol import sim_assets as sa

K = gp.intrinsics(640, 480, 1.047)


def cam_at(x=0.0, y=0.0, yaw=0.0):
    return gp.camera_T_from_base(gp.planar_T(x, y, yaw))


def test_intrinsics():
    assert abs(K[0, 0] - 554.38) < 0.1 and K[0, 2] == 320 and K[1, 2] == 240


def test_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = gp.quat_to_rot(*q)
        assert np.allclose(gp.quat_to_rot(*gp.rot_to_quat(R)), R, atol=1e-9)


def test_project_roundtrip():
    """A floor point projected into the image and back lands where it started."""
    T = cam_at(1.0, -2.0, 0.7)
    rng = np.random.default_rng(1)
    for _ in range(50):
        d, a = rng.uniform(0.5, 2.5), rng.uniform(-0.4, 0.4)
        o = T[:3, 3]
        p = np.array([o[0] + d * math.cos(0.7 + a), o[1] + d * math.sin(0.7 + a), 0.0])
        uv, z = gp.project_points(T, K, p)
        assert z[0] > 0
        back, ok = gp.project_to_ground(T, K, uv)
        assert ok[0] and np.allclose(back[0], p[:2], atol=1e-6)


def test_floor_visible_from():
    """The bottom image row sees the floor ~0.43 m ahead of the camera (h = 0.186 m, VFOV 46.8 deg)."""
    T = cam_at()
    p, ok = gp.project_to_ground(T, K, [[320, 479.5]])
    assert ok[0] and 0.40 < p[0, 0] - T[0, 3] < 0.46
    _, ok = gp.project_to_ground(T, K, [[320, 200]])   # above the horizon
    assert not ok[0]


def test_ground_depth_matches_points():
    T = cam_at(0.3, 0.2, -0.4)
    D = gp.ground_depth_image(T, K, 640, 480)
    for (u, v) in ((100, 300), (320, 400), (600, 470)):
        p, ok = gp.project_to_ground(T, K, [[u + 0.5, v + 0.5]])
        _, z = gp.project_points(T, K, [[p[0, 0], p[0, 1], 0.0]])
        assert abs(D[v, u] - z[0]) < 1e-6
    assert np.isinf(D[100, 320])


def test_view_footprint_contains_projected_pixels():
    T = cam_at(0, 0, 0)
    poly = gp.view_footprint(T, K, 640, 480, 2.0)
    assert len(poly) > 10
    assert np.all(np.hypot(poly[:, 0] - T[0, 3], poly[:, 1]) <= 2.0 + 1e-6)
    assert poly[:, 0].min() > T[0, 3]                     # all in front of the camera


def test_polygon_area():
    assert abs(sa.polygon_area(sa.rect_polygon(2.0, 0.5)) - 1.0) < 1e-9
