"""Camera <-> floor geometry (no ROS): flat hazards lie on the floor plane z = 0 of the map.

Conventions: K is the 3x3 intrinsic matrix of the optical frame (x right, y down, z forward);
T_map_cam is the 4x4 pose of the optical frame in the map frame (TF map -> optical frame at
the image time). Pixel (u, v) -> ray d = K^-1 [u, v, 1] -> map frame -> intersection with
z = plane_z: t = (plane_z - o_z) / d_z (only rays pointing down, below the horizon).
A 1 px error in v moves the floor point by about d^2 / (h f) (h camera height, f focal
length), so points are only used up to max_range.
"""
import math

import numpy as np


def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)


def make_T(t, q):
    """4x4 transform from translation (x, y, z) and quaternion (x, y, z, w)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(*q)
    T[:3, 3] = t
    return T


def planar_T(x, y, yaw, z=0.0):
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = (x, y, z)
    return T


# Optical frame axes expressed in a body frame looking along +x (x fwd, y left, z up):
# optical x = -body y, optical y = -body z, optical z = body x.
R_BODY_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def camera_T_from_base(base_T, cam_offset=(-0.037, 0.0, 0.186)):
    """Optical-frame pose for a horizontal camera at cam_offset in base_link (TB4 OAK-D in sim)."""
    T = np.eye(4)
    T[:3, :3] = R_BODY_OPTICAL
    T[:3, 3] = cam_offset
    return base_T @ T


def intrinsics(width, height, hfov):
    f = (width / 2.0) / math.tan(hfov / 2.0)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]])


def pixel_rays(K, uv):
    """Unit-z rays (x, y, 1) in the optical frame for pixel coordinates uv (N x 2)."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    Kinv = np.linalg.inv(K)
    return (Kinv @ np.vstack([uv.T, np.ones(len(uv))])).T


def project_to_ground(T_map_cam, K, uv, plane_z=0.0, max_range=None):
    """Floor points (N x 2, map frame) for pixels uv; valid mask for rays that hit the plane in
    front of the camera within max_range (horizontal distance from the camera)."""
    d = pixel_rays(K, uv) @ T_map_cam[:3, :3].T          # ray directions in the map frame
    o = T_map_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (plane_z - o[2]) / d[:, 2]
    valid = (d[:, 2] < -1e-6) & (t > 0)
    p = o[None, :2] + t[:, None] * d[:, :2]
    if max_range is not None:
        valid &= np.hypot(p[:, 0] - o[0], p[:, 1] - o[1]) <= max_range
    p[~valid] = np.nan
    return p, valid


def project_points(T_map_cam, K, pts3):
    """Pixel coordinates (N x 2) and depth along the optical axis of map-frame 3D points."""
    T_cam_map = np.linalg.inv(T_map_cam)
    pts3 = np.asarray(pts3, float).reshape(-1, 3)
    pc = pts3 @ T_cam_map[:3, :3].T + T_cam_map[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc[:, :2] / z[:, None]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


def ground_depth_image(T_map_cam, K, width, height, plane_z=0.0):
    """Expected depth (optical z, metres) of the floor plane for every pixel; inf above the horizon."""
    vv, uu = np.mgrid[0:height, 0:width]
    uv = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5], 1)
    rays = pixel_rays(K, uv)                               # optical frame, z = 1
    d = rays @ T_map_cam[:3, :3].T
    o = T_map_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (plane_z - o[2]) / d[:, 2]
    t[(d[:, 2] >= -1e-9) | (t <= 0)] = np.inf
    return t.reshape(height, width)                        # rays have z = 1, so t is the depth


def horizon_row(T_map_cam, K):
    """First image row (float) whose centre pixel ray points below the horizon."""
    # Ray direction in the map frame for row v at the principal column.
    R = T_map_cam[:3, :3]
    fy, cy = K[1, 1], K[1, 2]
    # d_z(v) = R[2,0]*0 + R[2,1]*(v-cy)/fy + R[2,2]  -> zero crossing
    if abs(R[2, 1]) < 1e-9:
        return 0.0 if R[2, 2] < 0 else float("inf")
    return cy - fy * R[2, 2] / R[2, 1]


def view_footprint(T_map_cam, K, width, height, max_range, min_row=None, samples=24):
    """Polygon (map frame) of the floor seen by the camera, cut at max_range: bottom image
    edge, the two side edges up to the horizon, and an arc at max_range."""
    o = T_map_cam[:3, 3]
    hz = horizon_row(T_map_cam, K)
    top = max(min_row if min_row is not None else 0.0, hz + 1.0)
    if top >= height:
        return np.zeros((0, 2))
    pts = []
    vs = np.linspace(height - 0.5, top, samples)
    for u in (0.5,):
        pts += [(u, v) for v in vs]
    us = np.linspace(0.5, width - 0.5, samples)
    pts += [(u, top) for u in us]
    pts += [(width - 0.5, v) for v in vs[::-1]]
    pts += [(u, height - 0.5) for u in us[::-1]]
    uv = np.array(pts)
    d = pixel_rays(K, uv) @ T_map_cam[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / d[:, 2]
    good = (d[:, 2] < -1e-9) & (t > 0)
    p = o[None, :2] + np.where(good[:, None], t[:, None], 1e3) * d[:, :2]
    v = p - o[None, :2]
    r = np.hypot(v[:, 0], v[:, 1])
    scale = np.minimum(1.0, max_range / np.maximum(r, 1e-9))
    return o[None, :2] + v * scale[:, None]
