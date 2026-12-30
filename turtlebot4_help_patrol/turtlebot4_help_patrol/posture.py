"""Posture of a person from one camera frame (no ROS).

Geometry first: the lowest point of the person's box lies on the floor, so its pixel projected
on the floor plane gives the distance d (ground_projection); the top of the box is then at a
height of about h_top = height of the point on the top pixel's ray that is d away horizontally.
    lying on the floor   h_top < ~0.55 m
    sitting on the floor ~0.55 - 1.05 m
    standing / chair     > ~1.05 m
A box whose top touches the image border is truncated: h_top is only a lower bound (the low
camera cuts standing people at the hips below ~2 m). A learned detector (sim + real images)
can replace or be fused with these rules (people_perception: posture_model).
"""
import math

import numpy as np

from . import ground_projection as gp

POSTURES = ("normal", "sitting_floor", "lying_floor")
LIE_MAX, SIT_MAX = 0.55, 1.05
BODY_LEN, BODY_WID = 1.7, 0.4          # a person lying on the floor, seen from above [m]
# box bottom this far above the camera's horizontal: not on the floor (a body on the floor within 6 m is at
# least 1.8 deg below it). Demo v4: a standing person 5.2 m away, legs hidden by a suitcase 2.4 m away, box
# bottom 1.8 deg above it; the LiDAR range (the suitcase) made her "sitting on the floor" (was 2.0 deg)
RAISED_MIN = math.radians(0.5)


def box_geometry(bbox, K, T_map_cam, image_size, lidar_range=None):
    """Distance, floor point and top height of a person box (x0, y0, x1, y1) [px].

    Returns dict(dist, x, y, top_height, truncated, from_lidar) or None when the box bottom is
    above the horizon and no LiDAR range is given."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    w, h = image_size
    uc = 0.5 * (x0 + x1)
    o = T_map_cam[:3, 3]
    p, ok = gp.project_to_ground(T_map_cam, K, [[uc, min(y1, h - 0.5)]])
    from_lidar = False
    if ok[0]:
        dist = float(math.hypot(p[0, 0] - o[0], p[0, 1] - o[1]))
        # feet cut by the image bottom: the LiDAR ray (body at 0.14 m) gives the distance. Not when
        # the feet are visible: the ray may hit a door frame or furniture in front of the person.
        if lidar_range is not None and y1 >= h - 1:
            dist, from_lidar = float(lidar_range), True
    elif lidar_range is not None:
        dist, from_lidar = float(lidar_range), True
    else:
        return None
    # floor point and top height along the rays of the bottom / top pixels, dist away horizontally
    ray = gp.pixel_rays(K, [[uc, y1]]) @ T_map_cam[:3, :3].T
    hr = math.hypot(ray[0, 0], ray[0, 1]) or 1e-9
    fx, fy = o[0] + ray[0, 0] / hr * dist, o[1] + ray[0, 1] / hr * dist
    top = gp.pixel_rays(K, [[uc, max(y0, 0.0)]]) @ T_map_cam[:3, :3].T
    ht = math.hypot(top[0, 0], top[0, 1]) or 1e-9
    top_height = float(o[2] + top[0, 2] / ht * dist)
    return {"dist": dist, "x": float(fx), "y": float(fy), "top_height": top_height,
            "truncated": bool(y0 <= 2.0), "from_lidar": from_lidar,
            "dir": (float(ray[0, 0] / hr), float(ray[0, 1] / hr)),
            # elevation of the ray through the lowest pixel of the box (> 0: above the camera)
            "bottom_elev": float(math.atan2(ray[0, 2], hr)), "cut_bottom": bool(y1 >= h - 1)}


def upright_close(bbox, g, near=0.9, ratio=1.6):
    """Within `near` metres the low camera sees only the legs of someone standing: a box cut by the top
    of the image (top within a few pixels of it) and much taller than wide. Someone sitting on the floor that close is about as wide
    as tall (<= 1.45 for a 0.4 m wide body); a body lying on the floor is wider than tall."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return bool(y0 <= 8.0 and g["dist"] <= near and (y1 - y0) > ratio * max(1.0, x1 - x0))


def raised(g):
    """The lowest point of the person is clearly higher than the camera (0.19 m): someone lying on
    a bed or a trolley, not on the floor. Not decidable when the image bottom cuts the box."""
    return g["bottom_elev"] > RAISED_MIN and not g["cut_bottom"]


def lying_centre_offset(bbox, K, dist, image_w, near_max=1.0):
    """How far behind the box bottom the middle of a person lying on the floor is, along the viewing
    ray [m]. Closer than near_max the low camera sees only the nearest part of the body (feet or
    head) and the box bottom is that end: a body BODY_LEN x BODY_WID spans BODY_LEN across the image
    seen side-on (middle 0.2 m further) and BODY_WID end-on (middle 0.85 m further), so the width of
    the box at `dist` gives the angle between body and ray. Further away the whole body is in view
    and the floor point of the box bottom was already within ~0.3 m of the middle in the logged
    runs (a 0.85 m shift overshot): 0."""
    if dist > near_max:
        return 0.0
    x0, x1 = float(bbox[0]), float(bbox[2])
    lat = dist * (x1 - x0) / float(K[0, 0])
    s = min(1.0, max(0.0, (lat - BODY_WID) / (BODY_LEN - BODY_WID)))
    off = 0.5 * (BODY_LEN * math.sqrt(1.0 - s * s) + BODY_WID * s)
    if x0 <= 2.0 or x1 >= image_w - 2.0:            # cut by the image side: the width is a lower bound
        off = min(off, 0.5)
    return off


def _sig(x, k=12.0):
    return 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, -k * x))))


def geometry_probs(top_height, truncated, aspect=None):
    """Soft scores (normal, sitting_floor, lying_floor) from the top height [m]."""
    if truncated:
        # the person goes above the image top: at least as tall as the visible part
        if top_height >= 0.9:
            return np.array([0.9, 0.08, 0.02])
        return np.array([0.4, 0.4, 0.2])               # very close and cut: undecided
    p_lie = _sig(LIE_MAX - top_height)
    p_norm = _sig(top_height - SIT_MAX)
    p_sit = max(0.0, 1.0 - p_lie - p_norm)
    if aspect is not None and aspect > 1.6:             # a wide box: more likely lying than sitting
        p_lie, p_sit = p_lie + 0.5 * p_sit, 0.5 * p_sit
    v = np.array([p_norm, p_sit, p_lie]) + 1e-3
    return v / v.sum()


def fuse(geom, learned, w_learned=0.6):
    """Weighted combination of rule scores and detector class scores."""
    if learned is None:
        return geom
    v = (1 - w_learned) * np.asarray(geom) + w_learned * np.asarray(learned)
    return v / v.sum()


def decide(probs):
    i = int(np.argmax(probs))
    return POSTURES[i], float(probs[i])
