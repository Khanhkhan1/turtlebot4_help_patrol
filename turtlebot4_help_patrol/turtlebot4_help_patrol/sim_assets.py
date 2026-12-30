"""Procedural simulation assets (no ROS): floor textures, hazard meshes and SDF snippets.

Hazards are visual-only (no <collision>): the LiDAR plane (0.139 m), bumper and cliff
sensors cannot sense them, so the camera is the only sensor that sees them.

A hazard is a dict:
    {"name": "H1", "cls": "oil" | "water" | "cable" | "decoy_<kind>",
     "x": .., "y": .., "yaw": ..,                    # pose of the local frame in the world
     "poly": [[x, y], ...]                            # outline in the local frame (flat items)
     "line": [[x, y], ...], "radius": r              # centre line (cables)
     "z": height of the top surface, "rgba": [...], "specular": [...], "transparency": t}
and world_polygon(h) gives its floor outline in world coordinates (used for labels and
ground truth).
"""
import math
import os

import cv2
import numpy as np

HAZARD_CLASSES = ("oil", "water", "cable")
DECOY_KINDS = ("mat", "tape", "paper", "stain", "drain", "patch")
FLOOR_KINDS = ("concrete", "tiles", "epoxy", "wood", "carpet", "checker")

# Heights of the flat items above the floor [m] (layered, no z-fighting at the camera's
# grazing angle: 1 mm at 2 m is still several cm of depth along the ray).
Z_OVERLAY, Z_SCENE_FLOOR, Z_DECOY, Z_SPILL = 0.001, 0.002, 0.003, 0.004


# ----------------------------------------------------------------------------- textures
def tile_noise(rng, size, cells):
    """Tileable value noise in [0, 1], `cells` lattice cells across `size` pixels."""
    g = rng.random((cells, cells)).astype(np.float32)
    g = np.pad(g, 2, mode="wrap")
    s = size / cells
    big = cv2.resize(g, (int(round(g.shape[1] * s)), int(round(g.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    o = int(round(2 * s))
    return np.clip(big[o:o + size, o:o + size], 0, 1)


def fbm(rng, size, base_cells=4, octaves=5, gain=0.5):
    out, amp, total = np.zeros((size, size), np.float32), 1.0, 0.0
    for i in range(octaves):
        cells = min(base_cells * 2 ** i, size // 2)
        out += amp * tile_noise(rng, size, cells)
        total += amp
        amp *= gain
    return out / total


def _tone(rgb, img_gray, strength):
    """Colour image from a base RGB colour (0..1) modulated by a gray pattern."""
    rgb = np.asarray(rgb, np.float32).reshape(1, 1, 3)
    m = 1.0 + strength * (img_gray[..., None] - 0.5) * 2.0
    return np.clip(rgb * m, 0, 1)


def make_floor_texture(kind, rng, size=1024):
    """Returns (BGR uint8 image, metres covered by one texture tile)."""
    n = fbm(rng, size, 4, 6)
    if kind == "concrete":
        base = np.array([0.55, 0.55, 0.53]) * rng.uniform(0.8, 1.2) + rng.uniform(-0.03, 0.03, 3)
        img = _tone(base, n, 0.18)
        stains = fbm(rng, size, 2, 3)
        img *= (1 - 0.18 * np.clip((stains - 0.55) * 4, 0, 1))[..., None]
        speck = rng.random((size, size)) < 0.004
        img[speck] *= rng.uniform(0.55, 1.35)
        img[:3, :] *= 0.7   # saw-cut joint every tile (2 m)
        img[:, :3] *= 0.7
        metres = 2.0
    elif kind == "tiles":
        per = int(rng.choice([2, 3, 4]))        # tiles per texture side
        metres = per * float(rng.choice([0.3, 0.4, 0.5, 0.6]))
        base = np.array(rng.choice([[0.80, 0.78, 0.72], [0.70, 0.70, 0.70], [0.82, 0.80, 0.78], [0.60, 0.55, 0.50]]))
        img = _tone(base, n, 0.08)
        t = size // per
        for i in range(per):
            for j in range(per):
                img[i * t:(i + 1) * t, j * t:(j + 1) * t] *= rng.uniform(0.93, 1.05)
        g = max(2, size // 300)
        for k in range(per):
            img[k * t:k * t + g, :] = img[k * t:k * t + g, :] * 0.6
            img[:, k * t:k * t + g] = img[:, k * t:k * t + g] * 0.6
    elif kind == "epoxy":
        base = np.array(rng.choice([[0.45, 0.55, 0.45], [0.55, 0.58, 0.60], [0.40, 0.45, 0.55], [0.62, 0.62, 0.60]]))
        img = _tone(base, fbm(rng, size, 2, 4), 0.06)
        scuff = fbm(rng, size, 8, 3) > 0.68
        img[scuff] *= 0.92
        metres = 3.0
    elif kind == "wood":
        base = np.array(rng.choice([[0.62, 0.45, 0.30], [0.72, 0.58, 0.42], [0.50, 0.38, 0.28]]))
        grain = cv2.resize(rng.random((size // 64, 8)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        img = _tone(base, 0.6 * grain + 0.4 * n, 0.25)
        planks = 8
        w = size // planks
        for p in range(planks):
            img[:, p * w:(p + 1) * w] *= rng.uniform(0.85, 1.12)
            img[:, p * w:p * w + 2] *= 0.6
            cut = int(rng.integers(0, size))
            img[cut:cut + 2, p * w:(p + 1) * w] *= 0.6
        metres = 1.6
    elif kind == "carpet":
        base = np.array(rng.choice([[0.25, 0.27, 0.30], [0.30, 0.25, 0.22], [0.22, 0.26, 0.34], [0.35, 0.35, 0.33]]))
        hf = rng.random((size, size)).astype(np.float32)
        img = _tone(base, 0.5 * hf + 0.5 * n, 0.35)
        t = size // 2
        img[:t, :t] *= 0.94
        img[t:, t:] *= 0.94
        metres = 1.0
    elif kind == "checker":
        per = 4
        a, b = (np.array([0.85, 0.85, 0.82]), np.array(rng.choice([[0.15, 0.15, 0.15], [0.55, 0.45, 0.35], [0.4, 0.45, 0.5]])))
        t = size // per
        yy, xx = np.mgrid[0:size, 0:size]
        chk = ((yy // t + xx // t) % 2).astype(bool)
        img = np.where(chk[..., None], _tone(a, n, 0.06), _tone(b, n, 0.1))
        metres = per * 0.3
    else:
        raise ValueError(kind)
    bgr = (np.clip(img, 0, 1)[..., ::-1] * 255).astype(np.uint8)
    return bgr, metres


# ----------------------------------------------------------------------------- shapes
def blob_polygon(rng, radius, elongation=1.0, n=40):
    """Star-shaped random outline (CCW) centred at the origin, mean radius `radius`."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.ones(n)
    for k in range(2, 7):
        r += rng.uniform(0, 0.28 / k ** 0.7) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
    r = np.clip(r, 0.45, None)
    return np.stack([radius * elongation * r * np.cos(th), radius / elongation * r * np.sin(th)], 1)


def rect_polygon(w, h, corner=0.0):
    if corner <= 0:
        return np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    pts = []
    for cx, cy, a0 in ((w / 2 - corner, -h / 2 + corner, -90), (w / 2 - corner, h / 2 - corner, 0),
                       (-w / 2 + corner, h / 2 - corner, 90), (-w / 2 + corner, -h / 2 + corner, 180)):
        for a in np.radians(np.linspace(a0, a0 + 90, 5)):
            pts.append([cx + corner * math.cos(a), cy + corner * math.sin(a)])
    return np.array(pts)


def cable_line(rng, length, step=0.02):
    """Smooth random centre line of a cable lying on the floor, centred at the origin."""
    n = max(4, int(length / step))
    curv = cv2.resize(rng.normal(0, 1, (max(2, n // 12), 1)).astype(np.float32), (1, n),
                      interpolation=cv2.INTER_CUBIC).ravel() * rng.uniform(1.0, 4.0)
    heading = np.cumsum(curv * step)
    pts = np.zeros((n, 2))
    for i in range(1, n):
        pts[i] = pts[i - 1] + step * np.array([math.cos(heading[i]), math.sin(heading[i])])
    return pts - pts.mean(0)


def band_polygon(line, half_width):
    """Outline of a band of half width `half_width` around a polyline."""
    line = np.asarray(line, float)
    d = np.gradient(line, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    return np.vstack([line + nrm * half_width, (line - nrm * half_width)[::-1]])


def to_world(h, pts):
    c, s = math.cos(h["yaw"]), math.sin(h["yaw"])
    pts = np.asarray(pts, float)
    return np.stack([h["x"] + c * pts[:, 0] - s * pts[:, 1], h["y"] + s * pts[:, 0] + c * pts[:, 1]], 1)


def world_polygon(h):
    if "line" in h:
        return to_world(h, band_polygon(h["line"], h["radius"]))
    return to_world(h, h["poly"])


def polygon_area(p):
    p = np.asarray(p, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


# ----------------------------------------------------------------------------- hazards
def make_hazard(cls, rng, name, x, y, yaw=None, size=None):
    yaw = rng.uniform(-np.pi, np.pi) if yaw is None else yaw
    h = {"name": name, "cls": cls, "x": float(x), "y": float(y), "yaw": float(yaw)}
    if cls == "oil":
        r = size or rng.uniform(0.12, 0.32)
        h["poly"] = blob_polygon(rng, r, rng.uniform(1.0, 1.7)).tolist()
        dark = rng.uniform(0.02, 0.10)
        tint = rng.choice([[1.0, 0.8, 0.5], [1.0, 1.0, 1.0], [0.9, 0.85, 0.7], [1.0, 0.7, 0.4]])
        h["rgba"] = [dark * tint[0], dark * tint[1], dark * tint[2], 1.0]
        h["specular"] = [rng.uniform(0.25, 0.6)] * 3 + [1.0]
        h["transparency"] = float(rng.uniform(0.0, 0.15))
        h["shininess"] = float(rng.uniform(20, 80))
        h["z"] = Z_SPILL
    elif cls == "water":
        r = size or rng.uniform(0.15, 0.40)
        h["poly"] = blob_polygon(rng, r, rng.uniform(1.0, 1.8)).tolist()
        # Water shows as a darker wet patch or as a light sheen (no reflections in ogre1).
        # (a specular term with a low exponent adds up over the six lights and turns white)
        if rng.random() < 0.6:
            tone = rng.uniform(0.3, 0.5)
            h["transparency"] = float(rng.uniform(0.5, 0.7))
            h["specular"] = [rng.uniform(0.3, 0.6)] * 3 + [1.0]
        else:
            tone = rng.uniform(0.85, 1.0)
            h["transparency"] = float(rng.uniform(0.55, 0.72))
            h["specular"] = [rng.uniform(0.6, 1.0)] * 3 + [1.0]
        h["rgba"] = [tone * rng.uniform(0.8, 0.95), tone * rng.uniform(0.9, 0.98), tone, 1.0]
        h["shininess"] = float(rng.uniform(25, 80))
        h["z"] = Z_SPILL
    elif cls == "cable":
        length = size or rng.uniform(0.6, 1.8)
        h["line"] = cable_line(rng, length).tolist()
        h["radius"] = float(rng.uniform(0.003, 0.008))
        col = rng.choice([[0.05, 0.05, 0.05], [0.15, 0.15, 0.15], [0.9, 0.9, 0.9], [0.9, 0.45, 0.05],
                          [0.1, 0.2, 0.7], [0.75, 0.1, 0.1], [0.9, 0.8, 0.1]])
        h["rgba"] = list(col) + [1.0]
        h["specular"] = [0.3, 0.3, 0.3, 1.0]
        h["shininess"] = 30.0
        h["transparency"] = 0.0
        h["z"] = 2 * h["radius"]
    else:
        raise ValueError(cls)
    return h


def make_decoy(kind, rng, name, x, y, yaw=None):
    """Flat things on the floor that are NOT hazards (dark mats, tape, paper, dry stains...)."""
    yaw = rng.uniform(-np.pi, np.pi) if yaw is None else yaw
    h = {"name": name, "cls": "decoy_" + kind, "x": float(x), "y": float(y), "yaw": float(yaw),
         "transparency": 0.0, "z": Z_DECOY, "specular": [0.0, 0.0, 0.0, 1.0], "shininess": 1.0}
    if kind == "mat":
        w, l = rng.uniform(0.5, 1.2), rng.uniform(0.4, 0.9)
        h["poly"] = rect_polygon(w, l, rng.uniform(0, 0.06)).tolist()
        g = rng.uniform(0.04, 0.18)
        h["rgba"] = [g, g * rng.uniform(0.9, 1.1), g * rng.uniform(0.9, 1.3), 1]
    elif kind == "tape":
        h["poly"] = rect_polygon(rng.uniform(0.8, 3.0), rng.uniform(0.04, 0.10)).tolist()
        h["rgba"] = list(rng.choice([[0.95, 0.8, 0.05], [0.95, 0.95, 0.95], [0.85, 0.1, 0.1], [0.1, 0.5, 0.15]])) + [1]
    elif kind == "paper":
        h["poly"] = rect_polygon(rng.uniform(0.2, 0.42), rng.uniform(0.2, 0.3)).tolist()
        h["rgba"] = list(rng.choice([[0.95, 0.95, 0.93], [0.75, 0.6, 0.42]])) + [1]
    elif kind == "stain":       # dry worn patch: darker but matte
        h["poly"] = blob_polygon(rng, rng.uniform(0.15, 0.4), rng.uniform(1, 1.6)).tolist()
        g = rng.uniform(0.25, 0.42)
        h["rgba"] = [g, g * 0.97, g * 0.92, 1]
    elif kind == "drain":
        s = rng.uniform(0.18, 0.32)
        if rng.random() < 0.5:
            h["poly"] = rect_polygon(s, s, s * 0.1).tolist()
        else:
            a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            h["poly"] = (np.stack([np.cos(a), np.sin(a)], 1) * s / 2).tolist()
        g = rng.uniform(0.12, 0.3)
        h["rgba"] = [g, g, g, 1]
        h["specular"] = [0.1, 0.1, 0.1, 1]
        h["shininess"] = 40.0
    elif kind == "patch":       # lighter or tinted floor repair
        h["poly"] = rect_polygon(rng.uniform(0.4, 1.5), rng.uniform(0.4, 1.5)).tolist()
        g = rng.uniform(0.5, 0.85)
        h["rgba"] = [g, g * rng.uniform(0.95, 1.05), g * rng.uniform(0.9, 1.05), 1]
    else:
        raise ValueError(kind)
    return h


# ----------------------------------------------------------------------------- meshes (OBJ)
def _mtl_header(f, mtl):
    if mtl:
        f.write(f"mtllib {os.path.basename(mtl)}\nusemtl m\n")


def write_flat_obj(path, poly, z, mtl=None, rings=5):
    """Flat star-shaped polygon facing up, meshed as concentric rings (ogre1 lights per vertex:
    a single fan would spread the centre vertex's highlight over the whole spill)."""
    poly = np.asarray(poly, float)
    if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) < 0:
        poly = poly[::-1]   # CCW seen from above
    c = poly.mean(0)
    n = len(poly)
    with open(path, "w") as f:
        _mtl_header(f, mtl)
        f.write(f"v {c[0]:.5f} {c[1]:.5f} {z:.5f}\n")
        for k in range(1, rings + 1):
            for p in c + (poly - c) * (k / rings):
                f.write(f"v {p[0]:.5f} {p[1]:.5f} {z:.5f}\n")
        f.write("vn 0 0 1\n")
        ring = lambda k, i: 2 + (k - 1) * n + (i % n)  # noqa: E731  (1-based OBJ index)
        for i in range(n):
            f.write(f"f 1//1 {ring(1, i)}//1 {ring(1, i + 1)}//1\n")
        for k in range(1, rings):
            for i in range(n):
                a, b, c2, d = ring(k, i), ring(k, i + 1), ring(k + 1, i + 1), ring(k + 1, i)
                f.write(f"f {a}//1 {d}//1 {c2}//1\nf {a}//1 {c2}//1 {b}//1\n")


def write_tube_obj(path, line, radius, sides=8, mtl=None):
    """Tube of radius `radius` along a floor polyline, resting on the floor (centre z = radius)."""
    line = np.asarray(line, float)
    d = np.gradient(line, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    verts, norms = [], []
    for p, n2 in zip(line, nrm):
        for k in range(sides):
            a = 2 * np.pi * k / sides
            dirv = np.array([n2[0] * math.cos(a), n2[1] * math.cos(a), math.sin(a)])
            verts.append([p[0] + radius * dirv[0], p[1] + radius * dirv[1], radius + radius * dirv[2]])
            norms.append(dirv)
    with open(path, "w") as f:
        _mtl_header(f, mtl)
        for v in verts:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for v in norms:
            f.write(f"vn {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for i in range(len(line) - 1):
            for k in range(sides):
                a = i * sides + k + 1
                b = i * sides + (k + 1) % sides + 1
                c, e = a + sides, b + sides
                f.write(f"f {a}//{a} {c}//{c} {e}//{e}\nf {a}//{a} {e}//{e} {b}//{b}\n")


def write_textured_plane_obj(path, x0, y0, x1, y1, metres_per_tile, z=0.0, mtl=None):
    """Rectangle with UVs repeating every `metres_per_tile` (texture wrap)."""
    u0, v0, u1, v1 = x0 / metres_per_tile, y0 / metres_per_tile, x1 / metres_per_tile, y1 / metres_per_tile
    with open(path, "w") as f:
        if mtl:
            f.write(f"mtllib {os.path.basename(mtl)}\nusemtl floor\n")
        for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            f.write(f"v {x:.4f} {y:.4f} {z:.5f}\n")
        for (u, v) in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
            f.write(f"vt {u:.4f} {v:.4f}\n")
        f.write("vn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")


def write_mtl(path, texture_file):
    with open(path, "w") as f:
        f.write(f"newmtl floor\nKa 1 1 1\nKd 1 1 1\nKs 0.1 0.1 0.1\nNs 10\nmap_Kd {os.path.basename(texture_file)}\n")


def write_color_mtl(path, rgba, specular, shininess, transparency=0.0):
    """Material for a hazard mesh. Set in the .mtl (not in SDF <material>): Gazebo Fortress
    drops the SDF <shininess>, and a specular term with exponent 0 lights the whole surface."""
    amb = [c * 0.6 for c in rgba[:3]]
    with open(path, "w") as f:
        f.write("newmtl m\n")
        f.write("Ka {:.4f} {:.4f} {:.4f}\nKd {:.4f} {:.4f} {:.4f}\n".format(*amb, *rgba[:3]))
        f.write("Ks {:.4f} {:.4f} {:.4f}\nNs {:.1f}\n".format(*specular[:3], max(shininess, 1.0)))
        f.write(f"d {1.0 - transparency:.3f}\n")


# ----------------------------------------------------------------------------- SDF
def _vec(v):
    return " ".join(f"{float(a):.4f}" for a in v)


def visual_sdf(name, mesh_uri, rgba, specular, transparency=0.0, albedo_map=None, shininess=0.0):
    amb = [c * 0.6 for c in rgba[:3]] + [1]
    tex = f"<pbr><metal><albedo_map>{albedo_map}</albedo_map></metal></pbr>" if albedo_map else ""
    return (f'<visual name="{name}"><geometry><mesh><uri>{mesh_uri}</uri></mesh></geometry>'
            f"<material><ambient>{_vec(amb)}</ambient><diffuse>{_vec(rgba)}</diffuse>"
            f"<specular>{_vec(specular)}</specular><shininess>{shininess:.1f}</shininess>{tex}</material>"
            f"<transparency>{transparency:.3f}</transparency><cast_shadows>false</cast_shadows></visual>")


def hazard_link_sdf(h, mesh_dir):
    """Writes the item's mesh into mesh_dir and returns an SDF <link> (visual only)."""
    os.makedirs(mesh_dir, exist_ok=True)
    path = os.path.join(mesh_dir, f"{h['name']}.obj")
    mtl = os.path.join(mesh_dir, f"{h['name']}.mtl")
    write_color_mtl(mtl, h["rgba"], h["specular"], h.get("shininess", 1.0), h.get("transparency", 0.0))
    if "line" in h:
        write_tube_obj(path, h["line"], h["radius"], mtl=mtl)
    else:
        write_flat_obj(path, h["poly"], h["z"], mtl=mtl)
    vis = (f'<visual name="v"><geometry><mesh><uri>file://{os.path.abspath(path)}</uri></mesh></geometry>'
           f'<transparency>{h.get("transparency", 0.0):.3f}</transparency><cast_shadows>false</cast_shadows></visual>')
    return (f'<link name="{h["name"]}"><pose>{h["x"]:.4f} {h["y"]:.4f} 0 0 0 {h["yaw"]:.4f}</pose>'
            f"{vis}</link>")


def model_sdf(model_name, items, mesh_dir):
    links = "".join(hazard_link_sdf(h, mesh_dir) for h in items)
    return f'<?xml version="1.0"?><sdf version="1.8"><model name="{model_name}"><static>true</static>{links}</model></sdf>'
