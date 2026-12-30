"""People and look-alike objects for the simulation (no ROS).

People are Gazebo Fuel models (OpenRobotics, downloaded once into ~/.ignition/fuel). A person on
the floor is a standing model rotated to lie down (the Fuel catalogue has no lying textured
person), or "Rescue Randy Sitting" for sitting on the floor. The height offset that puts a
rotated model on the floor comes from config/people_calib.yaml (tools/gen_people_dataset.py
--calibrate measures it with the depth camera).

Posture classes (detector and ground truth):
    0 normal        standing, walking, sitting in a wheelchair, lying in a bed
    1 sitting_floor sitting on the floor
    2 lying_floor   lying on the floor
"""
import math
import os

import numpy as np
import yaml

FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"
POSTURES = ("normal", "sitting_floor", "lying_floor")
HELP_POSTURES = ("sitting_floor", "lying_floor")

# model name -> (height [m], usable lying, usable as normal)
STANDING = ["Standing person", "Walking person", "Casual female", "MaleVisitorOnPhone",
            "FemaleVisitor", "Scrubs", "OpScrubs"]
NORMAL_SEATED = ["PatientWheelChair", "TrolleyBedPatient"]
SITTING_FLOOR = ["Rescue Randy Sitting"]
LYING_SOURCES = STANDING + ["Rescue Randy"]          # Randy is a T-pose mannequin: lying only
# rotation that lays each kind down: Fuel people stand along +z; roll +-90 deg puts them on the
# back or the front, pitch -90 deg for Randy (modelled facing +x)
LIE_ROT = {"Rescue Randy": (0.0, -math.pi / 2)}
BODY_LEN = 1.75                                      # metres, for ground-truth segments


def uri(model):
    return FUEL + model.replace(" ", "%20")


def load_calib(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def lying_rotation(model, side=1):
    r, p = LIE_ROT.get(model, (side * math.pi / 2, 0.0))
    return r, p


# half length / half width (model frame x / y) of the furniture under a seated person: mesh bounding
# boxes (the wheelchair's collision mesh is turned by 90 deg from its visual one, so a square)
FOOTPRINT = {"TrolleyBedPatient": (1.19, 0.51), "PatientWheelChair": (0.57, 0.57)}


def footprint_points(person, step=0.2):
    """Floor points covering the bed or wheelchair under a seated person; the centre point otherwise."""
    x, y, yw = person["pose"][0], person["pose"][1], person["pose"][5]
    hl, hw = FOOTPRINT.get(person["model"], (0.0, 0.0)) if person["posture"] == "normal" else (0.0, 0.0)
    c, s = math.cos(yw), math.sin(yw)
    us = np.linspace(-hl, hl, max(1, int(math.ceil(2 * hl / step)) + 1))
    vs = np.linspace(-hw, hw, max(1, int(math.ceil(2 * hw / step)) + 1))
    return [(x + u * c - v * s, y + u * s + v * c) for u in us for v in vs]


def make_person(rng, posture, name, x, y, yaw=None, model=None, calib=None, side=None):
    """A person dict: model, posture, pose (x, y, z, roll, pitch, yaw) of the model frame."""
    yaw = float(rng.uniform(-math.pi, math.pi)) if yaw is None else float(yaw)
    calib = calib or {}
    if posture == "normal":
        model = model or str(rng.choice(STANDING + NORMAL_SEATED, p=_normal_p()))
        pose = (x, y, 0.0, 0.0, 0.0, yaw)
    elif posture == "sitting_floor":
        model = model or SITTING_FLOOR[0]
        pose = (x, y, 0.0, 0.0, 0.0, yaw)
    elif posture == "lying_floor":
        model = model or str(rng.choice(LYING_SOURCES))
        side = side if side in (1, -1) else (1 if model in LIE_ROT or rng.random() < 0.5 else -1)
        r, p = lying_rotation(model, side)
        key = f"{model}|{side}"
        z = float(calib.get(key, 0.13))
        pose = (x, y, z, r, p, yaw)
    else:
        raise ValueError(posture)
    return {"name": name, "model": model, "posture": posture, "pose": [float(v) for v in pose],
            "side": int(side) if posture == "lying_floor" else 0}


def _normal_p():
    n = len(STANDING) + len(NORMAL_SEATED)
    p = np.full(n, 1.0)
    p[len(STANDING):] = 2.0                          # seated people are rarer in the list: weight them
    return p / p.sum()


def rot_matrix(r, p, yw):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(yw), math.sin(yw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def body_segment(person):
    """Floor segment (2 x 2) from the feet to the head of a lying person, or the point (twice)
    under a standing/sitting one: used to assign depth pixels and for ground truth."""
    x, y, z, r, p, yw = person["pose"]
    if person["posture"] != "lying_floor":
        return np.array([[x, y], [x, y]])
    head = rot_matrix(r, p, yw) @ np.array([0.0, 0.0, BODY_LEN])
    return np.array([[x, y], [x + head[0], y + head[1]]])


def person_center(person):
    s = body_segment(person)
    return s.mean(axis=0)


def include_sdf(person, static=True):
    x, y, z, r, p, yw = person["pose"]
    return (f'<include><uri>{uri(person["model"])}</uri><name>{person["name"]}</name>'
            f'<pose>{x:.4f} {y:.4f} {z:.4f} {r:.4f} {p:.4f} {yw:.4f}</pose>'
            f'<static>{"true" if static else "false"}</static></include>')


def group_sdf(model_name, people):
    """One static model holding several people (one set_pose moves them all), no nesting."""
    return flat_people_sdf(model_name, people)


def person_sdf(model_name, person):
    return flat_people_sdf(model_name, [person])


# ----------------------------------------------------------------------------- look-alike objects
DECOY_KINDS = ("suitcase", "blanket", "coat", "bag", "box", "pillow")


def make_decoy(rng, kind, name, x, y, yaw=None):
    """Things on the floor that are not people: low blobs the size of a body (blanket, sleeping
    bag), coats, bags, boxes, pillows, a suitcase (Fuel)."""
    from . import sim_assets as sa
    yaw = float(rng.uniform(-math.pi, math.pi)) if yaw is None else float(yaw)
    d = {"name": name, "kind": kind, "x": float(x), "y": float(y), "yaw": yaw}
    cloth = [[0.25, 0.30, 0.45], [0.55, 0.20, 0.20], [0.30, 0.45, 0.30], [0.20, 0.20, 0.22], [0.65, 0.60, 0.50],
             [0.45, 0.35, 0.55]]
    if kind == "suitcase":
        d["fuel"] = "Suitcase1"
    elif kind == "blanket":
        d["poly"] = sa.blob_polygon(rng, rng.uniform(0.35, 0.6), rng.uniform(1.6, 2.6)).tolist()
        d["height"] = float(rng.uniform(0.06, 0.25))
        d["rgb"] = list(cloth[int(rng.integers(len(cloth)))])
    elif kind == "coat":
        d["poly"] = sa.blob_polygon(rng, rng.uniform(0.25, 0.4), rng.uniform(1.0, 1.6)).tolist()
        d["height"] = float(rng.uniform(0.04, 0.1))
        d["rgb"] = list(cloth[int(rng.integers(len(cloth)))])
    elif kind == "bag":
        d["box"] = [float(rng.uniform(0.3, 0.5)), float(rng.uniform(0.2, 0.3)), float(rng.uniform(0.3, 0.5))]
        d["rgb"] = list(cloth[int(rng.integers(len(cloth)))])
    elif kind == "box":
        s = float(rng.uniform(0.3, 0.6))
        d["box"] = [s, float(rng.uniform(0.3, 0.6)), float(rng.uniform(0.25, 0.5))]
        d["rgb"] = [0.65, 0.50, 0.33]
    elif kind == "pillow":
        d["box"] = [float(rng.uniform(0.45, 0.65)), float(rng.uniform(0.3, 0.45)), 0.12]
        d["rgb"] = [0.92, 0.92, 0.95]
    else:
        raise ValueError(kind)
    return d


def write_prism_obj(path, poly, height, mtl=None):
    """Closed prism over a star-shaped outline (a low soft heap on the floor)."""
    poly = np.asarray(poly, float)
    if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) < 0:
        poly = poly[::-1]
    n = len(poly)
    c = poly.mean(0)
    with open(path, "w") as f:
        if mtl:
            f.write(f"mtllib {os.path.basename(mtl)}\nusemtl m\n")
        f.write(f"v {c[0]:.4f} {c[1]:.4f} {height:.4f}\n")
        for p in poly:                                   # top ring, slightly lower at the rim
            f.write(f"v {p[0]:.4f} {p[1]:.4f} {0.6 * height:.4f}\n")
        for p in poly:                                   # bottom ring
            f.write(f"v {p[0]:.4f} {p[1]:.4f} 0.0005\n")
        f.write("vn 0 0 1\n")
        for i in range(n):
            a, b = 2 + i, 2 + (i + 1) % n
            f.write(f"f 1//1 {a}//1 {b}//1\n")
            a2, b2 = a + n, b + n
            f.write(f"f {a} {a2} {b2}\nf {a} {b2} {b}\n")


# cloth on the floor: the robot drives over it. As rigid 4-12 cm meshes (below the LiDAR plane, 0.139 m)
# they stopped the robot like a kerb that no sensor sees: visual only (the camera still sees them)
SOFT_DECOYS = ("blanket", "coat", "pillow")


def decoy_link_sdf(d, mesh_dir):
    if "fuel" in d:
        return None
    x, y, yw = d["x"], d["y"], d["yaw"]
    rgb = " ".join(f"{c:.3f}" for c in d["rgb"])
    amb = " ".join(f"{0.7 * c:.3f}" for c in d["rgb"])
    mat = f"<material><ambient>{amb} 1</ambient><diffuse>{rgb} 1</diffuse><specular>0 0 0 1</specular></material>"
    if "box" in d:
        sx, sy, sz = d["box"]
        geo = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
        coll = "" if d["kind"] in SOFT_DECOYS else f'<collision name="c">{geo}</collision>'
        return (f'<link name="{d["name"]}"><pose>{x:.3f} {y:.3f} {sz / 2:.3f} 0 0 {yw:.3f}</pose>'
                f'{coll}<visual name="v">{geo}{mat}</visual></link>')
    os.makedirs(mesh_dir, exist_ok=True)
    obj = os.path.join(mesh_dir, f"{d['name']}.obj")
    mtl = os.path.join(mesh_dir, f"{d['name']}.mtl")
    with open(mtl, "w") as f:
        f.write("newmtl m\nKa {0} {1} {2}\nKd {0} {1} {2}\nKs 0 0 0\nNs 1\n".format(*[f"{c:.3f}" for c in d["rgb"]]))
    write_prism_obj(obj, d["poly"], d["height"], mtl)
    geo = f"<geometry><mesh><uri>file://{os.path.abspath(obj)}</uri></mesh></geometry>"
    coll = "" if d["kind"] in SOFT_DECOYS else f'<collision name="c">{geo}</collision>'
    return (f'<link name="{d["name"]}"><pose>{x:.3f} {y:.3f} 0 0 0 {yw:.3f}</pose>'
            f'{coll}<visual name="v">{geo}</visual></link>')


def decoys_sdf(model_name, decoys, mesh_dir):
    links = [decoy_link_sdf(d, mesh_dir) for d in decoys]
    fuel = [{"name": d["name"], "model": d["fuel"], "pose": [d["x"], d["y"], 0.0, 0.0, 0.0, d["yaw"]]}
            for d in decoys if "fuel" in d]
    flat = flat_people_sdf("x", fuel)
    inner = flat[flat.index("<static>true</static>") + len("<static>true</static>"):flat.rindex("</model>")]
    return (f'<?xml version="1.0"?><sdf version="1.8"><model name="{model_name}"><static>true</static>'
            f'{"".join(link for link in links if link)}{inner}</model></sdf>')


# ----------------------------------------------------------------------------- flat models
# Gazebo Fortress crashes (Physics: unordered_map::at) when a model with nested models is
# removed, and "Rescue Randy Sitting" itself includes another model. So people are written as
# plain links of one static model: the links of each Fuel model.sdf (from the local cache),
# their meshes pointing at the cached files, their poses composed with the person's pose.
import re  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

CACHE = os.path.expanduser("~/.ignition/fuel/fuel.gazebosim.org")


def _cache_dir(owner, name):
    d = os.path.join(CACHE, owner.lower(), "models", name.lower().replace(" ", "%20"))
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Fuel model not in cache: {d} (ign fuel download -u {uri(name)})")
    v = max(os.listdir(d), key=lambda s: int(s) if s.isdigit() else -1)
    return os.path.join(d, v)


def _local_uri(u, model_dir):
    m = re.match(r"https?://fuel\.[^/]+/1\.0/([^/]+)/models/([^/]+)/(\d+|tip)/files/(.*)", u)
    if m:
        d = _cache_dir(m.group(1), m.group(2).replace("%20", " "))
        return os.path.join(d, m.group(4))
    if u.startswith("model://"):
        name, rest = u[len("model://"):].split("/", 1)
        return os.path.join(_cache_dir("openrobotics", name), rest)
    if "://" not in u:
        return os.path.join(model_dir, u)          # plain path: the cache folders contain "%20"
    return u


def _pose_T(vals):
    x, y, z, r, p, yw = (list(vals) + [0.0] * 6)[:6]
    T = np.eye(4)
    T[:3, :3] = rot_matrix(r, p, yw)
    T[:3, 3] = (x, y, z)
    return T


def _T_pose(T):
    R = T[:3, :3]
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return [T[0, 3], T[1, 3], T[2, 3], roll, pitch, yaw]


_LINKS = {}


def fuel_links(model):
    """(link pose T, link xml text template) of a cached Fuel model; plugins and nested
    includes dropped, mesh URIs made local."""
    if model in _LINKS:
        return _LINKS[model]
    d = _cache_dir("openrobotics", model)
    root = ET.parse(os.path.join(d, "model.sdf")).getroot()
    mdl = root.find("model")
    out = []
    for link in mdl.findall("link"):
        pose = link.find("pose")
        T = _pose_T([float(v) for v in pose.text.split()]) if pose is not None and pose.text else np.eye(4)
        if pose is not None:
            link.remove(pose)
        for tag in ("sensor", "inertial"):
            for e in link.findall(tag):
                link.remove(e)
        for parent in link.iter():
            for e in list(parent):
                if e.tag == "plugin":
                    parent.remove(e)
        for u in link.iter("uri"):
            u.text = _local_uri(u.text.strip(), d)
        out.append((T, link))
    _LINKS[model] = out
    return out


def thin_plate(collision, thick=0.03):
    """A collision box at most `thick` thick: the invisible floor plate under some Fuel people ("Standing
    person", "Walking person": 2 cm). Neither the camera nor the LiDAR sees it; the robot climbs its edge
    and gets stuck (TN3 v8s), and turned with a lying person it becomes an invisible board."""
    size = collision.find("geometry/box/size")
    return size is not None and min(float(v) for v in size.text.split()) <= thick


def flat_people_sdf(model_name, people):
    links = []
    for p in people:
        Tp = _pose_T(p["pose"])
        for i, (Tl, link) in enumerate(fuel_links(p["model"])):
            el = ET.fromstring(ET.tostring(link))
            el.set("name", f"{p['name']}_{i}")
            for c in list(el.findall("collision")):
                if thin_plate(c):
                    el.remove(c)
            pose = ET.Element("pose")
            pose.text = " ".join(f"{v:.5f}" for v in _T_pose(Tp @ Tl))
            el.insert(0, pose)
            links.append(ET.tostring(el, encoding="unicode"))
    return (f'<?xml version="1.0"?><sdf version="1.8"><model name="{model_name}"><static>true</static>'
            f'{"".join(links)}</model></sdf>')
