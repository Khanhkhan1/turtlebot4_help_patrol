#!/usr/bin/env python3
"""Generates the care-home world (corridor + 5 rooms), its floor meshes/textures and the
matching occupancy map.

    python3 tools/make_world.py          # from the package root; writes worlds/, models/care_home/, maps/, config/world_layout.yaml

Walls and box furniture are rectangles in this file, so the map is rasterised exactly from the
same geometry (map frame = Gazebo world frame; AMCL starts at the spawn pose). Furniture taken
from Gazebo Fuel (chairs, sofa) is not in the map: the LiDAR sees it as obstacles.
People are not part of the world: scenarios add them (turtlebot4_help_patrol/scenario.py).
"""
import math
import os
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from turtlebot4_help_patrol import sim_assets as sa  # noqa: E402

WORLD = "care_home"
X0, X1, Y0, Y1 = -5.5, 5.5, -4.5, 4.5          # inner faces of the outer walls
WALL_T, WALL_H = 0.1, 2.4
RES = 0.05
SPAWN = (-4.6, 0.0, 0.0)
FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"

# Interior walls as segments (x0, y0, x1, y1) with door gaps already cut out.
CORRIDOR_N, CORRIDOR_S = 1.0, -1.0
WALLS = [
    # corridor north wall: doors of bedroom A (x -3.0..-2.0) and of the common room (x 0.5..2.0)
    (X0, CORRIDOR_N, -3.0, CORRIDOR_N), (-2.0, CORRIDOR_N, 0.5, CORRIDOR_N), (2.0, CORRIDOR_N, X1, CORRIDOR_N),
    # corridor south wall: doors of bedroom B (-3.0..-2.0), office (-0.5..0.5), storage (3.2..4.2)
    (X0, CORRIDOR_S, -3.0, CORRIDOR_S), (-2.0, CORRIDOR_S, -0.5, CORRIDOR_S), (0.5, CORRIDOR_S, 3.2, CORRIDOR_S),
    (4.2, CORRIDOR_S, X1, CORRIDOR_S),
    # partitions between rooms
    (-1.5, CORRIDOR_N, -1.5, Y1), (-1.5, Y0, -1.5, CORRIDOR_S), (2.0, Y0, 2.0, CORRIDOR_S),
]
ROOMS = {   # name: (x0, y0, x1, y1, floor texture, seed) - also used for patrol waypoints and reports
    "corridor": (X0, CORRIDOR_S, X1, CORRIDOR_N, "tiles", 3),
    "bedroom_a": (X0, CORRIDOR_N, -1.5, Y1, "wood", 4),
    "common_room": (-1.5, CORRIDOR_N, X1, Y1, "checker", 5),
    "bedroom_b": (X0, Y0, -1.5, CORRIDOR_S, "wood", 6),
    "office": (-1.5, Y0, 2.0, CORRIDOR_S, "carpet", 7),
    "storage": (2.0, Y0, X1, CORRIDOR_S, "concrete", 8),
}
# Box furniture (in the map): (name, cx, cy, sx, sy, height, rgb)
BOXES = [
    ("bed_b", -4.45, -3.45, 2.0, 0.95, 0.5, (0.85, 0.85, 0.90)),
    ("pillow_b", -5.25, -3.45, 0.35, 0.6, 0.62, (0.95, 0.95, 0.97)),
    ("wardrobe_b", -2.3, -4.15, 1.2, 0.6, 1.9, (0.55, 0.40, 0.28)),
    ("nightstand_a", -5.25, 2.1, 0.4, 0.4, 0.55, (0.55, 0.40, 0.28)),
    ("table_c", 2.0, 3.0, 1.2, 0.8, 0.75, (0.60, 0.45, 0.30)),
    ("cabinet_c", -1.1, 4.2, 0.6, 0.4, 1.1, (0.70, 0.70, 0.72)),
    ("desk_o", 0.25, -4.1, 1.4, 0.7, 0.75, (0.45, 0.35, 0.25)),
    ("shelf_s1", 3.75, -4.25, 3.3, 0.45, 1.8, (0.25, 0.35, 0.55)),
    ("shelf_s2", 5.25, -2.6, 0.45, 2.2, 1.8, (0.25, 0.35, 0.55)),
    ("box_s", 2.5, -3.6, 0.5, 0.5, 0.5, (0.65, 0.50, 0.33)),
]
# Fuel furniture (not in the map): (model, x, y, yaw)
FUEL_FURNITURE = [("Dining Chair", 2.0, 2.4, 1.5708), ("Dining Chair", 2.0, 3.6, -1.5708),
                  ("Dining Chair", 1.2, 3.0, 0.0), ("Sofa", 4.6, 4.0, -1.5708),
                  ("OfficeChairBlack", 0.25, -3.4, 3.1416), ("Chair", -4.8, 1.6, 0.6)]


def box_link(name, cx, cy, cz, sx, sy, sz, rgb, yaw=0.0, collide=True):
    geo = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    amb = " ".join(f"{c * 0.7:.3f}" for c in rgb)
    dif = " ".join(f"{c:.3f}" for c in rgb)
    col = f'<collision name="c">{geo}</collision>' if collide else ""
    return (f'<link name="{name}"><pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 {yaw:.3f}</pose>{col}'
            f'<visual name="v">{geo}<material><ambient>{amb} 1</ambient><diffuse>{dif} 1</diffuse>'
            f'<specular>0 0 0 1</specular></material></visual></link>')


def wall_rect(seg):
    xa, ya, xb, yb = seg
    if abs(ya - yb) < 1e-9:      # horizontal
        return min(xa, xb), ya - WALL_T / 2, max(xa, xb), ya + WALL_T / 2
    return xa - WALL_T / 2, min(ya, yb), xa + WALL_T / 2, max(ya, yb)


def lights():
    out = ['<light name="sun" type="directional"><cast_shadows>0</cast_shadows><pose>0 0 10 0 0 0</pose>'
           '<diffuse>0.6 0.6 0.58 1</diffuse><specular>0.3 0.3 0.3 1</specular>'
           '<direction>-0.3 0.2 -0.93</direction></light>']
    for name, (x0, y0, x1, y1, _, _) in ROOMS.items():
        out.append(f'<light name="lamp_{name}" type="point"><cast_shadows>0</cast_shadows>'
                   f'<pose>{(x0 + x1) / 2:.2f} {(y0 + y1) / 2:.2f} 2.3 0 0 0</pose>'
                   '<diffuse>0.35 0.35 0.33 1</diffuse><specular>0.2 0.2 0.2 1</specular>'
                   '<attenuation><range>10</range><constant>0.7</constant><linear>0.05</linear>'
                   '<quadratic>0.02</quadratic></attenuation></light>')
    return "".join(out)


def main():
    mdir = os.path.join(ROOT, "models", WORLD)
    for d in (mdir, os.path.join(ROOT, "worlds"), os.path.join(ROOT, "maps"), os.path.join(ROOT, "config")):
        os.makedirs(d, exist_ok=True)

    # floors: one textured rectangle per room (rooms share wall lines, no overlap)
    floor_vis = []
    for k, (name, (x0, y0, x1, y1, kind, seed)) in enumerate(ROOMS.items()):
        tex, metres = sa.make_floor_texture(kind, np.random.default_rng(seed))
        cv2.imwrite(os.path.join(mdir, f"floor_{name}.jpg"), tex, [cv2.IMWRITE_JPEG_QUALITY, 88])
        mtl = os.path.join(mdir, f"floor_{name}.mtl")
        with open(mtl, "w") as f:
            f.write(f"newmtl floor\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nNs 1\nmap_Kd floor_{name}.jpg\n")
        sa.write_textured_plane_obj(os.path.join(mdir, f"floor_{name}.obj"), x0, y0, x1, y1, metres, 0.0, mtl=mtl)
        floor_vis.append(f'<visual name="floor_{name}"><geometry><mesh><uri>model://{WORLD}/floor_{name}.obj</uri>'
                         '</mesh></geometry></visual>')

    wall_rgb, skirt_rgb = (0.86, 0.84, 0.78), (0.35, 0.33, 0.32)
    walls = []
    outer = [(X0 - WALL_T, Y1, X1 + WALL_T, Y1 + WALL_T), (X0 - WALL_T, Y0 - WALL_T, X1 + WALL_T, Y0),
             (X1, Y0, X1 + WALL_T, Y1), (X0 - WALL_T, Y0, X0, Y1)]
    rects = outer + [wall_rect(s) for s in WALLS]
    for i, (a, b, c, d) in enumerate(rects):
        walls.append(box_link(f"wall_{i}", (a + c) / 2, (b + d) / 2, WALL_H / 2, c - a, d - b, WALL_H, wall_rgb))
        walls.append(box_link(f"skirt_{i}", (a + c) / 2, (b + d) / 2, 0.05, c - a + 0.02, d - b + 0.02, 0.1,
                              skirt_rgb, collide=False))
    boxes = [box_link(n, x, y, h / 2, sx, sy, h, rgb) for (n, x, y, sx, sy, h, rgb) in BOXES]
    fuel = "".join(f'<include><uri>{FUEL}{m.replace(" ", "%20")}</uri><name>furn_{i}</name>'
                   f'<pose>{x} {y} 0 0 0 {yaw}</pose><static>true</static></include>'
                   for i, (m, x, y, yaw) in enumerate(FUEL_FURNITURE))

    world = f"""<?xml version="1.0"?>
<!-- Generated by tools/make_world.py: care home for the help patrol (map: maps/{WORLD}.yaml). -->
<sdf version="1.8">
  <world name="{WORLD}">
    <physics name="3ms" type="ignored"><max_step_size>0.003</max_step_size><real_time_factor>1</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate></physics>
    <plugin name="ignition::gazebo::systems::Physics" filename="ignition-gazebo-physics-system"/>
    <plugin name="ignition::gazebo::systems::UserCommands" filename="ignition-gazebo-user-commands-system"/>
    <plugin name="ignition::gazebo::systems::SceneBroadcaster" filename="ignition-gazebo-scene-broadcaster-system"/>
    <plugin name="ignition::gazebo::systems::Contact" filename="ignition-gazebo-contact-system"/>
    <gravity>0 0 -9.8</gravity>
    <scene><ambient>0.45 0.45 0.45 1</ambient><background>0.55 0.55 0.55 1</background><shadows>0</shadows></scene>
    {lights()}
    <model name="ground"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry></collision>
      {''.join(floor_vis)}
    </link></model>
    <model name="walls"><static>true</static>{''.join(walls)}</model>
    <model name="furniture"><static>true</static>{''.join(boxes)}</model>
    {fuel}
  </world>
</sdf>
"""
    with open(os.path.join(ROOT, "worlds", f"{WORLD}.sdf"), "w") as f:
        f.write(world)

    # occupancy map from the same rectangles
    mx0, my0 = X0 - 0.5, Y0 - 0.5
    w, h = int(round((X1 - X0 + 1.0) / RES)), int(round((Y1 - Y0 + 1.0) / RES))
    img = np.full((h, w), 205, np.uint8)

    def fill(xa, ya, xb, yb, val):
        c0, c1 = int(math.floor((xa - mx0) / RES)), int(math.ceil((xb - mx0) / RES))
        r0, r1 = int(math.floor((ya - my0) / RES)), int(math.ceil((yb - my0) / RES))
        img[max(h - r1, 0):h - r0, max(c0, 0):min(c1, w)] = val

    fill(X0, Y0, X1, Y1, 254)
    for r in rects:
        fill(*r, 0)
    for (_, x, y, sx, sy, _, _) in BOXES:
        fill(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2, 0)
    cv2.imwrite(os.path.join(ROOT, "maps", f"{WORLD}.pgm"), img)
    with open(os.path.join(ROOT, "maps", f"{WORLD}.yaml"), "w") as f:
        yaml.safe_dump({"image": f"{WORLD}.pgm", "mode": "trinary", "resolution": RES, "origin": [mx0, my0, 0.0],
                        "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25}, f, sort_keys=False)

    layout = {"world": WORLD, "bounds": [X0, Y0, X1, Y1], "spawn": list(SPAWN),
              "obstacles": [list(map(float, r)) for r in rects]
              + [[x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2] for (_, x, y, sx, sy, _, _) in BOXES]
              + [[x - 0.35, y - 0.35, x + 0.35, y + 0.35] for (_, x, y, _) in FUEL_FURNITURE[:3] + FUEL_FURNITURE[4:]]
              + [[3.6, 3.5, 5.5, 4.5]],                                       # sofa
              "rooms": {k: [float(v) for v in r[:4]] for k, r in ROOMS.items()}}
    with open(os.path.join(ROOT, "config", "world_layout.yaml"), "w") as f:
        yaml.safe_dump(layout, f, sort_keys=False, default_flow_style=None)
    print("wrote", os.path.join(ROOT, "worlds", f"{WORLD}.sdf"), img.shape)


if __name__ == "__main__":
    main()
