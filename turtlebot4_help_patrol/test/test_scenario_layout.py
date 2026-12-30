"""Random scenarios: beds and wheelchairs stay inside one room, off the corridor and off the waypoints."""
import math
import os

from turtlebot4_help_patrol import people_models as pm
from turtlebot4_help_patrol import scenario
from turtlebot4_help_patrol.layout import Layout

PKG = os.path.join(os.path.dirname(__file__), "..")


def test_beds_do_not_reach_through_walls_or_into_the_corridor():
    lay = Layout(os.path.join(PKG, "config", "world_layout.yaml"))
    calib = pm.load_calib(os.path.join(PKG, "config", "people_calib.yaml"))
    wps = scenario.waypoints(os.path.join(PKG, "config", "help.yaml"))
    assert len(wps) == 9
    cor = lay.rooms["corridor"]
    furniture = 0
    for seed in range(8):
        people, decoys = scenario.random_people({"n_help": 2, "n_normal": 3, "n_decoys": 3}, lay, seed, calib, wps)
        assert sum(p["posture"] == "normal" for p in people) == 3 and len(decoys) == 3
        for x, y in [tuple(p["pose"][:2]) for p in people if p["posture"] == "normal"] + [(d["x"], d["y"]) for d in decoys]:
            if lay.room_of(x, y) != "corridor":                   # doorways stay passable
                assert math.hypot(max(cor[0] - x, 0, x - cor[2]), max(cor[1] - y, 0, y - cor[3])) >= 0.89
        for p in people:
            if p["posture"] != "normal" or p["model"] not in pm.FOOTPRINT:
                continue
            furniture += 1
            box = lay.rooms[lay.room_of(p["pose"][0], p["pose"][1])]
            assert box is not cor
            for x, y in pm.footprint_points(p):
                assert box[0] < x < box[2] and box[1] < y < box[3] and lay.is_free(x, y, 0.1)
                assert math.hypot(max(cor[0] - x, 0, x - cor[2]), max(cor[1] - y, 0, y - cor[3])) >= 0.59
                assert all(math.hypot(x - wx, y - wy) >= 0.29 for wx, wy in wps)
    assert furniture >= 1


def test_people_have_no_invisible_floor_plate():
    """v8s: the robot climbed the 2 cm collision plate under a "Standing person" and got stuck."""
    import xml.etree.ElementTree as ET
    import numpy as np
    rng = np.random.default_rng(0)
    for model in ("Standing person", "Walking person"):
        for posture in ("normal", "lying_floor"):
            person = pm.make_person(rng, posture, "N1", 1.0, 1.0, model=model)
            root = ET.fromstring(pm.person_sdf("person_N1", person))
            assert root.findall(".//collision")                      # the body still collides
            assert not any(pm.thin_plate(c) for c in root.iter("collision"))
