"""Posture rules and gesture recognition (pure numpy, no ROS)."""
import math

import numpy as np

from turtlebot4_help_patrol import ground_projection as gp
from turtlebot4_help_patrol import posture
from turtlebot4_help_patrol.gestures import L_WR, GestureTracker, raised_wrists

K = gp.intrinsics(640, 480, 1.047)
T = gp.camera_T_from_base(gp.planar_T(0.0, 0.0, 0.0))      # camera 0.186 m high, looking along +x


def box_for(dist, height, width=0.5):
    """Image box of an upright slab `height` tall, `dist` ahead of the camera."""
    o = T[:3, 3]
    pts = np.array([[o[0] + dist, -width / 2, 0.0], [o[0] + dist, width / 2, height]])
    uv, _ = gp.project_points(T, K, pts)
    return [min(uv[:, 0]), max(0.0, min(uv[:, 1])), max(uv[:, 0]), max(uv[:, 1])]


def test_geometry_distance_and_height():
    for d, h in ((2.0, 0.3), (2.5, 0.85), (4.0, 1.4)):
        g = posture.box_geometry(box_for(d, h), K, T, (640, 480))
        assert abs(g["dist"] - d) < 0.05 and abs(g["top_height"] - h) < 0.05


def test_postures_from_height():
    lab = lambda d, h: posture.decide(posture.geometry_probs(**{k: v for k, v in posture.box_geometry(  # noqa: E731
        box_for(d, h), K, T, (640, 480)).items() if k in ("top_height", "truncated")}))[0]
    assert lab(2.0, 0.3) == "lying_floor"
    assert lab(2.0, 0.8) == "sitting_floor"
    assert lab(4.0, 1.4) == "normal"


def test_truncated_standing_person_is_normal():
    g = posture.box_geometry(box_for(1.8, 1.7), K, T, (640, 480))
    assert g["truncated"] and g["top_height"] > 0.9
    assert posture.decide(posture.geometry_probs(g["top_height"], g["truncated"]))[0] == "normal"


def test_lidar_overrides_hidden_feet():
    b = box_for(2.0, 0.3)
    b[3] = 479.9                                          # feet cut by the image bottom
    g = posture.box_geometry(b, K, T, (640, 480), lidar_range=2.0)
    assert g["from_lidar"] and abs(g["dist"] - 2.0) < 1e-6


def test_person_on_a_bed_is_not_on_the_floor():
    o = T[:3, 3]
    on_floor = posture.box_geometry(box_for(2.0, 0.3), K, T, (640, 480))
    assert not posture.raised(on_floor)
    for d in (1.5, 2.5, 5.0):                  # body on a mattress 0.6 - 1.0 m high
        uv, _ = gp.project_points(T, K, np.array([[o[0] + d, -0.3, 0.6], [o[0] + d, 0.3, 1.0]]))
        box = [min(uv[:, 0]), min(uv[:, 1]), max(uv[:, 0]), max(uv[:, 1])]
        assert posture.raised(posture.box_geometry(box, K, T, (640, 480), lidar_range=d))
    # legs hidden behind a suitcase: the box ends 1.8 deg above the horizontal, the LiDAR hits the suitcase
    up = math.radians(1.8)
    uv, _ = gp.project_points(T, K, np.array([[o[0] + 5.2, -0.2, o[2] + 5.2 * math.tan(up)], [o[0] + 5.2, 0.2, 1.7]]))
    behind = [min(uv[:, 0]), min(uv[:, 1]), max(uv[:, 0]), max(uv[:, 1])]
    assert posture.raised(posture.box_geometry(behind, K, T, (640, 480), lidar_range=2.4))
    cut = box_for(1.0, 0.3)
    cut[3] = 479.9                             # bottom hidden by the image edge: cannot tell
    assert not posture.raised(posture.box_geometry(cut, K, T, (640, 480), lidar_range=1.0))


def test_legs_of_someone_standing_close_are_not_a_body_on_the_floor():
    """learned_s1 v8j: a nurse standing 0.6 m in front of the camera, only the legs in view, was read as
    lying on the floor (box [0, 0, 250, 435])."""
    fx = K[0, 0]
    assert posture.upright_close([0, 0, 250, 435], {"truncated": True, "dist": 0.6})
    legs = 0.3 * fx / 0.9                                    # two legs 0.3 m wide at 0.9 m
    assert posture.upright_close([200, 0, 200 + legs, 354], {"truncated": True, "dist": 0.9})
    sit = 0.4 * fx / 0.9                                     # someone sitting on the floor, 0.4 m wide
    assert not posture.upright_close([200, 0, 200 + sit, 354], {"truncated": True, "dist": 0.9})
    assert not posture.upright_close([100, 0, 600, 300], {"truncated": True, "dist": 0.6})   # lying, arm up
    assert posture.upright_close([640, 5, 830, 415], {"truncated": False, "dist": 0.6})      # top 5 px down
    assert not posture.upright_close([0, 40, 250, 435], {"truncated": False, "dist": 0.6})   # head in view
    assert not posture.upright_close([0, 0, 120, 300], {"truncated": True, "dist": 2.0})     # far: not legs


def test_lying_body_centre_from_box_width():
    fx = K[0, 0]
    side = posture.lying_centre_offset([20, 200, 20 + 1.7 * fx / 2.0, 300], K, 2.0, 640, near_max=2.5)
    end = posture.lying_centre_offset([100, 200, 100 + 0.4 * fx / 0.6, 300], K, 0.6, 640)
    assert abs(side - 0.2) < 0.05 and abs(end - 0.85) < 0.05
    assert posture.lying_centre_offset([300, 200, 340, 260], K, 1.5, 640) == 0.0        # whole body in view
    assert posture.lying_centre_offset([0, 200, 100, 300], K, 0.6, 640) <= 0.5          # cut by the side
    g = posture.box_geometry(box_for(2.0, 0.3), K, T, (640, 480))
    assert abs(math.hypot(*g["dir"]) - 1.0) < 1e-6 and g["dir"][0] > 0.99


def upright(raise_left=False, wrist_dx=0.0):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[0, :2] = (320, 100)
    k[5, :2], k[6, :2] = (300, 140), (340, 140)          # shoulders
    k[11, :2], k[12, :2] = (305, 230), (335, 230)
    k[7, :2], k[8, :2] = (290, 180), (350, 180)          # elbows
    k[9, :2], k[10, :2] = (288, 220), (352, 220)         # wrists down
    if raise_left:
        k[7, :2] = (285, 120)
        k[9, :2] = (285 + wrist_dx, 80)
    return k


def test_raised_hand_needs_holding():
    g = GestureTracker()
    t, out = 0.0, []
    for _ in range(20):                                   # 2 s at 10 Hz
        out.append(g.update(t, upright(raise_left=True)))
        t += 0.1
    assert out[3] == "none" and out[-1] == "raise_hand"
    assert raised_wrists(upright()) == [False, False]


def test_wave():
    g = GestureTracker()
    t, res = 0.0, "none"
    for i in range(25):
        res = g.update(t, upright(raise_left=True, wrist_dx=25 * math.sin(i * 1.6)))
        t += 0.1
    assert res == "wave"


def test_lying_raised_hand():
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 1] = 300                                         # body flat on the floor in the image
    k[:, 0] = np.linspace(150, 450, 17)
    k[5, :2], k[6, :2] = (200, 300), (205, 295)
    k[9, :2] = (210, 220)                                 # left wrist well above the body
    assert raised_wrists(k, posture="lying_floor", bbox=[150, 210, 450, 310])[0]


def test_no_wave_for_lying_person():
    """Keypoint jitter of a body lying on the floor must not read as waving."""
    g = GestureTracker()
    t, res = 0.0, "none"
    for i in range(25):
        res = g.update(t, upright(raise_left=True, wrist_dx=25 * math.sin(i * 1.6)), posture="lying_floor")
        t += 0.1
    assert res != "wave"


def test_geometry_probs_extreme_heights():
    for h in (-1e6, 1e6):                                 # wrong distance -> absurd height, no overflow
        p = posture.geometry_probs(h, False, 1.0)
        assert abs(float(p.sum()) - 1.0) < 1e-6
    assert posture.decide(posture.geometry_probs(1e6, False, 1.0))[0] == "normal"
    assert posture.decide(posture.geometry_probs(-1e6, False, 1.0))[0] == "lying_floor"


def test_evaluator_counts_repeat_checks(tmp_path):
    import json
    from turtlebot4_help_patrol import evaluator
    gt = {"t0": 0.0, "people": [
        {"name": "P1", "posture": "lying_floor", "center": [1.0, 1.0], "help_since": 0.0, "call": False, "answer": "none"},
        {"name": "N1", "posture": "normal", "center": [5.0, 5.0], "help_since": None, "call": False, "answer": "none"}],
        "decoys": []}

    def ev(i, x, y, outcome):
        return {"id": i, "kind": "fallen", "x": x, "y": y, "outcome": outcome,
                "history": [{"state": "detected", "t": 10.0 * i}, {"state": "asking", "t": 10.0 * i + 5, "robot": [x - 1.9, y]}]}
    summ = {"duration": 100.0, "events": [ev(1, 1.1, 1.0, "alert"), ev(2, 1.3, 1.2, "alert"), ev(3, 5.0, 5.2, "dismissed")]}
    (tmp_path / "ground_truth.json").write_text(json.dumps(gt))
    (tmp_path / "summary.json").write_text(json.dumps(summ))
    s = evaluator.score(str(tmp_path))
    assert s["found"] == 1 and s["decision_accuracy"] == 1.0
    assert [r["event"] for r in s["repeats"]] == [2]
    assert s["false_alerts"] == 0 and s["false_dismissed"] == 1


def test_map_rejects_positions_outside_the_building():
    import os
    from turtlebot4_help_patrol.layout_map import ClearanceMap
    m = ClearanceMap(os.path.join(os.path.dirname(__file__), "..", "maps", "care_home.yaml"))
    assert m.near_free(0.0, 0.0, 0.5)                     # corridor
    assert not m.near_free(-2.47, 6.88, 0.5)              # a far detection projected behind a wall
    assert m.cell(-4.15, -5.04) is None                   # beyond the map edge
    assert m.near_free(-4.15, -4.95, 0.3)                 # the map's free margin outside the outer wall...
    assert m.set_region(-4.6, 0.0)                        # ...is not reachable from the start pose
    assert not m.near_free(-4.15, -4.95, 0.3)
    assert m.near_free(-2.5, 2.9, 0.3)                    # a person in bedroom A
    assert m.near_free(-4.15, -4.6, 0.3)                  # estimate 0.15 m inside the wall: kept
    assert m.clearance(-5.95, -4.97) == 0.0               # no viewpoint in the margin outside the building
    assert m.clearance(0.0, 0.0) > 0.5
    assert m.first_blocked(0.0, 0.0, 3.0, 0.0) is None    # along the corridor
    d = m.first_blocked(-2.57, -0.17, -4.09, -4.61)       # far detection behind the outer wall: through
    assert d is not None and 2.5 < d < 3.3                # the door, the line meets the wardrobe at ~2.9 m


def test_far_detection_is_pulled_in_front_of_the_wall():
    import os
    import types
    from turtlebot4_help_patrol import help_manager as hm
    from turtlebot4_help_patrol.layout_map import ClearanceMap
    m = ClearanceMap(os.path.join(os.path.dirname(__file__), "..", "maps", "care_home.yaml"))
    m.set_region(-4.6, 0.0)
    bot = types.SimpleNamespace(clear_map=m)
    rp = (-2.57, -0.17, -1.59)
    x, y = hm.HelpManager.sighted(bot, -4.09, -4.61, rp)   # learned_s1 v8b: H1 really at (-3.83, -2.24)
    assert m.clearance(x, y) > 0.2 and math.dist((x, y), (-3.83, -2.24)) < 0.8
    assert hm.HelpManager.sighted(bot, -2.5, 2.9, (-2.6, 1.4, 1.57)) == (-2.5, 2.9)   # in view: unchanged
    # learned_s2 v8g: H2 (-2.94, 2.6) seen from the corridor through bedroom A's door (x -3 .. -2 at y = 1),
    # estimated 3.1 m away: the line grazes the jamb at x = -1.93; it stays in the room
    x, y = hm.HelpManager.sighted(bot, -2.76, 2.31, (-1.11, -0.31, -0.16))
    assert math.dist((x, y), (-2.94, 2.6)) < 0.5


def test_answer_ignores_gesture_from_before_the_question(monkeypatch):
    """A tracked_people message sent just before the tracker saw "asking" may still say raise_hand."""
    import types
    from turtlebot4_help_patrol import help_manager as hm
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    monkeypatch.setattr(hm.rclpy, "ok", lambda: True)

    def fake(answer_at):
        clock = {"t": 0.0}

        def now():
            clock["t"] += 0.05
            return clock["t"]

        def find_person(ev):
            t = clock["t"]
            g = "raise_hand" if t < 0.3 or (answer_at is not None and t >= answer_at) else "none"
            return types.SimpleNamespace(gesture=g)
        return types.SimpleNamespace(now=now, find_person=find_person, answer_gate=1.0)

    assert hm.HelpManager.wait_answer(fake(None), {}, 10.0) == "none"          # stale only: no answer
    assert hm.HelpManager.wait_answer(fake(2.5), {}, 10.0) == "raise_hand"     # a real answer later


def test_scenario_bodies_stay_inside_the_building():
    """Hand-written scenarios: a lying (or fallen) body must not go through a wall (the demo once
    had two heads outside the building, so their ground truth was outside too)."""
    import glob
    import os
    import yaml
    from turtlebot4_help_patrol import people_models as pm
    from turtlebot4_help_patrol.layout import Layout
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    calib = yaml.safe_load(open(os.path.join(root, "config", "people_calib.yaml")))
    layout = Layout(os.path.join(root, "config", "world_layout.yaml"))
    rng = np.random.default_rng(0)
    for path in glob.glob(os.path.join(root, "scenarios", "*.yaml")):
        for d in (yaml.safe_load(open(path)) or {}).get("people") or []:
            if d.get("posture") != "lying_floor":
                continue
            model = d.get("fall_model", d.get("model")) if d.get("fall_at") is not None else d.get("model")
            p = pm.make_person(rng, "lying_floor", d["name"], d["x"], d["y"], d.get("yaw"), model, calib, d.get("side"))
            seg = pm.body_segment(p)
            for t in np.linspace(0, 1, 9):
                assert layout.is_free(*(seg[0] + t * (seg[1] - seg[0])), 0.2), (os.path.basename(path), d["name"])


def test_candidate_ignores_person_right_next_to_the_camera():
    """At 0.4 m the low camera sees only the legs of a passer-by: no event from that."""
    import types
    from turtlebot4_help_patrol import help_manager as hm

    def person(dist):
        return types.SimpleNamespace(posture="lying_floor", posture_conf=0.9, immobile_s=3.0, gesture="none",
                                     distance=dist, position=types.SimpleNamespace(x=dist, y=0.0))

    def fake(people):
        return types.SimpleNamespace(people=people, robot_pose=lambda: (0.0, 0.0, 0.0), clear_map=None,
                                     sighted=lambda x, y, rp: (x, y), objects=[],
                                     in_cooldown=lambda *a: False, in_cleared=lambda *a: False, min_conf=0.55,
                                     min_immobile=2.0, min_det_dist=0.5, max_det_dist=4.5)

    assert hm.HelpManager.candidate(fake([person(0.4)])) is None
    assert hm.HelpManager.candidate(fake([person(0.7)]))[0] == "fallen"
    assert hm.HelpManager.candidate(fake([person(5.9)])) is None              # far: wait until closer
    f = fake([person(2.0)])
    f.objects = [(2.3, 0.4)]                                                     # a suitcase checked before
    assert hm.HelpManager.candidate(f) is None


def test_a_dismissed_detection_does_not_hide_a_person_on_the_floor_nearby():
    from turtlebot4_help_patrol import help_manager as hm
    import types
    """learned_s2 v8q: the legs of a walking person in front of the storage door, logged 1 m off at
    (3.5, -1.21), dismissed. A 2 m cooldown circle there, and the rule 'nothing within 1.6 m of the robot
    after handling someone', hid H1 lying at (3.68, -2.63) behind the door, also with the robot on top of her."""
    p = types.SimpleNamespace(posture="lying_floor", posture_conf=0.9, immobile_s=3.0, gesture="none",
                              distance=1.4, position=types.SimpleNamespace(x=3.9, y=-2.45))
    bot = types.SimpleNamespace(people=[p], robot_pose=lambda: (3.5, -1.1, -1.5), clear_map=None,
                                sighted=lambda x, y, rp: (x, y), objects=[], min_conf=0.55, min_immobile=2.0,
                                min_det_dist=0.5, max_det_dist=4.5, cooldown=300.0, now=lambda: 450.0,
                                handled=[], cleared=[(3.5, -1.21, 445.0)])
    bot.in_cooldown = lambda x, y, r=1.2: hm.HelpManager.in_cooldown(bot, x, y, r)
    bot.in_cleared = lambda x, y, r=1.2: hm.HelpManager.in_cleared(bot, x, y, r)
    assert hm.HelpManager.candidate(bot)[0] == "fallen"
    bot.cleared = [(3.8, -2.3, 445.0)]                                          # that same spot found wrong
    assert hm.HelpManager.candidate(bot) is None
    bot.cleared, bot.handled = [], [(3.5, -1.21, 445.0)]                       # someone asked there: 2 m
    assert hm.HelpManager.candidate(bot) is None


def test_still_lying_body_does_not_answer_when_a_keypoint_drops_out():
    """TN3: a lying person who did not move was read as raising a hand after the question. With the
    "above every other keypoint" rule, one high keypoint (an ear at the edge of visibility) that is
    seen at first and then lost makes a still wrist count as raised. As an answer the wrist has to
    move up relative to the body."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0] = np.linspace(160, 440, 17)
    k[:, 1] = 280.0
    box = [150, 210, 450, 310]
    k[L_WR, 1] = 255.0                                   # still wrist, a little above the body
    k[3, 1] = 250.0                                      # an ear, higher than the wrist
    g = GestureTracker()
    g.require_raise = True
    old = GestureTracker(rise_min=-1e9)
    old.require_raise = True
    t, res, res_old = 0.0, "none", "none"
    for i in range(40):
        kk = k.copy()
        kk[3, 2] = 0.9 if i < 5 else 0.2                 # ear lost after half a second
        res = g.update(t, kk, posture="lying_floor", bbox=box)
        res_old = res_old if res_old != "none" else old.update(t, kk, posture="lying_floor", bbox=box)
        assert res == "none", i
        t += 0.1
    assert res_old == "raise_hand"                       # what the earlier rule did


def test_answer_raise_after_question():
    g = GestureTracker()
    g.require_raise = True
    t, out = 0.0, []
    for i in range(30):                                  # hand down for 1 s, then up
        out.append(g.update(t, upright(raise_left=i >= 10)))
        t += 0.1
    assert out[-1] == "raise_hand"


KP = [v for _ in range(17) for v in (100.0, 100.0, 0.9)]       # 17 keypoints, all visible


def test_verify_without_anyone_in_view_is_unseen(monkeypatch):
    """Nobody seen from close by (far box near the horizon: someone on a trolley, an object): no alarm."""
    import types
    from turtlebot4_help_patrol import help_manager as hm
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    monkeypatch.setattr(hm.rclpy, "ok", lambda: True)

    def fake(seen):
        t = [0.0]

        def now():
            t[0] += 0.1
            return t[0]
        p = types.SimpleNamespace(posture=seen, posture_conf=0.9, position=types.SimpleNamespace(x=1.0, y=0.0),
                                  keypoints=KP)
        return types.SimpleNamespace(now=now, find_person=lambda ev: p if seen else None, body_seen=hm.HelpManager.body_seen,
                                     get_logger=lambda: types.SimpleNamespace(info=lambda *_: None),
                                     sighted=lambda x, y, rp: (x, y), objects=[], robot_pose=lambda: (0.0, 0.0, 0.0))
    ev = {"id": 1, "x": 1.0, "y": 0.0}
    assert hm.HelpManager.verify_posture(fake(None), ev, 2.5) == "unseen"
    # learned_s2 v8m: a suitcase read as someone sitting by the floor-posture detector, no body keypoints
    f = fake("sitting_floor")
    f.find_person = lambda ev: types.SimpleNamespace(posture="sitting_floor", posture_conf=0.8, keypoints=[],
                                                     position=types.SimpleNamespace(x=1.0, y=0.0))
    assert hm.HelpManager.verify_posture(f, ev, 2.5) == "unseen"
    assert hm.HelpManager.verify_posture(fake("normal"), ev, 2.5) == "normal"
    assert hm.HelpManager.verify_posture(fake("lying_floor"), ev, 2.5) == "help"
    # learned_s2 v8i: H1 first seen 2.4 m away at (4.34, -3.67), 1.23 m off; from 1.5 m it is seen at
    # (3.6, -3.1): the close view replaces it (0.93 m difference, under the 1 m rule for close sightings)
    def seen_at(x, y, rp, dist):
        f = fake("lying_floor")
        f.find_person = lambda ev: types.SimpleNamespace(posture="lying_floor", posture_conf=0.9, keypoints=KP,
                                                         position=types.SimpleNamespace(x=x, y=y))
        f.robot_pose = lambda: rp
        e = {"id": 3, "x": 4.34, "y": -3.67, "dist": dist}
        assert hm.HelpManager.verify_posture(f, e, 2.5) == "help"
        return e["x"], e["y"]
    assert seen_at(3.6, -3.1, (3.8, -1.61, -1.24), 2.4) == (3.6, -3.1)
    assert seen_at(3.6, -3.1, (3.8, -1.61, -1.24), 0.7) == (4.34, -3.67)    # first sighting was close: kept


def test_tracker_publishes_only_tracks_seen_just_now():
    """geometry_s1 v8t: a stale track (standing person once read as sitting) was still published for
    max_age (4 s) and voted "on the floor" during the close look."""
    import types
    from builtin_interfaces.msg import Time
    from turtlebot4_help_patrol import people_tracker as pt
    out = []
    src = types.SimpleNamespace(confidence=0.9, distance=2.0, top_height=1.7, truncated=False,
                                bbox=[0, 0, 10, 10], keypoints=[0.0] * 51)

    def track(i, last_seen):
        return types.SimpleNamespace(id=i, hits=5, last=src, posture="sitting_floor", posture_conf=0.9,
                                     x=1.0, y=0.0, anchor_t=0.0, last_seen=last_seen,
                                     current_gesture=lambda t: "none")
    node = types.SimpleNamespace(now=lambda: 10.0, publish_age=0.6, frame="map",
                                 tracks={1: track(1, 9.8), 2: track(2, 8.0)},
                                 get_clock=lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=Time)),
                                 pub=types.SimpleNamespace(publish=out.append),
                                 pub_mk=types.SimpleNamespace(publish=lambda m: None), markers=lambda tr, p: [])
    pt.PeopleTracker.publish(node)
    assert [p.id for p in out[0].people] == [1]
