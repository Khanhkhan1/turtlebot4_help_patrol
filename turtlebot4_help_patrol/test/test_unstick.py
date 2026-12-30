"""Unsticking after a failed Nav2 goal (robot pressed against a door frame / a bag)."""
import math
import types

import numpy as np

from turtlebot4_help_patrol import help_manager as hm

N = 360
ANGLE_MIN, INC = -math.pi, 2 * math.pi / N


LASER_YAW = math.pi / 2                       # TB4: RPLIDAR frame turned +90 deg in base_link


def scan(blocked, yaw=0.0, near=0.2, far=3.0, laser_yaw=0.0):
    """360-ray scan in a LiDAR frame turned by laser_yaw; blocked(world_angle) -> True where a close
    obstacle is."""
    a = ANGLE_MIN + np.arange(N) * INC
    r = [near if blocked((ai + laser_yaw + yaw + math.pi) % (2 * math.pi) - math.pi) else far for ai in a]
    return types.SimpleNamespace(ranges=r, angle_min=ANGLE_MIN, angle_increment=INC, range_min=0.15, range_max=12.0)


def test_free_heading_picks_the_open_side():
    # wall ahead and on the left (door frame corner): open to the right / behind
    s = scan(lambda a: -0.7 < a < 2.2)
    h, c = hm.free_heading(s.ranges, s.angle_min, s.angle_increment, s.range_min, s.range_max)
    assert c > 2.0
    assert -math.pi <= h < -0.7 - 0.4          # right or behind, clear of the wall sector


def test_free_heading_treats_no_return_as_open():
    r = [0.3] * N
    for i in range(170, 190):                  # straight ahead (angle ~0): no return (+inf)
        r[i] = float("inf")
    h, c = hm.free_heading(r, ANGLE_MIN, INC, 0.15, 12.0, sector=0.1)
    assert abs(h) < 0.2 and c > 10.0


class FakeRobot:
    """Integrates the commands help_manager publishes; the obstacle is fixed in the world."""

    def __init__(self, blocked, moved=0.02, result="failed"):
        self.blocked, self.x, self.y, self.yaw, self.t = blocked, 0.0, 0.0, 0.0, 0.0
        self.cmds = []
        self.mode = "patrol"
        self.unstick_near, self.unstick_moved, self.unstick_drive = 0.4, 0.3, 0.35
        self.unstick_count = 0
        self.last_nav = {"result": result, "moved": moved, "goal_dist": 3.0}
        self.unstick_map_clear = 0.25
        self.clear_map = None
        self.pub_cmd = types.SimpleNamespace(publish=self.publish)
        self.cleared = False
        self.relocalized = 0

    @property
    def scan_msg(self):
        return scan(self.blocked, self.yaw, laser_yaw=LASER_YAW)

    def laser_yaw(self, s):
        return LASER_YAW

    def publish(self, cmd):
        self.cmds.append((cmd.linear.x, cmd.angular.z))

    def now(self):
        self.t += 0.05
        if self.cmds:                          # last command acts for one step
            v, w = self.cmds[-1]
            self.yaw += w * 0.05
            self.x += v * math.cos(self.yaw) * 0.05
            self.y += v * math.sin(self.yaw) * 0.05
        return self.t

    def robot_pose(self):
        return self.x, self.y, self.yaw

    def get_logger(self):
        return types.SimpleNamespace(info=lambda *_: None)

    def set_wall(self, dist):
        """The map says a wall is `dist` away from the pose (AMCL), whatever the LiDAR sees."""
        self.clear_map = types.SimpleNamespace(clearance=lambda x, y: dist)

    def clearAllCostmaps(self):
        self.cleared = True

    def relocalize(self):
        self.relocalized += 1

    front_clear = hm.HelpManager.front_clear


def test_unstick_turns_away_and_creeps_forward(monkeypatch):
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    monkeypatch.setattr(hm.rclpy, "ok", lambda: True)
    wall = lambda a: -0.7 < a < 2.2           # noqa: E731
    bot = FakeRobot(wall)
    assert hm.HelpManager.unstick_if_stuck(bot)
    assert bot.cleared and bot.unstick_count == 1 and bot.relocalized == 1
    assert all(v >= 0.0 for v, _ in bot.cmds)                  # never reverses
    d = math.hypot(bot.x, bot.y)
    assert 0.3 <= d <= 0.45
    assert not wall(math.atan2(bot.y, bot.x))                  # moved away from the wall


def test_no_unstick_when_the_robot_was_moving_or_in_the_open(monkeypatch):
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    monkeypatch.setattr(hm.rclpy, "ok", lambda: True)
    wall = lambda a: -0.7 < a < 2.2           # noqa: E731
    assert not hm.HelpManager.unstick_if_stuck(FakeRobot(wall, moved=1.5))        # made progress
    assert not hm.HelpManager.unstick_if_stuck(FakeRobot(wall, result="ok"))      # goal reached
    assert not hm.HelpManager.unstick_if_stuck(FakeRobot(lambda a: False))        # nothing close


def test_front_clear_looks_ahead_of_the_robot_not_along_the_scan_zero():
    """With the TB4 LiDAR turned +90 deg, an obstacle ahead is at scan angle -90 deg."""
    ahead = types.SimpleNamespace(scan_msg=scan(lambda a: abs(a) < 0.3, laser_yaw=LASER_YAW),
                                  laser_yaw=lambda s: LASER_YAW)
    left = types.SimpleNamespace(scan_msg=scan(lambda a: abs(a - math.pi / 2) < 0.3, laser_yaw=LASER_YAW),
                                 laser_yaw=lambda s: LASER_YAW)
    assert not hm.HelpManager.front_clear(ahead)
    assert hm.HelpManager.front_clear(left)


def test_unstick_when_the_map_puts_the_robot_against_a_wall(monkeypatch):
    """LiDAR clear (AMCL a bit off), but the pose is 0.15 m from a map wall: the local costmap holds
    the static map, Nav2 sees a collision and will not move. Unstick anyway; not with the wall far."""
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    monkeypatch.setattr(hm.rclpy, "ok", lambda: True)
    bot = FakeRobot(lambda a: False)
    bot.set_wall(0.15)
    assert hm.HelpManager.unstick_if_stuck(bot)
    assert all(v >= 0.0 for v, _ in bot.cmds) and math.hypot(bot.x, bot.y) >= 0.3
    far = FakeRobot(lambda a: False)
    far.set_wall(0.6)
    assert not hm.HelpManager.unstick_if_stuck(far)


def test_unstick_after_a_stall_even_in_the_open(monkeypatch):
    """Nav2 kept retrying for stall_time without the robot getting anywhere (wheels against something
    below the LiDAR plane): unstick whatever the LiDAR and the map say, also after some progress."""
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    monkeypatch.setattr(hm.rclpy, "ok", lambda: True)
    bot = FakeRobot(lambda a: False, moved=1.2, result="stalled")
    assert hm.HelpManager.unstick_if_stuck(bot)
    assert all(v >= 0.0 for v, _ in bot.cmds) and math.hypot(bot.x, bot.y) >= 0.3


class FakeNav:
    """Robot pose fixed (stuck) or moving; the Nav2 goal never completes."""

    def __init__(self, speed=0.0):
        self.t, self.speed, self.cancelled = 0.0, speed, 0
        self.stall_time = 25.0

    def now(self):
        return self.t

    def isTaskComplete(self):
        self.t += 0.5
        return False

    def robot_pose(self):
        return self.speed * self.t, 0.0, 0.0

    def cancelTask(self):
        self.cancelled += 1


def test_wait_nav_reports_a_stall_but_not_a_slow_drive(monkeypatch):
    monkeypatch.setattr(hm.rclpy, "spin_once", lambda *a, **k: None)
    stuck = FakeNav(0.0)
    assert hm.HelpManager._wait_nav(stuck, 5.0, 0.0, None, 120.0) == "stalled"
    assert stuck.cancelled == 1 and 25.0 <= stuck.t <= 28.0
    slow = FakeNav(0.02)                       # 2 cm/s: 0.5 m in 25 s, still getting somewhere
    assert hm.HelpManager._wait_nav(slow, 50.0, 0.0, None, 60.0) == "timeout"
    near = FakeNav(0.0)                        # turning on the spot at the goal is no stall
    assert hm.HelpManager._wait_nav(near, 0.2, 0.0, None, 40.0) == "timeout"


def test_viewpoint_skips_poses_that_could_not_be_reached():
    bot = types.SimpleNamespace(clear_map=None, robot_pose=lambda: (-3.0, 0.0, 0.0), cost_at=lambda x, y: 0)
    first = hm.HelpManager.viewpoint(bot, 0.0, 0.0, 1.9)
    assert abs(first[0] + 1.9) < 1e-6 and abs(first[1]) < 1e-6          # on the robot's side
    second = hm.HelpManager.viewpoint(bot, 0.0, 0.0, 1.9, avoid=[first[:2]])
    assert math.hypot(second[0] - first[0], second[1] - first[1]) >= 0.6


def test_viewpoint_keeps_off_obstacles_the_map_does_not_have():
    """A suitcase in the corridor at (-1.9, 0.2), seen by the LiDAR (costmap), not in the static map."""
    import numpy as np
    W, H, RES = 120, 80, 0.05
    grid = np.zeros((H, W), np.int8)
    for j in range(H):
        for i in range(W):
            x, y = -4.0 + (i + 0.5) * RES, -2.0 + (j + 0.5) * RES
            d = math.hypot(x + 1.9, y - 0.2)
            grid[j, i] = 100 if d < 0.25 else (int(98 * math.exp(-4 * (d - 0.25))) if d < 0.7 else 0)
    info = types.SimpleNamespace(origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-4.0, y=-2.0)),
                                 resolution=RES, width=W, height=H)
    bot = types.SimpleNamespace(clear_map=None, robot_pose=lambda: (-3.0, 0.0, 0.0),
                                costmap=types.SimpleNamespace(info=info, data=grid.reshape(-1).tolist()))
    bot.cost_at = lambda x, y: hm.HelpManager.cost_at(bot, x, y)
    assert bot.cost_at(-1.9, 0.2) == 100 and bot.cost_at(-3.5, -1.5) == 0
    vp = hm.HelpManager.viewpoint(bot, 0.0, 0.0, 1.9)
    assert math.hypot(vp[0] + 1.9, vp[1] - 0.2) > 0.4


def test_waypoint_on_a_handled_person_is_moved_off():
    """Seed 2: H2 lies at (-2.94, 2.6) in bedroom A, next to waypoint 2 (-3.2, 2.7); the robot asked from the
    doorway (-2.62, 0.82). The new point is on the robot's side, not behind the body."""
    log = []
    bot = types.SimpleNamespace(handled=[(-2.94, 2.6, 100.0)], cleared=[(0.2, 0.1, 120.0)], objects=[(0.2, 0.1)],
                                cooldown=300.0, now=lambda: 150.0, clear_map=None,
                                robot_pose=lambda: (-2.62, 0.82, 1.6),
                                get_logger=lambda: types.SimpleNamespace(info=log.append))
    x, y = hm.HelpManager.off_people(bot, -3.2, 2.7)
    assert math.hypot(x + 2.94, y - 2.6) >= 2.0 and math.hypot(x + 3.2, y - 2.7) <= 3.01 and log
    assert math.hypot(x + 2.62, y - 0.82) < 0.6 and y < 1.5                  # stays by the door
    assert hm.HelpManager.off_people(bot, 3.6, -2.6) == (3.6, -2.6)          # nobody there
    assert hm.HelpManager.off_people(bot, 0.0, 0.0) == (0.0, 0.0)            # only a suitcase there
    bot.now = lambda: 500.0                                                     # cooldown over
    assert hm.HelpManager.off_people(bot, -3.2, 2.7) == (-3.2, 2.7)


def test_viewpoint_prefers_poses_in_straight_reach():
    """learned_s2 v8l: a suitcase in the corridor at (0.79, -0.29) seen from (-0.79, -0.59): the viewpoint was
    put in the office (-1.10, -1.41), behind the wall, through the narrow office door. Now in the corridor."""
    import os
    from turtlebot4_help_patrol.layout_map import ClearanceMap
    m = ClearanceMap(os.path.join(os.path.dirname(__file__), "..", "maps", "care_home.yaml"))
    m.set_region(-4.6, 0.0)
    bot = types.SimpleNamespace(clear_map=m, robot_pose=lambda: (-0.79, -0.59, 0.82),
                                # costmap: the wall's inflation, LiDAR marks around the robot (D2 suitcase)
                                cost_at=lambda x, y: 60 if abs(y + 1.0) < 0.38 or math.hypot(x + 0.95, y + 0.55) < 0.5 else 0)
    x, y, _ = hm.HelpManager.viewpoint(bot, 0.79, -0.29, 1.9)
    assert -0.95 < y < 0.95                                       # in the corridor
    assert m.line_free(-0.79, -0.59, x, y, stop_short=0.0)


def test_waypoint_not_reached_is_tried_again_at_the_end_of_the_round():
    """learned_s2 v8n: stuck at the office door, the storage room (waypoint 5, a person on the floor) was
    skipped for the whole run."""
    calls, log = [], []

    def visit(rnd, k, x0, y0, found):
        calls.append(k)
        return not (k == 1 and calls.count(1) == 1)
    bot = types.SimpleNamespace(waypoints=[(0, 0), (1, 0), (2, 0)], visit=visit,
                                get_logger=lambda: types.SimpleNamespace(info=log.append))
    hm.HelpManager.patrol_round(bot, 0, lambda: False)
    assert calls == [0, 1, 2, 1] and "back to waypoint 2" in log[0]


def _care_home():
    import os
    from turtlebot4_help_patrol.layout_map import ClearanceMap
    m = ClearanceMap(os.path.join(os.path.dirname(__file__), "..", "maps", "care_home.yaml"))
    m.set_region(-4.6, 0.0)
    return m


def _cast(m, x, y, yaw, n=320, rmax=8.0):
    """Ranges of a simulated scan from the map (laser at x, y, heading yaw)."""
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    r = np.full(n, np.inf)
    for i, ai in enumerate(a):
        for d in np.arange(0.1, rmax, m.res / 2):
            rc = m.cell(x + d * math.cos(yaw + ai), y + d * math.sin(yaw + ai))
            if rc is None or not m.free[rc]:
                r[i] = d
                break
    return r, a


def test_scan_match_recovers_a_heading_off_by_100_degrees():
    """learned_s2 v8o: after turning while pressed against the office door jamb, the estimate was
    (-0.86, -0.77, 117 deg) with the robot at (-0.28, -0.65, 14 deg)."""
    m = _care_home()
    true = (-0.28, -0.65, math.radians(14 + 90))            # laser pose: TurtleBot 4 LiDAR turned +90 deg
    r, a = _cast(m, *true)
    x, y, yaw, fit, fit0, margin = m.match_scan(r, a, -0.86, -0.77, math.radians(117 + 90))
    assert margin >= 0.05
    assert math.hypot(x - true[0], y - true[1]) < 0.1
    assert abs(math.degrees(math.atan2(math.sin(yaw - true[2]), math.cos(yaw - true[2])))) < 3
    assert fit > fit0 + 0.3
    x, y, yaw, fit, fit0, _ = m.match_scan(r, a, *true)        # a good estimate stays where it is
    assert math.hypot(x - true[0], y - true[1]) < 0.05 and fit - fit0 < 0.05


def test_relocalize_uses_the_scan_match_only_when_it_fits_clearly_better():
    m = _care_home()
    r, a = _cast(m, -0.28, -0.65, math.radians(104))
    log = []
    bot = types.SimpleNamespace(clear_map=m, laser_yaw=lambda s: math.pi / 2,
                                scan_msg=types.SimpleNamespace(ranges=list(np.repeat(r, 2)), angle_min=-math.pi,
                                                               angle_increment=math.pi / 320),
                                get_logger=lambda: types.SimpleNamespace(info=log.append))
    x, y, yaw = hm.HelpManager.scan_match(bot, (-0.86, -0.77, math.radians(117)))
    assert math.hypot(x + 0.28, y + 0.65) < 0.1 and abs(math.degrees(yaw) - 14) < 3 and "off by" in log[0]
    assert hm.HelpManager.scan_match(bot, (-0.28, -0.65, math.radians(14))) is None


def test_scan_match_is_refused_when_another_heading_fits_as_well():
    """learned_s2 v8p: wedged under a trolley bed, most rays hit its legs; a pose 2 m and 120 deg off fitted
    better (0.48) than the true one (0.39)."""
    m = _care_home()
    r, a = _cast(m, -0.23, -0.71, math.radians(-50))
    rng = np.random.default_rng(0)
    clutter = rng.random(len(r)) < 0.6                       # 60 % of the rays stop on things not in the map
    r = np.where(clutter, rng.uniform(0.2, 0.6, len(r)), r)
    log = []
    bot = types.SimpleNamespace(clear_map=m, laser_yaw=lambda s: math.pi / 2,
                                scan_msg=types.SimpleNamespace(ranges=list(np.repeat(r, 2)), angle_min=-math.pi,
                                                               angle_increment=math.pi / 320),
                                get_logger=lambda: types.SimpleNamespace(info=log.append))
    res = m.match_scan(r, a, -0.9, -1.0, math.radians(70))
    out = hm.HelpManager.scan_match(bot, (-0.9, -1.0, math.radians(-20)))
    assert out is None or math.hypot(out[0] + 0.23, out[1] + 0.71) < 0.15, (res, log)


def test_verify_looks_to_each_side_when_nobody_is_seen():
    """learned_s1 v8s: H1 lying 1.5 m away was logged 0.7 m off; facing that point, her body ran along the
    edge of the view: two looks saw no keypoints and she was left "unconfirmed"."""
    seq, turns = ["unseen", "unseen", "help"], []

    def verify(ev, t):
        if len(turns) == 2:
            ev["x"] = 2.0                                        # the close view moved the position
        return seq.pop(0)
    bot = types.SimpleNamespace(mode="patrol", verify_time=2.5, verify_posture=verify,
                                face=lambda ev, offset=0.0: turns.append(offset))
    assert hm.HelpManager.verify_around(bot, {"x": 1.0, "y": 0.0}) == "help"
    assert turns == [0.5, -0.5, 0.0]                             # left, right, then face the person
    seq[:], turns[:] = ["unseen", "unseen"], []
    bot.mode = "demo"
    assert hm.HelpManager.verify_around(bot, {"x": 1.0, "y": 0.0}) == "unseen" and turns == []
    seq[:] = ["normal"]
    bot.mode = "patrol"
    assert hm.HelpManager.verify_around(bot, {"x": 1.0, "y": 0.0}) == "normal" and turns == []


def test_a_body_seen_close_by_is_asked_even_if_the_viewpoint_sees_nobody():
    """geometry_s1 v8u: H1 seen at 1.0 m (face, shoulders); from the viewpoint in the doorway three looks found
    no keypoints and she was left "unconfirmed". Objects (no keypoints) and far sightings stay unconfirmed."""
    log = []
    bot = types.SimpleNamespace(mode="patrol", verify_time=2.5, verify_posture=lambda ev, t: "unseen",
                                face=lambda ev, offset=0.0: None,
                                get_logger=lambda: types.SimpleNamespace(info=log.append))
    ev = {"id": 2, "x": -3.28, "y": -2.41, "dist": 1.0, "close_body": True}
    assert hm.HelpManager.verify_around(bot, ev) == "help" and "asking anyway" in log[0]
    ev["close_body"] = False
    assert hm.HelpManager.verify_around(bot, ev) == "unseen"


def test_close_body_needs_keypoints_and_a_short_distance():
    kp = [0.0] * 51
    for i in range(2, 51, 3):
        kp[i] = 0.9
    near = types.SimpleNamespace(keypoints=kp, distance=1.0)
    assert hm.HelpManager.body_seen(near, 5)
    assert not hm.HelpManager.body_seen(types.SimpleNamespace(keypoints=[0.0] * 51, distance=1.0), 5)


def test_a_floor_box_without_keypoints_is_looked_at_from_another_side():
    """Demo v4: P1 lay head-first towards the camera; the posture detector saw her in every frame, the pose
    model found no keypoints. The robot looks again from a viewpoint >= 50 deg around her."""
    calls = []
    bot = types.SimpleNamespace(d_floor=1.9, get_logger=lambda: types.SimpleNamespace(info=calls.append))
    bot.viewpoint = lambda x, y, d, min_turn=0.0: calls.append(("vp", round(math.degrees(min_turn)))) or (-4.1, 2.0, 0.4)
    bot.nav_to = lambda x, y, yaw: calls.append(("nav", x, y)) or "ok"
    bot.face = lambda ev, offset=0.0: None
    bot.verify_around = lambda ev: "help"
    ev = {"id": 1, "x": -2.4, "y": 2.8, "boxes": 40}
    assert hm.HelpManager.look_from_side(bot, ev) == "help"
    assert ("vp", 50) in calls and ("nav", -4.1, 2.0) in calls
    bot.nav_to = lambda x, y, yaw: "failed"
    assert hm.HelpManager.look_from_side(bot, ev) == "unseen"


def test_viewpoint_min_turn_skips_the_robots_side():
    """P1 of the demo (-2.40, 2.83) seen from the bedroom A doorway (-2.53, 0.98): the second view is in
    bedroom A, at least 50 deg around her, with a clear line of sight."""
    m = _care_home()
    bot = types.SimpleNamespace(clear_map=m, robot_pose=lambda: (-2.53, 0.98, 1.5), cost_at=lambda x, y: 0)
    first = hm.HelpManager.viewpoint(bot, -2.40, 2.83, 1.9)
    x, y, _ = hm.HelpManager.viewpoint(bot, -2.40, 2.83, 1.9, min_turn=math.radians(50))
    turn = abs((math.atan2(y - 2.83, x + 2.40) - math.atan2(first[1] - 2.83, first[0] + 2.40) + math.pi)
               % (2 * math.pi) - math.pi)
    assert math.degrees(turn) >= 45 and m.line_free(x, y, -2.40, 2.83)
