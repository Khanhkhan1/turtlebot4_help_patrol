"""Gazebo (Ignition Fortress) world services: spawn an SDF file, remove a model, move a model.

Uses the persistent helper tools/gz_pose_server (C++, ~25 ms per request; build it with
tools/gz_pose_server/build.sh) when it exists, else the `ign service` CLI (~0.3 s per call).
Needs the world's UserCommands plugin."""
import os
import shutil
import subprocess
import threading

from . import ground_projection as gp

_HELPER_CANDIDATES = [
    os.environ.get("TB4_GZ_POSE_SERVER", ""),
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "gz_pose_server", "gz_pose_server"),
    os.path.expanduser("~/tb4_ws/src/turtlebot4_help_patrol/turtlebot4_help_patrol/tools/gz_pose_server/gz_pose_server"),
    os.path.expanduser("~/tb4_ws/src/turtlebot4_help_patrol/tools/gz_pose_server/gz_pose_server"),
]
_proc = None
_lock = threading.Lock()


def _helper():
    global _proc
    if _proc is not None and _proc.poll() is None:
        return _proc
    path = next((p for p in _HELPER_CANDIDATES if p and os.path.exists(p)), None)
    if path is None:
        return None
    _proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    return _proc


def _helper_call(line):
    with _lock:
        p = _helper()
        if p is None:
            return None
        try:
            p.stdin.write(line + "\n")
            p.stdin.flush()
            return p.stdout.readline().strip() == "ok"
        except (BrokenPipeError, OSError):
            return None


def ign_service(world, service, reqtype, reptype, req, timeout_ms=5000):
    cmd = [shutil.which("ign") or "ign", "service", "-s", f"/world/{world}/{service}", "--reqtype", reqtype,
           "--reptype", reptype, "--timeout", str(timeout_ms), "--req", req]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000 + 5)
    except subprocess.TimeoutExpired:
        return False
    return "data: true" in out.stdout


def _quat(T):
    return gp.rot_to_quat(T[:3, :3])


def spawn_file(world, sdf_path, name, x=0.0, y=0.0, z=0.0, yaw=0.0):
    qx, qy, qz, qw = gp.rot_to_quat(gp.planar_T(0, 0, yaw)[:3, :3])
    r = _helper_call(f"create {world} {sdf_path} {name} {x} {y} {z} {qx} {qy} {qz} {qw}") if " " not in sdf_path else None
    if r is not None:
        return r
    req = (f'sdf_filename: "{sdf_path}", name: "{name}", allow_renaming: false, '
           f"pose: {{position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{x: {qx}, y: {qy}, z: {qz}, w: {qw}}}}}")
    return ign_service(world, "create", "ignition.msgs.EntityFactory", "ignition.msgs.Boolean", req, 10000)


def remove_model(world, name):
    r = _helper_call(f"remove {world} {name}")
    if r is not None:
        return r
    return ign_service(world, "remove", "ignition.msgs.Entity", "ignition.msgs.Boolean", f'name: "{name}", type: MODEL', 5000)


def set_pose(world, name, T):
    """Move a model to the 4x4 pose T (world frame)."""
    qx, qy, qz, qw = _quat(T)
    x, y, z = T[:3, 3]
    r = _helper_call(f"pose {world} {name} {x:.5f} {y:.5f} {z:.5f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}")
    if r is not None:
        return r
    req = (f'name: "{name}", position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
           f"orientation: {{x: {qx:.6f}, y: {qy:.6f}, z: {qz:.6f}, w: {qw:.6f}}}")
    return ign_service(world, "set_pose", "ignition.msgs.Pose", "ignition.msgs.Boolean", req, 3000)
