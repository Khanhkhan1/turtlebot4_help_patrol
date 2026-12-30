#!/usr/bin/env python3
"""Help patrol in simulation: TurtleBot 4 in the care home (Ignition Gazebo Fortress), AMCL on the
rasterised map, Nav2, the camera-AI pipeline (people_perception -> people_tracker -> help_manager
-> feedback) and a scenario (people, falls, scripted answers).

Linux: Gazebo opens with its window (gui:=false for the server only). macOS (RoboStack) runs the
server only; macos_library_path() and render_engine() only act there.

    ros2 launch turtlebot4_help_patrol sim.launch.py scenario:=demo                 # demo patrol (video)
    ros2 launch turtlebot4_help_patrol sim.launch.py scenario:=random seed:=3       # experiment run
    ros2 launch turtlebot4_help_patrol sim.launch.py posture_model:=geometry        # no trained detector
"""
import os
import re
import sys
import time

import xacro
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, SetLaunchConfiguration, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node

PKG = "turtlebot4_help_patrol"
ROBOT_NAME = "turtlebot4"
SPAWN = ("-4.6", "0.0", "0.0")      # also AMCL's initial pose (config/localization.yaml)

SENSOR_RATES = {"rplidar": 10, "cliff_": 10, "ir_intensity_": 10}
PROXIMITY_SENSORS = ("cliff_", "ir_intensity_")


def drop_sensors(urdf, prefixes):
    return re.sub(
        r'<sensor[^>]*name="(' + "|".join(prefixes) + r')[^"]*"[^>]*>.*?</sensor>', "", urdf, flags=re.S)


def throttle_sensors(urdf, rates):
    def set_rate(match):
        name, body = match.group(1), match.group(2)
        for prefix, rate in rates.items():
            if name.startswith(prefix):
                body = re.sub(r"<update_rate>[^<]*</update_rate>", f"<update_rate>{rate}</update_rate>", body, count=1)
        return match.group(0)[: match.start(2) - match.start(0)] + body + "</sensor>"
    return re.sub(r'<sensor[^>]*name="([^"]+)"[^>]*>(.*?)</sensor>', set_rate, urdf, flags=re.S)


def configure_camera(urdf, width, height, far, depth):
    """OAK-D in the sim: resolution, far clip, image noise; a plain camera (no depth image or
    point cloud to render and bridge) unless depth:=true. Same sensor name, so the topics
    /oakd/rgb/preview/image_raw and camera_info do not change."""
    def edit(match):
        s = match.group(0)
        s = re.sub(r"<width>\d+</width>", f"<width>{width}</width>", s)
        s = re.sub(r"<height>\d+</height>", f"<height>{height}</height>", s)
        s = re.sub(r"<far>[^<]*</far>", f"<far>{far}</far>", s)
        if "<noise>" not in s:
            s = s.replace("</camera>", "<noise><type>gaussian</type><mean>0</mean><stddev>0.007</stddev></noise></camera>")
        if not depth:
            s = s.replace('type="rgbd_camera"', 'type="camera"')
        return s
    return re.sub(r'<sensor[^>]*name="rgbd_camera"[^>]*>.*?</sensor>', edit, urdf, flags=re.S)


def macos_library_path(extra=()):
    """macOS strips DYLD_LIBRARY_PATH from `ros2 launch` (SIP): rebuild it from AMENT_PREFIX_PATH
    so the Create 3 composable nodes can dlopen their component libraries."""
    if sys.platform != "darwin":
        return []
    prefixes = list(extra) + os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)
    libs = [os.path.join(p, "lib") for p in prefixes if p]
    return [SetEnvironmentVariable("DYLD_LIBRARY_PATH", os.pathsep.join(libs))]


def gz_ros2_control_prefix():
    """The Create 3 base is driven by gz_ros2_control (libign_ros2_control-system): on Linux the
    ros-humble-ign-ros2-control package (found on AMENT_PREFIX_PATH), on macOS a source build in
    ~/ros2_ws/install/gz_ros2_control. TB4_GZ_ROS2_CONTROL_PREFIX overrides the location."""
    lib = "libign_ros2_control-system" + (".dylib" if sys.platform == "darwin" else ".so")
    candidates = [os.environ.get("TB4_GZ_ROS2_CONTROL_PREFIX", "")]
    candidates += os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)
    candidates += [os.path.expanduser("~/ros2_ws/install/gz_ros2_control")]
    return next((p for p in candidates if p and os.path.exists(os.path.join(p, "lib", lib))), None)


def gz_ros2_control_env(prefix):
    """Gazebo must find the system plugin, and pluginlib its hardware plugin (ament index)."""
    if prefix is None:
        return []
    out = [AppendEnvironmentVariable(name, os.path.join(prefix, "lib"))
           for name in ("IGN_GAZEBO_SYSTEM_PLUGIN_PATH", "GZ_SIM_SYSTEM_PLUGIN_PATH")]
    if prefix not in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        out.append(SetEnvironmentVariable(
            "AMENT_PREFIX_PATH", os.pathsep.join([prefix, os.environ.get("AMENT_PREFIX_PATH", "")])))
    return out


def render_engine():
    """Patched ogre1 plugin (GPU lidar fix on Apple Silicon), see turtlebot4_bai04/macos."""
    workspace = os.path.dirname(os.path.dirname(get_package_prefix(PKG)))
    plugin = os.environ.get(
        "TB4_OGRE_PLUGIN", os.path.join(workspace, "ext", "render_plugins", "libignition-rendering6-ogre.dylib"))
    return plugin if os.path.exists(plugin) else "ogre"


def robot_state_publisher(context):
    cfg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    urdf = xacro.process_file(
        os.path.join(get_package_share_directory("turtlebot4_description"), "urdf", cfg("model"), "turtlebot4.urdf.xacro"),
        mappings={"gazebo": "ignition", "namespace": ""},
    ).toxml()
    urdf = urdf.replace("<render_engine>ogre</render_engine>", f"<render_engine>{render_engine()}</render_engine>")
    rates = dict(SENSOR_RATES, rgbd_camera=float(cfg("camera_rate")))
    urdf = throttle_sensors(urdf, rates)
    urdf = configure_camera(urdf, cfg("camera_width"), cfg("camera_height"), 12, cfg("camera_depth") == "true")
    urdf = drop_sensors(urdf, PROXIMITY_SENSORS)
    use_sim_time = True
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             output="log", parameters=[{"use_sim_time": use_sim_time, "robot_description": urdf}]),
        Node(package="joint_state_publisher", executable="joint_state_publisher", name="joint_state_publisher",
             output="log", parameters=[{"use_sim_time": use_sim_time}]),
    ]


def generate_launch_description():
    pkg = get_package_share_directory(PKG)
    pkg_tb4_desc = get_package_share_directory("turtlebot4_description")
    pkg_tb4_ign = get_package_share_directory("turtlebot4_ignition_bringup")
    pkg_tb4_nav = get_package_share_directory("turtlebot4_navigation")
    pkg_create_desc = get_package_share_directory("irobot_create_description")
    pkg_create_common = get_package_share_directory("irobot_create_common_bringup")
    pkg_create_ign = get_package_share_directory("irobot_create_ignition_bringup")
    pkg_ros_gz_sim = get_package_share_directory("ros_gz_sim")

    world = LaunchConfiguration("world")
    model = LaunchConfiguration("model")
    cfg = os.path.join(pkg, "config", "help.yaml")
    data = os.path.expanduser("~/tb4_help_data")     # pose model downloaded here on first use

    args = [
        DeclareLaunchArgument("world", default_value="care_home"),
        DeclareLaunchArgument("model", default_value="lite", choices=["lite", "standard"]),
        DeclareLaunchArgument("namespace", default_value=""),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("x", default_value=SPAWN[0]),
        DeclareLaunchArgument("y", default_value=SPAWN[1]),
        DeclareLaunchArgument("yaw", default_value=SPAWN[2]),
        DeclareLaunchArgument("camera_width", default_value="640"),
        DeclareLaunchArgument("camera_height", default_value="480"),
        DeclareLaunchArgument("camera_rate", default_value="10"),
        DeclareLaunchArgument("camera_depth", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("map", default_value=os.path.join(pkg, "maps", "care_home.yaml")),
        DeclareLaunchArgument("posture_model", default_value="learned", choices=["learned", "geometry", "person_only"]),
        DeclareLaunchArgument("posture_weights", default_value=os.path.join(pkg, "weights", "posture_sim.pt")),
        DeclareLaunchArgument("pose_weights", default_value=os.path.join(data, "models", "yolo11n-pose.pt")),
        DeclareLaunchArgument("scenario", default_value="demo", description="scenarios/<name>.yaml, or none"),
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("rounds", default_value="1"),
        DeclareLaunchArgument("log_dir", default_value=os.path.expanduser("~/tb4_help_logs")),
        DeclareLaunchArgument("run_name", default_value="", description="Default: run_<date>_<time>"),
        DeclareLaunchArgument("tts", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("gui", default_value="false" if sys.platform == "darwin" else "true",
                              choices=["true", "false"], description="Gazebo window (false: server only)"),
    ]
    run_name = OpaqueFunction(function=lambda context: [SetLaunchConfiguration(
        "run_name", LaunchConfiguration("run_name").perform(context) or time.strftime("run_%Y%m%d_%H%M%S"))])

    resource_paths = [
        AppendEnvironmentVariable(name, path)
        for name in ("IGN_GAZEBO_RESOURCE_PATH", "GZ_SIM_RESOURCE_PATH")
        for path in (os.path.join(pkg, "worlds"), os.path.join(pkg, "models"), os.path.dirname(pkg_tb4_desc),
                     os.path.dirname(pkg_create_desc))
    ]

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_ros_gz_sim, "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": [PythonExpression(["'' if '", LaunchConfiguration("gui"), "' == 'true' else '-s '"]),
                                      "-r -v 2 ", world, ".sdf"]}.items(),
    )
    clock_bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge", output="log",
                        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"])

    robot = GroupAction([
        OpaqueFunction(function=robot_state_publisher),
        Node(package="ros_gz_sim", executable="create", output="log",
             arguments=["-name", ROBOT_NAME, "-x", LaunchConfiguration("x"), "-y", LaunchConfiguration("y"),
                        "-z", "0.0", "-Y", LaunchConfiguration("yaw"), "-topic", "robot_description"]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_tb4_ign, "launch", "ros_ign_bridge.launch.py")),
            launch_arguments={"model": model, "robot_name": ROBOT_NAME, "dock_name": "standard_dock",
                              "namespace": "", "world": world}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_create_common, "launch", "create3_nodes.launch.py")),
            launch_arguments={"namespace": ""}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_create_ign, "launch", "create3_ignition_nodes.launch.py")),
            launch_arguments={"robot_name": ROBOT_NAME, "dock_name": "standard_dock"}.items()),
        Node(package="tf2_ros", executable="static_transform_publisher", name="rplidar_stf", output="log",
             arguments=["0", "0", "0", "0", "0", "0", "rplidar_link", f"{ROBOT_NAME}/rplidar_link/rplidar"]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="camera_stf", output="log",
             arguments=["0", "0", "0", "1.5707", "-1.5707", "0", "oakd_rgb_camera_optical_frame",
                        f"{ROBOT_NAME}/oakd_rgb_camera_frame/rgbd_camera"]),
    ])

    navigation = TimerAction(period=8.0, actions=[
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_tb4_nav, "launch", "localization.launch.py")),
            launch_arguments={"namespace": "", "use_sim_time": "true", "map": LaunchConfiguration("map"),
                              "params": os.path.join(pkg, "config", "localization.yaml")}.items()),
        TimerAction(period=4.0, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(pkg_tb4_nav, "launch", "nav2.launch.py")),
                launch_arguments={"namespace": "", "use_sim_time": "true",
                                  "params_file": os.path.join(pkg, "config", "nav2.yaml")}.items()),
        ]),
    ])

    common = {"use_sim_time": True, "log_dir": LaunchConfiguration("log_dir"), "run_name": LaunchConfiguration("run_name")}
    with_scenario = IfCondition(PythonExpression(["'", LaunchConfiguration("scenario"), "' != 'none'"]))
    scenario = TimerAction(period=6.0, actions=[
        Node(package=PKG, executable="scenario_runner", name="scenario_runner", output="screen",
             parameters=[dict(common, scenario=PathJoinSubstitution([pkg, "scenarios", [LaunchConfiguration("scenario"), ".yaml"]]),
                              seed=LaunchConfiguration("seed"), layout=os.path.join(pkg, "config", "world_layout.yaml"),
                              calib=os.path.join(pkg, "config", "people_calib.yaml"),
                              help_config=os.path.join(pkg, "config", "help.yaml"))],
             condition=with_scenario),
    ])
    ai = TimerAction(period=14.0, actions=[
        Node(package=PKG, executable="people_perception", name="people_perception", output="screen",
             parameters=[cfg, {"use_sim_time": True, "posture_model": LaunchConfiguration("posture_model"),
                               "posture_weights": LaunchConfiguration("posture_weights"),
                               "pose_weights": LaunchConfiguration("pose_weights")}]),
        Node(package=PKG, executable="people_tracker", name="people_tracker", output="screen",
             parameters=[cfg, {"use_sim_time": True}]),
        Node(package=PKG, executable="feedback", name="feedback", output="screen",
             parameters=[cfg, {"use_sim_time": True,
                               "tts": PythonExpression(["'", LaunchConfiguration("tts"), "' == 'true'"])}]),
    ])
    manager = TimerAction(period=22.0, actions=[
        Node(package=PKG, executable="help_manager", name="help_manager", output="screen",
             parameters=[cfg, dict(common, mode="patrol", map_yaml=LaunchConfiguration("map"),
                                   rounds=LaunchConfiguration("rounds"))]),
    ])

    rviz = Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
                arguments=["-d", os.path.join(pkg, "rviz", "help_patrol.rviz")],
                parameters=[{"use_sim_time": True}], respawn=True, respawn_delay=2.0,
                condition=IfCondition(LaunchConfiguration("rviz")))

    control = gz_ros2_control_prefix()
    return LaunchDescription(args + [run_name] + gz_ros2_control_env(control)
                             + macos_library_path([control] if control else []) + resource_paths
                             + [gazebo, clock_bridge, robot, navigation, scenario, ai, manager, rviz])
