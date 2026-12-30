#!/usr/bin/env python3
"""Help patrol on the real TurtleBot 4 (simple demo), run on the laptop.

The robot runs its usual bringup (Create 3 base, RPLIDAR, OAK-D); the laptop is on the same
network with the same ROS_DOMAIN_ID and RMW, without ROS_LOCALHOST_ONLY / IGN_IP.
No map and no Nav2: help_manager in "demo" mode watches (optionally turning slowly), drives
straight to a person lying or sitting on the floor with /cmd_vel (stops early if the LiDAR sees
anything within 0.45 m ahead), asks, reads the raised hand, and logs everything in odom.

    ros2 launch turtlebot4_help_patrol real.launch.py
    ros2 launch turtlebot4_help_patrol real.launch.py image_topic:=/oakd/rgb/preview/image_raw/compressed compressed:=true
    ros2 launch turtlebot4_help_patrol real.launch.py posture_model:=geometry turn_speed:=0.2
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

PKG = "turtlebot4_help_patrol"


def generate_launch_description():
    pkg = get_package_share_directory(PKG)
    cfg = os.path.join(pkg, "config", "help.yaml")
    data = os.path.expanduser("~/tb4_help_data")
    L = LaunchConfiguration
    args = [
        DeclareLaunchArgument("image_topic", default_value="/oakd/rgb/preview/image_raw"),
        DeclareLaunchArgument("compressed", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("camera_info_topic", default_value="/oakd/rgb/preview/camera_info"),
        DeclareLaunchArgument("posture_model", default_value="geometry", choices=["learned", "geometry", "person_only"],
                              description="geometry: pretrained YOLO11-pose + rules (no simulated training data)"),
        DeclareLaunchArgument("posture_weights", default_value=os.path.join(pkg, "weights", "posture_sim.pt"),
                              description="used with posture_model:=learned"),
        DeclareLaunchArgument("pose_weights", default_value=os.path.join(data, "models", "yolo11n-pose.pt")),
        DeclareLaunchArgument("turn_speed", default_value="0.0", description="rad/s while watching (0: stay still)"),
        DeclareLaunchArgument("approach_floor", default_value="1.9"),
        DeclareLaunchArgument("log_dir", default_value=os.path.expanduser("~/tb4_help_logs")),
        DeclareLaunchArgument("tts", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("rviz", default_value="false", choices=["true", "false"]),
    ]
    tf = [("/tf", "tf"), ("/tf_static", "tf_static")]
    nodes = [
        Node(package=PKG, executable="people_perception", name="people_perception", output="screen", remappings=tf,
             parameters=[cfg, {"camera_hfov": 0.0, "global_frame": "odom", "image_topic": L("image_topic"),
                               "compressed": PythonExpression(["'", L("compressed"), "' == 'true'"]),
                               "camera_info_topic": L("camera_info_topic"), "posture_model": L("posture_model"),
                               "posture_weights": L("posture_weights"), "pose_weights": L("pose_weights")}]),
        Node(package=PKG, executable="people_tracker", name="people_tracker", output="screen",
             parameters=[cfg, {"global_frame": "odom"}]),
        Node(package=PKG, executable="help_manager", name="help_manager", output="screen", remappings=tf,
             parameters=[cfg, {"mode": "demo", "global_frame": "odom", "map_yaml": "", "log_dir": L("log_dir"),
                               "demo_turn_speed": L("turn_speed"), "approach_floor": L("approach_floor"),
                               "alert_wait": 60.0}]),
        Node(package=PKG, executable="feedback", name="feedback", output="screen",
             parameters=[cfg, {"tts": PythonExpression(["'", L("tts"), "' == 'true'"])}]),
        Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
             arguments=["-d", os.path.join(pkg, "rviz", "help_patrol.rviz"), "-f", "odom"],
             condition=IfCondition(L("rviz"))),
    ]
    return LaunchDescription(args + nodes)
