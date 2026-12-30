#!/usr/bin/env python3
"""Gazebo (headless) with the warehouse world and the camera bridges for dataset generation.
No robot and no Nav2: tools/gen_sim_dataset.py spawns a free-floating copy of the OAK-D
(same intrinsics, 0.186 m above the floor) and moves it with set_pose.

    ros2 launch turtlebot4_help_patrol datagen.launch.py
    python3 tools/gen_people_dataset.py --out ~/tb4_help_data/sim_v1      # second terminal
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("turtlebot4_help_patrol")
    env = [AppendEnvironmentVariable(name, path)
           for name in ("IGN_GAZEBO_RESOURCE_PATH", "GZ_SIM_RESOURCE_PATH")
           for path in (os.path.join(pkg, "worlds"), os.path.join(pkg, "models"))]
    if sys.platform == "darwin":
        libs = [os.path.join(p, "lib") for p in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep) if p]
        env.append(SetEnvironmentVariable("DYLD_LIBRARY_PATH", os.pathsep.join(libs)))
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": "-s -r -v 2 care_home.sdf"}.items())
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", name="datagen_bridge", output="log",
                  arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
                             "/datacam/image@sensor_msgs/msg/Image[ignition.msgs.Image",
                             "/datacam/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image",
                             "/datacam/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo"])
    return LaunchDescription(env + [gazebo, bridge])
