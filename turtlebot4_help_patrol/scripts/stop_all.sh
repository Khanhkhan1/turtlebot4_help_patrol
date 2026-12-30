#!/usr/bin/env bash
# Stops everything the help-patrol launches start (use when a run was killed and left
# ros_gz bridges behind: a second /clock publisher breaks TF, AMCL and Nav2 on the next run).
# Launch processes first: the launch respawns RViz2.
for p in "ros2 launch turtlebot4_help_patrol" "ros2 launch turtlebot4_bai0" lib/turtlebot4_help_patrol lib/turtlebot4_bai0 \
         "ign gazebo" ros_gz_bridge/parameter_bridge ros_gz_sim/create \
         irobot_create_nodes irobot_create_ignition_toolbox robot_state_publisher joint_state_publisher \
         static_transform_publisher controller_manager/spawner slam_toolbox /amcl /map_server costmap_filter_info_server \
         controller_server planner_server behavior_server bt_navigator waypoint_follower \
         velocity_smoother smoother_server lifecycle_manager rviz2 gen_people_dataset.py; do
  pkill -9 -f "$p" 2>/dev/null
done
sleep 0.5
left=$(pgrep -fl "ign gazebo|parameter_bridge|rviz2")
[ -n "$left" ] && echo "still running: $left" || echo "stopped"
