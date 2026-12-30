# TurtleBot 4 patrol for people who need help, with gesture interaction

Final project for a ROS course. A TurtleBot 4 patrols a simulated care home in Gazebo. The robot camera runs YOLO11 to find people lying or sitting on the floor and people waving for the robot. The robot moves closer, takes a close look to confirm, then asks with its light ring, a beep and a spoken question. If the person raises a hand, the robot marks them as OK and continues. If there is no answer, it raises an alert and saves a photo, the position and the time.

![Demo patrol](docs/demo.gif)

Left: robot camera with YOLO boxes. Right: map, path and events (green: OK, red: alert, grey: ignored after a close look). Patrol parts are sped up.

![The robot asks and reads the answer](docs/storyboard.jpg)

## Nodes

- `people_perception`: YOLO11-pose (person and 17 keypoints) together with a posture detector trained on auto-labelled simulation images. The distance to a person comes from projecting their feet onto the floor, or from the LiDAR when the feet are out of view.
- `people_tracker`: keeps an id per person, smooths the posture, measures how long they stay still, recognises a raised hand and a wave.
- `help_manager`: patrols with Nav2, stops 1.9 m from the person, confirms, asks, decides OK or alert, and gets itself free when Nav2 cannot reach a goal. Writes an HTML report at the end of each round.
- `feedback`: Create 3 light ring and beeps, spoken sentences with `espeak-ng`.
- `scenario_runner`, `evaluator`: place people and look-alike objects, make a person fall during the round, answer from the scenario, and score the round against the ground truth.

Over 4 rounds with randomly placed people, the robot found 8/8 people who needed help, decided correctly for all 8 and raised no false alert.

## Install (Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress)

```bash
sudo apt install ros-humble-desktop ros-humble-turtlebot4-simulator ros-humble-turtlebot4-navigation \
     ros-humble-nav2-bringup python3-pip espeak-ng
pip3 install ultralytics "numpy<2"
mkdir -p ~/tb4_ws/src && cd ~/tb4_ws/src
git clone https://github.com/Khanhkhan1/turtlebot4_help_patrol.git
cd ~/tb4_ws && rosdep install --from-paths src -iy && colcon build && source install/setup.bash
# people models from Gazebo Fuel, downloaded once
for m in "Standing person" "Walking person" "Casual female" "MaleVisitorOnPhone" "FemaleVisitor" "Scrubs" "OpScrubs" \
         "Rescue Randy" "Rescue Randy Sitting" "PatientWheelChair" "TrolleyBedPatient" "Suitcase1"; do
  ign fuel download -u "https://fuel.gazebosim.org/1.0/OpenRobotics/models/${m// /%20}"; done
```

The posture detector weights are in `turtlebot4_help_patrol/weights/`. YOLO11n-pose is downloaded to `~/tb4_help_data/models/` on the first run.

## Run

```bash
ros2 launch turtlebot4_help_patrol sim.launch.py                              # demo round: Gazebo, RViz and the nodes
ros2 launch turtlebot4_help_patrol sim.launch.py scenario:=random seed:=1     # people and objects placed at random
ros2 service call /help_manager/acknowledge help_patrol_msgs/srv/Acknowledge "{id: 0}"   # staff acknowledge an alert
ros2 launch turtlebot4_help_patrol real.launch.py                             # real robot, laptop on the robot's network
```

Each round writes `report.html`, `events.jsonl` and the photos in `snapshots/` to `~/tb4_help_logs/<run>/`. Some parameters: `posture_model:=geometry` (YOLO11-pose and geometric rules only), `gui:=false`, `rviz:=false`, `tts:=false`.

Run several rounds and score them, and run the tests (from the `turtlebot4_help_patrol/` folder):

```bash
python3 tools/run_experiment.py --out ~/tb4_help_logs/exp --scenario random \
    --configs posture_model:=learned posture_model:=geometry --seeds 1 2
python3 -m pytest test
```
