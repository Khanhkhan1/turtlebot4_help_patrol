# A help situation handled by the robot.
uint32 id
uint32 person_id
string kind                     # fallen | sitting_floor | call
string state                    # detected | approaching | asking | ok | alert | acknowledged | timeout | lost
geometry_msgs/Point position
builtin_interfaces/Time stamp
string snapshot_path
string note
