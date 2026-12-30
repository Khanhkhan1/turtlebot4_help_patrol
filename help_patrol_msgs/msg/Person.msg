# One person seen by the robot camera (help patrol).
uint32 id                       # track id (0 = single detection, not tracked yet)
string posture                  # normal | sitting_floor | lying_floor | unknown
float32 posture_conf
string gesture                  # none | raise_hand | wave
float32 confidence              # detector confidence
geometry_msgs/Point position    # on the floor, in header.frame_id (map, or odom on the real robot)
float32 distance                # from the camera [m]
float32 top_height              # estimated height of the top of the person above the floor [m]
bool truncated                  # top of the person outside the image
float32 immobile_s              # time without moving [s]
int32[4] bbox                   # x0 y0 x1 y1 [px]
float32[51] keypoints           # COCO-17 (u, v, score), zeros if not available
