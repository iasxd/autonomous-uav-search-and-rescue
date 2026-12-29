# Emitted once per package when it comes to rest after being dropped.
std_msgs/Header header          # frame_id = map (world ENU)
uint8 bay                       # 1-based payload bay
geometry_msgs/Point release_position   # package position at release [m]
geometry_msgs/Point landed_position    # package resting position [m]
float32 fall_time               # release -> touchdown [s]
float32 impact_speed            # peak speed during the fall [m/s]
