std_msgs/Header header
string state                   # current mission state machine state
string detail                  # human readable detail
uint32 waypoint_index          # current survey waypoint (0-based)
uint32 waypoint_count
float32 survey_progress        # 0..1 fraction of survey path flown
uint32 survivors_found
uint32 packages_delivered
geometry_msgs/Point position   # vehicle position, world ENU [m]
float32 altitude_agl           # [m]
