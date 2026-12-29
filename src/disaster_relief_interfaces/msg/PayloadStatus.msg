std_msgs/Header header
uint8 packages_total
uint8 packages_remaining
uint8 next_bay                 # 1-based bay that will be released next (0 = empty)
float64 servo_angle            # commanded release-rod angle [rad]
bool[] bay_attached            # per bay, as reported by Gazebo DetachableJoint state
string last_event
