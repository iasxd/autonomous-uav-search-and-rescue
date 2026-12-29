# A geotagged survivor detected by the UAV.
uint8 STATUS_CANDIDATE = 0      # seen, not yet enough detections
uint8 STATUS_CONFIRMED = 1      # confirmed by repeated detections, awaiting delivery
uint8 STATUS_VERIFYING = 2      # UAV hovering overhead to refine position / await operator
uint8 STATUS_DELIVERING = 3     # UAV en route / descending to drop point
uint8 STATUS_DELIVERED = 4      # package released over the survivor
uint8 STATUS_REJECTED = 5       # not re-detected during verification (false positive)
uint8 STATUS_NO_PAYLOAD = 6     # confirmed but no packages left

uint32 id
uint8 status
geometry_msgs/Point position        # world (ENU, Gazebo / RViz "map") frame [m]
float64 latitude                    # WGS84 [deg]
float64 longitude                   # WGS84 [deg]
float32 confidence                  # mean YOLO confidence
uint32 detection_count
builtin_interfaces/Time first_seen
builtin_interfaces/Time last_seen
geometry_msgs/Point package_landed  # world position where the package came to rest (if delivered)
float32 delivery_error              # horizontal distance package <-> survivor [m], -1 if unknown
