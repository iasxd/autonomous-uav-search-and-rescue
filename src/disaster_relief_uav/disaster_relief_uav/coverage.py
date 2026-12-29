"""Area-coverage planning (no ROS dependencies)."""
import math


def lawnmower(x_min, x_max, y_min, y_max, swath, overlap=0.3, start_near=(0.0, 0.0)):
    """Boustrophedon sweep of an axis-aligned rectangle (world ENU).

    Lanes run along world +Y (north) and are stepped along X (east), which
    matches a vehicle flying with yaw = north: the camera's wide image axis then
    points east, across the lanes. ``swath`` is the across-track ground
    footprint; consecutive lanes overlap by ``overlap`` (0..1).

    Returns a list of (x, y) waypoints and the lane spacing actually used.
    """
    width = x_max - x_min
    spacing_max = max(swath * (1.0 - overlap), 1.0)
    n = max(1, int(math.ceil(width / spacing_max)))
    spacing = width / n
    lanes = [x_min + spacing * (i + 0.5) for i in range(n)]
    # start at the corner closest to the vehicle
    if abs(start_near[0] - x_max) < abs(start_near[0] - x_min):
        lanes.reverse()
    up = abs(start_near[1] - y_min) <= abs(start_near[1] - y_max)
    wps = []
    for x in lanes:
        ys = (y_min, y_max) if up else (y_max, y_min)
        wps.append((x, ys[0]))
        wps.append((x, ys[1]))
        up = not up
    return wps, spacing


def path_length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
