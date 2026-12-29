#!/usr/bin/env bash
# Launch the complete disaster-relief simulation. Extra args are passed to ros2 launch, e.g.
#   ./run_disaster_relief.sh auto_confirm:=false device:=0 gui:=false
set -eo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"

source /opt/ros/jazzy/setup.bash
source "${WS}/install/setup.bash"

# Leftovers from a previous run block PX4 instance 0 / the XRCE port.
pkill -x px4 2>/dev/null || true
pkill -x MicroXRCEAgent 2>/dev/null || true
pkill -f "gz sim" 2>/dev/null || true

exec ros2 launch disaster_relief_uav disaster_relief.launch.py px4_dir:="${PX4_DIR}" "$@"
