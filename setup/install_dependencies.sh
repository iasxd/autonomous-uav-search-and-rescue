#!/usr/bin/env bash
# One-shot setup for the disaster-relief UAV simulation on Ubuntu 24.04 (incl. WSL2):
#   ROS 2 Jazzy + Gazebo Harmonic (ros_gz) + PX4 SITL + Micro XRCE-DDS Agent + px4_msgs
#   + YOLO (Ultralytics) + colcon build of this workspace.
#
# Usage:   ./setup/install_dependencies.sh            (everything)
#          SKIP_PX4=1 ./setup/install_dependencies.sh (if PX4 is already built)
# Env:     PX4_DIR (default ~/PX4-Autopilot), PX4_VERSION (v1.18.0), PX4_MSGS_BRANCH (release/1.18),
#          XRCE_VERSION (v2.4.3), TORCH_INDEX (auto: CUDA 13.0 wheels if an NVIDIA GPU is visible,
#          otherwise CPU wheels)
#
# Needs sudo and ~15 GB of disk; PX4's build alone takes 10-20 min.
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PX4_VERSION="${PX4_VERSION:-v1.18.0}"
PX4_MSGS_BRANCH="${PX4_MSGS_BRANCH:-release/1.18}"
XRCE_VERSION="${XRCE_VERSION:-v2.4.3}"
if [[ -z "${TORCH_INDEX+x}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    TORCH_INDEX=https://download.pytorch.org/whl/cu130     # ~3 GB; YOLO inference ~10x faster
  else
    TORCH_INDEX=https://download.pytorch.org/whl/cpu
  fi
fi
ROS_DISTRO=jazzy

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

. /etc/os-release
if [[ "${VERSION_ID}" != "24.04" ]]; then
  echo "This script targets Ubuntu 24.04 (found ${VERSION_ID}). ROS 2 Jazzy + Gazebo Harmonic + PX4 >= 1.16 are required."
  exit 1
fi

# ----------------------------------------------------------------- ROS 2 Jazzy
if [[ ! -f /opt/ros/${ROS_DISTRO}/setup.bash ]]; then
  say "Installing ROS 2 ${ROS_DISTRO}"
  sudo apt-get update
  sudo apt-get install -y software-properties-common curl
  sudo add-apt-repository -y universe
  ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
    | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${VERSION_CODENAME}_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
fi
say "Installing ROS 2 packages (ros_gz pulls in Gazebo Harmonic)"
sudo apt-get update
sudo apt-get install -y \
  ros-${ROS_DISTRO}-desktop ros-dev-tools \
  ros-${ROS_DISTRO}-ros-gz ros-${ROS_DISTRO}-vision-msgs ros-${ROS_DISTRO}-tf2-ros \
  python3-colcon-common-extensions python3-pip python3-numpy git cmake build-essential

# ------------------------------------------------------------------- PX4 SITL
if [[ -z "${SKIP_PX4:-}" ]]; then
  if [[ ! -d "${PX4_DIR}/.git" ]]; then
    say "Cloning PX4-Autopilot ${PX4_VERSION} into ${PX4_DIR}"
    git clone --recursive --branch "${PX4_VERSION}" https://github.com/PX4/PX4-Autopilot.git "${PX4_DIR}"
  fi
  say "PX4 toolchain (Tools/setup/ubuntu.sh --no-nuttx; installs gz-harmonic dev packages)"
  (cd "${PX4_DIR}" && bash ./Tools/setup/ubuntu.sh --no-nuttx)
  say "Building PX4 SITL (make px4_sitl)"
  (cd "${PX4_DIR}" && make px4_sitl)
fi
test -x "${PX4_DIR}/build/px4_sitl_default/bin/px4" || { echo "PX4 SITL binary missing in ${PX4_DIR}"; exit 1; }
test -d "${PX4_DIR}/Tools/simulation/gz/models/x500_base" || {
  echo "PX4 gz models missing: run 'git submodule update --init --recursive' in ${PX4_DIR}"; exit 1; }

# ------------------------------------------------------- Micro XRCE-DDS Agent
if ! command -v MicroXRCEAgent >/dev/null; then
  say "Building Micro-XRCE-DDS-Agent ${XRCE_VERSION}"
  rm -rf /tmp/Micro-XRCE-DDS-Agent
  git clone -b "${XRCE_VERSION}" --depth 1 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git /tmp/Micro-XRCE-DDS-Agent
  cmake -S /tmp/Micro-XRCE-DDS-Agent -B /tmp/Micro-XRCE-DDS-Agent/build
  cmake --build /tmp/Micro-XRCE-DDS-Agent/build -j"$(nproc)"
  sudo cmake --install /tmp/Micro-XRCE-DDS-Agent/build
  sudo ldconfig /usr/local/lib/
fi

# ------------------------------------------------------------------- px4_msgs
if [[ ! -d "${WS}/src/px4_msgs" ]]; then
  say "Cloning px4_msgs (${PX4_MSGS_BRANCH}) - must match the PX4 firmware version"
  git clone -b "${PX4_MSGS_BRANCH}" --depth 1 https://github.com/PX4/px4_msgs.git "${WS}/src/px4_msgs"
fi

# ------------------------------------------------------------- YOLO (Python)
say "Installing YOLO (Ultralytics) for the user"
# numpy<2: ROS 2 Jazzy's Python bindings are built against numpy 1.26.
# opencv-python<4.12: newer wheels require numpy 2.
PIP="python3 -m pip install --user --break-system-packages"
if [[ -n "${TORCH_INDEX}" ]]; then
  ${PIP} torch torchvision --index-url "${TORCH_INDEX}"
  # pip keeps an already-installed CPU build if its version is higher: force the CUDA build.
  if [[ "${TORCH_INDEX}" == *cu1* ]] && ! python3 -c "import torch, torchvision, sys
from torchvision.ops import nms
sys.exit(0 if torch.cuda.is_available() and nms(torch.zeros(1, 4, device='cuda'), torch.ones(1, device='cuda'), 0.5).numel() else 1)" 2>/dev/null; then
    ${PIP} --force-reinstall --no-deps torch torchvision --index-url "${TORCH_INDEX}"
  fi
fi
# pandas<2.3: pandas 3 needs numpy 2.
${PIP} "numpy<2" "opencv-python<4.12" "pandas<2.3" "ultralytics>=8.1"
mkdir -p "$HOME/.cache/disaster_relief_uav/weights"
python3 -c "from ultralytics import YOLO; YOLO('$HOME/.cache/disaster_relief_uav/weights/yolov8n.pt')" \
  || echo "WARN: could not pre-download yolov8n.pt (it will download on first launch)"

set +u; source /opt/ros/${ROS_DISTRO}/setup.bash; set -u

# ----------------------------------------------------------------- build ws
say "Building the workspace"
cd "${WS}"
if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
  sudo rosdep init || true
fi
rosdep update || echo "WARN: rosdep update failed (not fatal: all dependencies were installed above)"
rosdep install --from-paths src --ignore-src -y --rosdistro ${ROS_DISTRO} \
  --skip-keys "px4_msgs python3-numpy" || true
colcon build --symlink-install

say "Done. Next:"
echo "  source ${WS}/install/setup.bash"
echo "  ros2 launch disaster_relief_uav disaster_relief.launch.py px4_dir:=${PX4_DIR}"
echo "  (or simply: ${WS}/run_disaster_relief.sh)"
