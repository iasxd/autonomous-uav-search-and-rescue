# Autonomous Disaster-Relief UAV — Gazebo · PX4 · ROS 2 · YOLO

A complete simulation of a quadcopter that autonomously surveys a flooded village in north Bihar, India, detects
survivors with YOLO, geotags them (world + GPS coordinates), and air-drops medical packages
using a servo-actuated payload mechanism.

![village](src/disaster_relief_uav/docs/world_village.png)

| | |
|---|---|
| ![overview](src/disaster_relief_uav/docs/world_overview.png) | ![layout](src/disaster_relief_uav/docs/layout.png) |
| The flooded village (Gazebo render) | Search area (yellow), planned survey (cyan), survivors (red) |

**Stack:** Ubuntu 24.04 · ROS 2 Jazzy · Gazebo Harmonic · PX4 v1.18 SITL (uXRCE-DDS) · Ultralytics YOLO

---

## 1. Quick start

```bash
cd ~/ros_ws
./setup/install_dependencies.sh      # ROS 2, Gazebo, PX4 (clone + build), XRCE agent, px4_msgs, YOLO, colcon build
./run_disaster_relief.sh             # Gazebo + PX4 + all nodes + RViz
```

Options (passed to `ros2 launch`):

```bash
./run_disaster_relief.sh auto_confirm:=false          # operator must approve each drop
./run_disaster_relief.sh deliver_during_survey:=false # finish the survey, then deliver nearest-first
./run_disaster_relief.sh device:=0 yolo_model:=yolov8s.pt   # GPU + larger model
./run_disaster_relief.sh gui:=false                   # no Gazebo window (the camera still renders)
./run_disaster_relief.sh loop:=false                  # fly one mission and stop (default: repeat until Ctrl-C)
```

Manual build/launch:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ros_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch disaster_relief_uav disaster_relief.launch.py px4_dir:=$HOME/PX4-Autopilot
ros2 launch disaster_relief_uav world_only.launch.py          # just the world (no PX4 / mission)
```

A mission takes about 5 simulated minutes: take-off → 4-lane survey → 3 deliveries → return → landing.
By default it then loops: the packages are put back on board and the next mission starts, until you press
Ctrl-C. After each mission a report is written to `~/.ros/disaster_relief/mission_<time>.json` and `survivors_<time>.csv`.

---

## 2. What is in the workspace

```
ros_ws/
├── run_disaster_relief.sh            one-command launcher
├── setup/install_dependencies.sh     full dependency installer (Ubuntu 24.04 / WSL2)
└── src/
    ├── disaster_relief_gui/          Gazebo window plugin: camera locked on the drone
    ├── disaster_relief_interfaces/   msgs: Survivor, SurvivorArray, PayloadStatus, MissionStatus,
    │                                 PackageLanding; srv: ReleasePackage
    ├── px4_msgs/                     (cloned by the installer, branch must match PX4)
    └── disaster_relief_uav/
        ├── disaster_relief_uav/
        │   ├── human_detector.py     YOLO person detection + ray-cast geolocation
        │   ├── mission_manager.py    PX4 offboard state machine: survey / verify / deliver / RTL
        │   ├── payload_controller.py servo + DetachableJoint release, package fall tracking
        │   ├── gz_reload.py         puts dropped packages back in the bays between looped missions
        │   ├── visualizer.py         TF, paths, RViz markers (footprint, survivors, packages)
        │   ├── geometry.py           frames (ENU/NED/FRD), PX4 map projection, camera model
        │   ├── coverage.py           lawnmower planner
        │   └── common.py             QoS, PX4 versioned-topic resolver, odometry buffer
        ├── models/                   x500_relief (UAV), medkit, flood_village (all scenery, baked), 6 villagers
        ├── worlds/disaster_zone.sdf  generated world
        ├── config/                   mission.yaml, bridge.yaml, rviz, gazebo_gui.config, survivors_ground_truth.yaml
        ├── launch/                   disaster_relief.launch.py, world_only.launch.py
        ├── weights/                  relief_person_yolov8n.pt (YOLOv8n fine-tuned on aerial sim frames)
        ├── tools/                    world generator, people builder, layout map, screenshots,
        │                             offline mission dry run, detector dataset generator + trainer
        └── test/                     geometry / planner / mesh / odometry-buffer tests
```

---

## 3. System architecture

```
 Gazebo Harmonic (disaster_zone.sdf)                         ROS 2 Jazzy
 ┌──────────────────────────────────┐   ros_gz_bridge   ┌───────────────────────────────────────┐
 │ x500_relief_0                    │ ───────────────▶  │ /uav/camera/image_raw, camera_info     │
 │  • 4 motors, IMU, baro, mag, GNSS│ ◀───────────────  │ /uav/payload/servo_cmd, bay_N/detach   │
 │  • nadir camera 960x720 @5 Hz    │                   │ /model/medkit_N/odometry, bay_N/state  │
 │  • release servo + 3 Detachable  │                   │                                        │
 │    Joints ── medkit_1..3         │                   │  human_detector ──/uav/detections──┐   │
 │ 6 survivors, flood village       │                   │                                    ▼   │
 └───────────────┬──────────────────┘                   │  mission_manager ──ReleasePackage──▶   │
                 │ gz-transport                         │        ▲  │         payload_controller │
         ┌───────▼────────┐  uXRCE-DDS  ┌─────────────┐  │  /fmu/out/*  /fmu/in/* (offboard)      │
         │ PX4 SITL (gz_  │◀───────────▶│ MicroXRCE   │◀▶│  visualizer ──▶ RViz                    │
         │ bridge attach) │   UDP 8888  │ Agent       │  └───────────────────────────────────────┘
         └────────────────┘             └─────────────┘
```

* **Gazebo** runs as a server that renders the camera off-screen (GPU via EGL), plus an optional GUI
  client.
* **PX4** runs in *standalone / attach* mode (`PX4_GZ_STANDALONE=1`, `PX4_GZ_MODEL_NAME=x500_relief_0`):
  the UAV, the packages and the joints that hold them are all defined in the world file, so the
  payload can be attached at start-up.
* **Flight control:** PX4 offboard position+velocity setpoints from `mission_manager` at 20 Hz.
  Setpoints come from an acceleration- and speed-limited "carrot" (1.5 m/s², 3.5 m/s while scanning).
  This keeps tilt low, so the camera footprint is stable during detection.

---

## 4. Components

### 4.1 UAV model: `models/x500_relief`
* PX4's Holybro X500 (`x500_base`, merged from your PX4 checkout) with stock sensors and motor
  dynamics. `motorConstant` is +25 % so that the loaded vehicle (+0.6 kg) hovers at ~60 % thrust like
  the stock x500.
* **Downward camera:** 960×720, HFOV 1.3 rad, 5 Hz (YOLO uses 4 Hz), Gaussian noise. It is mounted 0.25 m forward,
  so the landing skids stay out of frame. Image top = nose, image right = right wing.
* **Payload bay:** three 0.15 kg medkits in a row under the frame, each held by a
  `gz::sim::systems::DetachableJoint`. A release rod on a revolute joint driven by
  `JointPositionController` (`/uav/payload/servo_cmd`) turns 60° per bay; the joint for that bay is
  then detached.

### 4.2 Environment: flooded village, north Bihar (`tools/generate_environment.py`)
The world is set in the flood plains near Darbhanga (26.154° N, 85.892° E). A pure-Python (stdlib only)
generator builds every texture (PNG) and mesh (OBJ):
* **Flood:** silt-brown water over everything except patches of high ground. A road embankment was breached by
  the river; rice fields, water hyacinth and drifting planks lie around it.
* **Houses:** painted flat-roof *pucca* houses with black water tanks and a brown tide mark, unplastered brick
  houses, thatched mud huts and tin-roof sheds. Several stand in the water; two huts have collapsed.
* **Village life:** temple with shikhara and saffron flag, hand pumps, haystacks, auto-rickshaws, a stranded bus,
  country boats, power poles, brick-paved lane; coconut palms, banana clumps and mango trees.
* **Relief:** helipad (UAV home) and tents beside the village school, orange rescue boats, tarpaulin shelters and
  sandbags on the embankment.
* **Survivors:** 6 villagers on the embankment and on high ground. The generator checks that they and their drop
  points are dry and clear of obstacles. Ground truth goes to `config/survivors_ground_truth.yaml`.

The search area is 60×60 m. **Built to be light:**
* All static scenery is baked into one model with one mesh per material: 124 objects become 1 entity,
  36 draw calls and 28k triangles.
* The villagers are Gazebo Fuel people simplified by `tools/build_people.py`: 33k triangles for all six
  (from 149k), one small texture each. Nothing is downloaded at launch.

Regenerate or tweak with `python3 tools/generate_environment.py [--seed N]` (about 4 s), then
`colcon build`. If you change `SEARCH_AREA` or the UAV pose, update `config/mission.yaml` to match.

### Gazebo window controls
The camera is locked on the drone. Wheel or right drag = zoom, left drag = orbit, **F** (or the switch at the
top left) = lock / unlock, middle drag = pan while unlocked. Start distance and angle are in
`config/gazebo_gui.config`.

### 4.3 Human detection & geotagging (`human_detector`)
1. Ultralytics YOLO runs at 4 Hz at 960 px input. The default weights, `weights/relief_person_yolov8n.pt`,
   are YOLOv8n fine-tuned on auto-labelled aerial frames from this simulator (see §6.1). The stock
   COCO `yolov8n.pt` finds only ~9 % of people seen from above. Choose another model with
   `yolo_model:=yolov8n.pt` or `yolo_model:=/path/best.pt`.
2. Each box centre is cast as a ray through the calibrated pinhole model, rotated by the PX4 attitude
   **at the image timestamp** (from an odometry history buffer). The two clocks differ: PX4 stamps
   are time-synced to the XRCE agent's wall clock, and images use Gazebo sim time. The buffer
   therefore tracks the offset between them from each sample's receive time on the node's sim clock.
   Without that correction, geotags shift ~4 m along the flight direction. The ray is intersected with a plane
   0.8 m above the ground (person torso height). Frames with tilt > 25° are not geolocated.
3. Publishes `vision_msgs/Detection2DArray` on `/uav/detections`. The world (ENU) position is in
   `results[0].pose`, and an annotated image (boxes, confidence, world position, lat/lon, HUD) goes to
   `/uav/detections/image`.

### 4.4 Mission (`mission_manager`)
```
WAIT_FOR_PX4 → ARMING → TAKEOFF → SURVEY ──(survivor confirmed)──▶ VERIFY ─▶ [AWAIT_OPERATOR] ─▶ DESCEND
      ▲                                                       │ not re-detected:            │
      └─ RESUME ◀── CLIMB ◀── POST_DROP ◀── RELEASE ◀── HOLD_DROP ◀────────────────────────┘
                                                              REJECTED (false positive)
SURVEY done → deliver remaining (nearest first) → RETURN → LAND → DONE (+ report)
```
* **Survey:** boustrophedon lanes; spacing is computed from the camera footprint at 15 m AGL
  (22.8 m swath, 30 % overlap → 4 lanes, ~0.4 km).
* **Confirmation:** detections are clustered (4 m radius). A cluster with ≥3 hits becomes a
  confirmed survivor with world and WGS84 coordinates (PX4's azimuthal-equidistant projection).
* **False-positive filters:** a cluster also needs a mean YOLO score ≥ 0.5
  (`min_cluster_confidence`). Detections within 2.5 m of a landed medkit are ignored, because the
  box seen from above can look like a person (`package_exclusion_radius`).
* **Verification:** the UAV hovers overhead for 4 s; ≥2 nadir re-detections refine the drop point.
  Otherwise the survivor is rejected as a false positive.
* **Delivery:** the drop point is 1.5 m beside the survivor, on the side towards the base
  (`drop_offset`). Dropping right on top would hit a standing person's head and bounce off
  several metres. Descend to 8 m, hold until position error < 0.4 m and speed < 0.25 m/s for 2 s,
  call `/uav/payload/release`, wait, climb, and resume the survey where it left off.
* **Operator mode** (`auto_confirm:=false`):
  `ros2 service call /uav/mission/confirm_delivery std_srvs/srv/Trigger` (or `reject_delivery`).
* **Abort:** `ros2 service call /uav/mission/abort std_srvs/srv/Trigger` → return home and land. This also
  ends the loop.
* **Loop** (`loop:=true`, the launch default): after landing the UAV waits `loop_pause` seconds (8), calls
  `/uav/payload/reload`, clears the survivor list and flies again. Gazebo and PX4 keep running. The loop
  stops if PX4 leaves offboard mode or the packages can't be reloaded.
* When out of packages, survivors are still geotagged and reported (`NO_PAYLOAD`).

### 4.5 Payload (`payload_controller`)
`/uav/payload/release` (`disaster_relief_interfaces/srv/ReleasePackage`, `bay: 0` = next) →
servo to `bay × 60°` → after 0.6 s publish `/uav/payload/bay_N/detach`. The package falls under
gravity in Gazebo physics. Its odometry is tracked until it comes to rest, and
`/uav/payload/landed` reports the landing point, fall time and impact speed. The mission then
computes the **drop error** relative to the planned drop point, and logs the distance to the survivor.

`/uav/payload/reload` teleports the dropped packages back under the landed UAV and re-creates their joints
(uses the Gazebo Python bindings, `python3-gz-transport13`, part of `gz-harmonic`).

Manual test: `ros2 service call /uav/payload/release_next std_srvs/srv/Trigger`

### 4.6 Visualisation
* **Gazebo:** 3D world, UAV, falling packages.
* **RViz** (`config/disaster_relief.rviz`):
  * live YOLO image panel;
  * planned survey (cyan) and flown path (green);
  * camera ground footprint;
  * survivors, coloured by status and labelled with ID, GPS, hits, confidence and drop error;
  * raw detections, packages, release→landing lines, mission HUD.

---

## 5. ROS 2 interface

| Topic / service | Type | Direction |
|---|---|---|
| `/uav/camera/image_raw`, `/uav/camera/camera_info` | sensor_msgs/Image, CameraInfo | Gazebo → ROS |
| `/uav/detections` | vision_msgs/Detection2DArray | detector |
| `/uav/detections/image` | sensor_msgs/Image (bgr8) | detector |
| `/uav/detections/world` | geometry_msgs/PoseArray (map) | detector |
| `/uav/survivors` | disaster_relief_interfaces/SurvivorArray (latched) | mission |
| `/uav/mission/status` | disaster_relief_interfaces/MissionStatus | mission |
| `/uav/mission/target` | geometry_msgs/PointStamped | mission |
| `/uav/path/planned`, `/uav/path/flown` | nav_msgs/Path | mission / visualizer |
| `/uav/payload/status` | disaster_relief_interfaces/PayloadStatus | payload |
| `/uav/payload/landed` | disaster_relief_interfaces/PackageLanding | payload |
| `/uav/payload/packages` | geometry_msgs/PoseArray | payload |
| `/uav/payload/servo_cmd` | std_msgs/Float64 | ROS → Gazebo |
| `/uav/payload/bay_N/detach` | std_msgs/Empty | ROS → Gazebo |
| `/uav/markers` | visualization_msgs/MarkerArray | visualizer |
| `/fmu/out/vehicle_odometry`, `vehicle_local_position[_vN]`, `vehicle_status[_vN]` | px4_msgs | PX4 → ROS |
| `/fmu/in/offboard_control_mode`, `trajectory_setpoint`, `vehicle_command` | px4_msgs | ROS → PX4 |
| `/uav/payload/release` | srv ReleasePackage | |
| `/uav/payload/{release_next,reload}`, `/uav/mission/{confirm_delivery,reject_delivery,abort}` | std_srvs/Trigger | |

PX4 ≥ 1.16 appends `_v<N>` to versioned message topics (v1.18: `vehicle_status_v4`,
`vehicle_local_position_v1`). The nodes detect the right name at runtime, so other PX4 releases work
as long as `px4_msgs` matches the firmware.

Useful commands:
```bash
ros2 topic echo /uav/survivors
ros2 topic echo /uav/mission/status --field state
ros2 run rqt_image_view rqt_image_view /uav/detections/image
```

---

## 6. Tools that run without ROS / Gazebo

```bash
cd src/disaster_relief_uav
python3 tools/generate_environment.py        # rebuild textures, models, world, ground truth
python3 tools/render_layout.py --alt 15      # docs/layout.png + survey statistics
python3 tools/render_world.py                # docs/world_*.png (needs Gazebo)
python3 tools/mission_dryrun.py [-q] [--auto-confirm false] [--deliver-after-survey]
python3 -m pytest test/
```
`mission_dryrun.py` runs the real `mission_manager` against a kinematic PX4 stand-in and synthetic
detections. The synthetic detections come from projecting the ground-truth survivors through the
camera model, with pixel noise, misses and one false positive. Use it to tune parameters in seconds.

### 6.1 Training the aerial person detector (needs Gazebo, GPU recommended)

```bash
source /opt/ros/jazzy/setup.bash
cd src/disaster_relief_uav
python3 tools/make_detector_dataset.py -n 1500   # ~6 min: random people + camera poses, exact labels
python3 tools/train_detector.py                  # 60 epochs @960 px, ~30 min on an RTX 3050
colcon build --packages-select disaster_relief_uav   # installs weights/relief_person_yolov8n.pt
```
The dataset tool renders the real world through a floating camera with the UAV camera's intrinsics,
at 7–22 m altitude, ±12° tilt and random heading. It places the villager models at random,
some lying down. Gazebo's bounding-box camera writes the YOLO labels, occlusion included. The six
mission survivors are removed from the training world. On 300 held-out frames of those survivors,
taken from survey altitude (12–18 m):

| Model | Precision | Recall | mAP50 |
|---|---|---|---|
| `yolov8n.pt` (COCO), measured in the earlier earthquake world | 0.80 | 0.09 | 0.09 |
| previous weights, before retraining for the flood world | 0.80 | 0.63 | 0.74 |
| `relief_person_yolov8n.pt` | 0.95 | 0.95 | 0.98 |

---

### 6.2 Expo video (second screen)

`expo_video/relief_drone_expo.mp4` is a 3-minute replay of a recorded mission. To make a new one:
```bash
sudo apt install ffmpeg
./run_disaster_relief.sh gui:=false rviz:=false loop:=false            # terminal 1: fly one mission
source /opt/ros/jazzy/setup.bash && source install/setup.bash          # terminal 2
python3 src/disaster_relief_uav/tools/record_mission.py expo_video/mission.pkl   # stops after landing
# stop terminal 1 (Ctrl-C), then render (~12 min on an RTX 3050)
python3 src/disaster_relief_uav/tools/render_video.py expo_video/mission.pkl expo_video/relief_drone_expo.mp4 --drop-azimuth 60 60 150
```
Titles, captions and playback speeds are at the top of `render_video.py` and in `title_card()` / `end_card()`.

## 7. Tuning & notes

* **Altitude vs detection:** at 15 m a standing person is ~20×45 px. COCO-trained YOLO rarely sees
  people from straight above, which is why the fine-tuned model is the default (§6.1). If survivors
  are missed in a modified world:
  * regenerate the dataset and retrain (the dataset tool uses the current world);
  * lower `scan_altitude` (12 m; obstacles are ≤9 m) or `min_confidence`;
  * train a bigger base model (`train_detector.py --base yolov8s.pt`).
* **False positives:** raise `min_cluster_confidence` or `min_detections`. Real survivors average
  0.66–0.9 in the reference run; false positives averaged under 0.4.
* **Geotag accuracy** is limited by box-centre bias, timing and EKF drift: typically ≤1–2 m from the
  survey, sub-metre after the overhead verification.
* **Changing the world:** keep `home_enu`, `search_area` and camera parameters in `mission.yaml`
  consistent with the generator constants.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Unable to find uri[model://x500_base]` | `px4_dir` wrong, or PX4 submodules missing (`git submodule update --init --recursive`) |
| PX4 `Timed out waiting for Gazebo world` | Gazebo did not start: look for its error further up in the output |
| Mission stuck in `WAIT_FOR_PX4` | `MicroXRCEAgent` not running/installed; `ros2 topic list \| grep fmu`; `px4_msgs` branch ≠ PX4 version |
| Mission stuck in `ARMING` | look at the PX4 console for preflight failures |
| `PX4 server already running for instance 0` | `pkill -x px4` (the run script does this) |
| No camera image / camera at 0 Hz | WSL2: the launch sets `GALLIUM_DRIVER=d3d12` and `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` for the server. For a non-NVIDIA GPU, export `MESA_D3D12_DEFAULT_ADAPTER_NAME` (e.g. `Intel`, `AMD`), or `LIBGL_ALWAYS_SOFTWARE=1` to force software rendering |
| WSL2: Gazebo memory grows until the system stalls | Mesa's d3d12 driver leaks on indirect draws. The launch files work around it (`gpu_env()` in `launch/disaster_relief_launch_common.py`); if you start `gz sim` yourself, export the same variables |
| Simulation very slow (real-time factor ≪ 1) | camera falling back to software rendering (see above); check with `gz topic -e -t /stats` |
| WSL2: black / slow Gazebo window | the Gazebo and RViz windows use the GPU through the same d3d12 settings. They can lose the GPU (`D3D12: Removing Device`); a crashed window is reopened after 3, 6, 12 … s, up to five times. If it keeps crashing, run `wsl --shutdown` in Windows and start again. The window is a separate client (`gz sim -g`); closing it doesn't stop the simulation |
| numpy / `_ARRAY_API` errors | a numpy 2 install shadows ROS: `pip install --user --break-system-packages "numpy<2"` |

## 9. Verified end-to-end run

Full stack with the Gazebo and RViz windows open (WSL2, RTX 3050), default settings. Two complete missions
back to back, then a third take-off, without a restart:

| | Result (both missions) |
|---|---|
| Survivors found | 6 / 6 each time, none missed |
| Geotag error vs ground truth | 0.05–0.43 m |
| Packages delivered | 3 / 3 each time, landed 0.07–0.11 m from the drop point |
| Remaining 3 survivors | reported as `NO_PAYLOAD`, with WGS84 coordinates |
| Between missions | landed, packages reloaded, next mission started by itself |
# autonomous-drone-delivery
