"""Full disaster-relief UAV simulation.

  ros2 launch disaster_relief_uav disaster_relief.launch.py [px4_dir:=~/PX4-Autopilot] [gui:=true]
      [rviz:=true] [auto_confirm:=true] [yolo_model:=relief_person_yolov8n.pt] [device:=auto] [deliver_during_survey:=true]
      [loop:=true]

Starts: Gazebo Harmonic (world + UAV + packages), PX4 SITL attached to the UAV
model, Micro XRCE-DDS agent (PX4 <-> ROS 2), ros_gz_bridge (camera, payload),
human_detector (YOLO), mission_manager, payload_controller, visualizer, RViz.
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            LogInfo, RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from disaster_relief_launch_common import gpu_env  # noqa: E402

WORLD = 'disaster_zone'
UAV = 'x500_relief_0'


def gpu_window(label, make, attempt=1, **kwargs):
    """A GPU-rendered window that is reopened if it crashes.

    On WSL2 the windows can lose the GPU ("D3D12: Removing Device"), at start-up or while running, and it can
    take a while to come back. So wait a little longer before each retry. There is deliberately no fallback to
    software rendering: that silently loads several CPU cores. Closing a window normally leaves it closed.
    """
    def on_exit(event, context):
        if event.returncode in (0, -2, -15, 130, 143) or context.is_shutdown:
            return None
        if attempt >= 6:
            return [LogInfo(msg='%s window keeps crashing, giving up on it. The mission continues without it; '
                                '"wsl --shutdown" usually brings the GPU back.' % label)]
        delay = 3.0 * 2 ** (attempt - 1)
        return [LogInfo(msg='%s window crashed (exit code %d): reopening it in %.0f s' % (label, event.returncode, delay)),
                TimerAction(period=delay, actions=[gpu_window(label, make, attempt + 1)])]
    return make(on_exit=on_exit, **kwargs)


def generate_launch_description():
    pkg = get_package_share_directory('disaster_relief_uav')
    world = os.path.join(pkg, 'worlds', WORLD + '.sdf')
    params = os.path.join(pkg, 'config', 'mission.yaml')
    bridge = os.path.join(pkg, 'config', 'bridge.yaml')
    gt = os.path.join(pkg, 'config', 'survivors_ground_truth.yaml')
    default_px4 = os.environ.get('PX4_DIR', os.path.expanduser('~/PX4-Autopilot'))

    px4_dir = LaunchConfiguration('px4_dir')
    gui = LaunchConfiguration('gui')
    args = [
        DeclareLaunchArgument('px4_dir', default_value=default_px4, description='PX4-Autopilot checkout (built)'),
        DeclareLaunchArgument('gui', default_value='true', description='Gazebo GUI (false = headless server)'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('px4', default_value='true', description='start PX4 SITL + XRCE agent'),
        DeclareLaunchArgument('auto_confirm', default_value='true',
                              description='deliver without operator confirmation'),
        DeclareLaunchArgument('deliver_during_survey', default_value='true'),
        DeclareLaunchArgument('loop', default_value='true',
                              description='after landing, reload the packages and fly again (until Ctrl-C)'),
        DeclareLaunchArgument('yolo_model', default_value='relief_person_yolov8n.pt'),
        DeclareLaunchArgument('device', default_value='auto', description='YOLO device: auto, cpu, 0, ...'),
    ]

    env = [
        # gz-transport discovery on a single host (avoids multicast issues, e.g. on WSL2 / VPNs)
        SetEnvironmentVariable('GZ_IP', os.environ.get('GZ_IP', '127.0.0.1')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(pkg, 'models')),
        AppendEnvironmentVariable('GZ_GUI_PLUGIN_PATH', os.path.join(
            get_package_prefix('disaster_relief_gui'), 'lib', 'disaster_relief_gui')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH',
                                  PathJoinSubstitution([px4_dir, 'Tools', 'simulation', 'gz', 'models'])),
    ]

    # The server always renders the camera off-screen (EGL). The GUI is a separate client, so
    # closing it does not stop the simulation. On WSL2, off-screen GPU rendering goes through
    # Mesa's d3d12 driver; without it the camera is software-rendered (~6 Hz, heavy CPU).
    gz_server = ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', '-v', '2', world],
                               additional_env=gpu_env(), output='screen', name='gazebo')
    gui_config = os.path.join(pkg, 'config', 'gazebo_gui.config')
    gz_client = gpu_window('Gazebo', lambda **kw: ExecuteProcess(
        cmd=['gz', 'sim', '-g', '-v', '1', '--gui-config', gui_config], additional_env=gpu_env(), output='screen',
        name='gazebo_gui', **kw), condition=IfCondition(gui))
    stop_on_gz_exit = [RegisterEventHandler(OnProcessExit(target_action=gz_server, on_exit=[EmitEvent(
        event=Shutdown(reason='Gazebo exited'))]))]

    # PX4 SITL: attach to the UAV that is already part of the world (standalone mode).
    px4 = ExecuteProcess(
        cmd=[PathJoinSubstitution([px4_dir, 'build', 'px4_sitl_default', 'bin', 'px4']), '-d'],
        cwd=px4_dir,
        additional_env={'PX4_SYS_AUTOSTART': '4001',          # gz_x500 airframe
                        'PX4_GZ_MODEL_NAME': UAV,
                        'PX4_GZ_WORLD': WORLD,
                        'PX4_GZ_STANDALONE': '1',
                        'PX4_SIMULATOR': 'gz'},
        output='screen', name='px4', condition=IfCondition(LaunchConfiguration('px4')))
    agent = ExecuteProcess(cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'], output='log', name='xrce_agent',
                           condition=IfCondition(LaunchConfiguration('px4')))
    # No RC / GCS in this simulation: exempt offboard mode from the RC-loss failsafe.
    px4_params = ExecuteProcess(
        cmd=['bash', '-c', 'for p in "COM_RCL_EXCEPT 4" "NAV_DLL_ACT 0"; do '
             '"$0"/build/px4_sitl_default/bin/px4-param set $p || true; done', px4_dir],
        output='log', name='px4_params', condition=IfCondition(LaunchConfiguration('px4')))

    bridge_node = Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
                       parameters=[{'config_file': bridge, 'use_sim_time': True}], output='screen')

    detector = Node(package='disaster_relief_uav', executable='human_detector', name='human_detector',
                    parameters=[params, {'model': LaunchConfiguration('yolo_model'),
                                         'device': LaunchConfiguration('device')}], output='screen')
    mission = Node(package='disaster_relief_uav', executable='mission_manager', name='mission_manager',
                   parameters=[params, {
                       'loop': ParameterValue(LaunchConfiguration('loop'), value_type=bool),
                       'auto_confirm': ParameterValue(LaunchConfiguration('auto_confirm'), value_type=bool),
                       'deliver_during_survey': ParameterValue(LaunchConfiguration('deliver_during_survey'),
                                                               value_type=bool),
                       'ground_truth_file': gt}], output='screen')
    payload = Node(package='disaster_relief_uav', executable='payload_controller', name='payload_controller',
                   parameters=[params], output='screen')
    viz = Node(package='disaster_relief_uav', executable='visualizer', name='mission_visualizer',
               parameters=[params], output='screen')
    rviz = gpu_window('RViz', lambda **kw: Node(
        package='rviz2', executable='rviz2', name='rviz2', additional_env=gpu_env(gazebo=False),
        arguments=['-d', os.path.join(pkg, 'config', 'disaster_relief.rviz')],
        parameters=[{'use_sim_time': True}], **kw), condition=IfCondition(LaunchConfiguration('rviz')))

    return LaunchDescription(args + env + [
        LogInfo(msg=['Disaster relief sim: PX4 at ', px4_dir]),
        gz_server, gz_client, *stop_on_gz_exit,
        agent, bridge_node, payload, viz, rviz,
        TimerAction(period=3.0, actions=[px4]),       # PX4 waits for the world clock anyway
        TimerAction(period=15.0, actions=[px4_params]),
        TimerAction(period=2.0, actions=[detector, mission]),
    ])
