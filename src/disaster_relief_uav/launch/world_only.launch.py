"""Open the disaster-relief world in Gazebo without PX4 / mission nodes
(environment inspection, performance check, camera feed preview).

  ros2 launch disaster_relief_uav world_only.launch.py [px4_dir:=~/PX4-Autopilot] [bridge:=true]

Drop a package manually:
  ros2 topic pub --once /uav/payload/bay_1/detach std_msgs/msg/Empty
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from disaster_relief_launch_common import gpu_env  # noqa: E402


def generate_launch_description():
    pkg = get_package_share_directory('disaster_relief_uav')
    px4_dir = LaunchConfiguration('px4_dir')
    return LaunchDescription([
        DeclareLaunchArgument('px4_dir', default_value=os.environ.get('PX4_DIR',
                                                                      os.path.expanduser('~/PX4-Autopilot'))),
        DeclareLaunchArgument('bridge', default_value='true'),
        SetEnvironmentVariable('GZ_IP', os.environ.get('GZ_IP', '127.0.0.1')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(pkg, 'models')),
        AppendEnvironmentVariable('GZ_GUI_PLUGIN_PATH', os.path.join(
            get_package_prefix('disaster_relief_gui'), 'lib', 'disaster_relief_gui')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH',
                                  PathJoinSubstitution([px4_dir, 'Tools', 'simulation', 'gz', 'models'])),
        ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', '-v', '3',
                            os.path.join(pkg, 'worlds', 'disaster_zone.sdf')],
                       additional_env=gpu_env(), output='screen'),
        ExecuteProcess(cmd=['gz', 'sim', '-g', '-v', '3', '--gui-config', os.path.join(pkg, 'config', 'gazebo_gui.config')], additional_env=gpu_env(), output='screen'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
             parameters=[{'config_file': os.path.join(pkg, 'config', 'bridge.yaml'), 'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('bridge'))),
    ])
