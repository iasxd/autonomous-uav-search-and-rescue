import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'disaster_relief_uav'


def tree(src):
    """data_files entries that install a directory tree under share/<pkg>/<src>."""
    out = []
    for root, _dirs, files in os.walk(src):
        if files:
            out.append((os.path.join('share', package_name, root), [os.path.join(root, f) for f in files]))
    return out


setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test', 'tools']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
    ] + tree('models') + [('share/' + package_name + '/weights', glob('weights/*.pt'))],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='disaster_relief_uav',
    maintainer_email='user@example.com',
    description='Autonomous disaster-relief UAV simulation (Gazebo + PX4 + ROS 2 + YOLO)',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'human_detector = disaster_relief_uav.human_detector:main',
            'mission_manager = disaster_relief_uav.mission_manager:main',
            'payload_controller = disaster_relief_uav.payload_controller:main',
            'visualizer = disaster_relief_uav.visualizer:main',
        ],
    },
)
