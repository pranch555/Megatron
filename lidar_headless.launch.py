"""lidar_headless.launch.py - the Unitree L2 node, without rviz.

The stock `unitree_lidar_ros2/launch.py` starts rviz alongside the driver.
Over SSH there is no display, so rviz aborts with exit code -6 every single
run and fills the log with Qt platform-plugin errors that look like the
LiDAR failed when it did not.

The node parameters below are copied VERBATIM from that launch file. Keep
them in sync if the stock one ever changes.
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='unitree_lidar_ros2',
            executable='unitree_lidar_ros2_node',
            name='unitree_lidar_ros2_node',
            output='screen',
            parameters=[
                {'initialize_type': 2},
                {'work_mode': 0},
                {'use_system_timestamp': True},
                {'range_min': 0.0},
                {'range_max': 100.0},
                {'cloud_scan_num': 18},

                {'serial_port': '/dev/ttyACM0'},
                {'baudrate': 4000000},

                {'lidar_port': 6101},
                {'lidar_ip': '192.168.123.110'},
                {'local_port': 6201},
                {'local_ip': '192.168.123.120'},

                {'cloud_frame': "unilidar_lidar"},
                {'cloud_topic': "unilidar/cloud"},
                {'imu_frame': "unilidar_imu"},
                {'imu_topic': "unilidar/imu"},
            ],
        ),
    ])
