from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([
        Node(
            package='robotics_mission',
            executable='health_check',
            name='health_check',
            output='screen',
        ),
    ])
