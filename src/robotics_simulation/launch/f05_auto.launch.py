"""Launch the F03 world and a separate controller for each robot."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from webots_ros2_driver.webots_launcher import WebotsLauncher
from webots_ros2_driver.webots_controller import WebotsController


def generate_launch_description():
    """Start Webots and bind both ROS 2 driver processes."""
    share = Path(get_package_share_directory('robotics_simulation'))
    webots = WebotsLauncher(world=str(share / 'worlds/f05_auto_lab.wbt'))
    drivers = [
        WebotsController(
            robot_name=name,
            namespace=name,
            parameters=[
                {'robot_description': str(share / 'urdf' / (name + '_auto.urdf'))}
            ],
            output='screen',
        )
        for name in ('robot1', 'robot2')
    ]
    return LaunchDescription([
        webots,
        *drivers,
        RegisterEventHandler(
            OnProcessExit(
                target_action=webots,
                on_exit=[EmitEvent(event=Shutdown(reason='Webots closed'))],
            )
        ),
    ])
