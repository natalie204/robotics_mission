"""Launch an F16 joint handoff world and a separate controller for each robot."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from webots_ros2_driver.webots_launcher import WebotsLauncher
from webots_ros2_driver.webots_controller import WebotsController


def generate_launch_description():
    """Select simulation speed before starting Webots."""
    from launch.actions import DeclareLaunchArgument, OpaqueFunction
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='realtime', choices=['realtime', 'fast']),
        DeclareLaunchArgument('fixture', default_value='load', choices=['load', 'unload']),
        OpaqueFunction(function=_start),
    ])


def _start(context):
    """Start Webots and bind both ROS 2 driver processes."""
    from launch.substitutions import LaunchConfiguration
    share = Path(get_package_share_directory('robotics_simulation'))
    mode = LaunchConfiguration('mode')
    world = 'f16_'+LaunchConfiguration('fixture').perform(context)+'.wbt'
    print('F16 WEBOTS', world, mode.perform(context), flush=True)
    webots = WebotsLauncher(world=str(share / 'worlds' / world), mode=mode)
    drivers = [
        WebotsController(
            robot_name=name,
            namespace=name,
            parameters=[
                {'robot_description': str(share / 'urdf' / (name + '_f16.urdf'))}
            ],
            output='screen',
        )
        for name in ('robot1', 'robot2')
    ]
    return [
        webots,
        *drivers,
        RegisterEventHandler(
            OnProcessExit(
                target_action=webots,
                on_exit=[EmitEvent(event=Shutdown(reason='Webots closed'))],
            )
        ),
    ]
