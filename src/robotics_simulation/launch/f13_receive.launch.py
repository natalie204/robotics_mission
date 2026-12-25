"""Launch an F13 joint handoff world and a separate controller for each robot."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from webots_ros2_driver.webots_launcher import WebotsLauncher
from webots_ros2_driver.webots_controller import WebotsController


def generate_launch_description():
    """Select one of six isolated worlds before starting Webots."""
    from launch.actions import DeclareLaunchArgument, OpaqueFunction
    return LaunchDescription([
        DeclareLaunchArgument('case', default_value='0', choices=list('012345')),
        DeclareLaunchArgument('mode', default_value='realtime', choices=['realtime', 'fast']),
        DeclareLaunchArgument('fixture', default_value='no', choices=['no', 'yes']),
        OpaqueFunction(function=_start),
    ])


def _start(context):
    """Start Webots and bind both ROS 2 driver processes."""
    from launch.substitutions import LaunchConfiguration
    case = LaunchConfiguration('case').perform(context)
    share = Path(get_package_share_directory('robotics_simulation'))
    mode = LaunchConfiguration('mode')
    isolated = LaunchConfiguration('fixture').perform(context) == 'yes'
    world = 'f13_receive.wbt' if isolated else f'f09_pick_{case}.wbt'
    print('F13 WEBOTS', world, mode.perform(context), flush=True)
    webots = WebotsLauncher(world=str(share / 'worlds' / world), mode=mode)
    drivers = [
        WebotsController(
            robot_name=name,
            namespace=name,
            parameters=[
                {'robot_description': str(share / 'urdf' / (name + '_f13.urdf'))}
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
