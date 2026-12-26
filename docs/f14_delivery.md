# F14 | Target zone navigation and placement

Build and source the workspace, close independent Webots sessions and run
python3 scripts/f14.py with one mode. Add --fast for a physical test.
The default mode of Webots is realtime. Only one Webots launch is needed.

| Mode | Scope |
| --- | --- |
| plan | No simulation. Inspect the installed world, match its four zones and validate the four nominal round trips. |
| deliver --index 1 | Isolated test using the F13 fixture. Try indices 1 through 4 individually. |
| first | Live matrix, first pickup, handoff, empty crossing, retrieval, zone placement and empty return. |
| run | All four ordered deliveries within one live simulation. |
| run --case 1 | Use another of the six F09 matrix worlds. |

Only plan and the isolated fixture read the tile fields. First and run
use the robot1 camera and the F12 ROS plan. Zone positions come from the
installed world and its local PROTO files. Rebuild if you change the map.
Plan assumes axis-aligned rectangular floor zones, a south-facing gripper,
a 60 mm cube and the existing F04 limits. Unrecognized or unsafe geometry
blocks the test instead of silently substituting coordinates.

Robot2 inspects each output before robot1 takes it. Robot1 crosses with
open fingers, confirms the transferred ID and color, and uses the F13 V2
side pickup. The base backs away before traveling on the right. Stops,
fresh camera and motor samples, frozen F11 grip limits and a wheel-speed
ramp protect the loaded trip. Destination selection uses the paired zone,
even when the cube and destination have different colors. F11 placement
checks precede release. After stow, verify a stable position, original ID,
upright orientation, RGB label and full cube footprint. Return with open
fingers before sending ACK. COMPLETE covers the IDs individually verified
before retrieval. A failure prevents the next pickup. Keep the line
F14 FAILURE BEFORE SHUTDOWN and the preceding sensor output for diagnosis.
