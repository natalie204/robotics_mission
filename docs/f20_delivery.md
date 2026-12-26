# F20 ordered delivery of one pair

Run from the root of robotics_ws with the verified F19 workspace sourced.
F20 uses the F19 launch, paired-cargo guard and existing robot drivers.
The fixture starts at the right-side slots. The integrated run starts at
the original matrix and retains the same two IDs throughout the ROS handoff.

After the dual trip, place cube 2 temporarily on clear floor at (2.65, 1.97).
Check the tray interval of cube 1 during staging and the drive to its zone.
Unload cube 1 there. Return empty, verify and re-grasp cube 2, deliver it,
then inspect both cubes, revisiting cube 1. The buffer is outside all goals.
No Supervisor moves a cube. The suite starts a new world between tests only.

| Command after python3 scripts/f20.py | End condition |
| --- | --- |
| plan | F20.1 nominal destinations |
| routes | F20.2 both fixtures for six matrix cases |
| stage | Cube 2 parked, cube 1 in tray |
| first | F20.3 cube 1 verified in its zone |
| repick | F20.4 cube 2 verified lifted from buffer |
| second | F20.5 cube 2 verified in its zone |
| verify | F20.6 final reinspection in the right-side fixture |
| integrated | F20.7 live matrix through both placements |
| suite | verify then integrated, with per-run logs |
| suite --start integrated | integrated only |

Run python3 scripts/test_f20.py -v for offline regression checks.
The suite accepts --case 0 through 5, --fixture-only and --fast. Default
is case 0 realtime. Partial modes intentionally close at their endpoint.
Logs are under ~/robotics_logs/f20. The F19 shutdown helper still prints
its own label. Inspect F20 FAILURE BEFORE SHUTDOWN for the first error.
This stage covers the first two matrix entries only.
