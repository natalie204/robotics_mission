# F19 Dual cube retrieval

Source Jazzy and build the workspace. Run python3 scripts/f19.py plan to keep
the offline F19.1 check. Run python3 src/robotics_mission/test/test_f19.py -v
and python3 scripts/f19.py suite --fast to exercise the five Webots tests.

| Mode | Endpoint |
| --- | --- |
| cross | Robot1 crosses the aisle empty and confirms the first output. |
| load | Robot1 picks the first output horizontally, lifts, folds, and verifies its tray. |
| pair | It docks at slot 2 and lifts the second while the first stays on board. |
| transport | Both arrive together at the right-side lane at (2.65, 2.39). |
| integrated | One world from F18 floor pickup and ROS handoff to the F19 transport endpoint. |

The first four tests start with a dedicated right-side fixture. Their expected
colors come from the selected fixture. Object identity comes from Webots
camera feedback. The integrated mode reads the live matrix, checks both IDs
throughout the F18 exchange and reuses the same physical cubes. F19 ends
with the two cubes still on board. Delivery to individual zones is separate.

All five modes accept --case 0 through 5 and --fast. To run a single test
use its mode instead of suite. To repeat a failed stage and run later ones use
suite --start pair --fast, replacing pair with the failing mode. This starts
a new simulation. Remove --fast for realtime. Suite logs live under
~/robotics_logs/f19. Keep the first failure before shutdown. Close any other
Webots session before running. For a known closed session only, use
python3 scripts/f19.py cleanup --sid NUMBER with its printed SID.
