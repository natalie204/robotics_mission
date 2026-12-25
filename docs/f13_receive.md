# F13 | Empty crossing and right-side retrieval

Build, source install/setup.bash and close independent Webots launches.
Use python3 scripts/f13.py followed by one mode. Add --fast for Webots
fast execution. Default is realtime. Compare F13 ELAPSED on the same mode.
This measures host seconds from launch through the test, excluding teardown.
No timestep, speed limits, camera rates, hold times or control guards change.
The two WSL drivers, rendering and wall-clock feedback waits limit the gain.
If telemetry or physical tests fail, repeat without --fast before diagnosing.

| Mode | Scope |
| --- | --- |
| plan | Four nominal IK paths, no motion |
| cross | Empty stowed crossing and same-slot visual lock |
| approach | Open lateral approach, retract, verify no cube displacement |
| retrieve | Horizontal contact, 18 mm probe, 70 mm total lift, compact pose, five-second hold |
| integrated | Full first F12 handoff then same-ID robot1 retrieval, no world reset |
| link, scan, first, run | F12 tests using the F13 launcher. Run ends at four transfers on the deck. |

Plan, cross, approach and retrieve start in a dedicated fixture with robot1
in the left aisle, robot2 parked and all outputs populated. Use --index 1
through 4 with cross, approach or retrieve. The fixture checks measured
ID and color stability without simulating a previous protocol exchange.
Only integrated tests the complete history including the matrix, the verified
F12 order and incoming ID. Use --case 0 through 5 for full-world tests.
Every invocation starts a new world. A successful retrieval ends while
holding the cube. Delivery to floor zones and the empty return are later work.
No supervisor or runtime teleportation. Keep the line F13 FAILURE BEFORE
SHUTDOWN and the preceding sensor logs for diagnostics.
