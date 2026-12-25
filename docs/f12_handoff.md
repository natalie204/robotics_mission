# F12 — one world, two robots, verified handoff

The F12 launch loads the unmodified F09 floor world for the selected case.
Robot1 uses the F09 camera driver and F10 placement. Robot2 uses the F11
camera driver and the verified F11 V2 grip policy. Both use the same physical
object IDs. No controller moves objects via Supervisor. Do not start a second
launch or a separate motion controller.

| Command from the sourced workspace | Acceptance |
| --- | --- |
| python3 scripts/f12.py link | Fresh matrix, both nominal arm plans and actual ROS PLAN/READY, no motion |
| python3 scripts/f12.py scan | Add robot1 floor inventory and four checked routes |
| python3 scripts/f12.py first | One handoff from the floor through final robot2 inventory |
| python3 scripts/f12.py run | Four different confirmed IDs on the right half of the platform |
| python3 scripts/f12.py run --case 1 | Repeat with another live matrix |

Two rclpy nodes /robot1/f12_handoff and /robot2/f12_handoff are hosted
in one coordinator process. Their String topics are /robot1/f12/handoff
and /robot2/f12/handoff. Each node owns its own protocol ledger.
Every phase is delivered via a ROS subscription before the next action.
Use ros2 topic echo on either topic before the test to inspect live traffic.

PLAN carries the eight colors, session ID and transfer count. READY echoes
the validated order. PLACED requires verified release, stow and robot1 back
at the aisle. CLAIMED confirms robot2 independently saw that ID, position
and color. TRANSFERRED follows a verified lift, transport, release, visual
check and retreat. ACK permits the next task. COMPLETE carries the actual
ordered outgoing inventory after the final camera scan.

Motion is serialized. Missing delivery, a wrong ID, plan mismatch or an
unsafe observation blocks further motion. Check F12 FAILURE BEFORE SHUTDOWN
before any driver teardown messages. Restart from a fresh world after failure.
Output slots are staging positions. Robot1 retrieval is F13, final colored
zones and the two-cube challenge are later work.
