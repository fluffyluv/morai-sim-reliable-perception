# Closed-loop validation with your own MRP stack

This component evaluates scenario runs and saves evidence. It does not implement
planning or control, and it does not include a full Autoware installation. The
public engine is independent of ROS and can be exercised on a CPU before you
connect a simulator or a vehicle controller.

For a versioned topic/frame contract and opt-in pre-start readiness receipt,
see [the external-stack interface](STACK_INTERFACE.md). Ordinary command hooks
remain supported without that additional contract. Planning/control stay in
your workspace; you do not need to publish them to use the framework.

The target is **MRP, the personal MORAI launcher used in this project**. The MR
competition launcher, competition vehicle-status relay and competition-only
heading correction are not used. A valid MORAI license, an available map and
your own permitted scenario files are required for live runs.

## Start with the offline regression

From the repository root after installing the Python package:

```bash
python3 -m unittest discover -s tests -p 'test_validation*.py' -v
python3 - <<'PY'
from morai_reliable.validation import run_campaign
rows = run_campaign('configs/validation/replay.json', 'runs/validation/replay_01')
for row in rows:
    print(row['case_id'], row['verdict'])
PY
```

The four synthetic traces produce `SUCCESS`, `COLLISION`, `STANDSTILL`, and
`INCOMPLETE_REPLAY`, respectively. They test the evaluator and output lifecycle;
they are **not recordings of successful simulator driving**. Replay never loads
a MORAI scene, connects a backend, executes command hooks or sends controls,
even if live commands are present in the configuration.

Choose a new output directory for another run. Existing results are not
overwritten, and replay does not silently resume against changed inputs.

## Verdicts and their time bases

The defaults in `configs/validation/replay.json` are examples, not universal
vehicle safety limits. All distances and speeds are in metres and metres per
second. The receiving process uses a monotonic clock; it does not subtract a
simulator timestamp from an unsynchronized host timestamp.

| Verdict | Meaning |
| --- | --- |
| `SUCCESS` | Ego is inside the configured goal radius, satisfies the goal speed criterion, and remains there for the goal hold interval. |
| `COLLISION` | At least one collision ID is observed, including before departure. Collision takes precedence over arrival. |
| `STANDSTILL` | After departure, speed stays at or below the stop threshold continuously for the configured interval. Movement resets the interval. |
| `TIMEOUT` | Goal conditions have not been met by the driving deadline. |
| `NO_DEPARTURE` | No speed above the departure threshold is observed within the separate startup deadline. |
| `TELEMETRY_LOSS` | Required fresh input is absent or successive samples are farther apart than the allowed gap. This is a system error, not a driving failure. |
| `INCOMPLETE_REPLAY` | The saved trace ends before any terminal condition. It is not a pass. |
| `SYSTEM_ERROR` | Scenario loading, integration commands or a telemetry adapter fail. |
| `MANUAL_ABORT` | The operator interrupts the run. Cleanup is still attempted. |

The example stop threshold is **1 km/h = 0.2778 m/s**, the continuous-stop
interval is 20 s, and the driving deadline is 60 s. The driving clock starts
when departure is actually observed, not when the scenario loads or a model
begins loading. At exactly the deadline, a goal that already satisfies the hold
condition can pass; later arrival cannot. Long gaps cannot be mistaken for
twenty seconds of stationary evidence.

The deadline is **wall time**, not simulated physics time. If MRP slows down
under CPU/GPU load while still publishing fresh telemetry, a run can reach
`TIMEOUT` without proving a perception or planning defect. This runner does not
measure or correct the simulator's real-time factor. Record resource load and
simulation progress when interpreting a timeout, and compare algorithms under
comparable simulator load. Telemetry-loss classification catches missing data,
not every kind of simulator slowdown.

Goal coordinates must use the **same XY frame as the telemetry**. The default
MRP adapter uses MORAI Ego position, not an Autoware map coordinate conversion.
If your planner accepts a different frame, convert the goal in your preparation
hook. Do not reuse the example goal or a competition-map coordinate blindly.
Set `goal_speed_max_mps` to `null` and adjust `goal_hold_s` for a pass-through
goal. Set `continuous_stop_s` to zero only if you explicitly want to disable the
standstill verdict. Validity checks reject NaN, invalid criteria and reversed
clocks rather than producing a misleading pass.

## Prepare a live configuration

1. Copy `configs/validation/live.example.json` outside the shared examples.
2. Install a native scenario in the selected MRP build's Scenario SaveFile
   folder. Enter its load name in `scenarios[].simulator_name`; this is not a
   local Ubuntu path. Optionally add `scenario_file` to snapshot and hash the
   original JSON in the results.
   Add `expected_start: {"x": ..., "y": ..., "tolerance_m": 1.0,
   "timeout_s": 10.0}` to require fresh Ego pose near the intended start before
   the stack is started. The runner records `scenario_pose_check: MATCHED`,
   `FAILED`, or `NOT_REQUESTED`. A pose match is not proof that every NPC/object was loaded;
   without this check, new Ego messages prove connectivity only, not scene
   identity. Confirm the scene visually on the first live run.
   `load_network` defaults to `true`; use a reviewed same-build Ego network
   sidecar. Scene loading is asynchronous: the `SCENARIO_LOADED` event means
   the load call returned, not that every actor and downstream module is ready.
   Use `expected_start` for fresh start-pose evidence and your `prepare` hook
   for stack/route readiness. The static capture lifecycle has been exercised
   separately; it does not qualify a live user driving stack.
3. Enter a goal in the Ego telemetry frame and choose the arrival/timeout rules.
4. Add commands that start **your** stack and request **your** route. Existing
   planner/controller stacks must be shut down manually beforehand. The runner
   will not kill them or assume that a particular launch file exists.
5. Configure MRP's ROS network and the ROS bridge as described in the main setup
   guide. Verify Ego status, collision observation and control before enabling
   autonomous movement. MRP telemetry is `/Ego_topic`, not
   `/Competition_topic`.
6. First test with a clear scene at low speed. Keep the simulator's keyboard
   brake/stop controls available. Only then use scene repetitions or difficult
   cases.

Each `commands` stage is a list of argument arrays, not a shell command string.
No implicit shell, `sudo`, `killall`, Docker prune or system-wide ROS shutdown
is executed.

Live command hooks are executable instructions, not passive data. Use only
configs you have reviewed and trust; an arbitrary command array can still run
an arbitrary program. Keep credentials and private paths out of shared configs
and review the saved command/log evidence before publishing it.

```json
{
  "commands": {
    "stack": [["roslaunch", "my_stack", "perception_and_planning.launch"]],
    "prepare": [["python3", "my_wait_and_request_route.py", "--x", "{goal_x}", "--y", "{goal_y}"]],
    "start": [["roslaunch", "my_stack", "controller.launch"]],
    "stop": [["python3", "my_stack_stop.py"]],
    "record": [["rosbag", "record", "-O", "{case_dir}/telemetry.bag", "/Ego_topic", "/CollisionData"]]
  }
}
```

These names are illustrative user programs, not missing repository files. A
`stack` commands start owned, persistent perception/planning processes before
the controller. A `prepare` command is a checked, finite command, useful for
model/planner readiness and route preparation. Increase `command_timeout_s` for
your initial model loading time. Only after preparation does the runner create
the driving monitor and execute the persistent `start` commands (normally the
controller). This keeps model loading out of the departure/driving clocks.
`stack`, `start` and `record` commands are managed as owned child process
groups. A `load` command can replace the
backend's native scenario-load call when an installation needs a different
loading interface. Empty stages execute nothing.

Your controller/start integration must also select MRP's intended control mode
and driving gear at the appropriate time. The generic runner does **not**
automatically select autonomous mode or shift into D just because `--allow-motion`
was passed. Without a driving source it reports `NO_DEPARTURE`. Native dataset
capture is different: it keeps Ego parked and never needs D.

Available argument substitutions are `{case_id}`, `{case_dir}`,
`{scenario_file}`, `{scenario_name}`, `{goal_x}`, and `{goal_y}`. Set working
paths relative to your copied configuration, or use explicit paths on your
machine. Inherit the intended ROS environment before launching the validator.
The runner does not source an unknown workspace on your behalf. A wrapper
script can source your stack and use `exec` to keep process ownership clear.

The default `telemetry.collision_mode: "heartbeat"` requires recent Ego and
collision messages. Some MORAI configurations publish collision data only when
a contact occurs. For that installation, explicitly choose `"event"`. This
mode still requires a connected bridge and a recently confirmed actual
`/CollisionData` publisher; a subscription call alone is insufficient. The
publisher check expires after `collision_publisher_check_max_age_s` (10 s by
default). Publisher presence does **not** prove receipt of regular empty
collision messages or lossless reporting. The selected observation mode is
recorded in each result, and must be considered when interpreting "no observed
collision". Do not turn a missing collision source into assumed zero contacts.

The backend latches reported contact IDs until the next scenario load. A brief
hit followed by an empty contact message therefore still fails the current
case, even if it occurs while saving sensors or waiting for a stack. Snapshots
also expose `latest_collision_ids` and per-ID first/last receipt evidence.
Local subscription epochs discard known prior-scene history and queued old
callbacks. The wire message contains no scenario identifier, so an ambiguous
late server event is conservatively retained rather than silently dismissed.

The Python integration API is:

```python
from morai_reliable.validation import run_campaign

# backend is the connected shared MRP backend, configured for your installation.
results = run_campaign(
    'my_validation.json', 'runs/validation/live_01',
    live=True, allow_motion=True, adapter=backend,
)
```

`allow_motion=True` is required **only for live validation**. A simulator reset,
external controller or route command can move Ego. The default replay path
cannot do so. An empty `start` stage does not magically create an autonomous
stack: it will eventually report `NO_DEPARTURE` unless another explicitly
managed source starts driving.

## Cleanup and evidence

After each live case, the optional stop hook runs, only owned child process
groups are stopped, and the adapter requests Park and verifies fresh standstill
telemetry. The recorded drive verdict is separate from cleanup status: a drive
can reach its goal but still have `cleanup_status: FAILED`. The next scene is
not loaded after a system error or failed stop verification. A killed Python
process, lost network or simulator crash cannot guarantee Park; the operator
must retain an independent stop procedure.

```text
runs/validation/live_01/
  campaign_config.json
  campaign_state.json
  summary.csv
  my_mrp_scene/
    input_manifest.json
    input_scenario_<optional-scenario>.json
    events.jsonl
    telemetry.csv
    result.json
    process_logs/
    <optional bag or video from your recording command>
```

`input_manifest.json` records input hashes and the actual criteria.
`telemetry.csv` stores every sample used for the verdict; `events.jsonl` records
load, process, state and cleanup events. Per-case JSON and campaign CSV remain
available even when bag and video recording are off. Collection/initialization
time is separated from the observed driving interval. No Drive credentials or
automatic upload client is required. Runtime output can contain your local
paths and scenario contents: review it before sharing.

With an `external_stack` contract, each case also stores
`external_stack_contract.json` and the prepare hook's `stack_readiness.json`.
The result distinguishes `VERIFIED`, `FAILED`, `NOT_CHECKED` and
`NOT_REQUESTED` readiness. `NOT_CHECKED` means an earlier step prevented the
check. `VERIFIED` means this case's pre-start observations satisfied the
declared contract, not that the route or model was safe. The probe does not
turn the validator into a continuous watchdog for your whole stack.

## Integration boundary and tested status

The extracted component has deterministic CPU regression tests for thresholds,
continuous versus accumulated standstill, exact deadline behavior, collision
precedence, missing telemetry, input rejection, replay isolation, process
ownership and a **mock** MRP lifecycle. These tests do not establish a
closed-loop success rate or safety guarantee. The original project used a
larger ROS1/Autoware-dependent validator; its launch assumptions and
competition-only relay are deliberately not copied into this release.

Live validation still depends on the MRP build's ScenarioLoad service,
collision reporting, status/control contracts and your own stack. A full live
MRP drive of this independent package must be reported separately from a
synthetic replay or mocked test. A compatible MORAI license/map is not
included, and inference requires a separately prepared model/runtime.
