# Setup and capture troubleshooting

First distinguish an offline config/test result, real ROS transport, and a newly
connected MRP capture. A passing test in one category does not prove the others.
Keep one simulator, one collector and one ROS bridge on the chosen ports.
For downstream adaptation, see [the integration/AI-agent handoff guide](INTEGRATION_HELP.md).

## Core install

**Editable install asks for `setup.py`.** The system pip is too old for this
`pyproject.toml` package. Activate the isolated virtual environment and run
`python -m pip install --upgrade pip`, then repeat the documented install.

**OpenSSL/Twisted import error or old ROS package conflicts.** Do not install
GPU/ROS dependencies globally to repair the core. Use a fresh venv without
`--system-site-packages`, install `.[simulator]`, and keep ROS/rosbridge in its
separate matching workspace or transport container. Python 3.8 is retained for
the tested Noetic host, but new non-ROS core environments can use Python 3.11.
The optional mixed `rospy` smoke fixture has additional ROS Python requirements;
normal `morai-rp` clients do not import `rospy`.

**`Set environment variable(s): MORAI_SAVE_ROOT`.** Set it in the same shell
that runs the CLI, or replace the config paths with your actual directories.
This variable is not automatically inherited by another terminal or Docker
container.

## MRP and ROS connection

**No fresh Ego / bridge timeout.** Check MRP is licensed and connected to the
intended ROS bridge. Personal MRP uses `/Ego_topic`, not the competition relay.
Use the pinned MRP `morai_msgs` revision; an old MR `CtrlCmd.steering` message
does not match MRP's `front_steer`/`rear_steer`. A running roscore alone does not
prove simulator input. Run `morai-rp doctor --config local/mrp.json --live`
before capture. That command sends no gear, scenario or motion commands.

**Two-PC connection only works locally.** The server must bind to a trusted
LAN interface, not `127.0.0.1`; see the two-PC commands in
[Quickstart](QUICKSTART.md). Match the bridge IP/port in both the derived MRP
network and the client config. Restrict bridge access to the simulator PC.
Verify the actual listener with `ss -ltn 'sport = :9090'`; older rosbridge/
Autobahn versions can bind all interfaces even when a loopback address was
requested. An address in the launch command is not a security guarantee.

**Messages work but files never appear.** SaveSensorData writes on the
simulator machine. A WebSocket does not transfer those files. Use a local or
explicit shared filesystem and check the configured `SensorData` directory.

**Ego arrives but SaveSensorData/ScenarioLoad does nothing.** Publisher and
Subscriber connections are separate in MRP. On a ROS host, inspect
`rosnode info /rosbridge_websocket` (use the actual bridge node name) or
`rostopic info /SaveSensorData` and `/ScenarioLoad`. An advertised topic from
the client is not proof that MRP is subscribed. The native capture needs the
MRP subscriber; fresh Ego alone is insufficient. Use a same-build saved full
ROS network and review its actual Connect state. A full original profile
restored the subscribers in the connected `26.R1.H3` check after a sparse
profile had not. The default generator now preserves the full layout; do not
use experimental `--minimal` as the first recovery step. This does not establish
that every connection failure has the same cause.
`doctor --live` also reports `command_connections`: absent subscribers are
`false`, query failures are `null` with a diagnostic error. It does not turn
fresh Ego alone into a claim that capture is ready or automatically reconnect
the simulator on your behalf.

**MRP says Connected after the bridge restarted, but commands stopped.** The
GUI label can be stale. A parked `26.R1.H3` test restarted only the bridge;
Ego and all three command subscriptions remained absent during the observation
window. Reconnecting **both** Ego-network panels restored them without another
file load:

1. Keep Ego in P and stop any controller. Start the intended bridge first.
2. In MRP Network Settings, select Ego and **Cmd Control**. If shown Connected,
   Disconnect, then Connect and wait for completion.
3. Repeat in **Publisher, Subscriber, Service**. Reconnecting just one panel
   is not proof that the other is usable.
4. Run `morai-rp doctor --config local/mrp.json --live`; check fresh Ego and
   `/ScenarioLoad`, `/SaveSensorData`, `/ctrl_cmd` subscriber observations.
5. If those are still missing, Load your reviewed same-build full ROS network
   and reconnect both panels. Then test one parked scene and actual file save.

The framework cannot send a ROS reconnect command over an absent ROS connection.
It does not silently restart the bridge or drive the GUI. Keep that bridge
running throughout a campaign. This is a tested recovery procedure, not a
confirmed explanation of MRP's internal reconnect behavior or a guarantee that
the first reconnect will always suffice. Stem-only and `.json` scenario names
both worked after a valid reconnect in a filename comparison; filename suffix
alone was **not** established as the cause. The adapter uses explicit `.json`
filenames to remove ambiguity, not as a claimed vendor fix.

**Capture worked until ScenarioLoad.** Scenario loading and network teardown/
reconnection are asynchronous. An earlier implementation requested post-load
Park before confirming fresh expected pose; both reload and no-reload attempts
failed. The tested static-capture sequence
uses the full same-build Ego sidecar, `capture.load_network: true`, a 4 s settle
interval and fresh expected Ego-pose evidence before post-load Park requests.
Vehicle, pedestrian and mixed-object scenes then captured successfully (3/3).
This lifecycle revision resolved that tested sequence; it does not establish
the vendor's internal cause or guarantee a fixed wait on every host. Restore
the reviewed connection before retrying a failed campaign in a new output
session. Do not keep resending saves without an MRP subscriber or assume that
disabling network reload is a verified fix.

**Launcher lists/maps are blank despite installed assets.** Inspect launcher
errors, account entitlement and host clock before deleting installed bundles.
One workstation had a roughly nine-hour clock error; after correcting the host
clock and restarting, its catalogs returned. That is a recorded local case,
not proof that all empty catalogs are clock-related. A clock correction can
disrupt ROS and synchronization services: stop test workloads first, preserve
your account settings and follow your system administrator's time policy.

## Native sensor capture

**RGB appears but LiDAR files do not.** Keep the default SaveSensorData writer:
`is_custom_file_name=false`, empty custom name and file directory. This is the
inspected MRP behavior used by the adapter. Enable LiDAR intensity and both
native 3D instance/8Points GT capture options in MRP. Also check sensor IDs;
the example expects cameras 1–4 and LiDAR 5, not arbitrary English names.

**First GT is empty.** The default warm-up save is retained but excluded from
accepted data. If subsequent labels are still empty, inspect asset availability,
capture mode, pose and sensor coverage. Do not mark object scenes as background
just to bypass the check. Native GT presence does not prove road support or
useful camera visibility.

**Scenario pose mismatch / missing actor IDs.** Save source templates in the
same MRP build and map. Competition MR asset names/IDs may not exist in MRP.
Check the scene visually; do not widen pose tolerance or delete expected IDs
without understanding why the intended scene did not load.

**Multiple new timestamps / changed files / checksum mismatch.** Stop another
collector, unsolicited capture hotkey or writer before retrying. Native originals
and partial output are retained. Resume only unchanged accepted data; use a new
output session for a rejected partial scene. The collector does not delete files
to make a rerun look clean.

**Weather does not change between generated scenes.** The inspected saved MRP
scenario schema has no weather/time field. Set a cohort in the UI and record it
as expected metadata. Randomization applies only to supported existing fields.

## Calibration and model input

**Boxes project behind the camera / look offset.** Use the exact loaded Sensor
JSON, native sensor IDs, image sizes and FOV. Saved sensor angles are degrees;
derived native RPY and model box yaw are radians. LiDAR is X forward/Y left/Z up;
camera optical axes are X right/Y down/Z forward. Do not apply the old MR
heading bias to sensor extrinsics. Check projected geometry in all views that
actually contain objects.

**Intensity-scale mismatch.** Inspect native point values before export. The
checked MRP scan was 0..255 and used `ros255`; `unit` is for already normalized
input. Derived training conversion must normalize exactly once.

**No validation scenes / fresh training cannot start.** The first capture
example is intentionally one train layout. Add a separately grouped validation
layout for training checks. Use `infer --split train` only to inspect that first
scene, not as independent performance evidence.

**CUDA out of memory / source build runs out of disk.** The GPU integration is
separate from the core and can require tens of GB of build space. Start with
batch size 1 and workers 0–2. Do not interpret model initialization, one-step
training or inference on a tiny scan as a worst-case memory/latency guarantee.

## Validation verdicts

**Replay exits 1.** The supplied replay contains deliberate failed/incomplete
cases. Inspect CSV/JSON verdicts; exit 1 is expected for that mixed example.

**TIMEOUT only on a heavily loaded PC.** The 60 s criterion is wall-clock time.
Fresh messages do not prove that simulator physics is keeping up with real
time. Record CPU/GPU load and simulation progress before attributing a timeout
to the detector or planner. No real-time-factor measurement or automatic
deadline rescaling is provided.

**Collision telemetry missing / system error.** Select the documented heartbeat
or event contract to match your simulator. An event-only stream needs a recent
publisher-presence check. No collision message is not evidence that collision
monitoring works. A reported collision is latched for the scenario even if later
messages are empty. CollisionData has no server-side scene ID, so a delayed
ambiguous event is retained conservatively.

**Cleanup/Park failed.** Inspect MRP and stop the vehicle manually before
continuing. A disconnected bridge cannot confirm Park. Do not treat process
exit or a stale zero-speed message as proof the vehicle stopped. Only
framework-owned processes are stopped; other stacks remain the operator's
responsibility.

If the issue is still unclear, preserve the failed result directory, reproduce
the smallest boundary and use the [handoff checklist](INTEGRATION_HELP.md).
Do not make a result pass by removing its failed evidence or disabling a check
without documenting what the new test no longer establishes.
