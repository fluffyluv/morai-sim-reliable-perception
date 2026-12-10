# External driving-stack interface

The framework does not require its own planner or controller. It loads a scene,
starts the processes you name, waits for preparation, observes driving outcomes
and saves evidence. Your stack supplies localization, tracking/prediction,
planning, route requests and control. The optional BEVFusion
reference provides training, offline inference and a
[model-once stdio adapter](BEVFUSION.md#7-persistent-single-frame-stdio-adapter).
Use the [online ROS1 adapter](ONLINE_INTEGRATION.md) for four-camera/LiDAR
bundling and detection/status JSON publication, or supply your own transport.
Your bridge still converts detector packets into your stack's actual messages.
A tracker and planner are not hidden bundled capabilities.

The versioned contract is **`morai-rp.external-stack/v1`**. It makes the boundary
inspectable without adopting the original competition repository. It is not a
universal detector/trajectory message format: retain your stack's types and
write adapters only where the adjacent modules require them.

For detector adapters that need a transport-neutral interchange format, see
[the separate 3D detection contract](PERCEPTION_INTERFACE.md). Its frame, box
origin and acquisition-time declarations make conversion explicit; it is not
an automatic conversion into your planner's messages.

Keep raw detections out of the planner until your adapter has qualified sensor
bundling, acquisition clocks, frame transforms, stale-data handling and
calibrated ego-footprint filtering. An Ego-vehicle proposal occurred in a new
raw-native MRP inference check; packet validation and topic readiness do not
remove it. The historical production wrapper's postprocessing is not implicitly
recreated by this interface. See [the detector boundary](PERCEPTION_INTERFACE.md#connecting-your-own-stack).

## Process lifecycle

| Hook or stage | Responsibility |
| --- | --- |
| Scenario load | The MRP backend loads the named scenario, or your explicit `load` hook replaces that call. |
| `stack` | Start owned persistent sensor, localization, perception and planner processes, with the controller held back. |
| `prepare` | Finite commands check initialization, request a route and write the optional readiness receipt. |
| Readiness verification | When `external_stack` is enabled, verify this case's contract and fresh receipt before executing `start`. |
| `start` | Start your controller/drive trigger. Your integration chooses the correct autonomous mode and gear. |
| Monitor | Observe Ego/collision telemetry and evaluate arrival, continuous stop and deadline criteria. |
| Cleanup | Run `stop`, stop only owned child process groups, request Park and verify fresh standstill. |

The model-loading and preparation interval precedes the departure/driving
clocks. An independent stop procedure is still required: process ownership and
a Park request cannot stop a disconnected simulator. See
[verdicts and evidence](VALIDATION.md).

Connect the reviewed MRP network before the campaign. Scene loading uses the
saved same-build Ego network by default (`load_network: true`). It is
asynchronous: a returned load call or `SCENARIO_LOADED` event is not full scene
or stack readiness. Use expected-start pose checks and your finite preparation
hook before controller start. The tested static collector lifecycle is separate
from an unqualified user driving stack. This setting does not convert your live
sensor transport from UDP to ROS.

## Edit the example contract

```bash
mkdir -p local
cp examples/external_stack/ros1.contract.json local/stack.contract.json
cp configs/validation/external_stack.example.json local/validation.json
```

Edit `local/validation.json` so `external_stack.contract_file` is
`"stack.contract.json"` (relative to that copied config), then replace every
placeholder executable, scenario and goal. The `prepare` example passes the
right per-case paths/tokens automatically. The example names/types are
illustrations, not topics that this repository creates for you.

In `local/stack.contract.json` specify:

- `stack_id`: your stack and revision, so results identify the implementation.
- `frames`: at least `map` and `ego`; use your actual frame names.
- `channels`: absolute topic, ROS1 `package/Message` type, optional
  `header.frame_id`, direction, and whether the channel must be present before
  controller start. `direction` is from your stack's perspective.
- `max_age_s` for each required pre-start channel, based on its expected rate.
  Declare units for human review; the probe does not convert or verify them.

Add all required camera streams, localization and the actual controller-readable
trajectory for your stack. A `nav_msgs/Path` example is not a speed trajectory.
Leave controller output `required_before_start: false` when the controller only
starts after readiness. Marking every output required would otherwise create a
startup dependency cycle. Do not mark missing perception inputs optional merely
to bypass a failing integration.

Check the contract without connecting to ROS or MORAI:

```bash
python -m morai_reliable.validation.stack_probe \
  --contract local/stack.contract.json --check-only
```

This checks the declared schema, not whether the stack implements it.

## Readiness observation

The supplied `stack_probe` is a **read-only ROS1 rosbridge observer**. It uses
the core `simulator` extra and does not require `rospy` in the client process.
Your bridge must have the actual message definitions and `/rosapi/topic_type`
support. The probe queries topic types and receives messages; it sends no route,
gear, scenario or control command.

An enabled validation config contains:

```json
{
  "external_stack": {
    "contract_file": "stack.contract.json",
    "readiness_max_age_s": 10.0
  }
}
```

Its finite `prepare` stage invokes:

```json
["python3", "-m", "morai_reliable.validation.stack_probe",
 "--contract", "{stack_contract}",
 "--output", "{stack_readiness_file}",
 "--run-token", "{stack_run_token}", "--case-id", "{case_id}",
 "--host", "127.0.0.1", "--port", "9090", "--timeout", "240"]
```

The copied example allows 300 s per finite preparation command and 240 s for
the probe. These are editable integration examples, not a latency target.
Choose them from your measured cold start: the first GPU request may compile
CUDA kernels even after the model reports loaded. Confirm a first completed
output and fresh downstream inputs before starting the controller; do not
relax channel-freshness requirements to hide slow or stale inference.

The existing placeholders `{case_dir}`, `{scenario_name}`, `{goal_x}` and
`{goal_y}` remain available for your route and recording commands. Use a wrapper
that sources your workspace and `exec`s the real command if its environment is
not inherited. There is no implicit shell or automatic workspace sourcing.

The runner snapshots `external_stack_contract.json`, then verifies
`stack_readiness.json` against the contract hash, stack ID, case ID and a fresh
per-case token. A previous run's receipt cannot authorize this controller
start. Failure is an integration/system error, not a perception driving failure.
Without an `external_stack` entry the existing command-hook behavior is
unchanged; no automatic additional probe is imposed on your stack.

## What a ready receipt does not mean

The built-in probe checks topic types, at least one received message, requested
header frames and **local receipt freshness**. It records header stamps but
does not compare them to an unsynchronized host clock. A recently received old
sensor sample can still pass: receipt age is not acquisition latency.

It does not prove sensor synchronization, TF connectivity, physical calibration,
correct units, valid detections, a collision-free route or controller stability.
It is a pre-start check, not continuous supervision of every channel during a
drive. The evaluator separately monitors its Ego/collision inputs and records
their failures.

This v1 observer uses ROS1/rosbridge, not native ROS2 DDS. Other middleware or
planner readiness APIs can use your own finite preparation wrapper and the
documented receipt schema in
[`stack_contract.py`](../src/morai_reliable/validation/stack_contract.py).
Such an adapter needs its own test; it is not validated by the ROS1 example.
When reporting results, distinguish CPU/mock contract tests, real transport,
and a licensed connected drive. See [testing scope](TESTING.md).

Start with one reviewed, clear, low-speed scene and an operator ready to stop.
For stack-specific mismatches use the [integration handoff guide](INTEGRATION_HELP.md)
or a minimal issue, not a silent change to the verdict rules.

Open integration work: [user-stack qualification and setup-specific Ego handling](https://github.com/fluffyluv/morai-sim-reliable-perception/issues/3)
and [clean GPU image qualification](https://github.com/fluffyluv/morai-sim-reliable-perception/issues/4).
