# Online perception and your driving stack

The online boundary connects a synchronized camera/LiDAR bundle to the
[persistent BEVFusion process](BEVFUSION.md#7-persistent-single-frame-stdio-adapter)
and carries its checked [detection packet](PERCEPTION_INTERFACE.md) to an
application-owned adapter. It does not include a tracker, map predictor,
localizer, route planner or production controller. Those modules stay in your
stack and need not be published with this framework.

Use ROS to transport the sensor data, not GT objects as detector inputs. Ego
and collision telemetry can be observed independently by the validator. A
successful camera/LiDAR/model transport check is not a closed-loop driving
result. A low-speed demonstration controller is not a substitute for a tested
planning/control stack either.

## Run the transport adapter while parked

The CLI runs the receiver, persistent model worker, policy and two non-latched
JSON topics. It does **not** publish a vehicle command, request a route, change
gear or load a scenario. Prepare the simulator and an independent stop method
first; keep the vehicle parked during initial sensor checks.

```bash
python -m pip install -e '.[simulator,export]'
mkdir -p local
cp configs/perception/live.example.json local/live.json
cp examples/sensors/ros1.example.json local/sensors.json
```

Derive `local/calibration.json` from the same saved sensor setup using the
[calibration command](BEVFUSION.md#2-supply-real-sensor-calibration). Edit
`local/sensors.json` with the actual four camera and one LiDAR topics/frames,
native intensity scale and declared header-clock provenance. The sensors file
has explicit source-skew and input-age limits. It accepts JPEG
`sensor_msgs/CompressedImage` and `sensor_msgs/PointCloud2`; ROS transport settings
must actually be connected in MRP. Capture mode alone does not create live ROS
sensor publishers.

To derive the ROS transport fields from **your own same-build saved sensor
profile**, without changing optics, geometry, capture settings or sensor rates:

```bash
morai-rp prepare-sensors \
  --template /path/to/your/saved_sensor.json \
  --output local/sensor_ros.json --host 127.0.0.1 --port 9090
```

This creates a new file and refuses overwrite. It configures camera IDs 1–4
and LiDAR ID 5; it does not generate a vehicle-specific sensor rig or vendor
assets. Load the derivative in MRP, connect its ROS outputs and derive model
calibration from that exact saved file. Native snapshot capture and continuous
ROS streaming are separate modes of use, with separate performance checks.

Turn the per-sensor **Capture Mode** buttons OFF for continuous ROS streaming
and reconnect the sensor outputs. These are the buttons beside sensors in
Sensor Properties / Active List, not the top-bar Recording mode. Loading a
saved streaming Sensor profile is another way to restore its sensor setup;
check the actual streams and rederive calibration if the profile changed.

On the inspected workstation, a 30 Hz camera profile with a 15 Hz LiDAR
accumulated severe ROS transport backlog. A separately saved 5 Hz profile,
bridge restart and sensor reconnect restored bounded-skew bundles. This is a
setup-specific observation, not an isolated rate benchmark or a recommended
production driving frequency. The derivation command deliberately preserves
rates: review and save any diagnostic rate change explicitly in MRP. Do not
raise skew/expiry limits or relabel receipt time to disguise a backlog. A
bridge restart alone can leave MRP showing Connected without fresh data;
reconnect the network and reload/connect sensors, then inspect actual headers.

In `local/live.json` select the model environment and checkpoint in
`worker.command`. The example's absolute paths are placeholders. A host Python
command must refer to your qualified GPU environment, not necessarily the
Python used for the lightweight receiver. A container command can also be an
argv list; retain the same reviewed model/calibration and owned-container
cleanup rules described below. No model download or Docker build is started
implicitly.

Paths `calibration_file`, `sensors_file` and `worker.bundle_root` are relative to
the config file, or can be absolute. The copied example finds calibration and
sensors beside `local/live.json` and creates `local/live_bundles` for temporary
inputs. Only `{bundle_root}`, `{calibration}` and `{frame_id}` are substituted
inside worker argv strings. They become the resolved **host** paths/frame;
container-side mount paths are literal arguments you supply. There is no shell,
implicit workspace sourcing, environment-variable expansion or automatic
translation between host and container paths.

Check the configuration first, without connecting to ROS or starting a model:

For the [source-built GPU image](BEVFUSION.md), an explicit Docker worker can
use the following `worker.command` array. Replace the two `/ABSOLUTE/PATH/TO/`
paths, the numeric UID/GID with `id -u` / `id -g`, and choose a unique owned
container name. Create the writable work directory and its `home/` first.
No source checkout or retained operation binaries need to be mounted:

```json
[
  "docker", "run", "--rm", "--init", "-i", "--gpus", "all",
  "--network=none", "--shm-size=4g", "--user", "1000:1000",
  "--name", "morai-rp-model-check-01", "--entrypoint", "python",
  "-e", "HOME=/work/home", "-e", "OMP_NUM_THREADS=2", "-e", "MKL_NUM_THREADS=2",
  "-v", "{bundle_root}:/data:ro", "-v", "{calibration}:/calibration.json:ro",
  "-v", "/ABSOLUTE/PATH/TO/E12_best.pth:/weights/E12_best.pth:ro",
  "-v", "/ABSOLUTE/PATH/TO/model_work:/work",
  "morai-reliable-bevfusion:cu128",
  "/opt/reference/integrations/bevfusion/serve.py",
  "--data-root", "/data", "--calibration", "/calibration.json",
  "--frame-id", "{frame_id}", "--checkpoint", "/weights/E12_best.pth", "--amp"
]
```

The bridge process stays on the host; only the detector runs in this
network-isolated container. After stopping the runner, inspect that exact
container name and stop it if still present. Do not use a global container
kill/prune command. The earlier [qualification](../results/release_qualification.json)
and [host-decoder check](../results/live_decoder_followup.json)
record the reference RTX 5060 Ti workstation running MRP and inference
concurrently, not an intrinsic framework latency limit. Those sessions used a
0.5 s hard output-age budget; the fixed 35 s decoder follow-up delivered 2/33
requests within it. The decoder check
reduced observed PointCloud2 conversion cost using NumPy from the export extra;
the scalar fallback remains available without NumPy. Its 135 ms to about 30 ms
observations concern this new ROS-over-WebSocket receiver, not a measured
bottleneck or optimization gain in the historical native-ROS competition
bridge, which already used NumPy field views. They include loaded-host
scheduling and are not isolated decoder benchmarks.

The current example separates a **0.5 s warning** from **1.0 s hard expiry**.
See [the policy check](../results/latency_policy_verification.json) and the
editable budgets below. A larger budget can admit more delayed packets; it
does not make inference faster. A faster or separate simulator PC may perform
better, but must be measured rather than assumed to meet a deadline.
In the 35 s parked follow-up, 18 packets with receipt ages of 0.507–0.803 s
were independently received with warnings; one cold result aged 2.189 s was
dropped and the runner continued. These are local shared-host observations,
not a sustained high-rate driving demonstration.

Then check the configuration:

```bash
python -m morai_reliable.perception.live --config local/live.json --check-only
```

This checks files, topic/frame declarations, finite calibration structure and
configured policy, not physical calibration or a runnable GPU image. Then run
a bounded parked check in a **new** evidence directory:

```bash
python -m morai_reliable.perception.live \
  --config local/live.json --output work/online_check_01 \
  --duration 30 --max-frames 3
```

`--duration` starts after the model's `ready` event, includes the cold first
request, and cancels an in-flight request when reached. Startup has its separate
worker timeout. `--max-frames` counts successful publication calls; stale/dropped
outputs do not advance it. Zero means no bound for that argument; with both
zero the loop continues until Ctrl-C or an error. A short cold run can finish
with zero outputs because JIT compilation consumed its duration. That is not a
successful live-output test: review counts, warm separately or run a sufficiently
long bounded parked check. Never inflate observation expiry simply to publish
the old cold-start input.

Outputs are `packets.jsonl`, `events.jsonl`, `worker.stderr.log`, the config
snapshot and `summary.json`. JSON topics carry detections and periodic status;
status explicitly says `control_qualified: false`. Check the summary status and
counts, not only the shell exit code. A duration-complete run does not by itself
prove a frame was published, received downstream or correct. CLI exit codes are
0 for a bounded completion, 2 for an error and 130 for Ctrl-C.

Only a single uniquely owned frame directory is retained during inference.
Its files are removed after the response or after stopping the worker on
cancellation; the session directory is then removed. Unrelated files in
`bundle_root` are not deleted. Raw images/clouds are not accumulated in the
evidence directory. Packet/status/log evidence can still grow during a long
run and may contain private paths; review it before publishing.

Socket disconnect fails closed instead of implicitly reconnecting and replaying
an old result. The receiver remembers a transport loss: even if rosbridge has
already reconnected by the next poll, this session cannot silently resume.
Restart the run after reviewing the connection. Sensor-header
clock resets invalidate an in-flight result by epoch; a following newly formed
bundle can be processed. Epoch, receipt expiry, transport and receiver-open
state are checked again after output filtering, immediately before publication.
These local checks are not a transport delivery acknowledgement or an atomic
guarantee against physical state changing after a publication call.
`no_bundle_timeout_s` measures continuous time waiting
for a qualified bundle between model calls, not the GPU call's duration. Missing
sensor, invalid frame/bytes or skew can therefore produce a clear input error
rather than an invented empty detection frame.

## Input and output responsibilities

| Boundary | What the integration must establish |
| --- | --- |
| Four camera images and LiDAR | Actual topic types, complete input bytes, native calibrated image sizes, point convention and intensity scale |
| Sensor bundling | Bounded component skew, no duplicate/old sample reuse, bounded queues and connection epoch |
| Model worker | One model process, one request in flight, immutable bundle files until the response, matching request/sample IDs |
| Ego handling | Reviewed vehicle-body bounds in the actual LiDAR frame, tied to the exact calibration bytes |
| Output | Checked v1 packet, original header/time provenance, expiry measured from bundle input receipt, not response receipt |
| Your tracker/planner adapter | Acquisition-time transforms, message conversion, association/motion estimation, input expiry and independent stopping behavior |

The reference v1 packet is a **detection**, not a tracked object. It contains
geometric-center boxes, class and score. No velocity, UUID, static/dynamic
decision or future path is invented to make a downstream message look complete.
If your consumer requires them, connect and validate an actual tracker.

## Output age: warning versus hard expiry

In the runnable `live.example.json`, edit the **output** section:

```json
{
  "warn_receipt_age_s": 0.5,
  "max_receipt_age_s": 1.0
}
```

These are example host-input-receipt-to-publication budgets, **not universal
safe driving limits** or GPU-only processing times. Age includes sensor
bundling, conversion, model work and host scheduling after the oldest component
reaches the Python receiver. It does not measure prior network or sensor delay.

| Local receipt age at the final output check | Behavior with this example |
| --- | --- |
| Up to 0.5 s | Publish the checked packet normally |
| Above 0.5 s, up to 1.0 s | Publish unchanged; emit latency warnings, delayed-frame counts and status evidence |
| Above 1.0 s | Drop this result, log expiry and continue with the next fresh bundle; do not terminate the runner or send a fake empty frame |

Terminal warnings are limited to about one per second; JSONL events record each
delayed publication/expiry. The status topic and summary expose both budgets,
the latest checked receipt age and `published_with_age_warning`. Detection JSON
keeps its strict v1 schema and original acquisition stamp. No delayed packet is
retimestamped, repeated or described as a new observation.
`control_qualified: false` is informational, not an additional start or output
gate; it does not block these publications or claim to certify the consumer.

`warn_receipt_age_s` is optional (`null` disables just the warning), and must be
positive and below the hard maximum when set. Existing private configs that
only specify `max_receipt_age_s: 0.5` **retain their 0.5 s hard limit**. To adopt
the new example, explicitly add the warning and change that maximum to 1.0;
updating the checkout does not rewrite private files. Both budgets are editable
for a measured application. One second is not intrinsically safe at highway
speed: the consuming tracker/planner still owns its input-age, transforms and
degraded/stopping policy.

Wrong-session, changed-frame, invalid packet, clock reset and disconnect
checks are not softened by a latency warning. Separate sensor input-age and
cross-camera skew bounds also remain unchanged. If a stream is already stale
before bundling, increasing only the output allowance will not repair it.

## Explicit ego-footprint policy

An Ego proposal appeared when the raw native point cloud was fed to the
reference model. Removing every detection or point within a fixed radius of
the LiDAR would also hide nearby pedestrians, cones or boxes. Therefore the
public example does not guess a radius or use a generic vehicle dimension.

[`configs/perception/online.example.json`](../configs/perception/online.example.json)
contains the `online_policy` subsection. Its defaults are:

This is a policy-helper example, not a complete runner config. For execution
use `live.example.json`: its `online_policy` contains only `ego_filter`, and
the output budgets are configured separately as `output.warn_receipt_age_s`
and `output.max_receipt_age_s`. The runner does not infer a same-clock
acquisition-age mapping from the helper's optional field.

- `warn_receipt_age_s: 0.5`, `max_receipt_age_s: 1.0`: the two editable output
  budgets above, not inference-speed claims.
- `max_acquisition_age_s: null`: no cross-clock acquisition-age subtraction.
- `ego_filter.enabled: false`, `bounds_m: null`, no calibration/source claim.
- `detection_policy: center_inside`, used only after the filter is explicitly
  enabled for a reviewed setup.

With filtering disabled, the model can still be inspected, but its output is
**not qualified for control** by this example. Enabling it is not control
certification either. Review calibration, time, nearby objects and the whole
consumer before driving.

To enable a footprint, provide all of the following:

```json
{
  "enabled": true,
  "frame_id": "your_actual_lidar_frame",
  "bounds_m": ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"],
  "calibration_sha256": "the_64_lowercase_hex_characters_for_your_calibration_file",
  "source": "Your measured body geometry and reviewed sensor transform, revision ...",
  "reviewed_for_sensor_setup": true,
  "detection_policy": "center_inside"
}
```

The strings in `bounds_m` above are deliberately non-runnable placeholders;
replace them with finite numeric metre bounds, with each minimum less than its
maximum. Use X forward, Y left, Z up in the **native LiDAR frame**, not the Ego
base origin or world/map frame. A roof/front-mounted LiDAR generally means the
body is not centered at `[0, 0, 0]`. Obtain the bounds from reviewed vehicle
geometry and the current sensor transform, then inspect real body returns and
nearby objects. A saved sensor pose alone does not establish body dimensions.
Record any added margin and why it does not remove adjacent real objects.

The runtime verifies the configured frame and calibration SHA256 when enabled;
an old profile cannot silently be applied to a different LiDAR setup. The
`reviewed_for_sensor_setup` flag is your explicit attestation, not an automatic
geometry check or a certification issued by this framework.

The helper supports two distinct output policies:

| Policy | Removal rule | Important limitation |
| --- | --- | --- |
| `center_inside` (default) | Box geometric center is inside the measured 3D body bounds, including boundary | Can retain a badly localized Ego box whose center is outside; a real object center inside the body volume can also be removed |
| `positive_overlap` (opt-in) | Upright rotated box and body bounds have strictly positive 3D overlap | More aggressive: can remove a real adjacent object even when its center is outside; must be specifically reviewed |

`positive_overlap` uses rotated-rectangle overlap, not merely an enlarged
axis-aligned box or the presence of one corner inside. Touching faces alone
are not positive-volume overlap. These are geometry rules, not semantic Ego
identification; neither resolves every false Ego detection.

The same bounds remove points inside the measured 3D body before model input.
Points below/above the body or immediately outside it are retained; there is
no whole ground-plane deletion. The dependency-free helper preserves each
retained float32 XYZI record byte-for-byte and does not normalize intensity.
Intensity conversion remains the worker's explicit `unit`/`ros255` policy.

```python
from morai_reliable.perception.online_policy import (
    EgoFilterPolicy, filter_xyzi_bytes, filter_ego_detections)

policy = EgoFilterPolicy.from_config(config["online_policy"]["ego_filter"])
points, removed_points = filter_xyzi_bytes(
    raw_xyzi_bytes, policy, frame_id=actual_lidar_frame,
    calibration_sha256=actual_calibration_sha256)
# Send the filtered points as part of an otherwise unchanged sensor bundle.
packet, removed_boxes = filter_ego_detections(
    model_response["packet"], policy,
    calibration_sha256=actual_calibration_sha256)
```

Point and detection removal counts belong in the integration's status/evidence,
not extra invented fields inside the strict v1 detection schema. The synthetic
regression tests include nearby boxes whose edges overlap Ego but whose centers
are outside; `center_inside` keeps them. That test is not real sensor validation.

## Time, freshness and reconnects

Keep three concepts separate: the simulator's sensor-header stamp, local input
receipt, and model processing time. An MRP ROS header is recorded as the
simulator-provided header with its stated clock domain and source; its presence
alone does not prove actual exposure time or PC clock synchronization. Do not
rename a local receipt into measured sensor acquisition, parse a native capture
filename as acquisition, or subtract host time from a simulator clock blindly.

Before publication, `check_output_freshness` validates the packet and checks:

1. The in-flight bundle's connection epoch still equals the current epoch.
2. The response is declared `live` and has the exact expected LiDAR frame and
   acquisition stamp/provenance.
3. The originating bundle's **oldest component local receipt** has not exceeded
   the hard `max_receipt_age_s` using the same local monotonic clock. Exceeding
   only the optional `warn_receipt_age_s` produces a usable but warned decision.
4. If independently qualified same-domain acquisition time is available, its
   optional acquisition-age bound also passes. Matching domain names alone do
   not establish that qualification.

The receiver invalidates its epoch on a detected source-clock reset or ROS
transport loss. Stop and restart the runner after **any sensor-profile or
calibration change**; it cannot detect physical sensor edits, another publisher
silently replacing a topic, or an unchanged-looking stamp from a new rig.
An independently written integration must also discard old buffers/results at
that boundary. Do not let an inference queue accumulate old observations.

A stale or failed inference produces status/error evidence, **not a fresh empty
detection packet**, and the previous packet is not refreshed or replayed.
An actually observed empty frame is a valid packet and is different from no
fresh perception. The downstream tracker/controller must expire its last input
and stop or follow its independently reviewed degraded policy. Silence on a
topic does not itself brake a vehicle.

The pure helper's `FreshnessDecision` reports `usable`, `reason`, `warning`, and local
receipt/acquisition ages where available. It does not enforce downstream input
timeouts after publication, observe clocks continuously, synchronize sensors,
or authorize vehicle movement.

## Owned model-process lifecycle

`morai_reliable.perception.worker.OwnedJsonlWorker` runs the reference stdio
protocol without importing ROS, PyTorch or NumPy. Pass an argv list, never a
shell string. `start(expected_frame_id=..., expected_calibration_sha256=...)`
waits for a matching stderr `ready` record. `request(request_dict)` sends one
request and returns its checked packet; concurrent callers are serialized.
The caller still checks bundle freshness and connection epoch before publishing.

The startup default is 300 s and a request's default deadline is 120 s; these
are editable process bounds, not acceptable live observation ages. A cold CUDA
request can compile kernels. Warm the model with a reviewed **offline** bundle,
do not publish that response as live, then start fresh live inputs. A model
`ready` event by itself is not a completed inference or a warm GPU.

Response lines are bounded to 4 MiB, input request lines to the reference's
65,536 bytes, and at most one response can be queued. Stderr is copied verbatim
to a new, non-overwritten log. A response must match the in-flight request ID
and sample ID and satisfy the strict packet schema. EOF, timeout, malformed or
unsolicited stdout, and explicit model/validation errors fail this worker
instance; no previous packet is returned. The integration decides whether to
restart with a new epoch, not an automatic retry queue.

Call `close()` in a `finally` block or use the context manager. Cleanup sends
TERM, then bounded KILL if necessary, to the owned host process group only.
It never searches/kills every Python, ROS, detector or Docker process. For a
Docker argv, use an explicit unique container identity, retain normal signal
proxying, and separately verify/stop **that owned container** on cleanup:
terminating a host Docker CLI is not proof the Docker daemon stopped its
container. Do not use a global `docker stop`/`prune` as lifecycle management.

The CPU worker tests run small real child processes, including repeated
requests, malformed output, timeout and owned-group cleanup. They do not build
a GPU image or establish GPU throughput.

## Converting the JSON packet to your ROS messages

The transport example uses `std_msgs/String` containing the exact v1 JSON
packet. Treat it as a non-latched interchange/debug topic, not a universal
Autoware object message and not a direct planner input. The packet itself
retains frame, box-origin, units and timestamp provenance; a String has no ROS
header of its own. There is no implied world-coordinate conversion.

Your adapter should validate the JSON, reject expired or wrong-session input,
transform using the actual sensor extrinsics and appropriate ego pose, and
then fill your tracker's detection message. Convert geometric-center versus
bottom-center conventions explicitly. For a ROS message that requires a header
stamp, document how the declared clock maps to that consumer; do not silently
replace it with publication time. Never fill unknown velocities or track IDs
with fabricated observations just to satisfy a field.

Wire your final controller-readable output into the separate
[external stack readiness contract](STACK_INTERFACE.md). Validate initially
with the vehicle parked. Only then use a reviewed clear, low-speed scene with
an independent stop procedure and record the actual sensor, model, tracker,
planner and controller revisions. Readiness observes channels, not their
physical correctness or driving safety.

For an integration that is too stack-specific to solve here, use the bounded
[AI-agent handoff and minimal issue guide](INTEGRATION_HELP.md). Report the
smallest failed boundary and preserve the version/calibration/time evidence;
do not bypass a failure by dropping collision checks or claiming mock success
as a licensed closed-loop drive.
