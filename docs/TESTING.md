# Verification and known boundaries

The implementation target is **personal MRP 26.R1.H3**, ported from tools used
with competition **MR 25.S4.MolitCamp03**. Historical paper metrics remain
separate from these software and connected checks. Some extraction artifacts
retain their original recorded date; the newly connected check below was run
on 2026-12-10 after correcting the workstation clock. See [the port record](MRP_PORT.md).

The compact machine-readable summary is
[`framework_verification.json`](../results/framework_verification.json).
The current candidate passed **408 CPU tests**. The
[latency-policy check](../results/latency_policy_verification.json) separates
the public example's 0.5 s warning from its 1.0 s hard per-result expiry and
retains the previous loaded-host measurements as historical evidence, not a
universal framework limit. Relaxed admission is not faster inference or control
qualification. Existing private hard-expiry settings are preserved.
The preceding 381-test
[private-delivery qualification](../results/private_delivery_verification.json)
records full selected-input integrity, restored-data/model execution, empty
annotation handling and a fix preserving original source IDs in inference
JSON. Data and weights remain private candidates, not public downloads.
The preceding 361-test
[host-decoder follow-up](../results/live_decoder_followup.json) records scalar/vector
parity, lower PointCloud2 conversion cost and a real parked validator lifecycle.
It also retains the negative fixed-duration result: 31/33 results expired under
that revision's unchanged 0.5 s hard policy on the shared MRP/inference host.
A short three-packet check is not steady delivery; another host needs its own
measurement rather than inheriting this machine's observed timing.
The preceding 349-test revision's independent GPU-image build,
new parked MRP capture, initial-reconnect recovery and live freshness failures
are recorded in [`release_qualification.json`](../results/release_qualification.json).
That image was built on the same workstation, not a second physical machine.
The preceding online revision passed 339 CPU tests and a clean core-wheel
installation outside the checkout. Its source hashes, parked ROS sensor/model
check and remaining issues are in
[`online_verification.json`](../results/online_verification.json).
The earlier 195-test interface-only revision and its two-request offline GPU
worker check remain recorded separately in
[`interface_verification.json`](../results/interface_verification.json).

## Reproduce the CPU checks

From a fresh checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test,export]'
python -m pytest -q
python tools/check_results.py
python tools/check_public_release.py
```

Tests use synthetic scenes and telemetry, temporary files and fake transports.
They do not launch MORAI or command a real vehicle. The replay example includes
intentional collision/stopped/deadline failures; its nonzero exit is expected,
not a broken installation:

```bash
morai-rp validate --config configs/validation/replay.json \
  --output work/replay_check
```

## What was exercised

| Check | Evidence and boundary |
| --- | --- |
| Separate latency warning/hard expiry | CPU boundary, legacy-config, status/logging and post-filter expiry tests. In 35 s while parked, 18 independently checked packets aged 0.507–0.803 s published with warnings; one 2.189 s cold result was dropped without stopping. Current example: warn above 0.5 s, drop above 1.0 s; unchanged acquisition and packet schema. This changes admission, not inference speed or a universal safe driving deadline. |
| Historical selected-input audit | 30,750 scenes, 123,000 JPEGs and 215,250 selected sensor/GT files checked against source hashes; finite unit-intensity XYZI and retained box/native-corner consistency passed. No train/val layout-ID or exact sensor-group overlap was found. This is not full visual annotation certification or cross-domain independence. |
| Restored data/model and source identity | New recipe-built image, 58 matching runtime/frozen-source hashes; only restored candidates mounted. All 46 source IDs preserved through inference, empty annotations loaded/inferred, one actual-data random-start training iteration/validation/save and two persistent requests passed. No new AP, convergence or autonomous-drive result. |
| Requested bundle verifier | CPU malformed-path/link/checksum/duplicate/missing-file cases plus full private shard/member checksum verification. It never extracts or executes a checkpoint. These are integrity checks, not authorship/redistribution approval. |
| Host PointCloud2 decoder follow-up | Optional NumPy vectorization with dependency-free fallback and synthetic byte/error parity tests. Observed conversion median changed from 135 ms to about 30 ms in the new ROS/WebSocket receiver; the historical native-ROS competition bridge already used NumPy views. These loaded-host durations are not isolated speed benchmarks. The then-configured 0.5 s hard budget admitted only 2/33 requests in 35 s; that host observation is not an intrinsic framework limit. |
| Actual parked validator lifecycle | Native scenario load, expected-pose match, 42 fresh telemetry samples, expected `NO_DEPARTURE`, owned cleanup and verified Park. No user stack or controller was started; this is not a driving-success result. |
| Independent public-source GPU image | Pinned public base, uncached project builds, new MMCV/BEVFusion operations; synthetic training/validation/save, strict E12 inference on three new MRP captures and two stdio requests passed execution checks. No retained ops were mounted. Small numerical differences prevent a bitwise-parity claim. |
| MRP network recovery and repeat loads | After reconnecting both Ego network panels, two six-load runs and a three-scene native campaign completed without per-scene manual reconnects. Restarting the bridge did not automatically reconnect MRP during the observed window; its Connected label was stale. Vendor root cause is not established. |
| New-image live freshness | The unchanged 0.5 s output-age policy published zero frames in this session. A separately labelled 1.0 s parked transport diagnostic delivered three independently validated packets. This is not a latency improvement or control qualification. |
| Collector generation/export and validation engine | Automated CPU tests: layout-group splits, resume identities, missing/corrupt native files, PNG validity, native GT geometry, classification and cleanup cases |
| External-stack contract | CPU schema, receipt identity/freshness and mocked controller-start ordering checks; a read-only connected MRP probe also confirmed actual Ego/Collision types and fresh message receipts. It did not test online BEVFusion-to-planner delivery. |
| 3D detection payload | CPU validation/conversion checks for native-LiDAR frame, geometric-center 7D boxes, classes, scores and caller-supplied acquisition-time provenance. No live inference node or acquisition-latency measurement was tested by this schema check. |
| Real ROS transport | A dedicated ROS master, rosbridge, MRP message/service schema and **synthetic ROS publisher** exercised doctor, Park service, ScenarioLoad, SaveSensorData and export; this was not a MORAI session |
| Clean transport image | The Dockerfile built from a pinned ROS Noetic base and official MRP messages; this is a transport image, not the GPU image |
| Preserved native MRP data | Four PNGs, 19,200 XYZI points and native component GT parsed; calibration agreed with the historical helper within 1.67e-16; two object-bearing camera views checked against native GT, maximum screen difference 0.531 px |
| BEVFusion source and checkpoint | Exact upstream source patch verified; reference E12 state dict loaded strictly, one preserved MRP frame completed GPU AMP inference |
| Fresh training execution | One synthetic GPU training step, validation and checkpoint save completed; this is not a convergence or AP result |
| Offline generation scale | 30,750 synthetic scenarios and 30,750 sidecars generated and checksum-verified in temporary RAM storage; no simulator/sensor acquisition or diversity-performance claim |
| Newly connected MRP native save | Licensed `26.R1.H3`, Ioniq5, K-City, P at rest: warm-up and accepted background saves each contained four readable RGB PNGs, 19,200 XYZI points and expected empty native GT. No actor annotation, ScenarioLoad or driving was tested by this background pilot. |
| Newly connected static campaign | Vehicle, pedestrian and mixed-object scenes captured 3/3 using Ego-only full interface sidecars, network reload, 4 s settling and fresh expected Ego pose before post-load Park. Native file/actor checks passed; no controller or closed-loop drive was involved. |
| New native geometry | 136 matching native LiDAR/camera corners across the three scenes: maximum optical discrepancy 2.28 mm and screen discrepancy 0.317 px. This checks the inspected sensor/profile coordinates, not detector accuracy. |
| New capture to GPU | All three native frames exported, calibrated, converted and processed with the reference checkpoint. A qualitative four-camera/BEV rendering was inspected. No AP or cross-build performance claim. |
| Persistent detector worker | One loaded model processed two offline requests with the detection-packet contract; boxes, classes and scores exactly matched the offline reference for those inputs. Public locked Python source was used, but two matching compiled operation binaries came from the retained development image. Acquisition metadata was explicitly synthetic, not a latency measurement. |
| Live ROS sensor bundles | Parked MRP, four JPEG cameras plus PointCloud2: ten bundles at a diagnostic 5 Hz profile, observed source-header skew 6–77 ms within the configured 80 ms limit. Header provenance was retained; exposure timing was not independently established. |
| Live model to JSON topic | One model, four requests, three published frames independently received and packet-validated. One cold-start result expired and was not published. The three local receipt-to-publication ages were 443–488 ms, not a source-acquisition latency benchmark. Ego filtering was OFF and an Ego proposal remained, so this is not planner-ready/control qualification. |

The detailed native-data report is
[`mrp_native_contract_verification.json`](../results/mrp_native_contract_verification.json).
New connected capture, lifecycle trials and read-only probe evidence are in
[`mrp_connected_verification.json`](../results/mrp_connected_verification.json).
The GPU environment, input provenance and untested optimization paths are in
[`VERIFICATION.json`](../integrations/bevfusion/VERIFICATION.json).

## Still required on a user's installation

- Visual GT/projection and physical actor-placement review for each new sensor,
  map and asset profile. Passing the three-scene acquisition lifecycle does not
  establish the correctness or visibility of every native label.
- Qualification on a second physical machine, other CUDA targets and a user's
  driver/sensor setup. The new image was built independently on the same host.
- Review of the user's assets, sensor calibration, point intensity range,
  visibility, ground placement and scene diversity.
- Multi-epoch training and appropriate validation data for the user's build.
- User tracker/planner integration and closed-loop qualification. The online
  adapter publishes detection JSON, not arbitrary planner messages; the
  validator can run user-supplied stack commands but does not bundle the
  historical Autoware/controller or certify the user's control inputs.

The collector intentionally starts with a user-saved scenario and network from
the same MRP build. It will not silently substitute historical MR assets or
claim it can vary weather/time fields absent from the saved JSON schema.
Weather/time cohorts are set in the MRP UI and recorded as expected metadata.

## Optional real-ROS transport smoke test

Use only a dedicated ROS master and bridge port with no MORAI connected. Source
the matching MRP `morai_msgs` workspace, install `.[simulator,export]` into a
Python environment that can import `rospy`, then run:

For an isolated Python 3.8 venv on a sourced Noetic host, the fixture also
needs `python -m pip install 'PyYAML>=6,<7' 'rospkg>=1.5,<2'`. These are optional
ROS-fixture dependencies, not requirements of the normal non-ROS core client.

```bash
# Terminal 1, isolated master
ROS_MASTER_URI=http://127.0.0.1:11341 roscore -p 11341
# Terminal 2, matching MRP messages must be sourced here
ROS_MASTER_URI=http://127.0.0.1:11341 roslaunch rosbridge_server \
  rosbridge_websocket.launch address:=127.0.0.1 port:=9095
# Terminal 3, same dedicated master and message workspace
ROS_MASTER_URI=http://127.0.0.1:11341 python tools/ros_transport_smoke.py \
  --port 9095 --output /tmp/morai-rp-synthetic-transport-01
```

The output directory must be new. The fixture publishes synthetic Ego/Object/
Collision messages, acknowledges the Park service and writes synthetic sensor
files. Its report is software-transport evidence, never simulator or model
accuracy evidence. Do not run this fixture on a live simulator's ROS master.

The package was also built into an sdist and wheel, then the wheel was installed
in an isolated venv and exercised from outside the repository. The core CLI and
real-ROS synthetic capture/export path passed without relying on the original
competition repository's Python imports. The wheel contains the Python core;
configs, integration source and documentation are used from the Git checkout.
Both distribution formats retain the exact Apache LICENSE, project NOTICE and
third-party notice files. CI checks the archive contents as well as the source
tree; this does not license separately excluded data or media.

The current online core-package check installed a wheel built from its sdist into a new
venv with no ML/ROS dependencies or editable install, ran outside the checkout
with `PYTHONPATH` unset, and confirmed all 30 core Python files matched the tested
source. Imports, the main/prepare-sensors/live CLI help, `pip check` and exact
notice checks passed without optional ROS/ML libraries installed. The earlier
interface-only check also exercised replay and mocked readiness/start/Park.
These are core-package checks, not a clean GPU-image or connected-driving result.

```bash
python -m pip install 'build>=1.2,<1.3'
python -m build
python tools/check_distributions.py dist
```
