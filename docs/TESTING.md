# Verification and known boundaries

The implementation target is **personal MRP 26.R1.H3**, not the MR competition
runtime. Tests below were run during extraction on 2026-12-11. Historical paper
metrics remain separate from these software checks.

The compact machine-readable summary is
[`framework_verification.json`](../results/framework_verification.json).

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
| Collector generation/export and validation engine | Automated CPU tests: layout-group splits, resume identities, missing/corrupt native files, PNG validity, native GT geometry, classification and cleanup cases |
| Real ROS transport | A dedicated ROS master, rosbridge, MRP message/service schema and **synthetic ROS publisher** exercised doctor, Park service, ScenarioLoad, SaveSensorData and export; this was not a MORAI session |
| Clean transport image | The Dockerfile built from a pinned ROS Noetic base and official MRP messages; this is a transport image, not the GPU image |
| Preserved native MRP data | Four PNGs, 19,200 XYZI points and native component GT parsed; calibration agreed with the historical helper within 1.67e-16; two object-bearing camera views checked against native GT, maximum screen difference 0.531 px |
| BEVFusion source and checkpoint | Exact upstream source patch verified; reference E12 state dict loaded strictly, one preserved MRP frame completed GPU AMP inference |
| Fresh training execution | One synthetic GPU training step, validation and checkpoint save completed; this is not a convergence or AP result |
| Offline generation scale | 30,750 synthetic scenarios and 30,750 sidecars generated and checksum-verified in temporary RAM storage; no simulator/sensor acquisition or diversity-performance claim |

The detailed native-data report is
[`mrp_native_contract_verification.json`](../results/mrp_native_contract_verification.json).
The GPU environment, input provenance and untested optimization paths are in
[`VERIFICATION.json`](../integrations/bevfusion/VERIFICATION.json).

## Still required on a user's installation

- A newly connected, licensed MRP run: the tests above do not establish that a
  new ScenarioLoad or native capture succeeded in today's simulator session.
- A complete clean build of the GPU image. GPU executions used an existing
  compatible development image with the new public source mounted read-only.
- Review of the user's assets, sensor calibration, point intensity range,
  visibility, ground placement and scene diversity.
- Multi-epoch training and appropriate validation data for the user's build.
- Online detector/tracker/planner integration and closed-loop qualification.
  The public validator can run user-supplied stack commands, but it does not
  bundle the historical Autoware/controller or a live BEVFusion ROS bridge.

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

```bash
python -m pip install 'build>=1.2,<1.3'
python -m build
python tools/check_distributions.py dist
```
