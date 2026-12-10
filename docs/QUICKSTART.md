# Run the MRP framework

Use the Python core for native capture and campaign evaluation. Install the BEVFusion environment only when you need training or inference. The two environments do not need to share Python, CUDA or ROS installations.

For setup errors, see [Troubleshooting](TROUBLESHOOTING.md). For what has
actually been exercised, see [Verification](TESTING.md).

## Install the core

On Linux with Python 3.8 or newer:

```bash
git clone --branch framework/mrp-public-release https://github.com/fluffyluv/morai-sim-reliable-perception.git
cd morai-sim-reliable-perception
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[simulator,export,test]'
python -m pytest -q
```

The installation does not download models or start the simulator. Use [BEVFusion's separate Docker instructions](BEVFUSION.md) for GPU dependencies; do not install old MMDetection packages into this core environment.

## Connect MRP

The reference build is personal MRP `26.R1.H3`, not the competition MR launcher. MRP must be licensed, running the intended map, and initially in P at rest. The Python tools cannot supply or bypass a license.

### Terminal 1: matching ROS1 rosbridge

If you already have ROS1 Noetic and the matching MRP `morai_msgs` package, source those environments and run:

```bash
roslaunch rosbridge_server rosbridge_websocket.launch address:=127.0.0.1 port:=9090
```

Otherwise the transport-only image builds the official MRP message revision:

```bash
docker build -f docker/rosbridge/Dockerfile -t morai-rp/rosbridge:mrp26 .
docker run --rm --name morai-rp-rosbridge --network host morai-rp/rosbridge:mrp26
```

The Docker path is for Linux hosts and uses host networking. Do not run it alongside another master/bridge on the same ports. It includes neither MORAI nor the perception model. The transport-only image built successfully from the pinned ROS base and official MRP messages; see [the test record](TESTING.md) for the separate GPU-image boundary.

### Terminal 2: configure paths and derive the network

Set the root to your MRP installation's actual `SaveFile` directory. The path is on the simulator machine; native file capture currently requires a shared/local filesystem visible to this Python process.

```bash
export MORAI_SAVE_ROOT='/path/to/your/MRP/MoraiLauncher_Lin_Data/SaveFile'
mkdir -p local
cp configs/mrp.local.example.json local/mrp.json
morai-rp prepare-network \
  --template "$MORAI_SAVE_ROOT/Network/26.R1.H3/ros.json" \
  --output local/mrp_ego_ros.json
morai-rp doctor --config local/mrp.json
```

The network template must be saved by **your own same-build MRP** and contain the named ROS interfaces. The tool preserves their vendor fields, keeps Ego `UNIQUEID=0`, removes Simulator `-100`, and selects Ego/Object/Collision, ScenarioLoad, SaveSensorData, control and event service. It refuses to overwrite an output. Load this derived network through MRP's file selector; if your selector lists only installed files, copy it to the same-version Network folder under a new basename. Do not use the GUI-modified copy as the next generation source.

For two PCs, change the rosbridge host to the ROS machine's reachable IP when deriving the profile (`--host ROS_PC_IP`) and in `local/mrp.json`. Also bind the **server** to the ROS PC's LAN interface instead of loopback:

```bash
# Native ROS alternative
roslaunch rosbridge_server rosbridge_websocket.launch address:=0.0.0.0 port:=9090
# OR Docker alternative, not both
docker run --rm --name morai-rp-rosbridge --network host morai-rp/rosbridge:mrp26 \
  roslaunch rosbridge_server rosbridge_websocket.launch address:=0.0.0.0 port:=9090
```

Do not expose this unauthenticated control bridge to the Internet; restrict it
to the simulator PC using a trusted interface/firewall. Native capture also
needs an explicit shared directory. A reachable WebSocket alone does not make
sensor files available across PCs.

### MRP: sensor and network setup

1. Load your map and a stationary source layout. Save a scenario with Ego in P and zero speed. Keep object IDs and asset choices available in your MRP build.
2. Load a sensor file containing four RGB cameras and one 3D LiDAR. Enable native RGB/intensity plus LiDAR intensity and 3D instance/8Points ground truth in the simulator's capture settings. Camera IDs 1–4 and LiDAR ID 5 match the example; edit required patterns if yours differ.
3. Load and Connect the derived Ego ROS network to the bridge. Native SaveSensorData capture is separate from UDP sensor streaming: the snapshot collector does not require a UDP receiver or a live detector.
4. Keep the capture settings, camera dimensions, FOV and extrinsics fixed within a dataset. Save that exact sensor configuration and copy it to `local/mrp_sensor.json` for calibration (or pass its actual full path below).

```bash
morai-rp doctor --config local/mrp.json --live
```

This last command only checks fresh Ego telemetry and reports observed collision evidence. It does not load a scenario, switch gear, request a capture or start a controller. If it cannot see fresh Ego, fix the network/message revision before collection.

## Collect one scene first

Follow [the dataset guide](DATASET.md) to save reviewed layout templates and edit `configs/dataset/mrp_static.example.json`. Generation is offline; capture contacts MRP:

```bash
morai-rp dataset generate --config configs/dataset/mrp_static.example.json --output work/campaign
morai-rp dataset capture --config local/mrp.json --manifest work/campaign/manifest.json --output work/captures
```

The collector installs new scenario files only, confirms the expected Ego position, requests Park, preserves a warm-up snapshot separately, and copies complete native timestamp groups. It does not remove files from the simulator's SensorData directory. Repeated collection therefore needs space in both the simulator output and capture archive. Use `--resume` only with unchanged inputs and verified earlier raw files.

Inspect the captured RGB, GT, asset presence, ground placement and scene layout before scaling up. Structural checks do not establish full visibility, absence of physical overlap, or correctness of the simulator's annotation itself. Weather/time cohorts are set through MRP's UI; the generator does not invent unsupported scenario fields to change them.

## Train or infer

Derive calibration from the exact saved pinhole sensor configuration, then export native frames with the correct intensity scale:

```bash
morai-rp dataset calibration --sensor-config local/mrp_sensor.json --output local/calibration.json
morai-rp dataset export --capture-root work/captures --output work/export \
  --calibration local/calibration.json --point-intensity-scale ros255
```

`ros255` matches the inspected MRP native profile. Inspect your points before choosing it; `unit` is available for already normalized input. Do not normalize twice. Distorted/fisheye cameras are not silently treated as pinhole cameras.

Then follow [the BEVFusion guide](BEVFUSION.md). Model weights are available only by request; a new training run can start without the paper's E12 checkpoint.

## Connect your driving stack

The four-camera/LiDAR native capture profile is not automatically a complete
driving sensor profile. Add GNSS/IMU or your own localization/TF source if your
stack needs them. Reading `/Ego_topic` for the evaluator does not publish an
odometry/TF stream for Autoware, and this core does not replace localization.

First run the [synthetic replay](VALIDATION.md#start-with-the-offline-regression). For live tests, edit `configs/validation/live.example.json` with your scenario basenames, expected start and goal, model/planner startup, readiness/route preparation, controller start and recording commands. The framework does not choose a route or implement a general-purpose planner.

```bash
morai-rp validate --config local/validation.json --output work/live-validation \
  --live --allow-motion --simulator-config local/mrp.json
```

`--allow-motion` is explicit because this command can launch your controller. The runner stops only processes it owns and attempts verified Park at the end. If Park or telemetry fails, do not assume the vehicle stopped: inspect MRP before proceeding. For live CPU/GPU overload, a telemetry system error is not counted as a perception or driving failure.
