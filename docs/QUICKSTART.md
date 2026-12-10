# Run the MRP framework

Use the Python core for native capture and campaign evaluation. Install the BEVFusion environment only when you need training or inference. The two environments do not need to share Python, CUDA or ROS installations.

For setup errors, see [Troubleshooting](TROUBLESHOOTING.md). For what has
actually been exercised, see [Verification](TESTING.md).

## Install the core

On Linux with Python 3.8 or newer:

```bash
git clone https://github.com/fluffyluv/morai-sim-reliable-perception.git
cd morai-sim-reliable-perception
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[simulator,export,test]'
python -m pytest -q
```

The installation does not download models or start the simulator. Use [BEVFusion's separate Docker instructions](BEVFUSION.md) for GPU dependencies; do not install old MMDetection packages into this core environment. The core `export` extra pins Pillow below 11; the GPU recipe has its own image-library versions. Do not install `.[export]` into that GPU environment to resolve a core-host problem or force both environments to share one Pillow version. Exchange the checked files and contracts between them instead.

## Connect MRP

The reference build is personal MRP `26.R1.H3`, not the competition MR launcher. MRP must be licensed, running the intended map, and initially in P at rest. The Python tools cannot supply or bypass a license.

### Terminal 1: matching ROS1 rosbridge

If you already have ROS1 Noetic and the matching MRP `morai_msgs` package, source those environments and run:

```bash
roslaunch rosbridge_server rosbridge_websocket.launch address:=127.0.0.1 port:=9090
```

Check the actual listener with `ss -ltn 'sport = :9090'`. Some older rosbridge/
Autobahn combinations still bind all interfaces despite the `address` argument;
the argument is not proof of isolation. If it shows `0.0.0.0` or `[::]`, use an
appropriate firewall/trusted isolated network or a corrected bridge build
before enabling control access. Do not expose it to the Internet.

Otherwise the transport-only image builds the official MRP message revision:

```bash
docker build -f docker/rosbridge/Dockerfile -t morai-rp/rosbridge:mrp26 .
docker run --rm --name morai-rp-rosbridge --network host morai-rp/rosbridge:mrp26
```

The Docker path is for Linux hosts and uses host networking. Do not run it alongside another master/bridge on the same ports. It includes neither MORAI nor the perception model. It includes `tf2_msgs` for MRP's TF publisher and initializes the ROS environment before enabling strict unset-variable checks. Its small [`bind_interface.py`](../docker/rosbridge/bind_interface.py) build-time patch makes the older Autobahn-based server pass the configured address to the actual Twisted listener; the upstream file and notices are retained. An unrecognized server layout stops the build for review rather than silently exposing the listener. Still check `ss`: the native ROS installation above is not changed by building this image. See [the test record](TESTING.md) for transport and GPU-image verification separately.

For **framework-only capture/online checks**, with no native host ROS nodes that
need this master, you can instead isolate ROS inside the container and expose
only its WebSocket on the host's loopback interface:

```bash
docker run --rm --name morai-rp-rosbridge \
  -p 127.0.0.1:9090:9090 morai-rp/rosbridge:mrp26 \
  roslaunch rosbridge_server rosbridge_websocket.launch address:=0.0.0.0 port:=9090
```

Here `0.0.0.0` is **inside the container**; the published host port is restricted
to `127.0.0.1`. The Python framework still connects to `ws://127.0.0.1:9090`.
Native ROS nodes on the host do not automatically share this isolated master.
Use the host-network variant above when integrating such nodes, with explicit
ROS network configuration and a trusted network. Run only one variant on 9090.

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

The network template must be saved by **your own same-build MRP** and contain
the named ROS interfaces. By default the tool retains the vendor's full row
layout, ordering and Ego/Simulator metadata. It updates only the seven required
Ego interfaces: Ego/Object/Collision, ScenarioLoad, SaveSensorData, control and
event service. Other interfaces keep their source settings: this is **not a
network whitelist**. Review the result before connecting; the framework does
not automatically call unrelated services. It refuses to overwrite an output.

Load the derived network through MRP's file selector; if your selector lists
only installed files, copy it to the same-version Network folder under a new
basename. Preserve a separate original template. The optional `--minimal`
seven-row profile is experimental: a sparse profile did not restore all
subscribers in the connected MRP check, whereas the original full profile did.
This observation does not establish a vendor root cause.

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

This command checks fresh Ego telemetry, reports observed collision evidence,
and includes best-effort `command_connections` ROS graph diagnostics for load,
save and control subscribers. It does not load a scenario, switch gear, request
a capture or start a controller. `subscriber_observed: false` explains why Ego
can arrive while commands do nothing; `null` means the graph query failed, not
that a subscriber exists. These are diagnostics, not a new hard execution gate,
and a ROS subscriber is not a simulator acknowledgement. If fresh Ego is absent,
fix the network/message revision before collection. See
[connection troubleshooting](TROUBLESHOOTING.md#mrp-and-ros-connection).

## Collect one scene first

Follow [the dataset guide](DATASET.md) to save reviewed layout templates. Keep
your configuration outside the shared examples:

```bash
cp configs/dataset/mrp_static.example.json local/dataset.json
```

In the copied file, set the actual `map_name`, `network_template` to
`"mrp_ego_ros.json"`, and the first template's `path` to `"mrp_layout_a.json"`.
These paths are relative to `local/dataset.json`, not the shell. Save that
reviewed object-bearing layout under `local/` before generating. The example
keeps one training layout; a real training run also needs a separate validation
layout group. Generation is offline; capture contacts MRP:

```bash
morai-rp dataset generate --config local/dataset.json --output work/campaign
morai-rp dataset capture --config local/mrp.json --manifest work/campaign/manifest.json --output work/captures
```

The collector installs new scenario files only, confirms the expected Ego position, requests Park, preserves a warm-up snapshot separately, and copies complete native timestamp groups. It does not remove files from the simulator's SensorData directory. Repeated collection therefore needs space in both the simulator output and capture archive. Use `--resume` only with unchanged inputs and verified earlier raw files.

Keep the reviewed network connected before capture. The tested capture path
loads each generated same-build Ego network sidecar (`capture.load_network:
true`), waits for scene/reconnection settling (`settle_s: 4.0`), then checks
fresh expected Ego pose before requesting Park and saving. Earlier reload and
no-reload attempts failed; full-layout preservation alone was not the fix.
See [the port record](MRP_PORT.md) for the tested sequence and limits.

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

For the first single-layout capture, use `--split train` in both offline
inference and rendering. The example's `val` commands require a separately
captured validation layout; an empty validation set is not a broken model.
Inspecting the first training scene is not independent performance evaluation.

After offline input inspection, [the persistent stdio adapter](BEVFUSION.md#7-persistent-single-frame-stdio-adapter)
lets your bridge keep the model loaded while sending explicit frame bundles.
Its response uses [the detection packet contract](PERCEPTION_INTERFACE.md).
For ROS1 streams, [the online adapter](ONLINE_INTEGRATION.md) supplies
latest-only bundling and JSON publication. You declare actual topics/frames,
calibration, intensity scale and header-clock provenance; it does not discover
or certify them. Your bridge still adapts packets to your tracker/planner's
messages. Connect that stack to the validator only after a supervised low-speed
integration check.

## Connect your driving stack

This is the framework's extension boundary, not a requirement to distribute
your planner or controller. You provide reviewed executable hooks and keep the
stack's own message types and launch files. The validator observes outcomes; it
does not translate arbitrary detector messages into your planner's inputs.

The four-camera/LiDAR native capture profile is not automatically a complete
driving sensor profile. Add GNSS/IMU or your own localization/TF source if your
stack needs them. Reading `/Ego_topic` for the evaluator does not publish an
odometry/TF stream for Autoware, and this core does not replace localization.

First run the [synthetic replay](VALIDATION.md#start-with-the-offline-regression). For live tests, edit `configs/validation/live.example.json` with your scenario basenames, expected start and goal, model/planner startup, readiness/route preparation, controller start and recording commands. The framework does not choose a route or implement a general-purpose planner.

For an explicit topic/frame/readiness contract, start instead from
`configs/validation/external_stack.example.json` and follow
[the external-stack interface](STACK_INTERFACE.md). It adds a read-only
pre-start observer and per-case readiness evidence; it does not provide a
planner or safe-route proof. The sensor/model JSON adapter is a separate
optional process, not automatically launched by that observer.

```bash
morai-rp validate --config local/validation.json --output work/live-validation \
  --live --allow-motion --simulator-config local/mrp.json
```

`--allow-motion` is explicit because this command can launch your controller. The runner stops only processes it owns and attempts verified Park at the end. If Park or telemetry fails, do not assume the vehicle stopped: inspect MRP before proceeding. For live CPU/GPU overload, a telemetry system error is not counted as a perception or driving failure.
