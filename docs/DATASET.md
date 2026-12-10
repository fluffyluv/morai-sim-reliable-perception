# Collect a dataset with MORAI SIM personal (MRP)

The public collector creates deterministic variants of **your own saved MRP
scenarios**, loads them through ROS/rosbridge, requests synchronous sensor saves,
and exports native labels without reconstructing them from a streaming object
topic. It is a small, inspectable static-snapshot workflow. It is not a copy of
every competition-specific asset, ground-placement rule, or 30,750-scene campaign.

You need your own valid MRP license, map and assets. This repository does not
redistribute the simulator, its maps, asset catalog, or licensed scenario pack.

## 1. MRP is not the expired competition MR installation

The development machine used two separate launcher installations. The historical
competition MR build was 25.S4.MolitCamp03; the personal MRP reference build was
26.R1.H3. These build labels are evidence, not a requirement that a future reader
must find that exact old build.

| Contract | Public MRP workflow |
| --- | --- |
| Scenario and network schema | Save a new template in the MRP build you actually run |
| Asset availability | Verify in MRP; an accepted DataID can still produce no visible actor |
| Heading offset | Zero; do not apply the competition MR -1.347 degree correction |
| Scenario sidecar | `EgoNetwork/<scenario>_MN.json`, only Ego `UNIQUEID=0` |
| Active network | Connect before the campaign; each scene loads the generated same-build Ego sidecar by default |
| Simulator network | Configure separately; do not reload Simulator `UNIQUEID=-100` per scene |
| Save request | `is_custom_file_name=false`, empty custom filename and directory |
| Saved RGB | `CAMERA_n/<timestamp>_Intensity.png` in the observed MRP profile |
| Saved LiDAR | `LIDAR_n/<timestamp>_Intensity.bin`, native float32 XYZI |
| Native box GT | Matching `*_Instance.txt` and `*_Instance_8Points.txt` |

In the personal build used here, custom SaveSensorData output names could save
cameras while omitting 3D LiDAR. The adapter therefore writes to the simulator's
default SensorData root and **copies** a verified timestamp group afterwards.
It never cleans that root. Plan disk space accordingly.

An older MR/MRP *hybrid online rosbag* recipe is a different acquisition contract:
its UDP streams plus ROS Ego/Object/ScenarioLoad do not by themselves enable
native SaveSensorData annotation export. Do not substitute that profile here.

## 2. Prepare one manually reviewed MRP scene

1. Open MRP, select your map, and place a stationary Ego in **P**. Position a few
   supported assets on the road, with clear separation from Ego and each other.
2. Save this scenario from the current MRP UI. Do not manufacture DataIDs from an
   MR catalog. Start with a single simple layout before adding randomization.
3. Enable the four camera images, a LiDAR and the native annotation exports you
   need. The example assumes `CAMERA_1` through `CAMERA_4` and `LIDAR_5`; change
   `capture.required_patterns` if your sensor IDs differ.
4. Connect the ROS/rosbridge Ego network. It must support `/ScenarioLoad`,
   `/SaveSensorData`, `/Ego_topic`, `/Object_topic`, `/ctrl_cmd`, and the configured
   MORAI EventCmd service. Collision observation is useful and should be enabled.
5. Save the Ego ROS network profile from that same build. The generator extracts
   the full `UNIQUEID=0` interface list and its vendor layout, excluding the
   Simulator entry even if the GUI added it. Do not reduce the vendor list to
   the few rows the client calls unless you are explicitly testing that behavior.
6. Set weather and time in MRP and verify a manual save creates the expected
   images, point file and native GT. The collector does not claim that changing
   a config string changes the actual simulator weather.

Enable the **per-sensor Capture Mode button** beside each camera/LiDAR in
Sensor Properties / Active List. A normal intensity stream can save RGB/XYZI
without native instance labels; the top-bar Recording mode is not proof that
these per-sensor switches are enabled. Check actual `Instance.txt` and
`Instance_8Points.txt` files, not just PNG/bin presence.
See [MORAI's capture instructions](https://help-morai-sim-en.scrollhelp.site/morai-sim-standard-en/capture-sensor-data).

Keep these private local files outside Git, for example:

```text
local/
  mrp.json                 # rosbridge and simulator filesystem paths
  mrp_ego_ros.json         # same-build saved Ego ROS profile
  mrp_sensor.json          # exact Sensor JSON loaded in MRP
  mrp_layout_a.json        # same-build saved stationary P scenario
  calibration.json        # independently checked sensor calibration
```

Use the setup instructions in the repository README for the ROS master,
`morai_msgs` definitions and rosbridge. This Python package does not bundle or
silently start a simulator or ROS master.

The collector must see **the simulator's actual scenario and SensorData files**.
For a simulator on another PC, mount a shared directory with correct read/write
permissions and put those mount paths in `local/mrp.json`. A network address
alone does not transfer native sensor files to the Python machine.

## 3. Generate an offline campaign

Copy [`mrp_static.example.json`](../configs/dataset/mrp_static.example.json)
to `local/dataset.json`, then edit your copy:

- Replace `map_name` with the exact saved scenario map name.
- `simulator` must explicitly name `MRP`; case variants such as `mrp` are accepted
  and new output metadata uses `MRP`. Competition `MR` is never an alias. Resume
  still checks original input bytes, so editing even the letter case of an
  already captured manifest does not bypass its checksum contract.
- Point `network_template` and each template `path` at your local files. These
  paths are relative to the **config file**, not the shell working directory.
  For the `local/` layout above, use `"mrp_ego_ros.json"` and
  `"mrp_layout_a.json"`, not the shared example's `../../local/` prefixes.
- Set `scenes_per_template`, the seed and a unique prefix.
- Give each source layout an explicit `train`, `val` or `test` split. The same
  source/layout group is not allowed in different splits.
- Leave `randomization` empty for the first live test.

```bash
morai-rp dataset generate \
  --config local/dataset.json \
  --output work/campaign
```

This command works without MORAI or ROS. It writes the scenarios, Ego network
sidecars and a manifest with hashes. It refuses to replace an existing campaign.

Randomization replaces **existing** JSON fields using JSON pointers. See
[`examples/dataset/randomization.json`](../examples/dataset/randomization.json).
The `paths` list lets one sampled value update both a numeric position field and
its string-valued UI mirror. Do not paste illustrative coordinates into a real
map without checking ground height, asset overlap, field of view and range.
Changing a field successfully is not physical scene qualification.

Variation across known safe anchors, orientations, distances and assets is best
started from several manually checked templates. Weather/time cohorts should
be separate campaigns with their observed simulator setting recorded; seed
randomization alone is not evidence of environmental coverage. `environment` is
recorded as `expected_environment` in the manifest; it is an operator-set
expectation, not an automatic weather/time actuator. The inspected native MRP
scenario schema does not contain a weather/time field, so the generator refuses
invented `/weather` or `/time_hour` JSON pointers rather than pretending they
were applied.

## 4. Capture one scene first, then scale

In the local runtime config, set `paths.scenario_dir` to the current map's MRP
scenario directory and `paths.sensor_data_dir` to its default SensorData root.
Use the runtime profile supplied in the main setup guide, not a hardcoded
competition directory or another user's shell alias.

With MRP in P and ROS/rosbridge connected:

```bash
morai-rp dataset capture \
  --manifest work/campaign/manifest.json \
  --config local/mrp.json \
  --output work/captures
```

The tested default is `capture.load_network: true`, using the generated
same-build full Ego interface list while excluding the Simulator entry.
`capture.settle_s: 4.0` allows scene/reconnection settling; the collector then
waits for fresh expected Ego pose before its post-load Park requests. Vehicle,
pedestrian and mixed-object static scenes completed this sequence in connected
MRP `26.R1.H3`. This is a tested lifecycle, not a claim that four seconds always
suffices on every host. Keep the reviewed ROS network connected before starting.
Earlier immediate-Park and no-network-reload trials failed; disabling reload
is not the recommended workaround. Both options remain explicit for testing
other builds, and changed capture inputs require a new campaign/output.

The collector installs only its own hashed campaign names. An existing
same-named simulator scenario with different content causes a clear error,
not an overwrite. It checks Park before and after load, confirms the expected
Ego pose, requests a save, and matches **one exact new timestamp across sensors**.
Files must stop changing before they are copied and hashed.

By default one warm-up save is retained under `warmup/` but excluded from the
training ledger. The personal build has previously produced empty LiDAR GT on
the first save after a load. Warm-up is not a license to accept empty labels:
non-background captures still require valid native GT and the expected actor
IDs. Unsupported or invisible actors are not silently turned into background.

Output layout:

```text
work/captures/
  campaign.json
  session.json
  ledger.jsonl
  status.json
  shutdown.json
  warmup/<scene_id>/0/<sensor>/<timestamp>_...
  scenes/<scene_id>/
    capture.json
    CAMERA_1/<timestamp>_Intensity.png
    ...
    LIDAR_5/<timestamp>_Intensity.bin
    LIDAR_5/<timestamp>_Instance.txt
    LIDAR_5/<timestamp>_Instance_8Points.txt
```

Resume an interrupted session with the same manifest, roots and class policy:

```bash
morai-rp dataset capture \
  --manifest work/campaign/manifest.json \
  --config local/mrp.json --output work/captures --resume
```

Completed scenes are rehashed and skipped. Changed campaign inputs or modified
raw files fail the resume check. A partially copied or rejected scene stays on
disk for inspection; use a **new output session** to retry it rather than
overwriting its evidence. A `STOP` file in the output requests a stop between
scenes. Ctrl-C also attempts Park and records whether it was confirmed.

Structural success means required files, PNG chunk/pixel integrity and image
dimensions, native geometry, actor/component IDs and finite XYZI were verified.
It does **not** certify road support, animation,
camera visibility, exact sensor exposure timestamps, or final training quality.
Observed collision IDs stop capture, but an absent/stale collision stream is
not proof of a collision-free scene. Review the small live pilot in MRP before
launching a larger collection, especially after adding randomization.

Ego pose and actor-ID checks are not a complete simulator load acknowledgement.
Two layouts can share the same Ego pose and actor IDs but differ in object
positions. The saved `loaded_state`, post-capture state, native files and input
hashes support inspection; the tool does not certify that every requested actor
pose or weather setting was applied. Review newly randomized layouts visually
before accepting them as diverse training data.

## 5. Export without changing native GT

First derive the actual camera/LiDAR calibration from the **same Sensor JSON
loaded in MRP**; do not hand-fill identity matrices:

```bash
morai-rp dataset calibration \
  --sensor-config local/mrp_sensor.json \
  --output local/calibration.json
```

The default uses the four saved camera IDs in ascending order and the only
LiDAR. If the file contains additional sensors, choose explicitly with
`--camera-ids 1,2,3,4 --lidar-id 5`. Native save directories follow these sensor
IDs, not English sensor names. The converter preserves mixed native image
resolutions, uses saved principal points and horizontal-FOV-derived focal
lengths, composes physical extrinsics with the camera optical-axis transform,
and writes matrices in the BEVFusion adapter's format. A stale saved
`focalLengthpixel` field is recorded, not substituted for the FOV geometry.

The reference path supports undistorted pinhole cameras. Nonzero distortion or
another camera model requires an explicit rectification/model adapter; it is
not silently treated as the same optics. The source Sensor JSON hash is stored
without copying network IPs or private filesystem paths into the calibration.
Check the output against a small native capture after a simulator/sensor change.

Saved Sensor JSON pose angles are in **degrees**. Exported native box
`rotation_rpy` and upright 7D box yaw use **radians**; the converter performs
that boundary conversion explicitly. Do not apply a second degree/radian
conversion or the historical competition heading correction.

Intensity scale is deliberately explicit. A preserved MRP 26.R1.H3 snapshot
checked during packaging contained native intensity in **0..255**. Another
sensor/profile may differ; inspect your file rather than deriving the scale
from the simulator name:

```bash
python - <<'PY'
from morai_reliable.dataset.native import validate_xyzi
print(validate_xyzi('work/captures/scenes/SCENE/LIDAR_5/TIMESTAMP_Intensity.bin'))
PY
```

For the observed 0..255 profile:

```bash
morai-rp dataset export \
  --capture-root work/captures --output work/export \
  --calibration local/calibration.json \
  --point-intensity-scale ros255
```

The exported `dataset.json` and `frames.jsonl` refer to immutable native files.
No lossy JPEG conversion or native-file deletion occurs. Each annotation keeps
the raw class, parent UID, component ordinal, full RPY, original native values
and eight corners. A model-facing 7D box is an explicitly derived yaw-aligned
enclosure with **geometric-center** origin in the native LiDAR frame. Native
8Points geometry takes priority over potentially stale summary dimensions;
scenario scale is never multiplied into GT a second time.

Composite assets are not merged into one parent box. If an animal asset is
encoded as native `Obstacle`, record its original meaning explicitly in the
source template's `actor_metadata`, keyed by parent UID, for example:

```json
{"2001": {"asset": "YOUR_MRP_ASSET_NAME", "original_semantic_class": "animal"}}
```

The generic export retains this semantic metadata. A downstream learning
adapter may deliberately map animal to pedestrian, while preserving that
original meaning. Unknown native classes require an explicit class-map file;
they are not silently assigned to an arbitrary training label.

Camera calibration is derived from your saved sensor configuration, not inferred
from the paper figure or camera count. The BEVFusion adapter requires the actual
same-sensor intrinsics/extrinsics and image dimensions. See the BEVFusion reproduction
guide before training; a structural dataset export alone is not a ready-made
pretrained model or a universal nuScenes-format dataset.

## Verified scope and implementation provenance

- CPU tests cover deterministic generation, schema-safe field edits, explicit
  layout splits, Ego-only sidecars, capture/resume/export, hash refusal, missing
  actor labels, Park/collision refusal, timeout preservation, path/symlink escape,
  writer changes, PNG integrity and ambiguous timestamp groups. Same-parent
  components are matched geometrically between native GT files, not by assuming
  that both writers use the same line order.
- The native parser was also checked **read-only** against a preserved MRP
  26.R1.H3 snapshot: three pedestrian components, matching 15/33-column native
  annotations and 19,200 finite float32 XYZI points. Its four PNG camera files
  passed integrity checks at native resolutions 1280×720, 640×480, 640×480 and
  1280×720. Twelve additional native annotation files parsed 33 obstacle, six
  bus and three truck components.
- Calibration conversion matches the original collector's normalized matrices
  within 1.7e-16. On the preserved native snapshot, LiDAR corners transformed to
  the native camera BBox3D optical/pixel rows agreed within 1.8 mm / 0.54 px in
  24 front-camera corners and 1.7 mm / 0.16 px in eight left-camera corners.
  The other two views had no matching annotated actor in that snapshot. The
  exact source hashes, tested scope and limitations are recorded in
  [`mrp_native_contract_verification.json`](../results/mrp_native_contract_verification.json).
- A newly connected MRP `26.R1.H3` static campaign completed vehicle,
  pedestrian and mixed-object scenes (3/3) with the revised load/settle/fresh
  pose/Park lifecycle and full Ego sidecars. See
  [`mrp_connected_verification.json`](../results/mrp_connected_verification.json).
  This is native file/schema and lifecycle evidence, not a claim that every
  GT box, actor placement or later model detection is correct. Review your own
  images/projections before scaling to another map, asset set or MRP version.

The extraction preserves contracts learned in the original collector's
`ros_scenario_autocapture_poc.py`, `run_base5_capture.py`,
`base5_capture_safety.py`, and `base5_native_box_corners.py`: default-name MRP
sensor saves, per-scene sidecars, exact native timestamp grouping, input hashes,
resume evidence and native component geometry. The public module is a smaller
stdlib implementation, not a source-compatible clone of the original campaign.
