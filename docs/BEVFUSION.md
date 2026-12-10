# BEVFusion reference: native MRP export, training and inference adapters

This optional integration makes the detector side inspectable and runnable
without the original competition repository. The core MRP collector and
validator do not require a GPU, PyTorch, or BEVFusion. Start with
[native capture](DATASET.md), then use this guide if you want to train the
reference detector or inspect its detections on your captured scenes.

The integration provides a source-built environment, four-camera/LiDAR input
conversion, training, center-distance evaluation, offline detection export,
and a [persistent stdio adapter](#7-persistent-single-frame-stdio-adapter).
It is **not** a bundled Autoware stack or a controller. The optional
[online adapter](ONLINE_INTEGRATION.md) receives ROS1 camera/LiDAR streams and
publishes detection JSON with explicit skew/expiry/epoch policies. Actual
sensor-clock qualification, calibration and conversion into your tracker or
planner remain the application's responsibility.

## What is preserved, and what is new

| Item | Contract |
| --- | --- |
| Foundation | MMDetection3D 1.4.0, exact public source commit and CUDA-arch patch in the lock file |
| Model input | Four native-resolution camera views, single float32 XYZI scan |
| Semantic ROI | X ±100 m, Y ±30 m; internal padding is not an extended evaluation region |
| Spatial/depth settings | 5 cm LiDAR XY voxels, 20 cm camera BEV, 1–100 m depth in 0.25 m bins |
| Images | Resolution-aware crop to 512×1056, RGB normalization; no second JPEG round trip in the model pipeline |
| Classes | Vehicle, Pedestrian, Obstacle; explicit animal subtype maps to Pedestrian for training only |
| Boxes | 7D upright enclosure, no OD velocity supervision; source infos use geometric centers |
| Runtime | Rectangular BEV fixes, separated pooling, deterministic nearest-positive depth raster; eager camera by default |
| Public training | A fresh-run entry point with no automatic pretrained download, private initializer, W&B account, or resume |
| Optional inference | Camera branch scheduling, head SDPA/position cache, target-GPU camera TensorRT export |

The historical E12 state dict loads strictly into this geometry, but a fresh
training run is not claimed to reproduce its original initialization, optimizer
history, exact training bytes, or reported AP. The new MRP capture bridge is also
not a re-release of the historical 30,750-scene campaign. MRP asset availability,
sensor geometry and image conditions can differ from the competition MR build.
An exercised preserved MRP frame produced four proposals for three annotated
pedestrians, including an extra vehicle proposal near Ego. Pipeline execution
and calibration checks therefore must not be read as correct recognition or
validated cross-build accuracy. Inspect your own images and predictions before
using the requested competition checkpoint downstream.

## 1. Requirements and storage

Use Linux with an NVIDIA GPU, compatible driver, Docker and NVIDIA Container
Toolkit. The reference environment uses PyTorch 2.7.1/CUDA 12.8, Python 3.11,
MMCV 2.1.0, MMDetection 3.2.0 and MMDetection3D 1.4.0. Exact Python package
pins and public dependency commits are in
[`requirements.txt`](../integrations/bevfusion/requirements.txt) and
[`source-lock.json`](../integrations/bevfusion/source-lock.json).

The legacy nuScenes SDK imports require Matplotlib <3.6. This recipe pins
Matplotlib 3.5.3 and supplies system FreeType/Qhull headers for its Python 3.11
source build. It intentionally omits optional Open3D GUI, TensorBoard, PLY and
segmentation extras that the exercised four-camera detector path does not use;
this is a focused reference environment, not every MMDetection3D feature.

The newly source-built reference image occupies approximately 18.5 GB locally;
building from source also needs temporary layers, compiler outputs and caches. Reserve
at least 50 GB for an isolated build/work environment before adding data and
training checkpoints. This is a planning allowance, not a measured minimum.
Do not attempt the build on a nearly full filesystem. Training memory depends
on batch size, data and hardware; the paper's benchmark is not a training-memory
guarantee. Start with batch size 1 if necessary.

From the repository root:

```bash
docker build --pull --build-arg MAX_JOBS=2 \
  -f integrations/bevfusion/Dockerfile \
  -t morai-reliable-bevfusion:cu128 .
```

The Dockerfile downloads only public dependencies. It does not use a private
team image, fetch model weights, start MORAI or launch training. CUDA architecture
targets can be overridden with `--build-arg TORCH_CUDA_ARCH_LIST=...`; select
targets supported by CUDA 12.8 and your actual GPU. On an RTX 5060 Ti, the
independently built image was checked with `TORCH_CUDA_ARCH_LIST=12.0+PTX`:

```bash
docker build --pull --no-cache --build-arg MAX_JOBS=2 \
  --build-arg TORCH_CUDA_ARCH_LIST=12.0+PTX \
  -f integrations/bevfusion/Dockerfile \
  -t morai-reliable-bevfusion:cu128 .
```

The project dependency/build layers were rebuilt from public sources; the
pinned public PyTorch base layers were already cached. Build time was about
13 minutes on that workstation, not a hardware-independent estimate. CUDA
rotated NMS, one synthetic training step with validation/checkpoint save, and
strict reference-checkpoint inference were exercised without mounting the
competition source or retained compiled operations. Other architecture targets,
a second physical machine, multi-epoch convergence and TensorRT remain separate
qualification tasks. See [the new build record](../results/release_qualification.json).

## 2. Supply real sensor calibration

If you received the approved **historical training-ready bundle**, use its
relative JSON infos and unit-intensity points directly; skip native capture
conversion below. See [its dataset card](REFERENCE_DATASET.md). Do not divide
those points by 255 or recompress the JPEGs again.

Export your currently connected MRP sensor setup to a private JSON file, then
derive the calibration from that same setup:

```bash
morai-rp dataset calibration \
  --sensor-config local/mrp_sensor.json \
  --output local/calibration.json
```

This uses the saved physical sensor poses, image sizes and horizontal FOV;
it does not copy a calibration from the historical competition installation.
The sensor conversion was checked against one preserved MRP native capture,
but you still need to check your own profile and projections. If your build's
sensor schema is unsupported, supply checked matrices explicitly using
[`calibration.template.json`](../integrations/bevfusion/calibration.template.json).
Its nulls are deliberate; the template is not runnable calibration.

For each of the four native `CAMERA_n` keys supply:

- Native image `width` and `height`, before resize/crop.
- `cam2img`: a 3×3 pinhole intrinsic matrix.
- `lidar2cam`: a 4×4 rigid transform taking LiDAR points into optical camera
  coordinates, where positive camera Z points forward and image X/Y point
  right/down.

LiDAR is X forward, Y left, Z up; yaw is in radians about positive Z. Specify
the four view keys in `camera_order`. Do not copy a competition yaw correction
or another map's world pose into these sensor extrinsics. Check projected native
points/corners against all four RGB views before treating labels as training
ready. Orthogonality checks alone cannot prove physical calibration.

## 3. Convert a reviewed native export

With the core package installed, export the collected campaign:

```bash
morai-rp dataset export \
  --capture-root work/captured \
  --output work/export \
  --calibration local/calibration.json \
  --point-intensity-scale ros255
```

`ros255` is correct for the inspected MRP 26.R1.H3 native snapshot, not a
universal claim about every MORAI build. Inspect your own native point range;
use `unit` if it is already normalized. The explicit flag prevents accidental
double division by 255.

Install the lightweight export dependencies in your project virtual environment
if needed (`python -m pip install -e '.[export]'`), then:

```bash
python integrations/bevfusion/prepare_dataset.py \
  --export work/export/dataset.json \
  --output work/bevfusion_data
```

This reads the raw capture tree, verifies input receipts and group/split
separation, writes native-resolution Q90 JPEG copies, normalizes derived XYZI
once, and produces `infos/train.json`, `infos/val.json`, `infos/test.json`.
The entire derived directory is relocatable. Native PNG, original point files,
parent/component identities and full-RPY GT remain unchanged in the capture
tree. JSON is used rather than loading untrusted pickle files.

No extra independent test split is invented. Empty test infos stay empty; the
example evaluation deliberately uses the `val` infos and must not be described
as a held-out test. Structural QA does not establish ground contact, visibility,
sensor coverage, asset animation or absence of train/validation semantic overlap.
Review these before training. Conversion may temporarily require both raw PNG
and derived JPEG/point copies, so include that duplication in your storage plan.

A one-scene input check is useful, but actual training needs nonempty `train`
and `val` splits from different layout groups. If your first scene is assigned
to `train`, you can inspect its offline detections using `--split train`; this
does not turn a training scene into validation evidence.

## 4. Check input, train, evaluate

Use absolute host paths for Docker mounts. Commands below assume your shell is
at the repository root, and store outputs in the explicit writable work folder.

```bash
mkdir -p work/model
docker run --rm --gpus all \
  -v "$PWD/work/bevfusion_data:/data:ro" \
  -v "$PWD/work/model:/work" \
  morai-reliable-bevfusion:cu128 \
  python run.py check --data-root /data --workers 0
```

For a fresh training run:

```bash
docker run --rm --gpus all --shm-size=4g \
  -v "$PWD/work/bevfusion_data:/data:ro" \
  -v "$PWD/work/model:/work" \
  morai-reliable-bevfusion:cu128 \
  python run.py train --data-root /data \
    --work-dir /work/fresh_run_01 --batch-size 1 --workers 2 --epochs 12
```

The work directory must be new. This entry point starts from random weights;
it is useful for proving a training pipeline or experimenting on your own data,
not a promise of E12-level performance. It does not silently resume a previous
run or partially load an incompatible head. Contact the author about the
reference checkpoint and historical initialization if you need that comparison.

Put a trusted requested checkpoint in `local/weights/E12_best.pth`, or use your
own full compatible checkpoint. PyTorch checkpoint loading executes pickle
content; do not load arbitrary files from strangers. The reference E12 file is
215,840,895 bytes (205.84 MiB), SHA256 recorded in the source lock. No weight is
downloaded by these commands.

The [metadata-cleaned delivery candidate](REFERENCE_MODEL.md#prepared-transfer-candidate)
uses `E12_reference_weights.pth` with identical tensors. Substitute that filename
explicitly in the examples, or mount the approved file at the example's
container path. Do not assume that a familiar filename establishes identity.

```bash
docker run --rm --gpus all \
  -v "$PWD/work/bevfusion_data:/data:ro" \
  -v "$PWD/local/weights:/weights:ro" \
  -v "$PWD/work/model:/work" \
  morai-reliable-bevfusion:cu128 \
  python run.py evaluate --data-root /data \
    --checkpoint /weights/E12_best.pth --workers 0

docker run --rm --gpus all \
  -v "$PWD/work/bevfusion_data:/data:ro" \
  -v "$PWD/local/weights:/weights:ro" \
  -v "$PWD/work/model:/work" \
  morai-reliable-bevfusion:cu128 \
  python run.py infer --data-root /data \
    --checkpoint /weights/E12_best.pth --workers 0 --amp \
    --output /work/detections.jsonl
```

Evaluation is FP32 unless `--amp` is selected. The metric reports the configured
full semantic ROI, not automatically the paper's common 30 m-radius protocol.
Do not directly compare these values with a table using another region or
precision. Inference exports geometric-center LiDAR boxes, class IDs and scores,
with V/P/O thresholds 0.40/0.10/0.10 and class-aware rotated NMS IoU 0.50.
Evaluation does not apply those qualitative display thresholds/NMS.

The reference dataset adapter preserves the annotation's string or integer ID
as `source_sample_idx`, separately from MMEngine's numeric dataset position.
Inference JSON uses the original ID so results can be joined to the correct
camera/GT record. If an older image emitted `0`, `1`, ... for string IDs, rebuild
the current image and rerun inference; do not guess a frame mapping to hide the
renderer mismatch. The retained plugin implementation and model tensors are
unchanged by this reference-only metadata adapter.

## 5. Inspect your own RGB, points and detections

The lightweight renderer needs only NumPy and Pillow, not PyTorch, CUDA or a
running simulator. Use the same derived directory and JSONL written above:

```bash
python integrations/bevfusion/render.py \
  --data-root work/bevfusion_data \
  --detections work/model/detections.jsonl \
  --split val --frame-index 0 --show-gt \
  --output work/model/view_000.png
```

It writes a new PNG with four real camera inputs and an equal-scale LiDAR BEV.
Blue boxes are predictions; optional orange boxes are the derived upright GT
enclosures, not a second detector. Native image aspect ratios are preserved.
Use `--bev-range -5 40 -15 15` to inspect a near-field region in metres; the
default is the full X ±100 m, Y ±30 m reference range. Existing output images
are not overwritten. For a training scene, select `--split train` consistently
in both inference and rendering.

This is qualitative inspection, not AP or visibility evidence. Projection uses
the supplied calibration and skips a camera box if any corner crosses the
optical near plane; it does not test occlusion. Missing camera overlays therefore
do not imply missing model outputs. Boxes outside the selected BEV region are
omitted from that panel. Inspect source images, calibration and native GT when
a projection looks wrong; do not infer label quality from wireframes alone.

## 6. Optional acceleration

First establish unaccelerated predictions on your own data and GPU. Add
`--parallel-camera --head-sdpa --head-cache` to `infer` or `evaluate` only after
checking detection differences. SDPA can change floating-point output, and the
head wrapper checks its pinned source before installation. A mismatch asks for
requalification rather than silently rewriting another head implementation.

For camera-only TensorRT, build the optional derivative environment and export
on the actual target GPU:

```bash
docker build -f integrations/bevfusion/Dockerfile.tensorrt \
  -t morai-reliable-bevfusion:trt .
docker run --rm --gpus all \
  -v "$PWD/local/weights:/weights:ro" \
  -v "$PWD/work/model:/work" \
  morai-reliable-bevfusion:trt \
  python export_camera.py --config configs/morai_reference.py \
    --checkpoint /weights/E12_best.pth --output-dir /work/camera_gpu_01 \
    --build-engine
```

The export creates a new output directory and checks source/weight identity.
Pass the resulting engine and metadata to `run.py` with
`--camera-engine`, `--camera-metadata`, `--parallel-camera` and `--amp`.
Engines are GPU/runtime-specific; no prebuilt engine is distributed. This path
is optional and is not needed to train or use the eager reference. The public
extraction has not yet rerun camera-engine export or reproduced the 99.9 ms
historical benchmark, which used separately qualified runtime settings.

## 7. Persistent single-frame stdio adapter

[`serve.py`](../integrations/bevfusion/serve.py) loads the reference model once
and accepts a sequence of single-frame requests. A sensor bridge can write one
JSON line to stdin and read one response from stdout. This is a model-adapter
building block, not a sensor receiver, ROS node, tracker, or driving controller.
It uses the same dataset parser, `test_pipeline`, state-dict loader, thresholding
and NMS as `run.py`; it does not define a second calibration/image pipeline.

Each request names four native-resolution RGB JPEG files and one little-endian
float32 XYZI file under an allowed `--data-root`. Set the intensity scale on
**every request**: `unit` for `[0,1]`, or `ros255` for `[0,255]`. The adapter
validates it and normalizes a private temporary copy once. It does not rewrite
the input bundle or recompress JPEGs. The four camera keys and decoded sizes
must match the loaded same-sensor calibration; request paths cannot be absolute,
traverse `..`, or follow file/parent symlinks.

Use the [request example](../examples/perception/request.example.json) as a
shape, not a ready-made live observation. Supply the actual relative paths,
sample/request IDs, LiDAR `frame_id`, calibration file SHA256, and declared
`execution_mode` (`offline`, `replay`, or `live`). `calibration_sha256` identifies
the exact calibration file bytes loaded at startup, not merely a filename.
The startup `ready` record on stderr reports that hash.

For a frame converted by `prepare_dataset.py`, find its row in
`work/bevfusion_data/infos/{train,val,test}.json`. Copy its `images[CAMERA_n].img_path`
values into `cameras`, its `lidar_points.lidar_path` into `lidar.path`, and its
`sample_idx` as a string into `sample_id`. Those paths are relative to the
derived data root mounted at `/data`. Converted `points.bin` already has unit
intensity, so select `point_intensity_scale: unit`, not `ros255` again. Compute
the calibration identity with `sha256sum local/calibration.json`. The infos row
does not supply trustworthy acquisition time; provide retained capture metadata
separately. Synthetic stamps are only appropriate for an explicitly labelled
offline protocol smoke test, never a latency measurement or live observation.

Acquisition time and clock provenance are mandatory. The caller must assemble
a synchronized, immutable bundle and identify its method in
`synchronization: {"policy": "caller_verified_bundle", "source": "..."}`.
This declaration records responsibility; it does **not** verify physical sensor
synchronization. Do not infer exposure time from a filename or replace it with
the adapter's current clock. The example's timestamp is explicitly synthetic.

For a replay smoke test after reviewing `work/request.json`, keep the model
alive for all requests in the input stream:

```bash
set -o pipefail
python -c 'import json; print(json.dumps(json.load(open("work/request.json"))))' | \
docker run --rm -i --entrypoint python --gpus all \
  -v "$PWD/work/bevfusion_data:/data:ro" \
  -v "$PWD/local/calibration.json:/calibration.json:ro" \
  -v "$PWD/local/weights:/weights:ro" \
  -v "$PWD/work/model:/work" \
  morai-reliable-bevfusion:cu128 \
  serve.py --data-root /data --calibration /calibration.json \
    --frame-id lidar --checkpoint /weights/E12_best.pth --amp \
  > work/model/adapter_responses.jsonl
```

`--entrypoint python` bypasses the inherited NVIDIA image startup banner, which
would otherwise pollute stdout before the adapter starts. For an interactive
bridge, start the same container with `-i` (not `-t`), keep
its stdin open, send one request, await its response, and then submit the next
fresh frame. Do not launch a new container/model for each frame. The adapter
processes sequentially without an application-level queue or retry/replay of
previous detections; the OS pipe can still buffer writes if a caller floods it.
The bridge owns backpressure, stale-frame rejection and shutdown policy.

The stderr `ready` event means the model and input pipeline were constructed,
not that every CUDA kernel is warm. A cold first request can trigger JIT
compilation and take minutes; one retained-image check took about 90 s for
startup plus its two-request run. This is not an inference-latency benchmark.
Run a qualified offline probe bundle first, wait for its successful response,
and only then mark the surrounding bridge ready. Adjust the external stack's
probe and command timeouts for cold compilation rather than using short default
timeouts or publishing the probe as a live observation.

Responses are one-line objects with `schema_version`, `request_id`, `status`,
and either `packet` or `error`. A successful `packet` follows the
[v1 perception interface](PERCEPTION_INTERFACE.md). Acquisition time is kept
unchanged; receipt and processing start/finish use a separately named adapter
monotonic clock. These processing stamps include input validation/snapshot
preparation and must not be treated as model-only latency or subtracted from
an unrelated acquisition clock. Python/native model logs go to stderr rather
than the response stream. EOF exits cleanly. Input validation errors return an
error response; inference failures return an error and terminate the process,
without returning an old frame's detections.

Resource limits are explicit and adjustable: `--max-points 2000000`,
`--max-image-bytes 16777216` per JPEG, and `--max-line-bytes 65536` for the
request line. Native calibration is additionally limited to 16 million pixels
per view. These bounds contain file/memory work, not detection-quality or
driving-safety thresholds. Use a read-only data mount and unique bundle paths;
do not modify files until the response arrives. A local sensor bridge is the
intended caller; this stdio process is not an authenticated remote service.

CPU tests exercise real tiny JPEG/XYZI snapshots with a mock pipeline/model,
including repeated requests, intensity policy, time preservation, containment,
malformed/oversized inputs, output separation and failure behavior. This does
not establish inference speed, sensor-bridge timing, online tracking or a
perception-driven closed-loop result.

A retained-image GPU check also returned two valid responses in one model
process for newly captured MRP inputs. The public locked upstream Python and
public integration sources were mounted read-only. Two existing compiled
upstream operation binaries were reused; the 14 corresponding Python/C++/CUDA
source files matched the public checkout. Acquisition stamps were explicitly
synthetic **offline protocol-smoke metadata**, not recovered capture times or
latency evidence. This is not a clean Docker build, a live sensor bridge, an
accuracy test, or a driving result. Refer to [tested scope](TESTING.md) for the
verification record and remaining boundaries.

## Verification boundary

The paragraphs below describe the earlier retained-environment extraction
checks. The subsequent [independent-image record](../results/release_qualification.json)
adds a public-source build, fresh native captures and persistent requests.
It also records default live-expiry failures and non-bitwise offline/stdio
differences; neither record establishes driving safety or reproduced AP.

The public extraction was checked with eleven CPU tests, pinned-source fetch and
patch hashes, real MMDetection3D config resolution, CPU construction of the
49,892,589-parameter model, a strict E12 state-dict load with all keys matching,
optional head-wrapper installation, and train/validation data-pipeline batches
from a synthetic native-export fixture. Those checks reused an existing local
CUDA environment; they are not a fresh Docker-build certificate or an AP result.
One offline GPU inference/evaluation and a fresh training step also completed:
the synthetic training fixture contained four RGB views, 8,192 points and one
target. All 390 saved Adam parameter states advanced to step 1, checkpoint saving
and validation completed, and the process exited normally. Eager and optional
parallel-camera/head inference both wrote 7D detections. These are execution
checks, not meaningful AP, latency, memory-capacity or driving-safety evidence.
A previously preserved MRP native frame also passed calibration, conversion,
GPU inference and the four-view/BEV renderer. Those private RGB inputs remain
outside this repository; no newly connected MRP capture or live drive is implied.
Details and remaining unverified paths are in
[`VERIFICATION.json`](../integrations/bevfusion/VERIFICATION.json).

The same converter and GPU entry point also processed one **preserved real MRP
26.R1.H3 native capture**: four camera images, 19,200 XYZI points and three native
GT components. Its matching saved Sensor JSON supplied calibration; raw source
hashes were unchanged. The pipeline produced 7D detections without using the
original competition repository at runtime. This was offline replay of an old
capture, not a newly connected MRP session or a claim that every detection was
correct.

Run the lightweight checks without a GPU:

```bash
python -m unittest discover -s tests -p 'test_bevfusion*.py' -v
```

See [source provenance and notices](../integrations/bevfusion/THIRD_PARTY_NOTICES.md)
and the [data/weight access policy](DATA_AND_WEIGHTS.md) before redistribution.
