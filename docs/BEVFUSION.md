# BEVFusion reference: native MRP export to training and offline inference

This optional integration makes the detector side inspectable and runnable
without the original competition repository. The core MRP collector and
validator do not require a GPU, PyTorch, or BEVFusion. Start with
[native capture](DATASET.md), then use this guide if you want to train the
reference detector or inspect its detections on your captured scenes.

The integration provides a source-built environment, four-camera/LiDAR input
conversion, training, center-distance evaluation, and offline detection export.
It is **not** a bundled Autoware stack or a live ROS detector/control bridge.
Connecting model outputs to your online stack is a separate integration task.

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

The retained development image occupies approximately 23.4 GB locally; building
from source also needs temporary layers, compiler outputs and caches. Reserve
at least 50 GB for an isolated build/work environment before adding data and
training checkpoints. This is a planning allowance, not a measured minimum.
Do not attempt the build on a nearly full filesystem. Training memory depends
on batch size, data and hardware; the paper's benchmark is not a training-memory
guarantee. Start with batch size 1 if necessary.

From the repository root:

```bash
docker build --build-arg MAX_JOBS=2 \
  -f integrations/bevfusion/Dockerfile \
  -t morai-reliable-bevfusion:cu128 .
```

The Dockerfile downloads only public dependencies. It does not use a private
team image, fetch model weights, start MORAI or launch training. CUDA architecture
targets can be overridden with `--build-arg TORCH_CUDA_ARCH_LIST=...`; select
targets supported by CUDA 12.8 and your actual GPU. The pinned source-build
recipe is provided, but a complete clean build has not yet been repeated for
this public extraction. See the verification boundary below.

## 2. Supply real sensor calibration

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

## Verification boundary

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
