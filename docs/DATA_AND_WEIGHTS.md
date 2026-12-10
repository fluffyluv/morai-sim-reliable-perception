# Dataset and trained weight access

Dataset files and trained model weights are not distributed through public download links or Git history. To request access, contact **Sangwoo Joo** at **[fluffyluv.huwa@gmail.com](mailto:fluffyluv.huwa@gmail.com)**.

Please include your name and affiliation, intended use, and the materials you need. For weights, also describe your camera/LiDAR setup and intended software environment. Access, file selection, and any sharing conditions are discussed individually before files are provided. A request does not grant redistribution rights or guarantee access to every asset.

## Dataset scope

The dataset reported in the manuscript contains 30,750 multi-sensor scenes, split into 26,136 training and 4,614 development validation scenes. It combines 30,000 scenes across Sunny/Foggy and 11:00/13:00/15:00 conditions with 750 additional obstacle scenes. Collection saves four camera views, LiDAR, and native ground truth; RGB is stored as quality-90 JPEG.

Training classes are Vehicle, Pedestrian, and Obstacle. Native Animal labels are merged into Pedestrian for training. The published example figures distinguish native ground truth from model predictions.

The scope of any transfer is agreed upon before delivery. MORAI executables, simulator assets, and maps are not bundled, and access to the dataset does not provide a simulator license.

The [historical dataset card](REFERENCE_DATASET.md) documents the preserved
splits, already-normalized training points, native GT and private inspection
candidate. It is separate from the native-MRP collection/export format.

## Weight scope

Requests may cover the trained BEVFusion checkpoint used for the reported final configuration and its input/configuration description. The reported model region is ±100 m longitudinally and ±30 m laterally, using 512×1056 images. Evaluation scripts and runtime assumptions matter: the 30 m FP32 development comparison and the full-region AMP data-composition comparison are different protocols.

TensorRT engines depend on the target environment and are not interchangeable checkpoint files. Available files, compatible dependencies, upstream notices, and permissible redistribution are confirmed for the requested materials before transfer.

The measured reference E12 checkpoint is 215,840,895 bytes (205.84 MiB). Its
SHA256 and model source pins are in the
[BEVFusion source lock](../integrations/bevfusion/source-lock.json). A requested
checkpoint can be used with the [offline inference guide](BEVFUSION.md);
compatibility with the user's sensor geometry still requires checking.
The [reference checkpoint card](REFERENCE_MODEL.md) summarizes intended use,
input assumptions, identity and known limitations.

A metadata-cleaned delivery candidate is now prepared as
`E12_reference_weights.pth` (200,074,947 bytes). All 574 state entries are
tensor-identical to that reference, and a `weights_only=True` load passed.
This removes original runtime/training-path metadata; it is not a new training
run. The model card identifies both files. Neither is a public download.

## Storage and planned delivery

The current local inventory is about 63.34 GB for the preserved training export
trees. A selected RGB/LiDAR/native-3D-GT/metadata training payload is about
18.08 GB in the initial file-selection estimate. The subsequently audited
portable candidate is 18.32 GB uncompressed, including JSON infos, and 12.26 GB
in 18 private tar.gz shards. A curated 46-scene candidate is 18.83 MB compressed;
the cleaned-weight bundle is 156.27 MB compressed. No public download or cloud
upload has been made. The [distribution proposal](DISTRIBUTION.md) compares delivery
options and explicitly separates available files from planned releases.

## Request example

```text
Subject: Request for MORAI perception dataset or weights

Name and affiliation:
Intended use:
Requested materials:
Camera/LiDAR setup and software environment, if requesting weights:
```
