# Dataset and trained weight access

Dataset files and trained model weights are not distributed through public download links or Git history. To request access, contact **Sangwoo Joo** at **[fluffyluv.huwa@gmail.com](mailto:fluffyluv.huwa@gmail.com)**.

Please include your name and affiliation, intended use, and the materials you need. For weights, also describe your camera/LiDAR setup and intended software environment. Access, file selection, and any sharing conditions are discussed individually before files are provided. A request does not grant redistribution rights or guarantee access to every asset.

## Dataset scope

The dataset reported in the manuscript contains 30,750 multi-sensor scenes, split into 26,136 training and 4,614 development validation scenes. It combines 30,000 scenes across Sunny/Foggy and 11:00/13:00/15:00 conditions with 750 additional obstacle scenes. Collection saves four camera views, LiDAR, and native ground truth; RGB is stored as quality-90 JPEG.

Training classes are Vehicle, Pedestrian, and Obstacle. Native Animal labels are merged into Pedestrian for training. The published example figures distinguish native ground truth from model predictions.

The scope of any transfer is agreed upon before delivery. MORAI executables, simulator assets, and maps are not bundled, and access to the dataset does not provide a simulator license.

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

## Storage and planned delivery

The current local inventory is about 63.34 GB for the preserved training export
trees. A selected RGB/LiDAR/native-3D-GT/metadata training payload is about
18.08 GB before packaging. These are decimal file-size sums, not measured
compressed downloads. No public data package has yet been constructed or
uploaded. The [distribution proposal](DISTRIBUTION.md) compares delivery
options and explicitly separates available files from planned releases.

## Request example

```text
Subject: Request for MORAI perception dataset or weights

Name and affiliation:
Intended use:
Requested materials:
Camera/LiDAR setup and software environment, if requesting weights:
```
