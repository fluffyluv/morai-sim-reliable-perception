# Reference checkpoint card

This card describes the **requested historical E12 checkpoint**, not an
automatically downloadable model or a newly trained MRP checkpoint.
See [access conditions](DATA_AND_WEIGHTS.md) and [execution instructions](BEVFUSION.md).

| Field | Reference |
| --- | --- |
| File | `E12_best.pth` |
| Size | 215,840,895 bytes (205.84 MiB) |
| SHA256 | `f3ade1bf17375c061ea6c0284d636cfc647c98b745f4534cb365499e1394dba8` |
| Foundation | Camera–LiDAR BEVFusion / TransFusion in pinned MMDetection3D 1.4.0 |
| Classes | Vehicle, Pedestrian, Obstacle |
| Model size | 49,892,589 parameters in the extracted reference geometry |
| Region | X ±100 m, Y ±30 m; output geometric-center LiDAR 7D boxes |
| Camera input | Four views; native calibration followed by 512×1056 model inputs |
| LiDAR | float32 XYZI; derive unit intensity exactly once |
| Spatial settings | 5 cm LiDAR XY voxels, 20 cm camera BEV, 0.25 m depth bins over 1–100 m |
| Historical data | 26,136 training scenes, 4,614 development validation scenes |
| Historical training | E12 reference; original initialization/optimizer history is not recreated by a fresh random-start command |

## Intended use

Research inspection, offline detection and adaptation on a user's licensed
simulator data. The extracted reference strictly loads the E12 state dict, but
matching weights does not prove matching physical sensor geometry, simulator
assets, input processing or accuracy. The public source can train a new model
without this checkpoint.

Do not use the model as an unqualified safety component. No guarantee is made
for unseen assets, changed camera optics, altered LiDAR patterns, real-world
data or a new MRP build. The historical development AP tables use particular
regions/precision and combined data/input/training changes; they are not a
held-out cross-simulator benchmark. See the [result protocols](../results/README.md).

One preserved MRP input executed successfully but also produced an extra vehicle
proposal near Ego. Calibrated projection and a successful forward pass are not
evidence that all predictions are correct. Render your own frame and review
false positives, missed objects and geometry before integration. Multi-object
tracking, map prediction and a complete live ROS driving stack are not bundled.

## File safety and permissions

PyTorch `.pth` files may contain executable pickle content. Load only a trusted
file, verify its checksum and do not assume that matching a familiar filename
is sufficient. Requested model access does not itself grant unrestricted
redistribution. Confirm the applicable terms before transfer or republication.
TensorRT engines must be built and checked on the target GPU/runtime rather than
treated as interchangeable versions of this checkpoint.
