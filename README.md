# MORAI Sim Reliable Perception

**Simulation data capture, a BEVFusion reference model, and closed-loop validation tools.**

[Getting started](docs/QUICKSTART.md) | [Dataset capture](docs/DATASET.md) | [BEVFusion](docs/BEVFUSION.md) | [Validator](docs/VALIDATION.md) | [Tested scope](docs/TESTING.md)

Companion materials for **Reliable Camera–LiDAR Perception via Simulation-Based Data Generation and Closed-Loop Validation**.

**Sangwoo Joo**, Department of Software and Computer Engineering, Ajou University

Manuscript submitted to KRoC 2027. This repository does not claim acceptance or publication.

## What you can run

- Generate scenario variants from your own MRP-saved layouts, collect native camera/LiDAR/GT snapshots, check their integrity, and resume interrupted campaigns without overwriting accepted frames.
- Export native captures, derive BEVFusion training inputs with explicit sensor calibration, train or evaluate the included reference configuration, and run offline inference.
- Run configurable validation campaigns against your own driving stack, with scenario loading, departure/goal/stop/collision criteria, owned-process cleanup, and JSON/CSV evidence.

The public tools target **MRP, the personal simulator build** (reference: `26.R1.H3`). The paper's experiments used competition **MR** (`25.S4.MolitCamp03`). The MRP tool extraction is not a claim that those paper experiments were repeated in MRP. In particular, MRP uses raw Ego heading with **0° correction**, not the historical MR −1.347° correction.

You need your own MORAI license and installed simulator. Simulator executables, vendor maps, asset catalogs, the full Autoware stack, datasets and weights are not bundled. The dataset collector can run without a planner; live closed-loop validation requires your own stack commands. Start with a user-reviewed layout and a one-scene capture before a large campaign.

This is an alpha source release. Code-license selection is pending; see
[the attribution and permission boundaries](THIRD_PARTY_NOTICES.md).
Dataset/model access remains separately approved by the author.
The implementation is currently on the `framework/mrp-public-release` preview
branch while the release review is open; clone that branch for the commands below.

## Quick start without a simulator

```bash
git clone --branch framework/mrp-public-release https://github.com/fluffyluv/morai-sim-reliable-perception.git
cd morai-sim-reliable-perception
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test,export]'
python -m pytest -q
morai-rp validate --config configs/validation/replay.json --output work/replay
```

The replay contains **synthetic test traces**, including intentional collision and standstill failures. It writes `work/replay/summary.csv` and per-case evidence; exit code 1 is expected for this mixed campaign. It is a software smoke test, not a driving-success benchmark. Use a new output directory for another run.

For live MRP, install `.[simulator]`, start a matching ROS1 rosbridge server, and follow [the simulator setup](docs/QUICKSTART.md#connect-mrp). A transport-only Docker recipe is provided, so the framework itself does not require installing ROS in its Python environment. Python 3.8+ is supported for the core; the BEVFusion integration uses its own pinned GPU environment.

The release is **alpha**. Offline software, ROS transport with a synthetic simulator peer, and GPU model smoke tests are tracked separately from licensed MRP connected tests in [the verification record](docs/TESTING.md). Check that record before treating a path as validated.

## Development workflow

## MRP implementation preview

The [MRP framework preview](https://github.com/fluffyluv/morai-sim-reliable-perception/tree/framework/mrp-public-release)
adds native data capture/export, Sensor JSON calibration, an optional BEVFusion
training/inference reference and own-stack validation tools.
[Start with the setup guide](https://github.com/fluffyluv/morai-sim-reliable-perception/blob/framework/mrp-public-release/docs/QUICKSTART.md)
or inspect [verification boundaries](https://github.com/fluffyluv/morai-sim-reliable-perception/blob/framework/mrp-public-release/docs/TESTING.md).

This is an alpha preview, not a validated turnkey competition stack. General
code-license selection is pending, and data/weights remain request-based.
The implementation targets personal **MRP**; the historical **MR** results below
have not been re-established in a fresh MRP session.

An object can be detected yet still disturb planning through intermittent misses, identity changes, or spurious motion. We address training coverage and temporal consistency together. Broad coverage of anticipated competition objects and viewing conditions requires many diverse scenes, so we automated MORAI scenario loading, multi-sensor capture, and collection checks. Tracking and prediction policies address residual output instability, while closed-loop failure inspection guides further data and module revisions.

![Data collection, training, and closed-loop failure inspection](docs/figures/workflow.png)

The development mAP values in the figure combine data, input, and training changes. Reliability here concerns tested coverage and temporal consistency, not guaranteed recognition of arbitrary unseen objects.

## Dataset construction and detection

The collection contains **30,750 scenes**, each with four camera views, LiDAR, and native ground truth. Six Sunny/Foggy and 11:00/13:00/15:00 combinations contribute 30,000 scenes; another 750 scenes supplement obstacle layouts. Assets, mixed-object arrangements, distance, and orientation vary, and collection can resume after interruption without repeating accepted scenes.

![Mixed-object examples with projected native 3D ground-truth boxes](docs/figures/dataset_examples.png)

These boxes are native simulator ground truth projected into the cameras, **not detector output**. V/P/O/A denote vehicle/person/obstacle/animal; Animal labels are merged into Pedestrian for training.

For earlier planning at highway speeds, the model region was expanded to ±100 m longitudinally while retaining ±30 m laterally. The final input uses 512×1056 images. Separated CUDA pooling, parallel camera/LiDAR branches, camera TensorRT FP16, and head optimization reduce processing cost.

## Experimental results

| Comparison | Result | Evaluation scope |
| --- | --- | --- |
| Combined development changes | mAP 76.62 → 96.39% | Same 4,614-scene development validation set, FP32, XY radius <30 m; data, input, and training changed together |
| Revised collection composition | mAP 83.47 → 87.63% | Same old 745-scene validation set; two 5,000-scene Sunny 13:00 training datasets with matched model settings |
| Revised collection composition | mAP 89.93 → 91.00% | Same new 750-scene validation set; the same two trained models, AMP over the full model region |
| Fixed-model processing | 140.4 → 99.9 ms mean | RTX 5060 Ti 16 GB; 96 unique inputs and 384 measurements per setting |
| Pedestrian ID replacement candidates | 4 → 0 and 1 → 0 | Same/opposite-direction recorded-input cases; proximity-based diagnostics, not standard MOT scores |
| Vehicle correspondence recall | 80.26 → 85.86% | Separate 14-scene replay, 2 m matching; precision changes from 98.14 to 96.88% |

Detection uses center-distance AP averaged over 0.5, 1, 2, and 4 m gates. Processing time runs from in-memory JPEG preprocessing through CPU box return, excluding ROS, networking, tracking, planning, and control. The matched data comparison uses a single seed on the same map and is not an isolated dataset-size ablation.

[CSV tables and evaluation protocols](results/README.md) give the denominators, settings, and limitations behind these comparisons.

## Perception output examples

![Camera views and recorded highway RViz detections, tracks, and predictions](docs/figures/perception_example.png)

The camera views are raw images. In RViz, green boxes are detections, blue represents tracking/prediction, light green marks route lanelets, bright green is the ego trajectory, and magenta is reference GT. This is a qualitative recorded example, not a measurement of temporal alignment.

[Watch the short highway preview](media/highway_preview.gif) or [view the larger still](media/highway_poster.jpg). The animation is an excerpt from an October 26 MR development recording, with the original camera and BEV panes cropped and rearranged. It illustrates perception outputs in a running stack, not a new MRP test or a controlled before/after driving experiment. [Recording details](media/README.md).

## Closed-loop failure inspection

The validator automates scenario loading, route preparation, controller start/stop, and result recording. Teammates used available PCs to repeat runs and shared CSV summaries, logs, bags, and videos for review. An October 31 archive snapshot contains **75 deduplicated playable run videos**, including **68 failure-labelled recordings**. These selected records mix GT-object and BEVFusion inputs; they are not an overall failure rate or a count of perception-caused failures.

The inspected cases include stationary objects with apparent motion, identity fragmentation after re-detection, and implausible vehicle predictions. Conservative UUID continuity reconnects selected stationary reappearances without merging simultaneous boxes. Lane-map prediction constrains matched vehicle paths; it does not infer unobserved branch intent.

## Dataset and weight access

The dataset and trained weights are **not public downloads**. To request access, email **[fluffyluv.huwa@gmail.com](mailto:fluffyluv.huwa@gmail.com)** with your affiliation, intended use, and the materials you need. Access and applicable sharing conditions are discussed individually before files are provided. See [dataset and weight access](docs/DATA_AND_WEIGHTS.md).

The source distribution contains the independent collection/validation core and the BEVFusion reference integration. It is not the full competition driving stack. See [release boundaries](docs/RELEASE_SCOPE.md) and the [data/model distribution plan](docs/DISTRIBUTION.md).

## Inspect the results

The compact tables can be checked without ROS, CUDA, or MORAI:

```bash
python3 tools/check_results.py
```

The optional media script requires FFmpeg and a separately supplied source recording. It does not start the simulator or a driving process. See [the media guide](media/README.md).

## Foundations and support

The work builds on BEVFusion, BEVPoolv2, an existing EKF tracker, Lanelet2, and an Autoware Universe planning stack adapted to ROS1. The submitted work focuses on data construction, perception adaptation and optimization, output policies, and failure-validation tooling; it does not introduce a new detector architecture or tracking filter.

Competition fees, including MORAI simulator costs, were supported by Ajou University Future Vehicle Project Group (아주대학교 미래자동차사업단). The integrated team system completed the competition course, placed 7th among 34 teams, and received the Technical Innovation Award (신기술 부문 특별상). These are team competition outcomes, separate from the component-level comparisons above.

This is an independent research project, not an official MORAI repository. [Release boundaries](docs/RELEASE_SCOPE.md) distinguish the local media review, implementation release, and on-request data access.
