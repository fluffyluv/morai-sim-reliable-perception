# MORAI Sim Reliable Perception

**A framework for simulation data capture, BEVFusion development, and closed-loop validation with your own driving stack.**

[Getting started](docs/QUICKSTART.md) | [Dataset capture](docs/DATASET.md) | [BEVFusion](docs/BEVFUSION.md) | [Online sensors](docs/ONLINE_INTEGRATION.md) | [Your stack](docs/STACK_INTERFACE.md) | [Data/model access](docs/DATA_AND_WEIGHTS.md) | [Tested scope](docs/TESTING.md) | [Foundations and references](docs/FOUNDATIONS.md)

Companion materials for **Reliable Camera–LiDAR Perception via Simulation-Based Data Generation and Closed-Loop Validation**.

**Sangwoo Joo**, Department of Software and Computer Engineering, Ajou University

Manuscript submitted to KRoC 2027. This repository does not claim acceptance or publication.

## What you can run

- Generate scenario variants from your own MRP-saved layouts, collect native camera/LiDAR/GT snapshots, check their integrity, and resume interrupted campaigns without overwriting accepted frames.
- Export native captures, derive BEVFusion training inputs with explicit sensor calibration, train or evaluate the included reference configuration, and run offline inference.
- Subscribe to four JPEG camera streams and a PointCloud2 LiDAR stream, form bounded-skew latest-only bundles, run a persistent model worker, and publish non-latched detection/status JSON topics. This adapter never commands the vehicle.
- Run configurable validation campaigns against your own driving stack, with scenario loading, departure/goal/stop/collision criteria, owned-process cleanup, and JSON/CSV evidence.

The paper's experiments used competition **MR `25.S4.MolitCamp03`**. The public capture/validation core has been ported to personal **MRP `26.R1.H3`**, with matching message definitions and native-file handling. Newly connected three-scene capture, native geometry/export, offline GPU inference and parked live sensor/model/topic transport have been checked; the [port and verification record](docs/MRP_PORT.md) separates these from unverified live driving and from the historical paper results. MRP uses raw Ego heading with **0° correction**, not the historical MR −1.347° correction.

This is an integration framework, **not a turnkey autonomous-driving stack**.
You need your own MORAI license and installed simulator. Simulator executables, vendor maps, asset catalogs, the full Autoware stack, datasets and weights are not bundled. The dataset collector can run without a planner; live closed-loop validation requires your own stack commands. Start with a user-reviewed layout and a one-scene capture before a large campaign.

This is an alpha source release under [Apache-2.0](LICENSE), with upstream
licenses and attribution retained. See [the permission boundaries](THIRD_PARTY_NOTICES.md).
Datasets, weights, captures, figures and videos are not automatically covered
by the code license; dataset/model access remains separately approved by the author.

## Quick start without a simulator

```bash
git clone https://github.com/fluffyluv/morai-sim-reliable-perception.git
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

## Bring your own planning and control

The framework owns scenario/capture orchestration, evaluation rules and evidence.
Your stack owns localization, tracking/prediction, planning and control. Use
the included ROS1 sensor/detector adapter or connect your own live transport.
Connect it through explicit start, readiness/route, controller and stop commands;
you do not need to fork the evaluator or adopt the historical competition stack.
The included BEVFusion integration is a detector reference, not a complete
tracking/planning pipeline. [The integration guide](docs/STACK_INTERFACE.md)
explains that boundary and the first low-speed test.

A separate [3D detection payload contract](docs/PERCEPTION_INTERFACE.md) makes
class names, geometric-center boxes, frames and timestamp provenance explicit
for adapters. The included [model-once stdio adapter](docs/BEVFUSION.md#7-persistent-single-frame-stdio-adapter)
accepts explicit four-camera/LiDAR bundles and returns those packets without
reloading the model per frame. The [online runner](docs/ONLINE_INTEGRATION.md)
adds bounded source-header skew, receipt-age expiry, connection-epoch checks
and JSON publication. It does not infer a physical acquisition clock, convert
planner messages or invent velocities/track IDs. Ego-footprint filtering is
explicit and disabled until the user's actual geometry is reviewed.

```mermaid
flowchart LR
    S["MORAI MRP<br/>your licensed installation"] --> D["Capture and export<br/>included"]
    D --> M["BEVFusion train / infer<br/>included"]
    S --> B["ROS1 sensor adapter<br/>included; calibration required"]
    B --> M
    S --> L["Localization<br/>user supplied"]
    L --> T
    M --> T["Tracking / prediction,<br/>planning and control<br/>user supplied"]
    T --> S
    V["Validator<br/>included"] -. "scenario / lifecycle" .-> S
    V -. "launch / readiness / stop" .-> T
    V --> E["JSON, CSV and logs<br/>included"]
```

The live arrows show integration boundaries, not a tested autonomous loop.
Native capture, offline inference, live sensor/model transport and the MRP
telemetry probe have separate evidence. Detector-to-tracker/planner conversion
still requires your adapter and a supervised driving test.

Integration details vary between simulator builds and robotics workspaces. Use
the [troubleshooting and AI-agent handoff guide](docs/INTEGRATION_HELP.md) to
isolate a problem, adapt your own wrapper or open a reproducible issue. There is
no assumption that an AI agent can diagnose an undocumented setup without logs,
and no need to publish credentials, licensed assets or a whole bag to ask for help.

The [independent-image qualification record](results/release_qualification.json)
covers a public-source GPU build and its execution checks. It does not establish
the paper's AP, driving success, or compatibility with a second physical machine.
Remaining reference work is tracked openly: [user-stack and sensor qualification](https://github.com/fluffyluv/morai-sim-reliable-perception/issues/3)
and [independent-machine GPU qualification](https://github.com/fluffyluv/morai-sim-reliable-perception/issues/4).
The [host-decoder follow-up](results/live_decoder_followup.json) includes
361 CPU tests and an actual parked validator load/verdict/Park check. Input
conversion improved in that loaded, co-located MRP/inference session; the
reported 0.5 s expirations are host/setup observations, not a universal
framework limit. The [current output policy](docs/ONLINE_INTEGRATION.md#output-age-warning-versus-hard-expiry)
warns above 0.5 s and drops only results above 1.0 s in the public example;
both are editable, and existing private configs are not silently rewritten.
See [testing scope](docs/TESTING.md) for the measured boundaries.

## Development workflow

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

Detection uses [nuScenes-style center-distance AP](docs/FOUNDATIONS.md#detection-metric), averaged over 0.5, 1, 2, and 4 m gates and adapted to the three MORAI classes in the ego/LiDAR frame. These are MORAI development results, not official nuScenes benchmark scores. Processing time runs from in-memory JPEG preprocessing through CPU box return, excluding ROS, networking, tracking, planning, and control. The matched data comparison uses a single seed on the same map and is not an isolated dataset-size ablation.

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

The [historical dataset card](docs/REFERENCE_DATASET.md) documents preserved
splits, classes and already-normalized training points. Private full/sample/model
candidates have been packaged for review, not uploaded as public assets.
[`verify_delivery.py`](tools/verify_delivery.py) checks an approved delivery's
shards and member bytes without extracting or executing anything.
The [delivery qualification](results/private_delivery_verification.json)
records 381 CPU tests, the complete selected-input audit and restored-input
GPU checks. It also documents a source-ID/renderer mismatch found and fixed
while exercising actual historical data; it is not a new AP or driving result.

## Inspect the results

The compact tables can be checked without ROS, CUDA, or MORAI:

```bash
python3 tools/check_results.py
```

The optional media script requires FFmpeg and a separately supplied source recording. It does not start the simulator or a driving process. See [the media guide](media/README.md).

## Foundations and support

The historical tracking integration adapts **Jaeyoung Jo's
[ekf-multi-object-tracking](https://github.com/jaeyoungjo99/ekf-multi-object-tracking)**
(MIT, copyright 2025 Jaeyoung Jo). A
[public team-fork reference snapshot](https://github.com/AjouNice-AD/ekf-multi-object-tracking/tree/02ae6e1e67381266be5262ed0659bc7bdfdac966)
is available separately. This companion does **not** vendor, install or port
that tracker or the historical Map-CV nodes; the runtime boundary is still
your supplied tracking/prediction stack. A single reference snapshot is not
a reproduction bundle for every historical comparison.

The work also builds on BEVFusion, BEVPoolv2, MMDetection3D's TransFusion-derived
head, Lanelet2 and an Autoware Universe planning stack adapted to ROS1.
The contribution concerns data construction, perception adaptation and
optimization, association/lifecycle and output policies, and failure-validation
tooling, not a new detector architecture or EKF formulation. See
[component provenance and references](docs/FOUNDATIONS.md),
[BibTeX entries](references.bib), and [software notices](THIRD_PARTY_NOTICES.md).

Competition fees, including MORAI simulator costs, were supported by Ajou University Future Vehicle Project Group (아주대학교 미래자동차사업단). The integrated team system completed the competition course, placed 7th among 34 teams, and received the Technical Innovation Award (신기술 부문 특별상). These are team competition outcomes, separate from the component-level comparisons above.

This is an independent research project, not an official MORAI repository. [Release boundaries](docs/RELEASE_SCOPE.md) distinguish the local media review, implementation release, and on-request data access.
