# Foundations, attribution and code availability

This guide separates upstream methods, the historical competition integration,
and code actually supplied by this companion. It supplements the submitted
manuscript's implementation references; it does not replace or silently revise
the submitted document. See [software notices](../THIRD_PARTY_NOTICES.md),
[release scope](RELEASE_SCOPE.md) and [BibTeX entries](../references.bib).

## What is included

| Component | Foundation and adaptation | Availability here |
| --- | --- | --- |
| Scenario/data collection and validation | Project orchestration, native-data checks, failure rules and stack hooks | Included Python framework; user supplies MORAI and driving stack |
| Camera–LiDAR detector | BEVFusion through pinned MMDetection3D; MORAI input/ROI/head/pooling adaptations | Included optional reference, public-source dependency fetch and notices |
| Detector head | MMDetection3D/BEVFusion's TransFusion-derived head, with local adaptation | Included reference head adapter; not the complete original TransFusion system |
| Detection metric | nuScenes-style center-distance AP for MORAI classes/frames | Included local evaluator; no nuScenes dataset/devkit runtime requirement |
| EKF tracker | Jaeyoung Jo's ROS1/C++ tracker, adapted in a separate team fork | Linked external code; not vendored, installed or MRP-ported here |
| Motion/UUID policies and Map-CV | Historical ROS pipeline and Lanelet2-based prediction | Historical descriptions/results only; modules not bundled |
| Planning and control | Historical Autoware-based integration and controller | Not bundled; connect your own stack |

## Historical tracking

The historical tracker was based on **Jaeyoung Jo's
[ekf-multi-object-tracking](https://github.com/jaeyoungjo99/ekf-multi-object-tracking)**,
a ROS1/C++ EKF multi-object tracker. Its
[MIT license](https://github.com/jaeyoungjo99/ekf-multi-object-tracking/blob/main/LICENSE)
identifies copyright 2025 Jaeyoung Jo.

The already-public team fork has an inspected reference snapshot at
[`02ae6e1e67381266be5262ed0659bc7bdfdac966`](https://github.com/AjouNice-AD/ekf-multi-object-tracking/tree/02ae6e1e67381266be5262ed0659bc7bdfdac966).
This records an available source lineage, **not one frozen version used for
every experiment**. The reference retains the upstream MIT notice. It has
ROS/Autoware message and workspace requirements outside this companion.
No framework installer or Docker recipe automatically clones or starts it.

The historical integration changed interfaces, association ranking, track
lifecycle, output policies and diagnostics. Some motion-state and stationary
UUID-continuity rules are in the surrounding ROS pipeline rather than the
upstream EKF core. Therefore the linked tracker alone does not reproduce every
temporal-result row or the complete Map-CV path. The underlying EKF/filter
formulation is not presented as a project contribution. These policies are
also not a learned appearance re-identification method or standardized MOT
benchmark; see [the diagnostic definitions](../results/README.md#temporal-consistency).

Recommended source citation:

> J. Jo, “ekf-multi-object-tracking,” GitHub repository, 2025.
> [Source](https://github.com/jaeyoungjo99/ekf-multi-object-tracking)
> (accessed Dec. 11, 2026).

Keeping tracking/prediction external is deliberate: the framework's public
boundary remains configurable detection and validation interfaces for a user's
own driving stack. We have not copied the fork into this repository merely
to make historical results look executable with the current quick start.

## Detection metric

The local evaluator follows the nuScenes detection metric design:
score-ordered same-class XY-center matching at 0.5, 1, 2 and 4 m; interpolation
onto 101 recall points; and AP with 0.1 minimum recall/precision conventions.
It adapts the protocol to Vehicle/Pedestrian/Obstacle labels and ego/LiDAR-frame
MORAI boxes. Each reported experiment still has its own ROI and precision mode.

Cite **Caesar et al., “nuScenes: A Multimodal Dataset for Autonomous Driving,”
CVPR 2020** ([paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.pdf)),
and consult the
[official metric specification](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md#evaluation-metrics)
and [reference algorithm](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/algo.py).
The included implementation is
[`morai_detection.py`](../integrations/bevfusion/source/perception/detection3d/common/evaluation/morai_detection.py).

These are **not official nuScenes scores**, use of the nuScenes training data,
NDS results, or a claim of full official-devkit parity. The three-class mapping,
MORAI coordinate frame, filtering and missing compatible attribute labels
matter. Naming the metric's source does not change the recorded scores.

## Detector and implementation references

- **BEVFusion:** Z. Liu et al., “BEVFusion: Multi-Task Multi-Sensor Fusion with
  Unified Bird’s-Eye View Representation,” ICRA 2023.
  [Paper](https://doi.org/10.1109/ICRA48891.2023.10160968).
- **TransFusion:** X. Bai et al., “TransFusion: Robust LiDAR-Camera Fusion for
  3D Object Detection With Transformers,” CVPR 2022.
  [Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Bai_TransFusion_Robust_LiDAR-Camera_Fusion_for_3D_Object_Detection_With_Transformers_CVPR_2022_paper.pdf).
  This identifies the head's lineage through MMDetection3D/BEVFusion, not an
  assertion that the original TransFusion fusion architecture was run intact.
- **MMDetection3D:** MMDetection3D Contributors, “MMDetection3D: OpenMMLab
  Next-Generation Platform for General 3D Object Detection,” software, 2020.
  Use the [official software citation](https://github.com/open-mmlab/mmdetection3d/blob/v1.4.0/README.md#citation),
  not an unverified arXiv identifier. The actual reference version/revision
  remains in [`source-lock.json`](../integrations/bevfusion/source-lock.json).
- **BEVPoolv2:** J. Huang and G. Huang, “BEVPoolv2: A Cutting-edge
  Implementation of BEVDet Toward Deployment,” 2022.
  [Paper](https://arxiv.org/abs/2211.17111).
  The separated pooling code here follows that formulation and has local
  changes; see [integration notices](../integrations/bevfusion/THIRD_PARTY_NOTICES.md).
- **Lanelet2:** F. Poggenhans et al., “Lanelet2: A High-Definition Map Framework
  for the Future of Automated Driving,” ITSC 2018.
  [Paper](https://doi.org/10.1109/ITSC.2018.8569929).
  Historical map-based prediction uses its map representation; the Map-CV
  policy is not an upstream Lanelet2 or Autoware feature being claimed intact.
- **Autoware Universe:** [Autoware Foundation repository](https://github.com/autowarefoundation/autoware_universe).
  Historical planning was adapted to ROS1; it is not installed by this release.
- **MORAI:** [26.R1 user manual](https://help-morai-sim.scrollhelp.site/ko/morai-sim-drive/26.R1/).
  Historical experiments used MR `25.S4.MolitCamp03`; public port checks target
  personal MRP `26.R1.H3`. Neither simulator is bundled.

The [BibTeX file](../references.bib) supplies reusable entries. A software
license notice and a scholarly citation serve different purposes; one does not
replace the other. This guide records verified lineage, not a legal or
research-ethics determination about a submission.
