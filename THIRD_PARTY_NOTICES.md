# Third-party components and release boundaries

Original software source, configuration, scripts and accompanying software
documentation in this extraction are copyright 2026 Sangwoo Joo and licensed
under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution and scope.
This does not grant a blanket license over the original team repository.
Datasets, weights, native captures, manuscript materials, and images/videos in
`docs/figures/` and `media/` are separate non-code works with their own
access/permission conditions, not automatically licensed under Apache-2.0.

## Source fetched or adapted

- **MORAI ROS messages**: official
  [MORAI-ROS_morai_msgs](https://github.com/MORAI-Autonomous/MORAI-ROS_morai_msgs),
  commit `ccbf951bd9cc5ea44304e2ebdba242e0850387c3`, MIT License, copyright
  MORAI 2021. The transport Dockerfile fetches this revision and retains its
  upstream license. No proprietary simulator executable or map is included.
- **MMDetection3D and BEVFusion integration**: exact public source pins,
  adapted-file provenance, retained upstream license and pooling attribution
  appear in the [integration notices](integrations/bevfusion/THIRD_PARTY_NOTICES.md).
  Do not describe the local separated-pooling kernel as NVIDIA BEVPoolv3 or
  an unchanged upstream BEVPoolv2 implementation.
- **nuScenes detection metric design**: the included MORAI evaluator follows
  the nuScenes center-distance matching/AP interpolation conventions, adapted
  to the three MORAI classes and local ego/LiDAR-frame boxes. Cite
  [Caesar et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.pdf)
  and consult the [official detection protocol](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md#evaluation-metrics).
  This is not a distribution of the nuScenes dataset or an official nuScenes
  leaderboard/NDS result. See [metric scope](docs/FOUNDATIONS.md#detection-metric).
- **ROS Noetic and rosbridge**: installed as upstream packages in the optional
  transport container. Their package-specific licenses/notices remain in the
  container; the framework does not relicense ROS.
- **Python/GPU dependencies**: roslibpy, Twisted, NumPy, Pillow, PyTorch, MMCV,
  MMDetection, spconv and optional NVIDIA tooling are separate dependencies
  under their respective licenses. They are installed/fetched, not claimed as
  the author's implementations.

## Historical tracking foundation, referenced but not bundled

The historical ROS1/C++ tracker was adapted from Jaeyoung Jo's
[`ekf-multi-object-tracking`](https://github.com/jaeyoungjo99/ekf-multi-object-tracking),
MIT License, copyright 2025 Jaeyoung Jo. The separately hosted
[team-fork reference snapshot](https://github.com/AjouNice-AD/ekf-multi-object-tracking/tree/02ae6e1e67381266be5262ed0659bc7bdfdac966)
retains its [MIT notice](https://github.com/AjouNice-AD/ekf-multi-object-tracking/blob/02ae6e1e67381266be5262ed0659bc7bdfdac966/LICENSE).
Its code is not copied or installed by this repository. This project's
Apache-2.0 license does not replace that notice or relicense the external fork.
Association/output-policy changes are distinct from the underlying EKF method;
some historical policies also live in the surrounding, unbundled ROS pipeline.

The public extraction excludes the historical tracking/prediction and
planning/control implementation.
User-supplied stack commands are not covered by this repository's permissions.
MORAI access requires a valid user license. Repository access does not provide
that license or permission to redistribute simulator-derived assets.
