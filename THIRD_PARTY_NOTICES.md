# Third-party components and release boundaries

Original project source is attributed to Sangwoo Joo. A general code license
for this extraction is pending the owner's explicit selection; this document
does not grant a blanket license over the original team repository. Dataset,
weights, media and simulator assets have separate access/permission conditions.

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
- **ROS Noetic and rosbridge**: installed as upstream packages in the optional
  transport container. Their package-specific licenses/notices remain in the
  container; the framework does not relicense ROS.
- **Python/GPU dependencies**: roslibpy, Twisted, NumPy, Pillow, PyTorch, MMCV,
  MMDetection, spconv and optional NVIDIA tooling are separate dependencies
  under their respective licenses. They are installed/fetched, not claimed as
  the author's implementations.

The public extraction excludes the historical planning/control implementation.
User-supplied stack commands are not covered by this repository's permissions.
MORAI access requires a valid user license. Repository access does not provide
that license or permission to redistribute simulator-derived assets.
