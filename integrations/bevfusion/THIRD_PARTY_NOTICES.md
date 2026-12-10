# BEVFusion reference integration notices

This directory does not claim authorship of BEVFusion, Swin Transformer,
TransFusion, MMDetection3D, MMCV, PyTorch, or spconv. The build fetches the
public OpenMMLab sources identified by [`source-lock.json`](source-lock.json).
MMDetection3D v1.4.0 is distributed under Apache-2.0; its unmodified license is
included in [`licenses/MMDETECTION3D_APACHE_2_0.txt`](licenses/MMDETECTION3D_APACHE_2_0.txt).
The external checkout retains its own notices, attribution and license files.
For scholarly citations to the detector, head implementation, toolbox and
metric design, see [the foundations guide](../../docs/FOUNDATIONS.md) and
[BibTeX entries](../../references.bib). In particular, the head lineage is
TransFusion (Bai et al., CVPR 2022), while the evaluator uses nuScenes-style
AP (Caesar et al., CVPR 2020); neither is claimed as a new method here.

The project's Apache-2.0 license applies to Sangwoo Joo's original public
entry points, configuration and local additions/modifications. It does not
replace upstream copyright or attribution notices, grant a license over
unrelated team code, or license simulator assets, datasets, checkpoints or
recorded media. Those materials retain their separately stated conditions.

The historical team fork differed from its pinned OpenMMLab parent by removing
four hardcoded CUDA architecture flags in `projects/BEVFusion/setup.py`.
`prepare_upstream.py` applies that exact change, verifies both SHA256 values,
adds a prominent modification notice (with its own public-source hash), and
leaves `TORCH_CUDA_ARCH_LIST` as the architecture selection mechanism.
No privately hosted team repository is required for that step.

The local MORAI adaptations, their source revision and hashes are recorded in
[`SOURCE_PROVENANCE.json`](SOURCE_PROVENANCE.json). Original copyright notices
in adapted files are retained. The public entry points and flattened config
are identified as layout/interface adaptations, not unchanged historical runs.
The TransFusion-head and image-augmentation adapters identify their upstream
BEVFusion source and local modifications in their file headers. Public header
and license-path corrections are recorded as changed public hashes rather than
being represented as byte-identical historical files.
The minimal registry excludes unused temporal probes; the retained query-memory
helper is an import dependency of the historical head module, not an enabled
temporal detector in this configuration.

`separated_bev_pool.cu` is the local depth/feature-separated pooling
implementation. Its interval-reduction formulation follows BEVPoolv2; it is not
the NVIDIA BEVPoolv3 kernel and is not presented as an unmodified upstream
BEVPoolv2 implementation. Projection helpers retain their OpenMMLab attribution.

Optional camera TensorRT engines are locally built executable artifacts. No
engine, checkpoint, pretrained Swin weight, simulator, map, or native data is
included. Users must separately comply with the terms of NVIDIA components,
external dependencies, requested data/weights and their licensed MORAI build.
The repository's release-scope and licensing notes govern original project code;
this notice does not relicense unrelated team code or proprietary assets.
