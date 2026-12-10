# Release scope

The companion materials describe work led by Sangwoo Joo on simulation data construction, camera–LiDAR perception adaptation and optimization, tracking/prediction output policies, and closed-loop failure inspection. Planning and control are downstream components of the integrated team system, not claimed as the sole author's implementation.

## MRP implementation release

Original software, configuration, scripts and accompanying software
documentation use [Apache-2.0](../LICENSE). Upstream components retain their
licenses and notices. This software license does not extend to datasets,
weights, native captures, manuscript materials, or images/videos in
`docs/figures/` and `media/`; their access and redistribution conditions are
separate. The pip package contains the capture/validation core, not the optional
GPU integration source; clone this repository for that integration.

- Project overview and figures aligned with the submitted manuscript.
- Compact development-result tables and their evaluation boundaries.
- Cropped demonstration media and an offline FFmpeg build script.
- A separately installable Python package for MRP network preparation, scenario
  generation from user-owned templates, native sensor capture, checked export,
  calibration conversion and stack-independent validation.
- A user-stack integration boundary for owned process start/stop, finite
  readiness and route preparation, controller start and optional recording.
  Planning/control can stay in a separate workspace or private repository.
- An opt-in versioned ROS1 topic/frame contract and read-only rosbridge probe,
  with per-case readiness receipts. It checks declared pre-start observations,
  not acquisition synchronization, TF connectivity, units or safe trajectories.
- A transport-neutral 3D detection payload contract and offline BEVFusion JSONL
  converter, requiring caller-declared frame and acquisition-time provenance.
  No online inference server, tracking identities or invented velocities are
  supplied by that converter.
- A pinned, optional BEVFusion reference with training, evaluation and offline
  inference entry points, a model-once single-frame stdio adapter, and
  dependency/source notices.
- An optional ROS1 four-camera/LiDAR receiver and online detection/status JSON
  publisher, with latest-only buffers, explicit timestamp provenance, expiry
  and connection-epoch checks. It does not include detector-to-planner message
  conversion, tracking or a control policy.
- An email-based request process for dataset files and trained weights.

No raw dataset, checkpoint, TensorRT engine, bag, simulator binary, map, or full
competition codebase is bundled. Planning/control commands in a live validator
configuration are supplied by the user. This release does not include a complete
online detector-to-planner bridge, Autoware distribution, or the historical
competition tracking/prediction nodes. Paper descriptions of those components
must not be mistaken for bundled executable modules.

The historical tracker derives from Jaeyoung Jo's MIT-licensed
`ekf-multi-object-tracking`. Its upstream and an already-public team-fork
reference commit are linked in [the foundations guide](FOUNDATIONS.md), not
added as new source or a submodule here. The fork requires its own ROS/Autoware
integration and does not include every surrounding policy or evaluation input.
It is not a qualified plug-in for the MRP framework. Linking a historical
foundation does not expand this release into the full competition stack.

The original paper runtime was competition MR `25.S4.MolitCamp03`. The public
capture/validation core is ported to personal MRP `26.R1.H3` with its matching
message schema. A newly connected three-scene static native-capture campaign
and read-only telemetry probe have been checked, but these are not a new
closed-loop driving result. Historical MR competition results
remain evidence for their recorded revisions, not claims that a new MRP run
reproduces their scores. Read [the port record](MRP_PORT.md) and
[the test boundaries](TESTING.md) before treating this as a turnkey system.
See [third-party notices](../THIRD_PARTY_NOTICES.md) for source attribution.

## Media review

The highway edit excludes the original terminal windows, application title bars, and RViz sidebar. It retains the four camera views and the BEV panel at 1× playback speed. It is a historical development example, not a replay of the final submitted policy or a controlled safety comparison.

The original recording is not included. Before public upload, watch the complete derived clip, confirm that no unrelated window appears, and confirm permission for the recording and any visible third-party material. MP4 files and local manifests are ignored by Git; the short GIF and poster are the selected lightweight assets. No external video URL is inserted before an actual upload.

## Manuscript status

The manuscript is submitted to KRoC 2027. This repository does not claim acceptance, a proceedings DOI, or a published paper. The submitted document is kept outside this release preparation.

## Data access

Dataset and weight access is handled individually through the author contact in [the access guide](DATA_AND_WEIGHTS.md). No public Drive link, automatic approval, or unrestricted redistribution grant is provided.
