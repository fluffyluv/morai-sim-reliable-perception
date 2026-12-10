# From competition MR to personal MRP

The paper used **MR `25.S4.MolitCamp03`**, the competition build. The public
framework targets **MRP `26.R1.H3`**, the personal build. This is a port of the
capture/validation tools and reference detector integration, not a rerun of the
paper's training set, AP comparisons or competition drives.

Current output admission is configurable: the public online example warns
above 0.5 s local receipt age and discards results above 1.0 s without stopping
the runner. Older 0.5 s hard-expiry trials below remain evidence for their
recorded setup on a shared simulator/inference PC, not universal performance
limits. See [output timing policy](ONLINE_INTEGRATION.md#output-age-warning-versus-hard-expiry).

## What changes at the simulator boundary

| Boundary | Public MRP behavior |
| --- | --- |
| Launcher, license, map and vehicle assets | Supplied by the user, from an available MRP installation. Neither old MR packages nor a license are distributed. |
| ROS messages | Matching official MRP `morai_msgs` revision; do not reuse an old MR `CtrlCmd` definition. |
| Evaluator telemetry | Native `/Ego_topic` and `/CollisionData`, not the competition vehicle-status relay. |
| Heading | Raw MRP Ego heading with 0° correction. The historical MR −1.347° correction is not carried over. |
| Data acquisition | ROS `ScenarioLoad`/`SaveSensorData` commands and native files on the simulator filesystem. This does not require converting a user's live UDP sensor pipeline to ROS. |
| Network profile | Derive from the same-build vendor save, preserving its full layout by default. Confirm actual subscriptions, not just Ego publication. |
| Sensor calibration | Derive from the exact loaded sensor JSON; matching camera names alone do not establish extrinsic or FOV equivalence. |
| Driving stack | User-supplied interfaces and process hooks. The historical Autoware, controller, tracker and map-prediction nodes are not implicitly installed. |

The reference four-camera/LiDAR capture setup is not a full driving sensor
setup. A live stack may also require GNSS/IMU, odometry/TF and explicit control
mode/gear selection. The framework does not create these from evaluator
telemetry automatically.

## Subsequent independent-image check on 2026-12-11

The later [host-decoder follow-up](../results/live_decoder_followup.json) also
exercised the actual validator while parked: scene pose matched, the expected
`NO_DEPARTURE` verdict was recorded, and final Park was verified. No driving
process was launched. It reduced input-conversion cost, but the fixed-duration
live check still failed to establish sustained output within 0.5 s.

The public GPU recipe was built from its public pinned base and source
dependencies, without retained compiled operations. Through a separately built
transport container, the host core captured vehicle, pedestrian and mixed
layouts 3/3, verified native files, resumed without another capture, exported
inputs and ran strict-checkpoint GPU inference. This remains parked component
qualification, not a rerun of the paper's results.

Two six-load sequences retained command subscriptions after initial manual
connection. A bridge restart left MRP showing Connected without fresh Ego or
command subscriptions; reconnecting **both** Ego network panels restored them.
This supports the [recovery procedure](TROUBLESHOOTING.md#mrp-and-ros-connection),
not a claim that the simulator reconnect bug is universally fixed. Stem-only
and `.json` names both worked in the initialized connection. The adapter now
sends explicit `.json` names and retries only a definite missing-Park-service
response inside the original deadline; it never blindly retries timeouts.

The new image also processed actual ROS sensor bundles. The default 0.5 s
publication-age policy expired every result in this loaded session. An explicit
1.0 s parked diagnostic delivered three checked packets, with the default
configuration unchanged. It establishes transport, not a useful control budget
or planner-ready perception. Details, including failed trials and numerical
offline/stdio differences, are in the
[new qualification record](../results/release_qualification.json).

## Earlier connected check on 2026-12-10

A licensed MRP `26.R1.H3` session with Ioniq5 on K-City was connected to the
matching ROS bridge. With Ego in P at rest, two native saves completed: a
warm-up and an accepted background capture. Each contained four readable RGB
PNGs and a 19,200-point float32 XYZI scan. Native GT was empty as expected for
the selected scene with no actors. Fresh Ego telemetry confirmed standstill.

The full same-build `ros.json` restored `/SaveSensorData` and `/ScenarioLoad`
subscriptions after the earlier sparse profile had failed to restore them.
Initial scenario-load attempts failed during subscriber/service reconnection;
disabling network reload did not resolve them. Sparse row layout therefore has
not been established as the root cause. The revised capture lifecycle uses
generated same-build **Ego-only full interface lists**, `load_network: true`,
a 4 s settle interval and fresh expected Ego-pose evidence before post-load Park
requests. Vehicle, pedestrian and mixed-object static scenes then completed
native capture **3/3**. This tested sequence used no per-scene Simulator entry
and no controller. It resolves the observed acquisition sequence, not the
vendor's internal reconnect mechanism or all future timing conditions.

The final collector code was exercised again on all three layouts, including
new post-settle Ego observations, pose receipts and verified shutdown Park.
The first accepted campaign also passed native-coordinate projection checks
over 136 matching corners (maximum 0.317 px screen discrepancy), followed by
export, three-frame GPU inference and qualitative camera/BEV inspection.
A model-once worker handled two of those frames in one process with exactly
the same boxes, classes and scores as offline inference. These GPU checks used
the public locked Python source and retained matching operation binaries;
they are not a clean GPU-image build or a real-time driving measurement.

The campaign establishes connected scenario loading, native file/expected actor
checks and static acquisition, **not complete object-label quality, cross-build
detector accuracy, online perception-to-planner delivery or a closed-loop
driving success**. See [Verification](TESTING.md) for subsequent checks and
remaining boundaries.

A subsequent read-only `morai-rp.external-stack/v1` probe observed actual
`morai_msgs/EgoVehicleStatus` and `morai_msgs/CollisionData` messages, recording
their types, header frames and local receipt freshness. The real roslibpy
Mapping response exposed a serialization bug that was fixed and regression
tested. This does not establish detector/planner readiness or sensor latency.
The compact connected evidence is
[`mrp_connected_verification.json`](../results/mrp_connected_verification.json).

## Parked online sensor/model check

The online extension was then connected to actual MRP ROS camera and LiDAR
streams. A diagnostic 5 Hz sensor derivative, bridge restart and sensor
reconnection cleared the previous transport backlog. Ten four-camera/LiDAR
bundles had 6–77 ms source-header skew within an 80 ms limit. Changing LiDAR
period also changed the observed per-message point count from 19,200 to
57,600; sensor-rate changes are not a purely cosmetic configuration change.
The original capture profile was preserved.

One persistent model processed four live requests. Three packets were received
by an independent ROS JSON subscriber; the first cold-start result expired and
was not published. No gear, route, scenario or control command was sent by this
adapter. The source headers were retained, but their exposure-time semantics
were not independently measured. Ego filtering remained OFF and an extra Ego
proposal remained. Thus the check establishes live sensor/model transport,
**not planner-ready perception or a new autonomous drive**. The small public
summary is [online verification](../results/online_verification.json).

## Before claiming a port works on your installation

1. Confirm same-build messages and fresh telemetry with `doctor --live`.
2. Confirm the actual SaveSensorData and ScenarioLoad subscriptions.
3. Capture one reviewed object-bearing scene and inspect native GT projection
   in the camera views. A background frame cannot validate object annotation.
4. Export using the loaded calibration and explicit point-intensity scale.
5. Inspect offline inference separately from native GT checks.
6. For driving, connect your live stack through the
   [external-stack interface](VALIDATION.md), then perform a supervised
   low-speed case before any campaign.

Record the repository commit, MRP build, sensor profile and test kind. A passed
synthetic replay, a preserved native frame and a new connected drive answer
different questions and should not share one undifferentiated "validated" label.
