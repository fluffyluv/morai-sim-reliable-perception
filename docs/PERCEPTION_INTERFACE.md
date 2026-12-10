# Perception output interface

The optional `morai_reliable.perception` module defines **v1 detection packets**
for a detector-to-stack adapter without depending on ROS messages or the
competition tracker. It includes validation, a converter for the included
BEVFusion output, and JSONL file I/O. The separate [online runner](ONLINE_INTEGRATION.md)
and [persistent worker](BEVFUSION.md#7-persistent-single-frame-stdio-adapter)
provide sensor/model transport and JSON publication. None implements tracking,
prediction or planner-message conversion.

## Geometry and fields

Packets use the acquisition's **native LiDAR frame**: X forward, Y left, Z up.
Boxes are geometric-center `[cx, cy, cz, length, width, height, yaw_rad]` values,
with positions and dimensions in metres and yaw about +Z in radians. No world
transform, ego-pose compensation, or bottom-center conversion is inferred.

The fixed classes are `0: vehicle`, `1: pedestrian`, `2: obstacle`. These are
detector classes, not static/dynamic states. Each detection contains only
`class_id`, `class_name`, `score`, and `box`. A packet cannot invent a velocity,
track ID, or future path; those fields require a separate tracking contract.
Empty `detections` is a valid observed frame with no retained detections.

```json
{
  "schema_version": 1,
  "kind": "detections_3d",
  "execution_mode": "offline",
  "sample_id": "synthetic_sample_0001",
  "producer": "bevfusion_reference",
  "frame_id": "lidar",
  "coordinate_frame": "native_lidar",
  "coordinate_convention": "x_forward_y_left_z_up",
  "box_origin": "geometric_center",
  "box_order": ["cx", "cy", "cz", "length", "width", "height", "yaw_rad"],
  "units": {"position": "m", "size": "m", "yaw": "rad"},
  "classes": ["vehicle", "pedestrian", "obstacle"],
  "timestamps": {
    "acquisition": {
      "sec": 1,
      "nanosec": 250000000,
      "clock_domain": "synthetic_example_only",
      "source": "synthetic_example_not_a_measured_capture"
    }
  },
  "detections": [
    {"class_id": 0, "class_name": "vehicle", "score": 0.95,
     "box": [12.0, -1.0, 0.8, 4.0, 1.8, 1.5, 0.2]}
  ]
}
```

The numbers above are synthetic. `sample_id` joins detector output to a frame;
it is not a timestamp. `frame_id` is supplied by the adapter and must identify
the actual LiDAR coordinate frame used by its consumer.

## Time is explicit, not reconstructed

`timestamps.acquisition` is mandatory. Every timestamp declares integer `sec`,
integer `nanosec` in `[0, 1000000000)`, `clock_domain`, and `source` provenance.
The optional `received`, `processing_started`, and `processing_finished` stamps
use the same structure but remain distinct from acquisition time.

The converter does **not** parse native filenames, read the current clock, or
replace acquisition time with receipt/inference time. If measurement-time
provenance was not retained, recover or instrument it before using these
packets as live observations. A native capture filename alone has not been
established here as a synchronized sensor-acquisition timestamp.

Do not subtract times from different clock domains without an independently
verified mapping. Matching domain names alone do not synchronize two PCs. This
module calculates neither latency nor synchronization offsets.

## Python and offline example

```python
from morai_reliable.perception import from_bevfusion, timestamp, write_jsonl

# Obtain these values from your actual capture metadata, not this example.
stamp = timestamp(1, 250000000, clock_domain="synthetic_example_only",
                  source="synthetic_example_not_a_measured_capture")
packet = from_bevfusion(detection_row, frame_id="lidar",
                       acquisition_stamp=stamp, execution_mode="offline")
write_jsonl([packet], "work/new_perception_packets.jsonl")
```

`from_bevfusion` accepts one row emitted by
`integrations/bevfusion/run.py:detection_row`. Optional keyword arguments are
`producer`, `received_stamp`, `processing_started_stamp`, and
`processing_finished_stamp`. `validate_packet(packet)` checks a packet without
modifying it. `read_jsonl(path)` yields checked packets; `write_jsonl(packets,
output)` validates a batch and creates a new file, refusing overwrite.

For a file conversion with explicit per-sample metadata:

```bash
python examples/perception/convert_bevfusion_jsonl.py \
  --detections work/detections.jsonl \
  --metadata own_capture_metadata.json \
  --output work/new_perception_packets.jsonl
```

See [the metadata shape](../examples/perception/metadata.example.json). Replace
the synthetic sample and timestamp with your measured metadata. Missing sample
metadata is an error; the example only emits `execution_mode: offline`.

## Connecting your own stack

An adapter can validate this payload, transform geometry using its actual
extrinsics and acquisition-time pose, and populate its tracker/planner's
message format. The adapter owns timestamps, transforms, scheduling, stale-data
handling, QoS/queue behavior, and downstream safety. `execution_mode` may be
`offline`, `replay`, or `live`; the label describes the producer's declared
mode, not a tested real-time guarantee.

Do **not** send raw detector packets directly to a motion planner. A newly
captured mixed-object MRP frame produced an Ego-vehicle proposal from the raw
native point cloud. Your sensor/output adapter must define and test
calibration-specific ego-footprint handling, along with frame/time conversion
and stale-data policy, without masking nearby real objects indiscriminately.
The [online policy](ONLINE_INTEGRATION.md#explicit-ego-footprint-policy)
supports an explicitly reviewed, calibration-bound Ego AABB; it is disabled by
default and does not reproduce the historical production wrapper automatically.
Neither a valid packet nor a successful GPU call establishes a planner-ready
observation.

The packet tests use synthetic observations and offline serialization. A
[persistent BEVFusion stdio adapter](BEVFUSION.md#7-persistent-single-frame-stdio-adapter)
also accepts explicit sensor bundles and returns these packets. The online
runner adds ROS JSON publication, not a tracker. No perception-driven
closed-loop result is claimed by this interface. See
[stack integration](STACK_INTERFACE.md) for process/readiness wiring and the
separate integration verification boundary.
