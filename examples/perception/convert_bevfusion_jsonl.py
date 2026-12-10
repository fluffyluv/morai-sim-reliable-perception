#!/usr/bin/env python3
"""Offline serialization example, not a ROS bridge or real-time inference node.

After installing the framework:
  python examples/perception/convert_bevfusion_jsonl.py \
    --detections work/detections.jsonl --metadata own_capture_metadata.json \
    --output work/perception_packets.jsonl

Metadata must explicitly join each sample_idx to its acquisition stamp and clock
provenance. If those are unknown, recover them at capture; do not pass filename
parsing or current wall-clock time off as the measurement's acquisition time.
Adapt the validated packet to your own tracker/ROS/planner messages separately.
"""

import argparse
import json
from pathlib import Path

from morai_reliable.perception import from_bevfusion, write_jsonl


def convert(detections_path, metadata_path, output):
    metadata = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    if metadata.get('execution_mode') != 'offline':
        raise ValueError('This file converter is an offline example, not an online adapter')
    packets = []
    with Path(detections_path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sample = metadata['samples'].get(row.get('sample_idx'))
            if sample is None:
                raise ValueError('Provide explicit acquisition metadata for sample_idx=' + str(row.get('sample_idx')))
            packets.append(from_bevfusion(row, frame_id=metadata['frame_id'],
                acquisition_stamp=sample['acquisition'], execution_mode='offline',
                received_stamp=sample.get('received'),
                processing_started_stamp=sample.get('processing_started'),
                processing_finished_stamp=sample.get('processing_finished')))
    return write_jsonl(packets, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detections', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    print(convert(args.detections, args.metadata, args.output))


if __name__ == '__main__':
    main()
