"""Version 1 detector-packet interchange, independent of ROS messages.

These packets contain detections, not tracks. All geometry remains in the
acquisition's native LiDAR frame. A consumer must handle frame transforms,
tracking, stale-data policy, and its own planner/controller integration.

Acquisition time is supplied by the caller together with its actual clock
domain and provenance. This module never parses a filename or substitutes
processing/receipt time for acquisition time. Serialization is not an online
inference server, a synchronization mechanism, or a real-time guarantee.
"""

from copy import deepcopy
import json
import math
from pathlib import Path

CLASSES = ('vehicle', 'pedestrian', 'obstacle')
BOX_ORDER = ('cx', 'cy', 'cz', 'length', 'width', 'height', 'yaw_rad')
_UNITS = {'position': 'm', 'size': 'm', 'yaw': 'rad'}
_TIMES = {'acquisition', 'received', 'processing_started', 'processing_finished'}
_PACKET_KEYS = {'schema_version', 'kind', 'execution_mode', 'sample_id',
                'producer', 'frame_id', 'coordinate_frame', 'coordinate_convention',
                'box_origin', 'box_order', 'units', 'classes', 'timestamps', 'detections'}


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('{} must be a nonempty string'.format(field))


def _keys(value, expected, field):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError('{} must have exactly these fields: {}'.format(field, sorted(expected)))


def _number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('{} must be a finite number'.format(field))


def _validate_stamp(stamp, field):
    _keys(stamp, {'sec', 'nanosec', 'clock_domain', 'source'}, field)
    if type(stamp['sec']) is not int or stamp['sec'] < 0:
        raise ValueError(field + '.sec must be a nonnegative integer')
    if type(stamp['nanosec']) is not int or not 0 <= stamp['nanosec'] < 1_000_000_000:
        raise ValueError(field + '.nanosec must be an integer in [0, 1000000000)')
    _text(stamp['clock_domain'], field + '.clock_domain')
    _text(stamp['source'], field + '.source')


def timestamp(sec, nanosec, *, clock_domain, source):
    """Build a declared timestamp; no conversion between clock domains occurs."""
    value = {'sec': sec, 'nanosec': nanosec,
             'clock_domain': clock_domain, 'source': source}
    _validate_stamp(value, 'timestamp')
    return value


def _validate_box(box, field):
    if not isinstance(box, list) or len(box) != 7:
        raise ValueError(field + ' must be a seven-element list in box_order')
    for index, number in enumerate(box):
        _number(number, '{}[{}]'.format(field, index))
    if any(size <= 0 for size in box[3:6]):
        raise ValueError(field + ' length, width and height must be positive')


def validate_packet(packet):
    """Validate v1 strictly, without modifying or inferring any fields.

    Absence of a detection is distinct from zero confidence. Empty detections
    are valid. Velocity, track IDs and future paths are not fields of v1.
    Times in different clock domains must not be subtracted without an external
    synchronization model; no latency is calculated here.
    """
    _keys(packet, _PACKET_KEYS, 'packet')
    if type(packet['schema_version']) is not int or packet['schema_version'] != 1:
        raise ValueError('Unsupported perception schema_version')
    if packet['kind'] != 'detections_3d':
        raise ValueError('kind must be detections_3d')
    if packet['execution_mode'] not in ('offline', 'replay', 'live'):
        raise ValueError('execution_mode must be offline, replay or live')
    for key in ('sample_id', 'producer', 'frame_id'):
        _text(packet[key], key)
    if (packet['coordinate_frame'] != 'native_lidar' or
            packet['coordinate_convention'] != 'x_forward_y_left_z_up' or
            packet['box_origin'] != 'geometric_center' or
            packet['box_order'] != list(BOX_ORDER) or packet['units'] != _UNITS or
            packet['classes'] != list(CLASSES)):
        raise ValueError('Expected native LiDAR geometric-center boxes, reference classes and m/rad units')
    times = packet['timestamps']
    if (not isinstance(times, dict) or 'acquisition' not in times or
            not set(times) <= _TIMES):
        raise ValueError('timestamps requires acquisition; receipt/processing stamps are separate optional fields')
    for name, stamp in times.items():
        _validate_stamp(stamp, 'timestamps.' + name)
    detections = packet['detections']
    if not isinstance(detections, list):
        raise ValueError('detections must be a list')
    for index, detection in enumerate(detections):
        field = 'detections[{}]'.format(index)
        _keys(detection, {'class_id', 'class_name', 'score', 'box'}, field)
        label = detection['class_id']
        if type(label) is not int or label not in range(len(CLASSES)):
            raise ValueError(field + '.class_id is outside the reference classes')
        if detection['class_name'] != CLASSES[label]:
            raise ValueError(field + '.class_name disagrees with class_id')
        _number(detection['score'], field + '.score')
        if not 0 <= detection['score'] <= 1:
            raise ValueError(field + '.score must lie in [0,1]')
        _validate_box(detection['box'], field + '.box')


def from_bevfusion(row, *, frame_id, acquisition_stamp, execution_mode='offline',
                  producer='bevfusion_reference', received_stamp=None,
                  processing_started_stamp=None, processing_finished_stamp=None):
    """Convert ``integrations/bevfusion/run.py:detection_row`` output.

    ``frame_id`` and the acquisition stamp are mandatory caller inputs because
    an offline ``sample_idx`` is not a clock. Optional times are copied exactly;
    the converter never calls a system clock or invents IDs/velocities.
    """
    if not isinstance(row, dict):
        raise ValueError('Expected a BEVFusion detection_row object')
    if (row.get('frame') != 'lidar' or row.get('box_origin') != 'geometric_center' or
            row.get('box_order') != list(BOX_ORDER) or row.get('classes') != list(CLASSES)):
        raise ValueError('BEVFusion input must declare reference classes and geometric-center LiDAR box order')
    arrays = [row.get(name) for name in ('boxes', 'labels', 'scores')]
    if not all(isinstance(value, list) for value in arrays) or len({len(value) for value in arrays}) != 1:
        raise ValueError('BEVFusion boxes, labels and scores must be equal-length lists')
    detections = []
    for box, label, score in zip(*arrays):
        if type(label) is not int or label not in range(len(CLASSES)):
            raise ValueError('BEVFusion label outside reference classes')
        detections.append({'class_id': label, 'class_name': CLASSES[label],
                           'score': score, 'box': deepcopy(box)})
    stamps = {'acquisition': deepcopy(acquisition_stamp)}
    for name, stamp in (('received', received_stamp), ('processing_started', processing_started_stamp),
                        ('processing_finished', processing_finished_stamp)):
        if stamp is not None:
            stamps[name] = deepcopy(stamp)
    packet = {'schema_version': 1, 'kind': 'detections_3d', 'execution_mode': execution_mode,
              'sample_id': row.get('sample_idx'), 'producer': producer, 'frame_id': frame_id,
              'coordinate_frame': 'native_lidar', 'coordinate_convention': 'x_forward_y_left_z_up',
              'box_origin': 'geometric_center', 'box_order': list(BOX_ORDER),
              'units': dict(_UNITS), 'classes': list(CLASSES),
              'timestamps': stamps, 'detections': detections}
    validate_packet(packet)
    return packet


def write_jsonl(packets, output):
    """Validate a batch, then create a new JSONL file; never replace a file.

    This convenience writer materializes its input batch. A streaming adapter
    can instead validate each packet and serialize it to its chosen transport.
    """
    packets = list(packets)
    for packet in packets:
        validate_packet(packet)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        for packet in packets:
            stream.write(json.dumps(packet, allow_nan=False, separators=(',', ':')) + '\n')
    return output


def read_jsonl(path):
    """Yield checked packets from an offline/replay file, without publishing."""
    with Path(path).open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                packet = json.loads(line)
                validate_packet(packet)
            except (ValueError, TypeError) as error:
                raise ValueError('Invalid perception packet at line {}: {}'.format(line_number, error)) from error
            yield packet
