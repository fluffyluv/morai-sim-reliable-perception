"""Synthetic detector-packet tests; no simulator, ROS, GPU or clock access."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from morai_reliable.perception import (BOX_ORDER, CLASSES, from_bevfusion,
                                      read_jsonl, timestamp, validate_packet, write_jsonl)


def detection_row():
    # Same shape emitted by integrations/bevfusion/run.py:detection_row.
    return {'sample_idx': 'synthetic_sample_0001', 'frame': 'lidar',
            'box_origin': 'geometric_center', 'box_order': list(BOX_ORDER),
            'boxes': [[12., -1., .8, 4., 1.8, 1.5, .2], [5., 1., .9, .6, .6, 1.8, 0.]],
            'labels': [0, 1], 'scores': [.95, .8], 'classes': list(CLASSES)}


def acquisition():
    return timestamp(1, 250_000_000, clock_domain='synthetic_sensor_clock',
                     source='synthetic_measurement_header')


def packet():
    return from_bevfusion(detection_row(), frame_id='lidar', acquisition_stamp=acquisition())


def test_reference_row_converts_without_ids_velocities_or_geometry_changes():
    source = detection_row()
    before = deepcopy(source)
    result = from_bevfusion(source, frame_id='lidar', acquisition_stamp=acquisition())
    assert source == before
    assert result['execution_mode'] == 'offline'
    assert result['sample_id'] == source['sample_idx']
    assert result['coordinate_convention'] == 'x_forward_y_left_z_up'
    assert result['box_origin'] == 'geometric_center'
    assert result['units'] == {'position': 'm', 'size': 'm', 'yaw': 'rad'}
    assert [d['box'] for d in result['detections']] == source['boxes']
    assert [d['class_name'] for d in result['detections']] == ['vehicle', 'pedestrian']
    assert all(set(d) == {'class_id', 'class_name', 'score', 'box'} for d in result['detections'])
    result['detections'][0]['box'][0] = 999
    assert source == before


def test_empty_detection_packet_is_valid_not_an_absent_frame():
    row = detection_row()
    row.update(boxes=[], labels=[], scores=[])
    result = from_bevfusion(row, frame_id='lidar', acquisition_stamp=acquisition())
    assert result['detections'] == []
    validate_packet(result)


def test_acquisition_time_is_mandatory_and_not_inferred_from_sample_id():
    row = detection_row()
    row['sample_idx'] = '26-12-10-23-59-59-123456'
    with pytest.raises(TypeError, match='acquisition_stamp'):
        from_bevfusion(row, frame_id='lidar')
    with pytest.raises(ValueError, match='exactly these fields'):
        from_bevfusion(row, frame_id='lidar', acquisition_stamp=None)
    result = from_bevfusion(row, frame_id='lidar', acquisition_stamp=acquisition())
    assert result['timestamps'] == {'acquisition': acquisition()}


def test_receipt_processing_stamps_keep_their_own_clock_domains_and_provenance():
    receipt = timestamp(100, 0, clock_domain='host_wall_clock', source='adapter_receive')
    started = timestamp(900, 5, clock_domain='host_monotonic', source='inference_start')
    finished = timestamp(900, 15, clock_domain='host_monotonic', source='inference_finish')
    result = from_bevfusion(detection_row(), frame_id='lidar', acquisition_stamp=acquisition(),
                           received_stamp=receipt, processing_started_stamp=started,
                           processing_finished_stamp=finished)
    assert result['timestamps'] == {'acquisition': acquisition(), 'received': receipt,
                                    'processing_started': started, 'processing_finished': finished}
    receipt['sec'] = 999
    assert result['timestamps']['received']['sec'] == 100
    assert 'latency' not in result


@pytest.mark.parametrize('sec,ns,domain,source', [
    (True, 0, 'clock', 'header'), (-1, 0, 'clock', 'header'),
    (1., 0, 'clock', 'header'), (1, -1, 'clock', 'header'),
    (1, 1_000_000_000, 'clock', 'header'), (1, False, 'clock', 'header'),
    (1, 0, '', 'header'), (1, 0, 'clock', '')])
def test_timestamp_requires_valid_exact_integer_stamp_and_declared_basis(sec, ns, domain, source):
    with pytest.raises(ValueError):
        timestamp(sec, ns, clock_domain=domain, source=source)


@pytest.mark.parametrize('change', [
    {'frame': 'map'}, {'box_origin': 'bottom_center'},
    {'box_order': ['cx', 'cy', 'cz', 'width', 'length', 'height', 'yaw_rad']},
    {'classes': ['car', 'person', 'unknown']}, {'scores': [.9]},
    {'labels': [True, 1]}, {'scores': [float('nan'), .8]},
    {'scores': [1.1, .8]}, {'boxes': [[1, 2, 3, 0, 1, 1, 0], [1] * 7]}])
def test_reference_converter_rejects_ambiguous_or_invalid_input(change):
    row = detection_row()
    row.update(change)
    with pytest.raises(ValueError):
        from_bevfusion(row, frame_id='lidar', acquisition_stamp=acquisition())


@pytest.mark.parametrize('field,value', [
    ('schema_version', 2), ('schema_version', True), ('frame_id', ''),
    ('execution_mode', 'realtime_verified'), ('coordinate_frame', 'map'),
    ('units', {'position': 'cm', 'size': 'cm', 'yaw': 'deg'})])
def test_packet_validation_rejects_unknown_versions_frames_and_units(field, value):
    result = packet()
    result[field] = value
    with pytest.raises(ValueError):
        validate_packet(result)


def test_packet_v1_rejects_tracker_fields_and_mismatched_class_names():
    result = packet()
    result['detections'][0]['velocity'] = [0, 0, 0]
    with pytest.raises(ValueError, match='exactly these fields'):
        validate_packet(result)
    del result['detections'][0]['velocity']
    result['detections'][0]['class_name'] = 'pedestrian'
    with pytest.raises(ValueError, match='disagrees'):
        validate_packet(result)


def test_jsonl_roundtrip_no_overwrite_and_no_file_created_for_invalid_batch(tmp_path):
    path = write_jsonl([packet()], tmp_path/'packets.jsonl')
    assert list(read_jsonl(path)) == [packet()]
    with pytest.raises(FileExistsError):
        write_jsonl([packet()], path)
    bad = packet()
    bad['timestamps'] = {}
    with pytest.raises(ValueError):
        write_jsonl([packet(), bad], tmp_path/'bad.jsonl')
    assert not (tmp_path/'bad.jsonl').exists()


def test_jsonl_reader_reports_the_invalid_line_number(tmp_path):
    path = tmp_path/'bad.jsonl'
    path.write_text(json.dumps(packet()) + '\n' + '{"schema_version":99}\n')
    with pytest.raises(ValueError, match='line 2'):
        list(read_jsonl(path))


def test_offline_example_requires_explicit_matching_metadata(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('example_converter',
            root/'examples/perception/convert_bevfusion_jsonl.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detections, metadata = tmp_path/'detections.jsonl', tmp_path/'metadata.json'
    detections.write_text(json.dumps(detection_row()) + '\n')
    metadata.write_text(json.dumps({'execution_mode': 'offline', 'frame_id': 'lidar',
                                  'samples': {}}))
    with pytest.raises(ValueError, match='explicit acquisition metadata'):
        module.convert(detections, metadata, tmp_path/'missing.jsonl')
    metadata.write_text(json.dumps({'execution_mode': 'offline', 'frame_id': 'lidar',
        'samples': {'synthetic_sample_0001': {'acquisition': acquisition()}}}))
    output = module.convert(detections, metadata, tmp_path/'converted.jsonl')
    assert list(read_jsonl(output)) == [packet()]
