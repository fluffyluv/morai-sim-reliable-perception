"""Mock-only orchestration tests, not real sensor, model or driving evidence."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import threading
import time

import pytest

from morai_reliable.perception import BOX_ORDER, CLASSES, from_bevfusion, timestamp
from morai_reliable.perception.live import load_live_config, main, run_live
import morai_reliable.perception.live as live_module
from morai_reliable.sensors.bundle import SensorBundle


def save(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def fixture_config(tmp_path):
    keys = ['CAMERA_' + str(n) for n in range(1, 5)]
    calibration = dict(camera_order=keys, lidar_coordinate_convention='x_forward_y_left_z_up', cameras={
        key: dict(width=2, height=2, cam2img=[[1, 0, 1], [0, 1, 1], [0, 0, 1]],
                  lidar2cam=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) for key in keys})
    save(tmp_path / 'calibration.json', calibration)
    sensors = dict(schema_version=1, cameras={key: dict(topic='/' + key, frame_id=key) for key in keys},
        lidar=dict(topic='/lidar/points', frame_id='lidar', point_intensity_scale='ros255'),
        timing=dict(mode='source_header', clock_domain='synthetic_headers', source='synthetic_provenance',
                    max_skew_s=.08, max_age_s=.5, max_future_s=.05),
        limits=dict(max_image_bytes=1000, max_image_pixels=100, max_cloud_bytes=10000, max_points=100))
    save(tmp_path / 'sensors.json', sensors)
    value = dict(schema_version=1, rosbridge=dict(host='127.0.0.1', port=9090, timeout_s=1.),
        calibration_file='calibration.json', sensors_file='sensors.json',
        worker=dict(command=['synthetic_worker', '--root={bundle_root}', '--calib={calibration}', '{frame_id}'],
                    bundle_root='bundles', startup_timeout_s=1., request_timeout_s=1.),
        output=dict(topic='/test/detections_json', status_topic='/test/perception_status', frame_id='lidar',
                    max_receipt_age_s=.5, no_bundle_timeout_s=.05),
        online_policy=dict(ego_filter=dict(enabled=False)))
    return save(tmp_path / 'live.json', value)


class Harness:
    def __init__(self, config):
        self.config = load_live_config(config)
        self.published, self.closed, self.requests, self.commands, self.points = [], [], [], [], []
        self.output_types, self.topics = [], []
        self.epoch = 0
        self.bundle_calls = 0
        self.ros = self
        self.is_connected = False
        self.connection_lost = False
        self.receiver_closed = False
        self.request_hook = None
        self.bundle_hook = None
        self.block_request = False
        self.release = threading.Event()
        self.worker_started = False

    def run(self, timeout):
        self.is_connected = True

    def close(self, timeout=2.):
        self.is_connected = False
        self.closed.append('ros')

    def bundle(self, age=0.):
        stamp = timestamp(10 + self.bundle_calls, 0, clock_domain='synthetic_headers', source='synthetic_provenance')
        receipts = {key: time.monotonic_ns() - int(age * 1e9)
                    for key in list(self.config['sensor_config'].cameras) + ['lidar']}
        return SensorBundle(cameras={key: b'synthetic_jpeg_receiver_already_tested_separately'
                                     for key in self.config['sensor_config'].cameras},
            points_xyzi_le=struct.pack('<ffffffff', 0., 0., 0., 255., 2.1, 0., 0., 123.),
            frame_id='lidar', point_intensity_scale='ros255', acquisition=stamp,
            received_stamp=stamp, source_stamps={key: 1 for key in receipts}, receipt_monotonic_ns=receipts,
            synchronization=dict(policy='caller_verified_bundle', source='synthetic_test'),
            metadata=dict(timing_mode='source_header', epoch=self.epoch))

    def receiver_factory(self, ros, config):
        parent = self

        class Receiver:
            @property
            def connection_lost(self):
                return parent.connection_lost

            @property
            def closed(self):
                return parent.receiver_closed

            @property
            def epoch(self):
                return parent.epoch

            def start(self):
                return self

            def wait_bundle(self, timeout):
                parent.bundle_calls += 1
                return parent.bundle_hook() if parent.bundle_hook else parent.bundle()

            def close(self):
                parent.receiver_closed = True
                parent.closed.append('receiver')

        return Receiver()

    def worker_factory(self, command, log_path, **kwargs):
        parent = self
        self.commands.append(command)

        class Worker:
            def start(self, **expected):
                parent.worker_started = True
                return dict(event='ready', **expected)

            def request(self, request):
                parent.requests.append(deepcopy(request))
                cloud = parent.config['bundle_root'] / request['lidar']['path']
                assert cloud.exists()
                parent.points.append(cloud.read_bytes())
                if parent.block_request:
                    parent.release.wait(2.)
                    assert cloud.exists(), 'Bundle deleted before the worker was closed'
                if parent.request_hook:
                    parent.request_hook(request)
                row = dict(sample_idx=request['sample_id'], frame='lidar', box_origin='geometric_center',
                    box_order=list(BOX_ORDER), classes=list(CLASSES),
                    boxes=[[0., 0., 0., 4., 2., 1., 0.], [2.1, 0., 0., .4, .4, .4, 0.]],
                    scores=[.9, .8], labels=[0, 2])
                return from_bevfusion(row, frame_id='lidar', acquisition_stamp=request['acquisition'],
                                      execution_mode='live')

            def close(self):
                parent.closed.append('worker')
                parent.release.set()

        return Worker()

    def topic_factory(self, ros, name, message_type, **kwargs):
        self.output_types.append((message_type, kwargs))
        self.topics.append(name)
        parent = self

        class Topic:
            def advertise(self):
                pass

            def publish(self, message):
                parent.published.append((name, json.loads(message['data'])))

            def unadvertise(self):
                parent.closed.append(name)

        return Topic()

    def deps(self):
        return dict(ros_factory=lambda config: self, receiver_factory=self.receiver_factory,
                    worker_factory=self.worker_factory, topic_factory=self.topic_factory)


def packets(harness):
    return [value for name, value in harness.published if name == '/test/detections_json']


def test_check_only_resolves_relative_paths_placeholders_without_connect_or_writes(tmp_path, capsys):
    path = fixture_config(tmp_path)
    parsed = load_live_config(path)
    assert parsed['bundle_root'] == tmp_path / 'bundles'
    assert parsed['command'][1] == '--root=' + str(tmp_path / 'bundles')
    assert parsed['command'][2] == '--calib=' + str(tmp_path / 'calibration.json')
    assert parsed['command'][3] == 'lidar'
    assert main(['--config', str(path), '--check-only']) == 0
    assert json.loads(capsys.readouterr().out)['control_qualified'] is False
    assert not parsed['bundle_root'].exists()


@pytest.mark.parametrize('change', [
    lambda d: d.update(schema_version=True),
    lambda d: d['rosbridge'].update(port=0),
    lambda d: d['worker'].update(command='python worker.py'),
    lambda d: d['worker'].update(command=['{unknown_path}']),
    lambda d: d['output'].update(topic='/lidar/points'),
    lambda d: d['output'].update(frame_id='map'),
    lambda d: d['output'].update(max_receipt_age_s=0),
    lambda d: d['output'].update(no_bundle_timeout_s=float('inf')),
    lambda d: d['online_policy'].update(unexpected='ignored?')])
def test_invalid_configuration_does_not_silently_bypass_boundary_checks(tmp_path, change):
    path = fixture_config(tmp_path)
    data = json.loads(path.read_text())
    change(data)
    save(path, data)
    with pytest.raises(ValueError):
        load_live_config(path)


def test_receipt_only_diagnostics_cannot_be_relabeled_live_acquisition(tmp_path):
    path = fixture_config(tmp_path)
    sensor_path = tmp_path / 'sensors.json'
    sensors = json.loads(sensor_path.read_text())
    sensors['timing']['mode'] = 'receipt_only'
    save(sensor_path, sensors)
    with pytest.raises(ValueError, match='receipt_only'):
        load_live_config(path)


def test_runs_two_fresh_packets_without_control_publishers_and_cleans_only_owned_bundles(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)
    h.config['bundle_root'].mkdir()
    keep = h.config['bundle_root'] / 'existing_dataset.bin'
    keep.write_bytes(b'preserve unrelated data')
    out = tmp_path / 'run'
    result = run_live(path, out, max_frames=2, dependencies=h.deps())
    assert result['status'] == 'complete' and result['counts']['published_frames'] == 2
    assert len(h.requests) == 2 and len(packets(h)) == 2
    assert result['control_qualified'] is False and result['acquisition_exposure_time_verified'] is False
    assert h.topics == ['/test/detections_json', '/test/perception_status']
    assert all(t == ('std_msgs/String', dict(latch=False, queue_size=1)) for t in h.output_types)
    assert {'worker', 'receiver', 'ros'} <= set(h.closed)
    assert list(h.config['bundle_root'].iterdir()) == [keep]
    assert keep.read_bytes() == b'preserve unrelated data'
    saved = [json.loads(line) for line in (out / 'packets.jsonl').read_text().splitlines()]
    assert saved == packets(h)
    assert saved[0]['timestamps']['acquisition'] == h.requests[0]['acquisition']


def test_old_receipt_is_dropped_not_published_as_empty_and_next_fresh_packet_works(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)
    h.bundle_hook = lambda: h.bundle(age=1. if h.bundle_calls == 1 else 0.)
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'complete' and result['counts']['dropped_frames'] == 1
    assert len(h.requests) == 2 and len(packets(h)) == 1
    assert packets(h)[0]['sample_id'] == h.requests[1]['sample_id']


def warning_config(tmp_path):
    path = fixture_config(tmp_path)
    config = json.loads(path.read_text())
    config['output'].update(warn_receipt_age_s=.5, max_receipt_age_s=1.)
    return save(path, config)


def test_delayed_outputs_publish_unchanged_with_count_events_status_and_throttled_stderr(tmp_path, capsys):
    path = warning_config(tmp_path)
    h = Harness(path)
    h.bundle_hook = lambda: h.bundle(age=.7)
    out = tmp_path / 'run'
    result = run_live(path, out, max_frames=2, dependencies=h.deps())
    assert result['status'] == 'complete'
    assert result['counts']['published_frames'] == 2
    assert result['counts']['published_with_age_warning'] == 2
    assert result['counts']['dropped_frames'] == 0
    assert result['latency_policy'] == dict(warn_receipt_age_s=.5, max_receipt_age_s=1.)
    for packet, request in zip(packets(h), h.requests):
        assert packet['timestamps']['acquisition'] == request['acquisition']
        assert 'latency_policy' not in packet and 'age_warning' not in packet
    events = [json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
    assert len([row for row in events if row['event'] == 'latency_warning']) == 2
    published = [row for row in events if row['event'] == 'packet_published']
    assert all(row['age_warning'] and row['receipt_age_s'] > .5 for row in published)
    statuses = [row for name, row in h.published if name == '/test/perception_status']
    assert all(row['latency_policy'] == result['latency_policy'] for row in statuses)
    assert capsys.readouterr().err.count('publishing delayed result') == 1


def test_hard_expiry_drops_one_result_but_does_not_stop_runner(tmp_path, capsys):
    path = warning_config(tmp_path)
    h = Harness(path)
    h.bundle_hook = lambda: h.bundle(age=1.2 if h.bundle_calls == 1 else 0.)
    result = run_live(path, tmp_path/'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'complete' and len(h.requests) == 2
    assert result['counts']['dropped_frames'] == 1
    assert result['counts']['published_with_age_warning'] == 0
    assert len(packets(h)) == 1 and packets(h)[0]['sample_id'] == h.requests[1]['sample_id']
    assert 'dropping this result; runner continues' in capsys.readouterr().err


def test_soft_warning_cannot_hide_expiry_during_filtering_or_serialization(tmp_path, monkeypatch):
    path = warning_config(tmp_path)
    h = Harness(path)
    original = live_module.check_output_freshness
    checks = []

    def age_while_filtering(packet, **kwargs):
        age = [.7, 1.01][len(checks)] if len(checks) < 2 else .1
        checks.append(age)
        kwargs['now_monotonic_s'] = kwargs['bundle_received_monotonic_s'] + age
        return original(packet, **kwargs)

    monkeypatch.setattr(live_module, 'check_output_freshness', age_while_filtering)
    result = run_live(path, tmp_path/'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'complete' and result['counts']['dropped_frames'] == 1
    assert result['counts']['published_with_age_warning'] == 0
    assert len(packets(h)) == 1 and packets(h)[0]['sample_id'] == h.requests[1]['sample_id']


@pytest.mark.parametrize('warning', [0, -.1, True, float('inf'), .5, 1.])
def test_invalid_optional_warning_is_explained_during_config_check(tmp_path, warning):
    path = fixture_config(tmp_path)
    config = json.loads(path.read_text())
    config['output']['warn_receipt_age_s'] = warning  # Legacy hard maximum is .5.
    save(path, config)
    with pytest.raises(ValueError, match='warn_receipt_age_s'):
        load_live_config(path)


def test_null_or_omitted_warning_does_not_change_existing_hard_limit(tmp_path):
    path = fixture_config(tmp_path)
    assert load_live_config(path)['output']['max_receipt_age_s'] == .5
    config = json.loads(path.read_text())
    config['output']['warn_receipt_age_s'] = None
    save(path, config)
    checked = load_live_config(path)
    assert checked['output']['warn_receipt_age_s'] is None
    assert checked['output']['max_receipt_age_s'] == .5


def test_clock_reset_during_inference_invalidates_only_old_epoch(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)

    def reset_first(request):
        if len(h.requests) == 1:
            h.epoch += 1

    h.request_hook = reset_first
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'complete' and result['counts']['dropped_frames'] == 1
    assert packets(h)[0]['sample_id'] == h.requests[1]['sample_id']
    events = (tmp_path / 'run/events.jsonl').read_text()
    assert 'connection_epoch_changed' in events


def test_transport_disconnect_does_not_publish_last_response(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)
    h.request_hook = lambda request: setattr(h, 'is_connected', False)
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'error' and result['counts']['published_frames'] == 0
    assert not packets(h) and 'ROS connection' in result['error']['message']
    assert not list(h.config['bundle_root'].iterdir())


def test_transient_disconnect_cannot_auto_resume_when_ros_is_connected_again(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)

    def disconnect_reconnect(request):
        h.is_connected = False
        h.connection_lost = True
        h.is_connected = True

    h.request_hook = disconnect_reconnect
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'error' and not packets(h)
    assert 'restart explicitly' in result['error']['message']


def test_receiver_closed_while_waiting_does_not_submit_its_old_bundle(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)

    def close_receiver():
        bundle = h.bundle()
        h.receiver_closed = True
        return bundle

    h.bundle_hook = close_receiver
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'error' and not packets(h) and not h.requests
    assert 'receiver is closed' in result['error']['message']


def test_epoch_reset_after_filtering_is_checked_again_immediately_before_publish(tmp_path, monkeypatch):
    path = fixture_config(tmp_path)
    h = Harness(path)
    original = live_module.filter_ego_detections

    def reset_first_filter(*args, **kwargs):
        result = original(*args, **kwargs)
        if len(h.requests) == 1:
            h.epoch += 1
        return result

    monkeypatch.setattr(live_module, 'filter_ego_detections', reset_first_filter)
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'complete' and result['counts']['dropped_frames'] == 1
    assert len(h.requests) == 2 and len(packets(h)) == 1
    assert packets(h)[0]['sample_id'] == h.requests[1]['sample_id']


def test_receiver_closed_during_output_filtering_never_publishes_that_packet(tmp_path, monkeypatch):
    path = fixture_config(tmp_path)
    h = Harness(path)
    original = live_module.filter_ego_detections

    def close_during_filter(*args, **kwargs):
        result = original(*args, **kwargs)
        h.receiver_closed = True
        return result

    monkeypatch.setattr(live_module, 'filter_ego_detections', close_during_filter)
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'error' and not packets(h)
    assert 'receiver is closed' in result['error']['message']


def test_missing_sensor_bundle_reports_error_instead_of_fake_empty_frame(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)

    def no_bundle():
        time.sleep(.01)
        return None

    h.bundle_hook = no_bundle
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'error' and 'No qualified sensor bundle' in result['error']['message']
    assert not packets(h) and h.requests == []


def test_duration_cancels_model_before_deleting_its_input_files(tmp_path):
    path = fixture_config(tmp_path)
    h = Harness(path)
    h.block_request = True
    result = run_live(path, tmp_path / 'run', duration_s=.03, dependencies=h.deps())
    assert result['status'] == 'complete' and result['stop_reason'] == 'duration_elapsed_during_inference'
    assert not packets(h) and result['counts']['submitted_frames'] == 1
    assert not list(h.config['bundle_root'].iterdir())


def test_reviewed_ego_filter_removes_body_points_and_box_not_adjacent_real_box(tmp_path):
    path = fixture_config(tmp_path)
    data = json.loads(path.read_text())
    data['online_policy']['ego_filter'] = dict(enabled=True, reviewed_for_sensor_setup=True,
        frame_id='lidar', calibration_sha256=hashlib.sha256((tmp_path / 'calibration.json').read_bytes()).hexdigest(),
        bounds_m=[-2, 2, -1, 1, -1, 1], source='synthetic test bounds, not real vehicle dimensions',
        detection_policy='center_inside')
    save(path, data)
    h = Harness(path)
    result = run_live(path, tmp_path / 'run', max_frames=1, dependencies=h.deps())
    assert result['status'] == 'complete'
    assert result['counts']['ego_points_removed'] == 1 and result['counts']['ego_boxes_removed'] == 1
    assert h.points == [struct.pack('<ffff', 2.1, 0., 0., 123.)]
    assert len(packets(h)[0]['detections']) == 1
    assert packets(h)[0]['detections'][0]['class_name'] == 'obstacle'


def test_bad_config_initialization_still_writes_failure_summary(tmp_path):
    path = save(tmp_path / 'bad.json', dict(schema_version=123))
    result = run_live(path, tmp_path / 'run')
    assert result['status'] == 'error' and result['counts']['published_frames'] == 0
    assert json.loads((tmp_path / 'run/summary.json').read_text())['status'] == 'error'


def test_existing_output_is_never_overwritten(tmp_path):
    path = fixture_config(tmp_path)
    out = tmp_path / 'run'
    out.mkdir()
    marker = out / 'keep'
    marker.write_bytes(b'keep')
    with pytest.raises(FileExistsError):
        run_live(path, out)
    assert marker.read_bytes() == b'keep'
