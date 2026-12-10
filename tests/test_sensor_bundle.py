"""Synthetic CPU checks; no simulator, GPU or ROS runtime is used."""

import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

from PIL import Image
import pytest

from morai_reliable.sensors import (LatestSensorBundle, Ros1SensorReceiver, SensorConfig,
    decode_compressed_image, decode_pointcloud2, derive_ros_sensor_profile)
from morai_reliable.cli import main


def calibration():
    keys = ['CAMERA_' + str(i) for i in range(1, 5)]
    return {'camera_order': keys, 'lidar_coordinate_convention': 'x_forward_y_left_z_up',
            'cameras': {key: {'width': 8, 'height': 6} for key in keys}}


def config_dict():
    return {'schema_version': 1,
        'cameras': {key: {'topic': '/' + key + '/compressed', 'frame_id': key}
                    for key in calibration()['camera_order']},
        'lidar': {'topic': '/points', 'frame_id': 'lidar', 'point_intensity_scale': 'ros255'},
        'timing': {'mode': 'source_header', 'clock_domain': 'synthetic_sensor_clock',
                  'source': 'synthetic_test_header', 'max_skew_s': .08,
                  'max_age_s': .5, 'max_future_s': .05},
        'limits': {'max_image_bytes': 10_000, 'max_image_pixels': 1_000,
                   'max_cloud_bytes': 10_000, 'max_points': 100}}


def config():
    return SensorConfig.from_dict(config_dict(), calibration())


def header(frame, nanos=1_000_000_000):
    return {'frame_id': frame, 'stamp': {'secs': nanos // 1_000_000_000,
                                       'nsecs': nanos % 1_000_000_000}}


def camera(key='CAMERA_1', nanos=1_000_000_000):
    stream = BytesIO()
    Image.new('RGB', (8, 6), (60, 100, 150)).save(stream, 'JPEG')
    return {'header': header(key, nanos), 'format': 'rgb8; jpeg compressed bgr8',
            'data': base64.b64encode(stream.getvalue()).decode('ascii')}


def cloud(nanos=1_000_000_000, big=False, padding=0, values=None):
    values = values or [(10., -2., 1., 255.), (4., 2., 0., 64.)]
    prefix = '>' if big else '<'
    raw = b''.join(struct.pack(prefix + 'ffff', *row) + bytes(4) for row in values) + bytes(padding)
    return {'header': header('lidar', nanos), 'width': len(values), 'height': 1,
        'point_step': 20, 'row_step': len(values) * 20 + padding,
        'is_bigendian': big, 'is_dense': True,
        'fields': [{'name': name, 'offset': i * 4, 'datatype': 7, 'count': 1}
                   for i, name in enumerate(('x', 'y', 'z', 'intensity'))],
        'data': base64.b64encode(raw).decode('ascii')}


def decode(message, **kwargs):
    return decode_pointcloud2(message, max_bytes=kwargs.get('max_bytes', 10_000),
                             max_points=kwargs.get('max_points', 100),
                             intensity_scale=kwargs.get('intensity_scale', 'ros255'))


def fill(sync, nanos=1_000_000_000, mono=2_000_000_000):
    for key in config().cameras:
        sync.push_camera(key, camera(key, nanos), received_monotonic_ns=mono,
                         received_unix_ns=9_000_000_000)
    sync.push_lidar(cloud(nanos), received_monotonic_ns=mono,
                    received_unix_ns=9_000_000_000)


def test_import_has_no_optional_ros_gpu_or_image_library_import():
    code = ('import sys; import morai_reliable.sensors; '
            'assert not any(x in sys.modules for x in ["roslibpy","numpy","PIL","torch"])')
    assert subprocess.run([sys.executable, '-c', code]).returncode == 0


@pytest.mark.parametrize('mutate', [
    lambda c: c.update(extra=True),
    lambda c: c.update(schema_version=True),
    lambda c: c['timing'].update(max_age_s=float('nan')),
    lambda c: c['timing'].update(max_skew_s=-.1),
    lambda c: c['limits'].update(max_points=True),
    lambda c: c['cameras']['CAMERA_1'].update(topic='relative'),
    lambda c: c['cameras']['CAMERA_1'].update(topic='/points'),
    lambda c: c['lidar'].update(point_intensity_scale='auto'),
])
def test_config_rejects_ambiguous_or_nonfinite_values(mutate):
    value = config_dict()
    mutate(value)
    with pytest.raises(ValueError):
        SensorConfig.from_dict(value, calibration())


@pytest.mark.parametrize('big,padding', [(False, 0), (True, 7), (False, 12)])
def test_cloud_endian_point_and_row_padding(big, padding):
    payload, counts = decode(cloud(big=big, padding=padding))
    assert struct.unpack('<ffffffff', payload) == (10., -2., 1., 255., 4., 2., 0., 64.)
    assert counts == {'input_points': 2, 'finite_points': 2, 'discarded_nonfinite': 0}


def test_cloud_organized_rows_and_float64_uint_intensity():
    msg = cloud()
    msg.update(width=1, height=2, point_step=32, row_step=36)
    msg['fields'] = [{'name': name, 'offset': off, 'datatype': dtype, 'count': 1}
                    for name, off, dtype in [('x', 0, 8), ('y', 8, 8), ('z', 16, 8), ('intensity', 24, 2)]]
    row = struct.pack('<dddB', 1., 2., 3., 100) + bytes(11)
    msg['data'] = base64.b64encode(row * 2).decode('ascii')
    payload, counts = decode(msg)
    assert struct.unpack('<ffffffff', payload) == (1., 2., 3., 100.) * 2
    assert counts['finite_points'] == 2


def test_cloud_nonfinite_points_are_explicitly_discarded():
    payload, counts = decode(cloud(values=[(float('nan'), 0., 0., 1.), (1., 2., 3., 4.)]))
    assert len(payload) == 16 and counts['discarded_nonfinite'] == 1
    with pytest.raises(ValueError, match='no finite'):
        decode(cloud(values=[(float('nan'), 0., 0., 1.)]))


@pytest.mark.parametrize('mutate', [
    lambda m: m.update(row_step=1),
    lambda m: m.update(data='NOT base64'),
    lambda m: m.update(is_bigendian=1),
    lambda m: m.update(width=1_000_000_000),
    lambda m: m['fields'][0].update(offset=20),
    lambda m: m['fields'][0].update(count=2),
    lambda m: m['fields'][1].update(offset=0),
    lambda m: m['fields'][0].update(datatype=9),
    lambda m: m['fields'][0].update(name='intensity'),
    lambda m: m['fields'].pop(),
])
def test_cloud_malformed_metadata_is_rejected(mutate):
    msg = cloud()
    mutate(msg)
    with pytest.raises(ValueError):
        decode(msg)


def test_cloud_intensity_is_not_silently_normalized():
    with pytest.raises(ValueError, match='intensity'):
        decode(cloud(), intensity_scale='unit')
    value = cloud(values=[(1., 2., 3., .5)])
    assert struct.unpack('<ffff', decode(value, intensity_scale='unit')[0])[-1] == .5


def test_cloud_zero_width_huge_height_rejected_before_iteration():
    msg = cloud()
    msg.update(width=0, height=10**18, row_step=0, data='')
    with pytest.raises(ValueError, match='width'):
        decode(msg)


@pytest.mark.parametrize('change', ['size', 'pixels', 'format', 'base64', 'bytes'])
def test_checked_jpeg_not_reencoded_and_bad_input_rejected(change):
    msg = camera()
    args = {'expected_size': (8, 6), 'max_bytes': 10_000, 'max_pixels': 1_000}
    original = base64.b64decode(msg['data'])
    assert decode_compressed_image(msg, **args) == original
    if change == 'size': args['expected_size'] = (9, 6)
    if change == 'pixels': args['max_pixels'] = 10
    if change == 'format': msg['format'] = 'png'
    if change == 'base64': msg['data'] = '!'
    if change == 'bytes': args['max_bytes'] = 2
    with pytest.raises(ValueError):
        decode_compressed_image(msg, **args)


def test_truncated_jpeg_with_readable_dimensions_is_rejected():
    msg = camera()
    msg['data'] = base64.b64encode(base64.b64decode(msg['data'])[:-20]).decode('ascii')
    with pytest.raises(ValueError):
        decode_compressed_image(msg, expected_size=(8, 6), max_bytes=10_000, max_pixels=1_000)


def test_complete_bundle_consumes_every_slot_preserves_time_and_new_files(tmp_path):
    sync = LatestSensorBundle(config())
    fill(sync)
    bundle = sync.take(now_monotonic_ns=2_100_000_000)
    assert bundle.acquisition['sec'] == 1
    assert bundle.acquisition['clock_domain'] == 'synthetic_sensor_clock'
    assert bundle.received_stamp['sec'] == 9
    assert bundle.received_stamp['clock_domain'] != bundle.acquisition['clock_domain']
    assert sync.take(now_monotonic_ns=2_100_000_001) is None
    files = bundle.write(tmp_path / 'one')
    assert set(files['cameras']) == set(config().cameras)
    assert (tmp_path / 'one' / files['lidar']['path']).read_bytes() == bundle.points_xyzi_le
    with pytest.raises(FileExistsError):
        bundle.write(tmp_path / 'one')


def test_stale_and_monotonic_backwards_do_not_emit_old_frames():
    sync = LatestSensorBundle(config())
    fill(sync)
    assert sync.take(now_monotonic_ns=3_000_000_000) is None
    assert sync.counts['stale_receipt'] == 5
    fill(sync, nanos=2_000_000_000)
    assert sync.take(now_monotonic_ns=1_000_000_000) is None
    assert sync.counts['receipt_clock_backwards'] == 5


def test_skew_discards_oldest_and_latest_slot_replacement_is_bounded():
    sync = LatestSensorBundle(config())
    fill(sync)
    sync.push_lidar(cloud(1_200_000_000), received_monotonic_ns=2_000_000_000)
    assert len(sync._slots) == 5
    assert sync.take(now_monotonic_ns=2_000_000_000) is None
    assert sync.counts['skew_drop'] == 4
    for key in config().cameras:
        sync.push_camera(key, camera(key, 1_200_000_000), received_monotonic_ns=2_000_000_000)
    assert sync.take(now_monotonic_ns=2_000_000_000) is not None
    assert len(sync.events) <= 128


def test_source_duplicate_zero_future_and_reset_have_explicit_policies():
    sync = LatestSensorBundle(config())
    fill(sync)
    assert not sync.push_lidar(cloud(), received_monotonic_ns=2_000_000_000)
    assert not sync.push_lidar(cloud(0), received_monotonic_ns=2_000_000_000)
    assert not sync.push_lidar(cloud(2_000_000_000), source_now_ns=1_000_000_000)
    assert sync.counts['duplicate_source_stamp'] == 1
    assert sync.counts['zero_source_stamp'] == 1
    assert sync.counts['future_source_stamp'] == 1
    # A detected source-clock reset invalidates other streams from the old epoch.
    assert sync.push_lidar(cloud(500_000_000), received_monotonic_ns=2_000_000_000)
    assert sync._epoch == 1 and len(sync._slots) == 1
    assert sync.take(now_monotonic_ns=2_000_000_000) is None


def test_receipt_mode_never_forges_acquisition_time():
    value = config_dict()
    value['timing']['mode'] = 'receipt_only'
    sync = LatestSensorBundle(SensorConfig.from_dict(value, calibration()))
    fill(sync, nanos=0)
    bundle = sync.take(now_monotonic_ns=2_000_000_000)
    assert bundle.acquisition is None
    assert not bundle.metadata['live_acquisition_qualified']
    assert bundle.synchronization['source'] == 'degraded_receipt_only'


def test_frame_mismatch_is_not_silently_relabelled():
    msg = cloud()
    msg['header']['frame_id'] = 'map'
    with pytest.raises(ValueError, match='frame_id'):
        LatestSensorBundle(config()).push_lidar(msg)


class FakeTopic:
    owned = []

    def __init__(self, ros, name, message_type, queue_length):
        assert queue_length == 1
        self.name, self.message_type, self.unsubscribed = name, message_type, False
        self.owned.append(self)

    def subscribe(self, callback): self.callback = callback
    def unsubscribe(self): self.unsubscribed = True


def test_receiver_owns_only_five_readonly_subscriptions_and_handles_invalid_input():
    FakeTopic.owned = []
    receiver = Ros1SensorReceiver(object(), config(), topic_factory=FakeTopic).start()
    assert len(FakeTopic.owned) == 5
    for index, key in enumerate(config().cameras):
        FakeTopic.owned[index].callback(camera(key))
    FakeTopic.owned[-1].callback(cloud())
    assert receiver.wait_bundle(.01) is not None
    FakeTopic.owned[-1].callback({'bad': 'input'})
    assert receiver.bundles.counts['invalid_input'] == 1
    assert 'detail' in receiver.bundles.events[-1]
    receiver.close()
    assert all(topic.unsubscribed for topic in FakeTopic.owned)
    assert receiver.wait_bundle(.01) is None
    FakeTopic.owned[-1].callback(cloud())
    assert receiver.bundles.counts['accepted'] == 5
    with pytest.raises(ValueError): receiver.wait_bundle(float('nan'))


def test_receiver_keeps_only_latest_raw_message_without_decoding_every_callback():
    FakeTopic.owned = []
    receiver = Ros1SensorReceiver(object(), config(), topic_factory=FakeTopic).start()
    for index in range(50):
        FakeTopic.owned[0].callback(camera('CAMERA_1', 1_000_000_000 + index))
    assert len(receiver._pending) == 1
    assert receiver.transport_counts['replaced_pending_raw'] == 49
    assert not receiver.bundles.counts  # No JPEG decoding on rosbridge callbacks.
    assert receiver.wait_bundle(0) is None  # Consumes latest only, needs other streams.
    assert receiver.bundles.counts['accepted'] == 1
    receiver.close()


def test_receiver_snapshots_callback_metadata_and_discards_old_epoch_during_decode(monkeypatch):
    FakeTopic.owned = []
    receiver = Ros1SensorReceiver(object(), config(), topic_factory=FakeTopic).start()
    messages = []
    for index, key in enumerate(config().cameras):
        message = camera(key)
        FakeTopic.owned[index].callback(message)
        messages.append(message)
    FakeTopic.owned[-1].callback(cloud())
    # External mutation after callback cannot change selected header/field data.
    messages[0]['header']['frame_id'] = 'wrong_after_callback'
    real_push = receiver.bundles.push_camera
    reset = [False]

    def push_with_reset(key, message, **kwargs):
        result = real_push(key, message, **kwargs)
        if not reset[0]:
            reset[0] = True
            FakeTopic.owned[-1].callback(cloud(500_000_000))
        return result

    monkeypatch.setattr(receiver.bundles, 'push_camera', push_with_reset)
    assert receiver.wait_bundle(0) is None
    assert receiver._raw_epoch == 1
    assert receiver.bundles.counts['decode_epoch_changed_flush'] == 1
    assert receiver.bundles.counts['bundle_emitted'] == 0
    receiver.close()


def test_public_epoch_matches_bundle_and_invalidates_inflight_result():
    FakeTopic.owned = []
    receiver = Ros1SensorReceiver(object(), config(), topic_factory=FakeTopic).start()
    for index, key in enumerate(config().cameras):
        FakeTopic.owned[index].callback(camera(key))
    FakeTopic.owned[-1].callback(cloud())
    bundle = receiver.wait_bundle(.01)
    assert bundle.metadata['epoch'] == receiver.epoch == receiver.bundles.epoch == 0
    # Inference has started; a simulator source clock reset arrives meanwhile.
    FakeTopic.owned[-1].callback(cloud(500_000_000))
    assert receiver.epoch != bundle.metadata['epoch']
    assert receiver.epoch == receiver.bundles.epoch == 1
    receiver.close()


def test_close_invalidates_inflight_bundle_and_decode_result(monkeypatch):
    FakeTopic.owned = []
    receiver = Ros1SensorReceiver(object(), config(), topic_factory=FakeTopic).start()
    for index, key in enumerate(config().cameras):
        FakeTopic.owned[index].callback(camera(key))
    FakeTopic.owned[-1].callback(cloud())
    real_push = receiver.bundles.push_camera
    def push_then_close(key, message, **kwargs):
        result = real_push(key, message, **kwargs)
        receiver.close()
        return result
    monkeypatch.setattr(receiver.bundles, 'push_camera', push_then_close)
    assert receiver.wait_bundle(.01) is None
    assert receiver.closed and receiver.epoch > 0
    assert not receiver._pending and not receiver.bundles._slots
    previous = receiver.epoch
    receiver.close()
    assert receiver.epoch == previous


def test_transport_close_sticky_even_after_reconnect_and_invalidates_old_bundle():
    class EventRos:
        def __init__(self): self.handlers = {}
        def on(self, event, callback): self.handlers[event] = callback
        def remove_listener(self, event, callback): self.handlers.pop(event, None)
    ros = EventRos()
    FakeTopic.owned = []
    receiver = Ros1SensorReceiver(ros, config(), topic_factory=FakeTopic).start()
    for index, key in enumerate(config().cameras):
        FakeTopic.owned[index].callback(camera(key))
    FakeTopic.owned[-1].callback(cloud())
    bundle = receiver.wait_bundle(.01)
    ros.handlers['close']('arbitrary_transport_reason', 1006)
    assert receiver.connection_lost and not receiver.closed
    assert receiver.epoch != bundle.metadata['epoch']
    assert receiver.wait_bundle(0) is None
    FakeTopic.owned[-1].callback(cloud(2_000_000_000))
    assert not receiver._pending
    receiver.close()
    assert receiver.closed and receiver.connection_lost and 'close' not in ros.handlers


def profile():
    common = {'commType': 1, 'sensorPeriod': .033, 'cameraFOV': 90,
              'rosConfig': {'handlerType': 0, 'RosMessageOnOff': False, 'frameID': 'old'},
              'udpConfig': {'hostPort': 9999}}
    return {'cameraList': [{'m_SensorUniqueID': i, 'pos': {'x': '1.0'}, 'rot': {'yaw': '0'},
                            'cc': deepcopy(common)} for i in range(1, 5)],
            'Lidar3DList': [{'m_SensorUniqueID': 5, 'lc': deepcopy(common)}],
            'GPSList': [{'leave': 'unchanged'}], 'CaptureOptions': {'native': True}}


def test_profile_changes_only_five_transport_configurations():
    original = profile()
    frozen = deepcopy(original)
    output = derive_ros_sensor_profile(original, '192.168.1.8', 9099)
    assert original == frozen
    assert output['GPSList'] == original['GPSList']
    assert output['CaptureOptions'] == original['CaptureOptions']
    for before, after in zip(original['cameraList'], output['cameraList']):
        assert before['pos'] == after['pos'] and before['rot'] == after['rot']
        assert before['cc']['sensorPeriod'] == after['cc']['sensorPeriod']
        assert before['cc']['udpConfig'] == after['cc']['udpConfig']
        assert after['cc']['commType'] == 3 and after['cc']['rosConfig']['RosMessageOnOff'] is True
        assert after['cc']['rosConfig']['RosBridgeServerUrl'] == 'ws://192.168.1.8:9099'
    assert output['Lidar3DList'][0]['lc']['rosConfig']['frameID'] == 'lidar'


@pytest.mark.parametrize('host,port', [('ws://host', 9090), ('bad host', 9090), ('host', True), ('host', 0)])
def test_profile_rejects_ambiguous_endpoints(host, port):
    with pytest.raises(ValueError): derive_ros_sensor_profile(profile(), host, port)


def test_profile_ipv6_and_invalid_sensor_ids():
    assert derive_ros_sensor_profile(profile(), '::1')['cameraList'][0]['cc']['rosConfig']['RosBridgeServerUrl'] == 'ws://[::1]:9090'
    value = profile()
    value['cameraList'][0]['m_SensorUniqueID'] = 2
    with pytest.raises(ValueError): derive_ros_sensor_profile(value)


def test_prepare_sensors_cli_new_file_only_and_source_unchanged(tmp_path, capsys):
    template, output = tmp_path / 'native_sensor.json', tmp_path / 'new' / 'ros_sensor.json'
    source = json.dumps(profile()).encode()
    template.write_bytes(source)
    command = ['prepare-sensors', '--template', str(template), '--output', str(output),
               '--host', '192.168.2.10', '--port', '9099']
    assert main(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['sensors'] == str(output) and 'Offline' in report['note']
    document = json.loads(output.read_bytes())
    assert document['cameraList'][0]['cc']['rosConfig']['RosBridgeIP'] == '192.168.2.10'
    assert document['cameraList'][0]['cc']['sensorPeriod'] == profile()['cameraList'][0]['cc']['sensorPeriod']
    assert template.read_bytes() == source
    frozen_output = output.read_bytes()
    assert main(command) == 2
    assert 'FileExistsError' in capsys.readouterr().err
    assert output.read_bytes() == frozen_output
    assert main(['prepare-sensors', '--template', str(template), '--output', str(template)]) == 2
    assert template.read_bytes() == source


def test_prepare_sensors_cli_invalid_source_creates_no_output(tmp_path, capsys):
    template, output = tmp_path / 'bad.json', tmp_path / 'not_created.json'
    template.write_text('{}')
    assert main(['prepare-sensors', '--template', str(template), '--output', str(output)]) == 2
    assert not output.exists()
    assert 'four cameras' in capsys.readouterr().err
