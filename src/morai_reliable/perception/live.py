"""Read-only ROS1 sensors -> persistent model -> JSON detection topic.

No Ego command, gear, route, scenario, tracker or planner is implemented. The
output is an explicitly unqualified-for-control interchange topic until the
application independently reviews the complete sensing/consumer boundary.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
import uuid

from morai_reliable.sensors.bundle import SensorConfig
from morai_reliable.sensors.ros1 import Ros1SensorReceiver
from .online_policy import EgoFilterPolicy, check_output_freshness, filter_ego_detections, filter_xyzi_bytes
from .worker import OwnedJsonlWorker


def _keys(value, fields, name, optional=()):
    if (not isinstance(value, dict) or not set(fields) <= set(value) or
            set(value) - set(fields) - set(optional)):
        raise ValueError(name + ' requires: ' + ', '.join(sorted(fields)) +
                         ('; optional: ' + ', '.join(sorted(optional)) if optional else ''))


def _seconds(value, name, zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value) or
            value < 0 or (not zero and value == 0)):
        raise ValueError(name + ' must be a finite ' + ('nonnegative' if zero else 'positive') + ' duration')
    return float(value)


def _json(path):
    path = Path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= 4 * 1024 * 1024:
        raise ValueError('Configuration must be a nonempty file within 4 MiB: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def _path(base, value):
    if not isinstance(value, str) or not value:
        raise ValueError('Configured paths must be nonempty strings')
    return (base / Path(value).expanduser()).resolve()


def _calibration_geometry(calibration):
    """Check basic finite pinhole/rigid structure, never physical correctness."""
    for name in calibration.get('camera_order', []):
        item = calibration.get('cameras', {}).get(name, {})
        values = []
        for key, size in (('cam2img', 3), ('lidar2cam', 4)):
            matrix = item.get(key)
            if (not isinstance(matrix, list) or len(matrix) != size or
                    any(not isinstance(row, list) or len(row) != size for row in matrix)):
                raise ValueError(name + '.' + key + ' has incorrect matrix shape')
            if any(type(v) not in (int, float) or not math.isfinite(v) for row in matrix for v in row):
                raise ValueError(name + '.' + key + ' requires finite numeric values')
            values.append(matrix)
        intrinsic, transform = values
        if intrinsic[0][0] <= 0 or intrinsic[1][1] <= 0 or intrinsic[2] != [0, 0, 1]:
            raise ValueError(name + ' requires positive-focal pinhole intrinsics')
        if transform[3] != [0, 0, 0, 1]:
            raise ValueError(name + ' requires homogeneous lidar2cam')
        r = [row[:3] for row in transform[:3]]
        if any(abs(sum(r[k][a] * r[k][b] for k in range(3)) - float(a == b)) > 1e-4
               for a in range(3) for b in range(3)):
            raise ValueError(name + ' lidar2cam rotation must be orthonormal')
        det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
               - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
               + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
        if abs(det - 1.) > 1e-4:
            raise ValueError(name + ' lidar2cam must be a proper rotation')


def load_live_config(path):
    """Validate/resolve config only; no ROS, GPU, subprocess or output writes."""
    path = Path(path).expanduser().resolve()
    raw = _json(path)
    _keys(raw, {'schema_version', 'rosbridge', 'calibration_file', 'sensors_file',
                'worker', 'output', 'online_policy'}, 'live config')
    if type(raw['schema_version']) is not int or raw['schema_version'] != 1:
        raise ValueError('Unsupported live config schema_version')
    bridge = raw['rosbridge']
    _keys(bridge, {'host', 'port', 'timeout_s'}, 'rosbridge')
    if not isinstance(bridge['host'], str) or not bridge['host'].strip():
        raise ValueError('rosbridge.host must be nonempty')
    if type(bridge['port']) is not int or not 1 <= bridge['port'] <= 65535:
        raise ValueError('rosbridge.port must be in 1..65535')
    _seconds(bridge['timeout_s'], 'rosbridge.timeout_s')
    calibration_file = _path(path.parent, raw['calibration_file'])
    sensors_file = _path(path.parent, raw['sensors_file'])
    calibration = _json(calibration_file)
    sensor_config = SensorConfig.from_dict(_json(sensors_file), calibration)
    _calibration_geometry(calibration)
    if sensor_config.timing['mode'] != 'source_header':
        raise ValueError('Live inference requires declared source_header provenance; receipt_only is diagnostic')
    worker = raw['worker']
    _keys(worker, {'command', 'bundle_root', 'startup_timeout_s', 'request_timeout_s'}, 'worker')
    _seconds(worker['startup_timeout_s'], 'worker.startup_timeout_s')
    _seconds(worker['request_timeout_s'], 'worker.request_timeout_s')
    bundle_root = _path(path.parent, worker['bundle_root'])
    output = raw['output']
    _keys(output, {'topic', 'status_topic', 'frame_id', 'max_receipt_age_s', 'no_bundle_timeout_s'},
          'output', optional={'warn_receipt_age_s'})
    for name in ('topic', 'status_topic'):
        if not isinstance(output[name], str) or not output[name].startswith('/') or ' ' in output[name]:
            raise ValueError('output.' + name + ' must be an absolute ROS topic')
    input_topics = [sensor_config.lidar['topic']] + [c['topic'] for c in sensor_config.cameras.values()]
    if output['topic'] == output['status_topic'] or any(output[k] in input_topics for k in ('topic', 'status_topic')):
        raise ValueError('Output/status topics must be distinct from each other and all sensor inputs')
    if output['frame_id'] != sensor_config.lidar['frame_id']:
        raise ValueError('Output frame_id must be the actual configured native LiDAR frame')
    _seconds(output['max_receipt_age_s'], 'output.max_receipt_age_s')
    warning_age = output.get('warn_receipt_age_s')
    if warning_age is not None:
        _seconds(warning_age, 'output.warn_receipt_age_s')
        if warning_age >= output['max_receipt_age_s']:
            raise ValueError('output.warn_receipt_age_s must be below output.max_receipt_age_s')
    _seconds(output['no_bundle_timeout_s'], 'output.no_bundle_timeout_s')
    _keys(raw['online_policy'], {'ego_filter'}, 'online_policy')
    ego_policy = EgoFilterPolicy.from_config(raw['online_policy']['ego_filter'])
    calibration_sha256 = hashlib.sha256(calibration_file.read_bytes()).hexdigest()
    ego_policy.verify_setup(frame_id=output['frame_id'], calibration_sha256=calibration_sha256)
    argv = worker['command']
    if (not isinstance(argv, list) or not argv or
            not all(isinstance(v, str) and v and '\0' not in v for v in argv)):
        raise ValueError('worker.command must be a nonempty argv list, not a shell string')
    substitutions = {'bundle_root': str(bundle_root), 'calibration': str(calibration_file),
                     'frame_id': output['frame_id']}
    command = []
    for value in argv:
        unknown = set(re.findall(r'\{([A-Za-z_]\w*)\}', value)) - set(substitutions)
        if unknown:
            raise ValueError('Unknown worker argv placeholders: ' + ', '.join(sorted(unknown)))
        for key, replacement in substitutions.items():
            value = value.replace('{' + key + '}', replacement)
        command.append(value)
    return {'source_path': path, 'raw': raw, 'rosbridge': dict(bridge),
            'calibration_file': calibration_file, 'calibration_sha256': calibration_sha256,
            'sensor_config': sensor_config, 'worker': dict(worker), 'command': command,
            'bundle_root': bundle_root, 'output': dict(output), 'ego_policy': ego_policy}


class _DurationReached(Exception):
    pass


def run_live(config_path, output_dir, duration_s=0, max_frames=0, *, dependencies=None):
    """Run until duration/published-count/Ctrl-C; return a persisted summary.

    ``dependencies`` may supply ros_factory, receiver_factory, worker_factory
    and topic_factory for CPU/mock tests. No injected component is represented
    as connected/GPU evidence. Duration starts after worker.ready, includes a
    cold first request, and can cancel an in-flight request. max_frames counts
    publish calls, not confirmed subscriber receipt or detector correctness.
    """
    _seconds(duration_s, 'duration_s', zero=True)
    if type(max_frames) is not int or max_frames < 0:
        raise ValueError('max_frames must be a nonnegative integer')
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    deps = dependencies or {}
    config, ros, receiver, worker, topics, pool, session = None, None, None, None, [], None, None
    counts = {'submitted_frames': 0, 'published_frames': 0, 'dropped_frames': 0,
              'ego_points_removed': 0, 'ego_boxes_removed': 0,
              'published_with_age_warning': 0}
    summary = {'schema_version': 1, 'status': 'error', 'control_qualified': False,
               'config_path': str(Path(config_path).expanduser().resolve()), 'counts': counts,
               'verification': 'execution_evidence_only_not_a_driving_or_accuracy_result'}
    events = (output_dir / 'events.jsonl').open('x', encoding='utf-8')
    packets = (output_dir / 'packets.jsonl').open('x', encoding='utf-8')
    status_topic, last_status, run_started = None, [0.], None
    last_warning, latest_receipt_age = [float('-inf')], [None]
    latency_policy = {}

    def event(name, **details):
        value = dict(schema_version=1, event=name, monotonic_s=time.monotonic(), **details)
        events.write(json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n')
        events.flush()
        return value

    def connected():
        if ros is None or not ros.is_connected:
            raise RuntimeError('ROS connection is not active; old-epoch output is not reused')
        if receiver is not None and receiver.connection_lost:
            raise RuntimeError('ROS connection was lost in this receiver session; restart explicitly instead of auto-resuming')
        if receiver is not None and receiver.closed:
            raise RuntimeError('Sensor receiver is closed; old-epoch output is not reused')

    def qualify_output(packet, bundle):
        connected()
        return check_output_freshness(packet, expected_acquisition=bundle.acquisition,
            expected_frame_id=config['output']['frame_id'], submitted_epoch=bundle.metadata['epoch'],
            current_epoch=receiver.epoch,
            bundle_received_monotonic_s=min(bundle.receipt_monotonic_ns.values()) / 1e9,
            now_monotonic_s=time.monotonic(), max_receipt_age_s=config['output']['max_receipt_age_s'],
            warn_receipt_age_s=config['output'].get('warn_receipt_age_s'))

    def latency_notice(freshness, request_id, published):
        """Log every delayed result, with bounded terminal warnings (no packet rewrite)."""
        latest_receipt_age[0] = freshness.receipt_age_s
        hard_expired = freshness.reason == 'bundle_receipt_expired'
        if not hard_expired and not freshness.warning:
            return
        event('latency_warning' if published else 'latency_expired',
              request_id=request_id, receipt_age_s=freshness.receipt_age_s,
              published=published, latency_policy=latency_policy)
        now = time.monotonic()
        if now - last_warning[0] >= 1.:
            last_warning[0] = now
            print('[perception] WARN input age {:.3f}s: {}; warning={}, hard={:.3f}s. '
                  'Age is local input receipt to output check, not GPU-only latency.'.format(
                      freshness.receipt_age_s,
                      'publishing delayed result' if published else 'dropping this result; runner continues',
                      latency_policy.get('warn_receipt_age_s'), latency_policy['max_receipt_age_s']),
                  file=sys.stderr, flush=True)

    def drop_output(freshness, request_id):
        counts['dropped_frames'] += 1
        latency_notice(freshness, request_id, published=False)
        event('output_dropped', request_id=request_id, reason=freshness.reason,
              receipt_age_s=freshness.receipt_age_s)

    def status(state, force=False):
        now = time.monotonic()
        if not force and now - last_status[0] < 1.:
            return
        last_status[0] = now
        value = event('status', state=state, counts=dict(counts), control_qualified=False,
                      ego_filter_enabled=bool(config and config['ego_policy'].enabled),
                      latency_policy=latency_policy, latest_receipt_age_s=latest_receipt_age[0])
        if status_topic is not None and ros is not None and ros.is_connected:
            status_topic.publish({'data': json.dumps(value, allow_nan=False, separators=(',', ':'))})

    def await_future(future, state, enforce_duration=False):
        while not future.done():
            connected()
            status(state)
            if enforce_duration and duration_s and time.monotonic() - run_started >= duration_s:
                worker.close()  # Stop owned reader/model before removing its bundle files.
                raise _DurationReached()
            time.sleep(.05)
        return future.result()

    try:
        config = load_live_config(config_path)
        latency_policy.update(warn_receipt_age_s=config['output'].get('warn_receipt_age_s'),
                              max_receipt_age_s=config['output']['max_receipt_age_s'])
        summary.update(calibration_sha256=config['calibration_sha256'],
                       frame_id=config['output']['frame_id'],
                       acquisition_clock_domain=config['sensor_config'].timing['clock_domain'],
                       acquisition_provenance=config['sensor_config'].timing['source'],
                       acquisition_exposure_time_verified=False,
                       ego_filter_enabled=config['ego_policy'].enabled,
                       latency_policy=latency_policy)
        event('latency_policy', **latency_policy,
              note='Editable host-receipt budgets, not a universal driving-safety deadline')
        (output_dir / 'config.json').write_text(json.dumps(config['raw'], indent=2) + '\n', encoding='utf-8')
        if 'ros_factory' in deps:
            ros = deps['ros_factory'](config['rosbridge'])
        else:
            import roslibpy
            ros = roslibpy.Ros(host=config['rosbridge']['host'], port=config['rosbridge']['port'])
        ros.run(timeout=config['rosbridge']['timeout_s'])
        connected()
        factory = deps.get('topic_factory')
        if factory is None:
            import roslibpy
            factory = roslibpy.Topic
        for name in ('topic', 'status_topic'):
            topic = factory(ros, config['output'][name], 'std_msgs/String', latch=False, queue_size=1)
            topics.append(topic)
            topic.advertise()
        packet_topic, status_topic = topics
        receiver = deps.get('receiver_factory', Ros1SensorReceiver)(ros, config['sensor_config'])
        receiver.start()
        root = config['bundle_root']
        root.mkdir(parents=True, exist_ok=True)
        session = root / ('live_session_' + uuid.uuid4().hex)
        session.mkdir(exist_ok=False)
        worker = deps.get('worker_factory', OwnedJsonlWorker)(
            config['command'], output_dir / 'worker.stderr.log',
            startup_timeout_s=config['worker']['startup_timeout_s'],
            request_timeout_s=config['worker']['request_timeout_s'])
        pool = ThreadPoolExecutor(max_workers=1)
        ready = await_future(pool.submit(worker.start, expected_frame_id=config['output']['frame_id'],
                                        expected_calibration_sha256=config['calibration_sha256']), 'model_starting')
        event('model_ready', record=ready, note='constructed_not_a_warm_CUDA_guarantee')
        run_started = time.monotonic()
        wait_started = run_started
        while True:
            if duration_s and time.monotonic() - run_started >= duration_s:
                break
            if max_frames and counts['published_frames'] >= max_frames:
                break
            connected()
            status('waiting_for_fresh_bundle')
            bundle = receiver.wait_bundle(.2)
            connected()  # wait_bundle can overlap transport loss/receiver closure.
            if bundle is None:
                if time.monotonic() - wait_started > config['output']['no_bundle_timeout_s']:
                    raise RuntimeError('No qualified sensor bundle before no_bundle_timeout_s')
                continue
            wait_started = time.monotonic()
            if bundle.metadata['epoch'] != receiver.epoch:
                counts['dropped_frames'] += 1
                event('bundle_dropped', reason='connection_epoch_changed_before_inference')
                continue
            if bundle.acquisition is None or bundle.metadata.get('timing_mode') != 'source_header':
                raise RuntimeError('Bundle has no declared sensor-header acquisition provenance')
            points, removed_points = filter_xyzi_bytes(bundle.points_xyzi_le, config['ego_policy'],
                frame_id=bundle.frame_id, calibration_sha256=config['calibration_sha256'])
            if not points:
                raise RuntimeError('Configured ego footprint removed every point; inspect the setup')
            counts['ego_points_removed'] += removed_points
            number = counts['submitted_frames'] + 1
            request_id = session.name + '_{:08d}'.format(number)
            frame = session / ('frame_{:08d}'.format(number))
            files = replace(bundle, points_xyzi_le=points).write(frame)
            prefix = frame.relative_to(root)
            request = {'schema_version': 1, 'request_id': request_id, 'sample_id': request_id,
                       'execution_mode': 'live', 'frame_id': bundle.frame_id,
                       'acquisition': deepcopy(bundle.acquisition),
                       'synchronization': deepcopy(bundle.synchronization),
                       'calibration_sha256': config['calibration_sha256'],
                       'cameras': {key: str(prefix / name) for key, name in files['cameras'].items()},
                       'lidar': dict(files['lidar'], path=str(prefix / files['lidar']['path']))}
            counts['submitted_frames'] += 1
            model_future = None
            try:
                model_future = pool.submit(worker.request, request)
                packet = await_future(model_future, 'inference', enforce_duration=True)
                freshness = qualify_output(packet, bundle)
                if not freshness.usable:
                    drop_output(freshness, request_id)
                    continue
                packet, removed_boxes = filter_ego_detections(packet, config['ego_policy'],
                                                              calibration_sha256=config['calibration_sha256'])
                counts['ego_boxes_removed'] += removed_boxes
                line = json.dumps(packet, allow_nan=False, separators=(',', ':'))
                # Filtering/serialization can overlap a reset or consume the
                # remaining age allowance. Requalify immediately before send.
                freshness = qualify_output(packet, bundle)
                if not freshness.usable:
                    drop_output(freshness, request_id)
                    continue
                connected()
                packet_topic.publish({'data': line})
                counts['published_frames'] += 1
                if freshness.warning:
                    counts['published_with_age_warning'] += 1
                latency_notice(freshness, request_id, published=True)
                packets.write(line + '\n')
                packets.flush()
                event('packet_published', request_id=request_id, receipt_age_s=freshness.receipt_age_s,
                      age_warning=freshness.warning,
                      removed_points=removed_points, removed_boxes=removed_boxes,
                      detections=len(packet['detections']))
                status('streaming_delayed' if freshness.warning else 'streaming', force=freshness.warning)
            finally:
                # An interrupted/disconnected inference must be stopped before
                # deleting files that its worker may still be reading.
                if model_future is not None and not model_future.done():
                    worker.close()
                # Only the current uniquely owned frame directory is removed.
                shutil.rmtree(str(frame))
                wait_started = time.monotonic()  # Do not count model runtime as sensor waiting.
        summary['status'] = 'complete'
    except _DurationReached:
        summary['status'] = 'complete'
        summary['stop_reason'] = 'duration_elapsed_during_inference'
    except KeyboardInterrupt:
        summary['status'] = 'interrupted'
        event('interrupted')
    except Exception as error:
        summary['error'] = {'type': type(error).__name__, 'message': str(error)}
        event('error', **summary['error'])
    finally:
        cleanup_errors = []
        for name, component in (('worker', worker), ('receiver', receiver)):
            if component is not None:
                try:
                    component.close()
                except Exception as error:
                    cleanup_errors.append(name + ': ' + str(error))
        if pool is not None:
            pool.shutdown(wait=True)
        for topic in reversed(topics):
            try:
                topic.unadvertise()
            except Exception as error:
                cleanup_errors.append('topic: ' + str(error))
        if ros is not None:
            try:
                ros.close(timeout=2.)
            except Exception as error:
                cleanup_errors.append('ROS connection: ' + str(error))
        if session is not None:
            try:
                shutil.rmtree(str(session))
            except Exception as error:
                cleanup_errors.append('owned bundle session: ' + str(error))
        if cleanup_errors:
            summary['cleanup_errors'] = cleanup_errors
            summary['status'] = 'error'
        summary['elapsed_after_worker_ready_s'] = None if run_started is None else time.monotonic() - run_started
        event('finished', status=summary['status'], counts=dict(counts))
        events.close()
        packets.close()
        (output_dir / 'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--duration', type=float, default=0.)
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.check_only:
            config = load_live_config(args.config)
            print(json.dumps({'status': 'config_checked', 'frame_id': config['output']['frame_id'],
                              'calibration_sha256': config['calibration_sha256'],
                              'ego_filter_enabled': config['ego_policy'].enabled,
                              'latency_policy': {
                                  'warn_receipt_age_s': config['output'].get('warn_receipt_age_s'),
                                  'max_receipt_age_s': config['output']['max_receipt_age_s']},
                              'control_qualified': False}))
            return 0
        if args.output is None:
            parser.error('--output is required unless --check-only is used')
        result = run_live(args.config, args.output, duration_s=args.duration, max_frames=args.max_frames)
        print(json.dumps(result, allow_nan=False))
        return {'complete': 0, 'interrupted': 130}.get(result['status'], 2)
    except (ValueError, OSError) as error:
        print(json.dumps({'status': 'error', 'error': str(error)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
