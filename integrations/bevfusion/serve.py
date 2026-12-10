#!/usr/bin/env python3
"""Persistent, sequential BEVFusion stdio adapter; no ROS or control publisher.

Each request names an immutable synchronized four-JPEG/XYZI bundle below a
read-only allowed data root. The caller supplies acquisition time, clock
provenance and calibration identity. This adapter never substitutes its clock
for acquisition time. Send one request, wait for its response, then send another.
It has no application-level request queue, network listener or sensor syncer.
"""

import argparse
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / 'src'))
from morai_reliable.perception import from_bevfusion, timestamp


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' must be a nonempty string')


def _read_regular(root, relative, limit):
    """Read a bounded regular file through no-symlink, root-relative dir FDs.

    Linux is the supported CUDA host. Checking only Path.resolve() would leave
    a parent-symlink race between validation and opening the sensor file.
    """
    _text(relative, 'sensor path')
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Sensor paths must stay relative to the allowed data root')
    directory = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[:-1]:
            next_directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                     dir_fd=directory)
            os.close(directory)
            directory = next_directory
        fd = os.open(path.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise ValueError('Sensor file must be regular, nonempty and within its byte limit')
            data = stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError('Sensor file grew beyond its byte limit')
            return data
    finally:
        os.close(directory)


@contextmanager
def library_logs_to_stderr(log_stream):
    """Keep Python and native library stdout away from machine responses."""
    saved_fd = None
    try:
        try:
            sys.stdout.flush()
            log_stream.flush()
            stdout_fd, log_fd = sys.stdout.fileno(), log_stream.fileno()
            saved_fd = os.dup(stdout_fd)
            os.dup2(log_fd, stdout_fd)
        except (AttributeError, OSError, io.UnsupportedOperation):
            if saved_fd is not None:
                os.close(saved_fd)
                saved_fd = None
        with redirect_stdout(log_stream):
            yield
    finally:
        if saved_fd is not None:
            log_stream.flush()
            os.dup2(saved_fd, stdout_fd)
            os.close(saved_fd)


class ReferenceRuntime:
    """Load once; reuse the included dataset parser, test pipeline and model."""

    def __init__(self, args):
        reference = _module('morai_bevfusion_serve_reference', ROOT / 'run.py')
        argv = ['infer', '--data-root', str(args.data_root), '--checkpoint', str(args.checkpoint),
                '--config', str(args.config), '--device', args.device, '--workers', '0',
                '--thresholds'] + [str(value) for value in args.thresholds]
        argv += ['--nms-iou', str(args.nms_iou)]
        for name in ('amp', 'parallel_camera', 'head_sdpa', 'head_cache'):
            if getattr(args, name):
                argv.append('--' + name.replace('_', '-'))
        if args.camera_engine:
            argv += ['--camera-engine', str(args.camera_engine),
                     '--camera-metadata', str(args.camera_metadata)]
        self.args = reference.parser().parse_args(argv)
        self.cfg = reference.configure(self.args)
        self.model, self.owners = reference.load_model(self.cfg, self.args)
        self.reference = reference
        from mmengine.dataset import Compose, pseudo_collate
        from mmdet3d.registry import DATASETS
        dataset = deepcopy(dict(self.cfg.test_dataloader.dataset))
        dataset.update(ann_file='', pipeline=[], data_prefix={'pts': '', 'img': ''},
                       lazy_init=True, test_mode=True, load_eval_anns=False, serialize_data=False)
        self.dataset = DATASETS.build(dataset)
        self.pipeline = Compose(self.cfg.test_pipeline)
        self.collate = pseudo_collate

    def infer(self, info):
        import torch
        parsed = self.dataset.parse_data_info(info)
        parsed['box_type_3d'] = self.dataset.box_type_3d
        parsed['box_mode_3d'] = self.dataset.box_mode_3d
        prepared = self.pipeline(parsed)
        if prepared is None:
            raise ValueError('Reference test pipeline rejected this input bundle')
        batch = self.collate([prepared])
        with torch.inference_mode(), torch.autocast(
                device_type=torch.device(self.args.device).type,
                enabled=self.args.amp and self.args.device.startswith('cuda')):
            samples = self.model.test_step(batch)
        if len(samples) != 1:
            raise RuntimeError('Single-frame model returned an unexpected batch size')
        return self.reference.detection_row(samples[0], self.args)


class BundleAdapter:
    """Validate/snapshot one request, infer once, then remove temporary inputs."""

    def __init__(self, data_root, calibration_path, frame_id, runtime, *,
                 max_points=2_000_000, max_image_bytes=16 * 1024 * 1024):
        _text(frame_id, 'frame_id')
        if (type(max_points) is not int or type(max_image_bytes) is not int or
                max_points < 1 or max_image_bytes < 1):
            raise ValueError('Input limits must be positive')
        self.root = Path(data_root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('Allowed data root must be a directory')
        calibration_bytes = Path(calibration_path).read_bytes()
        calibration = json.loads(calibration_bytes)
        helper = _module('morai_bevfusion_serve_preparation', ROOT / 'prepare_dataset.py')
        self.cameras = helper.calibration_contract(calibration)
        if any(c['width'] * c['height'] > 16_000_000 for c in self.cameras.values()):
            raise ValueError('Native calibration exceeds the 16-million-pixel per-camera input bound')
        self.calibration_sha256 = hashlib.sha256(calibration_bytes).hexdigest()
        self.frame_id, self.runtime = frame_id, runtime
        self.max_points, self.max_image_bytes = max_points, max_image_bytes
        self.normalize_points = helper.normalize_points
        self.clock_domain = 'adapter_monotonic_' + uuid.uuid4().hex

    def clock(self, source):
        now = time.monotonic_ns()
        return timestamp(now // 1_000_000_000, now % 1_000_000_000,
                         clock_domain=self.clock_domain, source=source)

    def validate_request(self, request):
        expected = {'schema_version', 'request_id', 'sample_id', 'execution_mode', 'frame_id',
                    'acquisition', 'synchronization', 'calibration_sha256', 'cameras', 'lidar'}
        if not isinstance(request, dict) or set(request) != expected:
            raise ValueError('Expected the complete v1 sensor-bundle request fields')
        if type(request['schema_version']) is not int or request['schema_version'] != 1:
            raise ValueError('Unsupported sensor-bundle schema_version')
        _text(request['request_id'], 'request_id')
        _text(request['sample_id'], 'sample_id')
        if request['frame_id'] != self.frame_id:
            raise ValueError('Request frame_id differs from the configured calibration frame')
        if request['calibration_sha256'] != self.calibration_sha256:
            raise ValueError('Request calibration_sha256 differs from the loaded calibration bytes')
        sync = request['synchronization']
        if (not isinstance(sync, dict) or set(sync) != {'policy', 'source'} or
                sync.get('policy') != 'caller_verified_bundle'):
            raise ValueError('Caller must explicitly identify its synchronized-bundle policy')
        _text(sync['source'], 'synchronization.source')
        if not isinstance(request['cameras'], dict) or set(request['cameras']) != set(self.cameras):
            raise ValueError('Exactly the four calibrated camera keys are required')
        lidar = request['lidar']
        if (not isinstance(lidar, dict) or set(lidar) != {'path', 'format', 'point_intensity_scale'} or
                lidar['format'] != 'float32_xyzi_le' or lidar['point_intensity_scale'] not in ('unit', 'ros255')):
            raise ValueError('LiDAR requires float32_xyzi_le and explicit unit or ros255 intensity scale')
        # Validate acquisition metadata and declared execution mode before I/O.
        empty = dict(sample_idx=request['sample_id'], frame='lidar', box_origin='geometric_center',
                     box_order=['cx', 'cy', 'cz', 'length', 'width', 'height', 'yaw_rad'],
                     boxes=[], labels=[], scores=[], classes=['vehicle', 'pedestrian', 'obstacle'])
        from_bevfusion(empty, frame_id=self.frame_id, acquisition_stamp=request['acquisition'],
                       execution_mode=request['execution_mode'])

    def handle(self, request, *, received_stamp=None):
        self.validate_request(request)
        received_stamp = received_stamp if received_stamp is not None else self.clock('serve_request_received')
        started = self.clock('serve_processing_started')
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix='morai-bevf-bundle-') as temp:
            folder, images = Path(temp), {}
            for index, (key, calibration) in enumerate(self.cameras.items()):
                payload = _read_regular(self.root, request['cameras'][key], self.max_image_bytes)
                with Image.open(io.BytesIO(payload)) as image:
                    if image.format != 'JPEG' or image.mode != 'RGB' or image.size != (calibration['width'], calibration['height']):
                        raise ValueError('Native RGB JPEG dimensions must match the loaded calibration')
                    image.load()
                destination = folder / ('camera_{}.jpg'.format(index))
                destination.write_bytes(payload)
                images[key] = dict(deepcopy(calibration), img_path=str(destination))
            payload = _read_regular(self.root, request['lidar']['path'], self.max_points * 16)
            if len(payload) % 16:
                raise ValueError('LiDAR file must contain complete float32 XYZI records')
            raw, points = folder / 'raw_points.bin', folder / 'points.bin'
            raw.write_bytes(payload)
            self.normalize_points(raw, points, request['lidar']['point_intensity_scale'])
            info = dict(sample_idx=request['sample_id'], scene_id=request['sample_id'],
                        lidar_points=dict(lidar_path=str(points), num_pts_feats=4),
                        images=images, instances=[])
            try:
                row = self.runtime.infer(info)
            except Exception as error:
                raise RuntimeError('Reference inference failed: {}'.format(error)) from error
        if row.get('sample_idx') != request['sample_id']:
            raise RuntimeError('Model output sample_idx does not match the current request')
        finished = self.clock('serve_processing_finished')
        try:
            return from_bevfusion(row, frame_id=self.frame_id, acquisition_stamp=request['acquisition'],
                                  execution_mode=request['execution_mode'], producer='bevfusion_stdio_reference_v1',
                                  received_stamp=received_stamp, processing_started_stamp=started,
                                  processing_finished_stamp=finished)
        except ValueError as error:
            raise RuntimeError('Reference model output violates the packet contract: {}'.format(error)) from error


def serve_stream(adapter, inp, out, log, *, max_line_bytes=65536):
    """One response per nonblank request; no read-ahead or retry queue.

    Validation failures return an error and allow another request. A runtime
    failure returns an error and exits: callers must not silently reuse old
    detections after an inference failure. EOF is a clean shutdown.
    """
    if max_line_bytes < 1:
        raise ValueError('max_line_bytes must be positive')
    while True:
        line = inp.readline(max_line_bytes + 1)
        if not line:
            return 0
        if len(line) <= max_line_bytes and not line.strip():
            continue
        request, request_id, fatal = None, None, False
        received = adapter.clock('serve_request_read')
        try:
            if len(line) > max_line_bytes:
                while not line.endswith(b'\n'):
                    line = inp.readline(max_line_bytes + 1)
                    if not line:
                        break
                raise ValueError('Request exceeds max_line_bytes')
            request = json.loads(line.decode('utf-8'))
            if isinstance(request, dict) and isinstance(request.get('request_id'), str):
                request_id = request['request_id']
            with library_logs_to_stderr(log):
                packet = adapter.handle(request, received_stamp=received)
            response = {'schema_version': 1, 'request_id': request_id, 'status': 'ok', 'packet': packet}
        except Exception as error:
            fatal = not isinstance(error, (ValueError, OSError, KeyError))
            response = {'schema_version': 1, 'request_id': request_id, 'status': 'error',
                        'error': {'type': type(error).__name__, 'message': str(error)}}
            print('request_error fatal={}: {}'.format(fatal, error), file=log, flush=True)
        out.write(json.dumps(response, allow_nan=False, separators=(',', ':')) + '\n')
        out.flush()
        if fatal:
            return 2


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True, help='Allowed immutable input bundle root (mount read-only)')
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--frame-id', required=True, help='Actual calibrated native LiDAR frame name')
    p.add_argument('--checkpoint', type=Path, required=True, help='Trusted local compatible checkpoint')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/morai_reference.py')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--thresholds', type=float, nargs=3, default=(.4, .1, .1))
    p.add_argument('--nms-iou', type=float, default=.5)
    p.add_argument('--parallel-camera', action='store_true')
    p.add_argument('--head-sdpa', action='store_true')
    p.add_argument('--head-cache', action='store_true')
    p.add_argument('--camera-engine', type=Path)
    p.add_argument('--camera-metadata', type=Path)
    p.add_argument('--max-points', type=int, default=2_000_000)
    p.add_argument('--max-image-bytes', type=int, default=16 * 1024 * 1024)
    p.add_argument('--max-line-bytes', type=int, default=65536)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if not args.checkpoint.is_file():
            raise ValueError('Provide a trusted local checkpoint; no automatic download')
        if any(not 0 <= v <= 1 for v in args.thresholds) or not 0 <= args.nms_iou <= 1:
            raise ValueError('Thresholds and NMS IoU must lie in [0,1]')
        if args.camera_engine and (not args.camera_metadata or not args.parallel_camera or not args.amp):
            raise ValueError('Camera TRT requires --camera-metadata --parallel-camera --amp')
        if min(args.max_points, args.max_image_bytes, args.max_line_bytes) < 1:
            raise ValueError('Input limits must be positive')
        with library_logs_to_stderr(sys.stderr):
            adapter = BundleAdapter(args.data_root, args.calibration, args.frame_id, runtime=None,
                                    max_points=args.max_points, max_image_bytes=args.max_image_bytes)
            adapter.runtime = ReferenceRuntime(args)
        print(json.dumps({'event': 'ready', 'adapter': 'bevfusion_stdio_reference_v1',
                          'calibration_sha256': adapter.calibration_sha256,
                          'frame_id': adapter.frame_id, 'request_schema_version': 1}),
              file=sys.stderr, flush=True)
        return serve_stream(adapter, sys.stdin.buffer, sys.stdout, sys.stderr,
                            max_line_bytes=args.max_line_bytes)
    except KeyboardInterrupt:
        print('Adapter interrupted; no control commands were published.', file=sys.stderr)
        return 130
    except Exception as error:
        print('{}: {}'.format(type(error).__name__, error), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
