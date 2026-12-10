"""Bounded latest-only four-JPEG/PointCloud2 bundles, without ROS imports.

Header time is not receipt time. Selecting source_header requires the operator
to establish one acquisition clock for all five publishers. No filename/time
offset guessing or extrapolation is performed here. receipt_only is explicitly
degraded diagnostics: it cannot provide acquisition time for live inference.
"""

import base64
from collections import Counter, deque
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
import shutil
import struct
import threading
import time

from morai_reliable.perception import timestamp


def _keys(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(name + ' requires exactly: ' + ', '.join(sorted(keys)))


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' must be nonempty text')
    return value


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(name + ' must be an integer in the supported range')
    return value


def _seconds(value, name, allow_zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value) or
            value < 0 or (not allow_zero and value == 0)):
        raise ValueError(name + ' must be a finite positive duration')
    return float(value)


@dataclass(frozen=True)
class SensorConfig:
    cameras: dict
    camera_sizes: dict
    lidar: dict
    timing: dict
    limits: dict

    @classmethod
    def from_dict(cls, value, calibration):
        _keys(value, {'schema_version', 'cameras', 'lidar', 'timing', 'limits'}, 'sensors')
        if type(value['schema_version']) is not int or value['schema_version'] != 1:
            raise ValueError('Unsupported sensor configuration schema_version')
        order = calibration.get('camera_order', [])
        cameras = value['cameras']
        if (not isinstance(order, list) or len(order) != 4 or len(set(order)) != 4 or
                not isinstance(cameras, dict) or set(cameras) != set(order)):
            raise ValueError('Exactly the four calibrated camera keys are required')
        if calibration.get('lidar_coordinate_convention') != 'x_forward_y_left_z_up':
            raise ValueError('Expected native LiDAR X-forward/Y-left/Z-up calibration')
        sizes, topics, copy_cameras = {}, [], {}
        for key in order:
            _text(key, 'camera key')
            # Keys become filenames; calibration labels cannot inject paths.
            if not key.replace('_', '').isalnum():
                raise ValueError('Camera keys must be filename-safe alphanumeric/underscore labels')
            item = cameras[key]
            _keys(item, {'topic', 'frame_id'}, key)
            topic = _text(item['topic'], key + '.topic')
            frame = _text(item['frame_id'], key + '.frame_id')
            if not topic.startswith('/'):
                raise ValueError('Sensor topic names must be absolute')
            geometry = calibration.get('cameras', {}).get(key, {})
            sizes[key] = (_integer(geometry.get('width'), key + '.width', 1),
                          _integer(geometry.get('height'), key + '.height', 1))
            copy_cameras[key] = {'topic': topic, 'frame_id': frame}
            topics.append(topic)
        lidar = value['lidar']
        _keys(lidar, {'topic', 'frame_id', 'point_intensity_scale'}, 'lidar')
        if (not _text(lidar['topic'], 'lidar.topic').startswith('/') or
                lidar['point_intensity_scale'] not in ('unit', 'ros255')):
            raise ValueError('LiDAR needs an absolute topic and explicit unit or ros255 intensity')
        _text(lidar['frame_id'], 'lidar.frame_id')
        topics.append(lidar['topic'])
        if len(set(topics)) != 5:
            raise ValueError('All five sensor topics must be distinct')
        timing = value['timing']
        _keys(timing, {'mode', 'clock_domain', 'source', 'max_skew_s', 'max_age_s',
                       'max_future_s'}, 'timing')
        if timing['mode'] not in ('source_header', 'receipt_only'):
            raise ValueError('Timing mode must be source_header or receipt_only')
        _text(timing['clock_domain'], 'timing.clock_domain')
        _text(timing['source'], 'timing.source')
        normalized_timing = dict(timing)
        for name in ('max_skew_s', 'max_age_s', 'max_future_s'):
            normalized_timing[name] = _seconds(timing[name], 'timing.' + name,
                                                allow_zero=name != 'max_age_s')
        limits = value['limits']
        _keys(limits, {'max_image_bytes', 'max_image_pixels', 'max_cloud_bytes', 'max_points'}, 'limits')
        normalized_limits = {name: _integer(item, 'limits.' + name, 1)
                             for name, item in limits.items()}
        if any(w * h > normalized_limits['max_image_pixels'] for w, h in sizes.values()):
            raise ValueError('Calibrated camera dimensions exceed the input pixel limit')
        return cls(copy_cameras, sizes, dict(lidar), normalized_timing, normalized_limits)


def _binary(value, limit, name):
    if isinstance(value, str):
        if len(value) > ((limit + 2) // 3) * 4:
            raise ValueError(name + ' exceeds its encoded byte limit')
        try:
            result = base64.b64decode(value, validate=True)
        except (ValueError, TypeError) as error:
            raise ValueError(name + ' is not valid base64') from error
    elif isinstance(value, (bytes, bytearray)):
        result = bytes(value)
    elif isinstance(value, list):
        if len(value) > limit or any(type(v) is not int or not 0 <= v <= 255 for v in value):
            raise ValueError(name + ' requires bounded uint8 data')
        result = bytes(value)
    else:
        raise ValueError(name + ' must be base64 or uint8 bytes')
    if len(result) > limit:
        raise ValueError(name + ' exceeds its decoded byte limit')
    return result


def decode_compressed_image(message, *, expected_size, max_bytes, max_pixels):
    """Return original checked JPEG bytes, never a second JPEG round trip."""
    if not isinstance(message, dict) or 'jpeg' not in str(message.get('format', '')).lower():
        raise ValueError('CompressedImage must explicitly declare JPEG')
    data = _binary(message.get('data'), max_bytes, 'JPEG')
    if not data or not data.startswith(b'\xff\xd8'):
        raise ValueError('CompressedImage is not a JPEG')
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError('JPEG validation needs the optional export dependencies (Pillow)') from error
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != 'JPEG' or image.mode != 'RGB':
                raise ValueError('Expected an RGB JPEG camera image')
            if image.width * image.height > max_pixels or image.size != tuple(expected_size):
                raise ValueError('JPEG dimensions differ from calibration or exceed the pixel limit')
            image.load()  # Header dimensions alone do not establish a complete JPEG.
    except (Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise ValueError('JPEG cannot be safely decoded') from error
    return data


_FIELD_TYPES = {1: ('b', 1), 2: ('B', 1), 3: ('h', 2), 4: ('H', 2),
                5: ('i', 4), 6: ('I', 4), 7: ('f', 4), 8: ('d', 8)}


def decode_pointcloud2(message, *, max_bytes, max_points, intensity_scale):
    """Decode row-padded, endian-declared PointCloud2 into float32 XYZI LE.

Nonfinite points are explicitly discarded, never replaced by origin points.
Intensity must already match the declared scale; normalization remains the
model adapter's responsibility. Extra fields are structurally checked/ignored.
Returns (immutable_bytes, counts). NumPy is used lazily when the export extra
is installed; the dependency-free fallback retains the same decoding policy.
Neither path imports ROS.
"""
    if not isinstance(message, dict) or intensity_scale not in ('unit', 'ros255'):
        raise ValueError('PointCloud2 needs explicit unit or ros255 intensity')
    # Empty clouds are not usable model inputs. Reject before multiplying or
    # looping: width=0,height=huge,row_step=0 would otherwise bypass byte/point
    # bounds while still running an unbounded number of empty row iterations.
    width = _integer(message.get('width'), 'width', 1)
    height = _integer(message.get('height'), 'height', 1)
    step = _integer(message.get('point_step'), 'point_step', 1)
    row_step = _integer(message.get('row_step'), 'row_step')
    count = width * height
    if count > max_points or row_step < width * step or row_step * height > max_bytes:
        raise ValueError('PointCloud2 dimensions exceed limits or violate row padding')
    if type(message.get('is_bigendian')) is not bool:
        raise ValueError('PointCloud2 is_bigendian must be an explicit boolean')
    fields = message.get('fields')
    if not isinstance(fields, list) or len(fields) > 64:
        raise ValueError('PointCloud2 fields must be a bounded list')
    by_name = {}
    for item in fields:
        if not isinstance(item, dict):
            raise ValueError('Malformed PointCloud2 field')
        name = _text(item.get('name'), 'field.name')
        if name in by_name:
            raise ValueError('Duplicate PointCloud2 field')
        dtype = _integer(item.get('datatype'), 'field.datatype', 1, 8)
        offset = _integer(item.get('offset'), 'field.offset')
        copies = _integer(item.get('count'), 'field.count', 1)
        if offset + copies * _FIELD_TYPES[dtype][1] > step:
            raise ValueError('PointCloud2 field extends beyond point_step')
        by_name[name] = (offset, dtype, copies)
    if not {'x', 'y', 'z', 'intensity'} <= set(by_name):
        raise ValueError('PointCloud2 requires x, y, z and intensity fields')
    selected = [by_name[key] for key in ('x', 'y', 'z', 'intensity')]
    if any(copies != 1 for _, _, copies in selected):
        raise ValueError('XYZI fields must be scalars')
    regions = [(offset, offset + _FIELD_TYPES[dtype][1]) for offset, dtype, _ in selected]
    if any(a < d and c < b for i, (a, b) in enumerate(regions)
           for c, d in regions[i + 1:]):
        raise ValueError('XYZI fields must not overlap')
    data = _binary(message.get('data'), max_bytes, 'PointCloud2 data')
    if len(data) != row_step * height:
        raise ValueError('PointCloud2 data length differs from row_step * height')
    prefix = '>' if message['is_bigendian'] else '<'
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        if error.name != 'numpy':
            raise
        np = None
    if np is not None:
        output, invalid = _decode_xyzi_numpy(data, width, height, step, row_step,
                                             selected, prefix, intensity_scale, np)
    else:
        output, invalid = _decode_xyzi_struct(data, width, height, step, row_step,
                                              selected, prefix, intensity_scale)
    return output, {'input_points': count, 'finite_points': count - invalid,
                    'discarded_nonfinite': invalid}


def _decode_xyzi_numpy(data, width, height, step, row_step, selected, prefix,
                       intensity_scale, np):
    """Vectorized equivalent of the scalar decoder, after common validation."""
    formats = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4',
               7: 'f4', 8: 'f8'}
    names = ('x', 'y', 'z', 'intensity')
    dtype = np.dtype(dict(names=names,
        formats=[prefix + formats[kind] for _, kind, _ in selected],
        offsets=[offset for offset, _, _ in selected], itemsize=step))
    cloud = np.ndarray((height, width), dtype=dtype, buffer=data,
                       strides=(row_step, step))
    columns = [cloud[name].reshape(-1) for name in names]
    finite = np.isfinite(columns[0])
    for column in columns[1:]:
        finite &= np.isfinite(column)
    valid_count = int(np.count_nonzero(finite))
    if not valid_count:
        raise ValueError('PointCloud2 has no finite points for inference')
    maximum = 1.0 if intensity_scale == 'unit' else 255.0
    intensity = columns[3][finite]
    if np.any((intensity < 0) | (intensity > maximum)):
        raise ValueError('PointCloud2 intensity disagrees with declared scale')
    output = np.empty((valid_count, 4), dtype='<f4')
    with np.errstate(over='ignore', invalid='ignore'):
        for index, column in enumerate(columns):
            output[:, index] = column[finite]
    # A finite float64 input can overflow only during float32 conversion. Do
    # not publish origin/Inf replacements or silently discard such points.
    if not np.isfinite(output).all():
        raise ValueError('PointCloud2 coordinate exceeds float32 range')
    return output.tobytes(), width * height - valid_count


def _decode_xyzi_struct(data, width, height, step, row_step, selected, prefix,
                        intensity_scale):
    """Dependency-free reference path used when NumPy is unavailable."""
    decoders = [(offset, struct.Struct(prefix + _FIELD_TYPES[dtype][0]))
                for offset, dtype, _ in selected]
    output, invalid = bytearray(), 0
    maximum = 1.0 if intensity_scale == 'unit' else 255.0
    for row in range(height):
        for column in range(width):
            start = row * row_step + column * step
            values = [float(decoder.unpack_from(data, start + offset)[0])
                      for offset, decoder in decoders]
            if not all(math.isfinite(v) for v in values):
                invalid += 1
                continue
            if not 0 <= values[3] <= maximum:
                raise ValueError('PointCloud2 intensity disagrees with declared scale')
            try:
                output.extend(struct.pack('<ffff', *values))
            except (OverflowError, struct.error) as error:
                raise ValueError('PointCloud2 coordinate exceeds float32 range') from error
    if not output:
        raise ValueError('PointCloud2 has no finite points for inference')
    return bytes(output), invalid


def _header(message, expected_frame):
    header = message.get('header')
    if not isinstance(header, dict) or header.get('frame_id') != expected_frame:
        raise ValueError('Sensor frame_id differs from explicit sensor configuration')
    stamp = header.get('stamp')
    if not isinstance(stamp, dict):
        raise ValueError('Sensor header stamp is missing')
    sec = _integer(stamp.get('secs', stamp.get('sec')), 'header.sec')
    nano = _integer(stamp.get('nsecs', stamp.get('nanosec')), 'header.nanosec', 0, 999_999_999)
    return sec * 1_000_000_000 + nano


@dataclass(frozen=True)
class SensorBundle:
    cameras: dict
    points_xyzi_le: bytes
    frame_id: str
    point_intensity_scale: str
    acquisition: object
    received_stamp: dict
    source_stamps: dict
    receipt_monotonic_ns: dict
    synchronization: dict
    metadata: dict

    def write(self, directory):
        """Write one new immutable input directory; refuse every overwrite."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        try:
            for key, data in self.cameras.items():
                with (directory / (key + '.jpg')).open('xb') as stream:
                    stream.write(data)
            with (directory / 'points.bin').open('xb') as stream:
                stream.write(self.points_xyzi_le)
        except BaseException:
            shutil.rmtree(str(directory))
            raise
        return {'cameras': {key: key + '.jpg' for key in self.cameras},
                'lidar': {'path': 'points.bin', 'format': 'float32_xyzi_le',
                          'point_intensity_scale': self.point_intensity_scale}}


class LatestSensorBundle:
    """One slot per stream, never a backlog; qualified snapshots consume slots.

``source_now_ns`` may be supplied only in the configured acquisition clock.
Without that mapping, future checks against host wall time would be invalid.
Freshness always uses local monotonic receipt age, not cross-clock subtraction.
"""
    def __init__(self, config):
        self.config = config
        self._slots, self._last_source = {}, {}
        self._lock = threading.RLock()
        self.events = deque(maxlen=128)
        self.counts = Counter()
        self._epoch = 0

    @property
    def epoch(self):
        """Current qualification epoch; compare with emitted bundle metadata.

        A consumer must reject an inference result whose bundle epoch no longer
        equals this value. This is invalidation, not recovery/extrapolation.
        """
        with self._lock:
            return self._epoch

    def _event(self, name, sensor=None):
        self.counts[name] += 1
        self.events.append({'event': name, 'sensor': sensor, 'epoch': self._epoch})

    def note_drop(self, sensor, reason='invalid_input', detail=None):
        with self._lock:
            self._slots.pop(sensor, None)
            self._event(reason, sensor)
            if detail is not None:
                self.events[-1]['detail'] = str(detail)[:300]

    def reset(self, reason='source_clock_backwards_flush'):
        """Invalidate all pending decoded streams after a transport epoch reset."""
        with self._lock:
            self._slots.clear()
            self._last_source.clear()
            self._epoch += 1
            self._event(reason)

    def _push(self, key, message, payload, received_monotonic_ns, received_unix_ns, source_now_ns):
        mono = time.monotonic_ns() if received_monotonic_ns is None else received_monotonic_ns
        wall = time.time_ns() if received_unix_ns is None else received_unix_ns
        _integer(mono, 'received_monotonic_ns')
        _integer(wall, 'received_unix_ns')
        frame = self.config.lidar['frame_id'] if key == 'lidar' else self.config.cameras[key]['frame_id']
        source = _header(message, frame)
        timing = self.config.timing
        with self._lock:
            if timing['mode'] == 'source_header':
                if source == 0:
                    self.note_drop(key, 'zero_source_stamp')
                    return False
                if source_now_ns is not None:
                    _integer(source_now_ns, 'source_now_ns')
                    if source - source_now_ns > int(timing['max_future_s'] * 1e9):
                        self.note_drop(key, 'future_source_stamp')
                        return False
                previous = self._last_source.get(key)
                if previous is not None and source == previous:
                    self._event('duplicate_source_stamp', key)
                    return False
                if previous is not None and source < previous:
                    self._slots.clear()
                    self._last_source.clear()
                    self._epoch += 1
                    self._event('source_clock_backwards_flush', key)
                self._last_source[key] = source
            if key in self._slots:
                self._event('replaced_pending', key)
            self._slots[key] = {'source_ns': source, 'mono_ns': mono, 'wall_ns': wall, 'data': payload}
            self._event('accepted', key)
        return True

    def push_camera(self, key, message, *, received_monotonic_ns=None,
                    received_unix_ns=None, source_now_ns=None):
        if key not in self.config.cameras:
            raise ValueError('Unknown calibrated camera key')
        payload = decode_compressed_image(message, expected_size=self.config.camera_sizes[key],
                    max_bytes=self.config.limits['max_image_bytes'],
                    max_pixels=self.config.limits['max_image_pixels'])
        return self._push(key, message, payload, received_monotonic_ns, received_unix_ns, source_now_ns)

    def push_lidar(self, message, *, received_monotonic_ns=None,
                   received_unix_ns=None, source_now_ns=None):
        payload = decode_pointcloud2(message, max_bytes=self.config.limits['max_cloud_bytes'],
                    max_points=self.config.limits['max_points'],
                    intensity_scale=self.config.lidar['point_intensity_scale'])
        return self._push('lidar', message, payload, received_monotonic_ns, received_unix_ns, source_now_ns)

    def take(self, *, now_monotonic_ns=None):
        now = time.monotonic_ns() if now_monotonic_ns is None else now_monotonic_ns
        _integer(now, 'now_monotonic_ns')
        with self._lock:
            for key, item in list(self._slots.items()):
                age = now - item['mono_ns']
                if age < 0 or age > self.config.timing['max_age_s'] * 1e9:
                    self.note_drop(key, 'stale_receipt' if age >= 0 else 'receipt_clock_backwards')
            if len(self._slots) != 5:
                return None
            mode = self.config.timing['mode']
            field = 'source_ns' if mode == 'source_header' else 'mono_ns'
            stamps = {key: item[field] for key, item in self._slots.items()}
            low, high = min(stamps.values()), max(stamps.values())
            if high - low > self.config.timing['max_skew_s'] * 1e9:
                for key, stamp in stamps.items():
                    if high - stamp > self.config.timing['max_skew_s'] * 1e9:
                        self.note_drop(key, 'skew_drop')
                return None
            slots, self._slots = self._slots, {}
            lidar = slots['lidar']
            source_ns, wall_ns = lidar['source_ns'], lidar['wall_ns']
            acquisition = (timestamp(source_ns // 1_000_000_000, source_ns % 1_000_000_000,
                clock_domain=self.config.timing['clock_domain'], source=self.config.timing['source'])
                if mode == 'source_header' else None)
            policy = 'source_header_bounded_latest_only' if mode == 'source_header' else 'degraded_receipt_only'
            self._event('bundle_emitted')
            return SensorBundle(
                cameras={key: slots[key]['data'] for key in self.config.cameras},
                points_xyzi_le=lidar['data'][0], frame_id=self.config.lidar['frame_id'],
                point_intensity_scale=self.config.lidar['point_intensity_scale'], acquisition=acquisition,
                received_stamp=timestamp(wall_ns // 1_000_000_000, wall_ns % 1_000_000_000,
                    clock_domain='receiver_host_unix', source='roslibpy_callback_receipt_not_acquisition'),
                source_stamps={key: item['source_ns'] for key, item in slots.items()},
                receipt_monotonic_ns={key: item['mono_ns'] for key, item in slots.items()},
                synchronization={'policy': 'caller_verified_bundle', 'source': policy},
                metadata={'timing_mode': mode, 'source_skew_ns': high - low, 'epoch': self._epoch,
                          'live_acquisition_qualified': mode == 'source_header',
                          'point_counts': lidar['data'][1]})
