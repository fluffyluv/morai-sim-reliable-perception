"""Small, transport-neutral online boundary policies; not a driving stack.

Ego bounds must be measured in the configured native LiDAR frame for the
actual vehicle/sensor setup. There is intentionally no generic origin radius.
Freshness uses the originating bundle's local monotonic receipt, not the time
an inference response arrives. No clock synchronization is inferred here.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
from numbers import Real
import re
import struct

from .contract import timestamp, validate_packet


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name + ' must be a finite number')
    return float(value)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' must be a nonempty string')
    return value


@dataclass(frozen=True)
class EgoFilterPolicy:
    """Explicit reviewed body bounds, in metres, not inferred from detections.

    Bounds order is xmin, xmax, ymin, ymax, zmin, zmax. ``reviewed`` is a
    caller's attestation, not automatic calibration or safety certification.
    """

    enabled: bool = False
    bounds_m: object = None
    frame_id: str = 'lidar'
    calibration_sha256: object = None
    source: object = None
    reviewed_for_sensor_setup: bool = False
    detection_policy: str = 'center_inside'

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.reviewed_for_sensor_setup) is not bool:
            raise ValueError('Ego enabled and reviewed_for_sensor_setup must be JSON booleans')
        _text(self.frame_id, 'ego_filter.frame_id')
        if self.detection_policy not in ('center_inside', 'positive_overlap'):
            raise ValueError('detection_policy must be center_inside or positive_overlap')
        if self.bounds_m is not None:
            if not isinstance(self.bounds_m, (list, tuple)) or len(self.bounds_m) != 6:
                raise ValueError('bounds_m must contain xmin,xmax,ymin,ymax,zmin,zmax')
            bounds = tuple(_finite(v, 'bounds_m') for v in self.bounds_m)
            if any(bounds[i] >= bounds[i + 1] for i in (0, 2, 4)):
                raise ValueError('Each bounds_m minimum must be less than its maximum')
            object.__setattr__(self, 'bounds_m', bounds)
        if self.enabled:
            if self.bounds_m is None or not self.reviewed_for_sensor_setup:
                raise ValueError('Enabled ego filtering requires reviewed bounds for this sensor setup')
            if (not isinstance(self.calibration_sha256, str) or
                    not re.fullmatch(r'[0-9a-f]{64}', self.calibration_sha256)):
                raise ValueError('Enabled ego filtering requires the exact calibration SHA256')
            _text(self.source, 'ego_filter.source')

    @classmethod
    def from_config(cls, value):
        if not isinstance(value, dict):
            raise ValueError('ego_filter must be an object')
        allowed = {'enabled', 'bounds_m', 'frame_id', 'calibration_sha256', 'source',
                   'reviewed_for_sensor_setup', 'detection_policy'}
        if set(value) - allowed:
            raise ValueError('Unknown ego_filter fields: ' + ', '.join(sorted(set(value) - allowed)))
        return cls(**value)

    def verify_setup(self, *, frame_id, calibration_sha256):
        if self.enabled and (frame_id != self.frame_id or
                             calibration_sha256 != self.calibration_sha256):
            raise ValueError('Ego footprint frame/calibration identity differs from the current bundle')


def point_is_ego(x, y, z, policy):
    """Whether a point is in the declared 3D body bounds, boundary included."""
    values = tuple(_finite(v, 'point coordinate') for v in (x, y, z))
    if not policy.enabled:
        return False
    b = policy.bounds_m
    return all(b[2 * i] <= values[i] <= b[2 * i + 1] for i in range(3))


def filter_points_xyzi(points, policy, *, frame_id, calibration_sha256):
    """Return retained input rows and removal count; do not normalize intensity.

    This dependency-free helper accepts iterable XYZI rows, including NumPy
    rows. It returns a list; array callers can convert once to their own dtype.
    The remaining columns/row values are not modified.
    """
    policy.verify_setup(frame_id=frame_id, calibration_sha256=calibration_sha256)
    retained, removed = [], 0
    for row in points:
        if len(row) < 4:
            raise ValueError('LiDAR rows require at least XYZI columns')
        if point_is_ego(row[0], row[1], row[2], policy):
            removed += 1
        else:
            retained.append(row)
    return retained, removed


def filter_xyzi_bytes(payload, policy, *, frame_id, calibration_sha256):
    """Filter little-endian float32 XYZI bytes without changing retained bytes.

    Complete finite records are required, including when filtering is disabled.
    No intensity scaling, coordinate transform, or point padding occurs.
    """
    if not isinstance(payload, bytes) or len(payload) % 16:
        raise ValueError('LiDAR payload must be bytes containing complete float32 XYZI records')
    policy.verify_setup(frame_id=frame_id, calibration_sha256=calibration_sha256)
    retained, removed = bytearray(), 0
    bounds = policy.bounds_m
    for index, values in enumerate(struct.iter_unpack('<ffff', payload)):
        if not all(math.isfinite(value) for value in values):
            raise ValueError('LiDAR XYZI records must be finite')
        inside = (policy.enabled and bounds[0] <= values[0] <= bounds[1] and
                  bounds[2] <= values[1] <= bounds[3] and bounds[4] <= values[2] <= bounds[5])
        if inside:
            removed += 1
        else:
            retained.extend(payload[index * 16:(index + 1) * 16])
    return (bytes(retained) if removed else payload), removed


def _positive_overlap(box, bounds):
    """Exact upright OBB/AABB positive-volume overlap, using planar SAT."""
    x, y, z, length, width, height, yaw = box
    if min(z + height / 2, bounds[5]) <= max(z - height / 2, bounds[4]):
        return False
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy)
               for dx in (-length / 2, length / 2) for dy in (-width / 2, width / 2)]
    body = [(bx, by) for bx in bounds[:2] for by in bounds[2:4]]
    for ax, ay in ((1., 0.), (0., 1.), (c, s), (-s, c)):
        left = [px * ax + py * ay for px, py in corners]
        right = [px * ax + py * ay for px, py in body]
        if min(max(left), max(right)) <= max(min(left), min(right)):
            return False
    return True


def filter_ego_detections(packet, policy, *, calibration_sha256):
    """Copy a checked packet and remove only its configured ego candidates.

    ``center_inside`` removes centers within the measured body; it preserves
    nearby objects whose boxes overlap it but whose centers are outside.
    ``positive_overlap`` is more aggressive and can remove such real objects.
    Neither mode identifies Ego semantically or guarantees planner readiness.
    """
    validate_packet(packet)
    policy.verify_setup(frame_id=packet['frame_id'], calibration_sha256=calibration_sha256)
    result = deepcopy(packet)
    if not policy.enabled:
        return result, 0
    retained = []
    for detection in result['detections']:
        box = detection['box']
        remove = (point_is_ego(*box[:3], policy) if policy.detection_policy == 'center_inside'
                  else _positive_overlap(box, policy.bounds_m))
        if not remove:
            retained.append(detection)
    removed = len(result['detections']) - len(retained)
    result['detections'] = retained
    return result, removed


@dataclass(frozen=True)
class FreshnessDecision:
    usable: bool
    reason: str
    receipt_age_s: object = None
    acquisition_age_s: object = None
    warning: bool = False


def check_output_freshness(packet, *, expected_acquisition, expected_frame_id,
                           submitted_epoch, current_epoch,
                           bundle_received_monotonic_s, now_monotonic_s,
                           max_receipt_age_s, acquisition_now=None,
                           max_acquisition_age_s=None, warn_receipt_age_s=None):
    """Reject wrong-session, late, non-live or mismatched output before publish.

    ``bundle_received_monotonic_s`` must be the oldest component receipt for
    this bundle, never model-response receipt. Epochs are bridge-owned
    nonnegative integers, incremented on reconnect/clock reset. The optional
    acquisition-age check is meaningful only with independently verified clock
    provenance; a matching domain name is necessary but not synchronization.

    An optional warning age allows delayed publication up to the separate hard
    maximum. It never overrides identity, epoch or acquisition-age rejection.
    Omitting it preserves the caller's existing hard-expiry behavior.

    Expected operational rejections return a decision. Invalid caller policy
    or malformed packet raises ValueError. A rejection is not an empty frame.
    """
    validate_packet(packet)
    timestamp(**expected_acquisition)
    _text(expected_frame_id, 'expected_frame_id')
    if (type(submitted_epoch) is not int or type(current_epoch) is not int or
            submitted_epoch < 0 or current_epoch < 0):
        raise ValueError('Connection epochs must be nonnegative integers')
    received = _finite(bundle_received_monotonic_s, 'bundle_received_monotonic_s')
    now = _finite(now_monotonic_s, 'now_monotonic_s')
    maximum = _finite(max_receipt_age_s, 'max_receipt_age_s')
    if maximum <= 0:
        raise ValueError('max_receipt_age_s must be positive')
    warning_age = None
    if warn_receipt_age_s is not None:
        warning_age = _finite(warn_receipt_age_s, 'warn_receipt_age_s')
        if not 0 < warning_age < maximum:
            raise ValueError('warn_receipt_age_s must be positive and below max_receipt_age_s')
    if (acquisition_now is None) != (max_acquisition_age_s is None):
        raise ValueError('Acquisition clock and its age limit must be supplied together')
    if acquisition_now is not None:
        timestamp(**acquisition_now)
        maximum_acquisition = _finite(max_acquisition_age_s, 'max_acquisition_age_s')
        if maximum_acquisition <= 0:
            raise ValueError('max_acquisition_age_s must be positive')
    if submitted_epoch != current_epoch:
        return FreshnessDecision(False, 'connection_epoch_changed')
    if packet['execution_mode'] != 'live':
        return FreshnessDecision(False, 'not_a_live_observation')
    if packet['frame_id'] != expected_frame_id:
        return FreshnessDecision(False, 'frame_id_mismatch')
    if packet['timestamps']['acquisition'] != expected_acquisition:
        return FreshnessDecision(False, 'acquisition_identity_mismatch')
    age = now - received
    if age < 0:
        return FreshnessDecision(False, 'local_monotonic_clock_regressed', age)
    if age > maximum:
        return FreshnessDecision(False, 'bundle_receipt_expired', age)
    acquisition_age = None
    if acquisition_now is not None:
        if acquisition_now['clock_domain'] != expected_acquisition['clock_domain']:
            return FreshnessDecision(False, 'acquisition_clock_domain_mismatch', age)
        acquisition_age = ((acquisition_now['sec'] - expected_acquisition['sec']) +
                           (acquisition_now['nanosec'] - expected_acquisition['nanosec']) / 1e9)
        if acquisition_age < 0:
            return FreshnessDecision(False, 'acquisition_clock_regressed', age, acquisition_age)
        if acquisition_age > maximum_acquisition:
            return FreshnessDecision(False, 'acquisition_expired', age, acquisition_age)
    warning = warning_age is not None and age > warning_age
    return FreshnessDecision(True, 'receipt_age_warning' if warning else 'fresh_local_receipt',
                             age, acquisition_age, warning)
