"""Synthetic online-boundary tests; no ROS, simulator, clocks or model calls."""

from copy import deepcopy
import json
import math
from pathlib import Path
import struct

import pytest

from morai_reliable.perception import BOX_ORDER, CLASSES, from_bevfusion, timestamp, validate_packet
from morai_reliable.perception.online_policy import (
    EgoFilterPolicy, check_output_freshness, filter_ego_detections,
    filter_points_xyzi, filter_xyzi_bytes, point_is_ego)


SHA = 'a' * 64


def policy(**changes):
    values = dict(enabled=True, bounds_m=[-2., 2., -1., 1., -1.5, .5], frame_id='lidar',
                  calibration_sha256=SHA, source='synthetic body bounds for unit test only',
                  reviewed_for_sensor_setup=True, detection_policy='center_inside')
    values.update(changes)
    return EgoFilterPolicy.from_config(values)


def acquisition(sec=10, nanosec=0, domain='synthetic_sensor_clock'):
    return timestamp(sec, nanosec, clock_domain=domain, source='synthetic_header')


def packet(boxes=None):
    boxes = boxes if boxes is not None else [[0., 0., 0., 4., 2., 1.5, 0.],
                                            [2.1, 0., 0., .4, .4, .4, 0.],
                                            [0., 1.1, 0., .4, .4, 1.7, 0.]]
    row = dict(sample_idx='synthetic_live_1', frame='lidar', box_origin='geometric_center',
               box_order=list(BOX_ORDER), classes=list(CLASSES), boxes=boxes,
               labels=[i % 3 for i in range(len(boxes))], scores=[.9] * len(boxes))
    return from_bevfusion(row, frame_id='lidar', acquisition_stamp=acquisition(), execution_mode='live')


def decision(value=None, **changes):
    kwargs = dict(expected_acquisition=acquisition(), expected_frame_id='lidar',
                  submitted_epoch=2, current_epoch=2,
                  bundle_received_monotonic_s=20., now_monotonic_s=20.1,
                  max_receipt_age_s=.5)
    kwargs.update(changes)
    return check_output_freshness(packet() if value is None else value, **kwargs)


def test_default_has_no_implicit_origin_radius_or_vehicle_dimensions():
    value = EgoFilterPolicy()
    assert not value.enabled and value.bounds_m is None
    assert not point_is_ego(0., 0., 0., value)
    original = packet()
    filtered, removed = filter_ego_detections(original, value, calibration_sha256=SHA)
    assert removed == 0 and filtered == original and filtered is not original


@pytest.mark.parametrize('changes', [
    {'enabled': 'true'}, {'reviewed_for_sensor_setup': 1}, {'bounds_m': None},
    {'bounds_m': [-1, 1]}, {'bounds_m': [1, -1, -1, 1, -1, 1]},
    {'bounds_m': [0, float('nan'), -1, 1, -1, 1]},
    {'bounds_m': [0, True, -1, 1, -1, 1]}, {'reviewed_for_sensor_setup': False},
    {'calibration_sha256': 'not-a-hash'}, {'source': ''},
    {'detection_policy': 'radius_5m'}, {'unexpected': 1}])
def test_enabled_footprint_needs_explicit_reviewed_calibration_specific_bounds(changes):
    with pytest.raises(ValueError):
        policy(**changes)


@pytest.mark.parametrize('frame,sha', [('other_lidar', SHA), ('lidar', 'b' * 64)])
def test_filter_refuses_a_different_vehicle_sensor_frame_or_calibration(frame, sha):
    with pytest.raises(ValueError, match='frame/calibration'):
        filter_xyzi_bytes(struct.pack('<ffff', 0., 0., 0., 1.), policy(),
                          frame_id=frame, calibration_sha256=sha)


def test_points_only_remove_measured_body_not_ground_above_or_nearby_obstacles():
    rows = [[0., 0., 0., .1], [2., 1., .5, .2], [2.01, 0., 0., .3],
            [0., 1.01, 0., .4], [0., 0., -1.51, .5], [0., 0., .51, .6]]
    before = deepcopy(rows)
    filtered, removed = filter_points_xyzi(rows, policy(), frame_id='lidar', calibration_sha256=SHA)
    assert removed == 2 and filtered == rows[2:] and rows == before


def test_byte_filter_preserves_all_retained_xyzi_bytes_without_scaling():
    records = [(0., 0., 0., 255.), (2.1, 0., 0., 123.), (-10., -4., -2., -0.)]
    raw = b''.join(struct.pack('<ffff', *row) for row in records)
    filtered, count = filter_xyzi_bytes(raw, policy(), frame_id='lidar', calibration_sha256=SHA)
    assert count == 1 and filtered == raw[16:]
    same, count = filter_xyzi_bytes(raw, EgoFilterPolicy(), frame_id='other', calibration_sha256='')
    assert count == 0 and same is raw


@pytest.mark.parametrize('raw', [b'x', b'\x00' * 15,
                               struct.pack('<ffff', float('nan'), 0., 0., 1.),
                               struct.pack('<ffff', 0., 0., 0., float('inf'))])
def test_byte_filter_rejects_incomplete_nonfinite_records_even_if_disabled(raw):
    with pytest.raises(ValueError):
        filter_xyzi_bytes(raw, EgoFilterPolicy(), frame_id='lidar', calibration_sha256=SHA)


def test_center_policy_preserves_nearby_real_boxes_even_when_their_edges_overlap_ego():
    original = packet()
    before = deepcopy(original)
    filtered, removed = filter_ego_detections(original, policy(), calibration_sha256=SHA)
    assert removed == 1
    assert filtered['detections'] == original['detections'][1:]
    assert original == before
    assert filtered['timestamps'] == original['timestamps']
    validate_packet(filtered)


def test_positive_overlap_is_explicitly_more_aggressive_for_nearby_real_boxes():
    filtered, removed = filter_ego_detections(packet(), policy(detection_policy='positive_overlap'),
                                             calibration_sha256=SHA)
    assert removed == 3 and filtered['detections'] == []


def test_rotated_overlap_uses_real_rectangle_not_only_enlarged_axis_aligned_extents():
    p = policy(bounds_m=[-1., 1., -1., 1., -1., 1.], detection_policy='positive_overlap')
    original = packet([[1.5, 1.5, 0., 2., .1, 1., -math.pi / 4]])
    filtered, removed = filter_ego_detections(original, p, calibration_sha256=SHA)
    assert removed == 0 and filtered == original


def test_positive_overlap_preserves_touching_faces_and_nonoverlapping_height():
    original = packet([[3., 0., 0., 2., 1., 1., 0.], [0., 0., 1., 2., 1., 1., 0.]])
    filtered, removed = filter_ego_detections(original, policy(detection_policy='positive_overlap'),
                                             calibration_sha256=SHA)
    assert removed == 0 and filtered == original


def test_fresh_live_output_retains_acquisition_time_no_model_clock_needed():
    result = decision()
    assert result.usable and result.reason == 'fresh_local_receipt'
    assert result.receipt_age_s == pytest.approx(.1) and result.acquisition_age_s is None


def test_inflight_result_from_before_reconnect_is_never_reused():
    result = decision(current_epoch=3)
    assert not result.usable and result.reason == 'connection_epoch_changed'


def test_late_model_response_expires_from_input_receipt_not_new_response_time():
    result = decision(now_monotonic_s=25.)
    assert not result.usable and result.reason == 'bundle_receipt_expired'
    assert result.receipt_age_s == 5.


@pytest.mark.parametrize('age,usable,warning,reason', [
    (.1, True, False, 'fresh_local_receipt'),
    (.5, True, False, 'fresh_local_receipt'),
    (.75, True, True, 'receipt_age_warning'),
    (1., True, True, 'receipt_age_warning'),
    (1.001, False, False, 'bundle_receipt_expired')])
def test_warning_and_hard_expiry_are_separate_inclusive_budgets(age, usable, warning, reason):
    result = decision(now_monotonic_s=20.+age, warn_receipt_age_s=.5, max_receipt_age_s=1.)
    assert (result.usable, result.warning, result.reason) == (usable, warning, reason)
    assert result.receipt_age_s == pytest.approx(age)


def test_missing_warning_preserves_legacy_hard_expiry_without_implicit_relaxation():
    assert not decision(now_monotonic_s=20.75).usable
    result = decision(now_monotonic_s=20.75, max_receipt_age_s=1.)
    assert result.usable and not result.warning


@pytest.mark.parametrize('change,reason', [
    ({'current_epoch': 3}, 'connection_epoch_changed'),
    ({'expected_frame_id': 'map'}, 'frame_id_mismatch'),
    ({'expected_acquisition': acquisition(sec=11)}, 'acquisition_identity_mismatch'),
    ({'acquisition_now': acquisition(sec=11), 'max_acquisition_age_s': .3}, 'acquisition_expired')])
def test_warning_budget_never_overrides_identity_epoch_or_acquisition_rejection(change, reason):
    result = decision(now_monotonic_s=20.75, warn_receipt_age_s=.5, max_receipt_age_s=1., **change)
    assert not result.usable and not result.warning and result.reason == reason


@pytest.mark.parametrize('warning', [0, -.1, True, float('nan'), float('inf'), 1., 2.])
def test_warning_age_must_be_finite_positive_and_below_hard_expiry(warning):
    with pytest.raises(ValueError, match='warn_receipt_age_s'):
        decision(warn_receipt_age_s=warning, max_receipt_age_s=1.)


@pytest.mark.parametrize('mode', ['offline', 'replay'])
def test_offline_probe_or_replay_never_published_as_live(mode):
    original = packet()
    original['execution_mode'] = mode
    assert decision(original).reason == 'not_a_live_observation'


def test_wrong_frame_or_changed_acquisition_is_rejected():
    assert decision(expected_frame_id='map').reason == 'frame_id_mismatch'
    assert decision(expected_acquisition=acquisition(sec=11)).reason == 'acquisition_identity_mismatch'
    assert decision(now_monotonic_s=19.).reason == 'local_monotonic_clock_regressed'


def test_optional_acquisition_age_requires_same_verified_clock_domain():
    result = decision(acquisition_now=acquisition(nanosec=100_000_000), max_acquisition_age_s=.3)
    assert result.usable and result.acquisition_age_s == pytest.approx(.1)
    assert decision(acquisition_now=acquisition(sec=11), max_acquisition_age_s=.3).reason == 'acquisition_expired'
    assert decision(acquisition_now=acquisition(sec=9), max_acquisition_age_s=.3).reason == 'acquisition_clock_regressed'
    assert decision(acquisition_now=acquisition(domain='host_clock'), max_acquisition_age_s=.3).reason == 'acquisition_clock_domain_mismatch'


@pytest.mark.parametrize('changes', [
    {'max_receipt_age_s': 0}, {'max_receipt_age_s': float('inf')},
    {'submitted_epoch': True}, {'current_epoch': -1}, {'now_monotonic_s': float('nan')},
    {'acquisition_now': acquisition()}, {'max_acquisition_age_s': .3},
    {'acquisition_now': acquisition(), 'max_acquisition_age_s': 0}])
def test_invalid_policy_does_not_silently_disable_expiry(changes):
    with pytest.raises(ValueError):
        decision(**changes)


def test_public_policy_example_is_disabled_and_does_not_claim_measured_dimensions():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / 'configs/perception/online.example.json').read_text())
    p = EgoFilterPolicy.from_config(config['online_policy']['ego_filter'])
    assert not p.enabled and p.bounds_m is None and not p.reviewed_for_sensor_setup
    assert config['online_policy']['max_receipt_age_s'] > 0
    assert config['online_policy']['warn_receipt_age_s'] == .5
    assert config['online_policy']['max_receipt_age_s'] == 1.
