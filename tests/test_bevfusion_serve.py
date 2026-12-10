"""CPU contract tests using real tiny JPEG/XYZI and a mock pipeline/model."""

from contextlib import nullcontext
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from morai_reliable.perception import BOX_ORDER, CLASSES, validate_packet

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('bevfusion_serve', ROOT/'integrations/bevfusion/serve.py')
SERVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SERVE)


def calibration():
    camera = {'width': 8, 'height': 6,
              'cam2img': [[4, 0, 4], [0, 4, 3], [0, 0, 1]],
              'lidar2cam': [[0, -1, 0, 0], [0, 0, -1, 0],
                            [1, 0, 0, 0], [0, 0, 0, 1]]}
    keys = ['CAMERA_1', 'CAMERA_2', 'CAMERA_3', 'CAMERA_4']
    return {'lidar_coordinate_convention': 'x_forward_y_left_z_up',
            'camera_order': keys, 'cameras': {key: deepcopy(camera) for key in keys}}


def detector_row(sample_id):
    return dict(sample_idx=sample_id, frame='lidar', box_origin='geometric_center',
                box_order=list(BOX_ORDER), boxes=[[5, 0, 1, 2, 1, 1, 0]],
                labels=[0], scores=[.9], classes=list(CLASSES))


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def infer(self, info):
        # Files must be complete private snapshots while the pipeline runs.
        points = Path(info['lidar_points']['lidar_path'])
        intensity = struct.unpack('<ffff', points.read_bytes()[:16])[3]
        assert intensity == 1.0
        assert list(info['images']) == calibration()['camera_order']
        for image in info['images'].values():
            assert Image.open(image['img_path']).size == (8, 6)
        self.calls.append(deepcopy(info))
        print('mock model log, not a machine packet')
        return detector_row(info['sample_idx'])


def fixture(tmp_path, **limits):
    data = tmp_path/'bundles'
    data.mkdir()
    for index in range(1, 5):
        Image.new('RGB', (8, 6), (index * 30, 80, 90)).save(data/('camera_{}.jpg'.format(index)))
    (data/'points.bin').write_bytes(struct.pack('<ffff', 5., 0., 1., 255.))
    config = tmp_path/'calibration.json'
    config.write_text(json.dumps(calibration()))
    runtime = FakeRuntime()
    adapter = SERVE.BundleAdapter(data, config, 'lidar', runtime, **limits)
    request = dict(schema_version=1, request_id='request_1', sample_id='sample_1',
        execution_mode='offline', frame_id='lidar',
        calibration_sha256=adapter.calibration_sha256,
        acquisition=dict(sec=1, nanosec=200, clock_domain='synthetic_example_only',
                         source='synthetic_not_a_measured_capture'),
        synchronization=dict(policy='caller_verified_bundle', source='synthetic_fixture'),
        cameras={'CAMERA_{}'.format(i): 'camera_{}.jpg'.format(i) for i in range(1, 5)},
        lidar=dict(path='points.bin', format='float32_xyzi_le', point_intensity_scale='ros255'))
    return adapter, runtime, request


def test_help_needs_no_ros_or_gpu():
    result = subprocess.run([sys.executable, str(ROOT/'integrations/bevfusion/serve.py'), '--help'],
                            text=True, capture_output=True)
    assert result.returncode == 0
    assert '--calibration' in result.stdout


def test_gpu_build_context_includes_core_contract_and_software_notices():
    ignore = (ROOT/'integrations/bevfusion/Dockerfile.dockerignore').read_text().splitlines()
    dockerfile = (ROOT/'integrations/bevfusion/Dockerfile').read_text()
    assert '!src/' in ignore
    assert '!src/morai_reliable/' in ignore
    assert '!src/morai_reliable/**' in ignore
    assert 'src/morai_reliable/**/__pycache__/' in ignore
    assert 'COPY src/morai_reliable /opt/reference/src/morai_reliable' in dockerfile
    for notice in ('LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md'):
        assert '!' + notice in ignore
    assert 'COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /opt/reference/' in dockerfile


def test_same_runtime_handles_two_snapshots_and_preserves_caller_time(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    original = deepcopy(request)
    first = adapter.handle(request)
    request.update(request_id='request_2', sample_id='sample_2')
    second = adapter.handle(request)
    validate_packet(first)
    validate_packet(second)
    assert len(runtime.calls) == 2
    assert first['timestamps']['acquisition'] == original['acquisition']
    assert second['sample_id'] == 'sample_2'
    assert first['producer'] == 'bevfusion_stdio_reference_v1'
    assert first['timestamps']['received']['clock_domain'] != original['acquisition']['clock_domain']
    assert set(first['timestamps']) == {'acquisition', 'received', 'processing_started', 'processing_finished'}
    assert request['cameras'] == original['cameras']
    for info in runtime.calls:
        assert not Path(info['lidar_points']['lidar_path']).exists()


def test_normalized_unit_intensity_is_not_divided_again(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    (adapter.root/'points.bin').write_bytes(struct.pack('<ffff', 5., 0., 1., 1.))
    request['lidar']['point_intensity_scale'] = 'unit'
    adapter.handle(request)
    assert len(runtime.calls) == 1


@pytest.mark.parametrize('change', ['missing_time', 'frame', 'calibration', 'sync', 'camera_count', 'intensity'])
def test_rejects_unqualified_bundle_before_inference(tmp_path, change):
    adapter, runtime, request = fixture(tmp_path)
    if change == 'missing_time':
        request['acquisition'] = None
    elif change == 'frame':
        request['frame_id'] = 'map'
    elif change == 'calibration':
        request['calibration_sha256'] = '0' * 64
    elif change == 'sync':
        request['synchronization']['policy'] = 'assume_latest'
    elif change == 'camera_count':
        request['cameras'].pop('CAMERA_4')
    else:
        request['lidar']['point_intensity_scale'] = 'guess'
    with pytest.raises(ValueError):
        adapter.handle(request)
    assert runtime.calls == []


@pytest.mark.parametrize('bad_path', ['/etc/passwd', '../outside.jpg', ''])
def test_sensor_paths_cannot_leave_data_root(tmp_path, bad_path):
    adapter, runtime, request = fixture(tmp_path)
    request['cameras']['CAMERA_1'] = bad_path
    with pytest.raises(ValueError):
        adapter.handle(request)
    assert runtime.calls == []


def test_sensor_symlink_and_parent_symlink_are_not_followed(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    (adapter.root/'alias.jpg').symlink_to(adapter.root/'camera_1.jpg')
    request['cameras']['CAMERA_1'] = 'alias.jpg'
    with pytest.raises(OSError):
        adapter.handle(request)
    (adapter.root/'alias_dir').symlink_to(adapter.root, target_is_directory=True)
    request['cameras']['CAMERA_1'] = 'alias_dir/camera_1.jpg'
    with pytest.raises(OSError):
        adapter.handle(request)
    assert runtime.calls == []


def test_image_dimensions_format_and_input_byte_bounds_are_checked(tmp_path):
    adapter, runtime, request = fixture(tmp_path, max_image_bytes=100)
    with pytest.raises(ValueError, match='byte limit'):
        adapter.handle(request)
    adapter.max_image_bytes = 1_000_000
    Image.new('RGB', (9, 6)).save(adapter.root/'camera_1.jpg')
    with pytest.raises(ValueError, match='dimensions'):
        adapter.handle(request)
    Image.new('RGB', (8, 6)).save(adapter.root/'camera_1.jpg', format='PNG')
    with pytest.raises(ValueError, match='JPEG'):
        adapter.handle(request)
    assert runtime.calls == []


def test_lidar_record_size_and_intensity_and_point_bounds_checked(tmp_path):
    adapter, runtime, request = fixture(tmp_path, max_points=1)
    points = adapter.root/'points.bin'
    points.write_bytes(b'x' * 17)
    with pytest.raises(ValueError, match='byte limit'):
        adapter.handle(request)
    points.write_bytes(b'x' * 15)
    with pytest.raises(ValueError, match='complete float32 XYZI'):
        adapter.handle(request)
    points.write_bytes(struct.pack('<ffff', 1., 0., 0., 256.))
    with pytest.raises(ValueError, match='Intensity'):
        adapter.handle(request)
    assert runtime.calls == []


def test_stream_keeps_logs_separate_and_recovers_after_validation_error(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    invalid = dict(request, frame_id='map')
    inp = io.BytesIO((json.dumps(invalid) + '\n' + json.dumps(request) + '\n').encode())
    out, log = io.StringIO(), io.StringIO()
    assert SERVE.serve_stream(adapter, inp, out, log) == 0
    responses = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [row['status'] for row in responses] == ['error', 'ok']
    assert 'mock model log' not in out.getvalue()
    assert 'mock model log' in log.getvalue()
    assert responses[1]['request_id'] == 'request_1'
    assert len(runtime.calls) == 1


def test_oversized_request_is_drained_without_reading_ahead_valid_frame(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    inp = io.BytesIO(b'x' * 2000 + b'\n' + json.dumps(request).encode() + b'\n')
    out, log = io.StringIO(), io.StringIO()
    assert SERVE.serve_stream(adapter, inp, out, log, max_line_bytes=1500) == 0
    responses = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [row['status'] for row in responses] == ['error', 'ok']
    assert 'max_line_bytes' in responses[0]['error']['message']
    assert len(runtime.calls) == 1


def test_whitespace_prefix_cannot_bypass_total_line_byte_limit(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    inp = io.BytesIO(b' ' * 2000 + json.dumps(request).encode() + b'\n')
    out, log = io.StringIO(), io.StringIO()
    assert SERVE.serve_stream(adapter, inp, out, log, max_line_bytes=1500) == 0
    response = json.loads(out.getvalue())
    assert response['status'] == 'error'
    assert 'max_line_bytes' in response['error']['message']
    assert runtime.calls == []


def test_inference_failure_is_fatal_and_never_replays_previous_output(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    def fail(info):
        raise ValueError('mock model shape failure')
    runtime.infer = fail
    line = json.dumps(request).encode() + b'\n'
    out, log = io.StringIO(), io.StringIO()
    assert SERVE.serve_stream(adapter, io.BytesIO(line + line), out, log) == 2
    responses = out.getvalue().splitlines()
    assert len(responses) == 1
    assert json.loads(responses[0])['status'] == 'error'
    assert 'packet' not in json.loads(responses[0])


def test_reference_runtime_uses_existing_parser_pipeline_collate_and_single_model_step(monkeypatch):
    events = []
    class Dataset:
        box_type_3d = 'mock_box_type'
        box_mode_3d = 'mock_box_mode'
        def parse_data_info(self, info):
            events.append('parse')
            return dict(info, parsed=True)
    class Model:
        def test_step(self, batch):
            events.append('model')
            assert batch == ['packed']
            return ['sample']
    def pipeline(parsed):
        events.append('pipeline')
        assert parsed['parsed']
        assert parsed['box_type_3d'] == 'mock_box_type'
        return 'packed'
    def collate(items):
        events.append('collate')
        return items
    runtime = SERVE.ReferenceRuntime.__new__(SERVE.ReferenceRuntime)
    runtime.dataset, runtime.pipeline, runtime.collate, runtime.model = Dataset(), pipeline, collate, Model()
    runtime.args = SimpleNamespace(device='cpu', amp=False)
    runtime.reference = SimpleNamespace(detection_row=lambda sample, args: detector_row('sample_1'))
    torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda **kw: nullcontext(),
                            device=lambda device: SimpleNamespace(type=device))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    assert runtime.infer({'sample_idx': 'sample_1'})['sample_idx'] == 'sample_1'
    assert events == ['parse', 'pipeline', 'collate', 'model']


def test_empty_input_is_clean_exit_without_inference(tmp_path):
    adapter, runtime, request = fixture(tmp_path)
    out, log = io.StringIO(), io.StringIO()
    assert SERVE.serve_stream(adapter, io.BytesIO(), out, log) == 0
    assert not out.getvalue()
    assert runtime.calls == []
