"""Real tiny CPU subprocess tests for the owned worker transport, not a model."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
import time

import pytest

from morai_reliable.perception.worker import OwnedJsonlWorker, WorkerError, WorkerResponseError


SHA = 'a' * 64
READY = dict(event='ready', adapter='synthetic_cpu_worker', calibration_sha256=SHA,
             frame_id='lidar', request_schema_version=1)
PACKET = dict(schema_version=1, kind='detections_3d', execution_mode='live',
              sample_id='synthetic_1', producer='synthetic_cpu_worker', frame_id='lidar',
              coordinate_frame='native_lidar', coordinate_convention='x_forward_y_left_z_up',
              box_origin='geometric_center', box_order=['cx', 'cy', 'cz', 'length', 'width', 'height', 'yaw_rad'],
              units=dict(position='m', size='m', yaw='rad'), classes=['vehicle', 'pedestrian', 'obstacle'],
              timestamps=dict(acquisition=dict(sec=1, nanosec=0, clock_domain='synthetic', source='synthetic_header')),
              detections=[])


def command(mode='normal', ready=None):
    script = '''
import json, os, signal, sys, time
MODE = MODE_VALUE
READY = READY_VALUE
PACKET = PACKET_VALUE
if MODE == 'no_ready':
    time.sleep(60)
if MODE == 'unsolicited':
    print('{"banner":"this is not a response"}', flush=True)
print('ordinary model load log', file=sys.stderr, flush=True)
print(json.dumps(READY), file=sys.stderr, flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if MODE == 'timeout':
        time.sleep(60)
    if MODE == 'eof':
        sys.exit(0)
    if MODE == 'invalid_json':
        print('not JSON', flush=True)
        continue
    if MODE == 'oversized':
        print('x' * 4096, flush=True)
        continue
    if MODE == 'partial_line':
        sys.stdout.write('{"partial":true}')
        sys.stdout.flush()
        sys.exit(0)
    if MODE == 'error':
        response = dict(schema_version=1, request_id=request['request_id'], status='error',
                        error=dict(type='ValueError', message='synthetic invalid bundle'))
    else:
        packet = json.loads(json.dumps(PACKET))
        packet['sample_id'] = request['sample_id'] if MODE != 'wrong_sample' else 'old_sample'
        if MODE == 'invalid_packet':
            packet['detections'] = [dict(class_id=0,class_name='vehicle', score=float('nan'), box=[1]*7)]
        response = dict(schema_version=1, request_id=request['request_id'], status='ok', packet=packet)
        if MODE == 'wrong_request':
            response['request_id'] = 'previous_request'
        if MODE == 'extra_field':
            response['velocity'] = [0,0,0]
    print(json.dumps(response), flush=True)
    if MODE == 'duplicate':
        print(json.dumps(response), flush=True)
'''
    script = script.replace('MODE_VALUE', repr(mode)).replace('READY_VALUE', repr(ready or READY))
    script = script.replace('PACKET_VALUE', repr(PACKET))
    return [sys.executable, '-u', '-c', script]


def worker(tmp_path, mode='normal', **kwargs):
    return OwnedJsonlWorker(command(mode), tmp_path / 'worker.stderr.log',
                            startup_timeout_s=1., request_timeout_s=1., **kwargs)


def start(value):
    return value.start(expected_frame_id='lidar', expected_calibration_sha256=SHA)


def request(number=1):
    return dict(request_id='request_' + str(number), sample_id='synthetic_' + str(number))


def test_one_loaded_process_handles_two_requests_keeps_stderr_and_exact_packet(tmp_path):
    with worker(tmp_path) as value:
        assert start(value) == READY
        pid = value._process.pid
        assert value.request(request()) == PACKET
        second = value.request(request(2))
        assert second['sample_id'] == 'synthetic_2' and value._process.pid == pid
        assert value.failure is None and value.returncode is None
    assert value.returncode is not None
    assert b'ordinary model load log\n' in (tmp_path / 'worker.stderr.log').read_bytes()
    assert json.dumps(READY).encode() in (tmp_path / 'worker.stderr.log').read_bytes()
    value.close()


def test_no_implicit_shell_or_empty_command():
    for argv in ('python script.py', [], [True], [''], ['a\0b']):
        with pytest.raises(ValueError, match='argv'):
            OwnedJsonlWorker(argv, 'unused.log')


@pytest.mark.parametrize('kwargs', [dict(startup_timeout_s=0), dict(request_timeout_s=float('inf')),
                                   dict(request_timeout_s=True), dict(max_response_bytes=0),
                                   dict(max_response_bytes=True)])
def test_resource_and_timeout_bounds_are_explicit(kwargs):
    with pytest.raises(ValueError):
        OwnedJsonlWorker(['python'], 'unused.log', **kwargs)


def test_startup_timeout_terminates_only_its_owned_process(tmp_path):
    value = OwnedJsonlWorker(command('no_ready'), tmp_path / 'worker.log', startup_timeout_s=.1)
    with pytest.raises(WorkerError, match='startup timed out'):
        start(value)
    assert value.returncode is not None and value.failure is not None


@pytest.mark.parametrize('change', [dict(frame_id='map'), dict(calibration_sha256='b' * 64),
                                   dict(request_schema_version=True)])
def test_ready_record_must_match_actual_frame_and_calibration(tmp_path, change):
    ready = dict(READY, **change)
    value = OwnedJsonlWorker(command(ready=ready), tmp_path / 'worker.log', startup_timeout_s=1.)
    with pytest.raises(WorkerError, match='ready record'):
        start(value)
    assert value.returncode is not None


@pytest.mark.parametrize('mode', ['invalid_json', 'wrong_request', 'wrong_sample',
                                 'invalid_packet', 'eof', 'partial_line', 'extra_field'])
def test_malformed_or_failed_response_is_never_old_output_and_fails_closed(tmp_path, mode):
    with worker(tmp_path, mode) as value:
        start(value)
        with pytest.raises(WorkerError):
            value.request(request())
        assert value.failure is not None and value.returncode is not None
        with pytest.raises(WorkerError):
            value.request(request(2))


def test_explicit_validation_error_has_inspectable_detail_and_no_packet(tmp_path):
    with worker(tmp_path, 'error') as value:
        start(value)
        with pytest.raises(WorkerResponseError) as info:
            value.request(request())
        assert info.value.detail == dict(type='ValueError', message='synthetic invalid bundle')


def test_response_byte_bound_is_applied_before_json_decoding(tmp_path):
    with worker(tmp_path, 'oversized', max_response_bytes=1024) as value:
        start(value)
        with pytest.raises(WorkerError, match='byte bound'):
            value.request(request())


def test_request_timeout_kills_worker_instead_of_reusing_previous_packet(tmp_path):
    value = OwnedJsonlWorker(command('timeout'), tmp_path / 'worker.log', request_timeout_s=.1)
    start(value)
    with pytest.raises(WorkerError, match='request timed out'):
        value.request(request())
    assert value.returncode is not None


def test_unsolicited_stdout_banner_is_not_a_model_response(tmp_path):
    value = worker(tmp_path, 'unsolicited')
    try:
        with pytest.raises(WorkerError, match='Unsolicited'):
            start(value)
            value.request(request())
    finally:
        value.close()


def test_duplicate_worker_response_is_protocol_failure_not_next_frame(tmp_path):
    value = worker(tmp_path, 'duplicate')
    start(value)
    try:
        try:
            value.request(request())
        except WorkerError:
            pass
        deadline = time.monotonic() + 1.
        while value.failure is None and time.monotonic() < deadline:
            time.sleep(.005)
        assert isinstance(value.failure, WorkerError)
        with pytest.raises(WorkerError):
            value.request(request(2))
    finally:
        value.close()


def test_thread_callers_are_serialized_to_one_inflight_request(tmp_path):
    with worker(tmp_path) as value:
        start(value)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(lambda n: value.request(request(n)), range(1, 9)))
        assert [p['sample_id'] for p in outputs] == ['synthetic_' + str(n) for n in range(1, 9)]


def test_bad_local_request_does_not_send_or_poison_healthy_model(tmp_path):
    with worker(tmp_path) as value:
        start(value)
        for invalid in ({}, dict(request_id='x', sample_id='s', other=float('nan')),
                        dict(request_id='x', sample_id='s', huge='x' * 70000)):
            with pytest.raises(ValueError):
                value.request(invalid)
        assert value.request(request()) == PACKET


def test_log_is_not_silently_overwritten_and_instance_cannot_restart(tmp_path):
    path = tmp_path / 'worker.stderr.log'
    path.write_bytes(b'preserve previous evidence\n')
    value = worker(tmp_path)
    with pytest.raises(WorkerError):
        start(value)
    assert path.read_bytes() == b'preserve previous evidence\n'
    with pytest.raises(WorkerError):
        start(value)


@pytest.mark.skipif(os.name != 'posix', reason='Linux process-group lifecycle')
def test_close_kills_owned_term_resistant_child_without_touching_caller(tmp_path):
    child_code = 'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)'
    script = '''
import json, subprocess, sys, time
child = subprocess.Popen([sys.executable, '-u', '-c', CHILD_CODE])
print('child_pid=' + str(child.pid), file=sys.stderr, flush=True)
print(json.dumps(READY), file=sys.stderr, flush=True)
for line in sys.stdin:
    pass
'''.replace('CHILD_CODE', repr(child_code)).replace('READY', repr(READY))
    value = OwnedJsonlWorker([sys.executable, '-u', '-c', script], tmp_path / 'worker.log')
    caller = os.getpid()
    start(value)
    value.close()
    assert value.returncode is not None and os.getpid() == caller
    pid_line = (tmp_path / 'worker.log').read_text().splitlines()[0]
    child_pid = int(pid_line.split('=')[1])
    # A terminated orphan can briefly remain as a zombie until its reaper runs.
    status = Path('/proc/{}/stat'.format(child_pid))
    assert not status.exists() or status.read_text().split()[2] == 'Z'
