"""Owned sequential JSONL model subprocess, independent of ROS and PyTorch.

The subprocess must implement the reference BEVFusion stdio protocol. Its
stdout is machine-only; stderr is retained verbatim while its ready record is
observed. A ready record does not mean CUDA kernels have been warmed.
"""

import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import subprocess
import threading
import time

from .contract import validate_packet


class WorkerError(RuntimeError):
    """Worker transport/protocol/lifecycle failure; old output is not reusable."""


class WorkerResponseError(WorkerError):
    """The worker explicitly rejected the current request or failed inference."""

    def __init__(self, detail):
        self.detail = detail
        super().__init__('Model worker returned an error: ' + json.dumps(detail, ensure_ascii=True))


class OwnedJsonlWorker:
    """Start one owned process group and allow one synchronous request at a time.

    No shell, automatic restart, old-response replay, or global process lookup
    is used. On any protocol/request failure the instance fails closed. Create
    a new instance/connection epoch only after the integration reviews recovery.

    ``close`` targets this host process group only. A Docker caller must also
    retain its explicit owned container identity and check container cleanup;
    killing a Docker CLI cannot prove an external daemon stopped its container.
    """

    def __init__(self, command, log_path, *, startup_timeout_s=300.,
                 request_timeout_s=120., max_response_bytes=4 * 1024 * 1024):
        if (not isinstance(command, (list, tuple)) or not command or
                not all(isinstance(v, str) and v and '\0' not in v for v in command)):
            raise ValueError('Worker command must be a nonempty argv list, without a shell')
        for name, value in (('startup_timeout_s', startup_timeout_s),
                            ('request_timeout_s', request_timeout_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be a finite positive number')
        if type(max_response_bytes) is not int or max_response_bytes < 1:
            raise ValueError('max_response_bytes must be a positive integer')
        self.command, self.log_path = list(command), Path(log_path)
        self.startup_timeout_s, self.request_timeout_s = float(startup_timeout_s), float(request_timeout_s)
        self.max_response_bytes = max_response_bytes
        self._process = None
        self._log = None
        self._threads = []
        self._operation_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._response_queue = queue.Queue(maxsize=1)
        self._ready = None
        self._failure = None
        self._expected_request_id = None
        self._started = False
        self._closed = False

    @property
    def failure(self):
        with self._state_lock:
            return self._failure

    @property
    def returncode(self):
        return None if self._process is None else self._process.poll()

    def _fail(self, error):
        if not isinstance(error, WorkerError):
            error = WorkerError(str(error))
        with self._state_lock:
            if self._failure is None:
                self._failure = error
        self._ready_event.set()

    def _check(self):
        failure = self.failure
        if failure is not None:
            raise failure
        if self._closed:
            raise WorkerError('Worker is closed')

    def _read_stdout(self):
        try:
            while True:
                line = self._process.stdout.readline(self.max_response_bytes + 1)
                if not line:
                    if not self._closed:
                        self._fail(WorkerError('Model worker stdout reached EOF'))
                    return
                if len(line) > self.max_response_bytes or not line.endswith(b'\n'):
                    self._fail(WorkerError('Worker response exceeded its byte bound or was unterminated'))
                    return
                try:
                    response = json.loads(line.decode('utf-8'))
                except (UnicodeError, ValueError) as error:
                    self._fail(WorkerError('Worker stdout is not one JSON object per line: ' + str(error)))
                    return
                with self._state_lock:
                    expected = self._expected_request_id
                    if expected is not None:
                        self._expected_request_id = None
                if expected is None:
                    self._fail(WorkerError('Unsolicited worker stdout without an in-flight request'))
                    return
                if (not isinstance(response, dict) or type(response.get('schema_version')) is not int or
                        response['schema_version'] != 1 or response.get('request_id') != expected):
                    self._fail(WorkerError('Worker response schema/request_id does not match the current request'))
                    return
                try:
                    self._response_queue.put_nowait(response)
                except queue.Full:
                    self._fail(WorkerError('Worker emitted more than one queued response'))
                    return
        except (OSError, ValueError) as error:
            if not self._closed:
                self._fail(WorkerError('Worker stdout reader failed: ' + str(error)))

    def _read_stderr(self):
        continuation = False
        try:
            while True:
                line = self._process.stderr.readline(65537)
                if not line:
                    if self._ready is None and not self._closed:
                        self._fail(WorkerError('Worker stderr closed before a ready record'))
                    return
                self._log.write(line)
                complete = line.endswith(b'\n')
                parse = not continuation and complete and len(line) <= 65536
                continuation = not complete
                if not parse:
                    continue
                try:
                    value = json.loads(line.decode('utf-8'))
                except (UnicodeError, ValueError):
                    continue  # Model/library stderr is allowed to be ordinary text.
                if isinstance(value, dict) and value.get('event') == 'ready':
                    with self._state_lock:
                        duplicate = self._ready is not None
                        if not duplicate:
                            self._ready = value
                    if duplicate:
                        self._fail(WorkerError('Worker emitted a duplicate ready record'))
                        return
                    self._ready_event.set()
        except (OSError, ValueError) as error:
            if not self._closed:
                self._fail(WorkerError('Worker stderr log/reader failed: ' + str(error)))

    def start(self, *, expected_frame_id, expected_calibration_sha256):
        """Start once and await the declared frame/calibration-ready record."""
        with self._operation_lock:
            if self._started or self._closed:
                raise WorkerError('Worker instances can only be started once')
            if not all(isinstance(v, str) and v for v in
                       (expected_frame_id, expected_calibration_sha256)):
                raise ValueError('Expected frame and calibration identity must be supplied')
            self._started = True
            try:
                with self._state_lock:
                    if self._closed:
                        raise WorkerError('Worker was closed during startup')
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    self._log = self.log_path.open('xb', buffering=0)
                    self._process = subprocess.Popen(
                        self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, bufsize=-1, start_new_session=True, shell=False)
                    os.set_blocking(self._process.stdin.fileno(), False)
                for target, name in ((self._read_stdout, 'model-worker-stdout'),
                                     (self._read_stderr, 'model-worker-stderr')):
                    thread = threading.Thread(target=target, name=name, daemon=True)
                    self._threads.append(thread)
                    thread.start()
                if not self._ready_event.wait(self.startup_timeout_s):
                    raise WorkerError('Model worker startup timed out before ready')
                self._check()
                ready = self._ready
                if (not isinstance(ready, dict) or ready.get('frame_id') != expected_frame_id or
                        ready.get('calibration_sha256') != expected_calibration_sha256 or
                        type(ready.get('request_schema_version')) is not int or
                        ready['request_schema_version'] != 1):
                    raise WorkerError('Worker ready record frame/calibration/request schema mismatch')
                return dict(ready)
            except Exception as error:
                self._fail(error)
                self.close()
                raise self.failure

    def _write_request(self, payload, deadline):
        offset, fd = 0, self._process.stdin.fileno()
        while offset < len(payload):
            self._check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerError('Worker request timed out while writing input')
            _, writable, _ = select.select([], [fd], [], min(remaining, .1))
            if not writable:
                continue
            try:
                offset += os.write(fd, payload[offset:])
            except BlockingIOError:
                continue

    def request(self, request):
        """Submit once and return this response's checked packet, or raise.

        Calls are serialized. The integration must apply bundle expiry/epoch
        checks separately; worker completion by itself is not freshness.
        """
        if (not isinstance(request, dict) or not isinstance(request.get('request_id'), str) or
                not request['request_id']):
            raise ValueError('Model request requires a nonempty request_id')
        try:
            payload = json.dumps(request, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'
        except (TypeError, ValueError) as error:
            raise ValueError('Model request is not finite JSON: ' + str(error)) from error
        if len(payload) > 65536:
            raise ValueError('Model request exceeds the reference 65536-byte line bound')
        with self._operation_lock:
            self._check()
            if self._process is None or self._ready is None:
                raise WorkerError('Worker must be started before a request')
            deadline = time.monotonic() + self.request_timeout_s
            try:
                with self._state_lock:
                    self._expected_request_id = request['request_id']
                self._write_request(payload, deadline)
                while True:
                    self._check()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise WorkerError('Model worker request timed out')
                    try:
                        response = self._response_queue.get(timeout=min(.05, remaining))
                        break
                    except queue.Empty:
                        continue
                self._check()
                if response.get('status') == 'error':
                    if set(response) != {'schema_version', 'request_id', 'status', 'error'}:
                        raise WorkerError('Worker error response contains invalid fields')
                    raise WorkerResponseError(response['error'])
                if (response.get('status') != 'ok' or
                        set(response) != {'schema_version', 'request_id', 'status', 'packet'}):
                    raise WorkerError('Worker success response contains invalid fields')
                packet = response['packet']
                validate_packet(packet)
                if packet['sample_id'] != request.get('sample_id'):
                    raise WorkerError('Worker packet sample_id differs from the current request')
                return packet
            except Exception as error:
                self._fail(error)
                self.close()
                raise self.failure

    def close(self):
        """Bounded TERM then KILL of this owned host group; safe to call twice."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        process = self._process
        if process is not None:
            # Even when the leader has exited, its children can still occupy
            # the owned session/group. Never match unrelated process names.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                self._fail(WorkerError('Owned worker process did not exit after SIGKILL'))
        self._ready_event.set()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=1.)
        if process is not None:
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self._log is not None:
            self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
