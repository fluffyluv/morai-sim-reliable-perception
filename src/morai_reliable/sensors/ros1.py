"""Optional read-only ROS1 subscriptions through roslibpy, without ROS imports."""

import threading
import time
import math
from collections import Counter
from copy import deepcopy

from .bundle import LatestSensorBundle, _header


class Ros1SensorReceiver:
    """Own five subscriptions, not the caller's ROS connection or any control.

    ``ros`` is an already-connected roslibpy.Ros-compatible client. Tests may
    inject ``topic_factory``. Callbacks retain one raw message per stream;
    validation/decoding runs only when the single consumer requests a bundle.
    An overloaded model therefore does not force decoding every discarded JPEG
    or block rosbridge's callback thread. No inference runs on that thread.
    """

    def __init__(self, ros, config, *, topic_factory=None):
        self.ros = ros
        self.config = config
        self.bundles = LatestSensorBundle(config)
        self._topic_factory = topic_factory
        self._topics = []
        self._condition = threading.Condition()
        self._closed = False
        self._pending = {}
        self.transport_counts = Counter()
        self._raw_epoch = 0
        self._last_source = {}
        self._connection_lost = False
        self._close_hook_registered = False

    @property
    def closed(self):
        with self._condition:
            return self._closed

    @property
    def connection_lost(self):
        """Sticky transport-loss flag; reconnect cannot validate old inputs."""
        with self._condition:
            return self._connection_lost

    def _on_transport_close(self, *args, **kwargs):
        with self._condition:
            self._connection_lost = True
            self._pending.clear()
            self._last_source.clear()
            self._raw_epoch += 1
            self.bundles.reset('transport_lost_flush')
            self._condition.notify_all()

    @property
    def epoch(self):
        """Thread-safe qualification epoch matching ``bundle.metadata``.

        This deliberately returns the decoded bundle epoch, not a raw callback
        counter: a source reset during decoding can cause additional flushing.
        Check this again before delivering an asynchronous inference response.
        """
        with self._condition:
            return self.bundles.epoch

    def _callback(self, key):
        def receive(message):
            if self._closed or self._connection_lost:
                return
            mono, wall = time.monotonic_ns(), time.time_ns()
            # ROS serialization already materializes one incoming message.
            # Reject oversized data before retaining it; never queue messages.
            limit = self.config.limits['max_cloud_bytes' if key == 'lidar' else 'max_image_bytes']
            data = message.get('data') if isinstance(message, dict) else None
            size_limit = ((limit + 2) // 3) * 4 if isinstance(data, str) else limit
            if not isinstance(data, (str, bytes, bytearray, list)) or len(data) > size_limit:
                with self._condition:
                    self._pending.pop(key, None)
                self.bundles.note_drop(key, 'invalid_input', 'Missing or oversized sensor data')
                return
            try:
                frame = (self.config.lidar['frame_id'] if key == 'lidar'
                         else self.config.cameras[key]['frame_id'])
                source_ns = _header(message, frame)
                # Own the small metadata and non-immutable data containers.
                # Base64 strings from rosbridge are immutable and need no copy.
                snapshot = dict(message)
                snapshot['header'] = deepcopy(message['header'])
                if 'fields' in message:
                    if not isinstance(message['fields'], list) or len(message['fields']) > 64:
                        raise ValueError('PointCloud2 fields must be a bounded list')
                    snapshot['fields'] = deepcopy(message['fields'])
                if isinstance(data, (list, bytearray)):
                    snapshot['data'] = bytes(data)
            except (ValueError, TypeError, OverflowError) as error:
                with self._condition:
                    self._pending.pop(key, None)
                self.bundles.note_drop(key, 'invalid_input', str(error))
                return
            with self._condition:
                if self._closed or self._connection_lost:
                    return
                if self.config.timing['mode'] == 'source_header' and source_ns > 0:
                    previous = self._last_source.get(key)
                    if previous is not None and source_ns < previous:
                        self._raw_epoch += 1
                        self._pending.clear()
                        self._last_source.clear()
                        self.bundles.reset()
                    self._last_source[key] = source_ns
                self.transport_counts['received'] += 1
                if key in self._pending:
                    self.transport_counts['replaced_pending_raw'] += 1
                self._pending[key] = (snapshot, mono, wall)
                self._condition.notify_all()
        return receive

    def start(self):
        if self._topics or self._closed:
            raise RuntimeError('Receiver can be started once')
        factory = self._topic_factory
        if factory is None:
            try:
                import roslibpy
            except ImportError as error:
                raise RuntimeError('Install the optional simulator dependencies for ROS subscriptions') from error
            factory = roslibpy.Topic
        # roslibpy emits close even when the socket reconnects before a polling
        # loop notices. DI clients without event hooks still require the owning
        # runner to check connection state; they cannot simulate this guarantee.
        if callable(getattr(self.ros, 'on', None)):
            self.ros.on('close', self._on_transport_close)
            self._close_hook_registered = True
        inputs = [(key, item['topic'], 'sensor_msgs/CompressedImage')
                  for key, item in self.config.cameras.items()]
        inputs.append(('lidar', self.config.lidar['topic'], 'sensor_msgs/PointCloud2'))
        try:
            for key, name, message_type in inputs:
                topic = factory(self.ros, name, message_type, queue_length=1)
                self._topics.append(topic)
                topic.subscribe(self._callback(key))
        except BaseException:
            self.close()
            raise
        return self

    def wait_bundle(self, timeout_s):
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError('timeout_s must be finite and nonnegative')
        deadline = time.monotonic() + timeout_s
        while True:
            with self._condition:
                if self._closed or self._connection_lost:
                    return None
                pending, self._pending = self._pending, {}
                selected_epoch = self._raw_epoch
            for key, (message, mono, wall) in pending.items():
                with self._condition:
                    if self._closed or self._connection_lost:
                        self.bundles.reset('decode_shutdown_flush')
                        return None
                if time.monotonic_ns() - mono > self.config.timing['max_age_s'] * 1e9:
                    self.bundles.note_drop(key, 'stale_receipt_before_decode')
                    continue
                try:
                    if key == 'lidar':
                        self.bundles.push_lidar(message, received_monotonic_ns=mono,
                                                received_unix_ns=wall)
                    else:
                        self.bundles.push_camera(key, message, received_monotonic_ns=mono,
                                                 received_unix_ns=wall)
                except (ValueError, TypeError, OSError, RuntimeError) as error:
                    self.bundles.note_drop(key, 'invalid_input',
                                           '{}: {}'.format(type(error).__name__, error))
            with self._condition:
                if self._closed or self._connection_lost:
                    self.bundles.reset('decode_shutdown_flush')
                    return None
                if selected_epoch != self._raw_epoch:
                    # A reset arrived while selected messages were decoding.
                    # Never mix/emit decoded old-epoch streams with new input.
                    self.bundles.reset('decode_epoch_changed_flush')
                    continue
                bundle = self.bundles.take()
            if bundle is not None:
                return bundle
            with self._condition:
                if self._closed or self._connection_lost:
                    return None
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                if not self._pending:
                    self._condition.wait(min(left, .25))

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._pending.clear()
            self._last_source.clear()
            self._raw_epoch += 1
            self.bundles.reset('receiver_closed_flush')
            self._condition.notify_all()
        if self._close_hook_registered:
            remove = getattr(self.ros, 'remove_listener', None)
            if callable(remove):
                try:
                    remove('close', self._on_transport_close)
                except Exception:
                    pass
            self._close_hook_registered = False
        for topic in self._topics:
            try:
                topic.unsubscribe()
            except Exception:
                pass
        self._topics = []
        with self._condition:
            self._pending.clear()
            self._condition.notify_all()
