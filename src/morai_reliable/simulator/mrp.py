"""MRP ROS1/rosbridge adapter. Connecting never starts a controller or simulator."""
from copy import deepcopy
import math
from pathlib import Path
import threading
import time


class MRPBackend:
    """Dictionary-based transport keeps MRP message definitions out of the core wheel.

    The ROS master/rosbridge server must load the same MRP morai_msgs definitions.
    The optional roslibpy dependency is needed only when connecting to that server.
    """
    def __init__(self, config, *, _roslibpy=None):
        if str(config.get('profile', 'MRP')).upper() != 'MRP':
            raise ValueError('This public adapter targets MRP, not competition MR')
        if float(config.get('heading_offset_deg', 0)) != 0:
            raise ValueError('MRP uses heading_offset_deg=0; do not import the MR -1.347 degree correction')
        self.config = dict(config)
        self.config['profile'] = 'MRP'
        self._module = _roslibpy
        self._client = None
        self._topics = {}
        self._collision_publishers = []
        self._publisher_check_requested = 0.0
        self._publisher_check_completed = None
        self._publisher_request_id = 0
        self._collision_epoch = 0
        self._collision_latched = {}
        self._state = {'ego': None, 'objects': None, 'collision': None,
                       'ego_received_monotonic': None,
                       'objects_received_monotonic': None,
                       'collision_received_monotonic': None}
        self._lock = threading.Lock()
        self._timeout = float(config.get('rosbridge', {}).get('timeout_s', 10))
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError('rosbridge.timeout_s must be finite and positive')
        for key, default, positive in (
            ('ego_max_age_s', 2, True), ('stationary_speed_mps', 0.05, False),
            ('stationary_hold_s', 0.5, False),
        ):
            value = float(config.get(key, default))
            if not math.isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError('{} must be finite and {}'.format(key, 'positive' if positive else 'nonnegative'))

    def _invalidate(self):
        with self._lock:
            for key in self._state:
                self._state[key] = None
            self._collision_publishers = []
            self._publisher_check_requested = 0.0
            self._publisher_check_completed = None
            self._publisher_request_id += 1
            self._collision_epoch += 1
            self._collision_latched.clear()

    def connect(self):
        if self._client is not None:
            return self
        if self._module is None:
            try:
                import roslibpy
            except ImportError as e:
                raise RuntimeError('Install the live transport: pip install -e ".[simulator]"') from e
            self._module = roslibpy
        cfg = self.config.get('rosbridge', {})
        client = self._module.Ros(host=cfg.get('host', '127.0.0.1'), port=int(cfg.get('port', 9090)))
        self._invalidate()
        self._client = client
        try:
            client.run(timeout=self._timeout)
            for key, default, typename in (
                ('ego', '/Ego_topic', 'morai_msgs/EgoVehicleStatus'),
                ('objects', '/Object_topic', 'morai_msgs/ObjectStatusList'),
                ('collision', '/CollisionData', 'morai_msgs/CollisionData'),
            ):
                topic_key = 'object_topic' if key == 'objects' else key+'_topic'
                topic = self._module.Topic(client, self.config.get(topic_key, default), typename)
                if key == 'collision':
                    epoch = self._collision_epoch
                    topic.subscribe(lambda message, c=client, e=epoch:
                                    self._receive('collision', message, _client=c, _collision_epoch=e))
                else:
                    topic.subscribe(lambda message, k=key, c=client: self._receive(k, message, _client=c))
                self._topics[key] = topic
            for key, default, typename in (
                ('scenario', '/ScenarioLoad', 'morai_msgs/ScenarioLoad'),
                ('capture', '/SaveSensorData', 'morai_msgs/SaveSensorData'),
                ('control', '/ctrl_cmd', 'morai_msgs/CtrlCmd'),
            ):
                topic = self._module.Topic(client, self.config.get(key+'_topic', default), typename)
                topic.advertise()
                self._topics[key] = topic
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            raise
        return self

    @staticmethod
    def _collision_ids(message):
        objects = (message.get('collision_object', []) or []) + (message.get('collision_objecta', []) or [])
        return [obj.get('unique_id', obj.get('name', 'unknown')) for obj in objects]

    def _receive(self, key, message, _client=None, _collision_epoch=None):
        with self._lock:
            if _client is not None and self._client is not _client:
                return
            if key == 'collision' and _collision_epoch is not None and _collision_epoch != self._collision_epoch:
                return
            payload = deepcopy(dict(message))
            received = time.monotonic()
            self._state[key] = payload
            self._state[key+'_received_monotonic'] = received
            if key == 'collision':
                for ident in self._collision_ids(payload):
                    # A later empty contact message must not erase a brief hit
                    # before a polling validator or sensor writer observes it.
                    token = str(ident)
                    if token not in self._collision_latched:
                        self._collision_latched[token] = {
                            'id': ident, 'first_received_monotonic': received,
                            'last_received_monotonic': received, 'report_count': 1,
                        }
                    else:
                        entry = self._collision_latched[token]
                        entry['last_received_monotonic'] = received
                        entry['report_count'] += 1

    def _begin_collision_epoch(self):
        """Discard known old-scene evidence and reject already queued callbacks.

        A local subscription epoch is not a simulator acknowledgement: the
        CollisionData wire format has no scenario identifier. A newly delivered
        event with ambiguous server timing is conservatively retained.
        """
        with self._lock:
            self._collision_epoch += 1
            epoch = self._collision_epoch
            self._collision_latched.clear()
            self._state['collision'] = None
            self._state['collision_received_monotonic'] = None
            client = self._client
            old_topic = self._topics.get('collision')
        if old_topic is not None:
            old_topic.unsubscribe()
            topic = self._module.Topic(client, self.config.get('collision_topic', '/CollisionData'),
                                       'morai_msgs/CollisionData')
            self._topics['collision'] = topic
            topic.subscribe(lambda message, c=client, e=epoch:
                            self._receive('collision', message, _client=c, _collision_epoch=e))
        return epoch

    def snapshot_state(self):
        self._refresh_collision_publishers()
        with self._lock:
            state = deepcopy(self._state)
            state['collision_observation_active'] = bool(
                self._collision_publishers and self._client is not None
                and getattr(self._client, 'is_connected', False)
                and self._publisher_check_completed is not None
                and time.monotonic()-self._publisher_check_completed < 5.0)
            state['collision_publisher_check_monotonic'] = self._publisher_check_completed
            state['collision_publisher_checked_monotonic'] = self._publisher_check_completed
            state['collision_epoch'] = self._collision_epoch
            state['collision_events'] = deepcopy(list(self._collision_latched.values()))
            state['collision_ids'] = [entry['id'] for entry in self._collision_latched.values()]
        ego = state['ego']
        if ego is not None:
            position, velocity = ego.get('position', {}), ego.get('velocity', {})
            if any(k not in position or k not in velocity for k in ('x', 'y', 'z')) or 'heading' not in ego:
                raise RuntimeError('Incomplete MRP Ego telemetry; pose, velocity and heading must be explicit')
            speed = math.sqrt(sum(float(velocity[k])**2 for k in ('x', 'y', 'z')))
            values = [float(position[k]) for k in ('x', 'y', 'z')]+[speed, float(ego['heading'])]
            if not all(math.isfinite(x) for x in values):
                raise RuntimeError('MRP Ego telemetry contains non-finite pose or speed')
            state.update(zip(('x', 'y', 'z', 'speed_mps', 'heading_deg'), values))
        collision = state['collision'] or {}
        state['latest_collision_ids'] = self._collision_ids(collision)
        state['profile'] = 'MRP'
        state['heading_offset_deg'] = 0.0
        return state

    def _refresh_collision_publishers(self):
        if self._client is None or not hasattr(self._module, 'Service'):
            return
        now = time.monotonic()
        if now-self._publisher_check_requested < 1.0:
            return
        self._publisher_check_requested = now
        self._publisher_request_id += 1
        request_id, client = self._publisher_request_id, self._client
        def received(result):
            with self._lock:
                if self._client is not client or request_id != self._publisher_request_id or time.monotonic()-now > 3:
                    return
                self._collision_publishers = list(result.get('publishers', []))
                self._publisher_check_completed = now
        def failed(_):
            with self._lock:
                if self._client is not client or request_id != self._publisher_request_id:
                    return
                self._collision_publishers = []
                self._publisher_check_completed = now
        service = self._module.Service(self._client, '/rosapi/publishers', 'rosapi/Publishers')
        service.call(self._module.ServiceRequest({'topic': self.config.get('collision_topic', '/CollisionData')}), received, failed)

    def _fresh_ego(self, after=None):
        if self._client is None or not getattr(self._client, 'is_connected', False):
            return None
        state = self.snapshot_state()
        received = state['ego_received_monotonic']
        age = float(self.config.get('ego_max_age_s', 2))
        if received is None or time.monotonic()-received > age or (after is not None and received <= after):
            return None
        return state

    def _wait_ego(self, timeout, after=None):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            state = self._fresh_ego(after)
            if state is not None:
                return state
            time.sleep(0.02)
        raise RuntimeError('No fresh MRP /Ego_topic telemetry; load the same-build network and Connect')

    def _publish(self, key, payload):
        if self._client is None:
            raise RuntimeError('Backend is not connected')
        self._topics[key].publish(self._module.Message(payload))

    def load_scenario(self, name, load_network=True):
        name = str(name)
        if not isinstance(load_network, bool):
            raise ValueError('Scenario load_network must be a boolean')
        if Path(name).name != name or not name or '\\' in name:
            raise ValueError('ScenarioLoad accepts a simulator-installed basename, not a host path')
        # Use the explicit installed JSON filename for both collector and
        # validator. This removes basename ambiguity; it is not a substitute
        # for connecting MRP's separate Publisher/Subscriber interfaces.
        if not name.lower().endswith('.json'):
            name += '.json'
        self._wait_ego(self._timeout)
        self._begin_collision_epoch()
        # Re-subscribing can deliver a retained pre-load message immediately.
        # Reset again immediately before issuing the load, never after waiting
        # for Ego or sensor files: those waits can contain genuine new contacts.
        with self._lock:
            self._collision_latched.clear()
            self._state['collision'] = None
            self._state['collision_received_monotonic'] = None
        issued = time.monotonic()
        self._publish('scenario', {
            'file_name': name, 'load_network_connection_data': bool(load_network),
            'delete_all': False, 'load_ego_vehicle_data': True,
            'load_surrounding_vehicle_data': True, 'load_pedestrian_data': True,
            'load_obstacle_data': True, 'set_pause': False,
        })
        # Fresh telemetry proves connectivity, not correct scene installation.
        # Capture/validation runners independently verify the expected pose or goal.
        return self._wait_ego(self._timeout, after=issued)

    def save_sensor_data(self):
        self._wait_ego(self._timeout)
        self._publish('capture', {'is_custom_file_name': False, 'custom_file_name': '', 'file_dir': ''})

    def _brake(self):
        self._publish('control', {'longlCmdType': 1, 'accel': 0.0, 'brake': 1.0,
                                  'front_steer': 0.0, 'rear_steer': 0.0,
                                  'velocity': 0.0, 'acceleration': 0.0})

    def park_and_check(self, timeout_s=10):
        """Brake, then request P; verify service acknowledgement and fresh rest."""
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValueError('Park timeout must be finite and positive')
        end = time.monotonic()+float(timeout_s)
        threshold = float(self.config.get('stationary_speed_mps', 0.05))
        hold = float(self.config.get('stationary_hold_s', 0.5))
        if threshold < 0 or hold < 0 or float(timeout_s) <= 0:
            raise ValueError('Invalid Park verification thresholds')
        self._wait_ego(min(self._timeout, float(timeout_s)))
        while time.monotonic() < end:
            self._brake()
            state = self._fresh_ego()
            if state and state['speed_mps'] <= threshold:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError('Ego did not stop before requesting Park')
        service_name = self.config.get('event_service', '/Service_MoraiEventCmd')
        service = self._module.Service(self._client, service_name, 'morai_msgs/MoraiEventCmdSrv')
        request = self._module.ServiceRequest({'request': {
            'option': 2, 'ctrl_mode': 3, 'gear': 1,
            'lamps': {'turnSignal': 0, 'emergencySignal': 0}, 'set_pause': False,
        }})
        # During ScenarioLoad, Ego can resume before MRP re-advertises this
        # service. Retry only rosbridge's explicit pre-dispatch absence error,
        # within the original deadline. A timeout/other failure is ambiguous
        # and must not trigger blind command replay.
        attempts = 0
        while time.monotonic() < end:
            attempts += 1
            try:
                result = service.call(request, timeout=max(0.01, end-time.monotonic()))
                break
            except Exception as error:
                exception_type = getattr(self._module, 'ServiceException', ())
                if (not isinstance(error, exception_type) or
                        str(error) != 'Service {} does not exist'.format(service_name)):
                    raise
                self._brake()
                time.sleep(min(0.1, max(0, end-time.monotonic())))
        else:
            raise RuntimeError('MRP Park service unavailable before deadline: ' + service_name)
        response = dict(result).get('response', {})
        if int(response.get('gear', -1)) != 1:
            raise RuntimeError('MRP did not acknowledge gear P: {}'.format(result))
        began, last_stamp = None, None
        while time.monotonic() < end:
            self._brake()
            state = self._fresh_ego()
            if state is None:
                began = None
            elif state['ego_received_monotonic'] != last_stamp:
                last_stamp = state['ego_received_monotonic']
                if state['speed_mps'] <= threshold:
                    began = began if began is not None else time.monotonic()
                    if time.monotonic()-began >= hold:
                        return {'park_verified': True, 'gear': 1, 'speed_mps': state['speed_mps'],
                                'service_response': dict(result), 'service_attempts': attempts,
                                'ego_received_monotonic': last_stamp}
                else:
                    began = None
            time.sleep(0.05)
        raise RuntimeError('Park acknowledged, but fresh stationary telemetry did not hold long enough')

    def doctor(self, timeout_s=None):
        state = self._wait_ego(timeout_s or self._timeout)
        return {'connected': True, 'profile': 'MRP', 'fresh_ego': True,
                'state': state, 'collision_message_observed': state['collision_received_monotonic'] is not None,
                'command_connections': self.inspect_command_connections(),
                'note': 'Read-only connectivity test; no scenario, capture, gear or motion command sent.'}

    def inspect_command_connections(self):
        """Best-effort ROS graph diagnostics, never a control-start gate.

        A publishing Ego alone does not prove that MRP consumes save/load
        commands. rosbridge aggregates clients into one ROS node, so graph
        subscribers are useful evidence but not proof of simulator delivery.
        """
        report = {'status': 'observed', 'topics': {},
                  'limitation': 'ROS graph observation only; a subscriber is not a simulator acknowledgement.'}
        if self._client is None or not hasattr(self._module, 'Service'):
            report['status'] = 'unavailable'
            return report
        for key, default in (('scenario', '/ScenarioLoad'),
                             ('capture', '/SaveSensorData'),
                             ('control', '/ctrl_cmd')):
            topic = self.config.get(key + '_topic', default)
            try:
                service = self._module.Service(self._client, '/rosapi/subscribers', 'rosapi/Subscribers')
                response = service.call(self._module.ServiceRequest({'topic': topic}),
                                        timeout=min(self._timeout, 2.0))
                nodes = dict(response).get('subscribers', [])
                report['topics'][topic] = {'subscriber_observed': bool(nodes),
                                           'subscriber_nodes': list(nodes)}
            except Exception as error:
                report['status'] = 'partial'
                report['topics'][topic] = {'subscriber_observed': None,
                                           'diagnostic_error': type(error).__name__ + ': ' + str(error)}
        if any(row['subscriber_observed'] is False for row in report['topics'].values()):
            report['recovery_hint'] = (
                'MRP may publish Ego while its command subscriptions are disconnected. '
                'With Ego parked, start the bridge first, then Load the same-build full ROS '
                'network in MRP and reconnect Cmd Control and Publisher/Subscriber/Service. '
                'Run doctor --live again. Do not disable network reload as a blind workaround; '
                'this graph diagnostic is not a simulator acknowledgement or a start gate.')
        return report

    def close(self):
        if self._client is None:
            self._invalidate()
            return
        for key, topic in self._topics.items():
            try:
                topic.unsubscribe() if key in ('ego', 'objects', 'collision') else topic.unadvertise()
            except Exception:
                pass
        try:
            self._client.close()
        finally:
            self._client = None
            self._topics.clear()
            self._invalidate()

    def __enter__(self):
        return self.connect()

    def __exit__(self, *_):
        self.close()
