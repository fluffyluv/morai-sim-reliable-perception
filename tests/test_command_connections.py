"""ROS graph diagnostics are informational, never a new vehicle-start gate."""
from collections import UserDict
from types import SimpleNamespace

from morai_reliable.simulator.mrp import MRPBackend


class ProbeService:
    calls = []

    def __init__(self, client, name, typename):
        assert name == '/rosapi/subscribers'
        assert typename == 'rosapi/Subscribers'

    def call(self, request, timeout):
        self.calls.append(request)
        topic = request['topic']
        return UserDict({'subscribers': ['/rosbridge_websocket'] if topic == '/ScenarioLoad' else []})


def test_graph_probe_records_missing_subscribers_without_raising():
    module = SimpleNamespace(Service=ProbeService, ServiceRequest=dict)
    backend = MRPBackend({}, _roslibpy=module)
    backend._client = object()
    report = backend.inspect_command_connections()
    assert report['status'] == 'observed'
    assert report['topics']['/ScenarioLoad']['subscriber_observed'] is True
    assert report['topics']['/SaveSensorData']['subscriber_observed'] is False
    assert report['topics']['/ctrl_cmd']['subscriber_observed'] is False
    assert 'start the bridge first' in report['recovery_hint']


def test_optional_diagnostic_unavailability_is_not_a_hard_failure():
    backend = MRPBackend({}, _roslibpy=SimpleNamespace())
    assert backend.inspect_command_connections()['status'] == 'unavailable'


def test_rosapi_failure_is_explicit_diagnostic_not_assumed_connected():
    class FailedService(ProbeService):
        def call(self, *_args, **_kwargs):
            raise RuntimeError('fixture service absent')
    backend = MRPBackend({}, _roslibpy=SimpleNamespace(Service=FailedService, ServiceRequest=dict))
    backend._client = object()
    report = backend.inspect_command_connections()
    assert report['status'] == 'partial'
    assert all(item['subscriber_observed'] is None for item in report['topics'].values())
    assert 'recovery_hint' not in report  # Unknown is not proof of absence.
