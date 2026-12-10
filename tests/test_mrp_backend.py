import time
from types import SimpleNamespace
import pytest
from morai_reliable.simulator.mrp import MRPBackend


class FakeTopic:
    published = []
    def __init__(self, client, name, typ):
        self.name = name
    def subscribe(self, cb):
        self.cb = cb
        if self.name == '/Ego_topic':
            cb({'position': {'x':1, 'y':2, 'z':3}, 'velocity': {'x':3, 'y':4, 'z':0}, 'heading': 61})
    def advertise(self): pass
    def unsubscribe(self): pass
    def unadvertise(self): pass
    def publish(self, message): self.published.append((self.name, message))


class FakeRos:
    is_connected = True
    def __init__(self, **kw): pass
    def run(self, **kw): pass
    def close(self): pass


def backend(**config):
    module = SimpleNamespace(Ros=FakeRos, Topic=FakeTopic, Message=dict, ServiceRequest=dict)
    return MRPBackend(config, _roslibpy=module).connect()


def test_doctor_does_not_publish_motion_or_capture():
    FakeTopic.published.clear()
    with backend() as b:
        result = b.doctor()
        assert result['state']['speed_mps'] == 5
        assert result['state']['heading_deg'] == 61
        assert result['state']['ego']['position']['x'] == 1
    assert not FakeTopic.published


def test_mrp_rejects_competition_heading_correction():
    with pytest.raises(ValueError):
        MRPBackend({'heading_offset_deg': -1.347})
    with pytest.raises(ValueError):
        MRPBackend({'profile': 'MR'})


def test_profile_case_is_not_a_runtime_incompatibility():
    assert MRPBackend({'profile': 'mrp'}).config['profile'] == 'MRP'
    assert MRPBackend({'profile': 'MrP'}).config['profile'] == 'MRP'


def test_capture_uses_default_writer_paths():
    FakeTopic.published.clear()
    with backend() as b:
        b.save_sensor_data()
    assert FakeTopic.published == [('/SaveSensorData', {'is_custom_file_name':False, 'custom_file_name':'', 'file_dir':''})]


def test_no_stale_ego_is_accepted():
    with backend(ego_max_age_s=0.001) as b:
        time.sleep(0.01)
        with pytest.raises(RuntimeError):
            b._wait_ego(0.01)


def test_rejects_absolute_simulator_scenario_path():
    with backend() as b:
        with pytest.raises(ValueError):
            b.load_scenario('/tmp/scenario.json')


def test_scenario_load_defaults_to_full_ego_reload_and_has_no_trial_load_ego_api():
    b = MRPBackend({})
    requests = []
    b._wait_ego = lambda *args, **kwargs: {'ready': True}
    b._publish = lambda key, payload: requests.append((key, payload))
    b.load_scenario('synthetic_scene')
    assert requests[-1][1]['load_network_connection_data'] is True
    assert requests[-1][1]['load_ego_vehicle_data'] is True
    assert requests[-1][1]['file_name'] == 'synthetic_scene.json'
    b.load_scenario('synthetic_scene.json')
    assert requests[-1][1]['file_name'] == 'synthetic_scene.json'
    with pytest.raises(TypeError):
        b.load_scenario('synthetic_scene', load_ego=False)
    with pytest.raises(ValueError):
        b.load_scenario('synthetic_scene', load_network='false')


def test_nonfinite_telemetry_is_not_zero_filled():
    with backend() as b:
        b._receive('ego', {'position': {'x':float('nan'), 'y':0, 'z':0}, 'velocity': {'x':0,'y':0,'z':0}, 'heading':0})
        with pytest.raises(RuntimeError):
            b.snapshot_state()


def test_missing_pose_is_not_treated_as_stationary_at_origin():
    with backend() as b:
        b._receive('ego', {})
        with pytest.raises(RuntimeError):
            b.snapshot_state()
