import json
from pathlib import Path
import pytest

from morai_reliable.config import load_config
from morai_reliable.cli import main
from morai_reliable.simulator.network import CAPTURE_TOPICS, capture_network, minimal_network, prepare_network


def fixture():
    return {'egoNetworkData': [
        {'UNIQUEID': 0, 'listEgoNetworkInfo': [
            {'PUBSUB_TYPE': 771 if topic == '/ctrl_cmd' else i,
             'netType': 1,
             'EgoCtrlConfig' if topic == '/ctrl_cmd' else 'config':
             {'commType': 1, 'rosConfig': {'Topic': topic}}}
            for i, topic in enumerate(sorted(CAPTURE_TOPICS))]},
        {'UNIQUEID': -100, 'listEgoNetworkInfo': []}]}


def vendor_layout_fixture():
    """Synthetic values with the observed 26.R1.H3 control-key/list shape."""
    document = fixture()
    document['schema_extension'] = {'preserve': True}
    ego = document['egoNetworkData'][0]
    ego.update({'frameRate': 50, 'vendor_extension': {'keep': ['unchanged']}})
    ids = {'/ctrl_cmd': 771, '/CollisionData': 261, '/Ego_topic': 770,
           '/Object_topic': 772, '/SaveSensorData': 266,
           '/ScenarioLoad': 783, '/Service_MoraiEventCmd': 780}
    for entry in ego['listEgoNetworkInfo']:
        key = 'EgoCtrlConfig' if entry['PUBSUB_TYPE'] == 771 else 'config'
        topic = entry[key]['rosConfig']['Topic']
        entry['PUBSUB_TYPE'] = ids[topic]
        unused_key = 'config' if key == 'EgoCtrlConfig' else 'EgoCtrlConfig'
        entry[unused_key] = {'commType': 0, 'rosConfig': {'Topic': '/unused_placeholder'}}
        entry[key]['rosConfig'].update({'handlerType': 1 if topic in
                ('/ctrl_cmd', '/SaveSensorData', '/ScenarioLoad') else 0,
                'ConnectionTimeout': 1000})
    ego['listEgoNetworkInfo'].insert(2, {'PUBSUB_TYPE': 259, 'netType': 3,
            'config': {'commType': 3, 'rosConfig': {'Topic': '/SetTrafficLight',
                'RosBridgeIP': '192.0.2.2', 'RosMessageOnOff': False}}})
    document['egoNetworkData'][1].update({'frameRate': 25, 'listEgoNetworkInfo': [
        {'PUBSUB_TYPE': 260, 'netType': 3, 'config': {'commType': 3,
             'rosConfig': {'Topic': '/ego_setting', 'RosBridgeIP': '192.0.2.3'}}}]})
    return document


def test_capture_network_preserves_vendor_layout_and_only_repoints_required():
    source = vendor_layout_fixture()
    before = json.dumps(source, sort_keys=True)
    got = capture_network(source, '192.0.2.10', 9190)
    assert json.dumps(source, sort_keys=True) == before
    assert list(got) == list(source)
    assert got['schema_extension'] == source['schema_extension']
    assert got['egoNetworkData'][1] == source['egoNetworkData'][1]
    old_ego, new_ego = source['egoNetworkData'][0], got['egoNetworkData'][0]
    assert new_ego['frameRate'] == old_ego['frameRate']
    assert new_ego['vendor_extension'] == old_ego['vendor_extension']
    assert [e['PUBSUB_TYPE'] for e in new_ego['listEgoNetworkInfo']] == [
        e['PUBSUB_TYPE'] for e in old_ego['listEgoNetworkInfo']]
    for old, new in zip(old_ego['listEgoNetworkInfo'], new_ego['listEgoNetworkInfo']):
        key = 'EgoCtrlConfig' if old['PUBSUB_TYPE'] == 771 else 'config'
        if old[key]['rosConfig']['Topic'] not in CAPTURE_TOPICS:
            assert new == old
            continue
        unused = 'config' if key == 'EgoCtrlConfig' else 'EgoCtrlConfig'
        assert new[unused] == old[unused]
        assert new[key]['rosConfig']['handlerType'] == old[key]['rosConfig']['handlerType']
        assert new[key]['rosConfig']['ConnectionTimeout'] == 1000
        assert new[key]['rosConfig']['RosBridgeServerUrl'] == 'ws://192.0.2.10:9190'
        assert new[key]['rosConfig']['RosMessageOnOff'] is True
        assert new['netType'] == new[key]['commType'] == 3


def test_minimal_network_is_copy_and_strips_simulator():
    source = fixture()
    got = minimal_network(source)
    assert len(got['egoNetworkData']) == 1
    assert len(source['egoNetworkData']) == 2
    assert len(got['egoNetworkData'][0]['listEgoNetworkInfo']) == 7
    assert source['egoNetworkData'][0]['listEgoNetworkInfo'][0]['netType'] == 1


def test_prepare_network_preserves_by_default_and_minimal_requires_opt_in(tmp_path):
    source = vendor_layout_fixture()
    template = tmp_path/'template.json'
    template.write_text(json.dumps(source))
    output = prepare_network(template, tmp_path/'default.json')
    assert json.loads(output.read_text()) == capture_network(source)
    sparse = prepare_network(template, tmp_path/'minimal.json', minimal=True)
    assert json.loads(sparse.read_text()) == minimal_network(source)


def test_prepare_network_cli_reports_preserved_interfaces(tmp_path, capsys):
    template, output = tmp_path/'template.json', tmp_path/'output.json'
    template.write_text(json.dumps(vendor_layout_fixture()))
    assert main(['prepare-network', '--template', str(template), '--output', str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['profile_mode'] == 'preserve_vendor_layout'
    assert 'non-capture interfaces are preserved' in report['note']
    assert len(json.loads(output.read_text())['egoNetworkData']) == 2


def test_duplicate_required_topic_is_rejected():
    source = fixture()
    source['egoNetworkData'][0]['listEgoNetworkInfo'].append(
        source['egoNetworkData'][0]['listEgoNetworkInfo'][0].copy())
    with pytest.raises(ValueError, match='duplicated:'):
        capture_network(source)


def test_network_refuses_missing_capture_and_overwrite(tmp_path):
    source = fixture()
    source['egoNetworkData'][0]['listEgoNetworkInfo'].pop()
    with pytest.raises(ValueError):
        minimal_network(source)
    p = tmp_path/'template.json'; p.write_text(json.dumps(fixture()))
    out = tmp_path/'network.json'
    prepare_network(p, out)
    with pytest.raises(FileExistsError):
        prepare_network(p, out)


def test_env_expansion_requires_explicit_values(tmp_path, monkeypatch):
    p = tmp_path/'config.json'; p.write_text('{"path":"${MY_MRP_ROOT}/SensorData"}')
    monkeypatch.delenv('MY_MRP_ROOT', raising=False)
    with pytest.raises(ValueError):
        load_config(p)
    monkeypatch.setenv('MY_MRP_ROOT', '/tmp/mrp')
    assert load_config(p)['path'] == '/tmp/mrp/SensorData'
