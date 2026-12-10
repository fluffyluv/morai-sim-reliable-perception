import json
from pathlib import Path
import pytest

from morai_reliable.config import load_config
from morai_reliable.simulator.network import CAPTURE_TOPICS, minimal_network, prepare_network


def fixture():
    return {'egoNetworkData': [
        {'UNIQUEID': 0, 'listEgoNetworkInfo': [
            {'PUBSUB_TYPE': 771 if topic == '/ctrl_cmd' else i,
             'netType': 1,
             'EgoCtrlConfig' if topic == '/ctrl_cmd' else 'config':
             {'commType': 1, 'rosConfig': {'Topic': topic}}}
            for i, topic in enumerate(sorted(CAPTURE_TOPICS))]},
        {'UNIQUEID': -100, 'listEgoNetworkInfo': []}]}


def test_minimal_network_is_copy_and_strips_simulator():
    source = fixture()
    got = minimal_network(source)
    assert len(got['egoNetworkData']) == 1
    assert len(source['egoNetworkData']) == 2
    assert len(got['egoNetworkData'][0]['listEgoNetworkInfo']) == 7
    assert source['egoNetworkData'][0]['listEgoNetworkInfo'][0]['netType'] == 1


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
