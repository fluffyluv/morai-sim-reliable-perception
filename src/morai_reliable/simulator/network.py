"""Derive a minimal ROS1 profile from the user's same-build MRP save file."""
from copy import deepcopy
import json
from pathlib import Path

CAPTURE_TOPICS = {
    '/Ego_topic', '/Object_topic', '/CollisionData', '/ctrl_cmd',
    '/ScenarioLoad', '/SaveSensorData', '/Service_MoraiEventCmd',
}


def _topic(entry):
    key = 'EgoCtrlConfig' if entry.get('PUBSUB_TYPE') == 771 else 'config'
    return entry.get(key, {}).get('rosConfig', {}).get('Topic')


def minimal_network(document, host='127.0.0.1', port=9090):
    if not host or not 1 <= int(port) <= 65535:
        raise ValueError('A valid rosbridge host and port are required')
    result = deepcopy(document)
    egos = [ego for ego in result.get('egoNetworkData', []) if ego.get('UNIQUEID') == 0]
    if len(egos) != 1:
        raise ValueError('Expected exactly one Ego network entry with UNIQUEID=0')
    ego = egos[0]
    entries = [e for e in ego.get('listEgoNetworkInfo', []) if _topic(e) in CAPTURE_TOPICS]
    found = [_topic(e) for e in entries]
    if set(found) != CAPTURE_TOPICS or len(found) != len(CAPTURE_TOPICS):
        raise ValueError('Same-build template must contain each required topic exactly once; missing: ' + ', '.join(sorted(CAPTURE_TOPICS-set(found))))
    ego['connectedType'] = 3
    for entry in entries:
        entry['netType'] = 3
        key = 'EgoCtrlConfig' if entry.get('PUBSUB_TYPE') == 771 else 'config'
        cfg = entry[key]
        cfg['commType'] = 3
        cfg['rosConfig'].update({
            'RosBridgeIP': host, 'RosBridgePort': int(port),
            'RosBridgeServerUrl': 'ws://{}:{}'.format(host, int(port)),
            'RosMessageOnOff': True,
        })
    ego['listEgoNetworkInfo'] = entries
    result['egoNetworkData'] = [ego]
    return result


def prepare_network(template, output, host='127.0.0.1', port=9090):
    template, output = Path(template), Path(output)
    document = minimal_network(json.loads(template.read_text(encoding='utf-8')), host, port)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f:
        json.dump(document, f, indent=2)
        f.write('\n')
    return output
