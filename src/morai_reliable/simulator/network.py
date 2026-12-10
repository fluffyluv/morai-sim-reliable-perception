"""Prepare a ROS1 profile without reconstructing the vendor's saved layout.

The default keeps all rows, their order, and unknown metadata from the user's
same-build template. Only the capture interfaces are repointed. Other saved
interfaces can therefore still connect when the operator selects Connect; this
is not a network whitelist. Preparing the file itself never contacts MORAI or
invokes any interface.
"""
from copy import deepcopy
import json
from pathlib import Path

CAPTURE_TOPICS = {
    '/Ego_topic', '/Object_topic', '/CollisionData', '/ctrl_cmd',
    '/ScenarioLoad', '/SaveSensorData', '/Service_MoraiEventCmd',
}


def interface_config(entry):
    """Read the active vendor config, not the unused ctrl/config placeholder."""
    key = 'EgoCtrlConfig' if entry.get('PUBSUB_TYPE') == 771 else 'config'
    return entry.get(key, {})


def _topic(entry):
    return interface_config(entry).get('rosConfig', {}).get('Topic')


def capture_network(document, host='127.0.0.1', port=9090, *, minimal=False):
    """Repoint required Ego topics, preserving vendor structure by default.

    Sparse interface lists have not passed the MRP 26.R1.H3 connected check.
    ``minimal=True`` is an experimental opt-in for diagnosing other builds,
    not the profile recommended for capture.
    """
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
        missing = sorted(CAPTURE_TOPICS - set(found))
        duplicates = sorted(topic for topic in set(found) if found.count(topic) > 1)
        raise ValueError('Same-build template must contain each required topic exactly once; '
                         'missing: {}; duplicated: {}'.format(', '.join(missing), ', '.join(duplicates)))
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
    if minimal:
        ego['listEgoNetworkInfo'] = entries
        result['egoNetworkData'] = [ego]
    return result


def minimal_network(document, host='127.0.0.1', port=9090):
    """Experimental sparse profile; use :func:`capture_network` by default."""
    return capture_network(document, host, port, minimal=True)


def prepare_network(template, output, host='127.0.0.1', port=9090, *, minimal=False):
    template, output = Path(template), Path(output)
    document = capture_network(json.loads(template.read_text(encoding='utf-8')), host, port,
                               minimal=minimal)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f:
        json.dump(document, f, indent=2)
        f.write('\n')
    return output
