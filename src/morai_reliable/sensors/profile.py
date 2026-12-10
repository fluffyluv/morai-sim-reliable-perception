"""Derive an explicit ROS1 sensor transport profile, preserving native geometry.

This function does not save files, contact MORAI, guess enum changes between
builds, alter capture choices, or enable other sensor/services. commType 3 is
the inspected MRP 26.R1.H3 ROS transport value; review another build separately.
"""

from copy import deepcopy
import ipaddress

from .bundle import _integer, _text


CAMERA_ENDPOINTS = {
    1: ('/sensor/camera/front/compressed', 'camera_front'),
    2: ('/sensor/camera/front_left/compressed', 'camera_front_left'),
    3: ('/sensor/camera/front_right/compressed', 'camera_front_right'),
    4: ('/sensor/camera/back/compressed', 'camera_back'),
}


def derive_ros_sensor_profile(inputdoc, host='127.0.0.1', port=9090):
    """Return a new 26.R1.H3-style profile; the caller owns save/load decisions."""
    _text(host, 'host')
    _integer(port, 'port', 1, 65535)
    if any(c.isspace() for c in host) or any(c in host for c in '/?#@'):
        raise ValueError('Host must be an IP address or DNS name, not a URL/path')
    try:
        address = ipaddress.ip_address(host)
        url_host = '[' + host + ']' if address.version == 6 else host
    except ValueError:
        if not all(c.isalnum() or c in '.-' for c in host):
            raise ValueError('Invalid rosbridge host')
        url_host = host
    if not isinstance(inputdoc, dict):
        raise ValueError('Sensor profile must be an object')
    cameras = inputdoc.get('cameraList')
    lidars = inputdoc.get('Lidar3DList')
    if (not isinstance(cameras, list) or len(cameras) != 4 or
            not isinstance(lidars, list) or len(lidars) != 1):
        raise ValueError('Reference live adapter requires four cameras and one 3D LiDAR')
    output = deepcopy(inputdoc)
    seen = set()

    def change(item, control_key, topic, frame):
        control = item.get(control_key)
        if not isinstance(control, dict) or not isinstance(control.get('rosConfig'), dict):
            raise ValueError('Saved sensor lacks the inspected MRP ROS configuration structure')
        control['commType'] = 3
        control['rosConfig'].update({
            'RosBridgeServerUrl': 'ws://{}:{}'.format(url_host, port),
            'RosBridgeIP': host, 'RosBridgePort': port, 'Topic': topic,
            'RosMessageOnOff': True, 'frameID': frame})

    for item in output['cameraList']:
        uid = _integer(item.get('m_SensorUniqueID'), 'camera sensor ID', 1)
        if uid not in CAMERA_ENDPOINTS or uid in seen:
            raise ValueError('Select the four reference camera IDs 1, 2, 3 and 4')
        seen.add(uid)
        change(item, 'cc', *CAMERA_ENDPOINTS[uid])
    lidar = output['Lidar3DList'][0]
    if lidar.get('m_SensorUniqueID') != 5:
        raise ValueError('Reference live adapter expects LiDAR sensor ID 5')
    change(lidar, 'lc', '/sensor/lidar1', 'lidar')
    return output
