"""Derive model calibration from the reader's saved MORAI Sensor JSON.

Matrix conventions follow the original dataset collector's
dynamic_capture_metadata.normalized_sensor_calibration and the independently
used build_fastbev_sunny13_1500_dataset.calibration_from_sensor_config helpers.
This module does not copy ROS/network endpoints into its public output.
"""

import math
from pathlib import Path

from .common import atomic_json, read_json, sha256
from .native import rotation


OPTICAL_TO_PHYSICAL = ((0., 0., 1.), (-1., 0., 0.), (0., -1., 0.))


def multiply(left, right):
    return [[sum(a * b for a, b in zip(row, column)) for column in zip(*right)] for row in left]


def rigid(rotation_matrix, translation):
    return [list(rotation_matrix[i]) + [translation[i]] for i in range(3)] + [[0., 0., 0., 1.]]


def invert_rigid(matrix):
    transpose = [[matrix[j][i] for j in range(3)] for i in range(3)]
    translation = [-sum(transpose[i][j] * matrix[j][3] for j in range(3)) for i in range(3)]
    return rigid(transpose, translation)


def sensor_transform(item, optical=False):
    angles = [math.radians(float(item["rot"][key])) for key in ("roll", "pitch", "yaw")]
    position = [float(item["pos"][key]) for key in ("x", "y", "z")]
    if not all(math.isfinite(value) for value in angles + position):
        raise ValueError("Sensor pose must contain finite degree/metre values")
    physical = rotation(angles)
    return rigid(multiply(physical, OPTICAL_TO_PHYSICAL) if optical else physical, position)


def convert_sensor_config(sensor_config_path, output_path, camera_ids=None, lidar_id=None):
    """Convert four pinhole cameras and one LiDAR, rejecting unsupported optics.

    IDs refer to MORAI m_SensorUniqueID, hence CAMERA_<id> and LIDAR_<id> native
    save directories. When several LiDARs or more than four cameras are saved,
    the caller must explicitly select the intended model inputs.
    """
    source = Path(sensor_config_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Use a new calibration output; existing calibration is not replaced")
    raw = read_json(source)
    all_cameras = raw.get("cameraList", [])
    all_lidars = raw.get("Lidar3DList", [])
    if camera_ids is None:
        camera_ids = sorted(int(camera["m_SensorUniqueID"]) for camera in all_cameras)
    else:
        camera_ids = [int(value) for value in camera_ids]
    if len(camera_ids) != 4 or len(set(camera_ids)) != 4:
        raise ValueError("Select exactly four unique camera IDs for the reference BEVFusion model")
    by_camera_id = {}
    for camera in all_cameras:
        uid = int(camera["m_SensorUniqueID"])
        if uid in by_camera_id:
            raise ValueError("Duplicate native camera sensor ID")
        by_camera_id[uid] = camera
    if not all(uid in by_camera_id for uid in camera_ids):
        raise ValueError("Selected camera sensor ID is absent from this saved Sensor JSON")
    if lidar_id is None:
        if len(all_lidars) != 1:
            raise ValueError("Select a LiDAR ID when the Sensor JSON does not contain exactly one")
        lidar = all_lidars[0]
    else:
        selected = [item for item in all_lidars if int(item["m_SensorUniqueID"]) == int(lidar_id)]
        if len(selected) != 1:
            raise ValueError("Selected LiDAR ID is absent or duplicated")
        lidar = selected[0]
    lidar_to_ego = sensor_transform(lidar)
    ego_to_lidar = invert_rigid(lidar_to_ego)
    cameras = {}
    for uid in camera_ids:
        item = by_camera_id[uid]
        cc = item["cc"]
        width, height = int(cc["cameraResWidth"]), int(cc["cameraResHeight"])
        fov = float(cc["cameraFOV"])
        principal = [float(cc["principalPoint"][key]) for key in ("x", "y")]
        distortion = [float(value) for value in cc.get("lensDistortion", [])]
        if width <= 0 or height <= 0 or not 0 < fov < 180 or not all(math.isfinite(v) for v in principal + distortion):
            raise ValueError("Invalid camera resolution/FOV/principal point/distortion")
        if any(abs(value) > 1.e-10 for value in distortion) or int(cc.get("cameraType", 0)) != 0:
            raise ValueError("Reference adapter supports undistorted pinhole cameras; rectify other optics explicitly")
        focal = width / (2 * math.tan(math.radians(fov) / 2))
        camera_to_ego = sensor_transform(item, optical=True)
        camera_to_lidar = multiply(ego_to_lidar, camera_to_ego)
        cameras["CAMERA_" + str(uid)] = {
            "sensor_name": str(cc.get("sensorName", "")), "sensor_unique_id": uid,
            "width": width, "height": height,
            "cam2img": [[focal, 0., principal[0]], [0., focal, principal[1]], [0., 0., 1.]],
            "lidar2cam": invert_rigid(camera_to_lidar), "cam2lidar": camera_to_lidar,
            "camera_optical_to_ego": camera_to_ego,
            "horizontal_fov_deg": fov, "source_focal_length_pixel": cc.get("focalLengthpixel"),
            "distortion": distortion,
        }
    result = {
        "schema_version": 1, "simulator": "MRP", "source_sensor_sha256": sha256(source),
        "lidar_coordinate_convention": "x_forward_y_left_z_up",
        "camera_coordinate_convention": "x_right_y_down_z_forward",
        "matrix_convention": "row-major, column vectors; p_destination = T_destination_from_source @ p_source",
        "camera_order": ["CAMERA_" + str(uid) for uid in camera_ids],
        "lidar_sensor_unique_id": int(lidar["m_SensorUniqueID"]),
        "lidar_directory": "LIDAR_" + str(int(lidar["m_SensorUniqueID"])),
        "lidar_to_ego": lidar_to_ego, "ego_to_lidar": ego_to_lidar,
        "cameras": cameras,
        "intrinsic_policy": "focal = image_width/(2*tan(horizontal_FOV/2)); principal point from saved Sensor JSON numeric fields",
        "limitations": [
            "Load this exact Sensor JSON in MRP. A filename alone does not confirm live sensor settings.",
            "Check derived projections against native BBox3D/pixels after a new simulator or sensor change.",
            "Timestamp synchronization/exposure latency is not inferred by calibration conversion.",
        ],
    }
    atomic_json(output, result)
    return output
