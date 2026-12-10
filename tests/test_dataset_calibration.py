"""Independent pinhole geometry examples, not an identity-only matrix test."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from morai_reliable.dataset.calibration import convert_sensor_config, multiply


def sensor_fixture():
    cameras = []
    for uid, yaw in enumerate((0, 90, -90, 180), 1):
        cameras.append({"m_SensorUniqueID": uid,
                        "pos": {"x": "1.0" if uid == 1 else "0.0", "y": "0.0", "z": "1.0"},
                        "rot": {"roll": "0.0", "pitch": "0.0", "yaw": str(yaw)},
                        "cc": {"sensorName": "ReaderCamera" + str(uid), "cameraResWidth": 640,
                               "cameraResHeight": 480, "cameraFOV": 90, "cameraType": 0,
                               "principalPoint": {"x": 320, "y": 240}, "lensDistortion": [0, 0, 0],
                               "focalLengthpixel": 123, "udpConfig": {"hostIP": "PRIVATE_DO_NOT_EXPORT"}}})
    return {"cameraList": cameras, "Lidar3DList": [{"m_SensorUniqueID": 5,
            "pos": {"x": 0, "y": 0, "z": 0}, "rot": {"roll": 0, "pitch": 0, "yaw": 0}}]}


class CalibrationTests(unittest.TestCase):
    def convert(self, root, raw):
        source = root / "sensor.json"
        source.write_text(json.dumps(raw))
        result = convert_sensor_config(source, root / "calibration.json")
        return json.loads(result.read_text())

    def test_frontal_camera_points_go_right_down_and_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.convert(root, sensor_fixture())
            camera = result["cameras"]["CAMERA_1"]
            self.assertAlmostEqual(camera["cam2img"][0][0], 320)
            # LiDAR point (6,-1,0) is five metres ahead of the camera at (1,0,1),
            # one metre right and one metre below it: optical (1,1,5).
            point = [6, -1, 0, 1]
            optical = [sum(a * b for a, b in zip(row, point)) for row in camera["lidar2cam"]]
            for observed, expected in zip(optical, [1, 1, 5, 1]):
                self.assertAlmostEqual(observed, expected)
            u = camera["cam2img"][0][0] * optical[0] / optical[2] + 320
            v = camera["cam2img"][1][1] * optical[1] / optical[2] + 240
            self.assertAlmostEqual(u, 384)
            self.assertAlmostEqual(v, 304)
            self.assertNotIn("PRIVATE_DO_NOT_EXPORT", json.dumps(result))
            self.assertNotIn(str(root), json.dumps(result))

    def test_left_camera_yaw_and_inverse_nonidentity(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.convert(Path(tmp), sensor_fixture())
            camera = result["cameras"]["CAMERA_2"]
            point = [0, 5, 1, 1]
            optical = [sum(a * b for a, b in zip(row, point)) for row in camera["lidar2cam"]]
            for observed, expected in zip(optical, [0, 0, 5, 1]):
                self.assertAlmostEqual(observed, expected)
            product = multiply(camera["lidar2cam"], camera["cam2lidar"])
            for i, row in enumerate(product):
                for j, value in enumerate(row):
                    self.assertAlmostEqual(value, float(i == j))

    def test_distorted_camera_is_not_falsely_declared_pinhole(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = sensor_fixture()
            raw["cameraList"][0]["cc"]["lensDistortion"] = [0.1, 0, 0]
            with self.assertRaisesRegex(ValueError, "undistorted pinhole"):
                self.convert(Path(tmp), raw)
            self.assertFalse((Path(tmp) / "calibration.json").exists())

    def test_multiple_lidars_need_explicit_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = sensor_fixture()
            raw["Lidar3DList"].append({"m_SensorUniqueID": 6,
                                      "pos": {"x": 1, "y": 2, "z": 3},
                                      "rot": {"roll": 0, "pitch": 0, "yaw": 0}})
            source = root / "sensor.json"
            source.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "Select a LiDAR ID"):
                convert_sensor_config(source, root / "calibration.json")
            convert_sensor_config(source, root / "calibration.json", lidar_id=6)
            result = json.loads((root / "calibration.json").read_text())
            self.assertEqual(result["lidar_directory"], "LIDAR_6")
            self.assertEqual([row[3] for row in result["lidar_to_ego"][:3]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
