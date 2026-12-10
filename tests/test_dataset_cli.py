"""External-working-directory CLI checks, without a simulator or user aliases."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DatasetCLITests(unittest.TestCase):
    def command(self, cwd, *args):
        environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-m", "morai_reliable.cli", "dataset", *args],
                              cwd=str(cwd), env=environment, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=10)

    def prepare(self, root):
        # A minimal user-owned MRP-shaped file. No simulator assets are bundled.
        scene = {"mapInfo": {"mapName": "TEST_MAP"},
                 "egoVehicle": {"initPosition": {"gear": 1, "pos": {"x": 0, "y": 0, "z": 0},
                                                  "rot": {"roll": "0.0", "pitch": "0.0", "yaw": "0.0"}}},
                 "objectList": [{"UNIQUEID": 77, "initTransform": {"pos": {"x": 10., "_x": "10.000", "y": 0., "z": 0.}}}]}
        network = {"egoNetworkData": [{"UNIQUEID": 0, "listEgoNetworkInfo": [
            {"config": {"rosConfig": {"Topic": topic, "RosMessageOnOff": True}}}
            for topic in ("/ScenarioLoad", "/SaveSensorData", "/Ego_topic", "/Object_topic", "/ctrl_cmd")]}]}
        config_dir = root / "configuration"
        config_dir.mkdir()
        (config_dir / "saved_scene.json").write_text(json.dumps(scene))
        (config_dir / "saved_network.json").write_text(json.dumps(network))
        config = {"simulator": "MRP", "map_name": "TEST_MAP", "network_template": "saved_network.json",
                  "templates": [{"path": "saved_scene.json", "id": "layout_x", "split": "train"}],
                  "scenes_per_template": 1, "environment": {"weather": "foggy", "time_hour": 11},
                  "randomization": [{"path": "/egoVehicle/initPosition/rot/yaw", "choices": [45.]},
                                    {"paths": ["/objectList/0/initTransform/pos/x", "/objectList/0/initTransform/pos/_x"],
                                     "choices": [15.25]}]}
        config_path = config_dir / "campaign.json"
        config_path.write_text(json.dumps(config))
        return config_path

    def test_generate_resolves_templates_from_config_not_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.prepare(root)
            cwd = root / "other_shell_directory"
            cwd.mkdir()
            output = root / "result"
            process = self.command(cwd, "generate", "--config", str(config), "--output", str(output))
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(process.stdout)
            manifest = json.loads(Path(result["manifest"]).read_text())
            self.assertEqual(manifest["expected_environment"], {"weather": "foggy", "time_hour": 11})
            scenario = json.loads((output / manifest["scenes"][0]["scenario"]).read_text())
            self.assertEqual(scenario["egoVehicle"]["initPosition"]["rot"]["yaw"], "45.0")
            self.assertEqual(scenario["objectList"][0]["initTransform"]["pos"]["x"], 15.25)
            self.assertEqual(scenario["objectList"][0]["initTransform"]["pos"]["_x"], "15.25")
            self.assertNotIn("weather", scenario)  # metadata is not a fake simulator actuator

    def test_nonexistent_weather_field_is_clear_failure_not_silent_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = self.prepare(root)
            config = json.loads(config_path.read_text())
            config["randomization"] = [{"path": "/weather/type", "choices": ["sunny", "foggy"]}]
            config_path.write_text(json.dumps(config))
            process = self.command(root, "generate", "--config", str(config_path), "--output", str(root / "bad_result"))
            self.assertEqual(process.returncode, 2)
            self.assertIn("Saved MRP template has no randomization field /weather/type", process.stderr)
            self.assertFalse((root / "bad_result").exists())

    def test_calibration_cli_is_usable_without_repository_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cameras = []
            for uid, yaw in enumerate((0, 90, -90, 180), 1):
                cameras.append({"m_SensorUniqueID": uid, "pos": {"x": 0, "y": 0, "z": 1},
                                "rot": {"roll": 0, "pitch": 0, "yaw": yaw},
                                "cc": {"cameraResWidth": 640, "cameraResHeight": 480, "cameraFOV": 90,
                                       "principalPoint": {"x": 320, "y": 240}, "lensDistortion": [0, 0, 0]}})
            sensor = {"cameraList": cameras, "Lidar3DList": [{"m_SensorUniqueID": 5,
                      "pos": {"x": 0, "y": 0, "z": 2}, "rot": {"roll": 0, "pitch": 0, "yaw": 0}}]}
            source = root / "sensor.json"
            source.write_text(json.dumps(sensor))
            output = root / "calibration.json"
            process = self.command(root, "calibration", "--sensor-config", str(source), "--output", str(output))
            self.assertEqual(process.returncode, 0, process.stderr)
            calibration = json.loads(output.read_text())
            self.assertEqual(calibration["camera_order"], ["CAMERA_1", "CAMERA_2", "CAMERA_3", "CAMERA_4"])
            self.assertAlmostEqual(calibration["cameras"]["CAMERA_1"]["cam2img"][0][0], 320)


if __name__ == "__main__":
    unittest.main()
