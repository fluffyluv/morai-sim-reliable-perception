"""CPU tests; fixtures below are synthetic, not redistributed MORAI assets."""

import json
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import patch
import zlib

from morai_reliable.dataset import capture_campaign, export_frames, generate_campaign
from morai_reliable.dataset.capture import _baseline_capture_ids, _copy_group, _inventory, audit_capture, wait_for_capture
from morai_reliable.dataset.common import atomic_json, canonical_mrp, safe_relative, sha256
from morai_reliable.dataset.generation import ego_only_network, set_existing
from morai_reliable.dataset.native import corners_from_box, parse_native, validate_png


def network_fixture():
    entries = [{"config": {"rosConfig": {"Topic": topic, "RosMessageOnOff": True}}}
               for topic in ("/ScenarioLoad", "/SaveSensorData", "/Ego_topic", "/Object_topic", "/ctrl_cmd")]
    return {"egoNetworkData": [{"UNIQUEID": 0, "listEgoNetworkInfo": entries}, {"UNIQUEID": -100}]}


def scenario_fixture():
    return {"egoVehicle": {"initPosition": {"pos": {"x": 0, "y": 0, "z": 0},
                                            "rot": {"yaw": "0.0"}, "gear": 1}},
            "mapInfo": {"mapName": "SYNTHETIC_TEST_MAP"},
            "vehicleList": [], "pedestrianList": [],
            "objectList": [{"UNIQUEID": 101, "initTransform": {"pos": {"x": 10, "y": 0, "z": 0}}}]}


def create_campaign(root, warmup=0):
    atomic_json(root / "source.json", scenario_fixture())
    atomic_json(root / "network.json", network_fixture())
    config = {"simulator": "MRP", "seed": 17, "map_name": "SYNTHETIC_TEST_MAP",
              "network_template": "network.json", "scenes_per_template": 2,
              "templates": [{"path": "source.json", "id": "layout1", "split": "train"}],
              "randomization": [{"path": "/egoVehicle/initPosition/rot/yaw", "uniform": [-10, 10]}],
              "capture": {"warmup_captures": warmup, "settle_s": 0, "stable_s": 0, "timeout_s": 1}}
    atomic_json(root / "config.json", config)
    return generate_campaign(root / "config.json", root / "campaign")


def write_native(sensor_root, stamp, empty=False, size=(2, 2, 2)):
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)
    # A real, complete synthetic 1x1 RGB PNG, not licensed simulator imagery.
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"\x00\x50\x80\xa0")) + chunk(b"IEND", b"")
    for index in range(1, 5):
        camera = sensor_root / ("CAMERA_" + str(index))
        camera.mkdir(exist_ok=True)
        (camera / (stamp + "_Intensity.png")).write_bytes(png)
    lidar = sensor_root / "LIDAR_5"
    lidar.mkdir(exist_ok=True)
    (lidar / (stamp + "_Intensity.bin")).write_bytes(struct.pack("<ffff", 10, 0, 0, 0.5))
    annotation = "" if empty else "Obstacle 10 0 0 0 0 0 {} {} {} 0 0 0 0 101\n".format(*size)
    (lidar / (stamp + "_Instance.txt")).write_text(annotation)
    corners = corners_from_box((10, 0, 0), size, (0, 0, 0))
    values = [v for point in corners for v in point] + [0, 0, 0, 0, 0, 0, 0]
    corner_text = "" if empty else "Obstacle " + " ".join(map(str, values)) + " 101\n"
    (lidar / (stamp + "_Instance_8Points.txt")).write_text(corner_text)


class FakeBackend:
    def __init__(self, sensor_root, fail_park=False):
        self.sensor_root = sensor_root
        self.loaded = []
        self.saves = 0
        self.fail_park = fail_park

    def load_scenario(self, name, load_network=True):
        self.loaded.append((name, load_network))

    def save_sensor_data(self):
        self.saves += 1
        write_native(self.sensor_root, "26-01-01-00-00-00-{:06d}".format(self.saves))

    def snapshot_state(self):
        return {"ego": {"position": {"x": 0, "y": 0, "z": 0}}, "collision_ids": [],
                "ego_received_monotonic": time.monotonic()}

    def park_and_check(self, timeout_s):
        return {"park_verified": not self.fail_park, "speed_mps": 0, "gear": 1}


class DatasetTests(unittest.TestCase):
    def test_only_explicit_mrp_name_is_case_normalized(self):
        for spelling in ("MRP", "mrp", "MrP", "mRp"):
            with self.subTest(spelling=spelling):
                self.assertEqual(canonical_mrp(spelling), "MRP")
        for invalid in ("MR", "mr", "MRP-compatible", "", None, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    canonical_mrp(invalid)

    def test_generation_is_deterministic_and_keeps_splits_and_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = create_campaign(root)
            second = generate_campaign(root / "config.json", root / "second")
            a, b = json.loads(first.read_text()), json.loads(second.read_text())
            self.assertEqual(a, b)
            generated = json.loads((first.parent / a["scenes"][0]["scenario"]).read_text())
            self.assertIsInstance(generated["egoVehicle"]["initPosition"]["rot"]["yaw"], str)
            self.assertEqual(a["scenes"][0]["expected_parent_uids"], [101])
            self.assertEqual(a["scenes"][0]["split"], "train")
            with self.assertRaises(FileExistsError):
                generate_campaign(root / "config.json", first.parent)

    def test_lowercase_generator_input_emits_uppercase_without_editing_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_campaign(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text())
            config["simulator"] = "mrp"
            atomic_json(config_path, config)
            before = sha256(config_path)
            manifest = generate_campaign(config_path, root / "case_normalized")
            result = json.loads(manifest.read_text())
            self.assertEqual(result["simulator"], "MRP")
            self.assertEqual(result["config_sha256"], before)
            self.assertEqual(sha256(config_path), before)

    def test_manifest_case_normalization_does_not_weaken_resume_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = create_campaign(root)
            manifest = json.loads(manifest_path.read_text())
            manifest["simulator"] = "mRp"
            atomic_json(manifest_path, manifest)
            original_hash = sha256(manifest_path)
            scenario_dir, sensor_dir = root / "sim_scenarios", root / "sim_sensors"
            scenario_dir.mkdir()
            sensor_dir.mkdir()
            backend = FakeBackend(sensor_dir)
            capture_campaign(backend, manifest_path, scenario_dir, sensor_dir, root / "capture")
            self.assertEqual(sha256(manifest_path), original_hash)
            self.assertEqual(json.loads((root / "capture/campaign.json").read_text())["simulator"], "MRP")
            self.assertEqual(json.loads((root / "capture/session.json").read_text())["manifest_sha256"], original_hash)
            capture_campaign(backend, manifest_path, scenario_dir, sensor_dir, root / "capture", resume=True)
            # A case-only edit is still an input-byte change, not a resume bypass.
            manifest["simulator"] = "MRP"
            atomic_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, "Resume input/config/root checksum mismatch"):
                capture_campaign(backend, manifest_path, scenario_dir, sensor_dir, root / "capture", resume=True)
            campaign_path = root / "capture/campaign.json"
            campaign = json.loads(campaign_path.read_text())
            campaign["simulator"] = "mrp"
            atomic_json(campaign_path, campaign)
            campaign_hash = sha256(campaign_path)
            result = export_frames(root / "capture", root / "export", point_intensity_scale="unit")
            self.assertEqual(json.loads(result.read_text())["simulator"], "MRP")
            self.assertEqual(sha256(campaign_path), campaign_hash)
            campaign["simulator"] = "MR"
            atomic_json(campaign_path, campaign)
            with self.assertRaisesRegex(ValueError, "not competition MR"):
                export_frames(root / "capture", root / "rejected_export", point_intensity_scale="unit")

    def test_network_removes_simulator_and_requires_topics(self):
        profile = ego_only_network(network_fixture())
        self.assertEqual([entry["UNIQUEID"] for entry in profile["egoNetworkData"]], [0])
        bad = network_fixture()
        bad["egoNetworkData"][0]["listEgoNetworkInfo"].pop()
        with self.assertRaises(ValueError):
            ego_only_network(bad)

    def test_scene_sidecar_keeps_full_ego_list_and_metadata(self):
        source = network_fixture()
        source['vendor_extension'] = {'keep': True}
        ego = source['egoNetworkData'][0]
        ego['frameRate'] = 50
        ego['listEgoNetworkInfo'].insert(2, {'PUBSUB_TYPE': 259, 'netType': 3,
            'config': {'commType': 3, 'rosConfig': {'Topic': '/SetTrafficLight',
                                                   'RosMessageOnOff': False}}})
        before = json.dumps(source, sort_keys=True)
        sidecar = ego_only_network(source)
        self.assertEqual(sidecar['egoNetworkData'], [ego])
        self.assertEqual(sidecar['vendor_extension'], {'keep': True})
        self.assertEqual(json.dumps(source, sort_keys=True), before)
        sidecar['egoNetworkData'][0]['frameRate'] = 10
        self.assertEqual(source['egoNetworkData'][0]['frameRate'], 50)

    def test_scene_sidecar_checks_effective_control_config_not_placeholder(self):
        source = network_fixture()
        ctrl = source['egoNetworkData'][0]['listEgoNetworkInfo'][-1]
        ctrl['PUBSUB_TYPE'] = 771
        ctrl['EgoCtrlConfig'] = {'commType': 3, 'rosConfig': {
            'Topic': '/wrong_control_topic', 'RosMessageOnOff': True}}
        # The inactive generic config still contains /ctrl_cmd; it must not
        # satisfy the Ego control interface requirement.
        with self.assertRaisesRegex(ValueError, '/ctrl_cmd'):
            ego_only_network(source)

    def test_scene_sidecar_rejects_disabled_or_non_ros_required_interface(self):
        for field, value in (('enabled', False), ('netType', 1), ('commType', 1)):
            with self.subTest(field=field):
                source = network_fixture()
                interface = source['egoNetworkData'][0]['listEgoNetworkInfo'][0]
                if field == 'enabled':
                    interface['config']['rosConfig']['RosMessageOnOff'] = value
                elif field == 'netType':
                    interface[field] = value
                else:
                    interface['config'][field] = value
                with self.assertRaisesRegex(ValueError, '/ScenarioLoad'):
                    ego_only_network(source)

    def test_missing_json_pointer_cannot_invent_schema(self):
        with self.assertRaises(KeyError):
            set_existing({"a": {}}, "/a/not_saved", 1)

    def test_identical_source_cannot_leak_between_train_and_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_campaign(root)
            config = json.loads((root / "config.json").read_text())
            config["templates"].append({"path": "source.json", "id": "different_name", "split": "val"})
            atomic_json(root / "bad_config.json", config)
            with self.assertRaises(ValueError):
                generate_campaign(root / "bad_config.json", root / "rejected")
            self.assertFalse((root / "rejected").exists())

    def test_native_full_rpy_and_geometric_center(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_native(root, "26-01-01-00-00-00-000001")
            path = root / "LIDAR_5/26-01-01-00-00-00-000001_Instance.txt"
            records = parse_native(path)
            self.assertEqual(records[0]["box_7d_lidar"], [10, 0, 0, 2, 2, 2, 0])
            self.assertEqual(records[0]["corners_source"], "native_8Points")
            path.write_text("Obstacle 1 NaN 0 0 0 0 1 1 1 0 0 0 0 101\n")
            with self.assertRaises(ValueError):
                parse_native(path)

    def test_native_same_parent_components_match_geometry_not_line_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_native(root, "26-01-01-00-00-00-000001")
            path = root / "LIDAR_5/26-01-01-00-00-00-000001_Instance.txt"
            path.write_text(path.read_text() + "Obstacle 20 0 0 0 0 0 2 2 2 0 0 0 0 101\n")
            companion = path.with_name(path.name.replace("_Instance.txt", "_Instance_8Points.txt"))
            second = [v for point in corners_from_box((20, 0, 0), (2, 2, 2), (0, 0, 0)) for v in point] + [0] * 7
            companion.write_text("Obstacle " + " ".join(map(str, second)) + " 101\n" + companion.read_text())
            boxes = parse_native(path)
            self.assertEqual([box["native_corner_record_index"] for box in boxes], [1, 0])
            self.assertEqual([box["component_ordinal"] for box in boxes], [0, 1])

    def test_png_checksum_and_pixel_completion_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_native(root, "26-01-01-00-00-00-000001")
            path = next((root / "CAMERA_1").glob("*.png"))
            self.assertEqual(validate_png(path)["width"], 1)
            path.write_bytes(path.read_bytes()[:-5])
            with self.assertRaises(ValueError):
                validate_png(path)

    def test_png_resource_bounds_and_invalid_filters_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "untrusted.png"
            def chunk(kind, payload):
                return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)
            signature = b"\x89PNG\r\n\x1a\n"
            huge = chunk(b"IHDR", struct.pack(">IIBBBBB", 100000, 100000, 8, 2, 0, 0, 0))
            path.write_bytes(signature + huge + chunk(b"IDAT", zlib.compress(b"\x00")) + chunk(b"IEND", b""))
            with self.assertRaisesRegex(ValueError, "pixel resource limit"):
                validate_png(path)
            ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            invalid_filter = chunk(b"IDAT", zlib.compress(b"\x05\x10\x20\x30"))
            path.write_bytes(signature + ihdr + invalid_filter + chunk(b"IEND", b""))
            with self.assertRaisesRegex(ValueError, "Invalid PNG row filter"):
                validate_png(path)

    def test_capture_resume_export_roundtrip_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_campaign(root)
            scenario_dir, sensor_dir = root / "sim_scenarios", root / "sim_sensors"
            scenario_dir.mkdir()
            sensor_dir.mkdir()
            backend = FakeBackend(sensor_dir)
            result = capture_campaign(backend, manifest, scenario_dir, sensor_dir, root / "capture")
            self.assertEqual(result["captured"], 2)
            self.assertEqual(backend.saves, 2)
            self.assertTrue((sensor_dir / "LIDAR_5/26-01-01-00-00-00-000001_Instance.txt").exists())
            resumed = capture_campaign(backend, manifest, scenario_dir, sensor_dir, root / "capture", resume=True)
            self.assertEqual(resumed["new_captures"], 0)
            self.assertEqual(backend.saves, 2)
            exported = export_frames(root / "capture", root / "export", point_intensity_scale="unit")
            self.assertEqual(json.loads(exported.read_text())["frames"], 2)
            frames = [json.loads(line) for line in (root / "export/frames.jsonl").read_text().splitlines()]
            self.assertEqual(len(frames[0]["cameras"]), 4)
            self.assertEqual(frames[0]["annotations"][0]["box_origin"], "geometric_center")
            raw = next((root / "capture/scenes").glob("*/LIDAR_*/*_Intensity.bin"))
            raw.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                capture_campaign(backend, manifest, scenario_dir, sensor_dir, root / "capture", resume=True)

    def test_park_failure_prevents_sensor_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_campaign(root)
            scenario_dir, sensor_dir = root / "sim_scenarios", root / "sim_sensors"
            scenario_dir.mkdir()
            sensor_dir.mkdir()
            backend = FakeBackend(sensor_dir, fail_park=True)
            with self.assertRaises(RuntimeError):
                capture_campaign(backend, manifest, scenario_dir, sensor_dir, root / "capture")
            self.assertEqual(backend.saves, 0)

    def test_collision_prevents_sensor_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_campaign(root)
            scenario_dir, sensor_dir = root / "sim_scenarios", root / "sim_sensors"
            scenario_dir.mkdir()
            sensor_dir.mkdir()
            backend = FakeBackend(sensor_dir)
            backend.snapshot_state = lambda: {"ego": {"position": {"x": 0, "y": 0}}, "collision_ids": [101],
                                              "ego_received_monotonic": time.monotonic()}
            with self.assertRaisesRegex(RuntimeError, "Collision reported"):
                capture_campaign(backend, manifest, scenario_dir, sensor_dir, root / "capture")
            self.assertEqual(backend.saves, 0)

    def test_warmup_empty_gt_is_preserved_but_not_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_campaign(root, warmup=1)
            scenario_dir, sensor_dir = root / "sim_scenarios", root / "sim_sensors"
            scenario_dir.mkdir()
            sensor_dir.mkdir()
            class WarmupBackend(FakeBackend):
                def save_sensor_data(self):
                    self.saves += 1
                    write_native(self.sensor_root, "26-01-01-00-00-00-{:06d}".format(self.saves),
                                 empty=self.saves % 2 == 1)
            backend = WarmupBackend(sensor_dir)
            summary = capture_campaign(backend, manifest, scenario_dir, sensor_dir, root / "capture")
            self.assertEqual(summary["captured"], 2)
            self.assertEqual(backend.saves, 4)
            self.assertEqual(len(list((root / "capture/warmup").glob("*/0/LIDAR_*/*_Instance.txt"))), 2)
            self.assertEqual(len((root / "capture/ledger.jsonl").read_text().splitlines()), 2)

    def test_missing_actor_stays_failure_not_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_native(root, "26-01-01-00-00-00-000001", empty=True)
            with self.assertRaises(ValueError):
                audit_capture(root, {"expected_parent_uids": [101]})

    def test_multiple_new_capture_groups_are_not_associated_heuristically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_native(root, "26-01-01-00-00-00-000001")
            write_native(root, "26-01-01-00-00-00-000002")
            with self.assertRaises(RuntimeError):
                wait_for_capture(root, {}, ["LIDAR_5/{capture}_Intensity.bin"], timeout_s=0.1)

    def test_wait_does_not_stat_or_read_baseline_sensor_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = "26-01-01-00-00-00-000001"
            new = "26-01-01-00-00-00-000002"
            write_native(root, old)
            import os
            real_scandir = os.scandir
            metadata_calls = []

            class EntryView:
                def __init__(self, entry):
                    self.entry = entry
                    self.name, self.path = entry.name, entry.path
                def is_dir(self, **kwargs):
                    return self.entry.is_dir(**kwargs)
                def is_file(self, **kwargs):
                    metadata_calls.append((self.name, "is_file"))
                    return self.entry.is_file(**kwargs)
                def stat(self, **kwargs):
                    metadata_calls.append((self.name, "stat"))
                    return self.entry.stat(**kwargs)

            class ScandirView:
                def __init__(self, path):
                    self.iterator = real_scandir(path)
                def __enter__(self):
                    self.iterator.__enter__()
                    return self
                def __iter__(self):
                    return (EntryView(entry) for entry in self.iterator)
                def __exit__(self, *args):
                    return self.iterator.__exit__(*args)

            with patch("morai_reliable.dataset.capture.os.scandir", ScandirView):
                baseline = _baseline_capture_ids(root)
                self.assertEqual(baseline, {old})
                self.assertEqual(metadata_calls, [])
                write_native(root, new)
                with patch("pathlib.Path.open", side_effect=AssertionError("Inventory must not read sensor payloads")):
                    ident, files = wait_for_capture(root, baseline,
                        ["LIDAR_5/{capture}_Intensity.bin"], timeout_s=1, stable_s=0.004, poll_s=0.001)
            self.assertEqual(ident, new)
            self.assertTrue(files)
            self.assertTrue(metadata_calls)
            self.assertTrue(all(name.startswith(new) for name, _ in metadata_calls))
            self.assertGreater(sum(kind == "stat" for _, kind in metadata_calls), len(files))
            # The optional complete metadata inventory is still available.
            complete = _inventory(root)
            self.assertTrue(any(old in name for name in complete))
            self.assertTrue(any(new in name for name in complete))

    def test_timeout_retains_partial_native_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sensor = root / "CAMERA_1"
            sensor.mkdir()
            partial = sensor / "26-01-01-00-00-00-000001_Intensity.png"
            partial.write_bytes(b"still writing")
            with self.assertRaises(TimeoutError):
                wait_for_capture(root, {}, ["LIDAR_5/{capture}_Intensity.bin"], timeout_s=0.02, poll_s=0.001)
            self.assertEqual(partial.read_bytes(), b"still writing")

    def test_path_escape_and_changed_writer_fail_without_deleting_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "sensors"
            source_root.mkdir()
            write_native(source_root, "26-01-01-00-00-00-000001")
            for unsafe in ("../outside", "/absolute/file"):
                with self.assertRaises(ValueError):
                    safe_relative(source_root, unsafe)
            (source_root / "escape").symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                safe_relative(source_root, "escape/not_owned")
            source = next((source_root / "LIDAR_5").glob("*_Intensity.bin"))
            relative = str(source.relative_to(source_root))
            before = sha256(source)
            with self.assertRaises(RuntimeError):
                _copy_group(source_root, {relative: (1, 1)}, root / "partial")
            self.assertEqual(sha256(source), before)
            self.assertTrue((root / "partial").exists())


if __name__ == "__main__":
    unittest.main()
