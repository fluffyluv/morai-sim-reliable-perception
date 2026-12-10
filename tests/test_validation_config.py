import json
import tempfile
import unittest
from pathlib import Path

from morai_reliable.validation.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_load_settle_is_explicit_nonnegative_and_defaults_to_four_seconds(self):
        example = json.loads((ROOT / "configs/validation/live.example.json").read_text())
        example["scenarios"][0].pop("load_settle_s")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(example))
            self.assertEqual(load_config(path)["scenarios"][0]["load_settle_s"], 4.0)
            for settle in (0, 0.1, 4):
                example["scenarios"][0]["load_settle_s"] = settle
                path.write_text(json.dumps(example))
                self.assertEqual(load_config(path)["scenarios"][0]["load_settle_s"], settle)
            for invalid in (True, -1, "4", float("nan"), float("inf")):
                with self.subTest(invalid=invalid):
                    example["scenarios"][0]["load_settle_s"] = invalid
                    path.write_text(json.dumps(example))
                    with self.assertRaisesRegex(ValueError, "load_settle_s"):
                        load_config(path)

    def test_network_reload_requires_explicit_json_boolean(self):
        example = json.loads((ROOT / "configs/validation/live.example.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for flag in (False, True):
                example["scenarios"][0]["load_network"] = flag
                path.write_text(json.dumps(example))
                self.assertIs(load_config(path)["scenarios"][0]["load_network"], flag)
            for flag in ("false", "true", 0, 1, None):
                with self.subTest(flag=flag):
                    example["scenarios"][0]["load_network"] = flag
                    path.write_text(json.dumps(example))
                    with self.assertRaisesRegex(ValueError, "JSON boolean"):
                        load_config(path)

    def test_mrp_profile_is_case_insensitive_but_not_interchangeable_with_mr(self):
        example = json.loads((ROOT / "configs/validation/replay.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for profile in ("mrp", "MRP", "MrP", " MRP "):
                with self.subTest(profile=profile):
                    example["simulator"] = profile
                    path.write_text(json.dumps(example))
                    self.assertEqual(load_config(path)["document"]["simulator"], profile)
            for profile in ("mr", "MR", "ros2", "", None, 123):
                with self.subTest(profile=profile):
                    example["simulator"] = profile
                    path.write_text(json.dumps(example))
                    with self.assertRaises(ValueError):
                        load_config(path)


if __name__ == "__main__":
    unittest.main()
