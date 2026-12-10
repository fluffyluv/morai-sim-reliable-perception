import json
import tempfile
import unittest
from pathlib import Path

from morai_reliable.validation.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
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
