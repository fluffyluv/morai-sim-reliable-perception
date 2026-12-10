"""Connected MRP pilots reload a saved Ego-only network on each scene."""
import json
from pathlib import Path
import tempfile
import unittest

from morai_reliable.dataset.capture import capture_campaign
from morai_reliable.dataset.common import atomic_json
from test_dataset import create_campaign, FakeBackend


class NetworkReloadPolicyTests(unittest.TestCase):
    def run_capture(self, root, value=None):
        manifest_path = create_campaign(root)
        if value is not None:
            manifest = json.loads(manifest_path.read_text())
            manifest['capture']['load_network'] = value
            atomic_json(manifest_path, manifest)
        scenario, sensors = root / 'sim_scenarios', root / 'sim_sensors'
        scenario.mkdir()
        sensors.mkdir()
        backend = FakeBackend(sensors)
        result = capture_campaign(backend, manifest_path, scenario, sensors, root / 'capture')
        return backend, result

    def test_default_reloads_saved_ego_network_across_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend, result = self.run_capture(Path(tmp))
            self.assertEqual(result['captured'], 2)
            self.assertEqual([reload for _, reload in backend.loaded], [True, True])

    def test_explicit_no_reload_remains_build_specific_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend, _ = self.run_capture(Path(tmp), False)
            self.assertEqual([reload for _, reload in backend.loaded], [False, False])

    def test_string_false_is_not_truthy_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'JSON boolean'):
                self.run_capture(Path(tmp), 'false')


if __name__ == '__main__':
    unittest.main()
