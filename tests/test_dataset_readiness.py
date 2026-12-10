"""Post-load telemetry ordering; synthetic backends, never a live simulator."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from morai_reliable.dataset.capture import capture_campaign
from morai_reliable.dataset.common import atomic_json
from test_dataset import create_campaign, FakeBackend


class ReadinessTests(unittest.TestCase):
    def _inputs(self, root, timeout=0.03, default_settle=False):
        manifest_path = create_campaign(root)
        manifest = json.loads(manifest_path.read_text())
        manifest['scenes'] = manifest['scenes'][:1]
        manifest['capture']['pose_timeout_s'] = timeout
        if default_settle:
            manifest['capture'].pop('settle_s', None)
        atomic_json(manifest_path, manifest)
        scenario, sensors = root / 'sim_scenarios', root / 'sim_sensors'
        scenario.mkdir()
        sensors.mkdir()
        return manifest_path, scenario, sensors

    def test_default_settle_and_new_receipt_precede_post_load_park(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, scenario, sensors = self._inputs(root, default_settle=True)
            events = []

            class RebuildingBackend(FakeBackend):
                settled = False
                observed_new = False

                def load_scenario(self, name, load_network=True):
                    events.append('load')
                    super().load_scenario(name, load_network)

                def snapshot_state(self):
                    if self.loaded:
                        assert self.settled, 'pose was inspected before the configured settling interval'
                        self.observed_new = True
                        events.append('new_ego')
                    return super().snapshot_state()

                def park_and_check(self, timeout_s):
                    if self.loaded:
                        assert self.observed_new, 'old event service was called before new Ego readiness'
                        events.append('post_load_park')
                    return super().park_and_check(timeout_s)

            backend = RebuildingBackend(sensors)

            def settle(seconds):
                if seconds == 4.0:
                    events.append('settle')
                    backend.settled = True

            with patch('morai_reliable.dataset.capture.time.sleep', side_effect=settle):
                result = capture_campaign(backend, manifest, scenario, sensors, root / 'capture')
            self.assertEqual(result['captured'], 1)
            self.assertEqual(events[:4], ['load', 'settle', 'new_ego', 'post_load_park'])
            self.assertEqual(backend.loaded[0][1], True)
            receipt = json.loads(next((root / 'capture/readiness').glob('*.json')).read_text())
            self.assertEqual(receipt['status'], 'READY')
            self.assertTrue(receipt['new_ego_since_settle'])
            self.assertFalse(receipt['objects_new_since_settle'])

    def test_stale_missing_and_wrong_pose_fail_without_sensor_save(self):
        for kind in ('stale', 'missing', 'wrong_pose'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest, scenario, sensors = self._inputs(root)

                class NotReadyBackend(FakeBackend):
                    parks = 0

                    def park_and_check(self, timeout_s):
                        self.parks += 1
                        return super().park_and_check(timeout_s)

                    def snapshot_state(self):
                        value = super().snapshot_state()
                        if kind == 'stale':
                            value['ego_received_monotonic'] = 0.0
                        elif kind == 'missing':
                            value.pop('ego_received_monotonic')
                        else:
                            value['ego']['position']['x'] = 99.0
                        return value

                backend = NotReadyBackend(sensors)
                with self.assertRaisesRegex(RuntimeError, 'Post-load Ego readiness timed out'):
                    capture_campaign(backend, manifest, scenario, sensors, root / 'capture')
                self.assertEqual(backend.saves, 0)
                # Initial Park plus the independent finally cleanup attempt;
                # no post-load service call was issued while readiness failed.
                self.assertEqual(backend.parks, 2)
                self.assertFalse((root / 'capture/ledger.jsonl').exists())
                receipt = json.loads(next((root / 'capture/readiness').glob('*.json')).read_text())
                self.assertEqual(receipt['status'], 'TIMEOUT')
                self.assertEqual(receipt['reason'], 'pose_mismatch' if kind == 'wrong_pose' else 'no_new_ego')
                self.assertEqual(json.loads((root / 'capture/status.json').read_text())['status'], 'halted')
                self.assertTrue(json.loads((root / 'capture/shutdown.json').read_text())['park_verified'])

    def test_object_receipts_and_counts_are_diagnostic_not_a_new_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, scenario, sensors = self._inputs(root)

            class CountsBackend(FakeBackend):
                def snapshot_state(self):
                    value = super().snapshot_state()
                    value.update(objects={'num_of_npcs': 999, 'num_of_pedestrian': 0, 'num_of_obstacle': 0},
                                 objects_received_monotonic=0.0)
                    return value

            result = capture_campaign(CountsBackend(sensors), manifest, scenario, sensors, root / 'capture')
            self.assertEqual(result['captured'], 1)
            receipt = json.loads(next((root / 'capture/readiness').glob('*.json')).read_text())
            self.assertEqual(receipt['object_counts']['num_of_npcs'], 999)
            self.assertEqual(receipt['object_count_policy'], 'diagnostic_only')
            self.assertFalse(receipt['objects_new_since_settle'])

    def test_readiness_failure_retains_unverified_cleanup_park(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, scenario, sensors = self._inputs(root)

            class FailedCleanupBackend(FakeBackend):
                parks = 0

                def park_and_check(self, timeout_s):
                    self.parks += 1
                    return {'park_verified': self.parks == 1}

                def snapshot_state(self):
                    value = super().snapshot_state()
                    value['ego_received_monotonic'] = 0.0
                    return value

            backend = FailedCleanupBackend(sensors)
            with self.assertRaisesRegex(RuntimeError, 'Post-load Ego readiness timed out'):
                capture_campaign(backend, manifest, scenario, sensors, root / 'capture')
            self.assertFalse(json.loads((root / 'capture/shutdown.json').read_text())['park_verified'])
            self.assertEqual(backend.saves, 0)


if __name__ == '__main__':
    unittest.main()
