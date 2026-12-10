import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from morai_reliable.validation.processes import OwnedProcesses
from morai_reliable.validation.runner import run_campaign
from morai_reliable.validation.engine import TelemetrySample


ROOT = Path(__file__).resolve().parents[1]


class FakeAdapter:
    def __init__(self, fail_park=False):
        self.loaded = []
        self.park_calls = 0
        self.fail_park = fail_park

    def load_scenario(self, name, load_network=True):
        self.loaded.append((name, load_network))

    def park_and_check(self, timeout_s):
        self.park_calls += 1
        if self.fail_park:
            raise RuntimeError("mock stop verification failed")
        return {"park_verified": True, "speed_mps": 0}


class FakeSource:
    def __init__(self):
        self.samples = iter([TelemetrySample(0, 0, 0, 2), TelemetrySample(1, 10, 0, 0), TelemetrySample(2, 10, 0, 0)])

    def next_sample(self, timeout_s):
        return next(self.samples, None)

    def close(self):
        pass


class RunnerTests(unittest.TestCase):
    def test_cpu_replay_verdicts_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            rows = run_campaign(ROOT / "configs/validation/replay.json", out)
            self.assertEqual([row["verdict"] for row in rows], ["SUCCESS", "COLLISION", "STANDSTILL", "INCOMPLETE_REPLAY"])
            self.assertTrue((out / "summary.csv").is_file())
            self.assertTrue((out / "goal_success/telemetry.csv").is_file())
            self.assertEqual(json.loads((out / "campaign_state.json").read_text())["completed_cases"], 4)
            with self.assertRaises(FileExistsError):
                run_campaign(ROOT / "configs/validation/replay.json", out)

    def test_replay_never_executes_command_or_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config = json.loads((ROOT / "configs/validation/replay.json").read_text())
            for case in config["scenarios"]:
                case["telemetry_file"] = str(ROOT / "configs/validation" / case["telemetry_file"])
            marker = directory / "must_not_exist"
            config["commands"] = {"start": [[sys.executable, "-c", "open({!r}, 'w').close()".format(str(marker))]]}
            path = directory / "config.json"
            path.write_text(json.dumps(config))
            backend = FakeAdapter()
            run_campaign(path, directory / "out", adapter=backend)
            self.assertFalse(marker.exists())
            self.assertEqual(backend.loaded, [])
            self.assertEqual(backend.park_calls, 0)

    def _live_config(self, directory):
        config = json.loads((ROOT / "configs/validation/live.example.json").read_text())
        config["scenarios"][0]["simulator_name"] = "my_mock_scene"
        config["scenarios"][0]["load_settle_s"] = 0
        path = directory / "config.json"
        path.write_text(json.dumps(config))
        return path

    def test_live_gate_before_backend_and_output_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config = self._live_config(directory)
            backend = FakeAdapter()
            with self.assertRaises(ValueError):
                run_campaign(config, directory / "out", live=True, adapter=backend)
            self.assertFalse((directory / "out").exists())
            self.assertEqual(backend.loaded, [])

    def test_mock_live_lifecycle_and_verified_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            backend = FakeAdapter()
            rows = run_campaign(self._live_config(directory), directory / "out", live=True,
                                allow_motion=True, adapter=backend, telemetry_factory=lambda *_: FakeSource())
            self.assertEqual(backend.loaded, [("my_mock_scene", True)])
            self.assertEqual(backend.park_calls, 1)
            self.assertEqual(rows[0]["verdict"], "SUCCESS")
            self.assertEqual(rows[0]["cleanup_status"], "VERIFIED")

    def test_network_preservation_is_explicit_build_specific_option(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = self._live_config(directory)
            config = json.loads(path.read_text())
            config["scenarios"][0]["load_network"] = False
            path.write_text(json.dumps(config))
            backend = FakeAdapter()
            run_campaign(path, directory / "out", live=True, allow_motion=True,
                         adapter=backend, telemetry_factory=lambda *_: FakeSource())
            self.assertEqual(backend.loaded, [("my_mock_scene", False)])

    def test_cleanup_failure_does_not_invent_driving_failure_or_continue(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            backend = FakeAdapter(fail_park=True)
            path = self._live_config(directory)
            config = json.loads(path.read_text())
            config["scenarios"].append({"id": "not_loaded", "simulator_name": "second"})
            path.write_text(json.dumps(config))
            rows = run_campaign(path, directory / "out", live=True, allow_motion=True,
                                adapter=backend, telemetry_factory=lambda *_: FakeSource())
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["verdict"], "SUCCESS")
            self.assertEqual(rows[0]["cleanup_status"], "FAILED")
            state = json.loads((directory / "out/campaign_state.json").read_text())
            self.assertEqual(state["state"], "ERROR")

    def test_only_owned_process_group_is_terminated(self):
        external = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with tempfile.TemporaryDirectory() as directory:
                owned = OwnedProcesses(directory)
                child = owned.start("sleeper", [sys.executable, "-c", "import time; time.sleep(30)"])
                self.assertIsNone(child.poll())
                self.assertEqual(owned.close(), [])
                self.assertIsNotNone(child.poll())
                self.assertIsNone(external.poll())
        finally:
            external.terminate()
            external.wait(timeout=5)

    def test_interrupt_preserves_result_summary_and_attempts_park(self):
        class InterruptSource(FakeSource):
            def next_sample(self, timeout_s):
                raise KeyboardInterrupt()

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            backend = FakeAdapter()
            with self.assertRaises(KeyboardInterrupt):
                run_campaign(self._live_config(directory), directory / "out", live=True,
                             allow_motion=True, adapter=backend, telemetry_factory=lambda *_: InterruptSource())
            self.assertEqual(backend.park_calls, 1)
            self.assertTrue((directory / "out/summary.csv").is_file())
            result = json.loads((directory / "out/my_mrp_scene/result.json").read_text())
            self.assertEqual(result["verdict"], "MANUAL_ABORT")
            state = json.loads((directory / "out/campaign_state.json").read_text())
            self.assertEqual(state["state"], "INTERRUPTED")
            self.assertEqual(state["completed_cases"], 1)

    def test_owned_start_process_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            processes = OwnedProcesses(directory)
            child = processes.start("start_bad", [sys.executable, "-c", "raise SystemExit(9)"])
            child.wait(timeout=5)
            with self.assertRaises(RuntimeError):
                processes.check_running()
            self.assertEqual(processes.close(), [])

    def test_expected_start_pose_match_and_mismatch_are_recorded(self):
        class PoseAdapter(FakeAdapter):
            def __init__(self, x):
                super().__init__()
                self.x = x

            def snapshot_state(self):
                return {"x": self.x, "y": 0, "ego_received_monotonic": time.monotonic()}

        for x, verdict, pose_check in ((0, "SUCCESS", "MATCHED"), (100, "SYSTEM_ERROR", "FAILED")):
            with self.subTest(x=x):
                with tempfile.TemporaryDirectory() as directory:
                    directory = Path(directory)
                    path = self._live_config(directory)
                    config = json.loads(path.read_text())
                    config["scenarios"][0]["expected_start"] = {"x": 0, "y": 0, "timeout_s": 0.02}
                    path.write_text(json.dumps(config))
                    rows = run_campaign(path, directory / "out", live=True, allow_motion=True,
                                        adapter=PoseAdapter(x), telemetry_factory=lambda *_: FakeSource())
                    self.assertEqual(rows[0]["verdict"], verdict)
                    self.assertEqual(rows[0]["scenario_pose_check"], pose_check)

    def test_owned_stack_is_started_before_prepare_readiness_hook(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = self._live_config(directory)
            config = json.loads(path.read_text())
            marker = directory / "stack_started"
            stack = "import pathlib,time; pathlib.Path({!r}).touch(); time.sleep(30)".format(str(marker))
            prepare = ("import pathlib,time; p=pathlib.Path({!r}); deadline=time.monotonic()+2; "
                       "\nwhile not p.exists() and time.monotonic()<deadline: time.sleep(0.01)"
                       "\nassert p.exists(), 'stack did not start before preparation'").format(str(marker))
            config["commands"] = {
                "stack": [[sys.executable, "-c", stack]],
                "prepare": [[sys.executable, "-c", prepare]],
            }
            path.write_text(json.dumps(config))
            rows = run_campaign(path, directory / "out", live=True, allow_motion=True,
                                adapter=FakeAdapter(), telemetry_factory=lambda *_: FakeSource())
            self.assertEqual(rows[0]["verdict"], "SUCCESS")
            events = [json.loads(line) for line in (directory / "out/my_mrp_scene/events.jsonl").read_text().splitlines()]
            stages = [entry["stage"] for entry in events if entry["event"] == "COMMAND_START"]
            self.assertEqual(stages, ["stack", "prepare"])

    def test_backend_and_custom_load_hook_settle_before_pose_and_stack(self):
        for custom_load in (False, True):
            with self.subTest(custom_load=custom_load), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                path = self._live_config(directory)
                config = json.loads(path.read_text())
                config["scenarios"][0].update(load_settle_s=0.25,
                                               expected_start={"x": 0, "y": 0, "timeout_s": 1})
                if custom_load:
                    config["commands"]["load"] = [["user-reviewed-load-hook"]]
                path.write_text(json.dumps(config))
                order = []

                class ObservedAdapter(FakeAdapter):
                    def load_scenario(self, name, load_network=True):
                        order.append("backend_load")
                        super().load_scenario(name, load_network)

                    def snapshot_state(self):
                        order.append("pose")
                        return {"x": 0, "y": 0, "ego_received_monotonic": time.monotonic()}

                def commands(_config, stage, *args, **kwargs):
                    order.append("hook_" + stage)

                def settle(seconds):
                    self.assertEqual(seconds, 0.25)
                    order.append("settle")

                with patch("morai_reliable.validation.runner._commands", side_effect=commands):
                    with patch("morai_reliable.validation.runner.time.sleep", side_effect=settle):
                        rows = run_campaign(path, directory / "out", live=True, allow_motion=True,
                                            adapter=ObservedAdapter(), telemetry_factory=lambda *_: FakeSource())
                self.assertEqual(rows[0]["verdict"], "SUCCESS")
                load = "hook_load" if custom_load else "backend_load"
                self.assertLess(order.index(load), order.index("settle"))
                self.assertLess(order.index("settle"), order.index("pose"))
                self.assertLess(order.index("pose"), order.index("hook_stack"))


if __name__ == "__main__":
    unittest.main()
