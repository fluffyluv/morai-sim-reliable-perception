"""CPU-only contract checks; none of these tests connect to live ROS or MORAI."""

import contextlib
from collections import UserDict
import copy
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from morai_reliable.validation.config import load_config
from morai_reliable.validation.engine import TelemetrySample
from morai_reliable.validation.runner import run_campaign
from morai_reliable.validation.stack_contract import INTERFACE, load_contract, verify_readiness
from morai_reliable.validation.stack_probe import ChannelObservations, main as probe_main, observe_rosbridge


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/external_stack/ros1.contract.json"


def ready_report(contract, token="test-run", case="test-case", monotonic=10.0, unix=100.0):
    observer = ChannelObservations(contract)
    for channel in contract["document"]["channels"]:
        if channel["required_before_start"]:
            observer.observed_type(channel["id"], {"type": channel["message_type"]})
            observer.observed_message(channel["id"], {"header": {"frame_id": channel.get("frame_id")}}, monotonic)
    return observer.report(run_token=token, case_id=case, now_monotonic=monotonic, now_unix=unix)


class ContractTests(unittest.TestCase):
    def test_shipped_contract_and_config_parse_without_ros(self):
        contract = load_contract(EXAMPLE)
        self.assertEqual(contract["document"]["interface"], INTERFACE)
        config = load_config(ROOT / "configs/validation/external_stack.example.json")
        self.assertEqual(config["external_stack"]["sha256"], contract["sha256"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = probe_main(["--contract", str(EXAMPLE), "--check-only"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["contract_sha256"], contract["sha256"])

    def test_invalid_contracts_are_rejected(self):
        original = json.loads(EXAMPLE.read_text())
        invalid = []
        changed = copy.deepcopy(original)
        changed["interface"] = "an-incompatible-interface/v2"
        invalid.append(changed)
        for field, value in (("topic", "relative"), ("message_type", "untyped"),
                             ("direction", "publish-ish"), ("required_before_start", 1),
                             ("max_age_s", True), ("max_age_s", float("nan")), ("frame_id", "")):
            changed = copy.deepcopy(original)
            changed["channels"][0][field] = value
            invalid.append(changed)
        changed = copy.deepcopy(original)
        changed["channels"].append(copy.deepcopy(changed["channels"][0]))
        invalid.append(changed)
        changed = copy.deepcopy(original)
        for channel in changed["channels"]:
            channel["required_before_start"] = False
        invalid.append(changed)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            for number, document in enumerate(invalid):
                with self.subTest(number=number):
                    path.write_text(json.dumps(document))
                    with self.assertRaises(ValueError):
                        load_contract(path)

    def test_optional_control_is_not_needed_before_start(self):
        contract = load_contract(EXAMPLE)
        report = ready_report(contract)
        self.assertTrue(report["ready"])
        self.assertFalse(report["checks"]["control"]["ready"])
        self.assertEqual(report["freshness_basis"], "local_receipt_monotonic")

    def test_roslibpy_mapping_responses_are_not_stored_as_opaque_objects(self):
        contract = load_contract(EXAMPLE)
        observer = ChannelObservations(contract)
        for channel in contract["document"]["channels"]:
            if channel["required_before_start"]:
                # Match the Mapping boundary of roslibpy ServiceResponse and
                # Message instead of testing only idealized plain dicts.
                observer.observed_type(channel["id"], UserDict({"type": channel["message_type"]}))
                observer.observed_message(channel["id"], UserDict({
                    "header": UserDict({"frame_id": channel.get("frame_id"),
                                        "stamp": UserDict({"secs": 1, "nsecs": 2})})
                }))
        report = observer.report(run_token="mapping-test", case_id="case")
        self.assertTrue(report["ready"])
        serialized = json.dumps(report, allow_nan=False)
        self.assertIsInstance(json.loads(serialized)["checks"]["lidar"]["message_type"], str)

    def test_unserializable_probe_result_does_not_create_partial_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "readiness.json"
            with patch("morai_reliable.validation.stack_probe.observe_rosbridge", return_value={"ready": True, "bad": object()}):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = probe_main(["--contract", str(EXAMPLE), "--output", str(output),
                                       "--run-token", "test", "--case-id", "case"])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())

    def test_rosbridge_probe_only_observes_and_closes_its_connection(self):
        contract = load_contract(EXAMPLE)
        by_topic = {channel["topic"]: channel for channel in contract["document"]["channels"]}
        clients = []
        topics = []

        class Client:
            def __init__(self, host, port):
                self.closed = False
                clients.append(self)

            def run(self, timeout):
                pass

            def get_topic_type(self, topic, callback, errback):
                callback({"type": by_topic[topic]["message_type"]})

            def terminate(self):
                self.closed = True

        class Topic:
            def __init__(self, client, name, message_type, queue_length):
                self.name = name
                self.closed = False
                topics.append(self)

            def subscribe(self, callback):
                channel = by_topic[self.name]
                if channel["required_before_start"]:
                    callback({"header": {"frame_id": channel.get("frame_id")}})

            def unsubscribe(self):
                self.closed = True

        # Neither fake offers advertise(), publish(), service calls, or any
        # simulator command. This verifies the observer's read-only boundary.
        with patch.dict(sys.modules, {"roslibpy": SimpleNamespace(Ros=Client, Topic=Topic)}):
            report = observe_rosbridge(contract, run_token="test", case_id="case", host="example", port=9090, timeout_s=1)
        self.assertTrue(report["ready"])
        self.assertTrue(all(topic.closed for topic in topics))
        self.assertTrue(clients[0].closed)

    def test_rosbridge_connection_error_still_closes_its_owned_connection(self):
        closed = []

        class Client:
            def __init__(self, host, port):
                pass

            def run(self, timeout):
                raise RuntimeError("fake transport failure")

            def terminate(self):
                closed.append(True)

        with patch.dict(sys.modules, {"roslibpy": SimpleNamespace(Ros=Client)}):
            with self.assertRaisesRegex(RuntimeError, "fake transport failure"):
                observe_rosbridge(load_contract(EXAMPLE), run_token="test", case_id="case", host="example", port=9090, timeout_s=1)
        self.assertEqual(closed, [True])

    def test_observer_distinguishes_wrong_type_frame_and_old_receipt(self):
        contract = load_contract(EXAMPLE)
        observer = ChannelObservations(contract)
        channel = contract["document"]["channels"][0]
        observer.observed_type(channel["id"], {"type": "wrong/Type"})
        observer.observed_message(channel["id"], {"header": {"frame_id": "wrong-frame"}}, 10)
        first = observer.report(run_token="a", case_id="b", now_monotonic=10)["checks"][channel["id"]]
        self.assertIn("type", first["reason"])
        observer.observed_type(channel["id"], channel["message_type"])
        second = observer.report(run_token="a", case_id="b", now_monotonic=10)["checks"][channel["id"]]
        self.assertIn("frame", second["reason"])
        observer.observed_message(channel["id"], {"header": {"frame_id": channel["frame_id"]}}, 10)
        third = observer.report(run_token="a", case_id="b", now_monotonic=12)["checks"][channel["id"]]
        self.assertIn("older", third["reason"])

    def test_readiness_is_bound_to_exact_case_token_and_contract(self):
        contract = load_contract(EXAMPLE)
        original = ready_report(contract)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(json.dumps(original))
            report = verify_readiness(path, contract, run_token="test-run", case_id="test-case", max_age_s=10, now=100.1)
            self.assertTrue(report["ready"])
            for field, value in (("run_token", "previous-run"), ("case_id", "another-case"),
                                 ("contract_sha256", "wrong-revision"), ("stack_id", "another-stack"),
                                 ("interface", "unknown/v2"), ("ready", False),
                                 ("checked_at_unix_s", 80), ("checked_at_unix_s", 110)):
                with self.subTest(field=field):
                    document = copy.deepcopy(original)
                    document[field] = value
                    path.write_text(json.dumps(document))
                    with self.assertRaises(RuntimeError):
                        verify_readiness(path, contract, run_token="test-run", case_id="test-case", max_age_s=10, now=100.1)

    def test_checker_does_not_trust_top_level_ready_or_stale_sample(self):
        contract = load_contract(EXAMPLE)
        for field, value in (("topic", "/wrong"), ("message_type", "wrong/Type"),
                             ("frame_id", "wrong"), ("sample_age_s", 2),
                             ("sample_age_s", float("nan")), ("ready", False)):
            with tempfile.TemporaryDirectory() as directory:
                report = ready_report(contract)
                report["checks"]["lidar"][field] = value
                path = Path(directory) / "receipt.json"
                path.write_text(json.dumps(report))
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RuntimeError):
                        verify_readiness(path, contract, run_token="test-run", case_id="test-case", max_age_s=10, now=100.1)


class FakeAdapter:
    def __init__(self):
        self.park_calls = 0

    def load_scenario(self, name, load_network=True):
        pass

    def park_and_check(self, timeout_s):
        self.park_calls += 1
        return {"park_verified": True}


class FakeSource:
    def __init__(self):
        self.samples = iter([TelemetrySample(0, 0, 0, 2), TelemetrySample(1, 10, 0, 0), TelemetrySample(2, 10, 0, 0)])

    def next_sample(self, timeout_s):
        time.sleep(0.05)
        return next(self.samples, None)

    def close(self):
        pass


class IntegrationRunnerTests(unittest.TestCase):
    def _config(self, directory, valid):
        config = json.loads((ROOT / "configs/validation/live.example.json").read_text())
        config["scenarios"][0]["load_settle_s"] = 0
        config["external_stack"] = {"contract_file": str(EXAMPLE), "readiness_max_age_s": 10}
        # Synthetic producer implements the same boundary as a real user's
        # readiness hook; it intentionally does not contact ROS or a simulator.
        producer = directory / "receipt.py"
        producer.write_text(
            "import json,sys,time\nsys.path.insert(0,{!r})\n".format(str(ROOT / "src")) +
            "from morai_reliable.validation.stack_contract import load_contract\n"
            "from morai_reliable.validation.stack_probe import ChannelObservations\n"
            "contract=load_contract(sys.argv[1])\nobserver=ChannelObservations(contract)\n"
            "for channel in contract['document']['channels']:\n"
            " if channel['required_before_start']:\n"
            "  observer.observed_type(channel['id'],channel['message_type'])\n"
            "  observer.observed_message(channel['id'],{'header':{'frame_id':channel.get('frame_id')}})\n"
            "report=observer.report(run_token=sys.argv[3],case_id=sys.argv[4])\n"
            "report['ready']=" + repr(valid) + "\n" +
            "with open(sys.argv[2],'x') as output: json.dump(report,output)\n"
        )
        marker = directory / "controller_started"
        controller = "import pathlib,time; pathlib.Path({!r}).touch(); time.sleep(30)".format(str(marker))
        config["commands"] = {
            "prepare": [[sys.executable, str(producer), "{stack_contract}", "{stack_readiness_file}", "{stack_run_token}", "{case_id}"]],
            "start": [[sys.executable, "-c", controller]],
        }
        path = directory / "config.json"
        path.write_text(json.dumps(config))
        return path, marker

    def test_fresh_contract_receipt_precedes_start_and_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path, marker = self._config(directory, True)
            adapter = FakeAdapter()
            rows = run_campaign(path, directory / "out", live=True, allow_motion=True,
                                adapter=adapter, telemetry_factory=lambda *_: FakeSource())
            self.assertEqual(rows[0]["verdict"], "SUCCESS")
            self.assertEqual(rows[0]["stack_readiness"], "VERIFIED")
            self.assertTrue(marker.exists())
            case = directory / "out/my_mrp_scene"
            self.assertEqual((case / "external_stack_contract.json").read_bytes(), EXAMPLE.read_bytes())
            self.assertTrue((case / "stack_readiness.json").is_file())
            self.assertEqual(adapter.park_calls, 1)
            events = [json.loads(line) for line in (case / "events.jsonl").read_text().splitlines()]
            ready_index = next(i for i, event in enumerate(events) if event["event"] == "STACK_READY")
            start_index = next(i for i, event in enumerate(events) if event["event"] == "COMMAND_START" and event["stage"] == "start")
            self.assertLess(ready_index, start_index)

    def test_not_ready_does_not_start_controller_and_still_parks(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path, marker = self._config(directory, False)
            adapter = FakeAdapter()
            rows = run_campaign(path, directory / "out", live=True, allow_motion=True,
                                adapter=adapter, telemetry_factory=lambda *_: FakeSource())
            self.assertEqual(rows[0]["verdict"], "SYSTEM_ERROR")
            self.assertEqual(rows[0]["stack_readiness"], "FAILED")
            self.assertFalse(marker.exists())
            self.assertEqual(adapter.park_calls, 1)
            self.assertEqual(rows[0]["cleanup_status"], "VERIFIED")


if __name__ == "__main__":
    unittest.main()
