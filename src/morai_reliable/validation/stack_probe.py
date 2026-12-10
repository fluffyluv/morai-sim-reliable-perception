"""Read-only rosbridge readiness probe for a user-edited external-stack contract.

No scenario, route, gear or control messages are published. Freshness refers to
local message receipt, not sensor acquisition time or synchronized ROS clocks.
"""

import argparse
from collections.abc import Mapping
import json
import sys
import threading
import time
from pathlib import Path

from .stack_contract import INTERFACE, load_contract


class ChannelObservations:
    """Small transport-independent observer, also used by CPU contract tests."""

    def __init__(self, contract):
        self.contract = contract
        self.types = {}
        self.messages = {}
        self.lock = threading.Lock()

    def observed_type(self, channel_id, response):
        with self.lock:
            # roslibpy 1.8.1 returns ServiceResponse (a Mapping), not a dict.
            self.types[channel_id] = response.get("type") if isinstance(response, Mapping) else response

    def observed_message(self, channel_id, message, received_at=None):
        header = message.get("header", {})
        stamp = header.get("stamp") if isinstance(header, Mapping) else None
        if isinstance(stamp, Mapping):
            stamp = dict(stamp)
        with self.lock:
            self.messages[channel_id] = {
                "received_at": time.monotonic() if received_at is None else received_at,
                "frame_id": header.get("frame_id") if isinstance(header, Mapping) else None,
                "header_stamp": stamp,
            }

    def report(self, *, run_token, case_id, now_monotonic=None, now_unix=None):
        now = time.monotonic() if now_monotonic is None else now_monotonic
        checks = {}
        with self.lock:
            for channel in self.contract["document"]["channels"]:
                message = self.messages.get(channel["id"])
                observed_type = self.types.get(channel["id"])
                check = {
                    "topic": channel["topic"], "message_type": observed_type,
                    "required_before_start": channel["required_before_start"],
                    "frame_id": message["frame_id"] if message else None,
                    "sample_age_s": max(0.0, now - message["received_at"]) if message else None,
                    "header_stamp": message["header_stamp"] if message else None,
                    "ready": False,
                }
                if observed_type != channel["message_type"]:
                    check["reason"] = "topic type absent or does not match the contract"
                elif message is None:
                    check["reason"] = "no message received during this probe"
                elif channel.get("frame_id") is not None and check["frame_id"] != channel["frame_id"]:
                    check["reason"] = "header.frame_id does not match the contract"
                elif channel.get("max_age_s") is not None and check["sample_age_s"] > channel["max_age_s"]:
                    check["reason"] = "last locally received message is older than max_age_s"
                else:
                    check["ready"] = True
                    check["reason"] = "observed type, message and requested frame match"
                checks[channel["id"]] = check
        required_ready = all(check["ready"] for check in checks.values() if check["required_before_start"])
        return {
            "schema_version": 1, "interface": INTERFACE,
            "stack_id": self.contract["document"]["stack_id"],
            "contract_sha256": self.contract["sha256"],
            "run_token": run_token, "case_id": case_id,
            "checked_at_unix_s": time.time() if now_unix is None else now_unix,
            "ready": required_ready, "checks": checks,
            "evidence_kind": "rosbridge_local_observation",
            "freshness_basis": "local_receipt_monotonic",
            "limitations": [
                "Does not prove acquisition freshness, clock synchronization or TF connectivity.",
                "Does not validate units, calibration, model quality, route safety or driveability.",
                "A required topic must publish before the start hook; optional control output may be absent.",
            ],
        }


def observe_rosbridge(contract, *, run_token, case_id, host, port, timeout_s):
    """Observe topic types and messages using an owned rosbridge connection."""
    try:
        import roslibpy
    except ImportError as exc:
        raise RuntimeError("install the simulator extra: pip install -e '.[simulator]'") from exc
    observer = ChannelObservations(contract)
    client = roslibpy.Ros(host=host, port=port)
    topics = []
    started = time.monotonic()
    try:
        client.run(timeout=timeout_s)
        for channel in contract["document"]["channels"]:
            topic = roslibpy.Topic(client, channel["topic"], channel["message_type"], queue_length=1)
            topic.subscribe(lambda message, key=channel["id"]: observer.observed_message(key, message))
            topics.append(topic)
        next_query = 0.0
        while time.monotonic() - started < timeout_s:
            now = time.monotonic()
            if now >= next_query:
                for channel in contract["document"]["channels"]:
                    client.get_topic_type(
                        channel["topic"],
                        callback=lambda response, key=channel["id"]: observer.observed_type(key, response),
                        errback=lambda _error: None,
                    )
                next_query = now + 0.5
            report = observer.report(run_token=run_token, case_id=case_id)
            if report["ready"]:
                return report
            time.sleep(0.05)
        return observer.report(run_token=run_token, case_id=case_id)
    finally:
        for topic in topics:
            try:
                topic.unsubscribe()
            except Exception:
                pass
        client.terminate()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--check-only", action="store_true", help="Validate and describe a contract; never connect to ROS")
    parser.add_argument("--output", help="New readiness JSON path supplied by the validator")
    parser.add_argument("--run-token", help="Opaque per-case token supplied by the validator")
    parser.add_argument("--case-id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args(argv)
    try:
        contract = load_contract(args.contract)
        if args.check_only:
            print(json.dumps({"interface": INTERFACE, "stack_id": contract["document"]["stack_id"],
                              "contract_sha256": contract["sha256"], "channels": contract["document"]["channels"]}, indent=2))
            return 0
        if not args.output or not args.run_token or not args.case_id:
            parser.error("--output, --run-token and --case-id are required unless --check-only is used")
        if not 0 < args.timeout < float("inf"):
            parser.error("--timeout must be a finite positive number")
        output = Path(args.output)
        if output.exists():
            raise FileExistsError("refusing to overwrite an existing readiness receipt: {}".format(output))
        report = observe_rosbridge(contract, run_token=args.run_token, case_id=args.case_id,
                                   host=args.host, port=args.port, timeout_s=args.timeout)
        # Validate serialization before creating a receipt. An unsupported
        # transport object must not leave behind a truncated JSON artifact.
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with output.open("x", encoding="utf-8") as destination:
            destination.write(serialized)
        if not report["ready"]:
            print("Stack readiness not satisfied; inspect {}".format(output), file=sys.stderr)
            return 2
        print("Observed required pre-start channels; receipt: {}".format(output))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Stack integration error: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
