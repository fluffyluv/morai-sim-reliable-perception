"""Opt-in, versioned boundary between the validator and a user-owned stack.

Readiness is an observation contract, not a declaration that a route is safe.
The framework neither knows the planner's internals nor converts message types.
"""

import hashlib
import json
import math
import re
from pathlib import Path


INTERFACE = "morai-rp.external-stack/v1"


def _finite_positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("{} must be a finite positive number".format(label))
    return float(value)


def load_contract(path):
    """Read a ROS 1/rosbridge topic contract without connecting to anything."""
    path = Path(path).resolve()
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    if (not isinstance(document, dict) or type(document.get("schema_version")) is not int or
            document.get("schema_version") != 1 or document.get("interface") != INTERFACE):
        raise ValueError("external stack contract requires schema_version 1 and interface {}".format(INTERFACE))
    if not isinstance(document.get("stack_id"), str) or not document["stack_id"].strip():
        raise ValueError("external stack contract requires a nonempty stack_id")
    frames = document.get("frames")
    if not isinstance(frames, dict) or not all(isinstance(frames.get(key), str) and frames[key] for key in ("map", "ego")):
        raise ValueError("external stack frames must declare map and ego frame names")
    channels = document.get("channels")
    if not isinstance(channels, list) or not channels:
        raise ValueError("external stack channels must be a nonempty list")
    ids = set()
    required = 0
    for item in channels:
        if not isinstance(item, dict) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(item.get("id", ""))):
            raise ValueError("external stack channel id must be a safe nonempty identifier")
        if item["id"] in ids:
            raise ValueError("external stack channel ids must be unique")
        ids.add(item["id"])
        if not isinstance(item.get("topic"), str) or not item["topic"].startswith("/"):
            raise ValueError("channel {} requires an absolute topic name".format(item["id"]))
        if not isinstance(item.get("message_type"), str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*/[A-Za-z][A-Za-z0-9_]*", item["message_type"]):
            raise ValueError("channel {} requires a ROS 1 package/Message type".format(item["id"]))
        if item.get("direction") not in ("input", "output"):
            raise ValueError("channel direction is input or output from the external stack's perspective")
        frame = item.get("frame_id")
        if frame is not None and (not isinstance(frame, str) or not frame):
            raise ValueError("channel frame_id must be a nonempty string or null")
        if not isinstance(item.get("required_before_start"), bool):
            raise ValueError("channel required_before_start must be explicitly true or false")
        if item["required_before_start"]:
            required += 1
            _finite_positive(item.get("max_age_s"), "channel {} max_age_s".format(item["id"]))
        elif "max_age_s" in item:
            _finite_positive(item["max_age_s"], "channel {} max_age_s".format(item["id"]))
        if "units" in item and not isinstance(item["units"], dict):
            raise ValueError("channel units must be an object of documented unit declarations")
    if required == 0:
        raise ValueError("external stack contract must require at least one pre-start channel")
    return {"path": path, "document": document, "raw": raw, "sha256": hashlib.sha256(raw).hexdigest()}


def verify_readiness(path, contract, *, run_token, case_id, max_age_s, now):
    """Validate the adapter's receipt for this exact case and contract revision.

    A fresh receipt prevents stale files from silently authorizing a new run.
    Values reported by a custom adapter remain that adapter's responsibility.
    """
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or type(report.get("schema_version")) is not int:
        raise RuntimeError("external stack readiness must be a versioned JSON object")
    expected = {
        "schema_version": 1, "interface": INTERFACE,
        "stack_id": contract["document"]["stack_id"], "contract_sha256": contract["sha256"],
        "run_token": run_token, "case_id": case_id,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError("external stack readiness {} does not match this run".format(key))
    if report.get("ready") is not True:
        raise RuntimeError("external stack is not ready; inspect stack_readiness.json checks")
    checked = report.get("checked_at_unix_s")
    if isinstance(checked, bool) or not isinstance(checked, (int, float)) or not math.isfinite(checked):
        raise RuntimeError("external stack readiness requires checked_at_unix_s")
    age = now - checked
    if age < 0 or age > max_age_s:
        raise RuntimeError("external stack readiness receipt is stale or from a future clock")
    checks = report.get("checks")
    if not isinstance(checks, dict):
        raise RuntimeError("external stack readiness checks must be an object keyed by channel id")
    for channel in contract["document"]["channels"]:
        if not channel["required_before_start"]:
            continue
        check = checks.get(channel["id"], {})
        if not isinstance(check, dict) or check.get("ready") is not True:
            raise RuntimeError("external stack channel {} is not ready".format(channel["id"]))
        for field in ("topic", "message_type"):
            if check.get(field) != channel[field]:
                raise RuntimeError("external stack channel {} {} mismatch".format(channel["id"], field))
        if channel.get("frame_id") is not None and check.get("frame_id") != channel["frame_id"]:
            raise RuntimeError("external stack channel {} frame_id mismatch".format(channel["id"]))
        sample_age = check.get("sample_age_s")
        if (isinstance(sample_age, bool) or not isinstance(sample_age, (int, float)) or
                not math.isfinite(sample_age) or sample_age < 0 or sample_age + age > channel["max_age_s"]):
            raise RuntimeError("external stack channel {} has no sufficiently recent observation".format(channel["id"]))
    return report
