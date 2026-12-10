"""JSON configuration with explicit user-owned integration commands."""

import json
import math
import re
from pathlib import Path

from .engine import Criteria
from .stack_contract import load_contract


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("{} must be a finite positive number".format(label))
    return float(value)


def load_config(path):
    path = Path(path).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("validation schema_version must be 1")
    profile = document.get("simulator")
    if not isinstance(profile, str) or profile.strip().casefold() != "mrp":
        raise ValueError("this public validator requires simulator: mrp; MR profiles are not interchangeable")
    if not isinstance(document.get("scenarios"), list) or not document["scenarios"]:
        raise ValueError("scenarios must be a nonempty list")
    if not isinstance(document.get("criteria"), dict):
        raise ValueError("criteria must be an object with goal_x and goal_y")
    criteria = Criteria.from_dict(document["criteria"])
    ids = set()
    scenarios = []
    for raw in document["scenarios"]:
        if not isinstance(raw, dict) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(raw.get("id", ""))):
            raise ValueError("scenario id must be a safe nonempty directory name")
        if raw["id"] in ids:
            raise ValueError("scenario ids must be unique")
        ids.add(raw["id"])
        item = dict(raw)
        if "simulator_name" in item and (not isinstance(item["simulator_name"], str) or not item["simulator_name"].strip()):
            raise ValueError("simulator_name must be a nonempty string")
        if "load_network" in item and not isinstance(item["load_network"], bool):
            raise ValueError("scenario load_network must be a JSON boolean")
        settle = item.get("load_settle_s", 4.0)
        if isinstance(settle, bool) or not isinstance(settle, (int, float)) or not math.isfinite(settle) or settle < 0:
            raise ValueError("scenario load_settle_s must be a finite nonnegative number")
        item["load_settle_s"] = float(settle)
        if "expected_start" in item:
            expected = item["expected_start"]
            if not isinstance(expected, dict) or set(expected) - {"x", "y", "tolerance_m", "timeout_s"}:
                raise ValueError("expected_start supports x, y, tolerance_m, timeout_s")
            for axis in ("x", "y"):
                number = expected.get(axis)
                if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
                    raise ValueError("expected_start.{} must be finite".format(axis))
            _positive(expected.get("tolerance_m", 1.0), "expected_start.tolerance_m")
            _positive(expected.get("timeout_s", 10.0), "expected_start.timeout_s")
        for field in ("telemetry_file", "scenario_file"):
            if field in item:
                candidate = Path(item[field]).expanduser()
                item[field] = candidate if candidate.is_absolute() else path.parent / candidate
        if "criteria" in item:
            if not isinstance(item["criteria"], dict):
                raise ValueError("scenario criteria must be an object")
            merged = dict(document["criteria"])
            merged.update(item["criteria"])
            item["criteria_object"] = Criteria.from_dict(merged)
        else:
            item["criteria_object"] = criteria
        scenarios.append(item)
    commands = document.get("commands", {})
    allowed = {"load", "stack", "prepare", "start", "stop", "record"}
    if not isinstance(commands, dict) or set(commands) - allowed:
        raise ValueError("commands supports load, stack, prepare, start, stop, record only")
    # Each stage is a list of argv arrays. No command-string shell is implicit.
    for stage, entries in commands.items():
        if not isinstance(entries, list):
            raise ValueError("commands.{} must be a list of argument arrays".format(stage))
        for argv in entries:
            if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) and arg for arg in argv):
                raise ValueError("commands.{} contains an invalid argv array".format(stage))
    command_timeout = _positive(document.get("command_timeout_s", 60.0), "command_timeout_s")
    stop_timeout = _positive(document.get("stop_timeout_s", 10.0), "stop_timeout_s")
    telemetry = document.get("telemetry", {})
    if not isinstance(telemetry, dict) or set(telemetry) - {"collision_mode", "collision_publisher_check_max_age_s"}:
        raise ValueError("telemetry supports collision_mode and collision_publisher_check_max_age_s")
    collision_mode = telemetry.get("collision_mode", "heartbeat")
    if collision_mode not in ("heartbeat", "event"):
        raise ValueError("telemetry.collision_mode must be heartbeat or event")
    presence_age = _positive(telemetry.get("collision_publisher_check_max_age_s", 10.0),
                             "telemetry.collision_publisher_check_max_age_s")
    external_stack = document.get("external_stack")
    integration = None
    if external_stack is not None:
        if not isinstance(external_stack, dict) or set(external_stack) - {"contract_file", "readiness_max_age_s"}:
            raise ValueError("external_stack supports contract_file and readiness_max_age_s only")
        contract_file = external_stack.get("contract_file")
        if not isinstance(contract_file, str) or not contract_file:
            raise ValueError("external_stack.contract_file must be a nonempty path")
        contract_path = Path(contract_file).expanduser()
        if not contract_path.is_absolute():
            contract_path = path.parent / contract_path
        integration = load_contract(contract_path)
        integration["readiness_max_age_s"] = _positive(
            external_stack.get("readiness_max_age_s", 10.0), "external_stack.readiness_max_age_s")
    return {
        "path": path, "document": document, "criteria": criteria, "scenarios": scenarios,
        "commands": commands, "command_timeout_s": command_timeout,
        "stop_timeout_s": stop_timeout,
        "collision_mode": collision_mode, "collision_publisher_check_max_age_s": presence_age,
        "external_stack": integration,
    }
