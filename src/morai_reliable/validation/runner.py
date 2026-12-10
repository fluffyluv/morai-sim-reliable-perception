"""Campaign lifecycle and durable evidence; external stacks remain configurable."""

import csv
import hashlib
import json
import math
import shutil
import time
import traceback
import uuid
from dataclasses import asdict
from pathlib import Path

from .config import load_config
from .engine import Evaluation, Evaluator
from .processes import OwnedProcesses
from .telemetry import SnapshotTelemetrySource, read_jsonl
from .stack_contract import load_contract, verify_readiness


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EventLog:
    def __init__(self, path):
        self.output = path.open("x", encoding="utf-8")
        self.origin = time.monotonic()

    def __call__(self, event, **fields):
        record = {"event": event, "wall_elapsed_s": time.monotonic() - self.origin}
        record.update(fields)
        self.output.write(json.dumps(record, allow_nan=False) + "\n")
        self.output.flush()

    def close(self):
        self.output.close()


def _commands(config, stage, context, processes, event, *, persistent=False):
    for index, template in enumerate(config["commands"].get(stage, [])):
        argv = [value.format_map(context) for value in template]
        name = "{}_{}".format(stage, index)
        event("COMMAND_START", stage=stage, argv=argv)
        if persistent:
            processes.start(name, argv, cwd=config["path"].parent)
        else:
            processes.run(name, argv, timeout_s=config["command_timeout_s"], cwd=config["path"].parent)
            event("COMMAND_DONE", stage=stage, index=index)


def _make_error(exc, evaluator):
    if evaluator is not None and evaluator.result is not None:
        return evaluator.result.to_dict()
    return Evaluation(
        "SYSTEM_ERROR", "SYSTEM_ERROR", "{}: {}".format(type(exc).__name__, exc),
        0.0, 0.0, 0, False, 0.0, None, 0.0,
    ).to_dict()


def _verify_start_pose(adapter, expected, freshness_s, event):
    if expected is None:
        event("SCENARIO_POSE_NOT_CHECKED", note="fresh Ego alone does not prove the requested scene was loaded")
        return "NOT_REQUESTED"
    issued = time.monotonic()
    deadline = issued + float(expected.get("timeout_s", 10.0))
    tolerance = float(expected.get("tolerance_m", 1.0))
    while time.monotonic() < deadline:
        state = adapter.snapshot_state()
        now = time.monotonic()
        received = state.get("ego_received_monotonic") if state else None
        if (isinstance(received, (int, float)) and math.isfinite(received) and
                issued <= received <= now and now - received <= freshness_s):
            x, y = float(state["x"]), float(state["y"])
            if math.isfinite(x) and math.isfinite(y):
                distance = math.hypot(x - expected["x"], y - expected["y"])
                if distance <= tolerance:
                    event("SCENARIO_POSE_MATCHED", distance_m=distance, tolerance_m=tolerance)
                    return "MATCHED"
        time.sleep(0.05)
    raise RuntimeError("fresh Ego pose did not match expected_start within its timeout")


def run_campaign(config_path, output_dir, *, live=False, allow_motion=False,
                 adapter=None, telemetry_factory=None):
    """Run replay or an explicitly armed live campaign.

    Replay executes no commands and calls no simulator backend. Live requires
    allow_motion=True, an MRP backend, a scenario loader (backend or load hook),
    and configurable user stack hooks. The backend must provide verified Park
    cleanup; terminating Python alone cannot guarantee a stopped vehicle.
    """
    config = load_config(config_path)
    if live and not allow_motion:
        raise ValueError("live validation can move a vehicle; explicit allow_motion=True is required")
    if live and adapter is None:
        raise ValueError("live validation requires an MRP adapter")
    if live and not callable(getattr(adapter, "park_and_check", None)):
        raise ValueError("MRP adapter must support park_and_check(timeout_s=...)")
    for scenario in config["scenarios"]:
        if live:
            if not scenario.get("simulator_name") and not config["commands"].get("load"):
                raise ValueError("live scenario requires simulator_name or a load command")
        elif "telemetry_file" not in scenario or not scenario["telemetry_file"].is_file():
            raise ValueError("replay requires an existing telemetry_file for each scenario")
        if "scenario_file" in scenario and not scenario["scenario_file"].is_file():
            raise ValueError("scenario_file does not exist: {}".format(scenario["scenario_file"]))
    output_dir = Path(output_dir).resolve()
    # Never overwrite earlier results or silently resume against changed inputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(output_dir / "campaign_config.json", config["document"])
    _write_json(output_dir / "campaign_state.json", {"state": "RUNNING", "mode": "live" if live else "replay"})
    rows = []
    interrupted = False
    campaign_error = None
    active_case_dir = None
    try:
        for scenario in config["scenarios"]:
            active_case_dir = output_dir / scenario["id"]
            row = _run_case(config, scenario, active_case_dir, live,
                            adapter, telemetry_factory)
            rows.append(row)
            _write_summary(output_dir / "summary.csv", rows)
            if row.get("category") == "SYSTEM_ERROR" or row.get("cleanup_status") == "FAILED":
                campaign_error = row.get("reason", "scenario or cleanup system error")
                break
    except KeyboardInterrupt:
        interrupted = True
        if active_case_dir is not None and (active_case_dir / "result.json").is_file():
            last = json.loads((active_case_dir / "result.json").read_text(encoding="utf-8"))
            if not rows or rows[-1]["case_id"] != last["case_id"]:
                rows.append(last)
                _write_summary(output_dir / "summary.csv", rows)
        raise
    except BaseException as exc:
        campaign_error = "{}: {}".format(type(exc).__name__, exc)
        raise
    finally:
        _write_json(output_dir / "campaign_state.json", {
            "state": "INTERRUPTED" if interrupted else "ERROR" if campaign_error else "FINISHED",
            "mode": "live" if live else "replay", "completed_cases": len(rows),
            "configured_cases": len(config["scenarios"]), "error": campaign_error,
        })
    return rows


def _run_case(config, scenario, case_dir, live, adapter, telemetry_factory):
    case_dir.mkdir()
    event = EventLog(case_dir / "events.jsonl")
    processes = OwnedProcesses(case_dir / "process_logs")
    evaluator = Evaluator(scenario["criteria_object"])
    context = {
        "case_id": scenario["id"], "case_dir": str(case_dir),
        "scenario_file": str(scenario.get("scenario_file", "")),
        "scenario_name": scenario.get("simulator_name", ""),
        "goal_x": str(evaluator.criteria.goal_x), "goal_y": str(evaluator.criteria.goal_y),
    }
    manifest = {"id": scenario["id"], "criteria": asdict(evaluator.criteria), "mode": "live" if live else "replay"}
    integration = config.get("external_stack")
    readiness = None
    readiness_status = "NOT_CHECKED" if integration is not None and live else "NOT_REQUESTED"
    if integration is not None:
        contract_snapshot = case_dir / "external_stack_contract.json"
        # Preserve the exact bytes validated with the campaign config, rather
        # than rereading a file that another process could edit mid-campaign.
        contract_snapshot.write_bytes(integration["raw"])
        contract = load_contract(contract_snapshot)
        context.update({
            "stack_contract": str(contract_snapshot),
            "stack_readiness_file": str(case_dir / "stack_readiness.json"),
            "stack_run_token": uuid.uuid4().hex,
        })
        manifest["external_stack"] = {
            "interface": contract["document"]["interface"],
            "stack_id": contract["document"]["stack_id"],
            "sha256": contract["sha256"], "snapshot": contract_snapshot.name,
            "readiness_max_age_s": integration["readiness_max_age_s"],
        }
    if live:
        manifest["collision_observation_mode"] = config["collision_mode"]
    for key in ("scenario_file", "telemetry_file"):
        if key in scenario:
            source = scenario[key]
            snapshot_name = "input_{}_{}".format(key[:-5], source.name)
            manifest[key] = {"name": source.name, "sha256": _hash(source), "snapshot": snapshot_name}
            # Native scenario input can be large; keep exact bytes for reproducibility.
            # These runtime outputs are user-owned and should not be committed.
            shutil.copyfile(str(source), str(case_dir / snapshot_name))
    _write_json(case_dir / "input_manifest.json", manifest)
    source = None
    result = None
    error = None
    cleanup_errors = []
    pose_check = "NOT_APPLICABLE" if not live else "NOT_REQUESTED"
    started_at = time.monotonic()
    try:
        event("CASE_START", id=scenario["id"], mode=manifest["mode"])
        if live:
            # Start recorders before scenario changes to retain preparation failures.
            _commands(config, "record", context, processes, event, persistent=True)
            event("SCENARIO_LOADING", name=scenario.get("simulator_name"))
            if config["commands"].get("load"):
                _commands(config, "load", context, processes, event)
            else:
                # MRP 26.R1.H3 recovered with its saved Ego network sidecar;
                # preserve-network loading is a separate build-specific option.
                adapter.load_scenario(scenario["simulator_name"], load_network=bool(scenario.get("load_network", True)))
            event("SCENARIO_LOADED")
            event("SCENARIO_SETTLING", duration_s=scenario["load_settle_s"])
            time.sleep(scenario["load_settle_s"])
            if scenario.get("expected_start") is not None:
                pose_check = "FAILED"
            pose_check = _verify_start_pose(adapter, scenario.get("expected_start"),
                                            evaluator.criteria.max_sample_gap_s, event)
            _commands(config, "stack", context, processes, event, persistent=True)
            _commands(config, "prepare", context, processes, event)
            processes.check_running(prefix="stack_")
            if integration is not None:
                event("STACK_READINESS_CHECK", contract_sha256=contract["sha256"])
                readiness_status = "FAILED"
                readiness = verify_readiness(
                    context["stack_readiness_file"], contract,
                    run_token=context["stack_run_token"], case_id=scenario["id"],
                    max_age_s=integration["readiness_max_age_s"], now=time.time(),
                )
                readiness_status = "VERIFIED"
                event("STACK_READY", stack_id=contract["document"]["stack_id"],
                      evidence="stack_readiness.json")
            source = (telemetry_factory(adapter, scenario) if telemetry_factory else
                      SnapshotTelemetrySource(
                          adapter, freshness_s=evaluator.criteria.max_sample_gap_s,
                          collision_mode=config["collision_mode"],
                          collision_publisher_check_max_age_s=config["collision_publisher_check_max_age_s"],
                      ))
            _commands(config, "start", context, processes, event, persistent=True)
            event("WAITING_FOR_DEPARTURE")
            while evaluator.result is None:
                processes.check_running()
                processes.check_running(prefix="stack_")
                sample = source.next_sample(evaluator.criteria.max_sample_gap_s)
                if sample is None:
                    previous = evaluator.previous
                    now = (previous.time_s + evaluator.criteria.max_sample_gap_s
                           if previous is not None else 0.0)
                    result = evaluator.telemetry_lost(now)
                    break
                before = evaluator.state
                result = evaluator.feed(sample)
                _write_sample(case_dir, sample)
                event("TELEMETRY", **asdict(sample))
                if evaluator.state != before:
                    event("STATE_CHANGE", previous=before, state=evaluator.state)
        else:
            event("REPLAY_ONLY", note="no scenario load, control, or external commands are executed")
            for sample in read_jsonl(scenario["telemetry_file"]):
                before = evaluator.state
                result = evaluator.feed(sample)
                _write_sample(case_dir, sample)
                if evaluator.state != before:
                    event("STATE_CHANGE", previous=before, state=evaluator.state, time_s=sample.time_s)
                if result is not None:
                    break
            result = evaluator.incomplete()
        result = (result or evaluator.incomplete()).to_dict()
        event("VERDICT", verdict=result["verdict"], category=result["category"])
    except KeyboardInterrupt as exc:
        error = exc
        result = _make_error(exc, evaluator)
        result.update(verdict="MANUAL_ABORT", category="INTERRUPTED", reason="user interrupted the campaign")
        event("MANUAL_ABORT")
        raise
    except Exception as exc:
        error = exc
        result = _make_error(exc, evaluator)
        event("SYSTEM_ERROR", message=result["reason"])
        (case_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if source is not None:
            try:
                source.close()
            except Exception as exc:
                cleanup_errors.append("telemetry close: {}".format(exc))
        if live:
            try:
                _commands(config, "stop", context, processes, event)
            except Exception as exc:
                cleanup_errors.append("stop hook: {}".format(exc))
            # An owned controller must no longer send drive commands when Park
            # verification is requested. Never kill a pre-existing stack.
            cleanup_errors.extend(processes.close())
            try:
                receipt = adapter.park_and_check(timeout_s=config["stop_timeout_s"])
                if not (receipt is True or isinstance(receipt, dict) and receipt.get("park_verified") is True):
                    raise RuntimeError("adapter did not verify Park and standstill")
                event("PARK_VERIFIED", receipt=receipt)
            except Exception as exc:
                cleanup_errors.append("Park verification: {}".format(exc))
        else:
            cleanup_errors.extend(processes.close())
        if result is None:
            result = _make_error(error or RuntimeError("case did not complete"), evaluator)
        result.update({
            "case_id": scenario["id"], "mode": manifest["mode"],
            "wall_elapsed_s": time.monotonic() - started_at,
            "cleanup_status": "FAILED" if cleanup_errors else "VERIFIED" if live else "NOT_APPLICABLE",
            "cleanup_errors": cleanup_errors,
            "input_manifest": "input_manifest.json",
            "collision_observation_mode": config["collision_mode"] if live else "recorded_trace",
            "scenario_pose_check": pose_check,
            "stack_readiness": readiness_status,
        })
        event("CASE_FINISHED", cleanup_status=result["cleanup_status"])
        _write_json(case_dir / "result.json", result)
        event.close()
    return result


def _write_sample(case_dir, sample):
    path = case_dir / "telemetry.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if new:
            writer.writerow(("time_s", "x", "y", "speed_mps", "collision_ids"))
        writer.writerow((sample.time_s, sample.x, sample.y, sample.speed_mps, json.dumps(sample.collision_ids)))


def _write_summary(path, rows):
    fields = ("case_id", "mode", "verdict", "category", "elapsed_s", "observed_s", "sample_count",
              "departed", "max_speed_mps", "min_goal_distance_m", "traveled_distance_m", "cleanup_status")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
