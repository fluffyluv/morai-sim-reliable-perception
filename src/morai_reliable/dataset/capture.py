"""Bounded synchronous MRP capture, with immutable inputs and resumable ledger.

This small public collector handles stationary snapshots, not every private
competition sampling/ground policy. It copies raw files and never deletes or
renames simulator-owned SensorData. The backend is injectable for CPU tests.
"""

from contextlib import contextmanager
import fcntl
import fnmatch
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from .common import append_jsonl, atomic_json, canonical_mrp, read_json, read_jsonl, safe_relative, sha256
from .native import parse_native, validate_png, validate_xyzi


DEFAULT_REQUIRED = ["CAMERA_{}/{{capture}}_Intensity.png".format(i) for i in range(1, 5)] + [
    "LIDAR_5/{capture}_Intensity.bin", "LIDAR_5/{capture}_Instance.txt",
    "LIDAR_5/{capture}_Instance_8Points.txt",
]
CAPTURE_ID = re.compile(r"^\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{6}$")


def capture_id(path):
    name = os.path.basename(path) if isinstance(path, str) else path.name
    stem = name.split("_", 1)[0].rsplit(".", 1)[0]
    return stem if CAPTURE_ID.fullmatch(stem) else None


def _native_entries(root):
    """Yield matching names before requesting any per-file metadata.

    Scandir can obtain directory type from directory entries. More importantly,
    known old captures are filtered by filename before is_file/stat, avoiding a
    metadata lookup for every historical file on each 100 ms poll.
    """
    with os.scandir(root) as sensors:
        for sensor in sensors:
            if not sensor.is_dir(follow_symlinks=False):
                continue
            with os.scandir(sensor.path) as entries:
                for entry in entries:
                    ident = capture_id(entry.name)
                    if ident is not None:
                        yield sensor.name, entry, ident


def _baseline_capture_ids(root):
    """Names-only baseline; no old point/image contents or file stat needed.

    Even an incomplete or nonregular old timestamp name is conservatively
    excluded. It cannot become the new request's accepted snapshot later.
    """
    return {ident for _, _, ident in _native_entries(root)}


def _inventory(root, exclude_capture_ids=None):
    """Return full metadata for relevant files, optionally excluding old IDs."""
    excluded = exclude_capture_ids if exclude_capture_ids is not None else set()
    result = {}
    for sensor_name, entry, ident in _native_entries(root):
        if ident in excluded:
            continue
        if not entry.is_file(follow_symlinks=False):
            continue
        stat = entry.stat(follow_symlinks=False)
        result[sensor_name + "/" + entry.name] = (stat.st_size, stat.st_mtime_ns)
    return result


def _group(inventory, ident):
    return {name: value for name, value in inventory.items() if capture_id(name) == ident}


def _required_present(files, patterns, ident, allow_empty):
    for pattern in patterns:
        rendered = pattern.format(capture=ident)
        matching = [name for name in files if fnmatch.fnmatchcase(name, rendered)]
        if len(matching) != 1:
            return False
        size = files[matching[0]][0]
        if size <= 0 and not (allow_empty and matching[0].endswith(("_Instance.txt", "_Instance_8Points.txt"))):
            return False
    return True


def wait_for_capture(sensor_dir, before, patterns, timeout_s=90.0, stable_s=0.6,
                     allow_empty=False, poll_s=0.1):
    """Match exact new timestamps across sensors, not independent nearest files."""
    sensor_dir = Path(sensor_dir)
    # Both a legacy full inventory mapping and a names-only ID baseline are
    # accepted. Input evidence is not edited or normalized on disk.
    baseline_ids = {capture_id(name) for name in before}
    previous = None
    stable_since = None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        current = _inventory(sensor_dir, exclude_capture_ids=baseline_ids)
        new_ids = {capture_id(name) for name in current} - baseline_ids
        if len(new_ids) > 1:
            raise RuntimeError("Multiple new capture IDs: another collector or unsolicited save is active")
        if new_ids:
            ident = next(iter(new_ids))
            files = _group(current, ident)
            if _required_present(files, patterns, ident, allow_empty):
                if files == previous:
                    if stable_since is not None and time.monotonic() - stable_since >= stable_s:
                        return ident, files
                else:
                    previous, stable_since = files, time.monotonic()
        time.sleep(poll_s)
    raise TimeoutError("No complete stable synchronized SaveSensorData group before timeout; raw files retained")


@contextmanager
def _capture_lock(sensor_dir):
    key = hashlib.sha256(str(Path(sensor_dir).resolve()).encode()).hexdigest()[:20]
    lock_path = Path(tempfile.gettempdir()) / ("morai_reliable_capture_" + key + ".lock")
    with lock_path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another public collector owns this SensorData root") from error
        yield


def _verify_manifest(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    canonical_mrp(manifest.get("simulator"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Expected public MRP campaign manifest schema 1")
    # Normalize only this parsed copy. Input bytes, source hashes and existing
    # session contracts are not rewritten or weakened for a case-only edit.
    manifest["simulator"] = "MRP"
    ids = set()
    for scene in manifest.get("scenes", []):
        ident = scene["scene_id"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", ident) or ident in ids:
            raise ValueError("Unsafe or duplicate scene_id")
        ids.add(ident)
        for field, digest_field in (("scenario", "scenario_sha256"), ("network_sidecar", "network_sha256")):
            path = safe_relative(manifest_path.parent, scene[field])
            if sha256(path) != scene[digest_field]:
                raise ValueError("Campaign file checksum changed: {}".format(scene[field]))
    if not ids:
        raise ValueError("Campaign has no scenes")
    return manifest


def _install(source, destination):
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("Refusing a symlink simulator destination")
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise FileExistsError("Scenario name already belongs to different content: {}".format(destination.name))
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open("rb") as incoming, destination.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    if sha256(source) != sha256(destination):
        raise RuntimeError("Installed scenario checksum differs")


def audit_capture(root, scene, class_map=None):
    """Structural/native-GT QA, not a ground/collision/visibility certificate."""
    root = Path(root)
    lidar = list(root.glob("LIDAR_*/*_Intensity.bin"))
    labels = list(root.glob("LIDAR_*/*_Instance.txt"))
    if len(lidar) != 1 or len(labels) != 1:
        raise ValueError("Exactly one synchronized LiDAR/annotation pair is required")
    if capture_id(lidar[0]) != capture_id(labels[0]):
        raise ValueError("LiDAR and native GT timestamp mismatch")
    boxes = parse_native(labels[0], class_map)
    if not boxes and not scene.get("allow_empty_annotations", False):
        raise ValueError("Non-background scene has empty native annotations")
    actual = {box["parent_uid"] for box in boxes}
    missing = set(scene.get("expected_parent_uids", [])) - actual
    if missing:
        raise ValueError("MRP asset did not appear in native GT: {}".format(sorted(missing)))
    cameras = {path.parent.name: validate_png(path) for path in root.glob("CAMERA_*/*_Intensity.png")}
    if not cameras:
        raise ValueError("No valid native camera intensity/RGB images")
    return {"native_boxes": len(boxes), "parent_uids": sorted(actual),
            "lidar": validate_xyzi(lidar[0]), "cameras": cameras,
            "checks": ["native_schema", "finite_geometry", "component_identity", "required_actor_annotations", "float32_xyzi", "png_integrity_dimensions"],
            "not_certified": ["ground_contact", "camera_visibility", "sensor_point_coverage", "asset_animation", "exact_exposure_time"]}


def _confirm_pose(backend, expected, timeout_s, tolerance_m, *, received_after,
                  report_path=None):
    """Require a new post-settle Ego observation before any post-load Park RPC.

    Object telemetry is retained as diagnostic evidence, not an arbitrary
    actor-count gate. Native annotation/expected-parent checks remain separate.
    A fresh receipt plus pose match is not a simulator scene acknowledgement.
    """
    deadline = time.monotonic() + timeout_s
    report = {"status": "WAITING", "reason": "no_new_ego", "received_after_monotonic": received_after,
              "expected_xy": {"x": float(expected["x"]), "y": float(expected["y"])},
              "tolerance_m": tolerance_m, "object_count_policy": "diagnostic_only"}
    while time.monotonic() < deadline:
        snapshot = backend.snapshot_state()
        now = time.monotonic()
        ego = snapshot.get("ego") or {}
        position = ego.get("position") or {}
        received = snapshot.get("ego_received_monotonic")
        new_ego = (not isinstance(received, bool) and isinstance(received, (int, float)) and
                   math.isfinite(received) and received_after < received <= now)
        try:
            error = math.hypot(float(position["x"]) - float(expected["x"]),
                               float(position["y"]) - float(expected["y"]))
        except (KeyError, TypeError, ValueError):
            error = float("inf")
        objects = snapshot.get("objects") or {}
        object_received = snapshot.get("objects_received_monotonic")
        valid_object_receipt = (not isinstance(object_received, bool) and isinstance(object_received, (int, float))
                                and math.isfinite(object_received) and object_received <= now)
        counts = {}
        for key in ("num_of_npcs", "num_of_pedestrian", "num_of_obstacle"):
            value = objects.get(key)
            counts[key] = value if type(value) in (int, float) and math.isfinite(value) else None
        report.update({
            "ego_received_monotonic": received if new_ego else None,
            "new_ego_since_settle": bool(new_ego),
            "pose_error_m": error if math.isfinite(error) else None,
            "objects_received_monotonic": object_received if valid_object_receipt else None,
            "objects_new_since_settle": bool(valid_object_receipt and object_received > received_after),
            "object_counts": counts,
            "reason": "pose_mismatch" if new_ego else "no_new_ego",
        })
        if new_ego and math.isfinite(error) and error <= tolerance_m:
            report.update(status="READY", reason="new_ego_and_expected_xy", verified_at_monotonic=now)
            if report_path is not None:
                atomic_json(report_path, report)
            return snapshot
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    report["status"] = "TIMEOUT"
    if report_path is not None:
        atomic_json(report_path, report)
    raise RuntimeError("Post-load Ego readiness timed out: {}; no sensor save requested".format(report["reason"]))


def _reject_observed_collision(backend):
    state = backend.snapshot_state()
    if state.get("collision_ids"):
        raise RuntimeError("Collision reported in stationary dataset scene; raw evidence retained")
    return state


def _copy_group(sensor_dir, files, target):
    target.mkdir(parents=True, exist_ok=False)
    receipts = []
    for name, expected_stat in sorted(files.items()):
        source = safe_relative(sensor_dir, name)
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != expected_stat:
            raise RuntimeError("Simulator writer changed a supposedly stable capture")
        destination = safe_relative(target, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(source)
        shutil.copy2(source, destination)
        if sha256(destination) != digest or sha256(source) != digest:
            raise RuntimeError("Raw copy checksum mismatch; partial output retained")
        receipts.append({"path": name, "bytes": destination.stat().st_size, "sha256": digest})
    return receipts


def capture_campaign(backend, manifest_path, scenario_dir, sensor_data_dir, output_dir,
                     resume=False, class_map=None):
    """Capture static scenes using load_scenario/save_sensor_data/backend evidence.

    A failure halts the campaign and preserves both native source and partial
    output. To retry a failed scene use a new output, rather than silently
    replacing its evidence. Completed scenes are checksum-verified on resume.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = _verify_manifest(manifest_path)
    scenario_dir = Path(scenario_dir).expanduser().resolve()
    sensor_dir = Path(sensor_data_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not scenario_dir.is_dir() or not sensor_dir.is_dir():
        raise ValueError("Scenario and default SensorData directories must already exist")
    if output == sensor_dir or sensor_dir in output.parents or output in sensor_dir.parents:
        raise ValueError("Capture output must be outside the simulator SensorData tree")
    options = dict(manifest.get("capture", {}))
    patterns = options.get("required_patterns", DEFAULT_REQUIRED)
    timeout_s = float(options.get("timeout_s", 120))
    stable_s = float(options.get("stable_s", 0.6))
    settle_s = float(options.get("settle_s", 4.0))
    pose_timeout_s = float(options.get("pose_timeout_s", 20.0))
    pose_tolerance_m = float(options.get("pose_tolerance_m", 1.0))
    warmup_count = int(options.get("warmup_captures", 1))
    load_network = options.get("load_network", True)
    if not isinstance(load_network, bool):
        raise ValueError("capture.load_network must be a JSON boolean")
    if (not all(math.isfinite(value) for value in (timeout_s, stable_s, settle_s, pose_timeout_s, pose_tolerance_m))
            or timeout_s <= 0 or stable_s < 0 or settle_s < 0 or pose_timeout_s <= 0 or pose_tolerance_m < 0 or not patterns):
        raise ValueError("Capture timing and required file patterns are invalid")
    if warmup_count < 0:
        raise ValueError("warmup_captures cannot be negative")
    contract = {"schema_version": 1, "manifest_sha256": sha256(manifest_path),
                "class_map": class_map, "sensor_data_root": str(sensor_dir),
                "scenario_root": str(scenario_dir), "simulator": "MRP"}
    if output.exists():
        if not resume or not (output / "session.json").exists():
            raise FileExistsError("Existing output requires --resume and an identical session")
        if read_json(output / "session.json") != contract:
            raise ValueError("Resume input/config/root checksum mismatch")
    else:
        output.mkdir(parents=True)
        atomic_json(output / "session.json", contract)
        # Preserve a portable campaign snapshot; no external absolute path needed.
        atomic_json(output / "campaign.json", manifest)
    ledger_path = output / "ledger.jsonl"
    previous = read_jsonl(ledger_path)
    completed = {}
    for row in previous:
        if row.get("status") != "captured":
            continue
        for receipt in row["files"]:
            path = safe_relative(output, receipt["path"])
            if sha256(path) != receipt["sha256"]:
                raise ValueError("Completed capture changed since previous run")
        completed[row["scene_id"]] = row
    if all(scene["scene_id"] in completed for scene in manifest["scenes"]):
        if not (output / "shutdown.json").exists() or read_json(output / "shutdown.json").get("park_verified") is not True:
            raise RuntimeError("Raw captures complete but previous exit Park unverified; inspect simulator state")
        return {"status": "complete", "captured": len(completed), "new_captures": 0}
    with _capture_lock(sensor_dir):
        try:
            for scene in manifest["scenes"]:
                ident = scene["scene_id"]
                if ident in completed:
                    continue
                target = output / "scenes" / ident
                if target.exists():
                    raise FileExistsError("Partial scene evidence exists; inspect it and use a new output")
                if (output / "STOP").exists():
                    raise KeyboardInterrupt("Graceful STOP requested")
                scenario_source = safe_relative(manifest_path.parent, scene["scenario"])
                network_source = safe_relative(manifest_path.parent, scene["network_sidecar"])
                _install(scenario_source, safe_relative(scenario_dir, ident + ".json"))
                _install(network_source, safe_relative(scenario_dir, Path("EgoNetwork") / (ident + "_MN.json")))
                initial_park = backend.park_and_check(timeout_s=float(options.get("park_timeout_s", 10)))
                if initial_park.get("park_verified") is not True:
                    raise RuntimeError("Park before scenario load could not be verified")
                # The connected 26.R1.H3 pilot recovered its ROS interfaces
                # with an Ego-only sidecar and network reload on each scene.
                # Skipping reload is build-specific and remains opt-in.
                backend.load_scenario(ident, load_network=load_network)
                # ScenarioLoad is asynchronous: the first fresh Ego message
                # may precede teardown/reconnection of the event service.
                # Allow the configured scene-settle interval before Park RPCs.
                time.sleep(settle_s)
                settled_at = time.monotonic()
                readiness_path = output / "readiness" / (ident + ".json")
                loaded = _confirm_pose(backend, scene["expected_ego"], pose_timeout_s,
                                       pose_tolerance_m, received_after=settled_at,
                                       report_path=readiness_path)
                park = backend.park_and_check(timeout_s=float(options.get("park_timeout_s", 10)))
                if park.get("park_verified") is not True:
                    raise RuntimeError("Park/stationary state was not verified; no sensor save requested")
                _reject_observed_collision(backend)
                for warmup_index in range(warmup_count):
                    warmup_before = _baseline_capture_ids(sensor_dir)
                    backend.save_sensor_data()
                    warmup_id, warmup_files = wait_for_capture(sensor_dir, warmup_before, patterns,
                                                               timeout_s, stable_s, allow_empty=True)
                    _copy_group(sensor_dir, warmup_files, output / "warmup" / ident / str(warmup_index))
                before = _baseline_capture_ids(sensor_dir)
                requested_at = time.time()
                backend.save_sensor_data()
                capture_ident, files = wait_for_capture(sensor_dir, before, patterns, timeout_s, stable_s,
                                                        scene.get("allow_empty_annotations", False))
                receipts = _copy_group(sensor_dir, files, target)
                audit = audit_capture(target, scene, class_map)
                final_park = backend.park_and_check(timeout_s=float(options.get("park_timeout_s", 10)))
                if final_park.get("park_verified") is not True:
                    raise RuntimeError("Post-capture Park could not be verified")
                final_state = _reject_observed_collision(backend)
                for receipt in receipts:
                    receipt["path"] = str(Path("scenes") / ident / receipt["path"])
                record = {"scene_id": ident, "status": "captured", "split": scene["split"],
                          "layout_group": scene["layout_group"], "capture_id": capture_ident,
                          "requested_at_unix": requested_at, "files": receipts, "audit": audit,
                          "loaded_state": loaded, "park_before": park, "park_after": final_park,
                          "post_load_readiness": str(readiness_path.relative_to(output)),
                          "post_capture_state": final_state,
                          "scenario_sha256": scene["scenario_sha256"]}
                atomic_json(target / "capture.json", record)
                append_jsonl(ledger_path, record)
                completed[ident] = record
                atomic_json(output / "status.json", {"status": "running", "captured": len(completed),
                                                      "requested": len(manifest["scenes"]), "last_scene": ident})
        except BaseException as error:
            atomic_json(output / "status.json", {"status": "halted", "captured": len(completed),
                                                  "error": "{}: {}".format(type(error).__name__, error)})
            raise
        finally:
            try:
                shutdown = backend.park_and_check(timeout_s=float(options.get("park_timeout_s", 10)))
            except Exception as error:
                shutdown = {"park_verified": False, "error": str(error)}
            atomic_json(output / "shutdown.json", shutdown)
    if shutdown.get("park_verified") is not True:
        raise RuntimeError("Raw captures preserved but final Park is unverified")
    result = {"status": "complete", "captured": len(completed),
              "new_captures": len(completed) - len([row for row in previous if row.get("status") == "captured"])}
    atomic_json(output / "status.json", result)
    return result
