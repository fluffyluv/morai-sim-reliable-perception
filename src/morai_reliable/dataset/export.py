"""Export verified native snapshots to a transparent JSONL training boundary.

This is not an invented nuScenes calibration. A downstream model adapter must
read an explicit same-sensor calibration and choose its own visibility policy.
"""

import json
from pathlib import Path

from .common import atomic_json, canonical_mrp, read_json, read_jsonl, safe_relative, sha256
from .native import parse_native


def export_frames(capture_root, output_dir, calibration_path=None,
                  point_intensity_scale=None, class_map=None):
    """Write frames.jsonl; keep raw native RGB/GT/points in capture_root.

    output_dir must be new. The intensity interpretation is explicit because
    streaming ROS points and native SaveSensorData must not be silently mixed.
    The data root is recorded as a relative path, allowing a containing folder
    to be moved intact. No camera calibration is guessed from image dimensions.
    """
    if point_intensity_scale not in ("unit", "ros255"):
        raise ValueError("Explicit point_intensity_scale='unit' or 'ros255' required")
    capture_root = Path(capture_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Use a new export directory")
    campaign = read_json(capture_root / "campaign.json")
    canonical_mrp(campaign.get("simulator"))
    scenes = {scene["scene_id"]: scene for scene in campaign["scenes"]}
    records = read_jsonl(capture_root / "ledger.jsonl")
    if not records or any(record.get("status") != "captured" for record in records):
        raise ValueError("Export requires successful structural/native capture records")
    seen = set()
    frames = []
    for record in records:
        ident = record["scene_id"]
        if ident in seen:
            raise ValueError("Duplicate scene IDs in capture ledger")
        seen.add(ident)
        source = scenes[ident]
        files = record["files"]
        for receipt in files:
            path = safe_relative(capture_root, receipt["path"])
            if path.stat().st_size != receipt["bytes"] or sha256(path) != receipt["sha256"]:
                raise ValueError("Raw capture changed; export stopped")
        lidar_paths = [r["path"] for r in files if "/LIDAR_" in r["path"] and r["path"].endswith("_Intensity.bin")]
        annotation_paths = [r["path"] for r in files if "/LIDAR_" in r["path"] and r["path"].endswith("_Instance.txt")]
        if len(lidar_paths) != 1 or len(annotation_paths) != 1:
            raise ValueError("Expected exactly one native LiDAR and label source")
        intensity = record.get("audit", {}).get("lidar", {})
        declared_maximum = 1.0 if point_intensity_scale == "unit" else 255.0
        if (intensity.get("intensity_min", 0.0) < 0.0 or
                intensity.get("intensity_max", declared_maximum) > declared_maximum):
            raise ValueError("Declared point intensity scale disagrees with the native capture audit")
        cameras = {}
        for receipt in files:
            path = Path(receipt["path"])
            if path.parent.name.startswith("CAMERA_") and path.name.endswith("_Intensity.png"):
                cameras[path.parent.name] = receipt["path"]
        if not cameras:
            raise ValueError("No native camera intensity/RGB files in capture")
        annotations = parse_native(capture_root / annotation_paths[0], class_map)
        for box in annotations:
            actor = source.get("actor_metadata", {}).get(str(box["parent_uid"]), {})
            box["asset"] = actor.get("asset")
            # A composite asset can contain vehicle and pedestrian components.
            # Only explicit per-class overrides may replace native semantics.
            semantics = actor.get("component_semantics", {})
            box["original_semantic_class"] = semantics.get(box["raw_class"], box["class_name"].lower())
            if actor.get("original_semantic_class") == "animal":
                box["original_semantic_class"] = "animal"
        frames.append({
            "scene_id": ident, "sample_idx": len(frames), "split": record["split"],
            "layout_group": record["layout_group"], "capture_id": record["capture_id"],
            "expected_environment": campaign.get("expected_environment"),
            "lidar_path": lidar_paths[0], "annotation_path": annotation_paths[0],
            "cameras": cameras, "files": files, "annotations": annotations,
            "point_intensity_scale": point_intensity_scale, "num_pts_feats": 4,
            "box_origin": "geometric_center", "coordinate_frame": "native_lidar",
            "qa": record["audit"],
        })
    # Validate all source records before creating any export.
    output.mkdir(parents=True)
    if calibration_path is not None:
        calibration_path = Path(calibration_path).expanduser().resolve()
        calibration = read_json(calibration_path)
        atomic_json(output / "calibration.json", calibration)
    else:
        calibration = None
    import os
    dataset = {
        "schema_version": 1, "simulator": "MRP", "frames": len(frames),
        "data_root": os.path.relpath(str(capture_root), str(output)),
        "frames_file": "frames.jsonl", "calibration": "calibration.json" if calibration is not None else None,
        "point_intensity_scale": point_intensity_scale,
        "class_names": sorted({box["class_name"] for frame in frames for box in frame["annotations"]}),
        "native_policy": "Raw native files are immutable. Full-RPY components retained; derived 7D is a yaw-aligned enclosure.",
        "qualification": "Structural/native-label QA only. Independently review asset presence, camera visibility, ground contact, collisions and layout splits before training.",
    }
    atomic_json(output / "dataset.json", dataset)
    with (output / "frames.jsonl").open("x", encoding="utf-8") as stream:
        for frame in frames:
            stream.write(json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n")
    return output / "dataset.json"
