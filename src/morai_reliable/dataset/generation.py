"""Generate deterministic MRP scenarios from the reader's own saved templates.

MORAI scenario schemas and asset IDs are build-dependent. This module deliberately
edits existing JSON pointers rather than inventing vendor assets or map geometry.
"""

import copy
import json
import math
from pathlib import Path
import random
import re

from .common import atomic_json, canonical_mrp, read_json, sha256
from ..simulator.network import interface_config


def _tokens(pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("Use a non-root RFC 6901 JSON pointer")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def set_existing(document, pointer, value):
    """Only replace an existing field, preserving string-encoded numeric fields."""
    tokens = _tokens(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = parent[int(token)] if isinstance(parent, list) else parent[token]
    key = int(tokens[-1]) if isinstance(parent, list) else tokens[-1]
    old = parent[key]  # no implicit schema creation
    if isinstance(old, str) and isinstance(value, (int, float)):
        value = str(value)
    parent[key] = value


def _sample(rule, rng):
    if "choices" in rule:
        if not rule["choices"]:
            raise ValueError("Randomization choices cannot be empty")
        return copy.deepcopy(rng.choice(rule["choices"]))
    bounds = rule.get("uniform")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("Each rule requires choices or uniform: [low, high]")
    low, high = map(float, bounds)
    if not math.isfinite(low + high) or low > high:
        raise ValueError("Finite, ordered randomization bounds required")
    result = rng.uniform(low, high)
    return round(result, int(rule.get("decimals", 6)))


def ego_only_network(document):
    """Keep the full Ego layout but omit Simulator rows from a scene sidecar.

    Unlike the standalone Network profile loaded by the operator, the scenario
    sidecar applies only to Ego. No Ego interface, order, or metadata is removed.
    """
    entries = document.get("egoNetworkData")
    if not isinstance(entries, list):
        raise ValueError("Save a ROS Ego Network profile from the same MRP build")
    ego = [copy.deepcopy(row) for row in entries
           if row.get("UNIQUEID", row.get("uniqueId")) == 0]
    if len(ego) != 1:
        raise ValueError("Exactly one Ego UNIQUEID=0 network entry is required")
    topics = set()
    for interface in ego[0].get("listEgoNetworkInfo", []):
        config = interface_config(interface)
        ros = config.get("rosConfig", {})
        if (interface.get("netType", 3) == 3 and config.get("commType", 3) == 3
                and ros.get("RosMessageOnOff", True)):
            topics.add(ros.get("Topic"))
    required = {"/ScenarioLoad", "/SaveSensorData", "/Ego_topic", "/Object_topic", "/ctrl_cmd"}
    missing = required - topics
    if missing:
        raise ValueError("Network template misses enabled ROS topics: {}".format(sorted(missing)))
    result = copy.deepcopy(document)
    result["egoNetworkData"] = ego
    return result


def expected_parent_uids(document):
    result = []
    for key in ("vehicleList", "npcVehicleList", "pedestrianList", "objectList"):
        for row in document.get(key, []):
            uid = row.get("UNIQUEID", row.get("uniqueId"))
            if uid is not None:
                result.append(int(uid))
    return sorted(set(result))


def generate_campaign(config_path, output_dir):
    """Write a new immutable campaign; this function never contacts MORAI.

    Returns the manifest path. Paths in the config are relative to the config.
    Each template has an explicit train/val/test split so variants of the same
    layout do not silently leak across random per-frame splits.
    """
    config_path = Path(config_path).expanduser().resolve()
    config = read_json(config_path)
    canonical_mrp(config.get("simulator"))
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Use a new campaign directory; existing campaigns are immutable")
    prefix = config.get("prefix", "mrp_dataset")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", prefix):
        raise ValueError("prefix must be a short ASCII scenario basename")
    network_path = (config_path.parent / config["network_template"]).resolve()
    network = ego_only_network(read_json(network_path))
    templates = config.get("templates", [])
    if not templates:
        raise ValueError("Provide at least one user-saved MRP template")
    count = int(config.get("scenes_per_template", 1))
    if count < 1:
        raise ValueError("scenes_per_template must be positive")
    rules = config.get("randomization", [])
    seed = int(config.get("seed", 0))
    rng = random.Random(seed)
    pending = []
    ids = set()
    split_by_layout = {}
    split_by_source = {}
    for template_index, template in enumerate(templates):
        if template.get("split") not in ("train", "val", "test"):
            raise ValueError("Every source layout needs an explicit train/val/test split")
        template_path = (config_path.parent / template["path"]).resolve()
        original = read_json(template_path)
        if "egoVehicle" not in original or "mapInfo" not in original:
            raise ValueError("Use an MRP-saved scenario with egoVehicle and mapInfo")
        initial = original["egoVehicle"].get("initPosition", {})
        if initial.get("gear") != 1:
            raise ValueError("Save the source template with stationary Ego in P (gear=1)")
        saved_speed = initial.get("vehicleSaveData", {}).get("velocity", 0)
        if not math.isfinite(float(saved_speed)) or abs(float(saved_speed)) > 0.01:
            raise ValueError("Static snapshot source Ego velocity is not zero")
        source_sha = sha256(template_path)
        layout_id = template.get("id", template_path.stem)
        for key, registry in ((source_sha, split_by_source), (layout_id, split_by_layout)):
            if key in registry and registry[key] != template["split"]:
                raise ValueError("The same source/layout group cannot span training and validation splits")
            registry[key] = template["split"]
        expected_map = config.get("map_name")
        actual_map = original["mapInfo"].get("mapName")
        if expected_map and actual_map != expected_map:
            raise ValueError("Template map differs from the configured MRP map")
        for index in range(count):
            name = "{}_{:03d}_{:05d}".format(prefix, template_index, index)
            if name in ids:
                raise ValueError("Duplicate generated scenario name")
            ids.add(name)
            scenario = copy.deepcopy(original)
            sampled = []
            for rule in rules + template.get("randomization", []):
                value = _sample(rule, rng)
                paths = rule.get("paths", [rule.get("path")])
                for pointer in paths:
                    try:
                        set_existing(scenario, pointer, value)
                    except (KeyError, IndexError, TypeError) as error:
                        raise ValueError("Saved MRP template has no randomization field {}; use its actual schema".format(pointer)) from error
                sampled.append({"paths": paths, "value": value})
            initial_generated = scenario["egoVehicle"]["initPosition"]
            if initial_generated.get("gear") != 1 or abs(float(initial_generated.get("vehicleSaveData", {}).get("velocity", 0))) > 0.01:
                raise ValueError("Randomization may not turn a static Ego template into a moving one")
            # Raw template gear/velocity is deliberately not silently patched.
            # The reader saves a stationary Ego/P template and the live backend
            # verifies Park and speed before any sensor request.
            pending.append((name, scenario, template, template_path, sampled))
    output.mkdir(parents=True)
    records = []
    for name, scenario, template, template_path, sampled in pending:
        scenario_path = output / "scenarios" / (name + ".json")
        network_target = output / "scenarios" / "EgoNetwork" / (name + "_MN.json")
        atomic_json(scenario_path, scenario)
        atomic_json(network_target, network)
        records.append({
            "scene_id": name, "scenario": str(scenario_path.relative_to(output)),
            "scenario_sha256": sha256(scenario_path),
            "network_sidecar": str(network_target.relative_to(output)),
            "network_sha256": sha256(network_target), "split": template["split"],
            "source_template_sha256": sha256(template_path),
            "layout_group": template.get("id", template_path.stem),
            "sampled": sampled, "expected_parent_uids": expected_parent_uids(scenario),
            "actor_metadata": template.get("actor_metadata", {}),
            "allow_empty_annotations": bool(template.get("allow_empty_annotations", False)),
            "expected_ego": scenario["egoVehicle"]["initPosition"]["pos"],
        })
    manifest = {
        "schema_version": 1, "simulator": "MRP", "seed": seed,
        "map_name": config.get("map_name"), "config_sha256": sha256(config_path),
        "source_network_sha256": sha256(network_path),
        "capture": config.get("capture", {}), "scenes": records,
        "expected_environment": config.get("environment"),
        "environment_policy": "Operator-set/verified in MRP UI; metadata does not change simulator weather or time.",
        "generation_note": "Templates/asset eligibility/ground placement require same-build live review; generation is not capture or scene qualification.",
    }
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"
