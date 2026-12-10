#!/usr/bin/env python3
"""Convert the public native-MRP export into relocatable Base5 training inputs.

Raw captures are read-only. Derived Q90 JPEG, normalized float32 XYZI, JSON
infos, and a source/output hash receipt are created in a new directory.
"""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

CLASSES = ('vehicle', 'pedestrian', 'obstacle')
ORIGINAL = ('vehicle', 'pedestrian', 'obstacle', 'animal')
VEHICLE_ALIASES = {'sedan', 'suv', 'truck', 'bus', 'mpv', 'wagon'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def within(root, value):
    relative = Path(value)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('Expected a safe capture-relative path')
    candidate = root / relative
    if candidate.is_symlink():
        raise ValueError('Sensor symlinks are not accepted')
    candidate.resolve(strict=True).relative_to(root)
    if not candidate.is_file():
        raise ValueError('Expected a sensor file')
    return candidate


def matrix(value, shape, label):
    if (not isinstance(value, list) or len(value) != shape[0] or
            any(not isinstance(row, list) or len(row) != shape[1] for row in value)):
        raise ValueError(label + ' has incorrect matrix shape')
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
           for row in value for v in row):
        raise ValueError(label + ' contains nonfinite/nonnumeric values')
    return [[float(v) for v in row] for row in value]


def calibration_contract(calibration):
    if calibration.get('lidar_coordinate_convention') != 'x_forward_y_left_z_up':
        raise ValueError('Explicit LiDAR axis convention is required; do not guess it')
    order = calibration.get('camera_order')
    cameras = calibration.get('cameras', {})
    if not isinstance(order, list) or len(order) != 4 or len(set(order)) != 4:
        raise ValueError('Specify four unique native camera keys in camera_order')
    result = {}
    for key in order:
        c = cameras[key]
        width, height = c.get('width'), c.get('height')
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError('Native camera width/height must be positive integers')
        intrinsic = matrix(c.get('cam2img'), (3, 3), key + '.cam2img')
        transform = matrix(c.get('lidar2cam'), (4, 4), key + '.lidar2cam')
        if intrinsic[0][0] <= 0 or intrinsic[1][1] <= 0 or intrinsic[2] != [0., 0., 1.]:
            raise ValueError('Expected a positive-focal-length pinhole intrinsic')
        if transform[3] != [0., 0., 0., 1.]:
            raise ValueError('Expected homogeneous rigid lidar2cam')
        r = [row[:3] for row in transform[:3]]
        for a in range(3):
            for b in range(3):
                dot = sum(r[k][a] * r[k][b] for k in range(3))
                if abs(dot - float(a == b)) > 1e-4:
                    raise ValueError('lidar2cam rotation must be orthonormal')
        det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
               - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
               + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
        if abs(det - 1) > 1e-4:
            raise ValueError('lidar2cam must be a proper rotation (no mirror)')
        result[key] = dict(width=width, height=height, cam2img=intrinsic, lidar2cam=transform)
    return result


def normalize_points(source, target, intensity_scale):
    count = 0
    divisor = 255. if intensity_scale == 'ros255' else 1.
    if intensity_scale not in ('unit', 'ros255'):
        raise ValueError('Explicit point_intensity_scale unit or ros255 required')
    if not source.stat().st_size or source.stat().st_size % 16:
        raise ValueError('Expected nonempty little-endian float32 XYZI')
    with source.open('rb') as inp, target.open('xb') as out:
        while True:
            block = inp.read(16 * 8192)
            if not block:
                break
            values = array('f')
            values.frombytes(block)
            if sys.byteorder != 'little':
                values.byteswap()
            if any(not math.isfinite(v) for v in values):
                raise ValueError('Nonfinite point input')
            for index in range(3, len(values), 4):
                if not 0 <= values[index] <= divisor:
                    raise ValueError('Intensity does not match the declared source scale')
                values[index] /= divisor
            count += len(values) // 4
            if sys.byteorder != 'little':
                values.byteswap()
            out.write(values.tobytes())
    return count


def convert(export_json, output, calibration_path=None):
    from PIL import Image
    export_json = Path(export_json).resolve(strict=True)
    export = json.loads(export_json.read_text())
    if export.get('schema_version') != 1 or export.get('simulator') != 'MRP':
        raise ValueError('Expected the public MRP dataset export schema version 1')
    root = (export_json.parent / export['data_root']).resolve(strict=True)
    frames_file = within(export_json.parent, export['frames_file'])
    if calibration_path is None:
        if not export.get('calibration'):
            raise ValueError('Supply same-sensor calibration; identity matrices are not a fallback')
        calibration_path = within(export_json.parent, export['calibration'])
    calibration_path = Path(calibration_path).resolve(strict=True)
    calibration = json.loads(calibration_path.read_text())
    cameras = calibration_contract(calibration)
    frames = [json.loads(line) for line in frames_file.read_text().splitlines() if line]
    if len(frames) != export['frames']:
        raise ValueError('Frame count differs from export receipt')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new derived dataset directory')
    # Source validation and split/group checks precede creation of derived data.
    sources, groups, identities = {}, {}, set()
    for frame in frames:
        if frame.get('box_origin') != 'geometric_center' or frame.get('coordinate_frame') != 'native_lidar':
            raise ValueError('Expected explicitly tagged native LiDAR geometric-center boxes')
        token = str(frame['scene_id'])
        if not token or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in token) or token in identities:
            raise ValueError('Unsafe/duplicate scene_id')
        identities.add(token)
        split = frame['split']
        if split not in ('train', 'val', 'test'):
            raise ValueError('Unknown split')
        group = frame['layout_group']
        if group in groups and groups[group] != split:
            raise ValueError('Layout group crosses dataset splits')
        groups[group] = split
        inventory = {row['path']: row for row in frame['files']}
        paths = [frame['lidar_path']] + [frame['cameras'][key] for key in cameras]
        for path in paths:
            source = within(root, path)
            receipt = inventory[path]
            if source.stat().st_size != receipt['bytes'] or sha(source) != receipt['sha256']:
                raise ValueError('Capture source hash/size changed')
            sources[path] = dict(bytes=receipt['bytes'], sha256=receipt['sha256'])
    output.mkdir(parents=True)
    splits = {name: [] for name in ('train', 'val', 'test')}
    outputs = {}
    for frame in frames:
        token = str(frame['scene_id'])
        folder = output / 'data' / token
        folder.mkdir(parents=True)
        points = folder / 'points.bin'
        scale = frame.get('point_intensity_scale', export.get('point_intensity_scale'))
        normalize_points(within(root, frame['lidar_path']), points, scale)
        images = {}
        for key, c in cameras.items():
            destination = folder / (key + '.jpg')
            with Image.open(within(root, frame['cameras'][key])) as image:
                if image.size != (c['width'], c['height']):
                    raise ValueError('Camera image and calibration resolution differ')
                image.convert('RGB').save(destination, format='JPEG', quality=90, subsampling=2)
            images[key] = dict(c, img_path=str(destination.relative_to(output)))
        instances = []
        for original in frame['annotations']:
            box = original['box_7d_lidar']
            if len(box) != 7 or not all(math.isfinite(float(v)) for v in box) or min(box[3:6]) <= 0:
                raise ValueError('Invalid geometric-center 7D box')
            native_semantic = original.get('original_semantic_class', original['class_name']).lower()
            semantic = native_semantic
            if semantic in VEHICLE_ALIASES:
                semantic = 'vehicle'
            if semantic not in ORIGINAL and original['class_name'].lower() in CLASSES:
                # An explicit exporter class-map defines the derived label;
                # retain the native term rather than silently discarding it.
                semantic = original['class_name'].lower()
            if semantic not in ORIGINAL:
                raise ValueError('Unknown original class; provide an explicit exporter class-map')
            train_class = 'pedestrian' if semantic == 'animal' else semantic
            instances.append(dict(
                bbox_3d=box, bbox_label_3d=CLASSES.index(train_class),
                original_bbox_label_3d=ORIGINAL.index(semantic),
                original_semantic_class=semantic, asset=original.get('asset') or '',
                native_original_semantic_class=native_semantic,
                native_raw_class=original.get('raw_class'),
                native_parent_uid=original['parent_uid'],
                native_component_ordinal=original['component_ordinal']))
        splits[frame['split']].append(dict(
            sample_idx=frame['sample_idx'], token=token, scene_id=token,
            lidar_points=dict(lidar_path=str(points.relative_to(output)), num_pts_feats=4),
            images=images, instances=instances))
        for file in folder.iterdir():
            outputs[str(file.relative_to(output))] = dict(bytes=file.stat().st_size, sha256=sha(file))
    infos = output / 'infos'
    infos.mkdir()
    for name, data in splits.items():
        payload = dict(metainfo=dict(classes=list(CLASSES), box_dim=7,
                        box_origin='geometric_center',
                        box_geometry_policy='native_rpy_fixed_yaw_enclosure_v1'),
                       data_list=data)
        (infos / (name + '.json')).write_text(json.dumps(payload, allow_nan=False) + '\n')
    receipt = dict(schema='morai_bevfusion_derived_v1',
                   source_export_sha256=sha(export_json),
                   calibration_sha256=sha(calibration_path),
                   splits={k: len(v) for k, v in splits.items()},
                   points='little-endian float32 XYZI; intensity normalized to [0,1] once',
                   cameras='native-resolution RGB JPEG Q90; raw files unchanged',
                   box_origin='geometric_center',
                   sources=sources, outputs=outputs,
                   qualification='Input/schema conversion, not a historical dataset or model-performance reproduction')
    (output / 'conversion.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', type=Path, required=True, help='dataset.json from morai-reliable dataset-export')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--calibration', type=Path)
    args = p.parse_args()
    result = convert(args.export, args.output, args.calibration)
    print(json.dumps(dict(event='derived_dataset_written', splits=result['splits'])))
