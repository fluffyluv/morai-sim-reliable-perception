#!/usr/bin/env python3
"""Render real derived RGB/LiDAR inputs with predicted and optional upright-GT boxes.

Pillow/NumPy only. This is a qualitative view, not an accuracy, timing, point
visibility or occlusion test. No detector output or camera image is synthesized.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PRED_COLOR = '#228be6'
GT_COLOR = '#f59f00'
POINT_COLOR = '#9aa4af'
CLASSES = ('vehicle', 'pedestrian', 'obstacle')
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8)
         if (a ^ b) in (1, 2, 4)]


def font(size):
    for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def safe_file(root, value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Expected a dataset-relative file path')
    candidate = root / path
    candidate.resolve(strict=True).relative_to(root)
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError('Expected a regular input file')
    return candidate


def corners(box):
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (7,) or not np.isfinite(box).all() or np.min(box[3:6]) <= 0:
        raise ValueError('Expected finite geometric-center 7D boxes with positive sizes')
    signs = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    local = signs * box[3:6] / 2
    cosine, sine = math.cos(box[6]), math.sin(box[6])
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    return local @ rotation.T + box[:3]


def project_box(box, camera, near_m=.1):
    """Skip boxes crossing the optical near plane; never clamp negative depth."""
    xyz = corners(box)
    matrix = np.asarray(camera['lidar2cam'], dtype=np.float64)
    intrinsic = np.asarray(camera['cam2img'], dtype=np.float64)
    if (matrix.shape != (4, 4) or intrinsic.shape != (3, 3) or
            not np.isfinite(matrix).all() or not np.isfinite(intrinsic).all()):
        raise ValueError('Camera calibration shapes must be 4x4 and 3x3')
    optical = np.c_[xyz, np.ones(8)] @ matrix.T
    if not np.isfinite(optical).all() or np.any(optical[:, 2] <= near_m):
        return None
    pixels = optical[:, :3] @ intrinsic.T
    pixels = pixels[:, :2] / pixels[:, 2:3]
    return pixels if np.isfinite(pixels).all() else None


def _prediction_rows(detections):
    boxes, labels, scores = detections.get('boxes', []), detections.get('labels', []), detections.get('scores', [])
    if detections.get('frame') != 'lidar' or detections.get('box_origin') != 'geometric_center':
        raise ValueError('Expected explicitly tagged geometric-center LiDAR predictions')
    if not (len(boxes) == len(labels) == len(scores)):
        raise ValueError('Prediction arrays have different lengths')
    result = []
    for box, label, score in zip(boxes, labels, scores):
        corners(box)
        if (type(label) is not int or label not in range(3) or
                type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError('Prediction class/score outside reference contract')
        result.append((box, '{} {:.2f}'.format(CLASSES[label], score)))
    return result


def load_frame(data_root, detections_path, split='val', frame_index=0):
    root = Path(data_root).resolve(strict=True)
    infos = json.loads((root / 'infos' / (split + '.json')).read_text())['data_list']
    if frame_index < 0 or frame_index >= len(infos):
        raise ValueError('frame-index lies outside the selected infos')
    frame = infos[frame_index]
    token = str(frame['sample_idx'])
    found = []
    with Path(detections_path).open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if str(row.get('sample_idx')) == token:
                    found.append(row)
    if len(found) != 1:
        raise ValueError('Expected exactly one prediction record matching sample_idx=' + token)
    return root, frame, _prediction_rows(found[0])


def camera_tile(root, key, camera, predictions, gt, show_gt, tile_size=(480, 360)):
    with Image.open(safe_file(root, camera['img_path'])) as source:
        image = source.convert('RGB')
    if image.size != (camera['width'], camera['height']):
        raise ValueError('Input image size differs from calibrated native dimensions')
    draw = ImageDraw.Draw(image)
    # GT is not inferred to be visible: all geometry is wireframe-only.
    layers = [(gt, GT_COLOR)] if show_gt else []
    layers.append((predictions, PRED_COLOR))
    for rows, color in layers:
        for box, label in rows:
            pixels = project_box(box, camera)
            if pixels is None:
                continue
            for a, b in EDGES:
                draw.line([tuple(pixels[a]), tuple(pixels[b])], fill=color, width=2)
            x, y = pixels.min(axis=0)
            if 0 <= x < image.width and 0 <= y < image.height:
                draw.text((int(x), max(0, int(y) - 20)), label, fill=color, font=font(16))
    tile = Image.new('RGB', tile_size, '#161c24')
    resampling = getattr(Image, 'Resampling', Image)
    image.thumbnail((tile_size[0], tile_size[1] - 28), resampling.LANCZOS)
    left, top = (tile.width - image.width) // 2, 28 + (tile.height - 28 - image.height) // 2
    tile.paste(image, (left, top))
    ImageDraw.Draw(tile).text((10, 6), key + ' | projected 3D boxes', fill='white', font=font(15))
    return tile


def bev_tile(root, frame, predictions, gt, show_gt, bounds, size=(768, 720)):
    xmin, xmax, ymin, ymax = map(float, bounds)
    if not all(math.isfinite(v) for v in bounds) or xmin >= xmax or ymin >= ymax:
        raise ValueError('BEV ranges must be finite ordered bounds')
    image = Image.new('RGB', size, '#111820')
    draw = ImageDraw.Draw(image)
    margin = 44
    scale = min((size[0] - 2 * margin) / (ymax - ymin),
                (size[1] - 2 * margin) / (xmax - xmin))
    w, h = (ymax - ymin) * scale, (xmax - xmin) * scale
    left, top = (size[0] - w) / 2, (size[1] - h) / 2

    def pixel(x, y):
        # Forward is up; LiDAR +Y (left) is the left side of the display.
        return (left + (ymax - y) * scale, top + (xmax - x) * scale)

    draw.rectangle((left, top, left + w, top + h), outline='#657180')
    for x in np.arange(math.ceil(xmin / 10) * 10, xmax + .001, 10):
        draw.line((pixel(x, ymin), pixel(x, ymax)), fill='#26313f')
        draw.text((left + w + 5, pixel(x, ymin)[1] - 7), str(int(x)), fill='#aab2bc', font=font(12))
    for y in np.arange(math.ceil(ymin / 10) * 10, ymax + .001, 10):
        draw.line((pixel(xmin, y), pixel(xmax, y)), fill='#26313f')
    cloud_path = safe_file(root, frame['lidar_points']['lidar_path'])
    if cloud_path.stat().st_size % 16:
        raise ValueError('Expected float32 XYZI input')
    points = np.fromfile(str(cloud_path), dtype='<f4').reshape(-1, 4)
    keep = np.isfinite(points).all(axis=1) & np.any(points[:, :3] != 0, axis=1)
    keep &= ((points[:, 0] >= xmin) & (points[:, 0] <= xmax) &
             (points[:, 1] >= ymin) & (points[:, 1] <= ymax))
    for x, y in points[keep, :2]:
        draw.point(pixel(float(x), float(y)), fill=POINT_COLOR)
    layers = [(gt, GT_COLOR)] if show_gt else []
    layers.append((predictions, PRED_COLOR))
    for rows, color in layers:
        for box, label in rows:
            if not (xmin <= box[0] <= xmax and ymin <= box[1] <= ymax):
                continue
            xyz = corners(box)[[0, 2, 6, 4], :2]
            polygon = [pixel(float(x), float(y)) for x, y in xyz]
            draw.line(polygon + polygon[:1], fill=color, width=2)
            front = (box[0] + math.cos(box[6]) * box[3] / 2,
                     box[1] + math.sin(box[6]) * box[3] / 2)
            draw.line((pixel(box[0], box[1]), pixel(*front)), fill=color, width=2)
            draw.text((polygon[0][0] + 4, polygon[0][1]), label, fill=color, font=font(13))
    if xmin <= 0 <= xmax and ymin <= 0 <= ymax:
        ex, ey = pixel(0, 0)
        draw.polygon([(ex, ey - 9), (ex - 6, ey + 7), (ex + 6, ey + 7)], fill='#51cf66')
    draw.text((14, 10), 'BEV | LiDAR X forward/up, Y left | metres', fill='white', font=font(16))
    draw.text((14, size[1] - 26), 'X [{:g}, {:g}], Y [{:g}, {:g}]'.format(*bounds),
              fill='#c7ced6', font=font(14))
    return image


def render(data_root, detections, output, split='val', frame_index=0, show_gt=False,
           bev_range=(-100., 100., -30., 30.)):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new output image; an earlier view is not overwritten')
    root, frame, predictions = load_frame(data_root, detections, split, frame_index)
    if len(frame['images']) != 4:
        raise ValueError('The reference view requires exactly four camera inputs')
    gt = [(row['bbox_3d'], 'GT ' + CLASSES[row['bbox_label_3d']]) for row in frame['instances']]
    canvas = Image.new('RGB', (1728, 832), '#0b1017')
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 13), 'Captured RGB + LiDAR and model outputs | sample ' + str(frame['sample_idx']),
              fill='white', font=font(22))
    for index, (key, camera) in enumerate(frame['images'].items()):
        tile = camera_tile(root, key, camera, predictions, gt, show_gt)
        canvas.paste(tile, ((index % 2) * 480, 52 + (index // 2) * 360))
    canvas.paste(bev_tile(root, frame, predictions, gt, show_gt, bev_range), (960, 52))
    # Solid swatches remain visible when GT/prediction geometry coincides and
    # when a minimal environment falls back to Pillow's bundled bitmap font.
    legend = [('Predictions', PRED_COLOR)]
    if show_gt:
        legend.append(('Derived upright GT', GT_COLOR))
    legend.extend([('LiDAR', POINT_COLOR), ('Ego', '#51cf66')])
    x = 16
    legend_font = font(16)
    for label, color in legend:
        draw.rectangle((x, 787, x + 12, 799), fill=color)
        draw.text((x + 19, 785), label, fill='#d4dbe4', font=legend_font)
        bounds = draw.textbbox((0, 0), label, font=legend_font)
        x += 42 + bounds[2] - bounds[0]
    draw.text((16, 809), 'Qualitative only. No occlusion test. Camera boxes require every corner in front of the near plane.',
              fill='#aab4c1', font=font(14))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        canvas.save(stream, format='PNG')
    return dict(output=str(output), sample_idx=str(frame['sample_idx']),
                predictions=len(predictions), gt_boxes=len(gt) if show_gt else 0,
                size=list(canvas.size), qualitative_only=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--detections', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--frame-index', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--show-gt', action='store_true')
    parser.add_argument('--bev-range', type=float, nargs=4, default=(-100., 100., -30., 30.),
                        metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'))
    args = parser.parse_args()
    print(json.dumps(render(args.data_root, args.detections, args.output, args.split,
                            args.frame_index, args.show_gt, args.bev_range)))
