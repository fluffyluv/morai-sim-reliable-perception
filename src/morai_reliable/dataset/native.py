"""Strict MORAI native 15-column and 33-column box readers, using stdlib.

The field contracts were checked against local MRP 26.R1.H3 SaveSensorData
outputs. Native parent/component identity and full RPY are retained. These
readers do not reconstruct boxes from asynchronous Object_topic messages.
"""

from collections import defaultdict
import math
import itertools
from pathlib import Path
import struct
import zlib


DEFAULT_CLASSES = {
    "Vehicle": "Vehicle", "Sedan": "Vehicle", "SUV": "Vehicle",
    "Truck": "Vehicle", "Bus": "Vehicle", "MPV": "Vehicle",
    "Wagon": "Vehicle", "Pedestrian": "Pedestrian", "Obstacle": "Obstacle",
}


def _rows(path, columns):
    result = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != columns:
            raise ValueError("Malformed native {} record, line {}".format(columns, number))
        try:
            values = [float(value) for value in fields[1:-1]]
            uid = int(fields[-1])
        except ValueError as error:
            raise ValueError("Invalid native annotation number at line {}".format(number)) from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Nonfinite native geometry at line {}".format(number))
        result.append((fields[0], uid, values))
    return result


def rotation(rpy):
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                             math.sin(pitch), math.cos(yaw), math.sin(yaw))
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def corners_from_box(center, size, rpy):
    matrix = rotation(rpy)
    result = []
    for a in (-1, 1):
        for b in (-1, 1):
            for c in (-1, 1):
                local = (a * size[0] / 2, b * size[1] / 2, c * size[2] / 2)
                result.append([center[i] + sum(matrix[i][j] * local[j] for j in range(3))
                               for i in range(3)])
    return result


def upright_enclosure(corners, yaw):
    """Yaw-aligned 7D geometric-center enclosure; never multiply by asset scale."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    local = [(cosine * p[0] + sine * p[1], -sine * p[0] + cosine * p[1], p[2])
             for p in corners]
    lo = [min(point[i] for point in local) for i in range(3)]
    hi = [max(point[i] for point in local) for i in range(3)]
    midpoint = [(a + b) / 2 for a, b in zip(lo, hi)]
    center = [cosine * midpoint[0] - sine * midpoint[1],
              sine * midpoint[0] + cosine * midpoint[1], midpoint[2]]
    size = [b - a for a, b in zip(lo, hi)]
    if min(size) <= 0:
        raise ValueError("Degenerate native box")
    return center + size + [yaw]


def parse_native(annotation_path, class_map=None):
    annotation_path = Path(annotation_path)
    if not annotation_path.name.endswith("_Instance.txt"):
        raise ValueError("Expected a native *_Instance.txt file")
    class_map = dict(DEFAULT_CLASSES if class_map is None else class_map)
    companion = annotation_path.with_name(annotation_path.name[:-len("_Instance.txt")] + "_Instance_8Points.txt")
    corners = defaultdict(list)
    if companion.exists():
        for raw_class, uid, values in _rows(companion, 33):
            corners[(raw_class, uid)].append({"corners": [values[i:i + 3] for i in range(0, 24, 3)],
                                                "rpy": values[24:27]})
    ordinals = defaultdict(int)
    used_corners = defaultdict(set)
    result = []
    for raw_class, uid, values in _rows(annotation_path, 15):
        center, rpy, size = values[:3], values[3:6], values[6:9]
        if min(size) <= 0:
            raise ValueError("Native dimensions must be positive")
        if raw_class not in class_map:
            raise ValueError("Explicit class-map entry required for native class {}".format(raw_class))
        key = (raw_class, uid)
        ordinal = ordinals[key]
        ordinals[key] += 1
        native_corners = None
        native_corner_record_index = None
        if companion.exists():
            # Same-class components can share a parent UID. Do not assume the
            # companion writer emits those components in the same line order.
            candidates = []
            for candidate_index, candidate in enumerate(corners[key]):
                if candidate_index in used_corners[key]:
                    continue
                average = [sum(point[i] for point in candidate["corners"]) / 8 for i in range(3)]
                angle_error = max(abs((a - b + math.pi) % (2 * math.pi) - math.pi)
                                  for a, b in zip(rpy, candidate["rpy"]))
                if math.dist(center, average) <= 0.01 and angle_error <= 0.001:
                    candidates.append((candidate_index, candidate))
            if len(candidates) != 1:
                raise ValueError("8Points component geometry is missing or ambiguous")
            native_corner_record_index, native = candidates[0]
            used_corners[key].add(native_corner_record_index)
            native_corners = native["corners"]
            if max(abs((a - b + math.pi) % (2 * math.pi) - math.pi)
                   for a, b in zip(rpy, native["rpy"])) > 0.001:
                raise ValueError("Instance/8Points rotation mismatch")
            average = [sum(point[i] for point in native_corners) / 8 for i in range(3)]
            if math.dist(center, average) > 0.01:
                raise ValueError("Instance/8Points center mismatch")
            matrix = rotation(rpy)
            local = [[sum(matrix[j][i] * (point[j] - center[j]) for j in range(3))
                      for i in range(3)] for point in native_corners]
            half = [max(abs(point[i]) for point in local) for i in range(3)]
            signs = set()
            for point in local:
                if any(abs(abs(point[i]) - half[i]) > max(0.003, half[i] * 0.001) for i in range(3)):
                    raise ValueError("8Points does not form a rectangular full-RPY box")
                signs.add(tuple(value >= 0 for value in point))
            if min(half) <= 0 or len(signs) != 8:
                raise ValueError("8Points is degenerate or has repeated corners")
        source_corners = native_corners or corners_from_box(center, size, rpy)
        result.append({
            "raw_class": raw_class, "class_name": class_map[raw_class],
            "parent_uid": uid, "component_ordinal": ordinal,
            "component_id": "{}:{}:{}".format(uid, raw_class, ordinal),
            "center_lidar_m": center, "size_m": size, "rotation_rpy": rpy,
            "corners_lidar_m": source_corners,
            "corners_source": "native_8Points" if native_corners else "native_center_size_full_rpy",
            "box_7d_lidar": upright_enclosure(source_corners, rpy[2]),
            "box_origin": "geometric_center", "coordinate_frame": "native_lidar",
            "native_extra_values": values[9:],
            "native_corner_record_index": native_corner_record_index,
        })
    if companion.exists() and any(len(value) != len(used_corners[key]) for key, value in corners.items()):
        raise ValueError("Unmatched extra 8Points records")
    return result


def validate_xyzi(path):
    """Validate float32 XYZI, retaining zero returns in the untouched raw file."""
    path = Path(path)
    size = path.stat().st_size
    if not size or size % 16:
        raise ValueError("LiDAR file must contain nonempty float32 XYZI records")
    count = zero = 0
    minimum_intensity, maximum_intensity = float("inf"), float("-inf")
    with path.open("rb") as stream:
        while True:
            data = stream.read(16 * 8192)
            if not data:
                break
            for x, y, z, intensity in struct.iter_unpack("<ffff", data):
                if not all(math.isfinite(v) for v in (x, y, z, intensity)):
                    raise ValueError("Nonfinite float32 LiDAR record")
                zero += int(x == 0 and y == 0 and z == 0)
                minimum_intensity = min(minimum_intensity, intensity)
                maximum_intensity = max(maximum_intensity, intensity)
                count += 1
    return {"points": count, "zero_xyz_returns": zero,
            "intensity_min": minimum_intensity, "intensity_max": maximum_intensity,
            "dtype": "little_endian_float32_xyzi", "num_pts_feats": 4}


def validate_png(path, max_pixels=64_000_000, max_chunk_bytes=64 * 1024 * 1024):
    """Check PNG chunk integrity, dimensions and compressed pixel completeness.

    This does not certify visibility or label alignment. Pixel data is inflated
    in bounded chunks, rather than trusting an arbitrary compressed input size.
    """
    path = Path(path)
    if max_pixels <= 0 or max_chunk_bytes <= 0:
        raise ValueError("PNG resource limits must be positive")
    decoder = zlib.decompressobj()
    inflated = 0
    width = height = None
    idat = False
    ended = False
    filter_cursor = 0
    with path.open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Camera intensity file is not PNG")
        while True:
            header = stream.read(8)
            if not header:
                break
            if len(header) != 8:
                raise ValueError("Truncated PNG chunk header")
            length, kind = struct.unpack(">I4s", header)
            # A chunk cannot be larger than its containing native file.
            if length > path.stat().st_size or length > max_chunk_bytes:
                raise ValueError("PNG chunk length exceeds native file")
            data = stream.read(length)
            crc = stream.read(4)
            if len(data) != length or len(crc) != 4 or struct.unpack(">I", crc)[0] != zlib.crc32(kind + data) & 0xffffffff:
                raise ValueError("Truncated or CRC-invalid PNG chunk")
            if kind == b"IHDR":
                if width is not None or length != 13:
                    raise ValueError("Invalid PNG IHDR")
                width, height, depth, color, compression, filter_method, interlace = struct.unpack(">IIBBBBB", data)
                if not width or not height or depth not in (1, 2, 4, 8, 16) or color not in (0, 2, 3, 4, 6):
                    raise ValueError("Invalid PNG image dimensions/color fields")
                if width * height > max_pixels:
                    raise ValueError("PNG image exceeds the configured pixel resource limit")
                if depth not in {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}[color]:
                    raise ValueError("Invalid PNG bit depth for this color type")
                if compression != 0 or filter_method != 0 or interlace not in (0, 1):
                    raise ValueError("Unsupported PNG compression/filter/interlace")
                maximum_inflated = width * height * 8 + height * 16 + 4096
                channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
                if interlace == 0:
                    expected_inflated = height * (1 + (width * channels * depth + 7) // 8)
                    row_plans = [(height, 1 + (width * channels * depth + 7) // 8)]
                else:
                    passes = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
                              (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
                    expected_inflated = 0
                    row_plans = []
                    for x, y, dx, dy in passes:
                        pw = max(0, (width - x + dx - 1) // dx)
                        ph = max(0, (height - y + dy - 1) // dy)
                        if pw and ph:
                            row_bytes = 1 + (pw * channels * depth + 7) // 8
                            expected_inflated += ph * row_bytes
                            row_plans.append((ph, row_bytes))
                row_lengths = itertools.chain.from_iterable(itertools.repeat(size, rows) for rows, size in row_plans)
            elif kind == b"IDAT":
                if width is None:
                    raise ValueError("PNG IDAT precedes IHDR")
                idat = True
                pending = data
                while pending:
                    try:
                        pixels = decoder.decompress(pending, 1024 * 1024)
                    except zlib.error as error:
                        raise ValueError("Invalid compressed PNG image") from error
                    while filter_cursor < inflated + len(pixels):
                        if pixels[filter_cursor - inflated] > 4:
                            raise ValueError("Invalid PNG row filter")
                        try:
                            filter_cursor += next(row_lengths)
                        except StopIteration as error:
                            raise ValueError("PNG has extra pixel rows") from error
                    inflated += len(pixels)
                    if inflated > maximum_inflated:
                        raise ValueError("PNG pixels exceed declared dimensions")
                    pending = decoder.unconsumed_tail
            elif kind == b"IEND":
                if length != 0 or stream.read(1):
                    raise ValueError("PNG has malformed IEND/trailing data")
                ended = True
                break
    if not ended or not idat or not decoder.eof or decoder.unused_data or inflated != expected_inflated:
        raise ValueError("Incomplete compressed PNG image")
    return {"width": width, "height": height, "bit_depth": depth,
            "color_type": color, "format": "PNG"}
