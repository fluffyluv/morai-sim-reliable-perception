"""CPU-only closure and native-export bridge tests; no MORAI/CUDA dependency."""
import ast
from array import array
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BEVF = ROOT / 'integrations/bevfusion'


def module(name):
    spec = importlib.util.spec_from_file_location(name, BEVF / (name + '.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def calibration():
    camera = dict(width=1280, height=720,
                  cam2img=[[800, 0, 640], [0, 800, 360], [0, 0, 1]],
                  lidar2cam=[[0, -1, 0, 0], [0, 0, -1, 0],
                             [1, 0, 0, 0], [0, 0, 0, 1]])
    return dict(lidar_coordinate_convention='x_forward_y_left_z_up',
                camera_order=['CAMERA_1', 'CAMERA_2', 'CAMERA_3', 'CAMERA_4'],
                cameras={k: camera for k in ('CAMERA_1', 'CAMERA_2', 'CAMERA_3', 'CAMERA_4')})


class ReferenceTests(unittest.TestCase):
    def test_cli_help_needs_no_ml_environment(self):
        for script in ('run.py', 'prepare_dataset.py', 'export_camera.py', 'prepare_upstream.py'):
            result = subprocess.run([sys.executable, str(BEVF / script), '--help'],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_config_geometry_and_fresh_defaults(self):
        cfg = runpy.run_path(str(BEVF / 'configs/morai_reference.py'))
        self.assertEqual(cfg['classes'], ('vehicle', 'pedestrian', 'obstacle'))
        self.assertEqual(cfg['model']['pts_middle_encoder']['sparse_shape'], [1344, 4032, 41])
        self.assertEqual(cfg['model']['view_transform']['image_size'], [512, 1056])
        self.assertEqual(cfg['model']['view_transform']['dbound'], [1., 100., .25])
        self.assertFalse(cfg['model']['compile_camera'])
        self.assertIsNone(cfg['load_from'])
        self.assertFalse(cfg['resume'])
        self.assertNotIn('vel', cfg['model']['bbox_head']['common_heads'])
        self.assertEqual(cfg['model']['bbox_head']['bbox_coder']['code_size'], 8)

    def test_local_import_closure(self):
        source = BEVF / 'source'
        for path in source.rglob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.level:
                    folder = path.parent
                    for _ in range(node.level - 1):
                        folder = folder.parent
                    candidates = [folder / (node.module.replace('.', '/') + '.py')] if node.module else []
                    if node.module:
                        candidates.append(folder / node.module.replace('.', '/') / '__init__.py')
                    if candidates:
                        self.assertTrue(any(c.exists() for c in candidates), (path, node.module))
                elif node.module and node.module.startswith(('perception.', 'app.')):
                    target = source / node.module.replace('.', '/')
                    self.assertTrue(target.with_suffix('.py').exists() or (target / '__init__.py').exists(),
                                    (path, node.module))
        self.assertTrue((source / 'perception/detection3d/bevfusion/plugin/separated_bev_pool.cu').is_file())

    def test_arch_patch_exact_hash(self):
        lock = json.loads((BEVF / 'source-lock.json').read_text())['mmdetection3d']
        checkout = BEVF / 'upstream/projects/BEVFusion/setup.py'
        if checkout.exists():
            self.assertEqual(hashlib.sha256(checkout.read_bytes()).hexdigest(), lock['public_setup_sha256'])
        helper = module('prepare_upstream')
        original = 'line\n' + ''.join("    '-gencode=arch=compute_%s,code=sm_%s',\n" % (x, x)
                                     for x in ('70', '75', '80', '86')) + 'end\n'
        self.assertEqual(helper.patch_setup(original), 'line\nend\n')
        with self.assertRaises(ValueError):
            helper.patch_setup('unrecognized source')

    def test_calibration_rejects_fake_or_reflected_axes(self):
        helper = module('prepare_dataset')
        self.assertEqual(len(helper.calibration_contract(calibration())), 4)
        missing = calibration()
        del missing['lidar_coordinate_convention']
        with self.assertRaises(ValueError):
            helper.calibration_contract(missing)
        mirrored = calibration()
        mirrored['cameras']['CAMERA_1']['lidar2cam'][0][1] = 1
        with self.assertRaises(ValueError):
            helper.calibration_contract(mirrored)

    def test_xyzi_normalization_exactly_once(self):
        helper = module('prepare_dataset')
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            raw = temp / 'raw.bin'
            raw.write_bytes(struct.pack('<ffffffff', 1, 2, 3, 255, 0, 0, 0, 0))
            helper.normalize_points(raw, temp / 'unit.bin', 'ros255')
            result = struct.unpack('<ffffffff', (temp / 'unit.bin').read_bytes())
            self.assertEqual(result, (1., 2., 3., 1., 0., 0., 0., 0.))
            with self.assertRaises(ValueError):
                helper.normalize_points(raw, temp / 'wrong.bin', 'unit')

    def test_export_to_infos_preserves_native_and_group_split(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow is the documented conversion dependency')
        helper = module('prepare_dataset')
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            capture, export = temp / 'capture', temp / 'export'
            capture.mkdir(); export.mkdir()
            frames = []
            for n, split in enumerate(('train', 'val')):
                folder = capture / ('scene_%s' % n)
                folder.mkdir()
                lidar = folder / 'points.bin'
                rng = random.Random(20261211 + n)
                lidar.write_bytes(b''.join(struct.pack('<ffff', rng.uniform(-29, 29),
                    rng.uniform(-20, 20), rng.uniform(-2, 1), 255)
                    for _ in range(8192)))
                cameras = {}
                for key in calibration()['camera_order']:
                    image = folder / (key + '.png')
                    Image.new('RGB', (1280, 720), (100, 110, 120)).save(image)
                    cameras[key] = str(image.relative_to(capture))
                files = [dict(path=str(p.relative_to(capture)), bytes=p.stat().st_size,
                              sha256=helper.sha(p)) for p in folder.iterdir()]
                frames.append(dict(scene_id='scene_%s' % n, sample_idx=n, split=split,
                    layout_group='layout_%s' % n, box_origin='geometric_center',
                    coordinate_frame='native_lidar', lidar_path=str(lidar.relative_to(capture)),
                    cameras=cameras, files=files, point_intensity_scale='ros255',
                    annotations=[dict(box_7d_lidar=[12, 1, .8, 1, .5, 1.6, .1],
                        original_semantic_class='animal', class_name='Pedestrian',
                        parent_uid=42, component_ordinal=0, asset='synthetic_test_only')]))
            (export / 'frames.jsonl').write_text(''.join(json.dumps(f) + '\n' for f in frames))
            (export / 'calibration.json').write_text(json.dumps(calibration()))
            (export / 'dataset.json').write_text(json.dumps(dict(
                schema_version=1, simulator='MRP', frames=2, data_root='../capture',
                frames_file='frames.jsonl', calibration='calibration.json',
                point_intensity_scale='ros255')))
            source_hash = helper.sha(capture / 'scene_0/points.bin')
            receipt = helper.convert(export / 'dataset.json', temp / 'derived')
            self.assertEqual(receipt['splits'], dict(train=1, val=1, test=0))
            info = json.loads((temp / 'derived/infos/train.json').read_text())['data_list'][0]
            self.assertEqual(info['instances'][0]['bbox_label_3d'], 1)
            self.assertEqual(info['instances'][0]['original_bbox_label_3d'], 3)
            self.assertEqual(info['instances'][0]['bbox_3d'][2], .8)
            self.assertEqual(source_hash, helper.sha(capture / 'scene_0/points.bin'))
            self.assertEqual(struct.unpack('<ffff', (temp / 'derived/data/scene_0/points.bin').read_bytes()[:16])[3], 1.)
            with self.assertRaises(FileExistsError):
                helper.convert(export / 'dataset.json', temp / 'derived')
            frames[1]['layout_group'] = frames[0]['layout_group']
            (export / 'frames.jsonl').write_text(''.join(json.dumps(f) + '\n' for f in frames))
            with self.assertRaises(ValueError):
                helper.convert(export / 'dataset.json', temp / 'leaked')


if __name__ == '__main__':
    unittest.main()
