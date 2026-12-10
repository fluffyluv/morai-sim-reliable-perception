"""Qualitative renderer geometry/IO tests, using only synthetic camera inputs."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    from PIL import Image, ImageFont
except ImportError:
    np = Image = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(np is None or Image is None, 'Optional export NumPy/Pillow dependencies required')
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            'bev_render', ROOT / 'integrations/bevfusion/render.py')
        cls.renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.renderer)

    def camera(self):
        return dict(width=320, height=240, img_path='camera.png',
                    cam2img=[[160, 0, 160], [0, 160, 120], [0, 0, 1]],
                    lidar2cam=[[0, -1, 0, 0], [0, 0, -1, 0],
                               [1, 0, 0, 0], [0, 0, 0, 1]])

    def fixture(self, root):
        (root / 'infos').mkdir()
        Image.new('RGB', (320, 240), '#728394').save(root / 'camera.png')
        (root / 'points.bin').write_bytes(struct.pack('<ffffffff', 10, 1, 0, 1, 11, -1, 0, .5))
        box = [10, 0, 0, 4, 2, 2, 0]
        frame = dict(sample_idx=23, images={f'CAMERA_{i}': self.camera() for i in range(1, 5)},
                     lidar_points=dict(lidar_path='points.bin'),
                     instances=[dict(bbox_3d=box, bbox_label_3d=0)])
        (root / 'infos/val.json').write_text(json.dumps(dict(data_list=[frame])))
        prediction = dict(sample_idx='23', frame='lidar', box_origin='geometric_center',
                          boxes=[box], labels=[0], scores=[.9])
        path = root / 'detections.jsonl'
        path.write_text(json.dumps(prediction) + '\n')
        return path, prediction

    def test_project_known_lidar_box_and_near_plane(self):
        renderer = self.renderer
        box = [10, 0, 0, 2, 2, 2, 0]
        pixels = renderer.project_box(box, self.camera())
        self.assertEqual(pixels.shape, (8, 2))
        self.assertAlmostEqual(float(pixels[:, 0].min()), 160 - 160 / 9)
        self.assertAlmostEqual(float(pixels[:, 1].max()), 120 + 160 / 9)
        self.assertIsNone(renderer.project_box([0, 0, 0, 2, 2, 2, 0], self.camera()))
        self.assertIsNone(renderer.project_box([-10, 0, 0, 2, 2, 2, 0], self.camera()))
        with self.assertRaises(ValueError):
            renderer.corners([10, 0, 0, -2, 2, 2, 0])

    def test_four_views_bev_legend_gt_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            detections, _ = self.fixture(root)
            output = root / 'view.png'
            result = self.renderer.render(root, detections, output, show_gt=True,
                                          bev_range=(-5, 30, -10, 10))
            self.assertEqual((result['predictions'], result['gt_boxes']), (1, 1))
            self.assertTrue(result['qualitative_only'])
            with Image.open(output) as view:
                self.assertEqual(view.size, (1728, 832))
                colors = set(view.getdata())
                self.assertIn((34, 139, 230), colors)
                self.assertIn((245, 159, 0), colors)
            with self.assertRaises(FileExistsError):
                self.renderer.render(root, detections, output)

    def test_matching_prediction_and_origin_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            detections, row = self.fixture(root)
            row['box_origin'] = 'bottom_center'
            detections.write_text(json.dumps(row) + '\n')
            with self.assertRaises(ValueError):
                self.renderer.load_frame(root, detections)
            row['box_origin'] = 'geometric_center'
            detections.write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaises(ValueError):
                self.renderer.load_frame(root, detections)
            row['sample_idx'] = 'missing'
            detections.write_text(json.dumps(row) + '\n')
            with self.assertRaises(ValueError):
                self.renderer.load_frame(root, detections)

    def test_legend_colors_do_not_require_system_fonts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            detections, _ = self.fixture(root)
            output = root / 'no-system-fonts.png'
            with patch.object(self.renderer, 'font', return_value=ImageFont.load_default()):
                self.renderer.render(root, detections, output, show_gt=True)
            with Image.open(output) as view:
                self.assertEqual(view.getpixel((17, 788)), (34, 139, 230))
                self.assertIn((245, 159, 0), set(view.crop((0, 785, 1000, 803)).getdata()))

    def test_dataset_relative_file_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with self.assertRaises(ValueError):
                self.renderer.safe_file(root, '../outside.png')
            with self.assertRaises(ValueError):
                self.renderer.safe_file(root, '/tmp/outside.png')


if __name__ == '__main__':
    unittest.main()
