#!/usr/bin/env python3
"""Train, evaluate, or export offline detections using the locked reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'source'), os.environ.get('MMD3D_ROOT', str(ROOT / 'upstream'))]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check', 'train', 'evaluate', 'infer'))
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/morai_reference.py')
    p.add_argument('--checkpoint', type=Path, help='Trusted local full checkpoint (evaluate/infer)')
    p.add_argument('--work-dir', type=Path, default=Path('/work/reference'))
    p.add_argument('--output', type=Path, help='New JSONL detection file for infer')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=4, help='Training batch size only')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--limit', type=int, default=0, help='Maximum infer frames; 0 means all')
    p.add_argument('--split', choices=('train', 'val', 'test'), default='val',
                   help='Offline inference/evaluation split; default val, not an independent test claim')
    p.add_argument('--amp', action='store_true', help='Opt-in autocast for evaluate/infer')
    p.add_argument('--thresholds', type=float, nargs=3, default=(.4, .1, .1),
                   metavar=('VEHICLE', 'PEDESTRIAN', 'OBSTACLE'))
    p.add_argument('--nms-iou', type=float, default=.5,
                   help='Class-aware rotated NMS for infer only; 0 disables')
    p.add_argument('--parallel-camera', action='store_true')
    p.add_argument('--head-sdpa', action='store_true')
    p.add_argument('--head-cache', action='store_true')
    p.add_argument('--camera-engine', type=Path)
    p.add_argument('--camera-metadata', type=Path)
    return p


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def configure(args):
    from mmengine.config import Config
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(args.config), lazy_import=False)
    cfg.work_dir = str(args.work_dir)
    for name in ('train_dataloader', 'val_dataloader', 'test_dataloader'):
        loader = cfg[name]
        loader.dataset.data_root = str(args.data_root.resolve())
        if args.action == 'check':
            loader.dataset.serialize_data = False
        loader.num_workers = args.workers
        loader.persistent_workers = args.workers > 0
    cfg.train_dataloader.batch_size = args.batch_size
    cfg.test_dataloader.dataset.ann_file = 'infos/' + args.split + '.json'
    cfg.test_evaluator.prefix = args.split
    cfg.train_cfg.max_epochs = args.epochs
    cfg.param_scheduler[-1].end = args.epochs
    cfg.param_scheduler[-1].T_max = args.epochs
    # Reusing this script must never implicitly resume a previous work directory.
    cfg.load_from = None
    cfg.resume = False
    return cfg


def load_model(cfg, args):
    import torch
    from mmdet3d.apis import init_model
    from perception.detection3d.bevfusion.view_geometry import restore_view_geometry
    checkpoint = torch.load(str(args.checkpoint), map_location='cpu', weights_only=False)
    saved = checkpoint.get('meta', {}).get('dataset_meta', {}).get('classes')
    if saved is not None and list(saved) != list(cfg.metainfo.classes):
        raise ValueError('Checkpoint class order differs from the reference')
    model = init_model(cfg, None, device=args.device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    restore_view_geometry(model.view_transform)
    model.dataset_meta = dict(classes=cfg.metainfo.classes)
    model.eval()
    owners = []
    if args.parallel_camera:
        from app.inference_parallel import ParallelBranches
        owners.append(ParallelBranches(model, 'camera_side'))
    if args.camera_engine:
        from app.camera_tensorrt import install_camera_tensorrt
        owners.append(install_camera_tensorrt(
            model, args.camera_engine, args.camera_metadata,
            expected_contract=dict(checkpoint_sha256=digest(args.checkpoint),
                                   config_sha256=digest(args.config)),
            device=args.device))
    if args.head_sdpa or args.head_cache:
        from app.head_runtime_optimization import install_head_runtime_optimization
        owners.append(install_head_runtime_optimization(
            model.bbox_head, attention_sdpa=args.head_sdpa,
            cache_bev_pos=args.head_cache))
    return model, owners


def predictions(model, cfg, args):
    import torch
    from mmengine.runner import Runner
    loader = Runner.build_dataloader(cfg.test_dataloader)
    with torch.inference_mode(), torch.autocast(
            device_type=torch.device(args.device).type,
            enabled=args.amp and str(args.device).startswith('cuda')):
        for index, batch in enumerate(loader):
            if args.limit and index >= args.limit:
                break
            yield model.test_step(batch)[0]


def source_sample_id(metadata):
    """Use the source ID without changing the engine's numeric evaluation ID."""
    return str(metadata.get('source_sample_idx',metadata.get('sample_idx','unknown')))


def detection_row(sample, args):
    import torch
    pred = sample.pred_instances_3d
    boxes = pred.bboxes_3d
    scores, labels = pred.scores_3d, pred.labels_3d
    keep = torch.where(scores >= scores.new_tensor(args.thresholds)[labels])[0]
    if args.nms_iou > 0 and len(keep):
        from mmcv.ops import nms_rotated
        selected = []
        for label in range(3):
            candidate = keep[labels[keep] == label]
            if not len(candidate):
                continue
            bev = boxes.tensor[candidate][:, [0, 1, 3, 4, 6]].contiguous()
            _, retained = nms_rotated(bev, scores[candidate], args.nms_iou)
            selected.append(candidate[retained])
        keep = torch.cat(selected)
    keep = keep[torch.argsort(scores[keep], descending=True)]
    gravity = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:7]), dim=1)
    return dict(
        sample_idx=source_sample_id(sample.metainfo),
        frame='lidar', box_origin='geometric_center',
        box_order=['cx', 'cy', 'cz', 'length', 'width', 'height', 'yaw_rad'],
        boxes=gravity[keep].detach().cpu().tolist(),
        labels=labels[keep].detach().cpu().tolist(),
        scores=scores[keep].detach().cpu().tolist(),
        classes=['vehicle', 'pedestrian', 'obstacle'])


def main(argv=None):
    args = parser().parse_args(argv)
    if args.workers < 0 or args.batch_size < 1 or args.epochs < 1 or args.limit < 0:
        raise ValueError('Workers/limit must be nonnegative; batch size/epochs must be positive')
    if any(not 0 <= t <= 1 for t in args.thresholds) or not 0 <= args.nms_iou <= 1:
        raise ValueError('Thresholds and NMS IoU must lie in [0,1]')
    if args.action in ('evaluate', 'infer') and (not args.checkpoint or not args.checkpoint.is_file()):
        raise ValueError('Provide a trusted local --checkpoint; no automatic download')
    if args.action == 'train' and args.checkpoint:
        raise ValueError('This fresh-training entry point does not resume or partially initialize a checkpoint')
    accelerated = any((args.parallel_camera, args.head_sdpa, args.head_cache, args.camera_engine))
    if accelerated and args.action not in ('infer', 'evaluate'):
        raise ValueError('Execution accelerators are inference-only')
    if args.camera_engine and (not args.camera_metadata or not args.parallel_camera or not args.amp):
        raise ValueError('Camera TRT requires --camera-metadata --parallel-camera --amp')
    cfg = configure(args)
    if args.action == 'check':
        from mmengine.runner import Runner
        counts = {}
        for split in ('train', 'val'):
            loader = Runner.build_dataloader(cfg[split + '_dataloader'])
            counts[split] = len(loader.dataset)
            if counts[split]:
                next(iter(loader))
        print(json.dumps(dict(event='reference_input_check', scenes=counts,
                              gpu_inference=False, training=False)))
        return 0
    if args.action == 'train':
        for split in ('train', 'val'):
            info = args.data_root / 'infos' / (split + '.json')
            if not json.loads(info.read_text()).get('data_list'):
                raise ValueError('Fresh training requires nonempty train and val infos from separate layout groups')
        if args.work_dir.exists():
            raise FileExistsError('Use a new --work-dir for fresh training')
        from mmengine.runner import Runner
        Runner.from_cfg(cfg).train()
        return 0
    model, owners = load_model(cfg, args)
    if args.action == 'evaluate':
        from mmengine.evaluator import Evaluator
        evaluator = Evaluator(cfg.test_evaluator)
        evaluator.dataset_meta = dict(classes=cfg.metainfo.classes)
        count = 0
        for sample in predictions(model, cfg, args):
            evaluator.process([sample.to_dict()])
            count += 1
        print(json.dumps(evaluator.evaluate(count), indent=2))
        return 0
    if args.output is None:
        raise ValueError('Infer requires a new --output JSONL path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open('x') as f:
        for sample in predictions(model, cfg, args):
            f.write(json.dumps(detection_row(sample, args), allow_nan=False) + '\n')
            count += 1
    import torch
    peak = (torch.cuda.max_memory_allocated(torch.device(args.device))
            if str(args.device).startswith('cuda') else None)
    print(json.dumps(dict(event='detections_written', output=str(args.output),
                          checkpoint_sha256=digest(args.checkpoint),
                          frames=count, amp=args.amp, peak_cuda_allocated_bytes=peak,
                          optimized=bool(owners))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
