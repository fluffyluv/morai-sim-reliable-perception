"""Four-camera, single-frame reference with the E12-compatible model geometry.

Public-layout config. Fresh training defaults to eager camera + nearest depth;
this is not a claim to replay the historical optimizer/initialization history.
No private paths, downloaded initializer, W&B account, or automatic resume.
"""
_base_ = [
    '../upstream/projects/BEVFusion/configs/'
    'bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py'
]
custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'perception.detection3d.bevfusion.plugin', 'reference_dataset'],
    allow_failed_imports=False)
classes = ('vehicle', 'pedestrian', 'obstacle')
class_names = classes
metainfo = dict(classes=classes)
required_training_label_policy = 'animal_to_pedestrian_v1'
required_camera_input_policy = 'native_jpeg90'
required_box_geometry_policy = 'native_rpy_fixed_yaw_enclosure_v1'
point_cloud_range = [-100., -30., -3., 100., 30., 2.]
voxelization_range = [-100.8, -33.6, -5., 100.8, 33.6, 3.]
voxel_size = [.05, .05, .2]
grid = [4032, 1344, 41]
origin = [-100.8, -33.6]
model = dict(
    type='MoraiTrainingRuntimeBEVFusion', compile_camera=False,
    data_preprocessor=dict(voxelize_cfg=dict(
        voxel_size=voxel_size, point_cloud_range=voxelization_range)),
    pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=4),
    pts_middle_encoder=dict(type='MoraiRectangularSparseEncoder',
                           in_channels=4, sparse_shape=[1344, 4032, 41]),
    img_backbone=dict(convert_weights=False, init_cfg=None),
    view_transform=dict(
        type='MoraiDepthRasterSeparatedDepthLSSTransform',
        image_size=[512, 1056], feature_size=[64, 132],
        xbound=[-100.8, 100.8, .2], ybound=[-33.6, 33.6, .2],
        dbound=[1., 100., .25], pool_cache_limit_bytes=512 * 2**20,
        pool_backward_mode='warp', pool_compact_indices=True,
        pool_geometry_mode='batched_checked',
        depth_raster_policy='nearest_positive', depth_raster_backend='sorted'),
    bbox_head=dict(
        type='MoraiRectangularTransFusionHead', num_classes=3,
        common_heads=dict(_delete_=True,
                          center=[2, 2], height=[1, 2], dim=[3, 2], rot=[2, 2]),
        train_cfg=dict(
            assigner=dict(type='HungarianAssigner3D'), grid_size=grid,
            voxel_size=voxel_size,
            point_cloud_range=[-100.8, -33.6, -3., 100.8, 33.6, 2.],
            code_weights=[1.] * 8),
        test_cfg=dict(dataset='Waymo', grid_size=grid,
                      pc_range=origin, voxel_size=voxel_size[:2],
                      out_size_factor=8, nms_type=None),
        bbox_coder=dict(code_size=8, pc_range=origin,
                        voxel_size=voxel_size[:2],
                        post_center_range=point_cloud_range)))
input_modality = dict(use_lidar=True, use_camera=True)
data_prefix = dict(pts='', img='')
pack_meta = [
    'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
    'ori_lidar2img', 'img_aug_matrix', 'lidar_aug_matrix', 'box_type_3d',
    'sample_idx', 'lidar_path', 'img_path', 'num_pts_feats', 'num_views',
    'transformation_3d_flow', 'pcd_rotation', 'pcd_scale_factor', 'pcd_trans',
    'scene_id', 'timestamp', 'source_sample_idx']
train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=False,
         color_type='color', num_views=4),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(type='MoraiFilterInvalidPoints'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True,
         with_label_3d=True, with_attr_label=False),
    dict(type='MoraiImageAug3D', final_dim=[512, 1056],
         resize_lim=[.825, .825], bot_pct_lim=[0., 0.], rot_lim=[0., 0.],
         rand_flip=False, is_train=True, output_dtype='uint8'),
    dict(type='BEVFusionGlobalRotScaleTrans', scale_ratio_range=[.95, 1.05],
         rot_range=[-.10, .10], translation_std=.2),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=classes),
    dict(type='PointShuffle'),
    dict(type='Pack3DDetInputs', keys=['points', 'img', 'gt_bboxes_3d',
                                     'gt_labels_3d'], meta_keys=pack_meta)]
test_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=False,
         color_type='color', num_views=4),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(type='MoraiFilterInvalidPoints'),
    dict(type='MoraiImageAug3D', final_dim=[512, 1056],
         resize_lim=[.825, .825], bot_pct_lim=[0., 0.], rot_lim=[0., 0.],
         rand_flip=False, is_train=False, output_dtype='uint8'),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='Pack3DDetInputs', keys=['points', 'img'], meta_keys=pack_meta)]
train_dataloader = dict(
    batch_size=4, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(_delete_=True, type='MoraiReferenceDataset',
                 data_root='/data', ann_file='infos/train.json',
                 data_prefix=data_prefix, pipeline=train_pipeline,
                 metainfo=metainfo, modality=input_modality,
                 filter_empty_gt=False, test_mode=False, box_type_3d='LiDAR'))
val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(_delete_=True, type='MoraiReferenceDataset',
                 data_root='/data', ann_file='infos/val.json',
                 data_prefix=data_prefix, pipeline=test_pipeline,
                 metainfo=metainfo, modality=input_modality,
                 filter_empty_gt=False, test_mode=True, load_eval_anns=True,
                 box_type_3d='LiDAR'))
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(_delete_=True, type='MoraiReferenceDataset',
                 data_root='/data', ann_file='infos/val.json',
                 data_prefix=data_prefix, pipeline=test_pipeline,
                 metainfo=metainfo, modality=input_modality,
                 filter_empty_gt=False, test_mode=True, load_eval_anns=True,
                 box_type_3d='LiDAR'))
val_evaluator = dict(_delete_=True, type='MoraiBase5MergedCenterMetric',
                     prefix='val', point_cloud_range=point_cloud_range)
test_evaluator = dict(_delete_=True, type='MoraiBase5MergedCenterMetric',
                      prefix='val', point_cloud_range=point_cloud_range)
train_cfg = dict(_delete_=True, type='EpochBasedTrainLoop',
                 max_epochs=12, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
optim_wrapper = dict(
    _delete_=True, type='AmpOptimWrapper',
    loss_scale=dict(init_scale=32., growth_interval=2000),
    optimizer=dict(type='AdamW', lr=1.e-4, weight_decay=.01,
                   fused=True, foreach=False),
    clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=.1, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', begin=0, end=12, T_max=12,
         by_epoch=True, eta_min=1.e-6, convert_to_iter_based=True)]
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3,
                    save_best='val/center/mAP', rule='greater'))
visualizer = dict(type='Det3DLocalVisualizer',
                  vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
randomness = dict(seed=260913, deterministic=False)
auto_scale_lr = dict(enable=False, base_batch_size=1)
load_from = None
resume = False
