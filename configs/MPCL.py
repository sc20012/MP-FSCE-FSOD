log_level = 'INFO'
dataset_type = 'CocoDataset'
data_root = 'data/mp_fsce_20shot/'
seed = 42
workflow = [('train', 1)]
use_infinite_sampler = False
optimizer_config = dict(grad_clip=None)
resume_from = None
classes = (
    'xuebao', 'tusun', 'sheli',
    'Bear', 'Camel', 'Cat', 'Cattle', 'Deer', 'Dog', 'Elephant',
    'Fox', 'Giraffe', 'Horse', 'Kangaroo', 'Koala', 'Monkey',
    'Mouse', 'Pig', 'Rabbit', 'Sheep', 'Tiger', 'Zebra',
    'huangmomao'
)

custom_imports = dict(
    imports=[
        'mmfewshot.detection.models.losses.mpcl_loss',
        'mmfewshot.detection.models.roi_heads.mpcl_roi_head',
        'mmfewshot.detection.models.roi_heads.bbox_heads.mpcl_bbox_head',
    ],
    allow_failed_imports=False
)

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1333, 800),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

model = dict(
    type='FSCE',
    pretrained='open-mmlab://detectron2/resnet101_caffe',
    backbone=dict(
        type='ResNet',
        depth=101,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='caffe'),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5),

    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[.0, .0, .0, .0],
            target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0)
    ),

    roi_head=dict(
        type='MPCLRoIHead',

        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]
        ),

        bbox_head=dict(
            type='MPCLBBoxHead',
            num_prototypes=1,
            num_shared_fcs=2,
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=23,

            mlp_head_channels=128,
            with_weight_decay=False,
            scale=12,

            loss_contrast=dict(
                type='MPCLLoss',
                temperature=0.5,
                loss_weight=1.0
            ),

        )
    ),

    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.2,
                min_pos_iou=0.2,
                match_low_quality=True,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False),
            allowed_border=-1,
            pos_weight=-1,
            debug=False),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True),
            mask_size=28,
            pos_weight=-1,
            debug=False)
    ),

    test_cfg=dict(
        rpn=dict(
            nms_across_levels=False,
            nms_pre=600,
            max_per_img=600,
            nms=dict(type='nms', iou_threshold=0.5),
            min_bbox_size=0),
        rcnn=dict(
            score_thr=0.01,
            nms=dict(type='nms', iou_threshold=0.5),
            max_per_img=100)
    )
)

device = 'cuda'
model_wrapper = None

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=0,
    train=dict(
        type='CocoDataset',
        classes=classes,
        ann_file=data_root + 'annotations/train.json',
        img_prefix=data_root + 'train/',
        pipeline=train_pipeline
    ),
    val=dict(
        type='CocoDataset',
        classes=classes,
        ann_file=data_root + 'annotations/val.json',
        img_prefix=data_root + 'val/',
        pipeline=test_pipeline
    ),
    test=dict(
        type='CocoDataset',
        classes=classes,
        ann_file=data_root + 'annotations/test.json',
        img_prefix=data_root + 'test/',
        pipeline=test_pipeline
    )
)

optimizer = dict(type='SGD', lr=0.002, momentum=0.9, weight_decay=0.0001)
lr_config = dict(policy='step', step=[16, 22], warmup='linear', warmup_iters=500, warmup_ratio=0.001)
runner = dict(type='EpochBasedRunner', max_epochs=24)
evaluation = dict(interval=1, metric='bbox', classwise=True)
checkpoint_config = dict(interval=1, max_keep_ckpts=5, save_optimizer=True)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])

load_from = 'checkpoints/base_training.pth'

work_dir = r'work_dirs/mp_fsce'
gpu_ids = [0]
