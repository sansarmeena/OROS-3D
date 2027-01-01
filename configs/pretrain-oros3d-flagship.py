# Resolved configuration of the released checkpoint (seed 42, 8 epochs). Only machine paths were changed.
weight = 'weights/forpt/epoch_30.pth'
resume = False
evaluate = False
test_only = False
seed = 42
save_path = 'checkpoints/oros3d_flagship'
num_worker = 48
batch_size = 64
batch_size_val = None
batch_size_test = None
epoch = 8
eval_epoch = 8
clip_grad = 3.0
sync_bn = False
enable_amp = True
amp_dtype = 'bfloat16'
empty_cache = False
empty_cache_per_epoch = False
find_unused_parameters = False
enable_wandb = False
wandb_project = 'ForPT'
wandb_key = None
mix_prob = 0
param_dicts = None
hooks = [
    dict(type='CheckpointLoader', strict=False),
    dict(type='ModelHook'),
    dict(type='IterationTimer', warmup_iter=2),
    dict(type='InformationWriter'),
    dict(type='CheckpointSaver', save_freq=2)
]
train = dict(type='DefaultTrainer')
test = dict(type='SemSegSimpleTester', verbose=True)
knn_evaluate_interval = 100
model = dict(
    type='OROS3D-v2',
    geom_loss_weight=0.25,
    jepa_loss_weight=1.0,
    proto_loss_weight=0.25,
    backbone=dict(
        type='LitePT-v1m2',
        in_channels=3,
        order=('z', 'z-trans', 'hilbert', 'hilbert-trans'),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.2,
        shuffle_orders=True,
        pre_norm=True,
        traceable=True,
        enc_mode=True,
        mask_token=True),
    teacher_custom=dict(attn_drop=0.0, proj_drop=0.0, drop_path=0.0),
    head_in_channels=900,
    head_hidden_channels=3376,
    head_embed_channels=214,
    head_num_prototypes=3376,
    num_global_view=2,
    num_local_view=4,
    mask_size_start=0.05,
    mask_size_base=0.05,
    mask_size_warmup_ratio=0.05,
    mask_ratio_start=0.5,
    mask_ratio_base=0.5,
    mask_ratio_warmup_ratio=0.05,
    mask_jitter=0.01,
    teacher_temp_start=0.05,
    teacher_temp_base=0.05,
    teacher_temp_warmup_ratio=0.05,
    student_temp=0.1,
    mask_loss_weight=0.25,
    roll_mask_loss_weight=0.25,
    unmask_loss_weight=0.5,
    momentum_base=1.0,
    momentum_final=1.0,
    match_max_k=8,
    match_max_r=0.32,
    up_cast_level=2)
base_lr = 0.0004
base_wd = 0.05
optimizer = dict(type='AdamW', lr=0.0004, weight_decay=0.05)
scheduler = dict(
    type='OneCycleLR',
    max_lr=0.0004,
    pct_start=0.08,
    anneal_strategy='cos',
    div_factor=10.0,
    final_div_factor=100.0)
transform = [
    dict(type='GridSample', grid_size=0.05, hash_type='fnv', mode='train'),
    dict(type='Copy', keys_dict=dict(coord='origin_coord')),
    dict(
        type='MultiScaleAsymViewGenerator',
        experiment_seed=42,
        support_m=28.0,
        p_dense=0.2,
        p_oper=0.45,
        oper_keep_range=(0.3, 0.6),
        ultra_keep_range=(0.14, 0.3),
        min_global_pts=1024,
        min_local_pts=512,
        view_keys=('coord', 'origin_coord', 'origin_geom'),
        global_view_num=2,
        global_view_scale=(0.4, 1.0),
        local_view_num=4,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=[],
        global_transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(
                type='RandomRotate',
                angle=[-1, 1],
                axis='z',
                center=[0, 0, 0],
                p=0.8),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='x',
                p=0.8),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='y',
                p=0.8),
            dict(type='RandomFlip', p=0.5),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(
                type='ElasticDistortion',
                distortion_params=[[0.2, 0.4], [0.8, 1.6]])
        ],
        local_transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(
                type='RandomRotate',
                angle=[-1, 1],
                axis='z',
                center=[0, 0, 0],
                p=0.8),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='x',
                p=0.8),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='y',
                p=0.8),
            dict(type='RandomFlip', p=0.5),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(
                type='ElasticDistortion',
                distortion_params=[[0.2, 0.4], [0.8, 1.6]])
        ],
        max_size=32768),
    dict(type='ToTensor'),
    dict(type='Update', keys_dict=dict(grid_size=0.05)),
    dict(
        type='Collect',
        keys=('global_origin_coord', 'global_origin_geom', 'global_coord',
              'global_offset', 'student_global_origin_coord',
              'student_global_coord', 'student_global_offset',
              'local_origin_coord', 'local_coord', 'local_offset',
              'teacher_ppm', 'student_ppm', 'local_ppm', 'realized_ratio',
              'clipped_frac', 'support_fallback_frac', 'grid_size', 'name'),
        offset_keys_dict=dict(),
        global_feat_keys=('global_coord', ),
        student_global_feat_keys=('student_global_coord', ),
        local_feat_keys=('local_coord', ))
]
data = dict(
    num_classes=3,
    ignore_index=-1,
    names=['ground', 'wood', 'leaf'],
    train=dict(
        type='OROS3DBucketDataset',
        data_root=
        'corpus',
        index_file='crop_index_v2.json',
        transform=[
            dict(
                type='GridSample',
                grid_size=0.05,
                hash_type='fnv',
                mode='train'),
            dict(type='Copy', keys_dict=dict(coord='origin_coord')),
            dict(
                type='MultiScaleAsymViewGenerator',
                experiment_seed=42,
                support_m=28.0,
                p_dense=0.2,
                p_oper=0.45,
                oper_keep_range=(0.3, 0.6),
                ultra_keep_range=(0.14, 0.3),
                min_global_pts=1024,
                min_local_pts=512,
                view_keys=('coord', 'origin_coord', 'origin_geom'),
                global_view_num=2,
                global_view_scale=(0.4, 1.0),
                local_view_num=4,
                local_view_scale=(0.1, 0.4),
                global_shared_transform=[],
                global_transform=[
                    dict(type='CenterShift', apply_z=True),
                    dict(type='RandomScale', scale=[0.9, 1.1]),
                    dict(
                        type='RandomRotate',
                        angle=[-1, 1],
                        axis='z',
                        center=[0, 0, 0],
                        p=0.8),
                    dict(
                        type='RandomRotate',
                        angle=[-0.015625, 0.015625],
                        axis='x',
                        p=0.8),
                    dict(
                        type='RandomRotate',
                        angle=[-0.015625, 0.015625],
                        axis='y',
                        p=0.8),
                    dict(type='RandomFlip', p=0.5),
                    dict(type='RandomJitter', sigma=0.005, clip=0.02),
                    dict(
                        type='ElasticDistortion',
                        distortion_params=[[0.2, 0.4], [0.8, 1.6]])
                ],
                local_transform=[
                    dict(type='CenterShift', apply_z=True),
                    dict(type='RandomScale', scale=[0.9, 1.1]),
                    dict(
                        type='RandomRotate',
                        angle=[-1, 1],
                        axis='z',
                        center=[0, 0, 0],
                        p=0.8),
                    dict(
                        type='RandomRotate',
                        angle=[-0.015625, 0.015625],
                        axis='x',
                        p=0.8),
                    dict(
                        type='RandomRotate',
                        angle=[-0.015625, 0.015625],
                        axis='y',
                        p=0.8),
                    dict(type='RandomFlip', p=0.5),
                    dict(type='RandomJitter', sigma=0.005, clip=0.02),
                    dict(
                        type='ElasticDistortion',
                        distortion_params=[[0.2, 0.4], [0.8, 1.6]])
                ],
                max_size=32768),
            dict(type='ToTensor'),
            dict(type='Update', keys_dict=dict(grid_size=0.05)),
            dict(
                type='Collect',
                keys=('global_origin_coord', 'global_origin_geom',
                      'global_coord', 'global_offset',
                      'student_global_origin_coord', 'student_global_coord',
                      'student_global_offset', 'local_origin_coord',
                      'local_coord', 'local_offset', 'teacher_ppm',
                      'student_ppm', 'local_ppm', 'realized_ratio',
                      'clipped_frac', 'support_fallback_frac', 'grid_size',
                      'name'),
                offset_keys_dict=dict(),
                global_feat_keys=('global_coord', ),
                student_global_feat_keys=('student_global_coord', ),
                local_feat_keys=('local_coord', ))
        ],
        test_mode=False,
        loop=1))
