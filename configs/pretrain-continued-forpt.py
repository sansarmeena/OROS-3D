"""Recipe control: ForPT continued with its released pretraining recipe on the 3,203 km2 corpus.
Everything that shapes learning is copied from ForPT configs/00_ssl_pretrain/pretrain-forpt.py (commit c03e6ff).
Only these differ: batch 128 -> 64, epochs, workers, data source, no kNN evaluator,
start weight, seed, the hook that restores ForPT's own optimizer state, and the 28 m window that our runs also use."""
_base_ = ["../scripts/forpt_pkg/configs/_base_/default_runtime.py"]

batch_size = 64
num_worker = 48
mix_prob = 0
clip_grad = 3.0
empty_cache = False
enable_amp = True
amp_dtype = "bfloat16"
evaluate = False
enable_wandb = False
knn_evaluate_interval = 100
find_unused_parameters = False
seed = 42
weight = "weights/forpt/epoch_30.pth"
resume = False
save_path = "checkpoints/continued_forpt"

model = dict(
    type="Sonata-ForPT",
    backbone=dict(
        type="LitePT-v1m2",
        in_channels=3,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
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
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        traceable=True,
        enc_mode=True,
        mask_token=True,
    ),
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
    mask_ratio_start=0.7,
    mask_ratio_base=0.7,
    mask_ratio_warmup_ratio=0.05,
    mask_jitter=0.01,
    teacher_temp_start=0.07,
    teacher_temp_base=0.07,
    teacher_temp_warmup_ratio=0.05,
    student_temp=0.1,
    mask_loss_weight=2 / 8,
    roll_mask_loss_weight=2 / 8,
    unmask_loss_weight=4 / 8,
    momentum_base=0.994,
    momentum_final=1,
    match_max_k=8,
    match_max_r=0.32,
    up_cast_level=2,
)

epoch = 24   # every rate and schedule is constant, so epoch_8.pth of this run is also the 8-epoch model
eval_epoch = 24
base_lr = 0.001
base_wd = 0.0001
optimizer = dict(type="AdamW", lr=base_lr, weight_decay=base_wd)
scheduler = dict(type="MultiStepLR", milestones=[1], gamma=1)  # constant learning rate, as in ForPT

_aug = [
    dict(type="CenterShift", apply_z=True),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.005, clip=0.02),
    dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
]
transform = [
    dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train"),
    dict(type="Copy", keys_dict={"coord": "origin_coord"}),
    dict(type="SupportWindow", support_m=28.0),  # same input window as OROS-Proto and OROS-JEPA; not a ForPT step
    dict(
        type="MultiViewGenerator",
        view_keys=("coord", "origin_coord"),
        global_view_num=2,
        global_view_scale=(0.4, 1.0),
        local_view_num=4,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=[],
        global_transform=_aug,
        local_transform=_aug,
        max_size=65536,
    ),
    dict(type="ToTensor"),
    dict(type="Update", keys_dict={"grid_size": 0.05}),
    dict(
        type="Collect",
        keys=("global_origin_coord", "global_coord", "global_offset", "local_origin_coord", "local_coord",
              "local_offset", "grid_size", "name"),
        offset_keys_dict=dict(),
        global_feat_keys=("global_coord",),
        local_feat_keys=("local_coord",),
    ),
]

data = dict(
    num_classes=3,
    ignore_index=-1,
    names=["ground", "wood", "leaf"],
    train=dict(
        type="OROS3DBucketDataset",
        data_root="corpus",
        index_file="crop_index_v2.json",
        transform=transform,
        test_mode=False,
        loop=1,
    ),
)

hooks = [
    dict(type="CheckpointLoader", strict=True),
    dict(type="RestoreOptimizerState"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="CheckpointSaver", save_freq=2),
]
