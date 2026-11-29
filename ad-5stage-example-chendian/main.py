from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# 维度注释约定（来自本次实际数据、Config 和一次真实 val batch）：
# B=2（micro-batch），H=384，W=640，C=3（RGB），D=256（规划特征），E=384（DINO 特征）。
# Th=3（历史图像帧），Tc=4（当前相机），T=8（未来时刻），S=16（每路场景 token）。
# P=64（轨迹提案），K=5（Bezier 控制点），R=64（LoRA rank），G=8（GRPO 每样本采样数）。
# DINOv3-S/16：patch=16，网格=24×40=960，5 个前缀 token；加 S 后输出 [*, 981, E]。
# DataLoader 实际输出：img_hist [B,3,3,H,W]，img_cur [B,4,3,H,W]，traj [B,8,3]。
NUM_HISTORY = 4  # 自车状态/运动历史帧数（含当前帧），不是历史图片数 3。
NUM_FUTURE = 8  # T：每条轨迹预测未来 8 个时刻。
CAMS_CURRENT = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")  # Tc=4，固定前/后/左/右顺序。
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # [3]，按 RGB 通道广播。
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)  # [3]，按 RGB 通道广播。


@dataclass
class Config:
    image_w: int = 640  # W：输入图片宽度。
    image_h: int = 384  # H：输入图片高度。
    seed: int = 0  # 标量随机种子。
    d_model: int = 256  # D：规划器 token 最后一维。
    lora_rank: int = 64  # R：LoRA 中间维度。
    num_scene_tokens: int = 16  # S：每张图输出的场景 token 数。
    planner_heads: int = 8  # 多头注意力头数；D=256，所以每头维度 32。
    num_proposals: int = 64  # P：每条输入生成的候选轨迹数。
    decoder_layers: int = 4  # 初始轨迹头后再细化 4 次，proposal_list 共 5 层。
    scorer_layers: int = 2  # 轨迹评分器交叉注意力层数。
    bezier_n_ctrl: int = 5  # K：Bezier 控制点数，首点固定为 0，网络预测其余 4 点。
    topk: int = 5  # SFT 每层选误差最小的 5 条提案。
    topk_decay: float = 0.5  # top-k 权重衰减，实际权重向量形状 [5]。
    planner_score_detach: bool = True  # True：评分器输入轨迹 detach，形状不变。
    score_listwise: bool = False  # 本次关闭额外 listwise 交叉熵。
    score_listwise_temp: float = 0.1  # listwise softmax 温度标量。
    w_score_listwise: float = 0.5  # listwise loss 权重标量。
    w_traj: float = 1.0  # 轨迹回归 loss 权重标量。
    w_score: float = 0.5  # 分数回归 loss 权重标量。
    batch_size: int = 2  # B：DataLoader micro-batch 大小。
    grad_accum: int = 4  # 每 4 个 micro-batch 更新一次；有效 batch 为 8（末尾批次除外）。
    lr: float = 2.5e-4  # SFT 初始学习率标量。
    weight_decay: float = 0.01  # AdamW 权重衰减标量。
    warmup_ratio: float = 0.1  # warmup 步数占总 optimizer steps 的比例。
    num_workers: int = 4  # 仅训练 loader 使用 4 个 worker；验证/测试为 0。
    amp: bool = True  # CUDA 上使用 BF16 autocast，不改变张量逻辑形状。
    grpo_temperature: float = 0.5  # GRPO proposal 采样 softmax 温度。
    grpo_samples: int = 8  # G：每个场景无替换采样 8 条提案。
    grpo_beta: float = 0.5  # KL 正则权重标量。
    grpo_lr: float = 1e-4  # GRPO 初始学习率标量。
    w_r_lane: float = 1.0  # 可行驶区域奖励权重。
    w_r_prog: float = 0.5  # 前进进度奖励权重。
    w_r_comf: float = 0.2  # 舒适性奖励权重。
    w_r_gt: float = 0.3  # GT 接近程度奖励权重。
    pc_x_min: float = -10.0  # BEV x 最小值（米）。
    pc_x_max: float = 40.0  # BEV x 最大值（米），x 范围 50 米。
    pc_y_min: float = -25.0  # BEV y 最小值（米）。
    pc_y_max: float = 25.0  # BEV y 最大值（米），y 范围 50 米。
    bev_grid: int = 50  # 原始逻辑网格边长 50。
    bev_map_stride: int = 2  # 每逻辑格细分 2 次，实际 BEV 为 100×100。
    ego_len: float = 4.9  # 自车长度（米），用于碰撞多边形。
    ego_wid: float = 2.3  # 自车宽度（米），用于碰撞多边形。
    col_margin: float = 0.3  # 碰撞检测四周各增加 0.3 米。

    @property
    def bev_pixel_size(self) -> float:
        # 输出标量：(40-(-10))/50=1 米/逻辑格。
        return (self.pc_x_max - self.pc_x_min) / self.bev_grid

    @property
    def bev_map_size(self) -> tuple[int, int]:
        # size=50×2=100；输出 (100,100)，实际栅格分辨率 0.5 米/像素。
        size = self.bev_grid * self.bev_map_stride
        return size, size


# 输入 angle 任意形状 [...]；输出保持 [...]，元素wrap到 [-π,π)。
def normalize_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


# 输入 dt_seconds [...实际为 B×112]、dim=256；输出 [...,256]。
def sinusoidal_dt(dt_seconds: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2  # 标量 128。
    freqs = torch.exp(-math.log(10000.0) * torch.arange(
        half, device=dt_seconds.device, dtype=torch.float32) / half)  # [128]。
    # dt_seconds[...,None] 为 [B,112,1]，广播 freqs[128] 后 args 为 [B,112,128]。
    args = dt_seconds[..., None].float() * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # 两个 [B,112,128] 拼成 [B,112,256]。


# 本次 n_ctrl=K=5、steps=T=8；输出 basis 和 derivative 均为 [8,5]。
def bernstein_matrices(n_ctrl: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    degree = n_ctrl - 1  # 标量 4。
    t = (np.arange(steps, dtype=np.float64) + 1.0) / steps  # [8]，取值 1/8,...,1。
    basis = np.zeros((steps, n_ctrl), dtype=np.float64)  # [8,5]。
    derivative = np.zeros((steps, n_ctrl), dtype=np.float64)  # [8,5]。
    for j in range(n_ctrl):
        # t[8] 与标量组合，写入 basis 的第 j 列 [8]。
        basis[:, j] = math.comb(degree, j) * (1.0 - t) ** (degree - j) * t ** j
    for j in range(degree):
        b = math.comb(degree - 1, j) * (1.0 - t) ** (degree - 1 - j) * t ** j  # [8]。
        derivative[:, j] -= degree * b  # 每次更新一列 [8]。
        derivative[:, j + 1] += degree * b  # 相邻控制点差分构成导数。
    return basis.astype(np.float32), derivative.astype(np.float32)  # 均为 [8,5]，float32。


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


# 输入/输出 img 均为 [H,W,3]=[384,640,3]，数值范围 [0,1]。
def color_jitter(img: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    img = img * rng.uniform(0.75, 1.25)  # 标量亮度系数广播到 [384,640,3]。
    mean = img.mean(axis=(0, 1), keepdims=True)  # [1,1,3]，每通道空间均值。
    img = (img - mean) * rng.uniform(0.75, 1.25) + mean  # [384,640,3]。
    gray = img.mean(axis=2, keepdims=True)  # [384,640,1]，每像素 RGB 均值。
    img = (img - gray) * rng.uniform(0.75, 1.25) + gray  # 广播回 [384,640,3]。
    return np.clip(img, 0.0, 1.0).astype(np.float32)  # [384,640,3]。


# 输入/输出 img 均为 [384,640,3]；mask 为 [384,640,1]。
def grid_mask(img: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    if rng.rand() > 0.5:
        return img  # 不改形状。
    h, w = img.shape[:2]  # 标量 h=384、w=640。
    unit = rng.randint(48, 97)  # 标量网格边长，范围 [48,96] 像素。
    ox, oy = rng.randint(0, unit), rng.randint(0, unit)  # 两个标量偏移。
    mask = np.ones((h, w, 1), dtype=np.float32)  # [384,640,1]。
    for y in range(oy, h, unit):
        for x in range(ox, w, unit):
            if rng.rand() < 0.5:
                mask[y:y + unit, x:x + unit] = 0.0  # 切片不超过 [384,640,1]。
    return (img * mask).astype(np.float32)  # 广播相乘，输出 [384,640,3]。


class DriveDataset(Dataset):
    # 输入 split=train/val/test；实际样本数分别为 10000/2000/1500，单样本维度见 __getitem__。
    def __init__(self, cache_root: Path, cfg: Config, split: str, augment: bool = False):
        self.cache_root = Path(cache_root)
        self.cfg = cfg
        self.augment = augment
        self.rng = np.random.RandomState((os.getpid() & 0xFFFF) if augment else cfg.seed + 1)
        with open(self.cache_root / "index.json", encoding="utf-8") as f:
            index = json.load(f)  # 长度为 13500 的字典列表，不是张量。
        self.entries = [e for e in index if e.get("split", "train") == split]  # 仅保留当前 split。
        if not self.entries:
            raise RuntimeError(f"empty dataset: {cache_root} split={split}")

    def __len__(self) -> int:
        return len(self.entries)  # 标量样本数；DataLoader 再加 B 维。

    # 输入 token/tag 为字符串；输出一张标准化 CHW 图片 [3,384,640]。
    def load_image(self, token: str, tag: str) -> np.ndarray:
        path = self.cache_root / "images" / token / f"{tag}.jpg"
        with Image.open(path) as im:
            im = im.convert("RGB").resize((self.cfg.image_w, self.cfg.image_h), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0  # [384,640,3]，float32，范围 [0,1]。
        if self.augment:
            arr = grid_mask(color_jitter(arr, self.rng), self.rng)  # 仍为 [384,640,3]。
        # 均值/方差 [3] 在 HWC 最后维广播；transpose 后输出 [3,384,640]。
        return ((arr - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

    # 输入整数索引；输出一个未 batch 的样本字典，维度均使用实际 NPZ/JPG 数据。
    def __getitem__(self, index: int) -> dict:
        token = str(self.entries[index]["token"])  # 标量字符串，DataLoader 输出为长度 B 的列表。
        with np.load(self.cache_root / "labels" / f"{token}.npz") as z:
            traj = z["traj"].astype(np.float32)  # [8,3]：未来 8 帧的 x、y、yaw。
            ego_status = z["ego_status"].astype(np.float32)  # [4,11]：4 帧，每帧 11 个状态量。
            ego_motion = z["ego_poses_local"].astype(np.float32)  # [4,3]：4 帧局部 x、y、yaw。
            frame_dt = z["frame_dt"].astype(np.float32) if "frame_dt" in z else np.array(
                [-1.5, -1.0, -0.5, 0.0], dtype=np.float32)  # [4]：相对时间（秒）。
            bev_map = z["bev_map"].astype(np.int64) if "bev_map" in z else np.zeros(
                self.cfg.bev_map_size, dtype=np.int64)  # [100,100]：BEV 语义类别图。
            if "future_boxes" in z and "future_valid" in z:
                future_boxes = z["future_boxes"].astype(np.float32)  # [8,256,7]：每帧最多 256 个框。
                future_valid = z["future_valid"].astype(np.uint8)  # [8,256]：框有效标志。
            else:
                future_boxes = np.zeros((NUM_FUTURE, 1, 7), dtype=np.float32)  # 缺失时 [8,1,7]。
                future_valid = np.zeros((NUM_FUTURE, 1), dtype=np.uint8)  # 缺失时 [8,1]。
        img_hist = np.stack([self.load_image(token, f"t{k}") for k in (3, 2, 1)])  # [3,3,384,640]。
        img_cur = np.stack([self.load_image(token, cam) for cam in CAMS_CURRENT])  # [4,3,384,640]。
        return {
            "img_hist": torch.from_numpy(img_hist),  # [3,3,384,640]，batch 后 [B,3,3,384,640]。
            "img_cur": torch.from_numpy(img_cur),  # [4,3,384,640]，batch 后 [B,4,3,384,640]。
            "ego_status": torch.from_numpy(ego_status),  # [4,11]，batch 后 [B,4,11]。
            "ego_motion": torch.from_numpy(ego_motion),  # [4,3]，batch 后 [B,4,3]。
            "frame_dt": torch.from_numpy(frame_dt),  # [4]，batch 后 [B,4]。
            "traj": torch.from_numpy(traj),  # [8,3]，batch 后 [B,8,3]。
            "bev_map": torch.from_numpy(bev_map),  # [100,100]，batch 后 [B,100,100]。
            "future_boxes": torch.from_numpy(future_boxes),  # [8,256,7]，batch 后 [B,8,256,7]。
            "future_valid": torch.from_numpy(future_valid),  # [8,256]，batch 后 [B,8,256]。
            "token": token,  # 非标量张量；batch 后是长度 B 的字符串列表。
        }


# 输出 DataLoader；其 tensor batch 在最前增加 B=2，token 为长度 B 的列表。
def make_loader(cache_root: Path, cfg: Config, split: str, shuffle: bool,
                required: bool = True, drop_last: bool = False) -> Optional[DataLoader]:
    try:
        dataset = DriveDataset(cache_root, cfg, split, augment=shuffle)
    except RuntimeError:
        if required:
            raise
        return None
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,  # B=2；train 5000、val 1000、test 750 个 micro-batches。
        shuffle=shuffle,
        num_workers=cfg.num_workers if shuffle else 0,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=shuffle and cfg.num_workers > 0,
        worker_init_fn=seed_worker if shuffle else None,
    )


# 输入/输出为相同字典；所有 tensor 只改变设备，不改变上述 [B,...] 形状。
def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def make_eva_class():
    from timm.models.eva import Eva

    class SceneEvaViT(Eva):
        # 输入 x=[N,3,384,640]；scene_tokens=[N,16,384]；N 为展开的 B×相机/帧数。
        # 输出 [N,981,384]：981=16 scene + 5 原始前缀 + 960 patch tokens。
        def forward_features(self, x, scene_tokens=None, attn_mask=None, is_causal=False):
            x = self.patch_embed(x)  # [N,960,384]，960=(384/16)×(640/16)=24×40。
            x, rot_pos_embed = self._pos_embed(x)  # x=[N,965,384]，加入 1 CLS+4 register tokens。
            if scene_tokens is not None:
                n_scene = scene_tokens.shape[1]  # 标量 S=16。
                x = torch.cat([scene_tokens, x], dim=1)  # [N,16,384]+[N,965,384]→[N,981,384]。
                for block in self.blocks:
                    block.attn.num_prefix_tokens = self.num_prefix_tokens + n_scene  # 标量 5+16=21。
            x = self.norm_pre(x)  # [N,981,384]，LayerNorm 只归一化最后维。
            rope_seq = rot_pos_embed if getattr(self, "rope_mixed", False) else None
            for i, block in enumerate(self.blocks):
                rope = rope_seq[i] if rope_seq is not None else rot_pos_embed  # RoPE 的序列维对应 981 tokens。
                x = block(x, rope=rope, attn_mask=attn_mask, is_causal=is_causal)  # 12 层均保持 [N,981,384]。
            return self.norm(x)  # [N,981,384]。

    return SceneEvaViT


class LoRAQKV(nn.Module):
    # qkv 原权重 [1152,384]、bias [1152]；rank=R=64，仅给 Q/V 加低秩分支。
    def __init__(self, qkv: nn.Linear, rank: int):
        super().__init__()
        self.dim = qkv.in_features  # E=384。
        self.qkv = qkv
        self.linear_a_q = nn.Linear(self.dim, rank, bias=False)  # 权重 [64,384]。
        self.linear_b_q = nn.Linear(rank, self.dim, bias=False)  # 权重 [384,64]。
        self.linear_a_v = nn.Linear(self.dim, rank, bias=False)  # 权重 [64,384]。
        self.linear_b_v = nn.Linear(rank, self.dim, bias=False)  # 权重 [384,64]。
        nn.init.kaiming_uniform_(self.linear_a_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear_a_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b_q.weight)
        nn.init.zeros_(self.linear_b_v.weight)

    # 输入 x=[...,384]，输出 QKV=[...,1152]；本次 ViT 内为 [N,981,384]→[N,981,1152]。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)  # [N,981,1152]，顺序为 Q、K、V 各 384 维。
        q = qkv[..., :self.dim] + self.linear_b_q(self.linear_a_q(x))  # [N,981,384]，A 中间为 [N,981,64]。
        v = qkv[..., 2 * self.dim:] + self.linear_b_v(self.linear_a_v(x))  # [N,981,384]，A 中间为 [N,981,64]。
        return torch.cat([q, qkv[..., self.dim:2 * self.dim], v], dim=-1)  # [N,981,1152]。


class DinoEncoder(nn.Module):
    def __init__(self, cfg: Config, weights_path: str):
        super().__init__()
        import timm
        from safetensors import safe_open
        self.num_scene = cfg.num_scene_tokens  # S=16。
        model = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(weights_path)},
            img_size=(cfg.image_h, cfg.image_w),
            num_classes=0,
            dynamic_img_pad=True,
        )  # 实测 embed_dim=384、12 blocks、num_prefix_tokens=5、patch grid=(24,40)。
        with safe_open(str(weights_path), framework="pt") as f:
            for key in ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight"):
                if not torch.equal(model.state_dict()[key], f.get_tensor(key)):
                    raise RuntimeError(f"pretrained weight mismatch: {key}")
        model.__class__ = make_eva_class()
        for parameter in model.parameters():
            parameter.requires_grad = False
        for block in model.blocks:
            block.attn.qkv = LoRAQKV(block.attn.qkv, cfg.lora_rank)  # 12 层均替换，输入/输出仍为 384→1152。
        self.model = model
        self.embed_dim = model.num_features  # E=384。
        self.neck = nn.Linear(self.embed_dim, cfg.d_model)  # 权重 [256,384]、bias [256]。

    # 输入 images=[N,3,384,640]、scene_tokens=[N,16,384]；输出仅 scene 部分 [N,16,256]。
    def forward(self, images: torch.Tensor, scene_tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.model.forward_features(images, scene_tokens)  # [N,981,384]。
        return self.neck(tokens[:, :self.num_scene])  # 先取 [N,16,384]，投影为 [N,16,256]。


class DecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)  # 归一化最后维 D=256。
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)  # 8 头，每头 32 维。
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, dim))  # 256→512→256。
        self.drop = nn.Dropout(dropout)

    # 通用输入 x=[B,L,256]、context=[B,M,256]；本模型 L=P=64、M=113，输出 [B,L,256]。
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        norm = self.norm1(x)  # [B,L,256]。
        x = x + self.drop(self.self_attn(norm, norm, norm, need_weights=False)[0])  # 自注意力输出 [B,L,256]。
        key_value = self.norm_kv(context)  # [B,M,256]=[B,113,256]。
        x = x + self.drop(self.cross_attn(
            self.norm_q(x), key_value, key_value, need_weights=False)[0])  # Q=[B,L,256]，K/V=[B,M,256]，输出 [B,L,256]。
        return x + self.drop(self.ffn(self.norm3(x)))  # FFN 中间 [B,L,512]，残差后 [B,L,256]。


class ProposalPlanner(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.steps = NUM_FUTURE  # T=8。
        self.n_ctrl = cfg.bezier_n_ctrl  # K=5。
        self.head_dim = (self.n_ctrl - 1) * 2  # 8：预测 4 个非零控制点，每点 x/y 两维。
        basis, derivative = bernstein_matrices(self.n_ctrl, self.steps)  # 两者均 [8,5]。
        self.register_buffer("bern", torch.from_numpy(basis))  # [8,5]。
        self.register_buffer("bern_dot", torch.from_numpy(derivative))  # [8,5]。
        dim = cfg.d_model  # D=256。
        self.proposal_embed = nn.Embedding(cfg.num_proposals, dim)  # 权重 [64,256]。
        self.ego_mlp = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim))  # [B,8]→[B,256]。
        self.dt_embed = nn.Linear(dim, dim)  # [...,256]→[...,256]。
        self.ego_motion_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))  # [...,3]→[...,256]。
        self.init_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.head_dim))  # [...,256]→[...,8]。
        self.decoder = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.decoder_layers)])  # 4 个 block。
        self.refine_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.head_dim))
            for _ in range(cfg.decoder_layers)])  # 4 个头，各输出 [...,8]。
        self.pos_embed = nn.Sequential(
            nn.Linear(self.steps * 3, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))  # [B,P,24]→[B,P,512]→[B,P,256]。
        self.scorer = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.scorer_layers)])  # 2 个 block。
        self.quality_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))  # [B,P,256]→[B,P,1]。

    # 输入 raw=[B,N,8]，通常 N=P=64；输出 waypoints=[B,N,8,3]、tangent=[B,N,8,2]。
    def head_to_waypoints(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = raw.reshape(*raw.shape[:2], self.n_ctrl - 1, 2)  # [B,N,4,2]，4 个相对控制点。
        control = torch.cat([delta.new_zeros(*delta.shape[:2], 1, 2), delta], dim=2)  # 起点 [B,N,1,2] 拼接成 [B,N,5,2]。
        xy = torch.einsum("kc,bncd->bnkd", self.bern, control)  # [8,5]×[B,N,5,2]→[B,N,8,2]。
        tangent = torch.einsum("kc,bncd->bnkd", self.bern_dot, control)  # [8,5]×[B,N,5,2]→[B,N,8,2]。
        yaw = torch.atan2(tangent[..., 1], tangent[..., 0])  # [B,N,8]，由 dx/dy 求航向角。
        return torch.cat([xy, yaw[..., None]], dim=-1), tangent  # waypoints [B,N,8,3]，tangent [B,N,8,2]。

    # 输入 current=[B,64,256]、history=[B,48,256]、ego_status=[B,4,11]、ego_motion=[B,4,3]、frame_dt=[B,4]。
    # 输出 context=[B,113,256]（64+48+1），ego_token=[B,1,256]。
    def build_context(self, current: torch.Tensor, history: torch.Tensor,
                      ego_status: torch.Tensor, ego_motion: torch.Tensor,
                      frame_dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = current.shape[0]  # 标量 B=2。
        dim = self.cfg.d_model  # 标量 D=256。
        scene = self.cfg.num_scene_tokens  # 标量 S=16。
        n_cur = current.shape[1]  # 标量 64=4 相机×16 scene tokens。
        ego_token = self.ego_mlp(ego_status[:, -1, 3:])[:, None]  # 最新帧后 8 维 [B,8]→[B,256]→[B,1,256]。
        frame_tokens = torch.cat([current, history], dim=1)  # [B,64,256]+[B,48,256]→[B,112,256]。
        dt = torch.cat([
            frame_dt[:, -1:, None].expand(batch, 1, n_cur).reshape(batch, n_cur),  # [B,1]→[B,1,64]→[B,64]。
            frame_dt[:, :3, None].expand(batch, 3, scene).reshape(batch, 3 * scene),  # [B,3]→[B,3,16]→[B,48]。
        ], dim=1)  # [B,112]，每个 scene token 对应一个时间编码标量。
        motion = torch.cat([
            ego_motion[:, -1:, None].expand(batch, 1, n_cur, 3).reshape(batch, n_cur, 3),  # [B,1,3]→[B,64,3]。
            ego_motion[:, :3, None].expand(batch, 3, scene, 3).reshape(batch, 3 * scene, 3),  # [B,3,3]→[B,48,3]。
        ], dim=1)  # [B,112,3]。
        # sinusoidal_dt [B,112,256]、motion MLP [B,112,256]，相加后 frame_tokens 仍为 [B,112,256]。
        frame_tokens = frame_tokens + self.dt_embed(sinusoidal_dt(dt, dim)) + self.ego_motion_mlp(motion)
        return torch.cat([frame_tokens, ego_token], dim=1), ego_token  # context [B,113,256]，ego_token [B,1,256]。

    # 输入 trajectories=[B,N,8,3]（通常 N=64）、context=[B,113,256]、ego_token=[B,1,256]；输出分数 [B,N]。
    def score_trajectories(self, trajectories: torch.Tensor, context: torch.Tensor,
                           ego_token: torch.Tensor) -> torch.Tensor:
        if trajectories.ndim != 4 or trajectories.shape[-2:] != (self.steps, 3):
            raise ValueError(f"invalid trajectory shape: {tuple(trajectories.shape)}")
        batch, count = trajectories.shape[:2]  # 标量 B、N。
        proposals = trajectories.detach() if self.cfg.planner_score_detach else trajectories  # [B,N,8,3]，形状不变。
        embedded = self.pos_embed(proposals.reshape(batch, count, -1))  # 展平 [B,N,24]，再映射为 [B,N,256]。
        for block in self.scorer:
            embedded = block(embedded, context)  # 两层均保持 [B,N,256]。
        return self.quality_head(embedded + ego_token).squeeze(-1)  # ego 广播相加 [B,N,256]→[B,N,1]→[B,N]。

    # 输入维度同 build_context；输出的所有提案列表均含 5 层（初始层+4 个细化层）。
    def forward(self, current: torch.Tensor, history: torch.Tensor,
                ego_status: torch.Tensor, ego_motion: torch.Tensor,
                frame_dt: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        batch = current.shape[0]  # B=2。
        count = self.cfg.num_proposals  # P=64；后续未直接使用，但固定 proposal 数。
        context, ego_token = self.build_context(current, history, ego_status, ego_motion, frame_dt)  # [B,113,256]、[B,1,256]。
        tokens = self.proposal_embed.weight[None] + ego_token  # [1,64,256]+[B,1,256]→[B,64,256]。
        proposal_list = []
        tangent_list = []
        waypoints, tangent = self.head_to_waypoints(self.init_head(tokens))  # raw [B,64,8]→轨迹 [B,64,8,3]、切线 [B,64,8,2]。
        proposal_list.append(waypoints)
        tangent_list.append(tangent)
        for block, head in zip(self.decoder, self.refine_heads):
            tokens = block(tokens, context)  # [B,64,256]。
            waypoints, tangent = self.head_to_waypoints(head(tokens))  # raw [B,64,8]→[B,64,8,3]、[B,64,8,2]。
            proposal_list.append(waypoints)
            tangent_list.append(tangent)
        final = proposal_list[-1]  # 第 4 次细化结果 [B,64,8,3]。
        scores = self.score_trajectories(final, context, ego_token)  # [B,64]。
        selected = scores.argmax(dim=1)  # [B]，每条 batch 的最优提案索引，范围 [0,63]。
        trajectory = final[torch.arange(batch, device=final.device), selected]  # 高级索引选取 [B,8,3]。
        return {
            "trajectory": trajectory,  # [B,8,3]，最终选中的 x/y/yaw 轨迹。
            "proposal_list": proposal_list,  # 长度 5；每项 [B,64,8,3]。
            "tangent_list": tangent_list,  # 长度 5；每项 [B,64,8,2]。
            "proposal_scores": scores,  # [B,64]。
            "planner_context": context,  # [B,113,256]。
            "ego_token": ego_token,  # [B,1,256]。
        }


class CoreDriveModel(nn.Module):
    def __init__(self, cfg: Config, weights_path: str):
        super().__init__()
        self.cfg = cfg
        self.encoder = DinoEncoder(cfg, weights_path)
        self.scene_embeds = nn.Parameter(torch.randn(
            1, 4, cfg.num_scene_tokens, self.encoder.embed_dim) * 0.02)  # 可学习参数 [1,4,16,384]。
        self.planner = ProposalPlanner(cfg)

    # 输入 images=[B,C,3,384,640]，C 为 cameras 列表长度（当前图 C=4、历史图 C=3）。
    # 输出 scene=[B,C,16,256]；内部将 B、C 合并成 N=B×C 以并行编码。
    def encode(self, images: torch.Tensor, cameras: list[int]) -> torch.Tensor:
        batch, count = images.shape[:2]  # 标量 B、C。
        tokens = self.scene_embeds[:, cameras]  # [1,C,16,384]，按相机索引选择可学习 scene tokens。
        tokens = tokens.expand(batch, -1, -1, -1).reshape(
            batch * count, self.cfg.num_scene_tokens, -1)  # [B,C,16,384]→[B×C,16,384]。
        flat = images.reshape(batch * count, *images.shape[2:])  # [B,C,3,384,640]→[B×C,3,384,640]。
        scene = self.encoder(flat, tokens)  # [B×C,16,256]。
        return scene.reshape(batch, count, self.cfg.num_scene_tokens, -1)  # [B,C,16,256]。

    # 输入 batch 的图像维度见 DriveDataset；输出 current=[B,64,256]、history=[B,48,256]。
    def encode_batch(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        current = self.encode(batch["img_cur"], [0, 1, 2, 3])  # 输入 [B,4,3,384,640]，输出 [B,4,16,256]。
        history = self.encode(batch["img_hist"], [0, 0, 0])  # 输入 [B,3,3,384,640]，历史三帧均用前视 scene embedding；输出 [B,3,16,256]。
        current = current.reshape(current.shape[0], -1, current.shape[-1])  # [B,4,16,256]→[B,64,256]。
        history = history.reshape(history.shape[0], -1, history.shape[-1])  # [B,3,16,256]→[B,48,256]。
        return current, history

    # 输入为 DataLoader batch；输出 planner 字典，主输出 trajectory=[B,8,3]。
    def forward(self, batch: dict) -> dict:
        current, history = self.encode_batch(batch)  # [B,64,256]、[B,48,256]。
        return self.planner(current, history, batch["ego_status"],
                            batch["ego_motion"], batch["frame_dt"])  # 其余输入 [B,4,11]、[B,4,3]、[B,4]。

    def set_sft_trainable(self) -> int:
        for name, parameter in self.named_parameters():
            if name.startswith("encoder."):
                parameter.requires_grad = any(key in name for key in (
                    "linear_a_", "linear_b_", ".neck."))
            else:
                parameter.requires_grad = True
        return sum(p.numel() for p in self.parameters() if p.requires_grad)  # 标量参数数；本次为 6,817,065。

    def set_grpo_trainable(self) -> int:
        prefixes = ("planner.pos_embed.", "planner.scorer.", "planner.quality_head.")
        for name, parameter in self.named_parameters():
            parameter.requires_grad = any(name.startswith(prefix) for prefix in prefixes)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)  # 标量参数数；本次约 1.79M。


# 输入 pred 见 ProposalPlanner.forward，batch['traj']=[B,8,3]；输出字典所有 loss/metric 都是标量 []。
def compute_sft_losses(pred: dict, batch: dict, cfg: Config) -> dict[str, torch.Tensor]:
    gt = batch["traj"]  # [B,8,3]。
    total = gt.new_zeros(())  # 标量 []。
    losses = {}
    gt_direction = torch.stack([torch.cos(gt[..., 2]), torch.sin(gt[..., 2])], dim=-1)  # 两个 [B,8]→[B,8,2]。
    layers = len(pred["proposal_list"])  # 标量 5。
    for i, (proposals, tangent) in enumerate(zip(pred["proposal_list"], pred["tangent_list"])):
        # proposals=[B,64,8,3]，tangent=[B,64,8,2]。
        diff_xy = (proposals[..., :2] - gt[:, None, :, :2]).abs().mean(-1)  # [B,64,8,2] 减 GT [B,1,8,2]→[B,64,8]。
        tangent_norm = tangent / tangent.norm(dim=-1, keepdim=True).clamp(min=1.0)  # 范数 [B,64,8,1]，输出 [B,64,8,2]。
        heading = 1.0 - (tangent_norm * gt_direction[:, None]).sum(-1)  # 点积 [B,64,8,2]×[B,1,8,2]→[B,64,8]。
        per_proposal = (diff_xy + 0.5 * heading).mean(-1)  # [B,64,8]→[B,64]。
        k = min(max(1, cfg.topk), proposals.shape[1])  # 标量 k=5。
        nearest = per_proposal.topk(k, dim=1, largest=False).values  # [B,5]。
        weights = cfg.topk_decay ** torch.arange(k, device=gt.device, dtype=gt.dtype)  # [5]。
        weights = weights / weights.sum()  # [5]，元素和为 1。
        layer_loss = (nearest * weights).sum(-1).mean()  # [B,5]→[B]→标量 []。
        layer_weight = 1.0 if i in (0, layers - 1) else 0.3  # 标量层权重。
        losses[f"traj_l1_L{i}"] = layer_loss  # 标量 []。
        total = total + cfg.w_traj * layer_weight * layer_loss  # 标量 []。
    losses["traj_l1"] = losses[f"traj_l1_L{layers - 1}"]  # 最后一层标量 []。
    final = pred["proposal_list"][-1]  # [B,64,8,3]。
    # 位置差 [B,64,8,2]→逐时刻 L2 [B,64,8]→沿 8 时刻均值 error=[B,64]。
    error = torch.linalg.norm(final[..., :2] - gt[:, None, ..., :2], dim=-1).mean(-1)
    score_target = -error.detach() / 10.0  # [B,64]。
    losses["score_reg"] = F.smooth_l1_loss(pred["proposal_scores"], score_target)  # 两个 [B,64]→标量 []。
    total = total + cfg.w_score * losses["score_reg"]  # 标量 []。
    if cfg.score_listwise:
        temperature = max(cfg.score_listwise_temp, 1e-3)
        soft_target = torch.softmax(-error.detach().float() / temperature, dim=1)  # [B,64]。
        log_probability = torch.log_softmax(pred["proposal_scores"].float(), dim=1)  # [B,64]。
        losses["score_listwise"] = -(soft_target * log_probability).sum(1).mean()  # [B,64]→[B]→标量 []。
        total = total + cfg.w_score_listwise * losses["score_listwise"]
    with torch.no_grad():
        losses["traj_ade_oracle"] = error.min(dim=1).values.mean()  # min 值 [B]→标量 []。
        best = error.argmin(dim=1)  # [B]，oracle 提案索引。
        selected = pred["proposal_scores"].argmax(dim=1)  # [B]，模型选择索引。
        losses["score_hit"] = (selected == best).float().mean()  # [B] 布尔→标量命中率。
        selected_error = torch.linalg.norm(pred["trajectory"][..., :2] - gt[..., :2], dim=-1)  # [B,8,2]→[B,8]。
        losses["traj_ade"] = selected_error.mean()  # [B,8]→标量 []。
        losses["traj_fde"] = selected_error[:, -1].mean()  # [B]→标量 []。
        losses["traj_l1_sel"] = F.l1_loss(pred["trajectory"], gt)  # 两个 [B,8,3]→标量 []。
        losses["traj_regret"] = (selected_error.mean(-1) - error.min(dim=1).values).mean()  # 两个 [B]→标量 []。
        rank = (pred["proposal_scores"] > pred["proposal_scores"].gather(
            1, best[:, None])).sum(1)  # [B,64] 与 [B,1] 广播比较，再 sum→[B]。
        losses["oracle_rank_mean"] = rank.float().mean()  # [B]→标量 []。
        top8 = pred["proposal_scores"].topk(min(8, cfg.num_proposals), dim=1).indices  # [B,8]，这里 8 是 top-8 而非时间维。
        losses["oracle_at_8"] = (top8 == best[:, None]).any(1).float().mean()  # [B,8]→[B]→标量 []。
    losses["loss"] = total  # 标量 []，反向传播入口。
    return losses


class WarmupCosine:
    # 输入均为标量；本配置 SFT 每轮 1250 optimizer steps，总步数按计划 epochs×1250。
    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int,
                 warmup_steps: int, base_lr: float):
        self.optimizer = optimizer
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, warmup_steps)
        self.base_lr = base_lr
        self.step_num = 0
        for group in optimizer.param_groups:
            group["lr"] = base_lr / self.warmup_steps

    def step(self) -> float:
        self.step_num += 1  # 标量 optimizer step 计数，不是 micro-batch 数。
        if self.step_num <= self.warmup_steps:
            lr = self.base_lr * self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps)
            lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr  # 标量学习率。


def save_checkpoint(path: Path, model: CoreDriveModel, cfg: Config, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    # model 是参数名→同模型参数形状 tensor 的字典；cfg 为标量配置字典，epoch 为整数。
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": epoch}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, model: CoreDriveModel) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)  # 每个 tensor 必须与当前模型参数形状完全一致。
    return checkpoint


def autocast_context(device: torch.device, enabled: bool):
    # 只改变部分 CUDA 运算的计算 dtype（BF16），不改变输入/输出 tensor 维度。
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=enabled and device.type == "cuda")


# 输入 loader 产生上述 [B,...] batch；输出 metrics 是“指标名→Python float 标量”的字典。
def run_sft_epoch(model: CoreDriveModel, loader: DataLoader, cfg: Config,
                  device: torch.device, optimizer: Optional[torch.optim.Optimizer] = None,
                  scheduler: Optional[WarmupCosine] = None,
                  limit_batches: int = 0, writer=None, global_step: int = 0) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums = {}
    count = 0
    micro = 0
    micro_loss_sum = 0.0
    optimizer_steps = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    grad_norm_last = 0.0
    n_batches = min(limit_batches, len(loader)) if limit_batches else len(loader)  # 标量 micro-batch 数。
    started = time.time()
    for i, original in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        batch = move_batch(original, device)  # img_cur [B,4,3,384,640]，其余维度见 Dataset。

        def forward():
            with autocast_context(device, cfg.amp):
                pred = model(batch)  # trajectory [B,8,3]，proposal scores [B,64]。
                losses = compute_sft_losses(pred, batch, cfg)  # 所有 value 均为标量 tensor []。
            return losses

        if training:
            losses = forward()
            losses["loss"].backward()  # 标量 loss；每个 parameter.grad 与对应 parameter 形状相同。
            micro_loss_sum += float(losses["loss"].detach())  # Python 标量。
            micro += 1
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == n_batches:
                update_loss = micro_loss_sum / micro  # 标量，一个 optimizer step 的 micro-batch 均值。
                if micro > 1:
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(micro)  # 原地缩放，梯度形状不变。
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0))  # 标量总 L2 范数（裁剪前）。
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr = scheduler.step() if scheduler is not None else optimizer.param_groups[0]["lr"]  # 标量。
                optimizer_steps += 1
                grad_norm_sum += grad_norm
                grad_norm_max = max(grad_norm_max, grad_norm)
                grad_norm_last = grad_norm
                if writer is not None:
                    step = global_step + optimizer_steps
                    writer.add_scalar("step/loss", update_loss, step)  # 标量曲线，不含 B 维。
                    writer.add_scalar("step/grad_norm", grad_norm, step)
                    writer.add_scalar("step/lr", lr, step)
                micro = 0
                micro_loss_sum = 0.0
        else:
            with torch.no_grad():
                losses = forward()
        batch_size = batch["traj"].shape[0]  # 标量 B；最后一个 batch 可能小于 2。
        count += batch_size
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach()) * batch_size  # 标量 loss 按 B 加权。
    metrics = {key: value / max(1, count) for key, value in sums.items()}  # 均为标量样本均值。
    if training:
        metrics["grad_norm"] = grad_norm_sum / max(1, optimizer_steps)
        metrics["grad_norm_max"] = grad_norm_max
        metrics["grad_norm_last"] = grad_norm_last
        metrics["optimizer_steps"] = float(optimizer_steps)
    metrics["sec"] = time.time() - started
    return metrics


# 输入均为标量配置/路径；返回 best.pt 路径，训练中的 tensor 维度见 run_sft_epoch。
def train_sft(cfg: Config, weights_path: str, cache_root: Path, out_dir: Path,
              init_from: Optional[Path], epochs: int, device: torch.device,
              eval_every: int, patience: int, limit_batches: int, use_tb: bool,
              tb_dir: Optional[Path] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if use_tb:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(tb_dir if tb_dir is not None else out_dir / "tb"))
    train_loader = make_loader(cache_root, cfg, "train", True, drop_last=False)  # 每批 img_cur [B,4,3,H,W]。
    val_loader = make_loader(cache_root, cfg, "val", False, required=False)
    val_loader = val_loader or train_loader
    model = CoreDriveModel(cfg, weights_path).to(device)  # scene_embeds [1,4,16,384]。
    if init_from is not None:
        load_checkpoint(init_from, model)  # checkpoint 中所有参数与模型同形。
    trainable = model.set_sft_trainable()  # 标量可训练参数数。
    parameters = [p for p in model.parameters() if p.requires_grad]  # list[Tensor]，各元素保持原参数形状。
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil((min(limit_batches, len(train_loader))
                                 if limit_batches else len(train_loader)) / cfg.grad_accum)  # 标量 1250。
    scheduler = WarmupCosine(optimizer, steps_per_epoch * epochs,
                             max(1, int(steps_per_epoch * epochs * cfg.warmup_ratio)), cfg.lr)
    print(f"SFT trainable={trainable / 1e6:.2f}M steps/epoch={steps_per_epoch}", flush=True)
    best = float("inf")
    stale = 0
    history = []  # list[dict[str,float]]，每 epoch 一条标量指标记录。
    global_step = 0
    for epoch in range(epochs):
        train_metrics = run_sft_epoch(model, train_loader, cfg, device,
                                      optimizer, scheduler, limit_batches,
                                      writer=writer, global_step=global_step)  # dict[str,float]。
        global_step += int(train_metrics["optimizer_steps"])
        should_eval = epoch % eval_every == 0 or epoch == epochs - 1
        val_metrics = run_sft_epoch(model, val_loader, cfg, device,
                                    limit_batches=limit_batches) if should_eval else {}  # 标量指标字典。
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(f"SFT epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
              f"train_ade={train_metrics['traj_ade']:.4f} "
              f"train_gnorm={train_metrics['grad_norm']:.4f} "
              f"val_loss={val_metrics.get('loss', float('nan')):.4f} "
              f"val_ade={val_metrics.get('traj_ade', float('nan')):.4f}", flush=True)
        if writer is not None:
            for key, value in train_metrics.items():
                if key != "sec":
                    writer.add_scalar(f"train/{key}", value, epoch)  # 标量。
            for key, value in val_metrics.items():
                if key != "sec":
                    writer.add_scalar(f"val/{key}", value, epoch)
            writer.flush()
        save_checkpoint(out_dir / "last.pt", model, cfg, epoch)
        if should_eval:
            criterion = val_metrics["loss"]  # 标量，用于 best checkpoint 选择。
            if criterion < best:
                best = criterion
                stale = 0
                save_checkpoint(out_dir / "best.pt", model, cfg, epoch)
            else:
                stale += 1
                if stale >= patience:
                    break
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    if writer is not None:
        writer.close()
    return out_dir / "best.pt"


# 五个输入均为标量；返回车辆矩形四个角点，形状 [4,2]，每行为 (x,y)。
def footprint_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)  # 标量。
    local = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                      [-length / 2, width / 2], [-length / 2, -width / 2]], dtype=np.float64)  # [4,2]。
    return local @ np.array([[c, -s], [s, c]]).T + np.array([x, y])  # [4,2]@[2,2]+[2]→[4,2]。


# 输入 corners=[4,2]（也兼容任意 N 个角点的 [N,2]）；输出二值栅格 mask=[100,100]。
def polygon_to_grid(corners: np.ndarray, cfg: Config) -> np.ndarray:
    pixel_size = cfg.bev_pixel_size / cfg.bev_map_stride  # 标量 0.4/4=0.1 米/像素。
    col = (corners[:, 1] - cfg.pc_y_min) / pixel_size  # [N]。
    row = (corners[:, 0] - cfg.pc_x_min) / pixel_size  # [N]。
    points = np.stack([col, row], axis=-1).reshape(-1, 1, 2).astype(np.int32)  # [N,2]→[N,1,2]，OpenCV 多边形格式。
    mask = np.zeros(cfg.bev_map_size, dtype=np.uint8)  # [100,100]。
    cv2.fillConvexPoly(mask, points, 1)  # 原地填充，形状不变。
    return mask  # [100,100]。


# 输入 boxes=[N,7]（本数据 N=256）、valid=[N]；输出所有有效 box 的并集 [100,100]。
def boxes_occupancy(boxes: np.ndarray, valid: np.ndarray, cfg: Config) -> np.ndarray:
    occupancy = np.zeros(cfg.bev_map_size, dtype=np.uint8)  # [100,100]。
    for box, is_valid in zip(boxes, valid):  # box=[7]，is_valid=标量。
        if not is_valid:
            continue
        x, y, yaw = float(box[0]), float(box[1]), float(box[6])  # 标量。
        occupancy |= polygon_to_grid(footprint_corners(
            x, y, yaw, float(box[3]), float(box[4])), cfg)  # corners [4,2]→mask [100,100]，按位或。
    return occupancy  # [100,100]。


# 输入 future_boxes=[8,256,7]、future_valid=[8,256]；输出 list 长度8，每项 [100,100]。
def step_occupancies(future_boxes: np.ndarray, future_valid: np.ndarray,
                     cfg: Config) -> list[np.ndarray]:
    return [boxes_occupancy(future_boxes[k], future_valid[k], cfg) for k in range(NUM_FUTURE)]  # 每项输入 [256,7]/[256]。


# 输入 trajectory/gt=[8,3]，future_boxes=[8,256,7]，future_valid=[8,256]，bev_map=[100,100]。
# 输出 col/lane/prog/comf/ade 五个 Python float 标量。
def trajectory_terms(trajectory: np.ndarray, future_boxes: np.ndarray,
                     future_valid: np.ndarray, bev_map: np.ndarray, gt: np.ndarray,
                     cfg: Config, occupancies: Optional[list[np.ndarray]] = None) -> dict[str, float]:
    occupancies = occupancies or step_occupancies(future_boxes, future_valid, cfg)  # list[8]，每项 [100,100]。
    collision = False
    for k in range(NUM_FUTURE):
        x, y, yaw = trajectory[k]  # 输入切片 [3]，拆成3个标量。
        ego = polygon_to_grid(footprint_corners(
            float(x), float(y), float(yaw), cfg.ego_len + 2 * cfg.col_margin,
            cfg.ego_wid + 2 * cfg.col_margin), cfg)  # [4,2]→[100,100]。
        if (ego & occupancies[k]).any():  # 两张 [100,100] 按位与，再聚合成标量 bool。
            collision = True
            break
    pixel_size = cfg.bev_pixel_size / cfg.bev_map_stride  # 标量 0.1。
    rows = ((trajectory[:, 0] - cfg.pc_x_min) / pixel_size).astype(np.int64)  # [8]。
    cols = ((trajectory[:, 1] - cfg.pc_y_min) / pixel_size).astype(np.int64)  # [8]。
    height, width = cfg.bev_map_size  # 标量 100、100。
    in_grid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)  # 四个 [8]→[8] bool。
    drivable = np.zeros(NUM_FUTURE, dtype=bool)  # [8]。
    for k in range(NUM_FUTURE):
        if in_grid[k]:  # 标量 bool。
            drivable[k] = bev_map[rows[k], cols[k]] in (1, 2)  # 地图索引得标量。
    lane = float(drivable.mean())  # [8]→标量。
    progress = float(np.clip(trajectory[-1, 0] / 20.0, 0.0, 1.0))  # 标量。
    delta = normalize_angle(np.diff(trajectory[:, 2]))  # 航向 [8]→diff [7]→[7]。
    second_delta = np.abs(normalize_angle(np.diff(delta)))  # [7]→diff [6]→[6]。
    comfort = float(np.exp(-second_delta.mean()))  # [6]→标量。
    ade = float(np.linalg.norm(trajectory[:, :2] - gt[:, :2], axis=-1).mean())  # [8,2] 差→[8] 距离→标量。
    return {"col": float(collision), "lane": lane, "prog": progress,
            "comf": comfort, "ade": ade}  # 所有值均为标量。


# 输入 sampled=[B,S,8,3]；future_boxes=[B,8,256,7]、future_valid=[B,8,256]、
# bev_map=[B,100,100]、gt=[B,8,3]。S 可为 GRPO 的8个样本或评估时的1个选择。
# 返回 rewards=[B,S]；occupancies 若提供，结构为 list[B][8]，最内层 [100,100]。
def compute_rewards(sampled: np.ndarray, future_boxes: np.ndarray,
                    future_valid: np.ndarray, bev_map: np.ndarray,
                    gt: np.ndarray, cfg: Config,
                    occupancies: Optional[list[list[np.ndarray]]] = None) -> np.ndarray:
    batch, count = sampled.shape[:2]  # 标量 B、S。
    rewards = np.zeros((batch, count), dtype=np.float32)  # [B,S]。
    for b in range(batch):
        occ = occupancies[b] if occupancies is not None else step_occupancies(
            future_boxes[b], future_valid[b], cfg)  # list[8]，每项 [100,100]。
        for i in range(count):
            terms = trajectory_terms(sampled[b, i], future_boxes[b], future_valid[b],
                                     bev_map[b], gt[b], cfg, occ)  # sampled[b,i]=[8,3]，输出标量字典。
            no_collision = 1.0 - terms["col"]  # 标量。
            rewards[b, i] = no_collision * (
                cfg.w_r_lane * terms["lane"] + cfg.w_r_prog * terms["prog"]
                + cfg.w_r_comf * terms["comf"]) + cfg.w_r_gt * math.exp(-terms["ade"] / 2.0)  # 标量赋值。
    return rewards  # [B,S]。


# 输入 batch['future_boxes']=[B,8,256,7]、batch['future_valid']=[B,8,256]。
# 输出 list[B][8]，每个元素是 [100,100] 的 uint8 占用图。
def batch_occupancies(batch: dict, cfg: Config) -> list[list[np.ndarray]]:
    boxes = batch["future_boxes"].detach().cpu().numpy()  # [B,8,256,7]。
    valid = batch["future_valid"].detach().cpu().numpy()  # [B,8,256]。
    return [step_occupancies(boxes[b], valid[b], cfg) for b in range(boxes.shape[0])]  # 每次输入 [8,256,7]/[8,256]。


# 输入为标量配置与路径；返回 best.pt 路径。核心采样张量维度为 [B,S,8,3]，本配置 S=8。
def train_grpo(cfg: Config, weights_path: str, cache_root: Path, out_dir: Path,
               init_from: Path, epochs: int, device: torch.device,
               limit_batches: int, use_tb: bool, tb_dir: Optional[Path] = None) -> Path:
    if cfg.grpo_samples < 2 or cfg.grpo_samples > cfg.num_proposals:
        raise ValueError("grpo_samples must be in [2, num_proposals]")
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if use_tb:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(tb_dir if tb_dir is not None else out_dir / "tb"))
    train_loader = make_loader(cache_root, cfg, "train", True, drop_last=True)  # 每批 img_cur [B,4,3,H,W]。
    val_loader = make_loader(cache_root, cfg, "val", False, required=True)
    if len(train_loader) == 0:
        raise RuntimeError("GRPO requires at least one full training batch")
    model = CoreDriveModel(cfg, weights_path).to(device)
    load_checkpoint(init_from, model)  # SFT checkpoint 参数与模型逐一同形。
    trainable = model.set_grpo_trainable()  # 标量，本次约 1.79M。
    reference = copy.deepcopy(model.planner).eval()  # 与 planner 结构、参数形状完全相同。
    for parameter in reference.parameters():
        parameter.requires_grad = False
    parameters = [p for p in model.parameters() if p.requires_grad]  # list[Tensor]，梯度与各参数同形。
    optimizer = torch.optim.AdamW(parameters, lr=cfg.grpo_lr, weight_decay=cfg.weight_decay)
    n_batches = min(limit_batches, len(train_loader)) if limit_batches else len(train_loader)  # 标量 micro-batch 数。
    steps_per_epoch = math.ceil(n_batches / cfg.grad_accum)  # 标量，本次 1250。
    scheduler = WarmupCosine(optimizer, steps_per_epoch * epochs,
                             max(1, int(steps_per_epoch * epochs * cfg.warmup_ratio)), cfg.grpo_lr)
    print(f"GRPO trainable={trainable / 1e6:.2f}M tau={cfg.grpo_temperature} "
          f"samples={cfg.grpo_samples} beta={cfg.grpo_beta}", flush=True)

    # 输入 batch 见 Dataset；输出 current=[B,64,256]、history=[B,48,256]，均无梯度。
    def encode(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad(), autocast_context(device, cfg.amp):
            return model.encode_batch(batch)

    # 输入 batch；输出三元组 scores=[B,64]、proposals=[B,64,8,3]、reference_scores=[B,64]。
    def forward_pair(batch: dict):
        was_training = model.training
        model.eval()
        try:
            current, history = encode(batch)  # [B,64,256]、[B,48,256]。
            args = (current, history, batch["ego_status"], batch["ego_motion"], batch["frame_dt"])
            # args 后三项分别为 [B,4,11]、[B,4,3]、[B,4]。
            with autocast_context(device, cfg.amp):
                pred = model.planner(*args)  # scores [B,64]，最终 proposals [B,64,8,3]。
            with torch.no_grad(), autocast_context(device, cfg.amp):
                ref = reference(*args)  # 与 pred 同形，但不构建梯度图。
            return (pred["proposal_scores"].float(), pred["proposal_list"][-1].float(),
                    ref["proposal_scores"].float())  # [B,64]、[B,64,8,3]、[B,64]，float 不改形状。
        finally:
            model.train(was_training)

    best = -float("inf")
    history = []  # list[dict[str,float]]，每 epoch 一条标量记录。
    global_step = 0
    for epoch in range(epochs):
        # 以下累计器均为 Python float/int 标量。
        loss_sum = 0.0
        reward_sum = 0.0
        kl_sum = 0.0
        count = 0
        micro = 0
        micro_loss_sum = 0.0
        micro_reward_sum = 0.0
        micro_kl_sum = 0.0
        optimizer_steps = 0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_last = 0.0
        started = time.time()
        for i, original in enumerate(train_loader):
            if limit_batches and i >= limit_batches:
                break
            batch = move_batch(original, device)  # img_cur [B,4,3,384,640]，traj [B,8,3]。
            scores, proposals, reference_scores = forward_pair(batch)  # [B,64]、[B,64,8,3]、[B,64]。
            temperature = cfg.grpo_temperature  # 标量 tau=0.5。
            policy = torch.softmax(scores / temperature, dim=-1)  # [B,64]，每行和为1。
            reference_policy = torch.softmax(reference_scores / temperature, dim=-1)  # [B,64]。
            indices = torch.multinomial(policy, cfg.grpo_samples, replacement=False)  # [B,S=8]，64 提案中无放回采样。
            selected_probability = policy.gather(1, indices)  # [B,64] 按 [B,8] 索引→[B,8]。
            log_probability = torch.log(selected_probability + 1e-8)  # [B,8]。
            previous = torch.cumsum(selected_probability, dim=1) - selected_probability  # [B,8]，前面样本概率和。
            log_probability = log_probability - torch.log((1.0 - previous).clamp_min(1e-6))  # [B,8]。
            # indices [B,8]→[B,8,1,1]→expand [B,8,8,3]；在 proposals 的64提案维 gather。
            sampled = proposals.gather(1, indices[:, :, None, None].expand(-1, -1, NUM_FUTURE, 3))  # [B,S=8,T=8,3]。
            occupancies = batch_occupancies(batch, cfg)  # list[B][8]，每项 [100,100]。
            rewards = compute_rewards(
                sampled.detach().cpu().numpy(), batch["future_boxes"].cpu().numpy(),
                batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
                batch["traj"].cpu().numpy(), cfg, occupancies)  # 输入 [B,8,8,3]，输出 numpy [B,8]。
            reward = torch.from_numpy(rewards).to(device)  # tensor [B,8]。
            # reward.mean/std 均为 [B,1]，广播回 [B,8]；advantage=[B,8]。
            advantage = (reward - reward.mean(dim=1, keepdim=True)) / (
                reward.std(dim=1, keepdim=True) + 1e-8)
            # policy/reference_policy 均 [B,64]；逐提案乘积 [B,64]→sum [B]→mean 标量 kl。
            kl = (policy * (torch.log(policy + 1e-8)
                            - torch.log(reference_policy + 1e-8))).sum(-1).mean()
            loss = -(advantage * log_probability).mean() + cfg.grpo_beta * kl  # 两个 [B,8] 乘积→标量 loss。
            loss.backward()  # 标量反向传播；parameter.grad 与 parameter 同形。
            loss_value = float(loss.detach())  # 标量。
            reward_value = float(reward.mean().detach())  # [B,8]→标量。
            kl_value = float(kl.detach())  # 标量。
            micro_loss_sum += loss_value
            micro_reward_sum += reward_value
            micro_kl_sum += kl_value
            micro += 1
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == n_batches:
                update_loss = micro_loss_sum / micro  # 标量 micro-batch 均值。
                update_reward = micro_reward_sum / micro
                update_kl = micro_kl_sum / micro
                if micro > 1:
                    for parameter in parameters:
                        if parameter.grad is not None:
                            parameter.grad.div_(micro)  # 梯度形状不变。
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))  # 标量总 L2 范数。
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr = scheduler.step()  # 标量。
                optimizer_steps += 1
                grad_norm_sum += grad_norm
                grad_norm_max = max(grad_norm_max, grad_norm)
                grad_norm_last = grad_norm
                if writer is not None:
                    step = global_step + optimizer_steps
                    writer.add_scalar("step/loss", update_loss, step)  # 所有 TensorBoard value 均为标量。
                    writer.add_scalar("step/reward", update_reward, step)
                    writer.add_scalar("step/kl", update_kl, step)
                    writer.add_scalar("step/grad_norm", grad_norm, step)
                    writer.add_scalar("step/lr", lr, step)
                micro = 0
                micro_loss_sum = 0.0
                micro_reward_sum = 0.0
                micro_kl_sum = 0.0
            batch_size = batch["traj"].shape[0]  # 标量 B。
            count += batch_size
            loss_sum += loss_value * batch_size
            reward_sum += reward_value * batch_size
            kl_sum += kl_value * batch_size
        train_metrics = {  # dict[str,float]，所有值均为标量。
            "loss": loss_sum / max(1, count),
            "reward": reward_sum / max(1, count),
            "kl": kl_sum / max(1, count),
            "grad_norm": grad_norm_sum / max(1, optimizer_steps),
            "grad_norm_max": grad_norm_max,
            "grad_norm_last": grad_norm_last,
            "optimizer_steps": float(optimizer_steps),
            "sec": time.time() - started,
        }
        global_step += optimizer_steps
        val_metrics = evaluate_selection(model, reference, val_loader, cfg, device, limit_batches)  # dict[str,float]。
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
                        **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(f"GRPO epoch={epoch:03d} loss={train_metrics['loss']:.4f} "
              f"reward={train_metrics['reward']:.4f} kl={train_metrics['kl']:.6f} "
              f"gnorm={train_metrics['grad_norm']:.4f} "
              f"val_reward={val_metrics['mean_reward']:.4f} "
              f"sft_reward={val_metrics['sft_reward']:.4f} val_ade={val_metrics['ade']:.4f}", flush=True)
        if writer is not None:
            for key, value in train_metrics.items():
                if key != "sec":
                    writer.add_scalar(f"train/{key}", value, epoch)  # 标量。
            for key, value in val_metrics.items():
                writer.add_scalar(f"val/{key}", value, epoch)
            writer.flush()
        save_checkpoint(out_dir / "last.pt", model, cfg, epoch)
        if val_metrics["mean_reward"] > best:
            best = val_metrics["mean_reward"]
            save_checkpoint(out_dir / "best.pt", model, cfg, epoch)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    if writer is not None:
        writer.close()
    return out_dir / "best.pt"


@torch.no_grad()
# 输入 loader 每批维度同 Dataset；输出 dict[str,float]，比较当前策略与 reference 的标量指标。
def evaluate_selection(model: CoreDriveModel, reference: ProposalPlanner,
                       loader: DataLoader, cfg: Config, device: torch.device,
                       limit_batches: int = 0) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums = {}
    count = 0
    for i, original in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        batch = move_batch(original, device)  # img_cur [B,4,3,H,W]。
        with autocast_context(device, cfg.amp):
            current, history = model.encode_batch(batch)  # [B,64,256]、[B,48,256]。
            args = (current, history, batch["ego_status"], batch["ego_motion"], batch["frame_dt"])
            # args 后三项 [B,4,11]、[B,4,3]、[B,4]。
            pred = model.planner(*args)  # scores [B,64]，最终 proposals [B,64,8,3]。
            ref = reference(*args)  # 与 pred 同形。
        proposals = pred["proposal_list"][-1].float()  # [B,64,8,3]。
        selected = pred["proposal_scores"].float().argmax(1)  # [B,64]→[B]。
        selected_ref = ref["proposal_scores"].float().argmax(1)  # [B,64]→[B]。
        # arange 与 selected 都 [B]，逐样本索引 [B,64,8,3]→[B,8,3]。
        trajectory = proposals[torch.arange(proposals.shape[0], device=device), selected]
        trajectory_ref = proposals[torch.arange(proposals.shape[0], device=device), selected_ref]  # [B,8,3]。
        occ = batch_occupancies(batch, cfg)  # list[B][8]，每项 [100,100]。
        rewards = compute_rewards(
            trajectory[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg, occ)[:, 0]  # 输入 [B,1,8,3]，compute 输出 [B,1]→[B]。
        rewards_ref = compute_rewards(
            trajectory_ref[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg, occ)[:, 0]  # [B,1]→[B]。
        boxes = batch["future_boxes"].cpu().numpy()  # [B,8,256,7]。
        valid = batch["future_valid"].cpu().numpy()  # [B,8,256]。
        maps = batch["bev_map"].cpu().numpy()  # [B,100,100]。
        gt = batch["traj"].cpu().numpy()  # [B,8,3]。
        for b in range(proposals.shape[0]):
            terms = trajectory_terms(trajectory[b].cpu().numpy(), boxes[b], valid[b],
                                     maps[b], gt[b], cfg, occ[b])  # 输入 [8,3] 等，输出标量字典。
            terms_ref = trajectory_terms(trajectory_ref[b].cpu().numpy(), boxes[b], valid[b],
                                         maps[b], gt[b], cfg, occ[b])
            values = {"mean_reward": rewards[b], "sft_reward": rewards_ref[b],
                      "col_rate": terms["col"], "sft_col_rate": terms_ref["col"],
                      "lane_rate": terms["lane"], "sft_lane_rate": terms_ref["lane"],
                      "prog": terms["prog"], "sft_prog": terms_ref["prog"],
                      "ade": terms["ade"], "sft_ade": terms_ref["ade"]}  # 每项都是标量。
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + float(value)
            count += 1
    model.train(was_training)
    if count == 0:
        raise RuntimeError("empty GRPO validation")
    return {key: value / count for key, value in sums.items()}  # 标量样本均值。


@torch.no_grad()
# 输入 loader 每批维度同 Dataset；输出 SFT loss、轨迹误差及 rule_reward 等标量均值。
def evaluate_model(model: CoreDriveModel, loader: DataLoader, cfg: Config,
                   device: torch.device, limit_batches: int = 0) -> dict[str, float]:
    model.eval()
    sums = {}
    count = 0
    for i, original in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        batch = move_batch(original, device)  # img_cur [B,4,3,H,W]，traj [B,8,3]。
        with autocast_context(device, cfg.amp):
            pred = model(batch)  # trajectory [B,8,3]，scores [B,64]。
            losses = compute_sft_losses(pred, batch, cfg)  # dict[str,标量tensor]。
        trajectory = pred["trajectory"].float()  # [B,8,3]。
        occ = batch_occupancies(batch, cfg)  # list[B][8]，每项 [100,100]。
        rewards = compute_rewards(
            trajectory[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg, occ)[:, 0]  # [B,1,8,3]→[B,1]→[B]。
        losses["rule_reward"] = torch.from_numpy(rewards).to(device).mean()  # [B]→标量 tensor。
        # 与 test/test.py 保持同一测试集评估口径；以下仅在 eval 阶段执行，不参与 SFT/GRPO 训练。
        boxes = batch["future_boxes"].cpu().numpy()  # [B,8,256,7]。
        valid = batch["future_valid"].cpu().numpy()  # [B,8,256]。
        maps = batch["bev_map"].cpu().numpy()  # [B,100,100]。
        gt = batch["traj"].cpu().numpy()  # [B,8,3]。
        terms = [trajectory_terms(trajectory[b].cpu().numpy(), boxes[b], valid[b],
                                  maps[b], gt[b], cfg, occ[b]) for b in range(trajectory.shape[0])]  # list[B]，每项标量字典。
        for source, target in (("col", "col_rate"), ("lane", "lane_rate"),
                               ("prog", "prog"), ("comf", "comfort")):
            losses[target] = torch.tensor(np.mean([row[source] for row in terms]), device=device)  # list[B]→标量 tensor。
        batch_size = batch["traj"].shape[0]  # 标量 B。
        count += batch_size
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value) * batch_size  # 标量 loss 按 B 加权。
    if count == 0:
        raise RuntimeError("empty evaluation")
    return {key: value / count for key, value in sums.items()}  # 标量样本均值。


# 输入/输出均为命令行标量参数；无 tensor。--image-size 是长度2列表 [W,H]=[640,384]，不是图像张量。
def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, nargs=2, default=[640, 384])  # [W,H]，将产生图像 [B,C,3,H,W]。
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bezier-ctrl", type=int, default=5)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--score-listwise", action="store_true")
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")


# 输入 argparse 标量；输出 Config 标量配置。W=image_size[0]=640，H=image_size[1]=384。
def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        image_w=args.image_size[0], image_h=args.image_size[1], seed=args.seed,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        num_workers=args.workers, bezier_n_ctrl=args.bezier_ctrl, topk=args.topk,
        score_listwise=args.score_listwise, amp=not args.no_amp,
        lr=getattr(args, "lr", 2.5e-4), grpo_lr=getattr(args, "grpo_lr", 1e-4),
        grpo_temperature=getattr(args, "temperature", 0.5),
        grpo_samples=getattr(args, "samples", 8), grpo_beta=getattr(args, "beta", 0.5),
    )


# 输入设备名字符串，输出 torch.device 标量对象；不涉及 tensor 维度。
def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    return device


# 命令行主入口；无 tensor 返回值，各命令输出见上方训练/评估函数注释。
def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    sft = commands.add_parser("sft")
    add_common_arguments(sft)
    sft.add_argument("--out-dir", required=True)
    sft.add_argument("--tb-dir")
    sft.add_argument("--init-from")
    sft.add_argument("--epochs", type=int, default=50)
    sft.add_argument("--lr", type=float, default=2.5e-4)
    sft.add_argument("--eval-every", type=int, default=2)
    sft.add_argument("--patience", type=int, default=6)
    sft.add_argument("--no-tb", action="store_true")
    grpo = commands.add_parser("grpo")
    add_common_arguments(grpo)
    grpo.add_argument("--out-dir", required=True)
    grpo.add_argument("--tb-dir")
    grpo.add_argument("--init-from", required=True)
    grpo.add_argument("--epochs", type=int, default=8)
    grpo.add_argument("--grpo-lr", type=float, default=1e-4)
    grpo.add_argument("--temperature", type=float, default=0.5)
    grpo.add_argument("--samples", type=int, default=8)
    grpo.add_argument("--beta", type=float, default=0.5)
    grpo.add_argument("--no-tb", action="store_true")
    evaluate = commands.add_parser("eval")
    add_common_arguments(evaluate)
    evaluate.add_argument("--init-from", required=True)
    evaluate.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()
    seed_everything(args.seed)
    cfg = config_from_args(args)
    device = resolve_device(args.device)
    if args.command == "sft":
        result = train_sft(
            cfg, args.weights, Path(args.cache_root), Path(args.out_dir),
            Path(args.init_from) if args.init_from else None, args.epochs, device,
            args.eval_every, args.patience, args.limit_batches, not args.no_tb,
            Path(args.tb_dir) if args.tb_dir else None)
        print(result)
    elif args.command == "grpo":
        result = train_grpo(
            cfg, args.weights, Path(args.cache_root), Path(args.out_dir),
            Path(args.init_from), args.epochs, device, args.limit_batches, not args.no_tb,
            Path(args.tb_dir) if args.tb_dir else None)
        print(result)
    else:
        model = CoreDriveModel(cfg, args.weights).to(device)  # 输入图像最终为 [B,4,3,H,W]。
        load_checkpoint(Path(args.init_from), model)  # checkpoint 参数与模型同形。
        loader = make_loader(Path(args.cache_root), cfg, args.split, False, required=True)  # batch 维度见 Dataset。
        metrics = evaluate_model(model, loader, cfg, device, args.limit_batches)  # dict[str,float] 标量指标。
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()