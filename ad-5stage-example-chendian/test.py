"""Optimized-only driving model: learned speed profiles, Safety, Nudge, and GRPO.

The main/time baseline and legacy fixed-speed arc_speed branches are intentionally absent.
"""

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

NUM_HISTORY = 4
NUM_FUTURE = 8
CAMS_CURRENT = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Config:
    image_w: int = 640
    image_h: int = 384
    seed: int = 0
    d_model: int = 256
    lora_rank: int = 64
    num_scene_tokens: int = 16
    planner_heads: int = 8
    num_proposals: int = 64
    decoder_layers: int = 4
    scorer_layers: int = 2
    bezier_n_ctrl: int = 5
    path_samples: int = 16
    future_dt: float = 0.5
    max_speed: float = 15.0
    max_accel: float = 2.5
    max_decel: float = 4.0
    max_lat_acc: float = 1.5
    max_curvature: float = 0.2
    dynamic_score_weight: float = 0.5
    topk: int = 5
    topk_decay: float = 0.5
    planner_score_detach: bool = True
    score_listwise: bool = False
    score_listwise_temp: float = 0.1
    w_score_listwise: float = 0.5
    w_traj: float = 1.0
    w_geo: float = 0.25
    w_speed: float = 0.1
    w_dynamic: float = 0.05
    w_score: float = 0.5
    use_safety: bool = True
    w_safety: float = 1.0
    safety_score_weight: float = 1.0
    safety_threshold: float = 0.5
    collision_boundary: float = 0.1
    safe_boundary: float = 1.0
    use_nudge: bool = True
    w_nudge: float = 0.2
    nudge_prefix: int = 4
    nudge_speed_max: float = 1.0
    nudge_curvature_max: float = 0.05
    nudge_lat_acc_max: float = 1.5
    nudge_speed_ramp: float = 1.1
    nudge_curvature_horizon: float = 1.5
    nudge_l2_v: float = 0.05
    nudge_l2_k: float = 0.125
    nudge_improve_margin: float = 0.02
    batch_size: int = 2
    grad_accum: int = 4
    lr: float = 2.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    sft_select_metric: str = "loss"
    grpo_select_metric: str = "constrained"
    grpo_reward_tolerance: float = 0.01
    grpo_collision_tolerance: float = 0.0
    num_workers: int = 4
    amp: bool = True
    grpo_temperature: float = 0.5
    grpo_samples: int = 8
    grpo_beta: float = 0.5
    grpo_lr: float = 1e-4
    w_r_lane: float = 1.0
    w_r_prog: float = 0.5
    w_r_comf: float = 0.2
    w_r_gt: float = 0.3
    pc_x_min: float = -10.0
    pc_x_max: float = 40.0
    pc_y_min: float = -25.0
    pc_y_max: float = 25.0
    bev_grid: int = 50
    bev_map_stride: int = 2
    ego_len: float = 4.9
    ego_wid: float = 2.3
    col_margin: float = 0.3

    @property
    def bev_pixel_size(self) -> float:
        return (self.pc_x_max - self.pc_x_min) / self.bev_grid

    @property
    def bev_map_size(self) -> tuple[int, int]:
        size = self.bev_grid * self.bev_map_stride
        return size, size


def normalize_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def sinusoidal_dt(dt_seconds: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(
        half, device=dt_seconds.device, dtype=torch.float32) / half)
    args = dt_seconds[..., None].float() * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def bernstein_matrices(n_ctrl: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    degree = n_ctrl - 1
    t = (np.arange(steps, dtype=np.float64) + 1.0) / steps
    basis = np.zeros((steps, n_ctrl), dtype=np.float64)
    derivative = np.zeros((steps, n_ctrl), dtype=np.float64)
    for j in range(n_ctrl):
        basis[:, j] = math.comb(degree, j) * (1.0 - t) ** (degree - j) * t ** j
    for j in range(degree):
        b = math.comb(degree - 1, j) * (1.0 - t) ** (degree - 1 - j) * t ** j
        derivative[:, j] -= degree * b
        derivative[:, j + 1] += degree * b
    return basis.astype(np.float32), derivative.astype(np.float32)


def path_cumulative(xy: torch.Tensor) -> torch.Tensor:
    origin = xy.new_zeros(*xy.shape[:-2], 1, 2)
    points = torch.cat([origin, xy], dim=-2)
    segments = torch.linalg.norm(points[..., 1:, :] - points[..., :-1, :], dim=-1)
    return torch.cat([xy.new_zeros(*xy.shape[:-2], 1), segments.cumsum(dim=-1)], dim=-1)


def interpolate_polyline(xy: torch.Tensor, yaw: torch.Tensor, queries: torch.Tensor,
                         extrapolate: bool = False) -> torch.Tensor:
    batch, count = xy.shape[:2]
    if xy.shape[-1] != 2 or yaw.shape != (batch, count):
        raise ValueError("invalid polyline")
    origin = xy.new_zeros(batch, 1, 2)
    points = torch.cat([origin, xy], dim=1)
    cumulative = path_cumulative(xy)
    total = cumulative[:, -1:]
    clamped = queries.clamp_min(0.0)
    core = torch.minimum(clamped, total)
    indices = torch.searchsorted(cumulative.contiguous(), core.contiguous(), right=True)
    indices = indices.clamp(min=1, max=count)
    lower = indices - 1

    def gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return values.gather(1, index)

    s0 = gather(cumulative, lower)
    s1 = gather(cumulative, indices)
    p0 = points.gather(1, lower[..., None].expand(-1, -1, 2))
    p1 = points.gather(1, indices[..., None].expand(-1, -1, 2))
    y0 = gather(torch.cat([yaw.new_zeros(batch, 1), yaw], dim=1), lower)
    y1 = gather(torch.cat([yaw.new_zeros(batch, 1), yaw], dim=1), indices)
    weight = ((core - s0) / (s1 - s0).clamp_min(1e-6)).clamp(0.0, 1.0)
    position = p0 + weight[..., None] * (p1 - p0)
    delta = torch.atan2(torch.sin(y1 - y0), torch.cos(y1 - y0))
    heading = y0 + weight * delta
    if extrapolate:
        tangent = points[:, -1] - points[:, -2]
        tangent = tangent / torch.linalg.norm(tangent, dim=-1, keepdim=True).clamp_min(1e-6)
        position = position + (clamped - total).clamp_min(0.0)[..., None] * tangent[:, None]
    heading = torch.atan2(torch.sin(heading), torch.cos(heading))
    return torch.cat([position, heading[..., None]], dim=-1)


def apply_nudge(trajectory: torch.Tensor, action: torch.Tensor, cfg: Config) -> torch.Tensor:
    if trajectory.ndim != 3 or trajectory.shape[-2:] != (NUM_FUTURE, 3):
        raise ValueError("invalid nudge trajectory")
    batch = trajectory.shape[0]
    times = torch.arange(1, NUM_FUTURE + 1, device=trajectory.device,
                         dtype=trajectory.dtype) * cfg.future_dt
    base_cumulative = path_cumulative(trajectory[..., :2])[:, 1:]
    points = torch.cat([trajectory.new_zeros(batch, 1, 2), trajectory[..., :2]], dim=1)
    base_speed = torch.linalg.norm(points[:, 1:] - points[:, :-1], dim=-1) / cfg.future_dt
    speed_action = action[:, :1].clamp(-1.0, 1.0) * cfg.nudge_speed_max
    ramp = (times / max(cfg.nudge_speed_ramp, 1e-3)).clamp(max=1.0)
    delta_speed = speed_action * ramp[None]
    shifted = base_cumulative + (delta_speed * cfg.future_dt).cumsum(dim=1)
    shifted = shifted.clamp_min(0.0).cummax(dim=1).values
    retimed = interpolate_polyline(trajectory[..., :2], trajectory[..., 2], shifted, True)
    speed = (base_speed + delta_speed).clamp_min(0.0)
    points = torch.cat([trajectory.new_zeros(batch, 1, 2), retimed[..., :2]], dim=1)
    distance = torch.linalg.norm(points[:, 1:] - points[:, :-1], dim=-1)
    curvature_action = action[:, 1:].clamp(-1.0, 1.0) * cfg.nudge_curvature_max
    curvature_limit = cfg.nudge_lat_acc_max / speed.square().clamp_min(0.25)
    curvature = torch.maximum(torch.minimum(curvature_action, curvature_limit), -curvature_limit)
    curvature = curvature * (times[None] <= cfg.nudge_curvature_horizon).to(trajectory.dtype)
    rotation = (curvature * distance).cumsum(dim=1)
    cosine, sine = rotation.cos(), rotation.sin()
    x, y = retimed[..., 0], retimed[..., 1]
    position = torch.stack([cosine * x - sine * y, sine * x + cosine * y], dim=-1)
    heading = retimed[..., 2] + rotation
    heading = torch.atan2(heading.sin(), heading.cos())
    return torch.cat([position, heading[..., None]], dim=-1)


def collision_safety_targets(trajectories: torch.Tensor, future_boxes: torch.Tensor,
                             future_valid: torch.Tensor, cfg: Config) -> torch.Tensor:
    if trajectories.ndim != 4 or trajectories.shape[-2:] != (NUM_FUTURE, 3):
        raise ValueError("invalid safety trajectory batch")
    with torch.no_grad():
        trajectories = trajectories.float()
        boxes = future_boxes.float()
        valid = future_valid.bool()
        ego_xy = trajectories[..., :2][:, :, :, None, :]
        actor_xy = boxes[:, None, :, :, :2]
        relative = actor_xy - ego_xy
        ego_yaw = trajectories[..., 2][:, :, :, None]
        actor_yaw = boxes[:, None, :, :, 6]
        ego_forward = torch.stack([ego_yaw.cos(), ego_yaw.sin()], dim=-1)
        ego_right = torch.stack([-ego_yaw.sin(), ego_yaw.cos()], dim=-1)
        actor_forward = torch.stack([actor_yaw.cos(), actor_yaw.sin()], dim=-1)
        actor_right = torch.stack([-actor_yaw.sin(), actor_yaw.cos()], dim=-1)
        ego_half = torch.tensor([cfg.ego_len * 0.5 + cfg.col_margin,
                                 cfg.ego_wid * 0.5 + cfg.col_margin],
                                device=trajectories.device)
        actor_half = boxes[:, None, :, :, 3:5].abs() * 0.5
        axes = (ego_forward, ego_right, actor_forward, actor_right)
        separated = torch.zeros_like(relative[..., 0], dtype=torch.bool)
        for axis in axes:
            ego_radius = (ego_half[0] * (axis * ego_forward).sum(-1).abs()
                          + ego_half[1] * (axis * ego_right).sum(-1).abs())
            actor_radius = (actor_half[..., 0] * (axis * actor_forward).sum(-1).abs()
                            + actor_half[..., 1] * (axis * actor_right).sum(-1).abs())
            separated |= (relative * axis).sum(-1).abs() > ego_radius + actor_radius
        collision = (~separated & valid[:, None, :, :]).any(dim=(-1, -2))
        distance = torch.linalg.norm(relative, dim=-1)
        direction = relative / distance[..., None].clamp_min(1e-6)
        ego_radius = (ego_half[0] * (direction * ego_forward).sum(-1).abs()
                      + ego_half[1] * (direction * ego_right).sum(-1).abs())
        actor_radius = (actor_half[..., 0] * (direction * actor_forward).sum(-1).abs()
                        + actor_half[..., 1] * (direction * actor_right).sum(-1).abs())
        clearance = distance - ego_radius - actor_radius
        clearance = clearance.masked_fill(~valid[:, None, :, :], float("inf"))
        clearance = clearance.amin(dim=(-1, -2))
        scale = max(cfg.safe_boundary - cfg.collision_boundary, 1e-6)
        target = ((clearance - cfg.collision_boundary) / scale).clamp(0.0, 1.0)
        target = torch.where(torch.isfinite(target), target, target.new_ones(()))
        return torch.where(collision, target.new_zeros(()), target).detach()


def kinematic_violation(trajectories: torch.Tensor, cfg: Config,
                        initial_speed: Optional[torch.Tensor] = None) -> torch.Tensor:
    points = torch.cat([trajectories.new_zeros(*trajectories.shape[:-2], 1, 2),
                        trajectories[..., :2]], dim=-2)
    distance = torch.linalg.norm(points[..., 1:, :] - points[..., :-1, :], dim=-1)
    speed = distance / cfg.future_dt
    previous_first = (speed[..., :1] if initial_speed is None else
                      initial_speed.to(speed.dtype).reshape(
                          initial_speed.shape[0], *([1] * (speed.ndim - 1))
                      ).expand_as(speed[..., :1]))
    previous = torch.cat([previous_first, speed[..., :-1]], dim=-1)
    acceleration = (speed - previous) / cfg.future_dt
    yaw = trajectories[..., 2]
    yaw_previous = torch.cat([yaw.new_zeros(*yaw.shape[:-1], 1), yaw[..., :-1]], dim=-1)
    delta_yaw = torch.atan2((yaw - yaw_previous).sin(), (yaw - yaw_previous).cos())
    delta_yaw = delta_yaw * (distance > 1e-3).to(distance.dtype)
    curvature = delta_yaw / distance.clamp_min(0.05)
    lateral = speed.square() * curvature.abs()
    violations = torch.stack([
        F.relu(acceleration - cfg.max_accel) / cfg.max_accel,
        F.relu(-acceleration - cfg.max_decel) / cfg.max_decel,
        F.relu(lateral - cfg.max_lat_acc) / cfg.max_lat_acc,
        F.relu(curvature.abs() - cfg.max_curvature) / cfg.max_curvature,
    ], dim=-1)
    return violations.amax(dim=(-1, -2)).clamp(max=10.0)


def ego_speed_from_status(ego_status: torch.Tensor, cfg: Config) -> torch.Tensor:
    return torch.linalg.norm(ego_status[:, -1, 3:5].float(), dim=-1).clamp(0.0, cfg.max_speed)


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


def color_jitter(img: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    img = img * rng.uniform(0.75, 1.25)
    mean = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean) * rng.uniform(0.75, 1.25) + mean
    gray = img.mean(axis=2, keepdims=True)
    img = (img - gray) * rng.uniform(0.75, 1.25) + gray
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def grid_mask(img: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    if rng.rand() > 0.5:
        return img
    h, w = img.shape[:2]
    unit = rng.randint(48, 97)
    ox, oy = rng.randint(0, unit), rng.randint(0, unit)
    mask = np.ones((h, w, 1), dtype=np.float32)
    for y in range(oy, h, unit):
        for x in range(ox, w, unit):
            if rng.rand() < 0.5:
                mask[y:y + unit, x:x + unit] = 0.0
    return (img * mask).astype(np.float32)


class DriveDataset(Dataset):
    def __init__(self, cache_root: Path, cfg: Config, split: str, augment: bool = False):
        self.cache_root = Path(cache_root)
        self.cfg = cfg
        self.augment = augment
        self.rng = np.random.RandomState((os.getpid() & 0xFFFF) if augment else cfg.seed + 1)
        with open(self.cache_root / "index.json", encoding="utf-8") as f:
            index = json.load(f)
        self.entries = [e for e in index if e.get("split", "train") == split]
        if not self.entries:
            raise RuntimeError(f"empty dataset: {cache_root} split={split}")

    def __len__(self) -> int:
        return len(self.entries)

    def load_image(self, token: str, tag: str) -> np.ndarray:
        path = self.cache_root / "images" / token / f"{tag}.jpg"
        with Image.open(path) as im:
            im = im.convert("RGB").resize((self.cfg.image_w, self.cfg.image_h), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
        if self.augment:
            arr = grid_mask(color_jitter(arr, self.rng), self.rng)
        return ((arr - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

    def __getitem__(self, index: int) -> dict:
        token = str(self.entries[index]["token"])
        with np.load(self.cache_root / "labels" / f"{token}.npz") as z:
            traj = z["traj"].astype(np.float32)
            ego_status = z["ego_status"].astype(np.float32)
            ego_motion = z["ego_poses_local"].astype(np.float32)
            frame_dt = z["frame_dt"].astype(np.float32) if "frame_dt" in z else np.array(
                [-1.5, -1.0, -0.5, 0.0], dtype=np.float32)
            bev_map = z["bev_map"].astype(np.int64) if "bev_map" in z else np.zeros(
                self.cfg.bev_map_size, dtype=np.int64)
            if "future_boxes" in z and "future_valid" in z:
                future_boxes = z["future_boxes"].astype(np.float32)
                future_valid = z["future_valid"].astype(np.uint8)
            else:
                future_boxes = np.zeros((NUM_FUTURE, 1, 7), dtype=np.float32)
                future_valid = np.zeros((NUM_FUTURE, 1), dtype=np.uint8)
        img_hist = np.stack([self.load_image(token, f"t{k}") for k in (3, 2, 1)])
        img_cur = np.stack([self.load_image(token, cam) for cam in CAMS_CURRENT])
        return {
            "img_hist": torch.from_numpy(img_hist),
            "img_cur": torch.from_numpy(img_cur),
            "ego_status": torch.from_numpy(ego_status),
            "ego_motion": torch.from_numpy(ego_motion),
            "frame_dt": torch.from_numpy(frame_dt),
            "traj": torch.from_numpy(traj),
            "bev_map": torch.from_numpy(bev_map),
            "future_boxes": torch.from_numpy(future_boxes),
            "future_valid": torch.from_numpy(future_valid),
            "token": token,
        }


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
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers if shuffle else 0,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=shuffle and cfg.num_workers > 0,
        worker_init_fn=seed_worker if shuffle else None,
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def make_eva_class():
    from timm.models.eva import Eva

    class SceneEvaViT(Eva):
        def forward_features(self, x, scene_tokens=None, attn_mask=None, is_causal=False):
            x = self.patch_embed(x)
            x, rot_pos_embed = self._pos_embed(x)
            if scene_tokens is not None:
                n_scene = scene_tokens.shape[1]
                x = torch.cat([scene_tokens, x], dim=1)
                for block in self.blocks:
                    block.attn.num_prefix_tokens = self.num_prefix_tokens + n_scene
            x = self.norm_pre(x)
            rope_seq = rot_pos_embed if getattr(self, "rope_mixed", False) else None
            for i, block in enumerate(self.blocks):
                rope = rope_seq[i] if rope_seq is not None else rot_pos_embed
                x = block(x, rope=rope, attn_mask=attn_mask, is_causal=is_causal)
            return self.norm(x)

    return SceneEvaViT


class LoRAQKV(nn.Module):
    def __init__(self, qkv: nn.Linear, rank: int):
        super().__init__()
        self.dim = qkv.in_features
        self.qkv = qkv
        self.linear_a_q = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, self.dim, bias=False)
        self.linear_a_v = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, self.dim, bias=False)
        nn.init.kaiming_uniform_(self.linear_a_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear_a_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b_q.weight)
        nn.init.zeros_(self.linear_b_v.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        q = qkv[..., :self.dim] + self.linear_b_q(self.linear_a_q(x))
        v = qkv[..., 2 * self.dim:] + self.linear_b_v(self.linear_a_v(x))
        return torch.cat([q, qkv[..., self.dim:2 * self.dim], v], dim=-1)


class DinoEncoder(nn.Module):
    def __init__(self, cfg: Config, weights_path: str):
        super().__init__()
        import timm
        from safetensors import safe_open
        self.num_scene = cfg.num_scene_tokens
        model = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(weights_path)},
            img_size=(cfg.image_h, cfg.image_w),
            num_classes=0,
            dynamic_img_pad=True,
        )
        with safe_open(str(weights_path), framework="pt") as f:
            for key in ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight"):
                if not torch.equal(model.state_dict()[key], f.get_tensor(key)):
                    raise RuntimeError(f"pretrained weight mismatch: {key}")
        model.__class__ = make_eva_class()
        for parameter in model.parameters():
            parameter.requires_grad = False
        for block in model.blocks:
            block.attn.qkv = LoRAQKV(block.attn.qkv, cfg.lora_rank)
        self.model = model
        self.embed_dim = model.num_features
        self.neck = nn.Linear(self.embed_dim, cfg.d_model)

    def forward(self, images: torch.Tensor, scene_tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.model.forward_features(images, scene_tokens)
        return self.neck(tokens[:, :self.num_scene])


class DecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        norm = self.norm1(x)
        x = x + self.drop(self.self_attn(norm, norm, norm, need_weights=False)[0])
        key_value = self.norm_kv(context)
        x = x + self.drop(self.cross_attn(
            self.norm_q(x), key_value, key_value, need_weights=False)[0])
        return x + self.drop(self.ffn(self.norm3(x)))


class ProposalPlanner(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.steps = NUM_FUTURE
        self.n_ctrl = cfg.bezier_n_ctrl
        self.head_dim = (self.n_ctrl - 1) * 2
        basis, derivative = bernstein_matrices(self.n_ctrl, cfg.path_samples)
        self.register_buffer("bern", torch.from_numpy(basis))
        self.register_buffer("bern_dot", torch.from_numpy(derivative))
        dim = cfg.d_model
        self.proposal_embed = nn.Embedding(cfg.num_proposals, dim)
        self.ego_mlp = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim))
        self.dt_embed = nn.Linear(dim, dim)
        self.ego_motion_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.init_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.head_dim))
        self.decoder = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.decoder_layers)])
        self.refine_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.head_dim))
            for _ in range(cfg.decoder_layers)])
        self.pos_embed = nn.Sequential(
            nn.Linear(self.steps * 3, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))
        self.scorer = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.scorer_layers)])
        self.quality_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.speed_init_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.steps))
        self.speed_refine_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.steps))
            for _ in range(cfg.decoder_layers)])
        for head in [self.speed_init_head, *self.speed_refine_heads]:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.safety_pos_embed = nn.Sequential(
            nn.Linear(self.steps * 3, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))
        self.safety_scorer = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.scorer_layers)])
        self.safety_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.nudge_head = nn.Sequential(
            nn.Linear(dim + cfg.nudge_prefix * 3, dim), nn.GELU(), nn.Linear(dim, 2))
        nn.init.zeros_(self.nudge_head[-1].weight)
        nn.init.zeros_(self.nudge_head[-1].bias)

    def head_to_path(self, raw: torch.Tensor) -> torch.Tensor:
        delta = raw.reshape(*raw.shape[:2], self.n_ctrl - 1, 2)
        control = torch.cat([delta.new_zeros(*delta.shape[:2], 1, 2), delta], dim=2)
        xy = torch.einsum("kc,bncd->bnkd", self.bern, control)
        tangent = torch.einsum("kc,bncd->bnkd", self.bern_dot, control)
        yaw = torch.atan2(tangent[..., 1], tangent[..., 0])
        return torch.cat([xy, yaw[..., None]], dim=-1)

    def build_context(self, current: torch.Tensor, history: torch.Tensor,
                      ego_status: torch.Tensor, ego_motion: torch.Tensor,
                      frame_dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = current.shape[0]
        dim = self.cfg.d_model
        scene = self.cfg.num_scene_tokens
        n_cur = current.shape[1]
        ego_token = self.ego_mlp(ego_status[:, -1, 3:])[:, None]
        frame_tokens = torch.cat([current, history], dim=1)
        dt = torch.cat([
            frame_dt[:, -1:, None].expand(batch, 1, n_cur).reshape(batch, n_cur),
            frame_dt[:, :3, None].expand(batch, 3, scene).reshape(batch, 3 * scene),
        ], dim=1)
        motion = torch.cat([
            ego_motion[:, -1:, None].expand(batch, 1, n_cur, 3).reshape(batch, n_cur, 3),
            ego_motion[:, :3, None].expand(batch, 3, scene, 3).reshape(batch, 3 * scene, 3),
        ], dim=1)
        frame_tokens = frame_tokens + self.dt_embed(sinusoidal_dt(dt, dim)) + self.ego_motion_mlp(motion)
        return torch.cat([frame_tokens, ego_token], dim=1), ego_token

    def speed_profile(self, raw: torch.Tensor, ego_speed: torch.Tensor) -> torch.Tensor:
        anchor = (ego_speed.to(raw.dtype) / self.cfg.max_speed).clamp(1e-4, 1.0 - 1e-4)
        anchor = torch.logit(anchor)[:, None, None]
        return self.cfg.max_speed * torch.sigmoid(raw + anchor)

    def retime_profile(self, paths: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
        batch, count = paths.shape[:2]
        flat = paths.reshape(batch * count, *paths.shape[2:])
        queries = (speeds * self.cfg.future_dt).cumsum(dim=-1).reshape(batch * count, self.steps)
        timed = interpolate_polyline(flat[..., :2], flat[..., 2], queries, True)
        return timed.reshape(batch, count, self.steps, 3)

    def score_trajectories(self, trajectories: torch.Tensor, context: torch.Tensor,
                           ego_token: torch.Tensor,
                           dynamic: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if trajectories.ndim != 4 or trajectories.shape[-2:] != (self.steps, 3):
            raise ValueError(f"invalid trajectory shape: {tuple(trajectories.shape)}")
        batch, count = trajectories.shape[:2]
        proposals = trajectories.detach() if self.cfg.planner_score_detach else trajectories
        embedded = self.pos_embed(proposals.reshape(batch, count, -1))
        for block in self.scorer:
            embedded = block(embedded, context)
        quality = self.quality_head(embedded + ego_token).squeeze(-1)
        if self.cfg.use_safety:
            safety = self.safety_pos_embed(proposals.reshape(batch, count, -1))
            for block in self.safety_scorer:
                safety = block(safety, context)
            safety_logits = self.safety_head(safety + ego_token).squeeze(-1)
        else:
            safety_logits = quality.new_zeros(quality.shape)
        selection = quality
        if self.cfg.use_safety:
            probability = safety_logits.sigmoid()
            selection = selection - self.cfg.safety_score_weight * F.relu(
                self.cfg.safety_threshold - probability)
        if dynamic is not None:
            selection = selection - self.cfg.dynamic_score_weight * dynamic.detach()
        return quality, safety_logits, selection

    def nudge_actions(self, trajectories: torch.Tensor, context: torch.Tensor,
                      ego_token: torch.Tensor) -> torch.Tensor:
        prefix = min(self.cfg.nudge_prefix, self.steps)
        features = context.mean(dim=1) + ego_token.squeeze(1)
        embedded = trajectories.detach()[..., :prefix, :].reshape(trajectories.shape[0], -1)
        return self.nudge_head(torch.cat([features, embedded], dim=-1)).tanh()

    def nudge_all(self, trajectories: torch.Tensor, context: torch.Tensor,
                  ego_token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, count = trajectories.shape[:2]
        if not self.cfg.use_nudge:
            return trajectories, trajectories.new_zeros(batch, count, 2)
        flat = trajectories.reshape(batch * count, self.steps, 3)
        expanded_context = context[:, None].expand(-1, count, -1, -1).reshape(
            batch * count, *context.shape[1:])
        expanded_ego = ego_token[:, None].expand(-1, count, -1, -1).reshape(
            batch * count, *ego_token.shape[1:])
        actions = self.nudge_actions(flat, expanded_context, expanded_ego)
        nudged = apply_nudge(flat, actions, self.cfg).reshape_as(trajectories)
        return nudged, actions.reshape(batch, count, 2)

    def forward(self, current: torch.Tensor, history: torch.Tensor,
                ego_status: torch.Tensor, ego_motion: torch.Tensor,
                frame_dt: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        context, ego_token = self.build_context(current, history, ego_status, ego_motion, frame_dt)
        ego_speed = ego_speed_from_status(ego_status, self.cfg)
        tokens = self.proposal_embed.weight[None] + ego_token
        path_list, speed_list, timed_list = [], [], []
        path = self.head_to_path(self.init_head(tokens))
        path_list.append(path)
        speed = self.speed_profile(self.speed_init_head(tokens), ego_speed)
        speed_list.append(speed)
        timed_list.append(self.retime_profile(path, speed))
        for block, head, speed_head in zip(self.decoder, self.refine_heads, self.speed_refine_heads):
            tokens = block(tokens, context)
            path = self.head_to_path(head(tokens))
            path_list.append(path)
            speed = self.speed_profile(speed_head(tokens), ego_speed)
            speed_list.append(speed)
            timed_list.append(self.retime_profile(path, speed))
        base_candidates = timed_list[-1]
        final_candidates, nudge_actions = self.nudge_all(base_candidates, context, ego_token)
        dynamic = kinematic_violation(final_candidates, self.cfg, ego_speed)
        quality, safety_logits, scores = self.score_trajectories(
            final_candidates, context, ego_token, dynamic)
        selected = scores.argmax(dim=1)
        batch = current.shape[0]
        index = torch.arange(batch, device=final_candidates.device)
        return {
            "trajectory": final_candidates[index, selected],
            "base_trajectory": base_candidates[index, selected],
            "path_list": path_list,
            "speed_list": speed_list,
            "timed_list": timed_list,
            "base_timed_proposals": base_candidates,
            "timed_proposals": final_candidates,
            "quality_scores": quality,
            "safety_logits": safety_logits,
            "dynamic_violation": (dynamic if dynamic is not None else quality.new_zeros(quality.shape)),
            "proposal_scores": scores,
            "selected_index": selected,
            "nudge_action": nudge_actions[index, selected],
            "nudge_actions": nudge_actions,
            "planner_context": context,
            "ego_token": ego_token,
        }


class CoreDriveModel(nn.Module):
    def __init__(self, cfg: Config, weights_path: str):
        super().__init__()
        self.cfg = cfg
        self.encoder = DinoEncoder(cfg, weights_path)
        self.scene_embeds = nn.Parameter(torch.randn(
            1, 4, cfg.num_scene_tokens, self.encoder.embed_dim) * 0.02)
        self.planner = ProposalPlanner(cfg)

    def encode(self, images: torch.Tensor, cameras: list[int]) -> torch.Tensor:
        batch, count = images.shape[:2]
        tokens = self.scene_embeds[:, cameras]
        tokens = tokens.expand(batch, -1, -1, -1).reshape(
            batch * count, self.cfg.num_scene_tokens, -1)
        flat = images.reshape(batch * count, *images.shape[2:])
        scene = self.encoder(flat, tokens)
        return scene.reshape(batch, count, self.cfg.num_scene_tokens, -1)

    def encode_batch(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        current = self.encode(batch["img_cur"], [0, 1, 2, 3])
        history = self.encode(batch["img_hist"], [0, 0, 0])
        current = current.reshape(current.shape[0], -1, current.shape[-1])
        history = history.reshape(history.shape[0], -1, history.shape[-1])
        return current, history

    def forward(self, batch: dict) -> dict:
        current, history = self.encode_batch(batch)
        return self.planner(current, history, batch["ego_status"],
                            batch["ego_motion"], batch["frame_dt"])

    def set_sft_trainable(self) -> int:
        for name, parameter in self.named_parameters():
            if name.startswith("encoder."):
                parameter.requires_grad = any(key in name for key in (
                    "linear_a_", "linear_b_", ".neck."))
            else:
                parameter.requires_grad = True
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_grpo_trainable(self) -> int:
        prefixes = ("planner.pos_embed.", "planner.scorer.", "planner.quality_head.")
        for name, parameter in self.named_parameters():
            parameter.requires_grad = any(name.startswith(prefix) for prefix in prefixes)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def timed_imitation_per_proposal(paths: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    diff_xy = (paths[..., :2] - gt[:, None, :, :2]).abs().mean(-1)
    heading = 1.0 - (paths[..., 2] - gt[:, None, :, 2]).cos()
    return (diff_xy + 0.5 * heading).mean(-1)


def path_imitation_per_proposal(paths: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    batch, count, points = paths.shape[:3]
    pred = paths.reshape(batch * count, points, 3).float()
    target = gt[:, None].expand(-1, count, -1, -1).reshape(batch * count, *gt.shape[1:]).float()
    pred_cumulative = path_cumulative(pred[..., :2])[:, 1:]
    target_cumulative = path_cumulative(target[..., :2])[:, 1:]
    pred_at_target = interpolate_polyline(pred[..., :2], pred[..., 2], target_cumulative)
    target_at_pred = interpolate_polyline(target[..., :2], target[..., 2], pred_cumulative)
    forward = (pred_at_target[..., :2] - target[..., :2]).abs().mean(-1).mean(-1)
    backward = (target_at_pred[..., :2] - pred[..., :2]).abs().mean(-1).mean(-1)
    heading = 1.0 - (target_at_pred[..., 2] - pred[..., 2]).cos()
    return (0.5 * (forward + backward) + 0.5 * heading.mean(-1)).reshape(batch, count)


def target_speed_profile(gt: torch.Tensor, cfg: Config) -> torch.Tensor:
    origin = gt.new_zeros(gt.shape[0], 1, 2)
    points = torch.cat([origin, gt[..., :2]], dim=1)
    return torch.linalg.norm(points[:, 1:] - points[:, :-1], dim=-1) / cfg.future_dt


def compute_sft_losses(pred: dict, batch: dict, cfg: Config) -> dict[str, torch.Tensor]:
    gt = batch["traj"]
    total = gt.new_zeros(())
    losses = {}
    layers = len(pred["path_list"])
    gt_speed = target_speed_profile(gt, cfg)
    ego_speed = ego_speed_from_status(batch["ego_status"], cfg)
    for i, paths in enumerate(pred["path_list"]):
        timed = pred["timed_list"][i]
        components = {
            "time": timed_imitation_per_proposal(timed, gt),
            "geo": path_imitation_per_proposal(paths, gt),
            "speed": (pred["speed_list"][i] - gt_speed[:, None]).abs().mean(-1),
            "dynamic": kinematic_violation(timed, cfg, ego_speed),
        }
        per_proposal = (components["time"] + cfg.w_geo * components["geo"]
                        + cfg.w_speed * components["speed"]
                        + cfg.w_dynamic * components["dynamic"])
        k = min(max(1, cfg.topk), paths.shape[1])
        selected = per_proposal.topk(k, dim=1, largest=False).indices
        nearest = per_proposal.gather(1, selected)
        weights = cfg.topk_decay ** torch.arange(k, device=gt.device, dtype=gt.dtype)
        weights = weights / weights.sum()
        layer_loss = (nearest * weights).sum(-1).mean()
        layer_weight = 1.0 if i in (0, layers - 1) else 0.3
        losses[f"traj_l1_L{i}"] = layer_loss
        total = total + cfg.w_traj * layer_weight * layer_loss
        if i == layers - 1:
            for name, values in components.items():
                losses[f"{name}_loss"] = (values.gather(1, selected) * weights).sum(-1).mean()
    losses["traj_l1"] = losses[f"traj_l1_L{layers - 1}"]
    final = pred["timed_proposals"]
    base = pred["base_timed_proposals"]
    error = torch.linalg.norm(final[..., :2] - gt[:, None, ..., :2], dim=-1).mean(-1)
    base_error = torch.linalg.norm(base[..., :2] - gt[:, None, ..., :2], dim=-1).mean(-1)
    score_target = -error.detach() / 10.0
    losses["score_reg"] = F.smooth_l1_loss(pred["quality_scores"].float(), score_target.float())
    total = total + cfg.w_score * losses["score_reg"]
    safety_target = None
    if cfg.use_safety:
        safety_target = collision_safety_targets(
            final, batch["future_boxes"], batch["future_valid"], cfg)
        losses["safety_bce"] = F.binary_cross_entropy_with_logits(
            pred["safety_logits"].float(), safety_target.float())
        total = total + cfg.w_safety * losses["safety_bce"]
    if cfg.score_listwise:
        temperature = max(cfg.score_listwise_temp, 1e-3)
        soft_target = torch.softmax(-error.detach().float() / temperature, dim=1)
        log_probability = torch.log_softmax(pred["quality_scores"].float(), dim=1)
        losses["score_listwise"] = -(soft_target * log_probability).sum(1).mean()
        total = total + cfg.w_score_listwise * losses["score_listwise"]
    if cfg.use_nudge:
        oracle_base = base_error.argmin(dim=1)
        batch_index = torch.arange(gt.shape[0], device=gt.device)
        supervision = base[batch_index, oracle_base]
        nudge_target = offline_nudge_targets(supervision, batch, cfg)
        nudge_prediction = pred["nudge_actions"].gather(
            1, oracle_base[:, None, None].expand(-1, -1, 2)).squeeze(1)
        losses["nudge_reg"] = F.smooth_l1_loss(nudge_prediction.float(), nudge_target)
        losses["nudge_l2"] = (cfg.nudge_l2_v * nudge_prediction[:, 0].square()
                              + cfg.nudge_l2_k * nudge_prediction[:, 1].square()).mean()
        total = total + cfg.w_nudge * (losses["nudge_reg"] + losses["nudge_l2"])
    else:
        losses["nudge_reg"] = gt.new_zeros(())
        losses["nudge_l2"] = gt.new_zeros(())
    with torch.no_grad():
        losses["traj_ade_oracle"] = error.min(dim=1).values.mean()
        losses["base_ade_oracle"] = base_error.min(dim=1).values.mean()
        best = error.argmin(dim=1)
        selected = pred["selected_index"]
        losses["score_hit"] = (selected == best).float().mean()
        selected_error = torch.linalg.norm(pred["trajectory"][..., :2] - gt[..., :2], dim=-1)
        selected_base_error = torch.linalg.norm(pred["base_trajectory"][..., :2] - gt[..., :2], dim=-1)
        losses["traj_ade"] = selected_error.mean()
        losses["traj_fde"] = selected_error[:, -1].mean()
        losses["traj_ade_base"] = selected_base_error.mean()
        losses["traj_l1_sel"] = F.l1_loss(pred["trajectory"], gt)
        losses["traj_regret"] = (selected_error.mean(-1) - error.min(dim=1).values).mean()
        rank = (pred["proposal_scores"] > pred["proposal_scores"].gather(
            1, best[:, None])).sum(1)
        losses["oracle_rank_mean"] = rank.float().mean()
        top8 = pred["proposal_scores"].topk(min(8, final.shape[1]), dim=1).indices
        losses["oracle_at_8"] = (top8 == best[:, None]).any(1).float().mean()
        losses["dynamic_violation"] = pred["dynamic_violation"].gather(
            1, selected[:, None]).mean()
        if cfg.use_safety:
            losses["safety_score"] = pred["safety_logits"].sigmoid().gather(
                1, selected[:, None]).mean()
            losses["safety_target"] = safety_target.gather(1, selected[:, None]).mean()
        losses["nudge_speed"] = pred["nudge_action"][:, 0].abs().mean()
        losses["nudge_curvature"] = pred["nudge_action"][:, 1].abs().mean()
        losses["nudge_active"] = (pred["nudge_action"].abs().amax(dim=1) > 0.05).float().mean()
    losses["loss"] = total
    return losses


class WarmupCosine:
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
        self.step_num += 1
        if self.step_num <= self.warmup_steps:
            lr = self.base_lr * self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps)
            lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr


def save_checkpoint(path: Path, model: CoreDriveModel, cfg: Config, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": epoch}, temporary)
    os.replace(temporary, path)


RUNTIME_CONFIG_KEYS = {
    "seed", "batch_size", "grad_accum", "lr", "weight_decay", "warmup_ratio",
    "num_workers", "amp", "grpo_temperature", "grpo_samples", "grpo_beta", "grpo_lr",
    "sft_select_metric", "grpo_select_metric", "grpo_reward_tolerance",
    "grpo_collision_tolerance",
}


def load_checkpoint(path: Path, model: CoreDriveModel) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "cfg" in checkpoint:
        current = asdict(model.cfg)
        for key, value in checkpoint["cfg"].items():
            if key not in RUNTIME_CONFIG_KEYS and key in current and current[key] != value:
                raise RuntimeError(f"checkpoint config mismatch: {key}: {current[key]} != {value}")
    model.load_state_dict(checkpoint["model"], strict=True)
    return checkpoint


def config_from_checkpoint(path: Path, args: argparse.Namespace) -> Config:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "cfg" not in checkpoint:
        raise RuntimeError("checkpoint has no configuration")
    cfg = Config(**checkpoint["cfg"])
    cfg.seed = args.seed
    cfg.batch_size = args.batch_size
    cfg.grad_accum = args.grad_accum
    cfg.num_workers = args.workers
    cfg.amp = not args.no_amp
    if args.command == "grpo":
        cfg.grpo_lr = args.grpo_lr
        cfg.grpo_temperature = args.temperature
        cfg.grpo_samples = args.samples
        cfg.grpo_beta = args.beta
        cfg.grpo_select_metric = args.select_metric
    return cfg


def autocast_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=enabled and device.type == "cuda")


def run_sft_epoch(model: CoreDriveModel, loader: DataLoader, cfg: Config,
                  device: torch.device, optimizer: Optional[torch.optim.Optimizer] = None,
                  scheduler: Optional[WarmupCosine] = None, limit_batches: int = 0,
                  writer=None, global_step: int = 0) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums = {}
    count = 0
    micro = 0
    micro_loss = 0.0
    optimizer_steps = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    grad_norm_last = 0.0
    n_batches = min(limit_batches, len(loader)) if limit_batches else len(loader)
    started = time.time()
    for i, original in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        batch = move_batch(original, device)

        def forward():
            with autocast_context(device, cfg.amp):
                pred = model(batch)
                losses = compute_sft_losses(pred, batch, cfg)
            return losses

        if training:
            losses = forward()
            losses["loss"].backward()
            micro_loss += float(losses["loss"].detach())
            micro += 1
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == n_batches:
                update_loss = micro_loss / micro
                if micro > 1:
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(micro)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr = scheduler.step() if scheduler is not None else optimizer.param_groups[0]["lr"]
                if writer is not None:
                    writer.add_scalar("step/loss", update_loss, global_step)
                    writer.add_scalar("step/grad_norm", grad_norm, global_step)
                    writer.add_scalar("step/lr", lr, global_step)
                global_step += 1
                optimizer_steps += 1
                grad_norm_sum += grad_norm
                grad_norm_max = max(grad_norm_max, grad_norm)
                grad_norm_last = grad_norm
                micro = 0
                micro_loss = 0.0
        else:
            with torch.no_grad():
                losses = forward()
        batch_size = batch["traj"].shape[0]
        count += batch_size
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach()) * batch_size
    metrics = {key: value / max(1, count) for key, value in sums.items()}
    if training:
        metrics.update({
            "grad_norm": grad_norm_sum / max(1, optimizer_steps),
            "grad_norm_max": grad_norm_max,
            "grad_norm_last": grad_norm_last,
            "optimizer_steps": float(optimizer_steps),
        })
    metrics["sec"] = time.time() - started
    return metrics


def train_sft(cfg: Config, weights_path: str, cache_root: Path, out_dir: Path,
              init_from: Optional[Path], epochs: int, device: torch.device,
              eval_every: int, patience: int, limit_batches: int, use_tb: bool,
              tb_dir: Optional[Path] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if use_tb:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(tb_dir if tb_dir is not None else out_dir / "tb"))
    train_loader = make_loader(cache_root, cfg, "train", True, drop_last=False)
    val_loader = make_loader(cache_root, cfg, "val", False, required=False)
    val_loader = val_loader or train_loader
    model = CoreDriveModel(cfg, weights_path).to(device)
    if init_from is not None:
        load_checkpoint(init_from, model)
    trainable = model.set_sft_trainable()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil((min(limit_batches, len(train_loader))
                                 if limit_batches else len(train_loader)) / cfg.grad_accum)
    scheduler = WarmupCosine(optimizer, steps_per_epoch * epochs,
                             max(1, int(steps_per_epoch * epochs * cfg.warmup_ratio)), cfg.lr)
    print(f"SFT trainable={trainable / 1e6:.2f}M steps/epoch={steps_per_epoch}", flush=True)
    best = float("inf")
    stale = 0
    history = []
    global_step = 0
    for epoch in range(epochs):
        train_metrics = run_sft_epoch(
            model, train_loader, cfg, device, optimizer, scheduler, limit_batches,
            writer=writer, global_step=global_step)
        global_step += int(train_metrics["optimizer_steps"])
        should_eval = epoch % eval_every == 0 or epoch == epochs - 1
        val_metrics = run_sft_epoch(model, val_loader, cfg, device,
                                    limit_batches=limit_batches) if should_eval else {}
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
                    writer.add_scalar(f"train/{key}", value, epoch)
            for key, value in val_metrics.items():
                if key != "sec":
                    writer.add_scalar(f"val/{key}", value, epoch)
            writer.flush()
        save_checkpoint(out_dir / "last.pt", model, cfg, epoch)
        if should_eval:
            criterion = val_metrics["traj_ade"] if cfg.sft_select_metric == "ade" else val_metrics["loss"]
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


def footprint_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                      [-length / 2, width / 2], [-length / 2, -width / 2]], dtype=np.float64)
    return local @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def obb_collision_np(trajectory: np.ndarray, boxes: np.ndarray,
                     valid: np.ndarray, cfg: Config) -> bool:
    relative = boxes[:, :, :2] - trajectory[:, None, :2]
    ego_yaw = trajectory[:, None, 2]
    actor_yaw = boxes[:, :, 6]
    ego_forward = np.stack([np.cos(ego_yaw), np.sin(ego_yaw)], axis=-1)
    ego_right = np.stack([-np.sin(ego_yaw), np.cos(ego_yaw)], axis=-1)
    actor_forward = np.stack([np.cos(actor_yaw), np.sin(actor_yaw)], axis=-1)
    actor_right = np.stack([-np.sin(actor_yaw), np.cos(actor_yaw)], axis=-1)
    ego_half = np.array([cfg.ego_len * 0.5 + cfg.col_margin,
                         cfg.ego_wid * 0.5 + cfg.col_margin])
    actor_half = np.abs(boxes[:, :, 3:5]) * 0.5
    separated = np.zeros(relative.shape[:-1], dtype=bool)
    for axis in (ego_forward, ego_right, actor_forward, actor_right):
        ego_radius = (ego_half[0] * np.abs((axis * ego_forward).sum(-1))
                      + ego_half[1] * np.abs((axis * ego_right).sum(-1)))
        actor_radius = (actor_half[..., 0] * np.abs((axis * actor_forward).sum(-1))
                        + actor_half[..., 1] * np.abs((axis * actor_right).sum(-1)))
        separated |= np.abs((relative * axis).sum(-1)) > ego_radius + actor_radius
    return bool((~separated & valid.astype(bool)).any())


def polygon_to_grid(corners: np.ndarray, cfg: Config) -> np.ndarray:
    pixel_size = cfg.bev_pixel_size / cfg.bev_map_stride
    col = (corners[:, 1] - cfg.pc_y_min) / pixel_size
    row = (corners[:, 0] - cfg.pc_x_min) / pixel_size
    points = np.stack([col, row], axis=-1).reshape(-1, 1, 2).astype(np.int32)
    mask = np.zeros(cfg.bev_map_size, dtype=np.uint8)
    cv2.fillConvexPoly(mask, points, 1)
    return mask


def boxes_occupancy(boxes: np.ndarray, valid: np.ndarray, cfg: Config) -> np.ndarray:
    occupancy = np.zeros(cfg.bev_map_size, dtype=np.uint8)
    for box, is_valid in zip(boxes, valid):
        if not is_valid:
            continue
        x, y, yaw = float(box[0]), float(box[1]), float(box[6])
        occupancy |= polygon_to_grid(footprint_corners(
            x, y, yaw, float(box[3]), float(box[4])), cfg)
    return occupancy


def step_occupancies(future_boxes: np.ndarray, future_valid: np.ndarray,
                     cfg: Config) -> list[np.ndarray]:
    return [boxes_occupancy(future_boxes[k], future_valid[k], cfg) for k in range(NUM_FUTURE)]


def trajectory_terms(trajectory: np.ndarray, future_boxes: np.ndarray,
                     future_valid: np.ndarray, bev_map: np.ndarray, gt: np.ndarray,
                     cfg: Config, occupancies: Optional[list[np.ndarray]] = None) -> dict[str, float]:
    collision = obb_collision_np(trajectory, future_boxes, future_valid, cfg)
    pixel_size = cfg.bev_pixel_size / cfg.bev_map_stride
    rows = ((trajectory[:, 0] - cfg.pc_x_min) / pixel_size).astype(np.int64)
    cols = ((trajectory[:, 1] - cfg.pc_y_min) / pixel_size).astype(np.int64)
    height, width = cfg.bev_map_size
    in_grid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    drivable = np.zeros(NUM_FUTURE, dtype=bool)
    for k in range(NUM_FUTURE):
        if in_grid[k]:
            drivable[k] = bev_map[rows[k], cols[k]] in (1, 2)
    lane = float(drivable.mean())
    progress = float(np.clip(trajectory[-1, 0] / 20.0, 0.0, 1.0))
    delta = normalize_angle(np.diff(trajectory[:, 2]))
    second_delta = np.abs(normalize_angle(np.diff(delta)))
    comfort = float(np.exp(-second_delta.mean()))
    ade = float(np.linalg.norm(trajectory[:, :2] - gt[:, :2], axis=-1).mean())
    return {"col": float(collision), "lane": lane, "prog": progress,
            "comf": comfort, "ade": ade}


def compute_rewards(sampled: np.ndarray, future_boxes: np.ndarray,
                    future_valid: np.ndarray, bev_map: np.ndarray,
                    gt: np.ndarray, cfg: Config,
                    occupancies: Optional[list[list[np.ndarray]]] = None) -> np.ndarray:
    batch, count = sampled.shape[:2]
    rewards = np.zeros((batch, count), dtype=np.float32)
    for b in range(batch):
        for i in range(count):
            terms = trajectory_terms(sampled[b, i], future_boxes[b], future_valid[b],
                                     bev_map[b], gt[b], cfg)
            no_collision = 1.0 - terms["col"]
            rewards[b, i] = no_collision * (
                cfg.w_r_lane * terms["lane"] + cfg.w_r_prog * terms["prog"]
                + cfg.w_r_comf * terms["comf"]) + cfg.w_r_gt * math.exp(-terms["ade"] / 2.0)
    return rewards


def nudge_candidate_actions(device: torch.device) -> torch.Tensor:
    return torch.tensor([
        [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.6, 0.6], [0.6, -0.6], [-0.6, 0.6], [-0.6, -0.6],
    ], device=device, dtype=torch.float32)


@torch.no_grad()
def offline_nudge_targets(base: torch.Tensor, batch: dict, cfg: Config) -> torch.Tensor:
    candidates = nudge_candidate_actions(base.device)
    batch_size, count = base.shape[0], candidates.shape[0]
    expanded = base.detach().float()[:, None].expand(-1, count, -1, -1).reshape(
        batch_size * count, NUM_FUTURE, 3)
    actions = candidates[None].expand(batch_size, -1, -1).reshape(batch_size * count, 2)
    nudged = apply_nudge(expanded, actions, cfg).reshape(
        batch_size, count, NUM_FUTURE, 3)
    rewards = compute_rewards(
        nudged.cpu().numpy(), batch["future_boxes"].detach().cpu().numpy(),
        batch["future_valid"].detach().cpu().numpy(), batch["bev_map"].detach().cpu().numpy(),
        batch["traj"].detach().cpu().numpy(), cfg)
    adjusted = torch.from_numpy(rewards).to(base.device)
    penalty = cfg.nudge_l2_v * candidates[:, 0].square() + cfg.nudge_l2_k * candidates[:, 1].square()
    adjusted = adjusted - penalty[None]
    best = adjusted.argmax(dim=1)
    improvement = adjusted.gather(1, best[:, None]) - adjusted[:, :1]
    target = candidates[best]
    return torch.where(improvement > cfg.nudge_improve_margin,
                       target, torch.zeros_like(target)).float()


def batch_occupancies(batch: dict, cfg: Config) -> list[list[np.ndarray]]:
    boxes = batch["future_boxes"].detach().cpu().numpy()
    valid = batch["future_valid"].detach().cpu().numpy()
    return [step_occupancies(boxes[b], valid[b], cfg) for b in range(boxes.shape[0])]


def train_grpo(cfg: Config, weights_path: str, cache_root: Path, out_dir: Path,
               init_from: Path, epochs: int, device: torch.device,
               limit_batches: int, use_tb: bool, tb_dir: Optional[Path] = None) -> Path:
    num_actions = cfg.num_proposals
    if cfg.grpo_samples < 2 or cfg.grpo_samples > num_actions:
        raise ValueError("grpo_samples exceeds the active action space")
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if use_tb:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(tb_dir if tb_dir is not None else out_dir / "tb"))
    train_loader = make_loader(cache_root, cfg, "train", True, drop_last=True)
    val_loader = make_loader(cache_root, cfg, "val", False, required=True)
    if len(train_loader) == 0:
        raise RuntimeError("GRPO requires at least one full training batch")
    model = CoreDriveModel(cfg, weights_path).to(device)
    load_checkpoint(init_from, model)
    trainable = model.set_grpo_trainable()
    reference = copy.deepcopy(model.planner).eval()
    for parameter in reference.parameters():
        parameter.requires_grad = False
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.grpo_lr, weight_decay=cfg.weight_decay)
    n_batches = min(limit_batches, len(train_loader)) if limit_batches else len(train_loader)
    steps_per_epoch = math.ceil(n_batches / cfg.grad_accum)
    scheduler = WarmupCosine(optimizer, steps_per_epoch * epochs,
                             max(1, int(steps_per_epoch * epochs * cfg.warmup_ratio)), cfg.grpo_lr)
    print(f"GRPO trainable={trainable / 1e6:.2f}M tau={cfg.grpo_temperature} "
          f"samples={cfg.grpo_samples} beta={cfg.grpo_beta}", flush=True)

    def encode(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad(), autocast_context(device, cfg.amp):
            return model.encode_batch(batch)

    def forward_pair(batch: dict):
        was_training = model.training
        model.eval()
        try:
            current, history = encode(batch)
            args = (current, history, batch["ego_status"], batch["ego_motion"], batch["frame_dt"])
            with autocast_context(device, cfg.amp):
                pred = model.planner(*args)
            with torch.no_grad(), autocast_context(device, cfg.amp):
                ref = reference(*args)
            return (pred["proposal_scores"].float(), pred["timed_proposals"].float(),
                    ref["proposal_scores"].float())
        finally:
            model.train(was_training)

    best = -float("inf")
    history = []
    global_step = 0
    for epoch in range(epochs):
        loss_sum = 0.0
        reward_sum = 0.0
        kl_sum = 0.0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_last = 0.0
        optimizer_steps = 0
        count = 0
        micro = 0
        micro_loss = 0.0
        micro_reward = 0.0
        micro_kl = 0.0
        started = time.time()
        for i, original in enumerate(train_loader):
            if limit_batches and i >= limit_batches:
                break
            batch = move_batch(original, device)
            scores, proposals, reference_scores = forward_pair(batch)
            temperature = cfg.grpo_temperature
            policy = torch.softmax(scores / temperature, dim=-1)
            reference_policy = torch.softmax(reference_scores / temperature, dim=-1)
            indices = torch.multinomial(policy, cfg.grpo_samples, replacement=False)
            selected_probability = policy.gather(1, indices)
            log_probability = torch.log(selected_probability + 1e-8)
            previous = torch.cumsum(selected_probability, dim=1) - selected_probability
            log_probability = log_probability - torch.log((1.0 - previous).clamp_min(1e-6))
            sampled = proposals.gather(1, indices[:, :, None, None].expand(-1, -1, NUM_FUTURE, 3))
            rewards = compute_rewards(
                sampled.detach().cpu().numpy(), batch["future_boxes"].cpu().numpy(),
                batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
                batch["traj"].cpu().numpy(), cfg)
            reward = torch.from_numpy(rewards).to(device)
            advantage = (reward - reward.mean(dim=1, keepdim=True)) / (
                reward.std(dim=1, keepdim=True) + 1e-8)
            kl = (policy * (torch.log(policy + 1e-8)
                            - torch.log(reference_policy + 1e-8))).sum(-1).mean()
            loss = -(advantage * log_probability).mean() + cfg.grpo_beta * kl
            loss.backward()
            micro_loss += float(loss.detach())
            micro_reward += float(reward.mean())
            micro_kl += float(kl.detach())
            micro += 1
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == n_batches:
                update_loss = micro_loss / micro
                update_reward = micro_reward / micro
                update_kl = micro_kl / micro
                if micro > 1:
                    for parameter in parameters:
                        if parameter.grad is not None:
                            parameter.grad.div_(micro)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr = scheduler.step()
                if writer is not None:
                    writer.add_scalar("step/loss", update_loss, global_step)
                    writer.add_scalar("step/reward", update_reward, global_step)
                    writer.add_scalar("step/kl", update_kl, global_step)
                    writer.add_scalar("step/grad_norm", grad_norm, global_step)
                    writer.add_scalar("step/lr", lr, global_step)
                global_step += 1
                optimizer_steps += 1
                grad_norm_sum += grad_norm
                grad_norm_max = max(grad_norm_max, grad_norm)
                grad_norm_last = grad_norm
                micro = 0
                micro_loss = 0.0
                micro_reward = 0.0
                micro_kl = 0.0
            batch_size = batch["traj"].shape[0]
            count += batch_size
            loss_sum += float(loss.detach()) * batch_size
            reward_sum += float(reward.mean()) * batch_size
            kl_sum += float(kl.detach()) * batch_size
        train_metrics = {
            "loss": loss_sum / max(1, count),
            "reward": reward_sum / max(1, count),
            "kl": kl_sum / max(1, count),
            "grad_norm": grad_norm_sum / max(1, optimizer_steps),
            "grad_norm_max": grad_norm_max,
            "grad_norm_last": grad_norm_last,
            "optimizer_steps": float(optimizer_steps),
            "sec": time.time() - started,
        }
        val_metrics = evaluate_selection(model, reference, val_loader, cfg, device, limit_batches)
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
                    writer.add_scalar(f"train/{key}", value, epoch)
            for key, value in val_metrics.items():
                writer.add_scalar(f"val/{key}", value, epoch)
            writer.flush()
        save_checkpoint(out_dir / "last.pt", model, cfg, epoch)
        if cfg.grpo_select_metric == "constrained":
            reward_shortfall = max(0.0, val_metrics["sft_reward"] - val_metrics["mean_reward"]
                                   - cfg.grpo_reward_tolerance)
            collision_excess = max(0.0, val_metrics["col_rate"] - val_metrics["sft_col_rate"]
                                   - cfg.grpo_collision_tolerance)
            criterion = -val_metrics["ade"] - 100.0 * (reward_shortfall + collision_excess)
        elif cfg.grpo_select_metric == "ade":
            criterion = -val_metrics["ade"]
        else:
            criterion = val_metrics["mean_reward"]
        if criterion > best:
            best = criterion
            save_checkpoint(out_dir / "best.pt", model, cfg, epoch)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    if writer is not None:
        writer.close()
    return out_dir / "best.pt"


@torch.no_grad()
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
        batch = move_batch(original, device)
        with autocast_context(device, cfg.amp):
            current, history = model.encode_batch(batch)
            args = (current, history, batch["ego_status"], batch["ego_motion"], batch["frame_dt"])
            pred = model.planner(*args)
            ref = reference(*args)
        trajectory = pred["trajectory"].float()
        trajectory_ref = ref["trajectory"].float()
        rewards = compute_rewards(
            trajectory[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg)[:, 0]
        rewards_ref = compute_rewards(
            trajectory_ref[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg)[:, 0]
        boxes = batch["future_boxes"].cpu().numpy()
        valid = batch["future_valid"].cpu().numpy()
        maps = batch["bev_map"].cpu().numpy()
        gt = batch["traj"].cpu().numpy()
        for b in range(trajectory.shape[0]):
            terms = trajectory_terms(trajectory[b].cpu().numpy(), boxes[b], valid[b],
                                     maps[b], gt[b], cfg)
            terms_ref = trajectory_terms(trajectory_ref[b].cpu().numpy(), boxes[b], valid[b],
                                         maps[b], gt[b], cfg)
            base_ade = np.linalg.norm(
                pred["base_trajectory"][b, :, :2].float().cpu().numpy() - gt[b, :, :2], axis=-1).mean()
            selected = pred["selected_index"][b]
            safety = pred["safety_logits"][b, selected].sigmoid().item()
            values = {"mean_reward": rewards[b], "sft_reward": rewards_ref[b],
                      "col_rate": terms["col"], "sft_col_rate": terms_ref["col"],
                      "lane_rate": terms["lane"], "sft_lane_rate": terms_ref["lane"],
                      "prog": terms["prog"], "sft_prog": terms_ref["prog"],
                      "ade": terms["ade"], "sft_ade": terms_ref["ade"],
                      "base_ade": base_ade, "safety_score": safety,
                      "nudge_speed": pred["nudge_action"][b, 0].abs().item(),
                      "nudge_curvature": pred["nudge_action"][b, 1].abs().item()}
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + float(value)
            count += 1
    model.train(was_training)
    if count == 0:
        raise RuntimeError("empty GRPO validation")
    return {key: value / count for key, value in sums.items()}


@torch.no_grad()
def evaluate_model(model: CoreDriveModel, loader: DataLoader, cfg: Config,
                   device: torch.device, limit_batches: int = 0) -> dict[str, float]:
    model.eval()
    sums = {}
    count = 0
    for i, original in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        batch = move_batch(original, device)
        with autocast_context(device, cfg.amp):
            pred = model(batch)
            losses = compute_sft_losses(pred, batch, cfg)
        trajectory = pred["trajectory"].float()
        rewards = compute_rewards(
            trajectory[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg)[:, 0]
        losses["rule_reward"] = torch.from_numpy(rewards).to(device).mean()
        boxes = batch["future_boxes"].cpu().numpy()
        valid = batch["future_valid"].cpu().numpy()
        maps = batch["bev_map"].cpu().numpy()
        gt = batch["traj"].cpu().numpy()
        terms = [trajectory_terms(trajectory[b].cpu().numpy(), boxes[b], valid[b],
                                  maps[b], gt[b], cfg) for b in range(trajectory.shape[0])]
        for source, target in (("col", "col_rate"), ("lane", "lane_rate"),
                               ("prog", "prog"), ("comf", "comfort")):
            losses[target] = torch.tensor(np.mean([row[source] for row in terms]), device=device)
        batch_size = batch["traj"].shape[0]
        count += batch_size
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value) * batch_size
    if count == 0:
        raise RuntimeError("empty evaluation")
    return {key: value / count for key, value in sums.items()}


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, nargs=2, default=[640, 384])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bezier-ctrl", type=int, default=5)
    parser.add_argument("--path-samples", type=int, default=16)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--score-listwise", action="store_true")
    parser.add_argument("--disable-safety", action="store_true")
    parser.add_argument("--disable-nudge", action="store_true")
    parser.add_argument("--safety-weight", type=float, default=1.0)
    parser.add_argument("--safety-score-weight", type=float, default=1.0)
    parser.add_argument("--nudge-weight", type=float, default=0.2)
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        image_w=args.image_size[0], image_h=args.image_size[1], seed=args.seed,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        num_workers=args.workers, bezier_n_ctrl=args.bezier_ctrl,
        path_samples=args.path_samples, topk=args.topk,
        score_listwise=args.score_listwise, use_safety=not args.disable_safety,
        use_nudge=not args.disable_nudge, w_safety=args.safety_weight,
        safety_score_weight=args.safety_score_weight, w_nudge=args.nudge_weight,
        amp=not args.no_amp,
        lr=getattr(args, "lr", 2.5e-4), grpo_lr=getattr(args, "grpo_lr", 1e-4),
        grpo_temperature=getattr(args, "temperature", 0.5),
        grpo_samples=getattr(args, "samples", 8), grpo_beta=getattr(args, "beta", 0.5),
        sft_select_metric=(getattr(args, "select_metric", "loss")
                           if args.command == "sft" else "loss"),
        grpo_select_metric=(getattr(args, "select_metric", "reward")
                            if args.command == "grpo" else "reward"),
    )


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    return device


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
    sft.add_argument("--select-metric", choices=["loss", "ade"], default="loss")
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
    grpo.add_argument("--select-metric", choices=["reward", "ade", "constrained"], default="constrained")
    grpo.add_argument("--no-tb", action="store_true")
    evaluate = commands.add_parser("eval")
    add_common_arguments(evaluate)
    evaluate.add_argument("--init-from", required=True)
    evaluate.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()
    seed_everything(args.seed)
    cfg = (config_from_checkpoint(Path(args.init_from), args)
           if args.command in ("grpo", "eval") else config_from_args(args))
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
        model = CoreDriveModel(cfg, args.weights).to(device)
        load_checkpoint(Path(args.init_from), model)
        loader = make_loader(Path(args.cache_root), cfg, args.split, False, required=True)
        metrics = evaluate_model(model, loader, cfg, device, args.limit_batches)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()