from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import data as base

ROOT = Path(__file__).resolve().parent  # ROOT: Path
DEFAULT_CACHE = ROOT / 'data' / 'cache'  # DEFAULT_CACHE: Path
DEFAULT_FUTURE = ROOT / 'data' / 'dino_future_targets'  # DEFAULT_FUTURE: Path
DEFAULT_MOTION = ROOT / 'data' / 'motion_targets'  # DEFAULT_MOTION: Path
DEFAULT_TOKEN_FILTER = ROOT / 'data' / 'valid_tokens.json'  # DEFAULT_TOKEN_FILTER: Path
DEFAULT_WEIGHTS = ROOT / 'assets' / 'dinov3_vits16.safetensors'  # DEFAULT_WEIGHTS: Path
NUM_HISTORY = base.NUM_HISTORY  # NUM_HISTORY: int
NUM_FUTURE = base.NUM_FUTURE  # NUM_FUTURE: int
CAMS_CURRENT = base.CAMS_CURRENT  # CAMS_CURRENT: tuple[str,str,str,str]
MHybridConfig = base.Config  # MHybridConfig: type[base.Config]




def normalize_angle(angle: np.ndarray) -> np.ndarray:  # angle: np.ndarray[?]
    return (angle + np.pi) % (2.0 * np.pi) - np.pi  # return: np.ndarray[?]


def timed_imitation_per_proposal(paths: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:  # paths: Tensor[B,64,8,3]; gt: Tensor[B,8,3]

    diff_xy = (paths[..., :2] - gt[:, None, :, :2]).abs().mean(-1)  # diff_xy: Tensor[B,64,8]
    heading = 1.0 - (paths[..., 2] - gt[:, None, :, 2]).cos()  # heading: Tensor[B,64,8]
    return (diff_xy + 0.5 * heading).mean(-1)  # return: Tensor[B,64]


def path_imitation_per_proposal(paths: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:  # paths: Tensor[B,64,16,3]; gt: Tensor[B,8,3]

    batch, count, points = paths.shape[:3]  # batch: int; count: int; points: int
    pred = paths.reshape(batch * count, points, 3).float()  # pred: Tensor[B*64,16,3]
    target = gt[:, None].expand(-1, count, -1, -1).reshape(
        batch * count, *gt.shape[1:]).float()  # target: Tensor[B*64,16,3]
    pred_cumulative = path_cumulative(pred[..., :2])[:, 1:]  # pred_cumulative: Tensor[B*64,16]
    target_cumulative = path_cumulative(target[..., :2])[:, 1:]  # target_cumulative: Tensor[B*64,16]
    pred_at_target = interpolate_polyline(pred[..., :2], pred[..., 2], target_cumulative)  # pred_at_target: Tensor[B*64,16,3]
    target_at_pred = interpolate_polyline(target[..., :2], target[..., 2], pred_cumulative)  # target_at_pred: Tensor[B*64,16,3]
    forward = (pred_at_target[..., :2] - target[..., :2]).abs().mean(-1).mean(-1)  # forward: Tensor[B*64]
    backward = (target_at_pred[..., :2] - pred[..., :2]).abs().mean(-1).mean(-1)  # backward: Tensor[B*64]
    heading = 1.0 - (target_at_pred[..., 2] - pred[..., 2]).cos()  # heading: Tensor[B*64,16]
    return (0.5 * (forward + backward) + 0.5 * heading.mean(-1)).reshape(batch, count)  # return: Tensor[B,64]


def compute_sft_losses(pred: dict, batch: dict, cfg: Config) -> dict[str, torch.Tensor]:  # pred: dict[str,Any]; batch: dict[str,Any]; cfg: Config
    gt = batch["traj"]  # gt: Tensor[B,8,3]
    total = gt.new_zeros(())  # total: Tensor[]
    losses = {}  # losses: dict[str,Tensor[]]
    layers = len(pred["path_list"])  # layers: int
    gt_speed = target_speed_profile(gt, cfg)  # gt_speed: Tensor[B,8]
    ego_speed = ego_speed_from_status(batch["ego_status"], cfg)  # ego_speed: Tensor[B]
    for i, (paths, speeds, timed) in enumerate(  # i: int; paths: Tensor[B,64,16,3]; speeds: Tensor[B,64,8]; timed: Tensor[B,64,8,3]
            zip(pred["path_list"], pred["speed_list"], pred["timed_list"])):
        components = {
            "time": timed_imitation_per_proposal(timed, gt),
            "geo": path_imitation_per_proposal(paths, gt),
            "speed": (speeds - gt_speed[:, None]).abs().mean(-1),
            "dynamic": kinematic_violation(timed, cfg, ego_speed),
        }  # components: dict[str,Tensor[B,64]]
        per_proposal = (components["time"] + cfg.w_geo * components["geo"]
                        + cfg.w_speed * components["speed"]
                        + cfg.w_dynamic * components["dynamic"])  # per_proposal: Tensor[B,64]
        k = min(max(1, cfg.topk), paths.shape[1])  # k: int
        nearest = per_proposal.topk(k, dim=1, largest=False).values  # nearest: Tensor[B,K]
        weights = cfg.topk_decay ** torch.arange(k, device=gt.device, dtype=gt.dtype)  # weights: Tensor[K]
        weights = weights / weights.sum()  # weights: Tensor[K]
        layer_loss = (nearest * weights).sum(-1).mean()  # layer_loss: Tensor[]
        layer_weight = 1.0 if i in (0, layers - 1) else 0.3  # layer_weight: float
        losses[f"traj_l1_L{i}"] = layer_loss  # losses[...]: Tensor[]
        total = total + cfg.w_traj * layer_weight * layer_loss  # total: Tensor[]
        if i == layers - 1:
            selected = per_proposal.topk(k, dim=1, largest=False).indices  # selected: Tensor[B,K]
            for name, values in components.items():  # name: str; values: Tensor[B,64]
                losses[f"{name}_loss"] = (
                    values.gather(1, selected) * weights).sum(-1).mean()  # losses[...]: Tensor[]
        with torch.no_grad():
            layer_distance = torch.linalg.norm(
                timed[..., :2] - gt[:, None, ..., :2], dim=-1)  # layer_distance: Tensor[B,64,8]
            losses[f"traj_ade_oracle_L{i}"] = layer_distance.mean(-1).min(dim=1).values.mean()  # losses[...]: Tensor[]
            losses[f"traj_fde_oracle_L{i}"] = layer_distance[..., -1].min(dim=1).values.mean()  # losses[...]: Tensor[]
            if i > 0:
                previous = pred["timed_list"][i - 1]  # previous: Tensor[B,64,8,3]
                losses[f"refine_delta_L{i}"] = torch.linalg.norm(
                    timed[..., :2] - previous[..., :2], dim=-1).mean()  # losses[...]: Tensor[]

    losses["traj_l1"] = losses[f"traj_l1_L{layers - 1}"]  # losses['traj_l1']: Tensor[]
    final = pred["timed_list"][-1]  # final: Tensor[B,64,8,3]
    error = torch.linalg.norm(
        final[..., :2] - gt[:, None, ..., :2], dim=-1).mean(-1)  # error: Tensor[B,64]
    score_target = -error.detach() / 10.0  # score_target: Tensor[B,64]
    losses["score_reg"] = F.smooth_l1_loss(pred["proposal_scores"], score_target)  # losses['score_reg']: Tensor[]
    total = total + cfg.w_score * losses["score_reg"]  # total: Tensor[]

    with torch.no_grad():
        losses["traj_ade_oracle"] = error.min(dim=1).values.mean()  # losses['traj_ade_oracle']: Tensor[]
        best = error.argmin(dim=1)  # best: Tensor[B]
        selected = pred["proposal_scores"].argmax(dim=1)  # selected: Tensor[B]
        losses["score_hit"] = (selected == best).float().mean()  # losses['score_hit']: Tensor[]
        selected_error = torch.linalg.norm(
            pred["trajectory"][..., :2] - gt[..., :2], dim=-1)  # selected_error: Tensor[B,8]
        losses["traj_ade"] = selected_error.mean()  # losses['traj_ade']: Tensor[]
        losses["traj_fde"] = selected_error[:, -1].mean()  # losses['traj_fde']: Tensor[]
        losses["traj_l1_sel"] = F.l1_loss(pred["trajectory"], gt)  # losses['traj_l1_sel']: Tensor[]
        losses["traj_regret"] = (
            selected_error.mean(-1) - error.min(dim=1).values).mean()  # losses['traj_regret']: Tensor[]
        rank = (pred["proposal_scores"] > pred["proposal_scores"].gather(
            1, best[:, None])).sum(1)  # rank: Tensor[B]
        losses["oracle_rank_mean"] = rank.float().mean()  # losses['oracle_rank_mean']: Tensor[]
        top8 = pred["proposal_scores"].topk(
            min(8, cfg.num_proposals), dim=1).indices  # top8: Tensor[B,8]
        losses["oracle_at_8"] = (top8 == best[:, None]).any(1).float().mean()  # losses['oracle_at_8']: Tensor[]

    losses["loss"] = total  # losses['loss']: Tensor[]
    return losses  # return: dict[str,Tensor[]]


class WarmupCosine:
    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int,  # self: WarmupCosine; optimizer: torch.optim.Optimizer; total_steps: int
                 warmup_steps: int, base_lr: float):  # warmup_steps: int; base_lr: float
        self.optimizer = optimizer  # self.optimizer: torch.optim.Optimizer
        self.total_steps = max(1, total_steps)  # self.total_steps: int
        self.warmup_steps = max(1, warmup_steps)  # self.warmup_steps: int
        self.base_lr = base_lr  # self.base_lr: float
        self.step_num = 0  # self.step_num: int
        for group in optimizer.param_groups:  # group: dict[str,Any]
            group["lr"] = base_lr / self.warmup_steps  # group['lr']: float

    def step(self) -> float:  # self: WarmupCosine
        self.step_num += 1  # self.step_num: int
        if self.step_num <= self.warmup_steps:
            lr = self.base_lr * self.step_num / self.warmup_steps  # lr: float
        else:
            progress = (self.step_num - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )  # progress: float
            lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))  # lr: float
        for group in self.optimizer.param_groups:  # group: dict[str,Any]
            group["lr"] = lr  # group['lr']: float
        return lr  # return: float


def autocast_context(device: torch.device, enabled: bool):  # device: torch.device; enabled: bool
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=enabled and device.type == "cuda")  # return: torch.autocast


def footprint_corners(x: float, y: float, yaw: float,  # x: float; y: float; yaw: float
                      length: float, width: float) -> np.ndarray:  # length: float; width: float
    c, s = np.cos(yaw), np.sin(yaw)  # c: float; s: float
    local = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                      [-length / 2, width / 2], [-length / 2, -width / 2]],
                     dtype=np.float64)  # local: np.ndarray[4,2]
    return local @ np.array([[c, -s], [s, c]]).T + np.array([x, y])  # return: np.ndarray[4,2]


def polygon_to_grid(corners: np.ndarray, cfg: Config) -> np.ndarray:  # corners: np.ndarray[4,2]; cfg: Config
    pixel_size = cfg.bev_pixel_size / cfg.bev_map_stride  # pixel_size: float
    col = (corners[:, 1] - cfg.pc_y_min) / pixel_size  # col: np.ndarray[4]
    row = (corners[:, 0] - cfg.pc_x_min) / pixel_size  # row: np.ndarray[4]
    points = np.stack([col, row], axis=-1).reshape(-1, 1, 2).astype(np.int32)  # points: np.ndarray[4,1,2]
    mask = np.zeros(cfg.bev_map_size, dtype=np.uint8)  # mask: np.ndarray[100,100]
    cv2.fillConvexPoly(mask, points, 1)
    return mask  # return: np.ndarray[100,100]


def boxes_occupancy(boxes: np.ndarray, valid: np.ndarray, cfg: Config) -> np.ndarray:  # boxes: np.ndarray[A,7]; valid: np.ndarray[A]; cfg: Config
    occupancy = np.zeros(cfg.bev_map_size, dtype=np.uint8)  # occupancy: np.ndarray[100,100]
    for box, is_valid in zip(boxes, valid):  # box: np.ndarray[7]; is_valid: bool
        if not is_valid:
            continue
        x, y, yaw = float(box[0]), float(box[1]), float(box[6])  # x: float; y: float; yaw: float
        occupancy |= polygon_to_grid(footprint_corners(
            x, y, yaw, float(box[3]), float(box[4])
        ), cfg)  # occupancy: np.ndarray[100,100]
    return occupancy  # return: np.ndarray[100,100]


def step_occupancies(future_boxes: np.ndarray, future_valid: np.ndarray,  # future_boxes: np.ndarray[8,A,7]; future_valid: np.ndarray[8,A]
                     cfg: Config) -> list[np.ndarray]:  # cfg: Config
    return [boxes_occupancy(future_boxes[k], future_valid[k], cfg)
            for k in range(NUM_FUTURE)]  # return: list[np.ndarray[100,100],8]; k: int


def trajectory_terms(trajectory: np.ndarray, future_boxes: np.ndarray,  # trajectory: np.ndarray[8,3]; future_boxes: np.ndarray[8,A,7]
                     future_valid: np.ndarray, bev_map: np.ndarray,  # future_valid: np.ndarray[8,A]; bev_map: np.ndarray[100,100]
                     gt: np.ndarray, cfg: Config,  # gt: np.ndarray[8,3]; cfg: Config
                     occupancies: Optional[list[np.ndarray]] = None) -> dict[str, float]:  # occupancies: list[np.ndarray[100,100],8] | None
    occupancies = occupancies or step_occupancies(future_boxes, future_valid, cfg)  # occupancies: list[np.ndarray[100,100],8]
    collision = False  # collision: bool
    for k in range(NUM_FUTURE):  # k: int
        x, y, yaw = trajectory[k]  # x: float; y: float; yaw: float
        ego = polygon_to_grid(footprint_corners(
            float(x), float(y), float(yaw), cfg.ego_len + 2 * cfg.col_margin,
            cfg.ego_wid + 2 * cfg.col_margin
        ), cfg)  # ego: np.ndarray[100,100]
        if (ego & occupancies[k]).any():
            collision = True  # collision: bool
            break
    pixel_size = cfg.bev_pixel_size / cfg.bev_map_stride  # pixel_size: float
    rows = ((trajectory[:, 0] - cfg.pc_x_min) / pixel_size).astype(np.int64)  # rows: np.ndarray[8]
    cols = ((trajectory[:, 1] - cfg.pc_y_min) / pixel_size).astype(np.int64)  # cols: np.ndarray[8]
    height, width = cfg.bev_map_size  # height: int; width: int
    in_grid = ((rows >= 0) & (rows < height)
               & (cols >= 0) & (cols < width))  # in_grid: np.ndarray[8]
    drivable = np.zeros(NUM_FUTURE, dtype=bool)  # drivable: np.ndarray[8]
    for k in range(NUM_FUTURE):  # k: int
        if in_grid[k]:
            drivable[k] = bev_map[rows[k], cols[k]] in (1, 2)  # drivable[...]: bool
    lane = float(drivable.mean())  # lane: float
    progress = float(np.clip(trajectory[-1, 0] / 20.0, 0.0, 1.0))  # progress: float
    delta = normalize_angle(np.diff(trajectory[:, 2]))  # delta: np.ndarray[7]
    second_delta = np.abs(normalize_angle(np.diff(delta)))  # second_delta: np.ndarray[6]
    comfort = float(np.exp(-second_delta.mean()))  # comfort: float
    ade = float(np.linalg.norm(trajectory[:, :2] - gt[:, :2], axis=-1).mean())  # ade: float
    return {"col": float(collision), "lane": lane, "prog": progress,
            "comf": comfort, "ade": ade}  # return: dict[str,float]


def compute_rewards(sampled: np.ndarray, future_boxes: np.ndarray,  # sampled: np.ndarray[B,S,8,3]; future_boxes: np.ndarray[B,8,A,7]
                    future_valid: np.ndarray, bev_map: np.ndarray,  # future_valid: np.ndarray[B,8,A]; bev_map: np.ndarray[B,100,100]
                    gt: np.ndarray, cfg: Config,  # gt: np.ndarray[B,8,3]; cfg: Config
                    occupancies: Optional[list[list[np.ndarray]]] = None) -> np.ndarray:  # occupancies: list[list[np.ndarray[100,100],8],B] | None
    batch, count = sampled.shape[:2]  # batch: int; count: int
    rewards = np.zeros((batch, count), dtype=np.float32)  # rewards: np.ndarray[B,S]
    for b in range(batch):  # b: int
        occ = (occupancies[b] if occupancies is not None else
               step_occupancies(future_boxes[b], future_valid[b], cfg))  # occ: list[np.ndarray[100,100],8]
        for i in range(count):  # i: int
            terms = trajectory_terms(
                sampled[b, i], future_boxes[b], future_valid[b],
                bev_map[b], gt[b], cfg, occ
            )  # terms: dict[str,float]
            no_collision = 1.0 - terms["col"]  # no_collision: float
            rewards[b, i] = no_collision * (
                cfg.w_r_lane * terms["lane"] + cfg.w_r_prog * terms["prog"]
                + cfg.w_r_comf * terms["comf"]
            ) + cfg.w_r_gt * math.exp(-terms["ade"] / 2.0)  # rewards[...]: float
    return rewards  # return: np.ndarray[B,S]


def batch_occupancies(batch: dict, cfg: Config) -> list[list[np.ndarray]]:  # batch: dict[str,Any]; cfg: Config
    boxes = batch["future_boxes"].detach().cpu().numpy()  # boxes: np.ndarray[B,8,A,7]
    valid = batch["future_valid"].detach().cpu().numpy()  # valid: np.ndarray[B,8,A]
    return [step_occupancies(boxes[b], valid[b], cfg) for b in range(boxes.shape[0])]  # return: list[list[np.ndarray[100,100],8],B]; b: int


def resolve_device(name: str) -> torch.device:  # name: str
    device = torch.device(name)  # device: torch.device
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    return device  # return: torch.device



def sinusoidal_dt(dt_seconds: torch.Tensor, dim: int) -> torch.Tensor:  # dt_seconds: Tensor[B,N]; dim: int
    half = dim // 2  # half: int
    freqs = torch.exp(-math.log(10000.0) * torch.arange(
        half, device=dt_seconds.device, dtype=torch.float32) / half)  # freqs: Tensor[128]

    args = dt_seconds[..., None].float() * freqs  # args: Tensor[B,N,128]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # return: Tensor[B,N,256]


def bernstein_matrices(n_ctrl: int, steps: int) -> tuple[np.ndarray, np.ndarray]:  # n_ctrl: int; steps: int
    degree = n_ctrl - 1  # degree: int
    t = (np.arange(steps, dtype=np.float64) + 1.0) / steps  # t: np.ndarray[16]
    basis = np.zeros((steps, n_ctrl), dtype=np.float64)  # basis: np.ndarray[16,5]
    derivative = np.zeros((steps, n_ctrl), dtype=np.float64)  # derivative: np.ndarray[16,5]
    for j in range(n_ctrl):  # j: int
        basis[:, j] = math.comb(degree, j) * (1.0 - t) ** (degree - j) * t ** j  # basis[...]: np.ndarray[16]
    for j in range(degree):  # j: int
        b = math.comb(degree - 1, j) * (1.0 - t) ** (degree - 1 - j) * t ** j  # b: np.ndarray[16]
        derivative[:, j] -= degree * b  # derivative[...]: np.ndarray[16]
        derivative[:, j + 1] += degree * b  # derivative[...]: np.ndarray[16]
    return basis.astype(np.float32), derivative.astype(np.float32)  # return: tuple[np.ndarray[16,5],np.ndarray[16,5]]


def path_cumulative(xy: torch.Tensor) -> torch.Tensor:  # xy: Tensor[...,T,2]

    origin = xy.new_zeros(*xy.shape[:-2], 1, 2)  # origin: Tensor[...,1,2]
    points = torch.cat([origin, xy], dim=-2)  # points: Tensor[...,T+1,2]
    segments = torch.linalg.norm(points[..., 1:, :] - points[..., :-1, :], dim=-1)  # segments: Tensor[...,T]
    return torch.cat([xy.new_zeros(*xy.shape[:-2], 1), segments.cumsum(dim=-1)], dim=-1)  # return: Tensor[...,T+1]


def interpolate_polyline(xy: torch.Tensor, yaw: torch.Tensor,  # xy: Tensor[N,T,2]; yaw: Tensor[N,T]
                         queries: torch.Tensor, extrapolate: bool = False) -> torch.Tensor:  # queries: Tensor[N,Q]; extrapolate: bool

    batch, count = xy.shape[:2]  # batch: int; count: int
    if xy.shape[-1] != 2 or yaw.shape != (batch, count):
        raise ValueError("invalid polyline")
    origin = xy.new_zeros(batch, 1, 2)  # origin: Tensor[N,1,2]
    points = torch.cat([origin, xy], dim=1)  # points: Tensor[N,T+1,2]
    cumulative = path_cumulative(xy)  # cumulative: Tensor[N,T+1]
    total = cumulative[:, -1:]  # total: Tensor[N,1]
    clamped = queries.clamp_min(0.0)  # clamped: Tensor[N,Q]
    core = torch.minimum(clamped, total)  # core: Tensor[N,Q]
    indices = torch.searchsorted(cumulative.contiguous(), core.contiguous(), right=True)  # indices: Tensor[N,Q]
    indices = indices.clamp(min=1, max=count)  # indices: Tensor[N,Q]
    lower = indices - 1  # lower: Tensor[N,Q]

    def gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:  # values: Tensor[N,L]; index: Tensor[N,Q]
        return values.gather(1, index)  # return: Tensor[N,Q]

    s0 = gather(cumulative, lower)  # s0: Tensor[N,Q]
    s1 = gather(cumulative, indices)  # s1: Tensor[N,Q]
    p0 = points.gather(1, lower[..., None].expand(-1, -1, 2))  # p0: Tensor[N,Q,2]
    p1 = points.gather(1, indices[..., None].expand(-1, -1, 2))  # p1: Tensor[N,Q,2]
    y0 = gather(torch.cat([yaw.new_zeros(batch, 1), yaw], dim=1), lower)  # y0: Tensor[N,Q]
    y1 = gather(torch.cat([yaw.new_zeros(batch, 1), yaw], dim=1), indices)  # y1: Tensor[N,Q]
    weight = ((core - s0) / (s1 - s0).clamp_min(1e-6)).clamp(0.0, 1.0)  # weight: Tensor[N,Q]
    position = p0 + weight[..., None] * (p1 - p0)  # position: Tensor[N,Q,2]
    delta = torch.atan2(torch.sin(y1 - y0), torch.cos(y1 - y0))  # delta: Tensor[N,Q]
    heading = y0 + weight * delta  # heading: Tensor[N,Q]
    if extrapolate:
        tangent = points[:, -1] - points[:, -2]  # tangent: Tensor[N,2]
        tangent = tangent / torch.linalg.norm(tangent, dim=-1, keepdim=True).clamp_min(1e-6)  # tangent: Tensor[N,2]
        position = position + (clamped - total).clamp_min(0.0)[..., None] * tangent[:, None]  # position: Tensor[N,Q,2]
    heading = torch.atan2(torch.sin(heading), torch.cos(heading))  # heading: Tensor[N,Q]
    return torch.cat([position, heading[..., None]], dim=-1)  # return: Tensor[N,Q,3]


def ego_speed_from_status(ego_status: torch.Tensor, cfg: Any) -> torch.Tensor:  # ego_status: Tensor[B,4,11]; cfg: Any

    return torch.linalg.norm(
        ego_status[:, -1, 3:5].float(), dim=-1).clamp(0.0, cfg.max_speed)  # return: Tensor[B]


def target_speed_profile(gt: torch.Tensor, cfg: Any) -> torch.Tensor:  # gt: Tensor[B,8,3]; cfg: Any
    origin = gt.new_zeros(gt.shape[0], 1, 2)  # origin: Tensor[B,1,2]
    points = torch.cat([origin, gt[..., :2]], dim=1)  # points: Tensor[B,9,2]
    return torch.linalg.norm(points[:, 1:] - points[:, :-1], dim=-1) / cfg.future_dt  # return: Tensor[B,8]


def kinematic_violation(trajectories: torch.Tensor, cfg: Any,  # trajectories: Tensor[B,P,8,3]; cfg: Any
                        initial_speed: Optional[torch.Tensor] = None) -> torch.Tensor:  # initial_speed: Tensor[B] | None

    points = torch.cat([trajectories.new_zeros(*trajectories.shape[:-2], 1, 2),
                        trajectories[..., :2]], dim=-2)  # points: Tensor[B,P,9,2]
    distance = torch.linalg.norm(points[..., 1:, :] - points[..., :-1, :], dim=-1)  # distance: Tensor[B,P,8]
    speed = distance / cfg.future_dt  # speed: Tensor[B,P,8]
    previous_first = (speed[..., :1] if initial_speed is None else
                      initial_speed.to(speed.dtype).reshape(
                          initial_speed.shape[0], *([1] * (speed.ndim - 1))
                      ).expand_as(speed[..., :1]))  # previous_first: Tensor[B,P,1]
    previous = torch.cat([previous_first, speed[..., :-1]], dim=-1)  # previous: Tensor[B,P,8]
    acceleration = (speed - previous) / cfg.future_dt  # acceleration: Tensor[B,P,8]
    yaw = trajectories[..., 2]  # yaw: Tensor[B,P,8]
    yaw_previous = torch.cat([yaw.new_zeros(*yaw.shape[:-1], 1), yaw[..., :-1]], dim=-1)  # yaw_previous: Tensor[B,P,8]
    delta_yaw = torch.atan2((yaw - yaw_previous).sin(), (yaw - yaw_previous).cos())  # delta_yaw: Tensor[B,P,8]
    delta_yaw = delta_yaw * (distance > 1e-3).to(distance.dtype)  # delta_yaw: Tensor[B,P,8]
    curvature = delta_yaw / distance.clamp_min(0.05)  # curvature: Tensor[B,P,8]
    lateral = speed.square() * curvature.abs()  # lateral: Tensor[B,P,8]
    violations = torch.stack([
        F.relu(acceleration - cfg.max_accel) / cfg.max_accel,
        F.relu(-acceleration - cfg.max_decel) / cfg.max_decel,
        F.relu(lateral - cfg.max_lat_acc) / cfg.max_lat_acc,
        F.relu(curvature.abs() - cfg.max_curvature) / cfg.max_curvature,
    ], dim=-1)  # violations: Tensor[B,P,8,4]
    return violations.amax(dim=(-1, -2)).clamp(max=10.0)  # return: Tensor[B,P]


class LoRAQKV(nn.Module):

    def __init__(self, qkv: nn.Linear, rank: int):  # self: LoRAQKV; qkv: nn.Linear; rank: int
        super().__init__()
        self.dim = qkv.in_features  # self.dim: int
        self.qkv = qkv  # self.qkv: nn.Linear
        self.linear_a_q = nn.Linear(self.dim, rank, bias=False)  # self.linear_a_q: nn.Linear
        self.linear_b_q = nn.Linear(rank, self.dim, bias=False)  # self.linear_b_q: nn.Linear
        self.linear_a_v = nn.Linear(self.dim, rank, bias=False)  # self.linear_a_v: nn.Linear
        self.linear_b_v = nn.Linear(rank, self.dim, bias=False)  # self.linear_b_v: nn.Linear
        nn.init.kaiming_uniform_(self.linear_a_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear_a_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b_q.weight)
        nn.init.zeros_(self.linear_b_v.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # self: LoRAQKV; x: Tensor[N,T,384]
        qkv = self.qkv(x)  # qkv: Tensor[N,T,1152]
        q = qkv[..., :self.dim] + self.linear_b_q(self.linear_a_q(x))  # q: Tensor[N,T,384]
        v = qkv[..., 2 * self.dim:] + self.linear_b_v(self.linear_a_v(x))  # v: Tensor[N,T,384]
        return torch.cat([q, qkv[..., self.dim:2 * self.dim], v], dim=-1)  # return: Tensor[N,T,1152]


class DinoEncoder(nn.Module):

    def __init__(self, cfg: MHybridConfig, weights_path: str):  # self: DinoEncoder; cfg: MHybridConfig; weights_path: str
        super().__init__()
        import timm
        from safetensors import safe_open
        model = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(weights_path)},
            img_size=(cfg.image_h, cfg.image_w),
            num_classes=0,
            dynamic_img_pad=True,
        )  # model: nn.Module
        with safe_open(str(weights_path), framework="pt") as f:  # f: safetensors.safe_open
            for key in ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight"):  # key: str
                if not torch.equal(model.state_dict()[key], f.get_tensor(key)):
                    raise RuntimeError(f"pretrained weight mismatch: {key}")
        for parameter in model.parameters():  # parameter: nn.Parameter
            parameter.requires_grad = False  # parameter.requires_grad: bool
        for block in model.blocks:  # block: nn.Module
            block.attn.qkv = LoRAQKV(block.attn.qkv, cfg.lora_rank)  # block.attn.qkv: LoRAQKV
        self.model = model  # self.model: nn.Module
        self.embed_dim = model.num_features  # self.embed_dim: int
        self.neck = nn.Linear(self.embed_dim, cfg.d_model)  # self.neck: nn.Linear
        self.patch_size = int(model.patch_embed.patch_size[0])  # self.patch_size: int
        self.num_prefix = int(model.num_prefix_tokens)  # self.num_prefix: int
        self.grid_h = cfg.image_h // self.patch_size  # self.grid_h: int
        self.grid_w = cfg.image_w // self.patch_size  # self.grid_w: int
        self.num_patches = self.grid_h * self.grid_w  # self.num_patches: int
        yy, xx = torch.meshgrid(
            torch.arange(self.grid_h, dtype=torch.float32),
            torch.arange(self.grid_w, dtype=torch.float32), indexing="ij")  # yy: Tensor[24,40]; xx: Tensor[24,40]

        xx = (xx + 0.5) / self.grid_w * 2.0 - 1.0  # xx: Tensor[24,40]
        yy = (yy + 0.5) / self.grid_h * 2.0 - 1.0  # yy: Tensor[24,40]
        self.register_buffer("patch_coords", torch.stack([xx, yy], dim=-1).reshape(-1, 2))  # patch_coords: Tensor[960,2]

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # self: DinoEncoder; images: Tensor[N,3,384,640]

        features = self.model.forward_features(images)  # features: Tensor[N,N_prefix+960,384]
        expected = self.num_prefix + self.num_patches  # expected: int
        if features.ndim != 3 or features.shape[1] != expected:
            raise RuntimeError(
                f"DINO 输出长度 {tuple(features.shape)} 与预期前缀+patch 数 {expected} 不一致")
        patches = features[:, self.num_prefix:]  # patches: Tensor[N,960,384]
        return self.neck(patches)  # return: Tensor[N,960,256]


class HybridPatchSelector(nn.Module):


    def __init__(self, dim: int, noise: float, uniform_ratio: float):  # self: HybridPatchSelector; dim: int; noise: float; uniform_ratio: float
        super().__init__()
        if not 0.0 < uniform_ratio < 1.0:
            raise ValueError("patch_uniform_ratio 必须位于 (0,1)")
        self.noise = float(noise)  # self.noise: float
        self.uniform_ratio = float(uniform_ratio)  # self.uniform_ratio: float
        hidden = max(16, dim // 4)  # hidden: int
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))  # self.score: nn.Sequential

    def forward(self, features: torch.Tensor, coords: torch.Tensor,  # self: HybridPatchSelector; features: Tensor[N,960,256]; coords: Tensor[960,2] | Tensor[N,960,2]
                keep: int) -> dict[str, torch.Tensor]:  # keep: int

        n, p, _ = features.shape  # n: int; p: int; _: int
        if keep < 0:
            raise ValueError("patch keep 必须大于等于 0")
        k = p if keep == 0 else min(keep, p)  # k: int
        if k < 2:
            raise ValueError("hybrid 每路至少需要保留 2 个 patch")
        if coords.ndim == 2:
            coords = coords[None].expand(n, -1, -1)  # coords: Tensor[N,960,2]
        raw_logits = self.score(features).squeeze(-1)  # raw_logits: Tensor[N,960]
        if k == p:
            indices = torch.arange(p, device=features.device)[None].expand(n, -1)  # indices: Tensor[N,960]
            learned_mask = None  # learned_mask: None
        else:
            selection_scores = raw_logits  # selection_scores: Tensor[N,960]
            if self.training and self.noise > 0:
                selection_scores = selection_scores + torch.randn_like(selection_scores) * self.noise  # selection_scores: Tensor[N,960]
            uniform_count = min(k - 1, max(1, int(round(k * self.uniform_ratio))))  # uniform_count: int
            learned_count = k - uniform_count  # learned_count: int
            uniform_indices = torch.linspace(
                0, p - 1, steps=uniform_count, device=features.device).round().long()  # uniform_indices: Tensor[U]
            uniform_indices = uniform_indices[None].expand(n, -1)  # uniform_indices: Tensor[N,U]
            is_uniform = torch.zeros(
                (n, p), dtype=torch.bool, device=features.device).scatter_(1, uniform_indices, True)  # is_uniform: Tensor[N,960]
            candidate_scores = selection_scores.masked_fill(is_uniform, -torch.inf)  # candidate_scores: Tensor[N,960]
            learned_indices = candidate_scores.topk(
                learned_count, dim=1, largest=True, sorted=False).indices  # learned_indices: Tensor[N,L]
            indices = torch.cat([uniform_indices, learned_indices], dim=1)  # indices: Tensor[N,K]
            learned_mask = torch.cat([
                torch.zeros_like(uniform_indices, dtype=torch.bool),
                torch.ones_like(learned_indices, dtype=torch.bool)], dim=1)  # learned_mask: Tensor[N,K]
            indices, order = indices.sort(dim=1)  # indices: Tensor[N,K]; order: Tensor[N,K]
            learned_mask = learned_mask.gather(1, order)  # learned_mask: Tensor[N,K]

        gather = indices[..., None]  # gather: Tensor[N,K,1]
        selected = features.gather(1, gather.expand(-1, -1, features.shape[-1]))  # selected: Tensor[N,K,256]
        selected_coords = coords.gather(1, gather.expand(-1, -1, 2))  # selected_coords: Tensor[N,K,2]
        if learned_mask is not None:
            selected_raw = raw_logits.gather(1, indices)  # selected_raw: Tensor[N,K]
            gate = 2.0 * torch.sigmoid(selected_raw)  # gate: Tensor[N,K]

            gate = torch.where(learned_mask, gate, torch.ones_like(gate))  # gate: Tensor[N,K]
            selected = selected * gate.unsqueeze(-1)  # selected: Tensor[N,K,256]
        valid = torch.ones((n, k), dtype=torch.bool, device=features.device)  # valid: Tensor[N,K]
        return {"tokens": selected, "coords": selected_coords, "valid": valid}  # return: dict[str,Tensor[N,K,256] | Tensor[N,K,2] | Tensor[N,K]]


class PaPEContextAttention(nn.Module):





    def __init__(self, dim: int, heads: int, m: int, dropout: float):  # self: PaPEContextAttention; dim: int; heads: int; m: int; dropout: float
        super().__init__()
        if dim % heads:
            raise ValueError("d_model 必须能被 planner_heads 整除")
        if m < 1:
            raise ValueError("pape_m 必须大于等于 1")
        self.dim = dim  # self.dim: int
        self.heads = heads  # self.heads: int
        self.head_dim = dim // heads  # self.head_dim: int
        self.m = m  # self.m: int
        self.dropout = dropout  # self.dropout: float
        self.qkv = nn.Linear(dim, dim * 3)  # self.qkv: nn.Linear
        self.out_proj = nn.Linear(dim, dim)  # self.out_proj: nn.Linear
        self.w_p = nn.Parameter(torch.empty(heads, m, 3))  # self.w_p: nn.Parameter[H,m,3]
        self.a_proj = nn.Linear(dim, heads * m)  # self.a_proj: nn.Linear
        self.b_proj = nn.Linear(dim, heads * m)  # self.b_proj: nn.Linear
        nn.init.normal_(self.w_p, std=0.02)
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, -2.0)
        nn.init.zeros_(self.b_proj.weight)
        nn.init.zeros_(self.b_proj.bias)

    def forward(self, x: torch.Tensor, positions: torch.Tensor,  # self: PaPEContextAttention; x: Tensor[B,N,D]; positions: Tensor[B,N,3]
                valid: torch.Tensor) -> torch.Tensor:  # valid: Tensor[B,N]

        bsz, count, _ = x.shape  # bsz: int; count: int; _: int
        h, hd, m = self.heads, self.head_dim, self.m  # h: int; hd: int; m: int
        qkv = self.qkv(x).float().reshape(bsz, count, 3, h, hd).permute(2, 0, 3, 1, 4)  # qkv: Tensor[3,B,H,N,hd]
        q, k, v = qkv.unbind(0)  # q: Tensor[B,H,N,hd]; k: Tensor[B,H,N,hd]; v: Tensor[B,H,N,hd]
        r = positions.float()  # r: Tensor[B,N,3]
        r_h = r[:, None].expand(-1, h, -1, -1)  # r_h: Tensor[B,H,N,3]
        a = -F.softplus(self.a_proj(x).float()).reshape(bsz, count, h, m).permute(0, 2, 1, 3)  # a: Tensor[B,H,N,m]
        b = self.b_proj(x).float().reshape(bsz, count, h, m).permute(0, 2, 1, 3)  # b: Tensor[B,H,N,m]


        matrix = torch.einsum("hmu,bhnm,hmv->bhnuv", self.w_p, a, self.w_p)  # matrix: Tensor[B,H,N,3,3]
        matrix_r = torch.einsum("bhnuv,bhnv->bhnu", matrix, r_h)  # matrix_r: Tensor[B,H,N,3]
        r_matrix_r = (r_h * matrix_r).sum(-1, keepdim=True)  # r_matrix_r: Tensor[B,H,N,1]
        direction = torch.einsum("hmu,bhnm->bhnu", self.w_p, b)  # direction: Tensor[B,H,N,3]
        direction_r = (direction * r_h).sum(-1, keepdim=True)  # direction_r: Tensor[B,H,N,1]
        outer_r = torch.einsum("bhnu,bhnv->bhnuv", r_h, r_h).flatten(-2)  # outer_r: Tensor[B,H,N,9]
        ones = torch.ones_like(r_matrix_r)  # ones: Tensor[B,H,N,1]

        query = torch.cat([
            q, r_matrix_r, matrix.flatten(-2), -2.0 * matrix_r, direction, -direction_r
        ], dim=-1)  # query: Tensor[B,H,N,hd+17]
        key = torch.cat([k, ones, outer_r, r_h, r_h, ones], dim=-1)  # key: Tensor[B,H,N,hd+17]
        attention_mask = valid[:, None, None, :]  # attention_mask: Tensor[B,1,1,N]


        kernel_dim = math.ceil((hd + 19) / 8) * 8  # kernel_dim: int
        query = F.pad(query, (0, kernel_dim - query.shape[-1]))  # query: Tensor[B,H,N,K]
        key = F.pad(key, (0, kernel_dim - key.shape[-1]))  # key: Tensor[B,H,N,K]
        value = F.pad(v, (0, kernel_dim - hd))  # value: Tensor[B,H,N,K]
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=1.0 / math.sqrt(hd))[..., :hd]  # attended: Tensor[B,H,N,hd]
        attended = attended.transpose(1, 2).reshape(bsz, count, self.dim)  # attended: Tensor[B,N,D]
        return self.out_proj(attended.to(x.dtype))  # return: Tensor[B,N,D]


class PaPEContextBlock(nn.Module):
    def __init__(self, dim: int, heads: int, m: int, dropout: float):  # self: PaPEContextBlock; dim: int; heads: int; m: int; dropout: float
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)  # self.norm1: nn.LayerNorm
        self.attn = PaPEContextAttention(dim, heads, m, dropout)  # self.attn: PaPEContextAttention
        self.norm2 = nn.LayerNorm(dim)  # self.norm2: nn.LayerNorm
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))  # self.ffn: nn.Sequential
        self.drop = nn.Dropout(dropout)  # self.drop: nn.Dropout

    def forward(self, x: torch.Tensor, positions: torch.Tensor,  # self: PaPEContextBlock; x: Tensor[B,N,D]; positions: Tensor[B,N,3]
                valid: torch.Tensor) -> torch.Tensor:  # valid: Tensor[B,N]
        x = x + self.drop(self.attn(self.norm1(x), positions, valid))  # x: Tensor[B,N,D]
        return x + self.drop(self.ffn(self.norm2(x)))  # return: Tensor[B,N,D]


class DecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float = 0.1):  # self: DecoderBlock; dim: int; heads: int; ffn_dim: int; dropout: float
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)  # self.norm1: nn.LayerNorm
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)  # self.self_attn: nn.MultiheadAttention
        self.norm_kv = nn.LayerNorm(dim)  # self.norm_kv: nn.LayerNorm
        self.norm_q = nn.LayerNorm(dim)  # self.norm_q: nn.LayerNorm
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)  # self.cross_attn: nn.MultiheadAttention
        self.norm3 = nn.LayerNorm(dim)  # self.norm3: nn.LayerNorm
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, dim))  # self.ffn: nn.Sequential
        self.drop = nn.Dropout(dropout)  # self.drop: nn.Dropout

    def forward(self, x: torch.Tensor, context: torch.Tensor,  # self: DecoderBlock; x: Tensor[B,N,D]; context: Tensor[B,M,D]
                context_valid: Optional[torch.Tensor] = None) -> torch.Tensor:  # context_valid: Tensor[B,M] | None
        norm = self.norm1(x)  # norm: Tensor[B,N,D]
        x = x + self.drop(self.self_attn(norm, norm, norm, need_weights=False)[0])  # x: Tensor[B,N,D]
        key_value = self.norm_kv(context)  # key_value: Tensor[B,M,D]

        padding_mask = None if context_valid is None else ~context_valid  # padding_mask: Tensor[B,M] | None
        x = x + self.drop(self.cross_attn(
            self.norm_q(x), key_value, key_value, key_padding_mask=padding_mask,
            need_weights=False)[0])  # x: Tensor[B,N,D]
        return x + self.drop(self.ffn(self.norm3(x)))  # return: Tensor[B,N,D]


class ProposalPlanner(nn.Module):
    def __init__(self, cfg: MHybridConfig):  # self: ProposalPlanner; cfg: MHybridConfig
        super().__init__()
        self.cfg = cfg  # self.cfg: MHybridConfig
        if cfg.decoder_layers < 1:
            raise ValueError("decoder_layers（独立 decoder block 数）必须大于等于 1")
        if cfg.bezier_n_ctrl < 2:
            raise ValueError("bezier_n_ctrl 必须大于等于 2")
        self.steps = NUM_FUTURE  # self.steps: int
        self.n_ctrl = cfg.bezier_n_ctrl  # self.n_ctrl: int
        self.head_dim = (self.n_ctrl - 1) * 2  # self.head_dim: int
        self.path_samples = int(getattr(cfg, "path_samples", 16))  # self.path_samples: int
        if self.path_samples < 2:
            raise ValueError("path_samples 必须大于等于 2")

        basis, derivative = bernstein_matrices(self.n_ctrl, self.path_samples)  # basis: np.ndarray[16,5]; derivative: np.ndarray[16,5]
        self.register_buffer("bern", torch.from_numpy(basis))  # bern: Tensor[16,5]
        self.register_buffer("bern_dot", torch.from_numpy(derivative))  # bern_dot: Tensor[16,5]
        dim = cfg.d_model  # dim: int
        self.proposal_embed = nn.Embedding(cfg.num_proposals, dim)  # self.proposal_embed: nn.Embedding
        self.ego_mlp = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim))  # self.ego_mlp: nn.Sequential
        self.dt_embed = nn.Linear(dim, dim)  # self.dt_embed: nn.Linear
        self.ego_motion_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))  # self.ego_motion_mlp: nn.Sequential
        self.patch_xy_embed = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))  # self.patch_xy_embed: nn.Sequential
        self.camera_embed = nn.Embedding(len(CAMS_CURRENT), dim)  # self.camera_embed: nn.Embedding
        self.context_blocks = nn.ModuleList([
            PaPEContextBlock(dim, cfg.planner_heads, cfg.pape_m, cfg.context_dropout)
            for _ in range(cfg.pape_context_layers)])  # self.context_blocks: nn.ModuleList[PaPEContextBlock]; _: int
        self.init_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.head_dim))  # self.init_head: nn.Sequential
        self.decoder = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.decoder_layers)])  # self.decoder: nn.ModuleList[DecoderBlock]; _: int
        self.refine_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.head_dim))
            for _ in range(cfg.decoder_layers)])  # self.refine_heads: nn.ModuleList[nn.Sequential]; _: int
        self.speed_init_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.steps))  # self.speed_init_head: nn.Sequential
        self.speed_refine_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.steps))
            for _ in range(cfg.decoder_layers)])  # self.speed_refine_heads: nn.ModuleList[nn.Sequential]; _: int
        for head in (self.speed_init_head, *self.speed_refine_heads):  # head: nn.Sequential
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.pos_embed = nn.Sequential(
            nn.Linear(self.steps * 3, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))  # self.pos_embed: nn.Sequential
        self.scorer = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2) for _ in range(cfg.scorer_layers)])  # self.scorer: nn.ModuleList[DecoderBlock]; _: int
        self.quality_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))  # self.quality_head: nn.Sequential

    def raw_to_control(self, raw: torch.Tensor) -> torch.Tensor:  # self: ProposalPlanner; raw: Tensor[B,64,8]

        delta = raw.reshape(*raw.shape[:2], self.n_ctrl - 1, 2)  # delta: Tensor[B,64,4,2]
        return torch.cat([delta.new_zeros(*delta.shape[:2], 1, 2), delta], dim=2)  # return: Tensor[B,64,5,2]

    def control_to_path(self, control: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # self: ProposalPlanner; control: Tensor[B,64,5,2]

        xy = torch.einsum("kc,bncd->bnkd", self.bern, control)  # xy: Tensor[B,64,16,2]
        tangent = torch.einsum("kc,bncd->bnkd", self.bern_dot, control)  # tangent: Tensor[B,64,16,2]
        yaw = torch.atan2(tangent[..., 1], tangent[..., 0])  # yaw: Tensor[B,64,16]
        return torch.cat([xy, yaw[..., None]], dim=-1), tangent  # return: tuple[Tensor[B,64,16,3],Tensor[B,64,16,2]]

    def head_to_path(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # self: ProposalPlanner; raw: Tensor[B,64,8]
        return self.control_to_path(self.raw_to_control(raw))  # return: tuple[Tensor[B,64,16,3],Tensor[B,64,16,2]]

    def speed_profile(self, raw: torch.Tensor, ego_speed: torch.Tensor) -> torch.Tensor:  # self: ProposalPlanner; raw: Tensor[B,64,8]; ego_speed: Tensor[B]

        anchor = (ego_speed.to(raw.dtype) / self.cfg.max_speed).clamp(1e-4, 1.0 - 1e-4)  # anchor: Tensor[B]
        anchor = torch.logit(anchor)[:, None, None]  # anchor: Tensor[B,1,1]
        return self.cfg.max_speed * torch.sigmoid(raw + anchor)  # return: Tensor[B,64,8]

    def retime_profile(self, paths: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:  # self: ProposalPlanner; paths: Tensor[B,64,16,3]; speeds: Tensor[B,64,8]

        batch, count = paths.shape[:2]  # batch: int; count: int
        flat = paths.reshape(batch * count, *paths.shape[2:])  # flat: Tensor[B*64,16,3]
        queries = (speeds * self.cfg.future_dt).cumsum(dim=-1).reshape(
            batch * count, self.steps)  # queries: Tensor[B*64,8]
        timed = interpolate_polyline(flat[..., :2], flat[..., 2], queries, True)  # timed: Tensor[B*64,8,3]
        return timed.reshape(batch, count, self.steps, 3)  # return: Tensor[B,64,8,3]

    def _prepare_view(self, view: dict, frame_times: torch.Tensor,  # self: ProposalPlanner; view: dict[str,Any]; frame_times: Tensor[B,V] | Tensor[B,1]
                      motions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # motions: Tensor[B,V,3] | Tensor[B,1,3]





        tokens = view["tokens"]  # tokens: Tensor[B,N,256]
        coords = view["coords"]  # coords: Tensor[B,N,2]
        if tokens.ndim != 3 or coords.shape[:2] != tokens.shape[:2]:
            raise ValueError(f"invalid flattened view: tokens={tokens.shape}, coords={coords.shape}")
        batch, _, dim = tokens.shape  # batch: int; _: int; dim: int
        views = len(view["cameras"])  # views: int
        view_index = torch.as_tensor(
            view["view_index"], device=tokens.device, dtype=torch.long)  # view_index: Tensor[N]
        if view_index.ndim != 1 or view_index.shape[0] != tokens.shape[1]:
            raise ValueError("view_index 必须与扁平 token 数一致")
        camera_ids = torch.as_tensor(view["cameras"], device=tokens.device, dtype=torch.long)  # camera_ids: Tensor[V]
        camera = self.camera_embed(camera_ids[view_index])[None]  # camera: Tensor[1,N,256]
        xy = self.patch_xy_embed(coords)  # xy: Tensor[B,N,256]

        if frame_times.shape[1] == 1 and views > 1:
            frame_times = frame_times.expand(batch, views)  # frame_times: Tensor[B,V]
        if motions.shape[1] == 1 and views > 1:
            motions = motions.expand(batch, views, -1)  # motions: Tensor[B,V,3]
        if frame_times.shape != (batch, views) or motions.shape != (batch, views, 3):
            raise ValueError(
                f"视图数={views}，但 frame_times={frame_times.shape}、motions={motions.shape}")
        times = frame_times.index_select(1, view_index)  # times: Tensor[B,N]
        motion = motions.index_select(1, view_index)  # motion: Tensor[B,N,3]
        tokens = (tokens + xy + camera + self.dt_embed(sinusoidal_dt(times, dim))
                  + self.ego_motion_mlp(motion))  # tokens: Tensor[B,N,256]
        positions = torch.cat([coords, (times / self.cfg.pape_time_scale).unsqueeze(-1)], dim=-1)  # positions: Tensor[B,N,3]
        return tokens, positions, view["valid"]  # return: tuple[Tensor[B,N,256],Tensor[B,N,3],Tensor[B,N]]

    def build_context(self, current: dict, history: dict,  # self: ProposalPlanner; current: dict[str,Any]; history: dict[str,Any]
                      ego_status: torch.Tensor, ego_motion: torch.Tensor,  # ego_status: Tensor[B,4,11]; ego_motion: Tensor[B,4,3]
                      frame_dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # frame_dt: Tensor[B,4]
        batch = current["tokens"].shape[0]  # batch: int
        dim = self.cfg.d_model  # dim: int
        ego_token = self.ego_mlp(ego_status[:, -1, 3:])[:, None]  # ego_token: Tensor[B,1,256]
        current_tokens, current_pos, current_valid = self._prepare_view(
            current, frame_dt[:, -1:], ego_motion[:, -1:])  # current_tokens: Tensor[B,288,256]; current_pos: Tensor[B,288,3]; current_valid: Tensor[B,288]
        history_tokens, history_pos, history_valid = self._prepare_view(
            history, frame_dt[:, :3], ego_motion[:, :3])  # history_tokens: Tensor[B,288,256]; history_pos: Tensor[B,288,3]; history_valid: Tensor[B,288]
        context = torch.cat([current_tokens, history_tokens, ego_token], dim=1)  # context: Tensor[B,577,256]
        positions = torch.cat([
            current_pos, history_pos,
            context.new_zeros((batch, 1, 3), dtype=current_pos.dtype)
        ], dim=1)  # positions: Tensor[B,577,3]
        valid = torch.cat([
            current_valid, history_valid,
            torch.ones((batch, 1), dtype=torch.bool, device=context.device)
        ], dim=1)  # valid: Tensor[B,577]
        for block in self.context_blocks:  # block: PaPEContextBlock
            context = block(context, positions, valid)  # context: Tensor[B,577,256]
        return context, ego_token, valid  # return: tuple[Tensor[B,577,256],Tensor[B,1,256],Tensor[B,577]]

    def score_trajectories(self, trajectories: torch.Tensor, context: torch.Tensor,  # self: ProposalPlanner; trajectories: Tensor[B,64,8,3]; context: Tensor[B,M,256]
                           ego_token: torch.Tensor, context_valid: torch.Tensor) -> torch.Tensor:  # ego_token: Tensor[B,1,256]; context_valid: Tensor[B,M]
        if trajectories.ndim != 4 or trajectories.shape[-2:] != (self.steps, 3):
            raise ValueError(f"invalid trajectory shape: {tuple(trajectories.shape)}")
        batch, count = trajectories.shape[:2]  # batch: int; count: int
        proposals = trajectories.detach() if self.cfg.planner_score_detach else trajectories  # proposals: Tensor[B,64,8,3]
        embedded = self.pos_embed(proposals.reshape(batch, count, -1))  # embedded: Tensor[B,64,256]
        for block in self.scorer:  # block: DecoderBlock
            embedded = block(embedded, context, context_valid)  # embedded: Tensor[B,64,256]
        return self.quality_head(embedded + ego_token).squeeze(-1)  # return: Tensor[B,64]

    def forward(self, current: dict, history: dict,  # self: ProposalPlanner; current: dict[str,Any]; history: dict[str,Any]
                ego_status: torch.Tensor, ego_motion: torch.Tensor,  # ego_status: Tensor[B,4,11]; ego_motion: Tensor[B,4,3]
                frame_dt: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:  # frame_dt: Tensor[B,4]
        batch = current["tokens"].shape[0]  # batch: int
        context, ego_token, context_valid = self.build_context(
            current, history, ego_status, ego_motion, frame_dt)  # context: Tensor[B,577,256]; ego_token: Tensor[B,1,256]; context_valid: Tensor[B,577]
        tokens = self.proposal_embed.weight[None] + ego_token  # tokens: Tensor[B,64,256]
        ego_speed = ego_speed_from_status(ego_status, self.cfg)  # ego_speed: Tensor[B]
        path_list, speed_list, timed_list, tangent_list = [], [], [], []  # path_list: list[Tensor[B,64,16,3],L+1]; speed_list: list[Tensor[B,64,8],L+1]; timed_list: list[Tensor[B,64,8,3],L+1]; tangent_list: list[Tensor[B,64,16,2],L+1]
        path, tangent = self.head_to_path(self.init_head(tokens))  # path: Tensor[B,64,16,3]; tangent: Tensor[B,64,16,2]
        speed = self.speed_profile(self.speed_init_head(tokens), ego_speed)  # speed: Tensor[B,64,8]
        path_list.append(path)
        speed_list.append(speed)
        timed_list.append(self.retime_profile(path, speed))
        tangent_list.append(tangent)
        for block, path_head, speed_head in zip(  # block: DecoderBlock; path_head: nn.Sequential; speed_head: nn.Sequential
                self.decoder, self.refine_heads, self.speed_refine_heads):
            tokens = block(tokens, context, context_valid)  # tokens: Tensor[B,64,256]
            path, tangent = self.head_to_path(path_head(tokens))  # path: Tensor[B,64,16,3]; tangent: Tensor[B,64,16,2]
            speed = self.speed_profile(speed_head(tokens), ego_speed)  # speed: Tensor[B,64,8]
            path_list.append(path)
            speed_list.append(speed)
            timed_list.append(self.retime_profile(path, speed))
            tangent_list.append(tangent)
        final = timed_list[-1]  # final: Tensor[B,64,8,3]
        scores = self.score_trajectories(final, context, ego_token, context_valid)  # scores: Tensor[B,64]
        selected = scores.argmax(dim=1)  # selected: Tensor[B]
        trajectory = final[torch.arange(batch, device=final.device), selected]  # trajectory: Tensor[B,8,3]
        return {
            "trajectory": trajectory,

            "proposal_list": timed_list,
            "path_list": path_list,
            "speed_list": speed_list,
            "timed_list": timed_list,
            "tangent_list": tangent_list,
            "proposal_scores": scores,
        }  # return: dict[str,Any]


class MHybridModel(nn.Module):
    def __init__(self, cfg: MHybridConfig, weights_path: str):  # self: MHybridModel; cfg: MHybridConfig; weights_path: str
        super().__init__()
        if cfg.pape_context_layers < 0:
            raise ValueError("pape_context_layers 不能小于 0")
        if cfg.pape_time_scale <= 0:
            raise ValueError("pape_time_scale 必须大于 0")
        self.cfg = cfg  # self.cfg: MHybridConfig
        self.encoder = DinoEncoder(cfg, weights_path)  # self.encoder: DinoEncoder
        self.patch_selector = HybridPatchSelector(
            cfg.d_model, cfg.patch_selector_noise, cfg.patch_uniform_ratio)  # self.patch_selector: HybridPatchSelector
        self.planner = ProposalPlanner(cfg)  # self.planner: ProposalPlanner

    def encode(self, images: torch.Tensor, cameras: list[int],  # self: MHybridModel; images: Tensor[B,V,3,384,640]; cameras: list[int,V]
               keep: int | tuple[int, ...] | list[int]) -> dict:  # keep: int | tuple[int,...] | list[int]





        batch, count = images.shape[:2]  # batch: int; count: int
        if len(cameras) != count:
            raise ValueError(f"cameras 数量={len(cameras)} 与图像路数={count} 不一致")
        keeps = [int(keep)] * count if isinstance(keep, int) else [int(k) for k in keep]  # keeps: list[int,V]; k: int
        if len(keeps) != count or any(k < 0 for k in keeps):  # k: int
            raise ValueError(f"keep 必须包含 {count} 个非负预算，实际为 {keeps}")

        flat = images.reshape(batch * count, *images.shape[2:])  # flat: Tensor[B*V,3,384,640]
        features = self.encoder(flat).reshape(batch, count, -1, self.cfg.d_model)  # features: Tensor[B,V,960,256]
        token_parts, coord_parts, valid_parts, index_parts = [], [], [], []  # token_parts: list[Tensor[B,K,256],V]; coord_parts: list[Tensor[B,K,2],V]; valid_parts: list[Tensor[B,K],V]; index_parts: list[Tensor[K],V]
        kept_per_view = []  # kept_per_view: list[int,V]
        for view_id, view_keep in enumerate(keeps):  # view_id: int; view_keep: int
            selected = self.patch_selector(
                features[:, view_id], self.encoder.patch_coords, view_keep)  # selected: dict[str,Tensor[B,K,256] | Tensor[B,K,2] | Tensor[B,K]]
            selected_tokens = selected["tokens"]  # selected_tokens: Tensor[B,K,256]
            kept = selected_tokens.shape[1]  # kept: int
            kept_per_view.append(kept)
            token_parts.append(selected_tokens)
            coord_parts.append(selected["coords"])
            valid_parts.append(selected["valid"])
            index_parts.append(torch.full(
                (kept,), view_id, dtype=torch.long, device=features.device))
        return {
            "tokens": torch.cat(token_parts, dim=1),
            "coords": torch.cat(coord_parts, dim=1),
            "valid": torch.cat(valid_parts, dim=1),
            "view_index": torch.cat(index_parts, dim=0),
            "cameras": list(cameras),
            "kept_per_view": kept_per_view,
        }  # return: dict[str,Any]

    def encode_batch(self, batch: dict) -> tuple[dict, dict]:  # self: MHybridModel; batch: dict[str,Any]
        current_keep = (
            self.cfg.patch_keep_current,
            self.cfg.patch_keep_rear,
            self.cfg.patch_keep_side,
            self.cfg.patch_keep_side,
        )  # current_keep: tuple[int,int,int,int]
        current = self.encode(batch["img_cur"], [0, 1, 2, 3], current_keep)  # current: dict[str,Any]
        history = self.encode(batch["img_hist"], [0, 0, 0], self.cfg.patch_keep_history)  # history: dict[str,Any]
        return current, history  # return: tuple[dict[str,Any],dict[str,Any]]

    def forward(self, batch: dict) -> dict:  # self: MHybridModel; batch: dict[str,Any]
        current, history = self.encode_batch(batch)  # current: dict[str,Any]; history: dict[str,Any]
        return self.planner(
            current, history, batch["ego_status"], batch["ego_motion"], batch["frame_dt"])  # return: dict[str,Any]

    def set_sft_trainable(self) -> int:  # self: MHybridModel
        for name, parameter in self.named_parameters():  # name: str; parameter: nn.Parameter
            if name.startswith("encoder."):
                parameter.requires_grad = any(
                    key in name for key in ("linear_a_", "linear_b_", ".neck."))  # parameter.requires_grad: bool; key: str
            else:
                parameter.requires_grad = True  # parameter.requires_grad: bool
        return sum(p.numel() for p in self.parameters() if p.requires_grad)  # return: int; p: nn.Parameter



def _forward_planner_with_context(
    planner: Any,  # planner: ProposalPlanner
    context: torch.Tensor,  # context: Tensor[B,577,256]
    ego_token: torch.Tensor,  # ego_token: Tensor[B,1,256]
    context_valid: torch.Tensor,  # context_valid: Tensor[B,577]
    ego_speed: torch.Tensor,  # ego_speed: Tensor[B]
    future: Optional[torch.Tensor] = None,  # future: Tensor[B,128,256] | None
    future_valid: Optional[torch.Tensor] = None,  # future_valid: Tensor[B,128] | None
    return_cache: bool = False,  # return_cache: bool
) -> dict[str, Any]:
    if future is not None:
        if future_valid is None:
            raise ValueError("future 与 future_valid 必须同时提供")
        readout_context = torch.cat([context, future], dim=1)  # readout_context: Tensor[B,705,256]
        readout_valid = torch.cat([context_valid, future_valid], dim=1)  # readout_valid: Tensor[B,705]
    else:
        readout_context, readout_valid = context, context_valid  # readout_context: Tensor[B,577,256]; readout_valid: Tensor[B,577]
    batch = context.shape[0]  # batch: int
    tokens = planner.proposal_embed.weight[None] + ego_token  # tokens: Tensor[B,64,256]
    path_list, speed_list, timed_list, tangent_list = [], [], [], []  # path_list: list[Tensor[B,64,16,3],L+1]; speed_list: list[Tensor[B,64,8],L+1]; timed_list: list[Tensor[B,64,8,3],L+1]; tangent_list: list[Tensor[B,64,16,2],L+1]
    path, tangent = planner.head_to_path(planner.init_head(tokens))  # path: Tensor[B,64,16,3]; tangent: Tensor[B,64,16,2]
    speed = planner.speed_profile(planner.speed_init_head(tokens), ego_speed)  # speed: Tensor[B,64,8]
    path_list.append(path)
    speed_list.append(speed)
    timed_list.append(planner.retime_profile(path, speed))
    tangent_list.append(tangent)
    for block, path_head, speed_head in zip(  # block: DecoderBlock; path_head: nn.Sequential; speed_head: nn.Sequential
            planner.decoder, planner.refine_heads, planner.speed_refine_heads):
        tokens = block(tokens, readout_context, readout_valid)  # tokens: Tensor[B,64,256]
        path, tangent = planner.head_to_path(path_head(tokens))  # path: Tensor[B,64,16,3]; tangent: Tensor[B,64,16,2]
        speed = planner.speed_profile(speed_head(tokens), ego_speed)  # speed: Tensor[B,64,8]
        path_list.append(path)
        speed_list.append(speed)
        timed_list.append(planner.retime_profile(path, speed))
        tangent_list.append(tangent)
    final = timed_list[-1]  # final: Tensor[B,64,8,3]
    scores = planner.score_trajectories(final, readout_context, ego_token, readout_valid)  # scores: Tensor[B,64]
    selected = scores.argmax(dim=1)  # selected: Tensor[B]
    output = {
        "trajectory": final[torch.arange(batch, device=final.device), selected],
        "proposal_list": timed_list,
        "path_list": path_list,
        "speed_list": speed_list,
        "timed_list": timed_list,
        "tangent_list": tangent_list,
        "proposal_scores": scores,
    }  # output: dict[str,Any]
    if return_cache:
        output.update(_readout_context=readout_context, _ego_token=ego_token,
                      _context_valid=readout_valid)
    return output  # return: dict[str,Any]


def _build_context_with_compatible_ego(
    planner: Any,  # planner: ProposalPlanner
    current: dict,  # current: dict[str,Any]
    history: dict,  # history: dict[str,Any]
    ego_status: torch.Tensor,  # ego_status: Tensor[B,4,E]
    ego_motion: torch.Tensor,  # ego_motion: Tensor[B,4,3]
    frame_dt: torch.Tensor,  # frame_dt: Tensor[B,4]
):
    last = ego_status[:, -1]  # last: Tensor[B,E]
    expected = planner.ego_mlp[0].in_features  # expected: int
    if last.shape[-1] == expected:
        ego_input = last  # ego_input: Tensor[B,E]
    elif last.shape[-1] >= 3 and last.shape[-1] - 3 == expected:
        ego_input = last[..., 3:]  # ego_input: Tensor[B,8]
    else:
        raise ValueError(f"ego_status={last.shape[-1]}，无法匹配 ego_mlp={expected}")
    batch = current["tokens"].shape[0]  # batch: int
    ego_token = planner.ego_mlp(ego_input)[:, None]  # ego_token: Tensor[B,1,256]
    cur_t, cur_p, cur_v = planner._prepare_view(
        current, frame_dt[:, -1:], ego_motion[:, -1:])  # cur_t: Tensor[B,288,256]; cur_p: Tensor[B,288,3]; cur_v: Tensor[B,288]
    his_t, his_p, his_v = planner._prepare_view(
        history, frame_dt[:, :3], ego_motion[:, :3])  # his_t: Tensor[B,288,256]; his_p: Tensor[B,288,3]; his_v: Tensor[B,288]
    context = torch.cat([cur_t, his_t, ego_token], dim=1)  # context: Tensor[B,577,256]
    positions = torch.cat([
        cur_p, his_p,
        context.new_zeros((batch, 1, 3), dtype=cur_p.dtype),
    ], dim=1)  # positions: Tensor[B,577,3]
    valid = torch.cat([
        cur_v, his_v,
        torch.ones((batch, 1), dtype=torch.bool, device=context.device),
    ], dim=1)  # valid: Tensor[B,577]
    for block in planner.context_blocks:  # block: PaPEContextBlock
        context = block(context, positions, valid)  # context: Tensor[B,577,256]
    if context.shape[-1] != planner.cfg.d_model:
        raise RuntimeError("PaPE context 特征维度错误")
    return context, ego_token, valid  # return: tuple[Tensor[B,577,256],Tensor[B,1,256],Tensor[B,577]]



@dataclass
class A3Config:
    future_steps: int = 4  # future_steps: int
    future_grid_h: int = 4  # future_grid_h: int
    future_grid_w: int = 8  # future_grid_w: int
    future_expert_layers: int = 1  # future_expert_layers: int
    future_loss_weight: float = 1.0  # future_loss_weight: float
    future_dropout: float = 0.1  # future_dropout: float
    target_dim: int = 384  # target_dim: int
    motion_loss_weight: float = 1.0  # motion_loss_weight: float
    motion_charbonnier_eps: float = 1e-3  # motion_charbonnier_eps: float
    motion_foreground_boost: float = 4.0  # motion_foreground_boost: float

    def __post_init__(self) -> None:  # self: A3Config
        if min(self.future_steps, self.future_grid_h, self.future_grid_w,
               self.future_expert_layers, self.target_dim) < 1:
            raise ValueError('future steps/grid/layers/target_dim must be positive')
        if self.target_dim % 8:
            raise ValueError('target_dim must be divisible by eight attention heads')
        if min(self.future_loss_weight, self.motion_loss_weight) < 0:
            raise ValueError('auxiliary loss weights must be nonnegative')
        if self.motion_charbonnier_eps <= 0 or self.motion_foreground_boost < 1:
            raise ValueError('invalid motion loss parameters')

    @property
    def tokens_per_step(self) -> int:  # self: A3Config
        return self.future_grid_h * self.future_grid_w  # return: int


class RawDinoFutureExpert(nn.Module):


    def __init__(self, cfg: base.Config, a3_cfg: A3Config):  # self: RawDinoFutureExpert; cfg: base.Config; a3_cfg: A3Config
        super().__init__()
        dim = a3_cfg.target_dim  # dim: int
        total = a3_cfg.future_steps * a3_cfg.tokens_per_step  # total: int
        self.context_projection = nn.Linear(cfg.d_model, dim)  # self.context_projection: nn.Linear
        self.future_queries = nn.Parameter(torch.empty(1, total, dim))  # self.future_queries: nn.Parameter[1,128,384]
        nn.init.normal_(self.future_queries, std=0.02)
        self.blocks = nn.ModuleList([
            DecoderBlock(dim, cfg.planner_heads, dim * 2, a3_cfg.future_dropout)
            for _ in range(a3_cfg.future_expert_layers)
        ])  # self.blocks: nn.ModuleList[DecoderBlock]; _: int
        self.norm = nn.LayerNorm(dim)  # self.norm: nn.LayerNorm

    def forward(self, context: torch.Tensor, context_valid: torch.Tensor):  # self: RawDinoFutureExpert; context: Tensor[B,M,256]; context_valid: Tensor[B,M]
        context = self.context_projection(context)  # context: Tensor[B,M,384]
        future = self.future_queries.expand(context.shape[0], -1, -1)  # future: Tensor[B,128,384]
        for block in self.blocks:  # block: DecoderBlock
            future = block(future, context, context_valid)  # future: Tensor[B,128,384]
        future = self.norm(future)  # future: Tensor[B,128,384]
        valid = torch.ones(future.shape[:2], dtype=torch.bool, device=future.device)  # valid: Tensor[B,128]
        return future, valid  # return: tuple[Tensor[B,128,384],Tensor[B,128]]


def sha256_file(path: Path) -> str:  # path: Path
    digest = hashlib.sha256()  # digest: Any
    with Path(path).open('rb') as handle:  # handle: BinaryIO
        for chunk in iter(lambda: handle.read(1 << 20), b''):  # chunk: bytes
            digest.update(chunk)
    return digest.hexdigest()  # return: str


class A3JointModel(nn.Module):


    def __init__(self, cfg: base.Config, weights_path: str, a3_cfg: A3Config):  # self: A3JointModel; cfg: base.Config; weights_path: str; a3_cfg: A3Config
        super().__init__()
        self.base = MHybridModel(cfg, weights_path)  # self.base: MHybridModel
        self.cfg = a3_cfg  # self.cfg: A3Config
        self.future_expert = RawDinoFutureExpert(cfg, a3_cfg)  # self.future_expert: RawDinoFutureExpert
        self.future_readout = nn.Linear(a3_cfg.target_dim, cfg.d_model)  # self.future_readout: nn.Linear
        self.motion_head = nn.Linear(a3_cfg.target_dim, 2)  # self.motion_head: nn.Linear

    def set_sft_trainable(self) -> int:  # self: A3JointModel
        self.base.set_sft_trainable()
        for module in (self.future_expert, self.future_readout, self.motion_head):  # module: nn.Module
            module.requires_grad_(True)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)  # return: int; p: nn.Parameter

    def set_grpo_trainable(self) -> int:  # self: A3JointModel
        prefixes = ('base.planner.pos_embed.', 'base.planner.scorer.',
                    'base.planner.quality_head.')  # prefixes: tuple[str,str,str]
        for name, parameter in self.named_parameters():  # name: str; parameter: nn.Parameter
            parameter.requires_grad = name.startswith(prefixes)  # parameter.requires_grad: bool
        return sum(p.numel() for p in self.parameters() if p.requires_grad)  # return: int; p: nn.Parameter

    def _predict_future_motion(self, future: torch.Tensor) -> torch.Tensor:  # self: A3JointModel; future: Tensor[B,128,384]
        batch = future.shape[0]  # batch: int
        motion = self.motion_head(future).reshape(
            batch, self.cfg.future_steps, self.cfg.future_grid_h,
            self.cfg.future_grid_w, 2)  # motion: Tensor[B,4,4,8,2]
        return motion.permute(0, 1, 4, 2, 3).contiguous()  # return: Tensor[B,4,2,4,8]

    def _future_readout_valid(self, batch: dict, future: torch.Tensor) -> torch.Tensor:  # self: A3JointModel; batch: dict[str,Any]; future: Tensor[B,128,384]

        return torch.ones(future.shape[:2], dtype=torch.bool, device=future.device)  # return: Tensor[B,128]

    def _future_motion_loss(self, prediction: torch.Tensor,  # self: A3JointModel; prediction: Tensor[B,4,2,4,8]
                            target: torch.Tensor) -> torch.Tensor:  # target: Tensor[B,4,2,4,8]
        prediction, target = prediction.float(), target.detach().float()  # prediction: Tensor[B,4,2,4,8]; target: Tensor[B,4,2,4,8]
        error = torch.sqrt((prediction - target).square()
                           + self.cfg.motion_charbonnier_eps ** 2).mean(dim=2)  # error: Tensor[B,4,4,8]
        magnitude = target.norm(dim=2)  # magnitude: Tensor[B,4,4,8]
        magnitude = magnitude / magnitude.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)  # magnitude: Tensor[B,4,4,8]
        weight = 1.0 + (self.cfg.motion_foreground_boost - 1.0) * magnitude  # weight: Tensor[B,4,4,8]
        return (error * weight).sum() / weight.sum().clamp_min(1e-6)  # return: Tensor[]

    def forward_from_encoded(self, current: dict, history: dict, batch: dict,  # self: A3JointModel; current: dict[str,Any]; history: dict[str,Any]; batch: dict[str,Any]
                             return_cache: bool = False) -> dict:  # return_cache: bool

        planner = self.base.planner  # planner: ProposalPlanner
        context, ego_token, valid = _build_context_with_compatible_ego(
            planner, current, history, batch['ego_status'],
            batch['ego_motion'], batch['frame_dt'])  # context: Tensor[B,577,256]; ego_token: Tensor[B,1,256]; valid: Tensor[B,577]
        future, _ = self.future_expert(context, valid)  # future: Tensor[B,128,384]; _: Tensor[B,128]
        future_loss = None  # future_loss: None
        if 'future_targets' in batch:
            target = batch['future_targets']  # target: Tensor[B,128,384]
            if target.shape != future.shape:
                raise RuntimeError(f'future {future.shape} != target {target.shape}')
            prediction, target = future.float(), target.detach().float()  # prediction: Tensor[B,128,384]; target: Tensor[B,128,384]
            future_loss = F.mse_loss(prediction, target) + (
                1.0 - F.cosine_similarity(prediction, target, dim=-1).mean())  # future_loss: Tensor[]
        future_motion = self._predict_future_motion(future)  # future_motion: Tensor[B,4,2,4,8]
        motion_loss = None  # motion_loss: None
        if 'motion_target' in batch:
            target = batch['motion_target']  # target: Tensor[B,4,2,4,8]
            if target.shape != future_motion.shape:
                raise RuntimeError(f'motion {future_motion.shape} != target {target.shape}')
            motion_loss = self._future_motion_loss(future_motion, target)  # motion_loss: Tensor[]
        if self.training and (future_loss is None or motion_loss is None):
            raise KeyError('A3 joint training requires future_targets and motion_target')

        readout = self.future_readout(future)  # readout: Tensor[B,128,256]
        future_valid = self._future_readout_valid(batch, future)  # future_valid: Tensor[B,128]
        ego_speed = ego_speed_from_status(batch['ego_status'], self.base.cfg)  # ego_speed: Tensor[B]
        output = _forward_planner_with_context(
            planner, context, ego_token, valid, ego_speed, readout, future_valid,
            return_cache=return_cache)  # output: dict[str,Any]
        output.update(
            future_latents=future, future_readout=readout, future_loss=future_loss,
            future_motion=future_motion, motion_loss=motion_loss)
        return output  # return: dict[str,Any]

    def forward(self, batch: dict, return_cache: bool = False) -> dict:  # self: A3JointModel; batch: dict[str,Any]; return_cache: bool
        current, history = self.base.encode_batch(batch)  # current: dict[str,Any]; history: dict[str,Any]
        return self.forward_from_encoded(current, history, batch, return_cache)  # return: dict[str,Any]

@dataclass
class JointRuntimeConfig(base.Config):


    patch_keep_current: int = 128  # patch_keep_current: int
    patch_keep_rear: int = 32  # patch_keep_rear: int
    patch_keep_side: int = 64  # patch_keep_side: int
    patch_keep_history: int = 96  # patch_keep_history: int
    decoder_layers: int = 3  # decoder_layers: int

    path_samples: int = 16  # path_samples: int
    future_dt: float = 0.5  # future_dt: float
    max_speed: float = 15.0  # max_speed: float
    max_accel: float = 2.5  # max_accel: float
    max_decel: float = 4.0  # max_decel: float
    max_lat_acc: float = 1.5  # max_lat_acc: float
    max_curvature: float = 0.2  # max_curvature: float
    w_geo: float = 0.25  # w_geo: float
    w_speed: float = 0.1  # w_speed: float
    w_dynamic: float = 0.05  # w_dynamic: float
    grpo_temperature: float = 0.5  # grpo_temperature: float
    grpo_samples: int = 8  # grpo_samples: int
    grpo_beta: float = 0.5  # grpo_beta: float
    grpo_lr: float = 1e-4  # grpo_lr: float


def make_loader(cache_root: Path, cfg: JointRuntimeConfig, split: str,  # cache_root: Path; cfg: JointRuntimeConfig; split: str
                shuffle: bool, future_cache: Optional[Path],  # shuffle: bool; future_cache: Path | None
                token_filter: Optional[Path], drop_last: bool = False,  # token_filter: Path | None; drop_last: bool
                motion_cache: Optional[Path] = None):  # motion_cache: Path | None
    return base.make_loader(
        cache_root, cfg, split, shuffle, future_cache, motion_cache,
        token_filter if split != 'test' else None, drop_last)  # return: DataLoader


def build_model(weights: Path, cfg: JointRuntimeConfig, a3_cfg: A3Config,  # weights: Path; cfg: JointRuntimeConfig; a3_cfg: A3Config
                device: torch.device) -> A3JointModel:  # device: torch.device
    return A3JointModel(cfg, str(weights), a3_cfg).to(device)  # return: A3JointModel


def runtime_from_checkpoint(checkpoint: dict, args) -> JointRuntimeConfig:  # checkpoint: dict[str,Any]; args: argparse.Namespace
    values = dict(checkpoint['cfg'])  # values: dict[str,Any]
    values.update(batch_size=args.batch_size, grad_accum=args.grad_accum,
                  num_workers=args.workers, amp=not args.no_amp)
    if hasattr(args, 'lr'):
        values['lr'] = args.lr  # values['lr']: float
    if hasattr(args, 'grpo_lr'):
        values.update(grpo_lr=args.grpo_lr, grpo_temperature=args.temperature,
                      grpo_samples=args.samples, grpo_beta=args.beta)
    return JointRuntimeConfig(**values)  # return: JointRuntimeConfig


def forward_losses(model, batch, cfg, a3_cfg):  # model: A3JointModel; batch: dict[str,Any]; cfg: JointRuntimeConfig; a3_cfg: A3Config
    with autocast_context(next(model.parameters()).device, cfg.amp):
        prediction = model(batch)  # prediction: dict[str,Any]
        losses = compute_sft_losses(prediction, batch, cfg)  # losses: dict[str,Tensor[]]
        planner_loss = losses['loss']  # planner_loss: Tensor[]
        total = planner_loss + a3_cfg.future_loss_weight * prediction['future_loss']  # total: Tensor[]
        total = total + a3_cfg.motion_loss_weight * prediction['motion_loss']  # total: Tensor[]
        losses.update(future_loss=prediction['future_loss'],
                      motion_loss=prediction['motion_loss'],
                      planner_loss=planner_loss, total_loss=total, loss=total)
    return losses  # return: dict[str,Tensor[]]


def save_payload(out_dir: Path, model, cfg, a3_cfg, epoch, stage, name) -> None:  # out_dir: Path; model: A3JointModel; cfg: JointRuntimeConfig; a3_cfg: A3Config; epoch: int; stage: str; name: str
    save_a3_checkpoint(out_dir / name, model, cfg, a3_cfg, epoch, stage)


def save_a3_checkpoint(path: Path, model: A3JointModel, cfg: JointRuntimeConfig,  # path: Path; model: A3JointModel; cfg: JointRuntimeConfig
                       a3_cfg: A3Config, epoch: int, stage: str) -> None:  # a3_cfg: A3Config; epoch: int; stage: str
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')  # temporary: Path
    torch.save({'model': model.state_dict(), 'cfg': asdict(cfg),
                'a3_cfg': asdict(a3_cfg), 'epoch': epoch, 'stage': stage,
                'format': 'A3FutureMotion-v2',
                'initialization': 'DINOv3 vision only; task and joint modules from scratch',
                'task_checkpoint': None}, temporary)
    os.replace(temporary, path)


def load_a3_checkpoint(path: Path, model: A3JointModel) -> dict:  # path: Path; model: A3JointModel
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)  # checkpoint: dict[str,Any]
    if checkpoint.get('format') != 'A3FutureMotion-v2':
        raise ValueError(f'not an A3 future-motion checkpoint: {path}')
    model.load_state_dict(checkpoint['model'], strict=True)
    return checkpoint  # return: dict[str,Any]


def serializable_args(args) -> dict:  # args: argparse.Namespace
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()}  # return: dict[str,Any]; key: str; value: Any


def run_sft_epoch(model, loader, cfg, a3_cfg, device,  # model: A3JointModel; loader: DataLoader; cfg: JointRuntimeConfig; a3_cfg: A3Config; device: torch.device
                  optimizer=None, scheduler=None, limit_batches: int = 0):  # optimizer: torch.optim.Optimizer | None; scheduler: WarmupCosine | None; limit_batches: int
    training = optimizer is not None  # training: bool
    model.train(training)
    sums, count, micro = {}, 0, 0  # sums: dict[str,float]; count: int; micro: int
    micro_loss_sum = 0.0  # micro_loss_sum: float
    optimizer_steps = 0  # optimizer_steps: int
    grad_norm_sum = grad_norm_max = 0.0  # grad_norm_sum: float; grad_norm_max: float
    n_batches = min(limit_batches, len(loader)) if limit_batches else len(loader)  # n_batches: int
    started = time.time()  # started: float
    for index, original in enumerate(loader):  # index: int; original: dict[str,Any]
        if limit_batches and index >= limit_batches:
            break
        batch = base.move_batch(original, device)  # batch: dict[str,Any]
        if training:
            losses = forward_losses(model, batch, cfg, a3_cfg)  # losses: dict[str,Tensor[]]
            losses["loss"].backward()
            micro_loss_sum += float(losses["loss"].detach())  # micro_loss_sum: float
            micro += 1  # micro: int
            if (index + 1) % cfg.grad_accum == 0 or (index + 1) == n_batches:
                if micro > 1:
                    for parameter in model.parameters():  # parameter: nn.Parameter
                        if parameter.grad is not None:
                            parameter.grad.div_(micro)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0))  # grad_norm: float; p: nn.Parameter
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_steps += 1  # optimizer_steps: int
                grad_norm_sum += grad_norm  # grad_norm_sum: float
                grad_norm_max = max(grad_norm_max, grad_norm)  # grad_norm_max: float
                micro = micro_loss_sum = 0  # micro: int; micro_loss_sum: float
        else:
            with torch.no_grad():
                losses = forward_losses(model, batch, cfg, a3_cfg)  # losses: dict[str,Tensor[]]
        batch_size = batch["traj"].shape[0]  # batch_size: int
        count += batch_size  # count: int
        for key, value in losses.items():  # key: str; value: Tensor[]
            sums[key] = sums.get(key, 0.0) + float(value.detach()) * batch_size  # sums[...]: float
    metrics = {key: value / max(1, count) for key, value in sums.items()}  # metrics: dict[str,float]; key: str; value: float
    if training:
        metrics.update(
            grad_norm=grad_norm_sum / max(1, optimizer_steps),
            grad_norm_max=grad_norm_max, optimizer_steps=float(optimizer_steps))
    metrics["sec"] = time.time() - started  # metrics['sec']: float
    return metrics  # return: dict[str,float]

def evaluate_joint(model, loader, cfg, device, limit_batches: int = 0) -> dict:  # model: A3JointModel; loader: DataLoader; cfg: JointRuntimeConfig; device: torch.device; limit_batches: int
    model.eval()
    sums, count = {}, 0  # sums: dict[str,float]; count: int
    for index, original in enumerate(loader):  # index: int; original: dict[str,Any]
        if limit_batches and index >= limit_batches:
            break
        batch = base.move_batch(original, device)  # batch: dict[str,Any]
        if "future_targets" in batch or "img_fut_front" in batch:
            raise RuntimeError("测试/评估输入不得包含未来监督目标或未来图像")
        with torch.no_grad(), autocast_context(device, cfg.amp):
            pred = model(batch)  # pred: dict[str,Any]
            losses = compute_sft_losses(pred, batch, cfg)  # losses: dict[str,Tensor[]]
        trajectory = pred["trajectory"].float()  # trajectory: Tensor[B,8,3]
        occ = batch_occupancies(batch, cfg)  # occ: list[list[np.ndarray[100,100],8],B]
        rewards = compute_rewards(
            trajectory[:, None].cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg, occ)[:, 0]  # rewards: np.ndarray[B]
        losses["rule_reward"] = torch.from_numpy(rewards).to(device).mean()  # losses['rule_reward']: Tensor[]
        terms = [
            trajectory_terms(
                trajectory[b].cpu().numpy(), batch["future_boxes"][b].cpu().numpy(),
                batch["future_valid"][b].cpu().numpy(), batch["bev_map"][b].cpu().numpy(),
                batch["traj"][b].cpu().numpy(), cfg, occ[b])
            for b in range(trajectory.shape[0])
        ]  # terms: list[dict[str,float],B]; b: int
        for source, target in (("col", "col_rate"), ("lane", "lane_rate"),  # source: str; target: str
                               ("prog", "prog"), ("comf", "comfort")):
            losses[target] = torch.tensor(np.mean([row[source] for row in terms]), device=device)  # losses[...]: Tensor[]; row: dict[str,float]
        batch_size = trajectory.shape[0]  # batch_size: int
        count += batch_size  # count: int
        for key, value in losses.items():  # key: str; value: Tensor[]
            sums[key] = sums.get(key, 0.0) + float(value.detach()) * batch_size  # sums[...]: float
    if not count:
        raise RuntimeError("empty evaluation")
    return {key: value / count for key, value in sums.items()}  # return: dict[str,float]; key: str; value: float

def _reference_scores_from_policy_cache(reference, pred: dict) -> torch.Tensor:  # reference: A3JointModel; pred: dict[str,Any]

    return reference.base.planner.score_trajectories(
        pred['proposal_list'][-1], pred['_readout_context'],
        pred['_ego_token'], pred['_context_valid'])  # return: Tensor[B,64]


def compute_grpo_loss(model, reference, batch, cfg, device):  # model: A3JointModel; reference: A3JointModel; batch: dict[str,Any]; cfg: JointRuntimeConfig; device: torch.device
    was_training = model.training  # was_training: bool
    model.eval()
    try:
        with autocast_context(device, cfg.amp):
            pred = model(batch, return_cache=True)  # pred: dict[str,Any]
            with torch.no_grad():
                reference_scores = _reference_scores_from_policy_cache(
                    reference, pred).float()  # reference_scores: Tensor[B,64]
        scores = pred["proposal_scores"].float()  # scores: Tensor[B,64]
        proposals = pred["proposal_list"][-1].float()  # proposals: Tensor[B,64,8,3]
        policy = torch.softmax(scores / cfg.grpo_temperature, dim=-1)  # policy: Tensor[B,64]
        reference_policy = torch.softmax(reference_scores / cfg.grpo_temperature, dim=-1)  # reference_policy: Tensor[B,64]
        indices = torch.multinomial(policy, cfg.grpo_samples, replacement=False)  # indices: Tensor[B,S]
        selected_probability = policy.gather(1, indices)  # selected_probability: Tensor[B,S]
        log_probability = torch.log(selected_probability + 1e-8)  # log_probability: Tensor[B,S]
        previous = torch.cumsum(selected_probability, dim=1) - selected_probability  # previous: Tensor[B,S]
        log_probability -= torch.log((1.0 - previous).clamp_min(1e-6))  # log_probability: Tensor[B,S]
        sampled = proposals.gather(
            1, indices[:, :, None, None].expand(-1, -1, 8, 3))  # sampled: Tensor[B,S,8,3]
        occ = batch_occupancies(batch, cfg)  # occ: list[list[np.ndarray[100,100],8],B]
        rewards = compute_rewards(
            sampled.detach().cpu().numpy(), batch["future_boxes"].cpu().numpy(),
            batch["future_valid"].cpu().numpy(), batch["bev_map"].cpu().numpy(),
            batch["traj"].cpu().numpy(), cfg, occ)  # rewards: np.ndarray[B,S]
        reward = torch.from_numpy(rewards).to(device)  # reward: Tensor[B,S]
        advantage = (reward - reward.mean(dim=1, keepdim=True)) / (
            reward.std(dim=1, keepdim=True) + 1e-8)  # advantage: Tensor[B,S]
        kl = (policy * (torch.log(policy + 1e-8)
                        - torch.log(reference_policy + 1e-8))).sum(-1).mean()  # kl: Tensor[]
        loss = -(advantage * log_probability).mean() + cfg.grpo_beta * kl  # loss: Tensor[]
        return loss, {"reward": reward.mean(), "kl": kl}  # return: tuple[Tensor[],dict[str,Tensor[]]]
    finally:
        model.train(was_training)

def evaluate_grpo_selection(model, reference, loader, cfg, device, limit_batches=0):  # model: A3JointModel; reference: A3JointModel; loader: DataLoader; cfg: JointRuntimeConfig; device: torch.device; limit_batches: int
    model.eval()
    sums, count = {}, 0  # sums: dict[str,float]; count: int
    for index, original in enumerate(loader):  # index: int; original: dict[str,Any]
        if limit_batches and index >= limit_batches:
            break
        batch = base.move_batch(original, device)  # batch: dict[str,Any]
        with torch.no_grad(), autocast_context(device, cfg.amp):
            pred = model(batch, return_cache=True)  # pred: dict[str,Any]
            reference_scores = _reference_scores_from_policy_cache(reference, pred)  # reference_scores: Tensor[B,64]
        proposals = pred["proposal_list"][-1].float()  # proposals: Tensor[B,64,8,3]

        ref_proposals = proposals  # ref_proposals: Tensor[B,64,8,3]
        selected = pred["proposal_scores"].float().argmax(1)  # selected: Tensor[B]
        selected_ref = reference_scores.float().argmax(1)  # selected_ref: Tensor[B]
        rows = torch.arange(proposals.shape[0], device=device)  # rows: Tensor[B]
        trajectory = proposals[rows, selected]  # trajectory: Tensor[B,8,3]
        trajectory_ref = ref_proposals[rows, selected_ref]  # trajectory_ref: Tensor[B,8,3]
        occ = batch_occupancies(batch, cfg)  # occ: list[list[np.ndarray[100,100],8],B]
        arrays = {key: batch[key].cpu().numpy()
                  for key in ("future_boxes", "future_valid", "bev_map", "traj")}  # arrays: dict[str,np.ndarray[B,8,10] | np.ndarray[B,8] | np.ndarray[B,2,100,100] | np.ndarray[B,8,3]]; key: str
        rewards = compute_rewards(
            trajectory[:, None].cpu().numpy(), arrays["future_boxes"],
            arrays["future_valid"], arrays["bev_map"], arrays["traj"], cfg, occ)[:, 0]  # rewards: np.ndarray[B]
        rewards_ref = compute_rewards(
            trajectory_ref[:, None].cpu().numpy(), arrays["future_boxes"],
            arrays["future_valid"], arrays["bev_map"], arrays["traj"], cfg, occ)[:, 0]  # rewards_ref: np.ndarray[B]
        for b in range(proposals.shape[0]):  # b: int
            terms = trajectory_terms(
                trajectory[b].cpu().numpy(), arrays["future_boxes"][b],
                arrays["future_valid"][b], arrays["bev_map"][b],
                arrays["traj"][b], cfg, occ[b])  # terms: dict[str,float]
            terms_ref = trajectory_terms(
                trajectory_ref[b].cpu().numpy(), arrays["future_boxes"][b],
                arrays["future_valid"][b], arrays["bev_map"][b],
                arrays["traj"][b], cfg, occ[b])  # terms_ref: dict[str,float]
            values = {
                "mean_reward": rewards[b], "sft_reward": rewards_ref[b],
                "col_rate": terms["col"], "sft_col_rate": terms_ref["col"],
                "lane_rate": terms["lane"], "sft_lane_rate": terms_ref["lane"],
                "prog": terms["prog"], "sft_prog": terms_ref["prog"],
                "ade": terms["ade"], "sft_ade": terms_ref["ade"],
                "policy_selection_change": float(selected[b] != selected_ref[b]),
            }  # values: dict[str,float]
            for key, value in values.items():  # key: str; value: float
                sums[key] = sums.get(key, 0.0) + float(value)  # sums[...]: float
            count += 1  # count: int
    if not count:
        raise RuntimeError("empty GRPO validation")
    return {key: value / count for key, value in sums.items()}  # return: dict[str,float]; key: str; value: float

def train_grpo(args, device) -> None:  # args: argparse.Namespace; device: torch.device
    initial = torch.load(args.init_from, map_location="cpu", weights_only=False)  # initial: dict[str,Any]
    cfg = runtime_from_checkpoint(initial, args)  # cfg: JointRuntimeConfig
    a3_cfg = A3Config(**initial["a3_cfg"])  # a3_cfg: A3Config
    if not 2 <= cfg.grpo_samples <= cfg.num_proposals:
        raise ValueError("GRPO samples must be in [2,num_proposals]")
    train_loader = make_loader(args.cache_root, cfg, "train", True, None, args.token_filter, True)  # train_loader: DataLoader
    val_loader = make_loader(args.cache_root, cfg, "val", False, None, args.token_filter)  # val_loader: DataLoader
    if not args.limit_batches:
        base.assert_formal_counts(train_loader, val_loader)
    model = build_model(args.weights, cfg, a3_cfg, device)  # model: A3JointModel
    load_a3_checkpoint(args.init_from, model)
    trainable = model.set_grpo_trainable()  # trainable: int
    reference = copy.deepcopy(model).eval()  # reference: A3JointModel
    reference.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]  # parameters: list[nn.Parameter]; p: nn.Parameter
    optimizer = torch.optim.AdamW(parameters, lr=cfg.grpo_lr, weight_decay=cfg.weight_decay)  # optimizer: torch.optim.AdamW
    n_batches = min(args.limit_batches, len(train_loader)) if args.limit_batches else len(train_loader)  # n_batches: int
    steps = math.ceil(n_batches / cfg.grad_accum)  # steps: int
    scheduler = WarmupCosine(
        optimizer, steps * args.epochs,
        max(1, int(steps * args.epochs * cfg.warmup_ratio)), cfg.grpo_lr)  # scheduler: WarmupCosine
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({
        "stage": "joint_grpo", "init_from": str(args.init_from),
        "init_sha256": sha256_file(args.init_from),
        "m_hybrid_checkpoint": None, "trainable": trainable,
        "trainable_names": [n for n, p in model.named_parameters() if p.requires_grad],  # n: str; p: nn.Parameter
        "samples": {"train": len(train_loader.dataset), "val": len(val_loader.dataset)},
        "selection": "maximum validation mean_reward",
        "runtime": asdict(cfg), "a3": asdict(a3_cfg),
        "args": serializable_args(args)}, indent=2), encoding="utf-8")
    print(f"A3 JOINT GRPO trainable={trainable} steps/epoch={steps}", flush=True)
    best, history = -float("inf"), []  # best: float; history: list[dict[str,Any]]
    started = time.time()  # started: float
    for epoch in range(args.epochs):  # epoch: int
        model.train()
        sums, count, micro, optimizer_steps = {}, 0, 0, 0  # sums: dict[str,float]; count: int; micro: int; optimizer_steps: int
        grad_sum = grad_max = 0.0  # grad_sum: float; grad_max: float
        epoch_started = time.time()  # epoch_started: float
        for index, original in enumerate(train_loader):  # index: int; original: dict[str,Any]
            if args.limit_batches and index >= args.limit_batches:
                break
            batch = base.move_batch(original, device)  # batch: dict[str,Any]
            loss, values = compute_grpo_loss(
                model, reference, batch, cfg, device)  # loss: Tensor[]; values: dict[str,Tensor[]]
            loss.backward()
            batch_size = batch["traj"].shape[0]  # batch_size: int
            all_values = {"loss": loss.detach(),
                          **{k: v.detach() for k, v in values.items()}}  # all_values: dict[str,Tensor[]]; k: str; v: Tensor[]
            for key, value in all_values.items():  # key: str; value: Tensor[]
                sums[key] = sums.get(key, 0.0) + float(value) * batch_size  # sums[...]: float
            count += batch_size  # count: int
            micro += 1  # micro: int
            if (index + 1) % cfg.grad_accum == 0 or (index + 1) == n_batches:
                if micro > 1:
                    for parameter in parameters:  # parameter: nn.Parameter
                        if parameter.grad is not None:
                            parameter.grad.div_(micro)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))  # grad_norm: float
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_steps += 1  # optimizer_steps: int
                grad_sum += grad_norm  # grad_sum: float
                grad_max = max(grad_max, grad_norm)  # grad_max: float
                micro = 0  # micro: int
        train_metrics = {key: value / max(1, count) for key, value in sums.items()}  # train_metrics: dict[str,float]; key: str; value: float
        train_metrics.update(
            grad_norm=grad_sum / max(1, optimizer_steps), grad_norm_max=grad_max,
            optimizer_steps=float(optimizer_steps), sec=time.time() - epoch_started)
        val_metrics = evaluate_grpo_selection(
            model, reference, val_loader, cfg, device, args.limit_batches)  # val_metrics: dict[str,float]
        history.append({"epoch": epoch,
                        **{f"train_{k}": v for k, v in train_metrics.items()},
                        **{f"val_{k}": v for k, v in val_metrics.items()}})  # k: str; v: float
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"A3 JOINT GRPO epoch={epoch:03d} loss={train_metrics['loss']:.4f} "
              f"reward={train_metrics['reward']:.4f} kl={train_metrics['kl']:.6f} "
              f"val_reward={val_metrics['mean_reward']:.4f} "
              f"sft_reward={val_metrics['sft_reward']:.4f} "
              f"val_ade={val_metrics['ade']:.4f}", flush=True)
        save_payload(args.out_dir, model, cfg, a3_cfg, epoch,
                     "joint_grpo", "last.pt")
        if val_metrics["mean_reward"] > best:
            best = val_metrics["mean_reward"]  # best: float
            save_payload(args.out_dir, model, cfg, a3_cfg, epoch,
                         "joint_grpo", "best.pt")
    (args.out_dir / "train_runtime.json").write_text(json.dumps({
        "wall_sec": time.time() - started, "best_val_reward": best,
        "epochs_run": len(history), "trainable": trainable}, indent=2), encoding="utf-8")
    best_checkpoint = load_a3_checkpoint(args.out_dir / "best.pt", model)  # best_checkpoint: dict[str,Any]
    print(f"SELECTED best.pt epoch={best_checkpoint['epoch']}", flush=True)
    if not args.skip_test:
        evaluate_and_save(model, best_checkpoint, cfg, a3_cfg, args, device, "joint_grpo")


def evaluate_and_save(model, checkpoint, cfg, a3_cfg, args, device, stage: str) -> dict:  # model: A3JointModel; checkpoint: dict[str,Any]; cfg: JointRuntimeConfig; a3_cfg: A3Config; args: argparse.Namespace; device: torch.device; stage: str
    loader = make_loader(args.cache_root, cfg, 'test', False, None, None)  # loader: DataLoader
    if not args.limit_batches and len(loader.dataset) != 2000:
        raise RuntimeError(f'formal test requires 2000 samples, got {len(loader.dataset)}')
    started = time.time()  # started: float
    metrics = evaluate_joint(model, loader, cfg, device, args.limit_batches)  # metrics: dict[str,float]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'test_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    batches = min(args.limit_batches, len(loader)) if args.limit_batches else len(loader)  # batches: int
    info = {'stage': stage, 'checkpoint': str(args.out_dir / 'best.pt'),
            'epoch': checkpoint['epoch'],
            'samples': min(len(loader.dataset), batches * cfg.batch_size),
            'configured_samples': len(loader.dataset), 'limit_batches': args.limit_batches,
            'wall_sec': time.time() - started, 'future_targets': False,
            'motion_targets': False, 'task_checkpoint': None,
            'initialization': 'DINOv3 vision only; all task/joint modules from scratch'}  # info: dict[str,Any]
    (args.out_dir / 'test_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('TEST ' + json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics  # return: dict[str,float]


def evaluate_saved(args, device) -> None:  # args: argparse.Namespace; device: torch.device
    initial = torch.load(args.init_from, map_location='cpu', weights_only=False)  # initial: dict[str,Any]
    cfg = runtime_from_checkpoint(initial, args)  # cfg: JointRuntimeConfig
    a3_cfg = A3Config(**initial['a3_cfg'])  # a3_cfg: A3Config
    model = build_model(args.weights, cfg, a3_cfg, device)  # model: A3JointModel
    checkpoint = load_a3_checkpoint(args.init_from, model)  # checkpoint: dict[str,Any]
    evaluate_and_save(model, checkpoint, cfg, a3_cfg, args, device,
                      str(initial.get('stage', 'joint')))


def train_sft(args, device) -> None:  # args: argparse.Namespace; device: torch.device
    cfg = JointRuntimeConfig(batch_size=args.batch_size, grad_accum=args.grad_accum,
                             num_workers=args.workers, amp=not args.no_amp, lr=args.lr)  # cfg: JointRuntimeConfig
    a3_cfg = A3Config(future_loss_weight=args.future_loss_weight,
                      motion_loss_weight=args.motion_loss_weight)  # a3_cfg: A3Config
    train_loader = make_loader(args.cache_root, cfg, 'train', True, args.future_cache,
                               args.token_filter, motion_cache=args.motion_cache)  # train_loader: DataLoader
    val_loader = make_loader(args.cache_root, cfg, 'val', False, args.future_cache,
                             args.token_filter, motion_cache=args.motion_cache)  # val_loader: DataLoader
    if not args.limit_batches:
        base.assert_formal_counts(train_loader, val_loader)
    model = build_model(args.weights, cfg, a3_cfg, device)  # model: A3JointModel
    trainable = model.set_sft_trainable()  # trainable: int
    parameters = [p for p in model.parameters() if p.requires_grad]  # parameters: list[nn.Parameter]; p: nn.Parameter
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)  # optimizer: torch.optim.AdamW
    n_batches = min(args.limit_batches, len(train_loader)) if args.limit_batches else len(train_loader)  # n_batches: int
    steps = math.ceil(n_batches / cfg.grad_accum)  # steps: int
    scheduler = WarmupCosine(optimizer, steps * args.epochs,
                                  max(1, int(steps * args.epochs * cfg.warmup_ratio)), cfg.lr)  # scheduler: WarmupCosine
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {'stage': 'a3_joint_sft', 'trainable': trainable,
                'samples': {'train': len(train_loader.dataset), 'val': len(val_loader.dataset)},
                'selection': args.select_metric, 'runtime': asdict(cfg), 'a3': asdict(a3_cfg),
                'initialization': 'DINOv3 vision only; all task/joint modules from scratch',
                'task_checkpoint': None,
                'dino_sha256': sha256_file(args.weights), 'args': serializable_args(args)}  # metadata: dict[str,Any]
    (args.out_dir / 'config.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'A3 JOINT SFT trainable={trainable} steps/epoch={steps} from_zero=True', flush=True)
    best, stale, history = float('inf'), 0, []  # best: float; stale: int; history: list[dict[str,Any]]
    started = time.time()  # started: float
    for epoch in range(args.epochs):  # epoch: int
        train_loader.dataset.set_epoch(epoch)
        val_loader.dataset.set_epoch(epoch)
        train_metrics = run_sft_epoch(model, train_loader, cfg, a3_cfg, device,
                                      optimizer, scheduler, args.limit_batches)  # train_metrics: dict[str,float]
        should_eval = epoch % args.eval_every == 0 or epoch == args.epochs - 1  # should_eval: bool
        val_metrics = run_sft_epoch(model, val_loader, cfg, a3_cfg, device,
                                    limit_batches=args.limit_batches) if should_eval else {}  # val_metrics: dict[str,float]
        row = {'epoch': epoch, **{f'train_{k}': v for k, v in train_metrics.items()},
               **{f'val_{k}': v for k, v in val_metrics.items()}}  # row: dict[str,Any]; k: str; v: float
        history.append(row)
        (args.out_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        print(f"A3 SFT epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
              f"planner={train_metrics['planner_loss']:.4f} motion={train_metrics['motion_loss']:.6f} "
              f"train_ade={train_metrics['traj_ade']:.4f} "
              f"val_planner={val_metrics.get('planner_loss', float('nan')):.4f} "
              f"val_ade={val_metrics.get('traj_ade', float('nan')):.4f}", flush=True)
        save_payload(args.out_dir, model, cfg, a3_cfg, epoch, 'a3_joint_sft', 'last.pt')
        if should_eval:
            criterion = (val_metrics['traj_ade'] if args.select_metric == 'ade'
                         else val_metrics['planner_loss'])  # criterion: float
            if criterion < best:
                best, stale = criterion, 0  # best: float; stale: int
                save_payload(args.out_dir, model, cfg, a3_cfg, epoch, 'a3_joint_sft', 'best.pt')
            else:
                stale += 1  # stale: int
            if stale >= args.patience:
                print(f'EARLY_STOP epoch={epoch} stale={stale}', flush=True)
                break
    (args.out_dir / 'train_runtime.json').write_text(json.dumps({
        'wall_sec': time.time() - started, 'best_criterion': best,
        'epochs_run': len(history), 'trainable': trainable}, indent=2), encoding='utf-8')
    best_checkpoint = load_a3_checkpoint(args.out_dir / 'best.pt', model)  # best_checkpoint: dict[str,Any]
    print(f"SELECTED best.pt epoch={best_checkpoint['epoch']}", flush=True)
    if not args.skip_test:
        evaluate_and_save(model, best_checkpoint, cfg, a3_cfg, args, device, 'a3_joint_sft')


def smoke(args, device) -> None:  # args: argparse.Namespace; device: torch.device
    cfg = JointRuntimeConfig(batch_size=args.batch_size, grad_accum=args.grad_accum,
                             num_workers=0, amp=not args.no_amp)  # cfg: JointRuntimeConfig
    a3_cfg = A3Config()  # a3_cfg: A3Config
    loader = make_loader(args.cache_root, cfg, 'val', False, args.future_cache,
                         args.token_filter, motion_cache=args.motion_cache)  # loader: DataLoader
    batch = base.move_batch(next(iter(loader)), device)  # batch: dict[str,Any]
    model = build_model(args.weights, cfg, a3_cfg, device)  # model: A3JointModel
    model.eval()
    with torch.no_grad(), autocast_context(device, cfg.amp):
        model(batch)
    model.train()
    trainable = model.set_sft_trainable()  # trainable: int
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)  # optimizer: torch.optim.AdamW; p: nn.Parameter
    losses = forward_losses(model, batch, cfg, a3_cfg)  # losses: dict[str,Tensor[]]
    losses['loss'].backward()
    grads = {
        'future_readout': model.future_readout.weight.grad.norm(),
        'motion_head': model.motion_head.weight.grad.norm(),
        'path_head': model.base.planner.refine_heads[-1][-1].weight.grad.norm(),
        'speed_head': model.base.planner.speed_refine_heads[-1][-1].weight.grad.norm(),
        'planner': model.base.planner.quality_head[0].weight.grad.norm(),
    }  # grads: dict[str,Tensor[]]
    assert all(np.isfinite(float(value)) and float(value) > 0 for value in grads.values()), grads  # value: Tensor[]
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    save_payload(args.out_dir, model, cfg, a3_cfg, 0, 'smoke', 'best.pt')
    reloaded = build_model(args.weights, cfg, a3_cfg, device)  # reloaded: A3JointModel
    load_a3_checkpoint(args.out_dir / 'best.pt', reloaded)
    grpo_trainable = reloaded.set_grpo_trainable()  # grpo_trainable: int
    reference = copy.deepcopy(reloaded).eval().requires_grad_(False)  # reference: A3JointModel
    loss, values = compute_grpo_loss(reloaded, reference, batch, cfg, device)  # loss: Tensor[]; values: dict[str,Tensor[]]
    loss.backward()
    assert torch.isfinite(loss)
    assert reloaded.base.planner.quality_head[0].weight.grad is not None
    for module in (reloaded.future_expert, reloaded.future_readout,  # module: nn.Module
                   reloaded.motion_head):
        assert all(p.grad is None for p in module.parameters())  # p: nn.Parameter
    test_loader = make_loader(args.cache_root, cfg, 'test', False, None, None)  # test_loader: DataLoader
    test_batch = next(iter(test_loader))  # test_batch: dict[str,Any]
    assert len(test_loader.dataset) == 2000
    assert not {'future_targets', 'motion_target', 'img_fut_front', 'flow_cur', 'flow_fut'} & set(test_batch)
    result = {'status': 'PASS', 'from_zero': True,
              'pretrained_components': ['DINOv3 vision backbone'],
              'task_checkpoint': None,
              'sft_trainable': trainable, 'grpo_trainable': grpo_trainable,
              'grad_norms': {k: float(v) for k, v in grads.items()},
              'losses': {k: float(losses[k].detach()) for k in
                         ('planner_loss', 'future_loss', 'motion_loss', 'total_loss')},
              'grpo_loss': float(loss.detach()), 'grpo_reward': float(values['reward'].detach()),
              'grpo_kl': float(values['kl'].detach()), 'test_samples': len(test_loader.dataset),
              'test_forbidden_inputs': []}  # result: dict[str,Any]; k: str; v: Tensor[]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'smoke.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='A3 future-motion + joint with camera budgets and path-speed decoupling.\n\nOnly the DINOv3 visual backbone is pretrained. Planner, future expert, motion\nhead and trajectory score modules are initialized here. The planner predicts a\ngeometric Bezier path and a separate speed profile, then retimes the path by\ncumulative arc length. Future DINO/RAFT targets are train/val supervision only\nand never test inputs.')  # parser: argparse.ArgumentParser
    sub = parser.add_subparsers(dest='command', required=True)  # sub: argparse._SubParsersAction
    for name in ('smoke', 'sft', 'grpo', 'evaluate'):  # name: str
        cmd = sub.add_parser(name)  # cmd: argparse.ArgumentParser
        cmd.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
        cmd.add_argument('--cache-root', type=Path, default=DEFAULT_CACHE)
        cmd.add_argument('--future-cache', type=Path, default=DEFAULT_FUTURE)
        cmd.add_argument('--motion-cache', type=Path, default=DEFAULT_MOTION)
        cmd.add_argument('--token-filter', type=Path, default=DEFAULT_TOKEN_FILTER)
        cmd.add_argument('--init-from', type=Path,
                         required=name in {'grpo', 'evaluate'}, default=None)
        cmd.add_argument('--out-dir', type=Path, required=True)
        cmd.add_argument('--epochs', type=int, default=20 if name == 'sft' else 8)
        cmd.add_argument('--eval-every', type=int, default=1)
        cmd.add_argument('--patience', type=int, default=4)
        cmd.add_argument('--select-metric', choices=['ade', 'loss'], default='loss')
        cmd.add_argument('--batch-size', type=int, default=2)
        cmd.add_argument('--grad-accum', type=int, default=4)
        cmd.add_argument('--workers', type=int, default=4)
        cmd.add_argument('--lr', type=float, default=2.5e-4)
        cmd.add_argument('--grpo-lr', type=float, default=1e-4)
        cmd.add_argument('--temperature', type=float, default=0.5)
        cmd.add_argument('--samples', type=int, default=8)
        cmd.add_argument('--beta', type=float, default=0.5)
        cmd.add_argument('--future-loss-weight', type=float, default=1.0)
        cmd.add_argument('--motion-loss-weight', type=float, default=1.0)
        cmd.add_argument('--limit-batches', type=int, default=0)
        cmd.add_argument('--no-amp', action='store_true')
        cmd.add_argument('--skip-test', action='store_true')
    args = parser.parse_args()  # args: argparse.Namespace
    for name in ('epochs', 'eval_every', 'patience', 'batch_size', 'grad_accum'):  # name: str
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    required = [args.weights, args.cache_root / 'index.json']  # required: list[Path]
    if args.command in {'grpo', 'evaluate'}:
        required.append(args.init_from)
    for path in required:  # path: Path
        if not path.is_file():
            raise FileNotFoundError(path)
    base.seed_everything(0)
    device = resolve_device('cuda')  # device: torch.device
    args.out_dir = args.out_dir.resolve()  # args.out_dir: Path
    if args.command == 'smoke':
        smoke(args, device)
    elif args.command == 'sft':
        train_sft(args, device)
    elif args.command == 'grpo':
        train_grpo(args, device)
    else:
        evaluate_saved(args, device)


if __name__ == '__main__':
    main()