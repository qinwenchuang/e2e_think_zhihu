from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

import data
import model as base


@dataclass
class ConvConfig:
    
    grid_h: int = 20  # grid_h: int
    grid_w: int = 20  # grid_w: int
    x_range: tuple[float, float] = (-10.0, 40.0)  # x_range: tuple[float,float] (len=2)
    y_range: tuple[float, float] = (-25.0, 25.0)  # y_range: tuple[float,float] (len=2)
    reference_z: float = -1.0  # reference_z: float
    layers: int = 2  # layers: int
    heads: int = 8  # heads: int
    sampling_points: int = 4  # sampling_points: int
    max_offset_normalized: float = 0.05  # max_offset_normalized: float
    dropout: float = 0.1  # dropout: float
    ffn_ratio: int = 4  # ffn_ratio: int
    context_layers: int = 2  # context_layers: int
    conv_stride: int = 2  # conv_stride: int

    def __post_init__(self) -> None:
        self.x_range = tuple(float(v) for v in self.x_range)  # self.x_range: tuple[float,float] (len=2); v: float
        self.y_range = tuple(float(v) for v in self.y_range)  # self.y_range: tuple[float,float] (len=2); v: float
        if min(self.grid_h, self.grid_w, self.layers, self.context_layers,
               self.heads, self.sampling_points, self.conv_stride) < 1:
            raise ValueError("BEV grid/layers/heads/points/conv_stride must be positive")
        if self.x_range[0] >= self.x_range[1] or self.y_range[0] >= self.y_range[1]:
            raise ValueError("invalid BEV metric range")

    @property
    def output_grid(self) -> tuple[int, int]:
        
        return ((self.grid_h - 1) // self.conv_stride + 1,
                (self.grid_w - 1) // self.conv_stride + 1)  # return: tuple[int,int] (len=2)


def project_bev_reference(
        reference_xyz: torch.Tensor, current2cam: torch.Tensor,  # reference_xyz: Tensor[Q,3]; current2cam: Tensor[B,V,4,4]
        cam_k_resize: torch.Tensor, distortion: torch.Tensor,  # cam_k_resize: Tensor[B,V,3,3]; distortion: Tensor[B,V,5]
        image_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:  # image_size: tuple[int,int] (len=2)







    device, dtype = current2cam.device, torch.float32  # device: torch.device; dtype: torch.dtype
    points = reference_xyz.to(device=device, dtype=dtype)  # points: Tensor[Q,3]
    transform = current2cam.float()  # transform: Tensor[B,V,4,4]
    intrinsic = cam_k_resize.float()  # intrinsic: Tensor[B,V,3,3]
    dist = distortion.float()  # dist: Tensor[B,V,5]
    batch, views = transform.shape[:2]  # batch: int; views: int
    if transform.shape[2:] != (4, 4) or intrinsic.shape[:2] != (batch, views):
        raise ValueError("calibration batch/view shapes are inconsistent")
    rotation, translation = transform[..., :3, :3], transform[..., :3, 3]  # rotation: Tensor[B,V,3,3]; translation: Tensor[B,V,3]
    camera = torch.einsum("bvij,bqj->bvqi", rotation,
                          points[None].expand(batch, -1, -1))  # camera: Tensor[B,V,Q,3]
    camera = camera + translation[:, :, None, :]  # camera: Tensor[B,V,Q,3]
    camera = camera.permute(0, 2, 1, 3)  # camera: Tensor[B,Q,V,3]
    depth = camera[..., 2]  # depth: Tensor[B,Q,V]
    safe_depth = depth.clamp_min(1e-6)  # safe_depth: Tensor[B,Q,V]
    x, y = camera[..., 0] / safe_depth, camera[..., 1] / safe_depth  # x: Tensor[B,Q,V]; y: Tensor[B,Q,V]
    x2, y2, xy = x.square(), y.square(), x * y  # x2: Tensor[B,Q,V]; y2: Tensor[B,Q,V]; xy: Tensor[B,Q,V]
    radius2 = x2 + y2  # radius2: Tensor[B,Q,V]
    radial = 1.0 + dist[:, None, :, 0] * radius2  # radial: Tensor[B,Q,V]
    radial = radial + dist[:, None, :, 1] * radius2.square()  # radial: Tensor[B,Q,V]
    radial = radial + dist[:, None, :, 4] * radius2.square() * radius2  # radial: Tensor[B,Q,V]
    distorted_x = x * radial + 2 * dist[:, None, :, 2] * xy  # distorted_x: Tensor[B,Q,V]
    distorted_x = distorted_x + dist[:, None, :, 3] * (radius2 + 2 * x2)  # distorted_x: Tensor[B,Q,V]
    distorted_y = y * radial + dist[:, None, :, 2] * (radius2 + 2 * y2)  # distorted_y: Tensor[B,Q,V]
    distorted_y = distorted_y + 2 * dist[:, None, :, 3] * xy  # distorted_y: Tensor[B,Q,V]
    intrinsic = intrinsic[:, None]  # intrinsic: Tensor[B,1,V,3,3]
    u = (intrinsic[..., 0, 0] * distorted_x
         + intrinsic[..., 0, 1] * distorted_y + intrinsic[..., 0, 2])  # u: Tensor[B,Q,V]
    v = (intrinsic[..., 1, 1] * distorted_y + intrinsic[..., 1, 2])  # v: Tensor[B,Q,V]
    pixels = torch.stack((u, v), dim=-1)  # pixels: Tensor[B,Q,V,2]
    width, height = image_size  # width: int; height: int
    size = pixels.new_tensor((float(width), float(height)))  # size: Tensor[2]
    normalized = (pixels + 0.5) / size * 2.0 - 1.0  # normalized: Tensor[B,Q,V,2]
    valid = ((depth > 1e-3) & (u >= 0) & (u <= width - 1)
             & (v >= 0) & (v <= height - 1)
             & torch.isfinite(normalized).all(dim=-1))  # valid: Tensor[B,Q,V]
    return normalized, valid  # return: tuple[Tensor[B,Q,V,2],Tensor[B,Q,V]]


class DeformableSpatialCrossAttention(nn.Module):


    def __init__(self, dim: int, cfg: ConvConfig, views: int = 7):  # dim: int; cfg: ConvConfig; views: int
        super().__init__()
        if dim % cfg.heads:
            raise ValueError("d_model must be divisible by BEV attention heads")
        self.cfg, self.heads, self.views = cfg, cfg.heads, views  # self.cfg: ConvConfig; self.heads: int; self.views: int
        self.head_dim = dim // cfg.heads  # self.head_dim: int
        self.value_proj = nn.Linear(dim, dim)  # self.value_proj: nn.Linear[D,D]
        self.sampling_offsets = nn.Linear(dim, cfg.heads * cfg.sampling_points * 2)  # self.sampling_offsets: nn.Linear[D,H*P*2]
        self.attention_weights = nn.Linear(
            dim, cfg.heads * views * cfg.sampling_points)  # self.attention_weights: nn.Linear[D,H*V*P]
        self.output_proj = nn.Linear(dim, dim)  # self.output_proj: nn.Linear[D,D]
        nn.init.zeros_(self.sampling_offsets.weight)
        nn.init.zeros_(self.sampling_offsets.bias)

    def forward(self, query: torch.Tensor, feature_maps: torch.Tensor,  # query: Tensor[B,Q,D]; feature_maps: Tensor[B,V,D,Hm,Wm]
                reference_xyz: torch.Tensor, batch: dict) -> torch.Tensor:  # reference_xyz: Tensor[Q,3]; batch: dict[str,object]
        batch_size, query_count, dim = query.shape  # batch_size: int; query_count: int; dim: int
        views, _, map_h, map_w = feature_maps.shape[1:]  # views: int; map_h: int; map_w: int
        if views != self.views:
            raise ValueError(f"expected {self.views} views, got {views}")
        output_dtype = query.dtype  # output_dtype: torch.dtype
        
        with torch.autocast(device_type=query.device.type, enabled=False):
            query = query.float()  # query: Tensor[B,Q,D]
            feature_maps = feature_maps.float()  # feature_maps: Tensor[B,V,D,Hm,Wm]
            reference, valid = project_bev_reference(
                reference_xyz, batch["cam_current2cam"], batch["cam_K_resize"],
                batch["cam_distortion"], (map_w * 16, map_h * 16))  # reference: Tensor[B,Q,V,2]; valid: Tensor[B,Q,V]
            points, heads, head_dim = self.cfg.sampling_points, self.heads, self.head_dim  # points: int; heads: int; head_dim: int
            offsets = self.sampling_offsets(query).reshape(
                batch_size, query_count, heads, points, 2)  # offsets: Tensor[B,Q,H,P,2]
            offsets = offsets.tanh() * self.cfg.max_offset_normalized  # offsets: Tensor[B,Q,H,P,2]
            locations = reference[:, :, :, None, None, :] + offsets[:, :, None]  # locations: Tensor[B,Q,V,H,P,2]
            weights = self.attention_weights(query).reshape(
                batch_size, query_count, heads, views, points)  # weights: Tensor[B,Q,H,V,P]
            weights = weights.permute(0, 2, 1, 3, 4)  # weights: Tensor[B,H,Q,V,P]
            
            valid_weights = valid[:, None, :, :, None]  # valid_weights: Tensor[B,1,Q,V,1]
            weights = weights.masked_fill(~valid_weights, -1e4).flatten(3).softmax(-1)  # weights: Tensor[B,H,Q,V*P]
            weights = weights.reshape(batch_size, heads, query_count, views, points)  # weights: Tensor[B,H,Q,V,P]
            weights = weights * valid_weights.to(weights.dtype)  # weights: Tensor[B,H,Q,V,P]

            values = self.value_proj(
                feature_maps.permute(0, 1, 3, 4, 2)).reshape(
                batch_size, views, map_h * map_w, heads, head_dim)  # values: Tensor[B,V,Hm*Wm,H,Dh]; feature_maps.permute: Tensor[B,V,Hm,Wm,D]
            values = values.permute(0, 1, 3, 4, 2)  # values: Tensor[B,V,H,Dh,Hm*Wm]
            maps = values.reshape(batch_size * views * heads, head_dim, map_h, map_w)  # maps: Tensor[B*V*H,Dh,Hm,Wm]
            grid = locations.permute(0, 2, 3, 1, 4, 5).reshape(
                batch_size * views * heads, query_count * points, 2)  # grid: Tensor[B*V*H,Q*P,2]
            sampled = F.grid_sample(
                maps, grid[:, :, None, :], mode="bilinear",
                padding_mode="zeros", align_corners=False)  # sampled: Tensor[B*V*H,Dh,Q*P,1]; grid_input: Tensor[B*V*H,Q*P,1,2]
            sampled = sampled.reshape(
                batch_size, views, heads, head_dim, query_count, points)  # sampled: Tensor[B,V,H,Dh,Q,P]
            sampled = sampled.permute(0, 2, 4, 1, 5, 3)  # sampled: Tensor[B,H,Q,V,P,Dh]
            attended = (sampled * weights[..., None]).sum(dim=(3, 4))  # attended: Tensor[B,H,Q,Dh]
            attended = attended.permute(0, 2, 1, 3).reshape(batch_size, query_count, dim)  # attended: Tensor[B,Q,D]
            output = self.output_proj(attended)  # output: Tensor[B,Q,D]
        return output.to(output_dtype)  # return: Tensor[B,Q,D]


class BEVFormerLayer(nn.Module):
    def __init__(self, dim: int, cfg: ConvConfig):  # dim: int; cfg: ConvConfig
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)  # self.query_norm: nn.LayerNorm[D]
        self.query_attention = nn.MultiheadAttention(
            dim, cfg.heads, dropout=cfg.dropout, batch_first=True)  # self.query_attention: nn.MultiheadAttention[D,H]
        self.spatial_norm = nn.LayerNorm(dim)  # self.spatial_norm: nn.LayerNorm[D]
        self.spatial_attention = DeformableSpatialCrossAttention(dim, cfg)  # self.spatial_attention: DeformableSpatialCrossAttention
        self.ffn_norm = nn.LayerNorm(dim)  # self.ffn_norm: nn.LayerNorm[D]
        hidden = dim * cfg.ffn_ratio  # hidden: int
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(hidden, dim), nn.Dropout(cfg.dropout))  # self.ffn: nn.Sequential[D,D*R,D]
        self.dropout = nn.Dropout(cfg.dropout)  # self.dropout: nn.Dropout

    def forward(self, query: torch.Tensor, feature_maps: torch.Tensor,  # query: Tensor[B,Q,D]; feature_maps: Tensor[B,V,D,Hm,Wm]
                reference_xyz: torch.Tensor, batch: dict) -> torch.Tensor:  # reference_xyz: Tensor[Q,3]; batch: dict[str,object]
        normalized = self.query_norm(query)  # normalized: Tensor[B,Q,D]
        query = query + self.dropout(self.query_attention(
            normalized, normalized, normalized, need_weights=False)[0])  # query: Tensor[B,Q,D]
        query = query + self.spatial_attention(
            self.spatial_norm(query), feature_maps, reference_xyz, batch)  # query: Tensor[B,Q,D]
        return query + self.ffn(self.ffn_norm(query))  # return: Tensor[B,Q,D]


class BEVFormerEncoder(nn.Module):
    def __init__(self, cfg: base.Config, bev_cfg: ConvConfig):  # cfg: base.Config; bev_cfg: ConvConfig
        super().__init__()
        self.cfg, self.bev_cfg = cfg, bev_cfg  # self.cfg: base.Config; self.bev_cfg: ConvConfig
        
        x = bev_cfg.x_range[0] + ((torch.arange(bev_cfg.grid_h) + 0.5)
                                  * (bev_cfg.x_range[1] - bev_cfg.x_range[0]) / bev_cfg.grid_h)  # x: Tensor[Hg]
        y = bev_cfg.y_range[0] + ((torch.arange(bev_cfg.grid_w) + 0.5)
                                  * (bev_cfg.y_range[1] - bev_cfg.y_range[0]) / bev_cfg.grid_w)  # y: Tensor[Wg]
        xx, yy = torch.meshgrid(x, y, indexing="ij")  # xx: Tensor[Hg,Wg]; yy: Tensor[Hg,Wg]
        xyz = torch.stack((xx, yy, torch.full_like(xx, bev_cfg.reference_z)), dim=-1)  # xyz: Tensor[Hg,Wg,3]
        self.register_buffer("reference_xyz", xyz.reshape(-1, 3).float())  # reference_xyz: Tensor[Q,3]
        normalized = torch.stack((
            2 * (xx - bev_cfg.x_range[0]) / (bev_cfg.x_range[1] - bev_cfg.x_range[0]) - 1,
            2 * (yy - bev_cfg.y_range[0]) / (bev_cfg.y_range[1] - bev_cfg.y_range[0]) - 1,
        ), dim=-1)  # normalized: Tensor[Hg,Wg,2]
        self.register_buffer("reference_coords", normalized.reshape(-1, 2).float())  # reference_coords: Tensor[Q,2]
        self.query_embed = nn.Parameter(torch.empty(1, xyz.reshape(-1, 3).shape[0], cfg.d_model))  # self.query_embed: Tensor[1,Q,D]
        nn.init.normal_(self.query_embed, std=0.02)
        self.position_mlp = nn.Sequential(
            nn.Linear(2, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_model))  # self.position_mlp: nn.Sequential[2,D,D]
        self.layers = nn.ModuleList([
            BEVFormerLayer(cfg.d_model, bev_cfg) for _ in range(bev_cfg.layers)])  # self.layers: nn.ModuleList[BEVFormerLayer] (len=bev_cfg.layers)
        self.norm = nn.LayerNorm(cfg.d_model)  # self.norm: nn.LayerNorm[D]

    def forward(self, features: torch.Tensor, batch: dict) -> dict:  # features: Tensor[B,V,N,D]; batch: dict[str,object]
        batch_size, views, patches, dim = features.shape  # batch_size: int; views: int; patches: int; dim: int
        height = self.cfg.image_h // 16  # height: int (Hm=24 by default)
        width = self.cfg.image_w // 16  # width: int (Wm=40 by default)
        if views != 7 or patches != height * width or dim != self.cfg.d_model:
            raise ValueError(f"unexpected dense DINO shape {tuple(features.shape)}")
        maps = features.reshape(batch_size, views, height, width, dim).permute(0, 1, 4, 2, 3)  # maps: Tensor[B,V,D,Hm,Wm]
        coords = self.reference_coords.to(device=features.device, dtype=features.dtype)  # coords: Tensor[Q,2]
        query = self.query_embed.to(features.dtype) + self.position_mlp(coords)  # query: Tensor[1,Q,D]
        query = query.expand(batch_size, -1, -1)  # query: Tensor[B,Q,D]
        for layer in self.layers:  # layer: BEVFormerLayer
            query = layer(query, maps, self.reference_xyz, batch)  # query: Tensor[B,Q,D]
        tokens = self.norm(query)  # tokens: Tensor[B,Q,D]
        return {"tokens": tokens, "coords": coords[None].expand(batch_size, -1, -1),
                "valid": torch.ones(batch_size, tokens.shape[1], dtype=torch.bool,
                                    device=features.device)}  # return: dict{tokens: Tensor[B,Q,D], coords: Tensor[B,Q,2], valid: Tensor[B,Q]}


class ConvPatchDownsampler(nn.Module):


    def __init__(self, dim: int, cfg: ConvConfig):  # dim: int; cfg: ConvConfig
        super().__init__()
        self.cfg = cfg  # self.cfg: ConvConfig
        groups = next(group for group in (8, 4, 2, 1) if dim % group == 0)  # groups: int; group: int
        self.downsample = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=cfg.conv_stride,
                      padding=1, bias=False),
            nn.GroupNorm(groups, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1),
        )  # self.downsample: nn.Sequential[D->D]
        out_h, out_w = cfg.output_grid  # out_h: int; out_w: int
        x = cfg.x_range[0] + ((torch.arange(out_h) + 0.5)
                              * (cfg.x_range[1] - cfg.x_range[0]) / out_h)  # x: Tensor[Ho]
        y = cfg.y_range[0] + ((torch.arange(out_w) + 0.5)
                              * (cfg.y_range[1] - cfg.y_range[0]) / out_w)  # y: Tensor[Wo]
        xx, yy = torch.meshgrid(x, y, indexing="ij")  # xx: Tensor[Ho,Wo]; yy: Tensor[Ho,Wo]
        normalized = torch.stack((
            2 * (xx - cfg.x_range[0]) / (cfg.x_range[1] - cfg.x_range[0]) - 1,
            2 * (yy - cfg.y_range[0]) / (cfg.y_range[1] - cfg.y_range[0]) - 1,
        ), dim=-1)  # normalized: Tensor[Ho,Wo,2]
        self.register_buffer("downsampled_coords", normalized.reshape(-1, 2).float())  # downsampled_coords: Tensor[Qo,2]

    def forward(self, features: torch.Tensor, coords: torch.Tensor) -> dict:  # features: Tensor[B,Q,D]; coords: Tensor[B,Q,2]
        batch, count, dim = features.shape  # batch: int; count: int; dim: int
        if count != self.cfg.grid_h * self.cfg.grid_w:
            raise ValueError(f"expected {self.cfg.grid_h * self.cfg.grid_w} BEV cells, got {count}")
        if coords.shape != (batch, count, 2):
            raise ValueError(f"unexpected BEV coordinate shape {tuple(coords.shape)}")
        maps = features.transpose(1, 2).reshape(
            batch, dim, self.cfg.grid_h, self.cfg.grid_w)  # maps: Tensor[B,D,Hg,Wg] (Hg=Wg=20 by default)
        maps = self.downsample(maps)  # maps: Tensor[B,D,Ho,Wo] (Ho=Wo=10 for default stride=2)
        out_h, out_w = self.cfg.output_grid  # out_h: int; out_w: int
        if maps.shape[-2:] != (out_h, out_w):
            raise RuntimeError(f"unexpected Conv output grid {tuple(maps.shape[-2:])}")
        tokens = maps.flatten(2).transpose(1, 2).contiguous()  # tokens: Tensor[B,Qo,D] (Qo=100 by default)
        coords = self.downsampled_coords.to(device=features.device, dtype=features.dtype)  # coords: Tensor[Qo,2]
        return {
            "tokens": tokens,
            "coords": coords[None].expand(batch, -1, -1),
            "valid": torch.ones(batch, out_h * out_w, dtype=torch.bool,
                                device=features.device),
        }  # return: dict{tokens: Tensor[B,Qo,D], coords: Tensor[B,Qo,2], valid: Tensor[B,Qo]}


class ContextBlock(nn.Module):

    def __init__(self, dim: int, heads: int, dropout: float):  # dim: int; heads: int; dropout: float
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)  # self.norm1: nn.LayerNorm[D]
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True)  # self.attention: nn.MultiheadAttention[D,H]
        self.norm2 = nn.LayerNorm(dim)  # self.norm2: nn.LayerNorm[D]
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout))  # self.ffn: nn.Sequential[D,4*D,D]
        self.dropout = nn.Dropout(dropout)  # self.dropout: nn.Dropout

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor,  # tokens: Tensor[B,N,D]; positions: Tensor[B,N,3]
                valid: torch.Tensor) -> torch.Tensor:  # valid: Tensor[B,N]
        del positions  
        normalized = self.norm1(tokens)  # normalized: Tensor[B,N,D]
        attended = self.attention(
            normalized, normalized, normalized,
            key_padding_mask=~valid, need_weights=False)[0]  # attended: Tensor[B,N,D]
        tokens = tokens + self.dropout(attended)  # tokens: Tensor[B,N,D]
        return tokens + self.ffn(self.norm2(tokens))  # return: Tensor[B,N,D]


class BEVProposalPlanner(base.ProposalPlanner):

    def __init__(self, cfg: base.Config, bev_cfg: ConvConfig):  # cfg: base.Config; bev_cfg: ConvConfig
        super().__init__(cfg)
        self.context_blocks = nn.ModuleList([
            ContextBlock(cfg.d_model, cfg.planner_heads, bev_cfg.dropout)
            for _ in range(bev_cfg.context_layers)])  # self.context_blocks: nn.ModuleList[ContextBlock] (len=bev_cfg.context_layers)
        
        del self.camera_embed
        del self.dt_embed
        del self.ego_motion_mlp

    def _prepare_view(self, view: dict, frame_dt: torch.Tensor,  # view: dict[str,Tensor[?]]; frame_dt: Tensor[B,T]
                      ego_motion: torch.Tensor):  # ego_motion: Tensor[B,T,3]
        del frame_dt, ego_motion
        tokens = view["tokens"]  # tokens: Tensor[B,N,D]
        batch, count, dim = tokens.shape  # batch: int; count: int; dim: int
        tokens = tokens + self.patch_xy_embed(view["coords"])  # tokens: Tensor[B,N,D]
        positions = tokens.new_zeros((batch, count, 3))  # positions: Tensor[B,N,3]
        return tokens, positions, view["valid"]  # return: tuple[Tensor[B,N,D],Tensor[B,N,3],Tensor[B,N]]

    def build_context(self, current: dict, history: dict, ego_status: torch.Tensor,  # current: dict[str,Tensor[?]]; history: dict[str,Tensor[?]]; ego_status: Tensor[B,T,S]
                      ego_motion: torch.Tensor, frame_dt: torch.Tensor):  # ego_motion: Tensor[B,T,3]; frame_dt: Tensor[B,T]
        return base._build_context_with_compatible_ego(
            self, current, history, ego_status, ego_motion, frame_dt)  # return: tuple[Tensor[B,N+M+1,D],Tensor[B,1,D],Tensor[B,N+M+1]]


class ConvBackbonePlanner(nn.Module):
    def __init__(self, cfg: base.Config, weights_path: str, bev_cfg: ConvConfig):  # cfg: base.Config; weights_path: str; bev_cfg: ConvConfig
        super().__init__()
        self.cfg, self.bev_cfg = cfg, bev_cfg  # self.cfg: base.Config; self.bev_cfg: ConvConfig
        self.encoder = base.DinoEncoder(cfg, weights_path)  # self.encoder: base.DinoEncoder
        self.bev_former = BEVFormerEncoder(cfg, bev_cfg)  # self.bev_former: BEVFormerEncoder
        self.conv_downsampler = ConvPatchDownsampler(cfg.d_model, bev_cfg)  # self.conv_downsampler: ConvPatchDownsampler
        self.planner = BEVProposalPlanner(cfg, bev_cfg)  # self.planner: BEVProposalPlanner

    def set_sft_trainable(self) -> int:
        
        
        for name, parameter in self.named_parameters():  # name: str; parameter: Tensor[?]
            if name.startswith("encoder."):
                parameter.requires_grad = any(
                    key in name for key in ("linear_a_", "linear_b_", ".neck."))  # parameter.requires_grad: bool; key: str
            else:
                parameter.requires_grad = True  # parameter.requires_grad: bool
        return sum(p.numel() for p in self.parameters() if p.requires_grad)  # return: int; p: Tensor[?]

    @staticmethod
    def empty_view(current: dict) -> dict:  # current: dict[str,Tensor[?]]
        return {"tokens": current["tokens"][:, :0],
                "coords": current["coords"][:, :0],
                "valid": current["valid"][:, :0]}  # return: dict{tokens: Tensor[B,0,D], coords: Tensor[B,0,2], valid: Tensor[B,0]}

    def encode_bev(self, batch: dict) -> dict:  # batch: dict[str,object]
        images = torch.cat((batch["img_cur"], batch["img_hist"]), dim=1)  # images: Tensor[B,7,3,Hi,Wi]
        if images.shape[1] != 7:
            raise ValueError(f"expected current4 + history3 views, got {images.shape}")
        batch_size, views = images.shape[:2]  # batch_size: int; views: int
        features = self.encoder(images.reshape(batch_size * views, *images.shape[2:]))  # features: Tensor[B*V,N,D]; images.reshape: Tensor[B*V,3,Hi,Wi]
        features = features.reshape(batch_size, views, *features.shape[1:])  # features: Tensor[B,V,N,D]
        bev = self.bev_former(features, batch)  # bev: dict{tokens: Tensor[B,Q,D], coords: Tensor[B,Q,2], valid: Tensor[B,Q]}
        return self.conv_downsampler(bev["tokens"], bev["coords"])  # return: dict{tokens: Tensor[B,Qo,D], coords: Tensor[B,Qo,2], valid: Tensor[B,Qo]}

    def forward(self, batch: dict) -> dict:  # batch: dict[str,object]
        current = self.encode_bev(batch)  # current: dict{tokens: Tensor[B,Qo,D], coords: Tensor[B,Qo,2], valid: Tensor[B,Qo]}
        return self.planner(current, self.empty_view(current), batch["ego_status"],
                            batch["ego_motion"], batch["frame_dt"])  # return: dict[str,object]


class A3ConvJointModel(base.A3JointModel):

    def __init__(self, cfg: base.Config, weights_path: str,  # cfg: base.Config; weights_path: str
                 a3_cfg: base.A3Config, bev_cfg: Optional[ConvConfig] = None):  # a3_cfg: base.A3Config; bev_cfg: ConvConfig | None
        nn.Module.__init__(self)  
        self.bev_cfg = bev_cfg or ConvConfig()  # self.bev_cfg: ConvConfig
        self.base = ConvBackbonePlanner(cfg, weights_path, self.bev_cfg)  # self.base: ConvBackbonePlanner
        self.cfg = a3_cfg  # self.cfg: base.A3Config
        self.future_expert = base.RawDinoFutureExpert(cfg, a3_cfg)  # self.future_expert: base.RawDinoFutureExpert
        self.future_readout = nn.Linear(a3_cfg.target_dim, cfg.d_model)  # self.future_readout: nn.Linear[Df,D]
        self.motion_head = nn.Linear(a3_cfg.target_dim, 2)  # self.motion_head: nn.Linear[Df,2]

    @staticmethod
    def _future_token_mask(batch: dict, future: torch.Tensor) -> torch.Tensor:  # batch: dict[str,object]; future: Tensor[B,F,Df]
        valid = torch.ones(future.shape[:2], dtype=torch.bool, device=future.device)  # valid: Tensor[B,F]
        for key in ("future_target_valid", "future_token_valid"):  # key: str
            if key in batch:
                mask = batch[key]  # mask: Tensor[B,F]
                if mask.shape != future.shape[:2]:
                    raise ValueError(f"{key} shape {mask.shape} != {future.shape[:2]}")
                valid = valid & mask.bool()  # valid: Tensor[B,F]
        return valid  # return: Tensor[B,F]

    def _future_readout_valid(self, batch: dict, future: torch.Tensor) -> torch.Tensor:  # batch: dict[str,object]; future: Tensor[B,F,Df]
        mask = batch.get("future_token_valid")  # mask: Tensor[B,F] | None
        if mask is None:
            return torch.ones(future.shape[:2], dtype=torch.bool, device=future.device)  # return: Tensor[B,F]
        if mask.shape != future.shape[:2]:
            raise ValueError(f"future_token_valid shape {mask.shape} != {future.shape[:2]}")
        return mask.to(device=future.device, dtype=torch.bool)  # return: Tensor[B,F]

    @staticmethod
    def _masked_future_loss(prediction: torch.Tensor, target: torch.Tensor,  # prediction: Tensor[B,F,Df]; target: Tensor[B,F,Df]
                            valid: torch.Tensor) -> torch.Tensor:  # valid: Tensor[B,F]
        prediction, target = prediction.float(), target.detach().float()  # prediction: Tensor[B,F,Df]; target: Tensor[B,F,Df]
        mse = (prediction - target).square().mean(dim=-1)  # mse: Tensor[B,F]
        cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1)  # cosine: Tensor[B,F]
        weight = valid.to(prediction.dtype)  # weight: Tensor[B,F]
        return ((mse + cosine) * weight).sum() / weight.sum().clamp_min(1.0)  # return: Tensor[]

    def _future_motion_loss(self, prediction: torch.Tensor, target: torch.Tensor,  # prediction: Tensor[B,T,2,Gh,Gw]; target: Tensor[B,T,2,Gh,Gw]
                            valid: Optional[torch.Tensor] = None) -> torch.Tensor:  # valid: Tensor[B,T,Gh,Gw] | None
        if valid is None:
            return super()._future_motion_loss(prediction, target)  # return: Tensor[]
        prediction, target = prediction.float(), target.detach().float()  # prediction: Tensor[B,T,2,Gh,Gw]; target: Tensor[B,T,2,Gh,Gw]
        error = torch.sqrt((prediction - target).square()
                           + self.cfg.motion_charbonnier_eps ** 2).mean(dim=2)  # error: Tensor[B,T,Gh,Gw]
        magnitude = target.norm(dim=2)  # magnitude: Tensor[B,T,Gh,Gw]
        if valid.shape != error.shape:
            raise ValueError(f"motion_target_valid shape {valid.shape} != {error.shape}")
        
        magnitude = magnitude.masked_fill(~valid.bool(), 0.0)  # magnitude: Tensor[B,T,Gh,Gw]
        magnitude = magnitude / magnitude.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)  # magnitude: Tensor[B,T,Gh,Gw]
        weight = (1.0 + (self.cfg.motion_foreground_boost - 1.0) * magnitude)  # weight: Tensor[B,T,Gh,Gw]
        weight = weight * valid.to(weight.dtype)  # weight: Tensor[B,T,Gh,Gw]
        return (error * weight).sum() / weight.sum().clamp_min(1e-6)  # return: Tensor[]

    def forward_from_encoded(self, current: dict, history: dict, batch: dict,  # current: dict[str,Tensor[?]]; history: dict[str,Tensor[?]]; batch: dict[str,object]
                             return_cache: bool = False) -> dict:  # return_cache: bool
        output = super().forward_from_encoded(
            current, history, batch, return_cache=return_cache)  # output: dict[str,object]
        
        if (output["future_loss"] is not None
                and {"future_target_valid", "future_token_valid"} & set(batch)):
            valid = self._future_token_mask(batch, output["future_latents"])  # valid: Tensor[B,F]
            output["future_loss"] = self._masked_future_loss(
                output["future_latents"], batch["future_targets"], valid)  # output["future_loss"]: Tensor[]
        if output["motion_loss"] is not None and "motion_target_valid" in batch:
            output["motion_loss"] = self._future_motion_loss(
                output["future_motion"], batch["motion_target"],
                batch["motion_target_valid"])  # output["motion_loss"]: Tensor[]
        return output  # return: dict[str,object]

    def forward(self, batch: dict, return_cache: bool = False) -> dict:  # batch: dict[str,object]; return_cache: bool
        current = self.base.encode_bev(batch)  # current: dict[str,Tensor[?]]
        return self.forward_from_encoded(
            current, self.base.empty_view(current), batch, return_cache=return_cache)  # return: dict[str,object]



def build_model(weights: Path, cfg: base.JointRuntimeConfig,  # weights: Path; cfg: base.JointRuntimeConfig
                a3_cfg: base.A3Config, device: torch.device) -> A3ConvJointModel:  # a3_cfg: base.A3Config; device: torch.device
    
    bev_cfg = getattr(cfg, "bev_cfg", None)  # bev_cfg: ConvConfig | None
    return A3ConvJointModel(cfg, str(weights), a3_cfg, bev_cfg).to(device)  # return: A3ConvJointModel


def runtime_from_checkpoint(checkpoint: dict, args) -> base.JointRuntimeConfig:  # checkpoint: dict[str,object]; args: argparse.Namespace
    values = dict(checkpoint["cfg"])  # values: dict[str,object]
    values.update(batch_size=args.batch_size, grad_accum=args.grad_accum,
                  num_workers=args.workers, amp=not args.no_amp)
    if hasattr(args, "lr"):
        values["lr"] = args.lr  # values["lr"]: float
    if hasattr(args, "grpo_lr"):
        values.update(grpo_lr=args.grpo_lr, grpo_temperature=args.temperature,
                      grpo_samples=args.samples, grpo_beta=args.beta)
    cfg = base.JointRuntimeConfig(**values)  # cfg: base.JointRuntimeConfig
    if (checkpoint.get("format") != "A3BEVConv-v1"
            or "bev_cfg" not in checkpoint):
        raise ValueError("checkpoint is not a compatible Conv-BEV checkpoint with bev_cfg")
    cfg.bev_cfg = ConvConfig(**checkpoint["bev_cfg"])  # cfg.bev_cfg: ConvConfig
    return cfg  # return: base.JointRuntimeConfig


def make_loader(cache_root: Path, cfg: base.JointRuntimeConfig, split: str,  # cache_root: Path; cfg: base.JointRuntimeConfig; split: str
                shuffle: bool, future_cache: Optional[Path], token_filter: Optional[Path],  # shuffle: bool; future_cache: Path | None; token_filter: Path | None
                drop_last: bool = False, motion_cache: Optional[Path] = None):  # drop_last: bool; motion_cache: Path | None
    return data.make_loader(
        cache_root, cfg, split, shuffle, future_cache, motion_cache, token_filter,
        drop_last=drop_last, calibration_cache=data.DEFAULT_CALIBRATION)  # return: torch.utils.data.DataLoader


def save_a3_checkpoint(path: Path, model: A3ConvJointModel,  # path: Path; model: A3ConvJointModel
                       cfg: base.JointRuntimeConfig, a3_cfg: base.A3Config,  # cfg: base.JointRuntimeConfig; a3_cfg: base.A3Config
                       epoch: int, stage: str) -> None:  # epoch: int; stage: str
    path = Path(path)  # path: Path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "A3BEVConv-v1", "epoch": int(epoch), "stage": stage,
        "model": model.state_dict(), "cfg": asdict(cfg), "a3_cfg": asdict(a3_cfg),
        "bev_cfg": asdict(model.bev_cfg), "architecture": "DINO-BEVFormer-ConvDownsample-Joint",
        "pape": False,
    }  # payload: dict[str,object] (len=9)
    temporary = path.with_suffix(path.suffix + ".tmp")  # temporary: Path
    torch.save(payload, temporary)
    temporary.replace(path)
    (path.parent / "bev_config.json").write_text(
        json.dumps(asdict(model.bev_cfg), indent=2), encoding="utf-8")


def load_a3_checkpoint(path: Path, model: A3ConvJointModel) -> dict:  # path: Path; model: A3ConvJointModel
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)  # payload: dict[str,object]
    if (payload.get("format") != "A3BEVConv-v1"
            or payload.get("pape") is not False):
        raise ValueError("checkpoint is not a compatible Conv-BEV checkpoint")
    if "bev_cfg" not in payload:
        raise ValueError("BEV checkpoint is missing bev_cfg")
    saved = ConvConfig(**payload["bev_cfg"])  # saved: ConvConfig
    if asdict(saved) != asdict(model.bev_cfg):
        raise ValueError(f"BEV config mismatch: checkpoint={asdict(saved)} model={asdict(model.bev_cfg)}")
    model.load_state_dict(payload["model"], strict=True)
    return payload  # return: dict[str,object]


def install_base_integration() -> None:
    base.build_model = build_model  # base.build_model: Callable[...,object]
    base.make_loader = make_loader  # base.make_loader: Callable[...,object]
    base.save_a3_checkpoint = save_a3_checkpoint  # base.save_a3_checkpoint: Callable[...,None]
    base.load_a3_checkpoint = load_a3_checkpoint  # base.load_a3_checkpoint: Callable[...,dict[str,object]]
    base.runtime_from_checkpoint = runtime_from_checkpoint  # base.runtime_from_checkpoint: Callable[...,base.JointRuntimeConfig]


def main() -> None:
    parser = argparse.ArgumentParser(description="DINO -> BEVFormer -> ConvDownsample -> Joint Path-Speed planner.\n\nOnly DINOv3 is pretrained. The BEV encoder, convolutional downsampler,\nfuture/motion expert and planner are trained from scratch. This variant keeps\nmodel_bev.py's calibration-guided compact BEVFormer and replaces its hybrid\nuniform/learned top-k selector with a differentiable stride-2 2D convolution.\nAll downsampled grid cells are retained with regular metric-center coordinates;\nthere is no patch top-k, selection noise or selector gate.\n\nThe seven DINO views are current F0/B0/L0/R0 followed by historical F0\n(t-3,t-2,t-1). History is fused in the current ego BEV frame. PaPE and\nper-image context tokens are not used.")  # parser: argparse.ArgumentParser
    sub = parser.add_subparsers(dest="command", required=True)  # sub: argparse._SubParsersAction
    for name in ("smoke", "sft", "grpo", "evaluate"):  # name: str
        cmd = sub.add_parser(name)  # cmd: argparse.ArgumentParser
        cmd.add_argument("--weights", type=Path, default=base.DEFAULT_WEIGHTS)
        cmd.add_argument("--cache-root", type=Path, default=data.DEFAULT_CACHE)
        cmd.add_argument("--future-cache", type=Path, default=data.DEFAULT_FUTURE)
        cmd.add_argument("--motion-cache", type=Path, default=data.DEFAULT_MOTION)
        cmd.add_argument("--token-filter", type=Path, default=data.DEFAULT_TOKEN_FILTER)
        cmd.add_argument("--calibration-cache", type=Path, default=data.DEFAULT_CALIBRATION)
        cmd.add_argument("--init-from", type=Path,
                         required=name in {"grpo", "evaluate"}, default=None)
        cmd.add_argument("--out-dir", type=Path, required=True)
        cmd.add_argument("--epochs", type=int, default=20 if name == "sft" else 8)
        cmd.add_argument("--eval-every", type=int, default=1)
        cmd.add_argument("--patience", type=int, default=4)
        cmd.add_argument("--select-metric", choices=("ade", "loss"), default="loss")
        cmd.add_argument("--batch-size", type=int, default=2)
        cmd.add_argument("--grad-accum", type=int, default=4)
        cmd.add_argument("--workers", type=int, default=4)
        cmd.add_argument("--lr", type=float, default=2.5e-4)
        cmd.add_argument("--grpo-lr", type=float, default=1e-4)
        cmd.add_argument("--temperature", type=float, default=0.5)
        cmd.add_argument("--samples", type=int, default=8)
        cmd.add_argument("--beta", type=float, default=0.5)
        cmd.add_argument("--future-loss-weight", type=float, default=1.0)
        cmd.add_argument("--motion-loss-weight", type=float, default=1.0)
        cmd.add_argument("--limit-batches", type=int, default=0)
        cmd.add_argument("--no-amp", action="store_true")
        cmd.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()  # args: argparse.Namespace
    for name in ("epochs", "eval_every", "patience", "batch_size", "grad_accum"):  # name: str
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    
    calibration_cache = args.calibration_cache  # calibration_cache: Path
    def configured_loader(*loader_args, **loader_kwargs):  # loader_args: tuple[object,...]; loader_kwargs: dict[str,object]
        loader_kwargs["calibration_cache"] = calibration_cache  # loader_kwargs["calibration_cache"]: Path
        return data.make_loader(*loader_args, **loader_kwargs)  # return: torch.utils.data.DataLoader
    global make_loader
    def integrated_loader(cache_root, cfg, split, shuffle, future_cache, token_filter,  # cache_root: Path; cfg: base.JointRuntimeConfig; split: str; shuffle: bool; future_cache: Path | None; token_filter: Path | None
                          drop_last=False, motion_cache=None):  # drop_last: bool; motion_cache: Path | None
        return configured_loader(
            cache_root, cfg, split, shuffle, future_cache, motion_cache, token_filter,
            drop_last=drop_last, calibration_cache=calibration_cache)  # return: torch.utils.data.DataLoader
    make_loader = integrated_loader  # make_loader: Callable[...,torch.utils.data.DataLoader]
    required = [args.weights, args.cache_root / "index.json",
                args.calibration_cache / "calibration_meta.json",
                args.calibration_cache / "audit.json"]  # required: list[Path] (len=4)
    if args.command in {"grpo", "evaluate"}:
        required.append(args.init_from)
    for path in required:  # path: Path
        if not path.is_file():
            raise FileNotFoundError(path)
    data.seed_everything(0)
    device = base.resolve_device("cuda")  # device: torch.device
    args.out_dir = args.out_dir.resolve()  # args.out_dir: Path
    install_base_integration()
    {"smoke": base.smoke, "sft": base.train_sft,
     "grpo": base.train_grpo, "evaluate": base.evaluate_saved}[args.command](args, device)


if __name__ == "__main__":
    main()
