from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent  # ROOT: Path
DEFAULT_CACHE = ROOT / "data" / "cache"  # DEFAULT_CACHE: Path
DEFAULT_FUTURE = ROOT / "data" / "dino_future_targets"  # DEFAULT_FUTURE: Path
DEFAULT_MOTION = ROOT / "data" / "motion_targets"  # DEFAULT_MOTION: Path
DEFAULT_MANIFEST = ROOT / "data" / "future_manifest.json"  # DEFAULT_MANIFEST: Path
DEFAULT_TOKEN_FILTER = ROOT / "data" / "valid_tokens.json"  # DEFAULT_TOKEN_FILTER: Path
DEFAULT_RAFT_WEIGHTS = (
    ROOT / "assets" / "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
)  # DEFAULT_RAFT_WEIGHTS: Path
DEFAULT_AUDIT_OUTPUT = ROOT / "data" / "audit.json"  # DEFAULT_AUDIT_OUTPUT: Path
DEFAULT_CALIBRATION = ROOT / "data" / "calibration"  # DEFAULT_CALIBRATION: Path
FORMAL_COUNTS = {"train": 10000, "val": 2000, "test": 2000}  # FORMAL_COUNTS: dict[str, int] (len=3)
CALIBRATION_SHAPES = {
    "cam_K": (7, 3, 3),
    "cam_current2cam": (7, 4, 4),
    "cam_distortion": (7, 5),
    "cam_img_size_orig": (7, 2),
    "cam_frame_dt": (7,),
    "cam_frame_offset": (7,),
    "cam_source_frame": (7,),
}  # CALIBRATION_SHAPES: dict[str, tuple[int, ...]] (len=7)
CALIBRATION_FRAME_OFFSET = np.array([0, 0, 0, 0, -3, -2, -1], dtype=np.int64)  # CALIBRATION_FRAME_OFFSET: np.ndarray[7]
CALIBRATION_VIEW_NAMES = (
    "CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0",
    "CAM_F0_t3", "CAM_F0_t2", "CAM_F0_t1",
)  # CALIBRATION_VIEW_NAMES: tuple[str, ...] (len=7)
FUTURE_TARGET_SHAPE = (128, 384)  # FUTURE_TARGET_SHAPE: tuple[int, int] (len=2)
MOTION_TARGET_SHAPE = (4, 2, 4, 8)  # MOTION_TARGET_SHAPE: tuple[int, int, int, int] (len=4)
FUTURE_TARGET_VALID_SHAPE = (128,)  # FUTURE_TARGET_VALID_SHAPE: tuple[int] (len=1)
MOTION_TARGET_VALID_SHAPE = (4, 4, 8)  # MOTION_TARGET_VALID_SHAPE: tuple[int, int, int] (len=3)
FUTURE_TOKEN_VALID_SHAPE = (128,)  # FUTURE_TOKEN_VALID_SHAPE: tuple[int] (len=1)
FUTURE_OPTIONAL_VALID_SHAPES = {
    "future_target_valid": FUTURE_TARGET_VALID_SHAPE,
    "future_token_valid": FUTURE_TOKEN_VALID_SHAPE,
}  # FUTURE_OPTIONAL_VALID_SHAPES: dict[str, tuple[int, ...]] (len=2)
MOTION_OPTIONAL_VALID_SHAPES = {
    "motion_target_valid": MOTION_TARGET_VALID_SHAPE,
}  # MOTION_OPTIONAL_VALID_SHAPES: dict[str, tuple[int, ...]] (len=1)
MAX_CURRENT_BOXES = 256  # MAX_CURRENT_BOXES: int

NUM_HISTORY = 4  # NUM_HISTORY: int
NUM_FUTURE = 8  # NUM_FUTURE: int
CAMS_CURRENT = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")  # CAMS_CURRENT: tuple[str, ...] (len=4)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # IMAGENET_MEAN: np.ndarray[3]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)  # IMAGENET_STD: np.ndarray[3]



@dataclass
class Config:
    image_w: int = 640  # image_w: int
    image_h: int = 384  # image_h: int
    seed: int = 0  # seed: int
    d_model: int = 256  # d_model: int
    lora_rank: int = 64  # lora_rank: int
    patch_keep_current: int = 64  # patch_keep_current: int
    patch_keep_history: int = 32  # patch_keep_history: int
    patch_uniform_ratio: float = 0.5  # patch_uniform_ratio: float
    patch_selector_noise: float = 0.05  # patch_selector_noise: float
    pape_context_layers: int = 1  # pape_context_layers: int
    pape_m: int = 8  # pape_m: int
    pape_time_scale: float = 2.0  # pape_time_scale: float
    context_dropout: float = 0.1  # context_dropout: float
    planner_heads: int = 8  # planner_heads: int
    num_proposals: int = 64  # num_proposals: int
    decoder_layers: int = 4  # decoder_layers: int
    scorer_layers: int = 2  # scorer_layers: int
    bezier_n_ctrl: int = 5  # bezier_n_ctrl: int
    topk: int = 5  # topk: int
    topk_decay: float = 0.5  # topk_decay: float
    planner_score_detach: bool = True  # planner_score_detach: bool
    w_traj: float = 1.0  # w_traj: float
    w_score: float = 0.5  # w_score: float
    batch_size: int = 2  # batch_size: int
    grad_accum: int = 4  # grad_accum: int
    lr: float = 2.5e-4  # lr: float
    weight_decay: float = 0.01  # weight_decay: float
    warmup_ratio: float = 0.1  # warmup_ratio: float
    num_workers: int = 4  # num_workers: int
    amp: bool = True  # amp: bool
    w_r_lane: float = 1.0  # w_r_lane: float
    w_r_prog: float = 0.5  # w_r_prog: float
    w_r_comf: float = 0.2  # w_r_comf: float
    w_r_gt: float = 0.3  # w_r_gt: float
    pc_x_min: float = -10.0  # pc_x_min: float
    pc_x_max: float = 40.0  # pc_x_max: float
    pc_y_min: float = -25.0  # pc_y_min: float
    pc_y_max: float = 25.0  # pc_y_max: float
    bev_grid: int = 50  # bev_grid: int
    bev_map_stride: int = 2  # bev_map_stride: int
    ego_len: float = 4.9  # ego_len: float
    ego_wid: float = 2.3  # ego_wid: float
    col_margin: float = 0.3  # col_margin: float

    @property
    def bev_pixel_size(
        self,  # self: Config
    ) -> float:
        return (self.pc_x_max - self.pc_x_min) / self.bev_grid  # return: float

    @property
    def bev_map_size(
        self,  # self: Config
    ) -> tuple[int, int]:
        size = self.bev_grid * self.bev_map_stride  # size: int
        return size, size  # return: tuple[int, int] (len=2)

def seed_everything(
    seed: int,  # seed: int
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # torch.backends.cudnn.benchmark: bool


def seed_worker(
    worker_id: int,  # worker_id: int
) -> None:
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)  # seed: int
    random.seed(seed)
    np.random.seed(seed)


def color_jitter(
    img: np.ndarray,  # img: np.ndarray[H,W,3]
    rng: np.random.RandomState,  # rng: np.random.RandomState
) -> np.ndarray:
    img = img * rng.uniform(0.75, 1.25)  # img: np.ndarray[H,W,3]
    mean = img.mean(axis=(0, 1), keepdims=True)  # mean: np.ndarray[1,1,3]
    img = (img - mean) * rng.uniform(0.75, 1.25) + mean  # img: np.ndarray[H,W,3]
    gray = img.mean(axis=2, keepdims=True)  # gray: np.ndarray[H,W,1]
    img = (img - gray) * rng.uniform(0.75, 1.25) + gray  # img: np.ndarray[H,W,3]
    return np.clip(img, 0.0, 1.0).astype(np.float32)  # return: np.ndarray[H,W,3]


def grid_mask(
    img: np.ndarray,  # img: np.ndarray[H,W,3]
    rng: np.random.RandomState,  # rng: np.random.RandomState
) -> np.ndarray:
    if rng.rand() > 0.5:
        return img  # return: np.ndarray[H,W,3]
    h, w = img.shape[:2]  # h: int; w: int
    unit = rng.randint(48, 97)  # unit: int
    ox, oy = rng.randint(0, unit), rng.randint(0, unit)  # ox: int; oy: int
    mask = np.ones((h, w, 1), dtype=np.float32)  # mask: np.ndarray[H,W,1]
    for y in range(oy, h, unit):  # y: int
        for x in range(ox, w, unit):  # x: int
            if rng.rand() < 0.5:
                mask[y:y + unit, x:x + unit] = 0.0  # mask[y:y + unit, x:x + unit]: np.ndarray[?,?,1]
    return (img * mask).astype(np.float32)  # return: np.ndarray[H,W,3]


class DriveDataset(Dataset):
    def __init__(
        self,  # self: DriveDataset
        cache_root: Path,  # cache_root: Path
        cfg: Config,  # cfg: Config
        split: str,  # split: str
        augment: bool = False,  # augment: bool
    ):
        self.cache_root = Path(cache_root)  # self.cache_root: Path
        self.cfg = cfg  # self.cfg: Config
        self.augment = augment  # self.augment: bool
        self.rng = np.random.RandomState(
            (os.getpid() & 0xFFFF) if augment else cfg.seed + 1
        )  # self.rng: np.random.RandomState
        with (self.cache_root / "index.json").open(encoding="utf-8") as handle:  # handle: IO[str]
            index = json.load(handle)  # index: list[dict[str, Any]]
        if not isinstance(index, list):
            raise ValueError("cache index.json must contain a list")
        self.entries = [entry for entry in index
                        if entry.get("split", "train") == split]  # self.entries: list[dict[str, Any]]; entry: dict[str, Any]
        if not self.entries:
            raise RuntimeError(f"empty dataset: {cache_root} split={split}")
        if cfg.image_h % 16 or cfg.image_w % 16:
            raise ValueError("DINOv3-S/16 要求 image_h、image_w 能被 16 整除")

    def __len__(
        self,  # self: DriveDataset
    ) -> int:
        return len(self.entries)  # return: int

    def load_image(
        self,  # self: DriveDataset
        token: str,  # token: str
        tag: str,  # tag: str
    ) -> np.ndarray:
        path = self.cache_root / "images" / token / f"{tag}.jpg"  # path: Path
        with Image.open(path) as image:  # image: PIL.Image.Image
            image = image.convert("RGB").resize(
                (self.cfg.image_w, self.cfg.image_h), Image.Resampling.BILINEAR
            )  # image: PIL.Image.Image[image_w,image_h]
            array = np.asarray(image, dtype=np.float32) / 255.0  # array: np.ndarray[image_h,image_w,3]
        if self.augment:
            array = grid_mask(color_jitter(array, self.rng), self.rng)  # array: np.ndarray[image_h,image_w,3]
        return ((array - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)  # return: np.ndarray[3,image_h,image_w]

    def __getitem__(
        self,  # self: DriveDataset
        index: int,  # index: int
    ) -> dict:
        token = str(self.entries[index]["token"])  # token: str
        with np.load(self.cache_root / "labels" / f"{token}.npz",
                     allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
            traj = data["traj"].astype(np.float32)  # traj: np.ndarray[?]
            ego_status = data["ego_status"].astype(np.float32)  # ego_status: np.ndarray[?]
            ego_motion = data["ego_poses_local"].astype(np.float32)  # ego_motion: np.ndarray[?]
            frame_dt = (data["frame_dt"].astype(np.float32)
                        if "frame_dt" in data else
                        np.array([-1.5, -1.0, -0.5, 0.0], dtype=np.float32))  # frame_dt: np.ndarray[4]
            bev_map = (data["bev_map"].astype(np.int64)
                       if "bev_map" in data else
                       np.zeros(self.cfg.bev_map_size, dtype=np.int64))  # bev_map: np.ndarray[S,S]
            if "future_boxes" in data and "future_valid" in data:
                future_boxes = data["future_boxes"].astype(np.float32)  # future_boxes: np.ndarray[?]
                future_valid = data["future_valid"].astype(np.uint8)  # future_valid: np.ndarray[?]
            else:
                future_boxes = np.zeros((NUM_FUTURE, 1, 7), dtype=np.float32)  # future_boxes: np.ndarray[8,1,7]
                future_valid = np.zeros((NUM_FUTURE, 1), dtype=np.uint8)  # future_valid: np.ndarray[8,1]

        img_hist = np.stack([self.load_image(token, f"t{k}") for k in (3, 2, 1)])  # img_hist: np.ndarray[3,3,image_h,image_w]; k: int
        img_cur = np.stack([self.load_image(token, cam) for cam in CAMS_CURRENT])  # img_cur: np.ndarray[4,3,image_h,image_w]; cam: str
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
        }  # return: dict[str, Any]


def _target_valid_array(
    array: np.ndarray,  # array: np.ndarray[?]
    path: Path,  # path: Path
    key: str,  # key: str
    shape: tuple[int, ...],  # shape: tuple[int, ...]
) -> np.ndarray:
    if array.shape != shape:
        raise ValueError(f"{path}: {key} shape {array.shape}, expected {shape}")
    is_bool = np.issubdtype(array.dtype, np.bool_)  # is_bool: bool
    if not np.issubdtype(array.dtype, np.number) and not is_bool:
        raise ValueError(f"{path}: {key} must be numeric or bool")
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: {key} must be finite")
    if not is_bool and not np.logical_or(array == 0, array == 1).all():
        raise ValueError(f"{path}: {key} numeric validity masks must contain only 0/1")
    try:
        return array.astype(np.bool_, copy=False)  # return: np.ndarray[shape]
    except (TypeError, ValueError, OverflowError) as error:  # error: TypeError | ValueError | OverflowError
        raise ValueError(f"{path}: {key} cannot be converted to bool") from error


def _target_tensors(
    path: Path,  # path: Path
    key: str,  # key: str
    shape: tuple[int, ...],  # shape: tuple[int, ...]
    optional_valid_shapes: dict[str, tuple[int, ...]],  # optional_valid_shapes: dict[str, tuple[int, ...]]
) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
        if key not in data:
            raise KeyError(f"{key} missing from {path}")
        array = data[key]  # array: np.ndarray[shape]
        optional_valid = {
            valid_key: data[valid_key]
            for valid_key in optional_valid_shapes if valid_key in data
        }  # optional_valid: dict[str, Any]; valid_key: str
    if array.shape != shape:
        raise ValueError(f"{path}: {key} shape {array.shape}, expected {shape}")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"{path}: {key} must be numeric and finite")
    tensors = {key: torch.from_numpy(array.astype(np.float32))}  # tensors: dict[str, Tensor[?]]
    for valid_key, valid_array in optional_valid.items():  # valid_key: str; valid_array: np.ndarray[shape]
        valid_array = _target_valid_array(
            valid_array, path, valid_key, optional_valid_shapes[valid_key]
        )  # valid_array: np.ndarray[shape]
        tensors[valid_key] = torch.from_numpy(valid_array)  # tensors[valid_key]: Tensor[?]
    return tensors  # return: dict[str, Tensor[?]]


def _target_tensor(
    path: Path,  # path: Path
    key: str,  # key: str
    shape: tuple[int, ...],  # shape: tuple[int, ...]
) -> torch.Tensor:
    return _target_tensors(path, key, shape, {})[key]  # return: Tensor[shape]


class A3JointDataset(DriveDataset):

    def __init__(
        self,  # self: A3JointDataset
        cache_root: Path,  # cache_root: Path
        cfg: Config,  # cfg: Config
        split: str,  # split: str
        augment: bool = False,  # augment: bool
        future_cache: Optional[Path] = None,  # future_cache: Path | None
        motion_cache: Optional[Path] = None,  # motion_cache: Path | None
        token_filter: Optional[Path] = None,  # token_filter: Path | None
        calibration_cache: Optional[Path] = None,  # calibration_cache: Path | None
    ):
        if split not in FORMAL_COUNTS:
            raise ValueError(f"unknown split {split!r}; expected train/val/test")
        super().__init__(cache_root, cfg, split, augment=augment)
        self.split = split  # self.split: str
        self.is_test = split == "test"  # self.is_test: bool
        self.future_cache = (None if self.is_test or future_cache is None
                             else Path(future_cache))  # self.future_cache: Path | None
        self.motion_cache = (None if self.is_test or motion_cache is None
                             else Path(motion_cache))  # self.motion_cache: Path | None
        self.calibration_cache = (None if calibration_cache is None
                                  else Path(calibration_cache))  # self.calibration_cache: Path | None
        if not self.is_test and token_filter is not None:
            allowed = set(json.loads(Path(token_filter).read_text(encoding="utf-8")))  # allowed: set[str]
            self.entries = [entry for entry in self.entries
                            if str(entry["token"]) in allowed]  # self.entries: list[dict[str, Any]]; entry: dict[str, Any]
            if not self.entries:
                raise RuntimeError(f"token filter 后数据集为空：{token_filter}")
        self.epoch = 0  # self.epoch: int

    def set_epoch(
        self,  # self: A3JointDataset
        epoch: int,  # epoch: int
    ) -> None:
        self.epoch = int(epoch)  # self.epoch: int

    def __getitem__(
        self,  # self: A3JointDataset
        index: int,  # index: int
    ) -> dict:
        if self.augment:
            self.rng.seed(self.cfg.seed + self.epoch * 1_000_003 + index)
        item = super().__getitem__(index)  # item: dict[str, Any]
        token = str(self.entries[index]["token"])  # token: str
        if self.calibration_cache is not None:
            item.update(_calibration_tensors(
                self.calibration_cache / f"{token}.npz",
                self.cfg.image_w, self.cfg.image_h, expected_token=token,
            ))
        if not self.is_test:
            if self.future_cache is not None:
                item.update(_target_tensors(
                    self.future_cache / f"{token}.npz",
                    "future_targets", FUTURE_TARGET_SHAPE,
                    FUTURE_OPTIONAL_VALID_SHAPES,
                ))
            if self.motion_cache is not None:
                item.update(_target_tensors(
                    self.motion_cache / f"{token}.npz",
                    "motion_target", MOTION_TARGET_SHAPE,
                    MOTION_OPTIONAL_VALID_SHAPES,
                ))
        else:
            for target_key in (
                "future_targets", "future_target_valid", "future_token_valid",
                "motion_target", "motion_target_valid",
            ):  # target_key: str
                item.pop(target_key, None)

        with np.load(self.cache_root / "labels" / f"{token}.npz",
                     allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
            boxes = np.asarray(data["boxes"], dtype=np.float32)  # boxes: np.ndarray[N,7]
            classes = np.asarray(data["box_cls"], dtype=np.float32)  # classes: np.ndarray[N]
        if boxes.ndim != 2 or boxes.shape[1] != 7:
            raise ValueError(f"{token}: boxes must have shape [N,7], got {boxes.shape}")
        if classes.shape != (len(boxes),):
            raise ValueError(
                f"{token}: box_cls shape {classes.shape}, expected ({len(boxes)},)"
            )
        if not np.isfinite(boxes).all() or not np.isfinite(classes).all():
            raise ValueError(f"{token}: current boxes/classes must be finite")
        count = min(len(boxes), MAX_CURRENT_BOXES)  # count: int
        padded = np.zeros((MAX_CURRENT_BOXES, 7), dtype=np.float32)  # padded: np.ndarray[256,7]
        padded_classes = np.full((MAX_CURRENT_BOXES,), -1, dtype=np.float32)  # padded_classes: np.ndarray[256]
        valid = np.zeros((MAX_CURRENT_BOXES,), dtype=np.bool_)  # valid: np.ndarray[256]
        padded[:count] = boxes[:count]  # padded[:count]: np.ndarray[count,7]
        padded_classes[:count] = classes[:count]  # padded_classes[:count]: np.ndarray[count]
        valid[:count] = True  # valid[:count]: np.ndarray[count]
        item.update(current_boxes=padded, current_box_cls=padded_classes,
                    current_box_valid=valid)

        mode = "train" if self.augment else "eval"  # mode: str
        probability = float(getattr(self.cfg, f"external_evidence_{mode}", 0.0))  # probability: float
        if probability > 0:
            digest = hashlib.sha256(f"{mode}:{token}".encode()).digest()  # digest: bytes (len=32)
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))  # rng: np.random.Generator
            if rng.random() < probability:
                if rng.random() < self.cfg.traffic_light_observed_prob:
                    item["traffic_light"] = np.int64(rng.integers(0, 3))  # item['traffic_light']: np.int64
                if rng.random() < self.cfg.turn_signal_observed_prob:
                    item["turn_signal"] = np.int64(rng.integers(0, 3))  # item['turn_signal']: np.int64
        return item  # return: dict[str, Any]


def make_loader(
    cache_root: Path,  # cache_root: Path
    cfg: Config,  # cfg: Config
    split: str,  # split: str
    shuffle: bool,  # shuffle: bool
    future_cache: Optional[Path],  # future_cache: Path | None
    motion_cache: Optional[Path],  # motion_cache: Path | None
    token_filter: Optional[Path],  # token_filter: Path | None
    drop_last: bool = False,  # drop_last: bool
    calibration_cache: Optional[Path] = None,  # calibration_cache: Path | None
) -> DataLoader:
    dataset = A3JointDataset(
        cache_root, cfg, split, augment=shuffle, future_cache=future_cache,
        motion_cache=motion_cache,
        token_filter=token_filter if split != "test" else None,
        calibration_cache=calibration_cache,
    )  # dataset: A3JointDataset
    generator = torch.Generator().manual_seed(cfg.seed)  # generator: torch.Generator
    return DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=shuffle,
        num_workers=cfg.num_workers if shuffle else 0,
        pin_memory=True, persistent_workers=False,
        worker_init_fn=seed_worker if shuffle else None,
        drop_last=drop_last, generator=generator,
    )  # return: DataLoader


def assert_formal_counts(
    train_loader: DataLoader,  # train_loader: DataLoader
    val_loader: DataLoader,  # val_loader: DataLoader
) -> None:
    train_count, val_count = len(train_loader.dataset), len(val_loader.dataset)  # train_count: int; val_count: int
    if train_count != FORMAL_COUNTS["train"] or val_count != FORMAL_COUNTS["val"]:
        raise RuntimeError(
            f"正式协议要求 train=10000、val=2000，实际为 {train_count}/{val_count}"
        )



def move_batch(
    batch: dict,  # batch: dict[str, Any]
    device: torch.device,  # device: torch.device
) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value)
            else value for key, value in batch.items()}  # return: dict[str, Any]; key: str; value: Any

























def sha256(
    path: Path,  # path: Path
) -> str:
    digest = hashlib.sha256()  # digest: Any
    with Path(path).open("rb") as handle:  # handle: IO[bytes]
        for block in iter(lambda: handle.read(1 << 20), b""):  # block: bytes
            digest.update(block)
    return digest.hexdigest()  # return: str


def resolve_device(
    name: str,  # name: str
) -> torch.device:

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for RAFT preprocessing but is unavailable")
    return torch.device(name)  # return: torch.device


def load_rgb(
    path: Path,  # path: Path
    width: int,  # width: int
    height: int,  # height: int
) -> torch.Tensor:
    with Image.open(path) as image:  # image: PIL.Image.Image
        image = image.convert("RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )  # image: PIL.Image.Image[width,height]
        array = np.asarray(image, dtype=np.float32) / 255.0  # array: np.ndarray[height,width,3]
    return torch.from_numpy(array.copy()).permute(2, 0, 1)  # return: Tensor[3,height,width]


def valid_file(
    path: Path,  # path: Path
    key: str,  # key: str
    shape: tuple[int, ...],  # shape: tuple[int, ...]
) -> bool:
    path = Path(path)  # path: Path
    if not path.is_file():
        return False  # return: bool
    try:
        with np.load(path, allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
            if key not in data:
                return False  # return: bool
            array = data[key]  # array: np.ndarray[shape]
            return (array.shape == shape
                    and np.issubdtype(array.dtype, np.number)
                    and bool(np.isfinite(array).all()))  # return: bool
    except Exception:
        return False  # return: bool


def samples_from(
    path: Path,  # path: Path
) -> list[dict]:

    payload = json.loads(Path(path).read_text(encoding="utf-8"))  # payload: dict[str, Any] | list[Any]
    rows = payload["samples"] if isinstance(payload, dict) else payload  # rows: list[dict[str, Any]]
    if not isinstance(rows, list):
        raise ValueError("manifest samples must be a list")
    samples = [row for row in rows if row.get("split") in {"train", "val"}]  # samples: list[dict[str, Any]]; row: dict[str, Any]
    if not samples:
        raise ValueError("manifest has no train/val samples")
    tokens = [str(sample["source_token"]) for sample in samples]  # tokens: list[str]; sample: dict[str, Any]
    if len(set(tokens)) != len(samples):
        raise ValueError("manifest train/val source_token values are not unique")
    for sample in samples:  # sample: dict[str, Any]
        if len(sample["future_paths"]) != 4:
            raise ValueError(f"{sample['source_token']}: expected four future_paths")
        if len(sample.get("future_tokens", [])) != 4:
            raise ValueError(f"{sample['source_token']}: expected four future_tokens")
        if len(sample.get("dt", [])) != 4:
            raise ValueError(f"{sample['source_token']}: expected four dt values")
    return samples  # return: list[dict[str, Any]]


def _overlap(
    left: set[str],  # left: set[str]
    right: set[str],  # right: set[str]
) -> dict:
    values = sorted(left & right)  # values: list[str]
    return {"count": len(values), "examples": values[:20]}  # return: dict[str, int | list[str]]


def _split_overlaps(
    split_values: dict[str, set[str]],  # split_values: dict[str, set[str]]
) -> dict:
    pairs = {}  # pairs: dict[str, dict[str, Any]]
    total = 0  # total: int
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):  # left: str; right: str
        row = _overlap(split_values[left], split_values[right])  # row: dict[str, Any]
        pairs[f"{left}_{right}"] = row  # pairs[f'{left}_{right}']: dict[str, int | list[str]]
        total += row["count"]  # total: int
    return {"total": total, "pairs": pairs}  # return: dict[str, Any]


def _audit_target_cache(
    cache_root: Path,  # cache_root: Path
    key: str,  # key: str
    shape: tuple[int, ...],  # shape: tuple[int, ...]
    expected_tokens: set[str],  # expected_tokens: set[str]
    test_tokens: set[str],  # test_tokens: set[str]
    optional_valid_shapes: Optional[dict[str, tuple[int, ...]]] = None,  # optional_valid_shapes: dict[str, tuple[int, ...]] | None
) -> dict:
    cache_root = Path(cache_root)  # cache_root: Path
    optional_valid_shapes = optional_valid_shapes or {}  # optional_valid_shapes: dict[str, tuple[int, ...]]
    files = {path.stem: path for path in cache_root.glob("*.npz")}  # files: dict[str, Path]; path: Path
    actual_tokens = set(files)  # actual_tokens: set[str]
    missing = sorted(expected_tokens - actual_tokens)  # missing: list[str]
    unexpected = sorted(actual_tokens - expected_tokens)  # unexpected: list[str]
    test_leakage = sorted(actual_tokens & test_tokens)  # test_leakage: list[str]
    invalid: list[dict] = []  # invalid: list[dict[str, Any]]
    dtypes: Counter[str] = Counter()  # dtypes: Counter[str]
    valid_count = 0  # valid_count: int
    optional_valid = {
        valid_key: {
            "expected_shape": list(valid_shape),
            "present_count": 0,
            "valid_shape_finite": 0,
            "dtypes": {},
            "invalid_count": 0,
            "invalid_examples": [],
            "_dtypes": Counter(),
            "_invalid": [],
        }
        for valid_key, valid_shape in optional_valid_shapes.items()
    }  # optional_valid: dict[str, Any]; valid_key: str; valid_shape: tuple[int, ...]
    for token in sorted(expected_tokens & actual_tokens):  # token: str
        path = files[token]  # path: Path
        try:
            with np.load(path, allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
                array = data[key] if key in data else None  # array: np.ndarray[shape] | None
                present_valid = {
                    valid_key: data[valid_key]
                    for valid_key in optional_valid_shapes if valid_key in data
                }  # present_valid: dict[str, np.ndarray[?]]; valid_key: str
        except Exception as error:  # error: Exception
            invalid.append({"token": token, "error": str(error)})
            continue
        try:
            if array is None:
                raise ValueError(f"missing key {key}")
            dtypes[str(array.dtype)] += 1  # dtypes[str(array.dtype)]: int
            if array.shape != shape:
                raise ValueError(f"shape {array.shape}, expected {shape}")
            if (not np.issubdtype(array.dtype, np.number)
                    or not np.isfinite(array).all()):
                raise ValueError("non-numeric or non-finite values")
            valid_count += 1  # valid_count: int
        except Exception as error:  # error: Exception
            invalid.append({"token": token, "error": str(error)})
        for valid_key, valid_array in present_valid.items():  # valid_key: str; valid_array: np.ndarray[?]
            row = optional_valid[valid_key]  # row: dict[str, Any]
            row["present_count"] += 1  # row['present_count']: int
            row["_dtypes"][str(valid_array.dtype)] += 1  # row['_dtypes'][str(valid_array.dtype)]: int
            try:
                _target_valid_array(
                    valid_array, path, valid_key,
                    optional_valid_shapes[valid_key],
                )
                row["valid_shape_finite"] += 1  # row['valid_shape_finite']: int
            except Exception as error:  # error: Exception
                row["_invalid"].append({"token": token, "error": str(error)})
    for row in optional_valid.values():  # row: dict[str, Any]
        row["dtypes"] = dict(sorted(row.pop("_dtypes").items()))  # row['dtypes']: dict[str, int]
        invalid_valid = row.pop("_invalid")  # invalid_valid: list[dict[str, Any]]
        row["invalid_count"] = len(invalid_valid)  # row['invalid_count']: int
        row["invalid_examples"] = invalid_valid[:20]  # row['invalid_examples']: list[dict[str, Any]]

    test_key_leakage = {leak_key: [] for leak_key in (key, *optional_valid_shapes)}  # test_key_leakage: dict[str, list[str]]; leak_key: str
    for token in test_leakage:  # token: str
        try:
            with np.load(files[token], allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
                for leak_key in test_key_leakage:  # leak_key: str
                    if leak_key in data:
                        test_key_leakage[leak_key].append(token)
        except Exception:
            pass
    return {
        "cache": str(cache_root.resolve()),
        "key": key,
        "expected_shape": list(shape),
        "expected_samples": len(expected_tokens),
        "npz_files": len(files),
        "valid_shape_finite": valid_count,
        "dtypes": dict(sorted(dtypes.items())),
        "missing_count": len(missing), "missing_examples": missing[:20],
        "unexpected_count": len(unexpected), "unexpected_examples": unexpected[:20],
        "invalid_count": len(invalid), "invalid_examples": invalid[:20],
        "optional_valid": optional_valid,
        "test_target_count": len(test_leakage),
        "test_target_examples": test_leakage[:20],
        "test_key_leakage": {
            leak_key: {"count": len(tokens), "examples": tokens[:20]}
            for leak_key, tokens in test_key_leakage.items()
        },
    }  # return: dict[str, Any]; leak_key: str; tokens: list[str]


def _write_json(
    path: Path,  # path: Path
    payload: dict,  # payload: dict[str, Any]
) -> None:
    path = Path(path)  # path: Path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # temporary: Path
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    os.replace(temporary, path)


def audit_cache(
    cache_root: Path,  # cache_root: Path
    future_cache: Path,  # future_cache: Path
    motion_cache: Path,  # motion_cache: Path
    manifest: Path,  # manifest: Path
    output: Path,  # output: Path
) -> dict:

    cache_root = Path(cache_root)  # cache_root: Path
    index = json.loads((cache_root / "index.json").read_text(encoding="utf-8"))  # index: list[dict[str, Any]]
    if not isinstance(index, list):
        raise ValueError("cache index.json must contain a list")
    split_tokens = {split: set() for split in FORMAL_COUNTS}  # split_tokens: dict[str, set[str]]; split: str
    split_logs = {split: set() for split in FORMAL_COUNTS}  # split_logs: dict[str, set[str]]; split: str
    token_locations: dict[str, set[str]] = {}  # token_locations: dict[str, set[str]]
    duplicate_within_split: Counter[str] = Counter()  # duplicate_within_split: Counter[str]
    unknown_split_entries = 0  # unknown_split_entries: int
    missing_log_entries = 0  # missing_log_entries: int
    for entry in index:  # entry: dict[str, Any]
        split = entry.get("split", "train")  # split: str
        if split not in FORMAL_COUNTS:
            unknown_split_entries += 1  # unknown_split_entries: int
            continue
        token = str(entry["token"])  # token: str
        if token in split_tokens[split]:
            duplicate_within_split[split] += 1  # duplicate_within_split[split]: int
        split_tokens[split].add(token)
        token_locations.setdefault(token, set()).add(split)
        log_name = str(entry.get("log_name", ""))  # log_name: str
        if log_name:
            split_logs[split].add(log_name)
        else:
            missing_log_entries += 1  # missing_log_entries: int
    counts = {split: len(split_tokens[split]) for split in FORMAL_COUNTS}  # counts: dict[str, int]; split: str
    token_overlap = _split_overlaps(split_tokens)  # token_overlap: dict[str, Any]
    log_overlap = _split_overlaps(split_logs)  # log_overlap: dict[str, Any]
    all_tokens = set().union(*split_tokens.values())  # all_tokens: set[str]
    train_val_tokens = split_tokens["train"] | split_tokens["val"]  # train_val_tokens: set[str]

    manifest_samples = samples_from(manifest)  # manifest_samples: list[dict[str, Any]]
    manifest_counts = Counter(sample["split"] for sample in manifest_samples)  # manifest_counts: Counter[str]; sample: dict[str, Any]
    manifest_tokens = {str(sample["source_token"]) for sample in manifest_samples}  # manifest_tokens: set[str]; sample: dict[str, Any]
    manifest_difference = {
        "cache_not_manifest_count": len(train_val_tokens - manifest_tokens),
        "manifest_not_cache_count": len(manifest_tokens - train_val_tokens),
        "cache_not_manifest_examples": sorted(train_val_tokens - manifest_tokens)[:20],
        "manifest_not_cache_examples": sorted(manifest_tokens - train_val_tokens)[:20],
    }  # manifest_difference: dict[str, Any]
    targets = {
        "future": _audit_target_cache(
            future_cache, "future_targets", FUTURE_TARGET_SHAPE,
            train_val_tokens, split_tokens["test"], FUTURE_OPTIONAL_VALID_SHAPES,
        ),
        "motion": _audit_target_cache(
            motion_cache, "motion_target", MOTION_TARGET_SHAPE,
            train_val_tokens, split_tokens["test"], MOTION_OPTIONAL_VALID_SHAPES,
        ),
    }  # targets: dict[str, dict[str, Any]]
    errors: list[str] = []  # errors: list[str]
    if counts != FORMAL_COUNTS:
        errors.append(f"split counts {counts} != {FORMAL_COUNTS}")
    if len(all_tokens) != sum(FORMAL_COUNTS.values()):
        errors.append(f"unique token count {len(all_tokens)} != 14000")
    if token_overlap["total"] or any(duplicate_within_split.values()):
        errors.append("tokens are duplicated within or across splits")
    if log_overlap["total"]:
        errors.append("logs overlap across splits")
    if unknown_split_entries or missing_log_entries:
        errors.append("index has unknown-split entries or missing log_name values")
    if len(manifest_samples) != 12000 or manifest_counts != Counter({"train": 10000, "val": 2000}):
        errors.append("manifest train/val counts are not 10000/2000")
    if manifest_difference["cache_not_manifest_count"] or manifest_difference["manifest_not_cache_count"]:
        errors.append("cache and manifest train/val token sets differ")
    for name, row in targets.items():  # name: str; row: dict[str, Any]
        if (row["expected_samples"] != 12000 or row["npz_files"] != 12000
                or row["valid_shape_finite"] != 12000 or row["missing_count"]
                or row["unexpected_count"] or row["invalid_count"]):
            errors.append(f"{name} targets are not exactly 12000 valid expected files")
        for valid_key, valid_row in row["optional_valid"].items():  # valid_key: str; valid_row: dict[str, Any]
            if valid_row["invalid_count"]:
                errors.append(f"{name} cache contains invalid {valid_key} masks")
        if row["test_target_count"]:
            errors.append(f"{name} cache contains test targets")

    future_valid = targets["future"]["optional_valid"]  # future_valid: dict[str, Any]
    motion_valid = targets["motion"]["optional_valid"]  # motion_valid: dict[str, Any]
    report = {
        "status": "passed" if not errors else "failed",
        "counts": counts,
        "expected_counts": FORMAL_COUNTS,
        "index_entries": len(index),
        "unique_tokens": len(all_tokens),
        "duplicate_tokens_within_split": dict(duplicate_within_split),
        "cross_split_token_overlap": token_overlap,
        "log_counts": {split: len(split_logs[split]) for split in FORMAL_COUNTS},
        "cross_split_log_overlap": log_overlap,
        "unknown_split_entries": unknown_split_entries,
        "missing_log_entries": missing_log_entries,
        "manifest": str(Path(manifest).resolve()),
        "manifest_train_val_counts": dict(manifest_counts),
        "manifest_token_difference": manifest_difference,
        "future_samples": targets["future"]["valid_shape_finite"],
        "motion_samples": targets["motion"]["valid_shape_finite"],
        "future_target_valid_present": future_valid["future_target_valid"]["present_count"],
        "future_token_valid_present": future_valid["future_token_valid"]["present_count"],
        "motion_target_valid_present": motion_valid["motion_target_valid"]["present_count"],
        "test_future_targets": targets["future"]["test_target_count"],
        "test_motion_targets": targets["motion"]["test_target_count"],
        "test_future_target_valid": targets["future"]["test_key_leakage"]["future_target_valid"]["count"],
        "test_future_token_valid": targets["future"]["test_key_leakage"]["future_token_valid"]["count"],
        "test_motion_target_valid": targets["motion"]["test_key_leakage"]["motion_target_valid"]["count"],
        "targets": targets,
        "errors": errors,
    }  # report: dict[str, Any]; split: str
    _write_json(output, report)
    return report  # return: dict[str, Any]


def _atomic_savez(
    path: Path,  # path: Path
    **arrays: np.ndarray,  # arrays: dict[str, np.ndarray[?]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".npz", dir=path.parent
    )  # descriptor: int; temporary_name: str
    temporary = Path(temporary_name)  # temporary: Path
    try:
        with os.fdopen(descriptor, "wb") as handle:  # handle: IO[bytes]
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise



def _calibration_arrays(
    path: Path,  # path: Path
    expected_token: Optional[str] = None,  # expected_token: str | None
) -> tuple[dict, str, str]:
    path = Path(path)  # path: Path
    with np.load(path, allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
        arrays = {key: data[key] for key in CALIBRATION_SHAPES}  # arrays: dict[str, np.ndarray[?]]; key: str
        token = str(data["token"].item())  # token: str
        log_name = str(data["log_name"].item())  # log_name: str
        schema = int(data["schema_version"].item())  # schema: int
    if schema != 1:
        raise ValueError(f"{path}: unsupported calibration schema {schema}")
    if expected_token is not None and token != expected_token:
        raise ValueError(f"{path}: token {token} != {expected_token}")
    for key, shape in CALIBRATION_SHAPES.items():  # key: str; shape: tuple[int, ...]
        array = arrays[key]  # array: np.ndarray[shape]
        if array.shape != shape:
            raise ValueError(f"{path}: {key} shape {array.shape}, expected {shape}")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{path}: {key} must be numeric and finite")
    K = arrays["cam_K"].astype(np.float64)  # K: np.ndarray[7,3,3]
    transforms = arrays["cam_current2cam"].astype(np.float64)  # transforms: np.ndarray[7,4,4]
    sizes = arrays["cam_img_size_orig"]  # sizes: np.ndarray[7,2]
    offsets = arrays["cam_frame_offset"]  # offsets: np.ndarray[7]
    source_frames = arrays["cam_source_frame"]  # source_frames: np.ndarray[7]
    dt = arrays["cam_frame_dt"].astype(np.float64)  # dt: np.ndarray[7]
    if not np.array_equal(offsets, CALIBRATION_FRAME_OFFSET):
        raise ValueError(f"{path}: invalid camera frame order")
    if not (np.all(source_frames[:4] == source_frames[0])
            and np.array_equal(source_frames[4:], source_frames[0] + offsets[4:])):
        raise ValueError(f"{path}: source frame indices do not match temporal offsets")
    if not np.allclose(K[:, 2], np.array([0.0, 0.0, 1.0]), atol=1e-5):
        raise ValueError(f"{path}: invalid camera intrinsic bottom row")
    if np.any(K[:, 0, 0] <= 0) or np.any(K[:, 1, 1] <= 0) or np.any(sizes <= 0):
        raise ValueError(f"{path}: focal lengths and image sizes must be positive")
    if not np.allclose(transforms[:, 3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-5):
        raise ValueError(f"{path}: invalid homogeneous transform bottom row")
    rotations = transforms[:, :3, :3]  # rotations: np.ndarray[7,3,3]
    identity = np.eye(3, dtype=np.float64)[None]  # identity: np.ndarray[1,3,3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations, identity, atol=2e-4)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=2e-4)):  # rotations.transpose(0, 2, 1): np.ndarray[7,3,3]
        raise ValueError(f"{path}: camera rotations are not orthonormal")
    if not (np.all(dt[:4] == 0) and np.all(dt[4:] < 0) and np.all(np.diff(dt[4:]) > 0)):
        raise ValueError(f"{path}: invalid current/history camera timestamps")
    return arrays, token, log_name  # return: tuple[dict[str, np.ndarray[?]], str, str] (len=3)


def _calibration_tensors(
    path: Path,  # path: Path
    image_w: int,  # image_w: int
    image_h: int,  # image_h: int
    expected_token: Optional[str] = None,  # expected_token: str | None
) -> dict[str, torch.Tensor]:
    arrays, _, _ = _calibration_arrays(path, expected_token)  # arrays: dict[str, np.ndarray[?]]; _: str; _: str
    sizes = arrays["cam_img_size_orig"].astype(np.float32)  # sizes: np.ndarray[7,2]
    resized = arrays["cam_K"].astype(np.float32).copy()  # resized: np.ndarray[7,3,3]
    resized[:, 0, :] *= (float(image_w) / sizes[:, 0])[:, None]  # resized[:, 0, :]: np.ndarray[7,3]
    resized[:, 1, :] *= (float(image_h) / sizes[:, 1])[:, None]  # resized[:, 1, :]: np.ndarray[7,3]
    arrays["cam_K_resize"] = resized  # arrays['cam_K_resize']: np.ndarray[7,3,3]
    return {key: torch.from_numpy(value) for key, value in arrays.items()}  # return: dict[str, Tensor[?]]; key: str; value: np.ndarray[?]


def _valid_calibration(
    path: Path,  # path: Path
    token: str,  # token: str
) -> bool:
    try:
        _calibration_arrays(path, token)
        return True  # return: bool
    except (OSError, KeyError, TypeError, ValueError):
        return False  # return: bool


def _frame_calibration(
    current: dict,  # current: dict[str, Any]
    frame: dict,  # frame: dict[str, Any]
    cam_name: str,  # cam_name: str
    image_size: np.ndarray,  # image_size: np.ndarray[2]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = frame["cams"][cam_name]  # camera: dict[str, Any]
    lidar_from_camera = np.eye(4, dtype=np.float64)  # lidar_from_camera: np.ndarray[4,4]
    lidar_from_camera[:3, :3] = camera["sensor2lidar_rotation"]  # lidar_from_camera[:3, :3]: np.ndarray[3,3]
    lidar_from_camera[:3, 3] = camera["sensor2lidar_translation"]  # lidar_from_camera[:3, 3]: np.ndarray[3]
    ego2cam = np.linalg.inv(np.asarray(frame["lidar2ego"], dtype=np.float64) @ lidar_from_camera)  # ego2cam: np.ndarray[4,4]
    current2cam = (ego2cam @ np.linalg.inv(np.asarray(frame["ego2global"], dtype=np.float64))
                   @ np.asarray(current["ego2global"], dtype=np.float64))  # current2cam: np.ndarray[4,4]
    return (np.asarray(camera["cam_intrinsic"], dtype=np.float64), current2cam,
            np.asarray(camera["distortion"], dtype=np.float64))  # return: tuple[np.ndarray[3,3], np.ndarray[4,4], np.ndarray[5]] (len=3)


def _label_image_sizes(
    label: np.lib.npyio.NpzFile,  # label: np.lib.npyio.NpzFile
) -> np.ndarray:
    sizes = label["img_size_orig"].astype(np.int64)  # sizes: np.ndarray[2] | np.ndarray[4,2]
    if sizes.shape == (2,):
        sizes = np.repeat(sizes[None, :], 4, axis=0)  # sizes: np.ndarray[4,2]
    if sizes.shape != (4, 2) or np.any(sizes <= 0):
        raise ValueError(f"invalid cached original image sizes: {sizes.shape}")
    return sizes  # return: np.ndarray[4,2]


def _build_calibration(
    entry: dict,  # entry: dict[str, Any]
    raw: list,  # raw: list[dict[str, Any]]
    cache_root: Path,  # cache_root: Path
    sensor_root: Path,  # sensor_root: Path
    check_history_images: bool,  # check_history_images: bool
) -> dict:
    token, log_name = str(entry["token"]), str(entry["log_name"])  # token: str; log_name: str
    anchor = int(entry["anchor"])  # anchor: int
    if anchor < 3 or anchor >= len(raw):
        raise ValueError(f"{token}: invalid raw anchor {anchor}")
    current = raw[anchor]  # current: dict[str, Any]
    if str(current["token"]) != token:
        raise ValueError(f"{token}: raw anchor token mismatch")
    history = [raw[anchor - offset] for offset in (3, 2, 1)]  # history: list[dict[str, Any]] (len=3); offset: int
    for newer, older in zip((anchor, anchor - 1, anchor - 2),
                            (anchor - 1, anchor - 2, anchor - 3)):  # newer: int; older: int
        if str(raw[newer].get("sample_prev", "")) != str(raw[older]["token"]):
            raise ValueError(f"{token}: broken raw history chain")
    with np.load(cache_root / "labels" / f"{token}.npz", allow_pickle=False) as label:  # label: np.lib.npyio.NpzFile
        cached_K = label["cam_K"].astype(np.float64)  # cached_K: np.ndarray[4,3,3]
        cached_ego2cam = label["cam_ego2cam"].astype(np.float64)  # cached_ego2cam: np.ndarray[4,4,4]
        cached_sizes = _label_image_sizes(label)  # cached_sizes: np.ndarray[4,2]
        cached_dt = label["frame_dt"].astype(np.float64)  # cached_dt: np.ndarray[4]
    if check_history_images:
        for frame in history:  # frame: dict[str, Any]
            relative = frame["cams"]["CAM_F0"]["data_path"]  # relative: str
            with Image.open(sensor_root / relative) as image:  # image: PIL.Image.Image
                if tuple(image.size) != tuple(int(x) for x in cached_sizes[0]):  # x: np.int64
                    raise ValueError(f"{token}: raw historical image size mismatch")
    views = [(current, name, cached_sizes[i]) for i, name in enumerate(CAMS_CURRENT)]  # views: list[tuple[dict[str, Any], str, np.ndarray[2]]] (len=4); i: int; name: str
    views += [(frame, "CAM_F0", cached_sizes[0]) for frame in history]  # views: list[tuple[dict[str, Any], str, np.ndarray[2]]] (len=7); frame: dict[str, Any]
    arrays = {
        "cam_K": np.zeros((7, 3, 3), dtype=np.float32),
        "cam_current2cam": np.zeros((7, 4, 4), dtype=np.float32),
        "cam_distortion": np.zeros((7, 5), dtype=np.float32),
        "cam_img_size_orig": np.zeros((7, 2), dtype=np.int64),
        "cam_frame_dt": np.zeros(7, dtype=np.float32),
        "cam_frame_offset": CALIBRATION_FRAME_OFFSET.copy(),
        "cam_source_frame": np.zeros(7, dtype=np.int64),
    }  # arrays: dict[str, np.ndarray[?]]
    K64 = np.zeros((7, 3, 3), dtype=np.float64)  # K64: np.ndarray[7,3,3]
    T64 = np.zeros((7, 4, 4), dtype=np.float64)  # T64: np.ndarray[7,4,4]
    for i, (frame, cam_name, size) in enumerate(views):  # i: int; frame: dict[str, Any]; cam_name: str; size: np.ndarray[2]
        K, transform, distortion = _frame_calibration(current, frame, cam_name, size)  # K: np.ndarray[3,3]; transform: np.ndarray[4,4]; distortion: np.ndarray[5]
        K64[i], T64[i] = K, transform  # K64[i]: np.ndarray[3,3]; T64[i]: np.ndarray[4,4]
        arrays["cam_distortion"][i] = distortion.astype(np.float32)  # arrays['cam_distortion'][i]: np.ndarray[5]
        arrays["cam_img_size_orig"][i] = size  # arrays['cam_img_size_orig'][i]: np.ndarray[2]
        arrays["cam_source_frame"][i] = int(frame["frame_idx"])  # arrays['cam_source_frame'][i]: np.int64
        arrays["cam_frame_dt"][i] = ((frame["timestamp"] - current["timestamp"]) / 1e6
                                      if i >= 4 else 0.0)  # arrays['cam_frame_dt'][i]: np.float32
    arrays["cam_K"], arrays["cam_current2cam"] = K64.astype(np.float32), T64.astype(np.float32)  # arrays['cam_K']: np.ndarray[7,3,3]; arrays['cam_current2cam']: np.ndarray[7,4,4]
    if not np.allclose(K64[:4], cached_K, atol=1e-4, rtol=0):
        raise ValueError(f"{token}: current camera K differs from cached labels")
    if not np.allclose(T64[:4], cached_ego2cam, atol=1e-4, rtol=0):
        raise ValueError(f"{token}: current camera extrinsic differs from cached labels")
    if abs(arrays["cam_frame_dt"][4:] - cached_dt[:3]).max() > 2e-4:
        raise ValueError(f"{token}: history timestamps differ from cached frame_dt")
    return {
        **arrays, "schema_version": np.int64(1), "token": np.str_(token),
        "log_name": np.str_(log_name),
    }  # return: dict[str, Any]


def audit_calibration(
    cache_root: Path,  # cache_root: Path
    calibration_root: Path,  # calibration_root: Path
    output: Optional[Path] = None,  # output: Path | None
    entries: Optional[list] = None,  # entries: list[dict[str, Any]] | None
    max_samples: Optional[int] = None,  # max_samples: int | None
) -> dict:
    cache_root, calibration_root = Path(cache_root), Path(calibration_root)  # cache_root: Path; calibration_root: Path
    if entries is None:
        entries = json.loads((cache_root / "index.json").read_text(encoding="utf-8"))  # entries: list[dict[str, Any]]
    if max_samples is not None:
        entries = entries[:max_samples]  # entries: list[dict[str, Any]]
    expected_tokens = {str(entry["token"]) for entry in entries}  # expected_tokens: set[str]; entry: dict[str, Any]
    expected_counts = Counter(str(entry.get("split", "train")) for entry in entries)  # expected_counts: Counter[str]; entry: dict[str, Any]
    files = sorted(calibration_root.glob("*.npz"))  # files: list[Path]
    file_tokens = {path.stem for path in files}  # file_tokens: set[str]; path: Path
    unexpected = sorted(file_tokens - expected_tokens)  # unexpected: list[str]
    valid_counts: Counter[str] = Counter()  # valid_counts: Counter[str]
    missing, invalid = [], []  # missing: list[str]; invalid: list[dict[str, Any]]
    max_K_error = max_T_error = max_dt_error = 0.0  # max_K_error: float; max_T_error: float; max_dt_error: float
    for entry in entries:  # entry: dict[str, Any]
        token = str(entry["token"])  # token: str
        path = calibration_root / f"{token}.npz"  # path: Path
        if not path.is_file():
            missing.append(token)
            continue
        try:
            arrays, stored_token, stored_log = _calibration_arrays(path, token)  # arrays: dict[str, np.ndarray[?]]; stored_token: str; stored_log: str
            if stored_log != str(entry["log_name"]):
                raise ValueError("log_name mismatch")
            with np.load(cache_root / "labels" / f"{token}.npz", allow_pickle=False) as label:  # label: np.lib.npyio.NpzFile
                K_error = float(abs(arrays["cam_K"][:4] - label["cam_K"]).max())  # K_error: float
                T_error = float(abs(arrays["cam_current2cam"][:4] - label["cam_ego2cam"]).max())  # T_error: float
                dt_error = float(abs(arrays["cam_frame_dt"][4:] - label["frame_dt"][:3]).max())  # dt_error: float
                if not np.array_equal(arrays["cam_img_size_orig"][:4], _label_image_sizes(label)):
                    raise ValueError("current original image sizes differ")
            if K_error > 1e-4 or T_error > 1e-4 or dt_error > 2e-4:
                raise ValueError("current calibration or timestamps exceed tolerance")
            max_K_error, max_T_error = max(max_K_error, K_error), max(max_T_error, T_error)  # max_K_error: float; max_T_error: float
            max_dt_error = max(max_dt_error, dt_error)  # max_dt_error: float
            valid_counts[str(entry.get("split", "train"))] += 1  # valid_counts[str(entry.get('split', 'train'))]: int
        except (OSError, KeyError, TypeError, ValueError) as error:  # error: OSError | KeyError | TypeError | ValueError
            invalid.append({"token": token, "error": str(error)})
    errors = []  # errors: list[str]
    if valid_counts != expected_counts:
        errors.append(f"valid split counts {dict(valid_counts)} != {dict(expected_counts)}")
    if missing or unexpected or invalid:
        errors.append("missing, unexpected or invalid calibration files")
    report = {
        "status": "passed" if not errors else "failed",
        "schema_version": 1, "expected_samples": len(entries),
        "npz_files": len(files), "expected_counts": dict(expected_counts),
        "valid_counts": dict(valid_counts), "missing_count": len(missing),
        "unexpected_count": len(unexpected), "invalid_count": len(invalid),
        "missing_examples": missing[:20], "unexpected_examples": unexpected[:20],
        "invalid_examples": invalid[:20], "max_current_K_error": max_K_error,
        "max_current_transform_error": max_T_error, "max_history_dt_error_seconds": max_dt_error,
        "view_order": CALIBRATION_VIEW_NAMES,
        "transform": "point_camera = cam_current2cam @ [point_current_ego,1]",
        "projection": "Brown radial/tangential distortion, then resized K; images are not undistorted",
        "test_sensor_metadata_allowed": True, "errors": errors,
    }  # report: dict[str, Any]
    if output is not None:
        _write_json(output, report)
    return report  # return: dict[str, Any]


def prepare_calibration(
    cache_root: Path,  # cache_root: Path
    manifest: Path,  # manifest: Path
    raw_logs: Path,  # raw_logs: Path
    sensor_root: Path,  # sensor_root: Path
    output_dir: Path,  # output_dir: Path
    log_every: int = 50,  # log_every: int
    max_samples: Optional[int] = None,  # max_samples: int | None
) -> dict:
    cache_root, output_dir = Path(cache_root), Path(output_dir)  # cache_root: Path; output_dir: Path
    entries = json.loads((cache_root / "index.json").read_text(encoding="utf-8"))  # entries: list[dict[str, Any]]
    if max_samples is not None:
        entries = entries[:max_samples]  # entries: list[dict[str, Any]]
    grouped: dict[str, list] = {}  # grouped: dict[str, list[dict[str, Any]]]
    for entry in entries:  # entry: dict[str, Any]
        grouped.setdefault(str(entry["log_name"]), []).append(entry)
    output_dir.mkdir(parents=True, exist_ok=True)
    initially_valid = sum(_valid_calibration(output_dir / f"{e['token']}.npz", str(e["token"]))
                          for e in entries)  # initially_valid: int; e: dict[str, Any]
    generated = processed_logs = 0  # generated: int; processed_logs: int
    for log_name, rows in grouped.items():  # log_name: str; rows: list[dict[str, Any]]
        pending = [entry for entry in rows
                   if not _valid_calibration(output_dir / f"{entry['token']}.npz", str(entry["token"]))]  # pending: list[dict[str, Any]]; entry: dict[str, Any]
        if not pending:
            continue
        raw_path = Path(raw_logs) / f"{log_name}.pkl"  # raw_path: Path
        with raw_path.open("rb") as handle:  # handle: IO[bytes]
            raw = pickle.load(handle)  # raw: list[dict[str, Any]]
        for i, entry in enumerate(pending):  # i: int; entry: dict[str, Any]
            arrays = _build_calibration(entry, raw, cache_root, Path(sensor_root),
                                        check_history_images=i == 0)  # arrays: dict[str, np.ndarray[?]]
            _atomic_savez(output_dir / f"{entry['token']}.npz", **arrays)
            generated += 1  # generated: int
        processed_logs += 1  # processed_logs: int
        if processed_logs % log_every == 0:
            print(f"calibration logs={processed_logs} generated={generated} "
                  f"already_valid={initially_valid}", flush=True)
    report = audit_calibration(cache_root, output_dir, output_dir / "audit.json", entries=entries)  # report: dict[str, Any]
    meta = {
        "schema_version": 1, "samples": len(entries), "raw_log_count": len(grouped),
        "generated": generated, "already_valid": initially_valid,
        "manifest": str(Path(manifest).resolve()), "manifest_sha256": sha256(manifest),
        "raw_logs": str(Path(raw_logs).resolve()), "sensor_root": str(Path(sensor_root).resolve()),
        "view_order": CALIBRATION_VIEW_NAMES,
        "transform": "current ego -> current/historical camera, ego motion compensated",
        "distortion": [k for k in ("k1", "k2", "p1", "p2", "k3")],
        "image_policy": "original images retained; apply distortion and resized K during projection",
        "test_policy": "calibration is sensor metadata, allowed for test; no future labels added",
        "audit_status": report["status"],
    }  # meta: dict[str, Any]; k: str
    _write_json(output_dir / "calibration_meta.json", meta)
    print(json.dumps({"generated": generated, "already_valid": initially_valid,
                      "audit": report["status"]}, ensure_ascii=False), flush=True)
    if report["status"] != "passed":
        raise RuntimeError(f"calibration audit failed; see {output_dir / 'audit.json'}")
    return report  # return: dict[str, Any]


def project_current_ego_to_camera(
    points_ego: np.ndarray,  # points_ego: np.ndarray[N,3]
    K: np.ndarray,  # K: np.ndarray[3,3]
    current2cam: np.ndarray,  # current2cam: np.ndarray[4,4]
    distortion: np.ndarray,  # distortion: np.ndarray[5]
    image_size_orig: np.ndarray,  # image_size_orig: np.ndarray[2]
    image_size: tuple[int, int] = (640, 384),  # image_size: tuple[int, int] (len=2)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_ego, dtype=np.float64).reshape(-1, 3)  # points: np.ndarray[N,3]
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)  # homogeneous: np.ndarray[N,4]
    camera = (np.asarray(current2cam, dtype=np.float64) @ homogeneous.T).T  # camera: np.ndarray[N,4]
    depth = camera[:, 2]  # depth: np.ndarray[N]
    normalized = np.full((len(points), 2), np.nan, dtype=np.float64)  # normalized: np.ndarray[N,2]
    np.divide(camera[:, :2], depth[:, None], out=normalized, where=abs(depth)[:, None] > 1e-8)  # depth[:, None]: np.ndarray[N,1]
    x, y = normalized[:, 0], normalized[:, 1]  # x: np.ndarray[N]; y: np.ndarray[N]
    k1, k2, p1, p2, k3 = np.asarray(distortion, dtype=np.float64)  # k1: np.float64; k2: np.float64; p1: np.float64; p2: np.float64; k3: np.float64
    radius2 = x * x + y * y  # radius2: np.ndarray[N]
    radial = 1 + k1 * radius2 + k2 * radius2**2 + k3 * radius2**3  # radial: np.ndarray[N]
    xd = x * radial + 2 * p1 * x * y + p2 * (radius2 + 2 * x * x)  # xd: np.ndarray[N]
    yd = y * radial + p1 * (radius2 + 2 * y * y) + 2 * p2 * x * y  # yd: np.ndarray[N]
    uv = np.stack([K[0, 0] * xd + K[0, 1] * yd + K[0, 2],
                   K[1, 1] * yd + K[1, 2]], axis=1)  # uv: np.ndarray[N,2]
    original_w, original_h = np.asarray(image_size_orig, dtype=np.float64)  # original_w: np.float64; original_h: np.float64
    uv *= np.array([image_size[0] / original_w, image_size[1] / original_h])  # uv: np.ndarray[N,2]
    valid = ((depth > 1e-3) & np.isfinite(uv).all(axis=1)
             & (uv[:, 0] >= 0) & (uv[:, 0] < image_size[0])
             & (uv[:, 1] >= 0) & (uv[:, 1] < image_size[1]))  # valid: np.ndarray[N]
    return uv, depth, valid  # return: tuple[np.ndarray[N,2], np.ndarray[N], np.ndarray[N]] (len=3)


def _local_raft(
    weights_path: Path,  # weights_path: Path
    device: torch.device,  # device: torch.device
):

    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights_path = Path(weights_path)  # weights_path: Path
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)
    weight_spec = Raft_Large_Weights.C_T_SKHT_V2  # weight_spec: Raft_Large_Weights
    transforms = weight_spec.transforms()  # transforms: Callable
    model = raft_large(weights=None, progress=False)  # model: torch.nn.Module
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)  # state: dict[str, Tensor[?]]
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")  # state: dict[str, Tensor[?]]
    if not isinstance(state, dict):
        raise ValueError(f"RAFT weights must be a state_dict: {weights_path}")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), transforms, weight_spec  # return: tuple[torch.nn.Module, Callable, Raft_Large_Weights] (len=3)


@torch.inference_mode()
def precompute_motion(
    args: argparse.Namespace,  # args: argparse.Namespace
) -> dict:

    samples = samples_from(args.manifest)  # samples: list[dict[str, Any]]
    output_dir = Path(args.output_dir)  # output_dir: Path
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)  # device: torch.device
    pending = [sample for sample in samples if not valid_file(
        output_dir / f"{sample['source_token']}.npz",
        "motion_target", MOTION_TARGET_SHAPE,
    )]  # pending: list[dict[str, Any]]; sample: dict[str, Any]
    initially_valid = len(samples) - len(pending)  # initially_valid: int
    completed = 0  # completed: int
    absolute_sum = 0.0  # absolute_sum: float
    absolute_count = 0  # absolute_count: int
    model = transforms = weight_spec = None  # model: torch.nn.Module | None; transforms: Callable | None; weight_spec: Raft_Large_Weights | None
    if pending:
        model, transforms, weight_spec = _local_raft(args.weights, device)  # model: torch.nn.Module; transforms: Callable; weight_spec: Raft_Large_Weights
    else:
        from torchvision.models.optical_flow import Raft_Large_Weights
        weight_spec = Raft_Large_Weights.C_T_SKHT_V2  # weight_spec: Raft_Large_Weights

    for index, sample in enumerate(samples, 1):  # index: int; sample: dict[str, Any]
        output = output_dir / f"{sample['source_token']}.npz"  # output: Path
        if valid_file(output, "motion_target", MOTION_TARGET_SHAPE):
            continue
        paths = [Path(sample["source_path"]),
                 *map(Path, sample["future_paths"])]  # paths: list[Path] (len=5)
        images = [load_rgb(path, args.flow_width, args.flow_height) for path in paths]  # images: list[Tensor[3,flow_height,flow_width]] (len=5); path: Path
        flows = []  # flows: list[Tensor[P,2,flow_height,flow_width]]
        for start in range(0, 4, args.pair_batch_size):  # start: int
            end = min(start + args.pair_batch_size, 4)  # end: int
            first = torch.stack([images[0]] * (end - start)).to(device)  # first: Tensor[P,3,flow_height,flow_width]
            second = torch.stack(images[1 + start:1 + end]).to(device)  # second: Tensor[P,3,flow_height,flow_width]
            first, second = transforms(first, second)  # first: Tensor[P,3,flow_height,flow_width]; second: Tensor[P,3,flow_height,flow_width]
            flows.append(model(first, second)[-1].float())
        flow = torch.cat(flows)  # flow: Tensor[4,2,flow_height,flow_width]
        delta = flow - flow[:1]  # delta: Tensor[4,2,flow_height,flow_width]
        delta[:, 0] /= float(args.flow_width)  # delta[:, 0]: Tensor[4,flow_height,flow_width]
        delta[:, 1] /= float(args.flow_height)  # delta[:, 1]: Tensor[4,flow_height,flow_width]
        target = F.adaptive_avg_pool2d(delta, (4, 8)).cpu().numpy().astype(np.float16)  # target: np.ndarray[4,2,4,8]
        if target.shape != MOTION_TARGET_SHAPE or not np.isfinite(target).all():
            raise ValueError(f"{sample['source_token']}: invalid motion target")
        if np.count_nonzero(target[0]) != 0:
            raise ValueError(f"{sample['source_token']}: first flow delta is not zero")
        _atomic_savez(
            output, motion_target=target,
            future_tokens=np.asarray(sample["future_tokens"], dtype=str),
            dt=np.asarray(sample["dt"], dtype=np.float32),
        )
        absolute_sum += float(np.abs(target).sum())  # absolute_sum: float
        absolute_count += target.size  # absolute_count: int
        completed += 1  # completed: int
        if completed % args.log_every == 0 or index == len(samples):
            print(f"motion targets {index}/{len(samples)} "
                  f"mean_abs={absolute_sum / max(absolute_count, 1):.6f}", flush=True)

    for sample in samples:  # sample: dict[str, Any]
        output = output_dir / f"{sample['source_token']}.npz"  # output: Path
        if not valid_file(output, "motion_target", MOTION_TARGET_SHAPE):
            raise RuntimeError(f"invalid/missing motion target: {output}")
    all_means = []  # all_means: list[float]
    for sample in samples:  # sample: dict[str, Any]
        with np.load(output_dir / f"{sample['source_token']}.npz",
                     allow_pickle=False) as data:  # data: np.lib.npyio.NpzFile
            all_means.append(float(np.abs(data["motion_target"]).astype(np.float32).mean()))

    import torchvision
    meta = {
        "samples": len(samples),
        "splits": dict(Counter(sample["split"] for sample in samples)),
        "raft": "torchvision raft_large",
        "torchvision_version": torchvision.__version__,
        "weights": weight_spec.name,
        "weights_url": weight_spec.url,
        "weights_path": str(Path(args.weights).resolve()),
        "weights_sha256": sha256(Path(args.weights)),
        "weights_loading": "raft_large(weights=None); strict local state_dict",
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": sha256(Path(args.manifest)),
        "flow_size": [args.flow_height, args.flow_width],
        "pairs": "current CAM_F0 -> each verified future CAM_F0",
        "target": "adaptive_avg_pool2d((flow_k-flow_1)/[W,H], [4,8])",
        "target_shape": list(MOTION_TARGET_SHAPE),
        "dtype": "float16",
        "first_delta_exactly_zero": True,
        "test_targets": False,
        "completed_this_run": completed,
        "resumed_valid": initially_valid,
        "mean_abs_all_samples": float(np.mean(all_means)),
    }  # meta: dict[str, Any]; sample: dict[str, Any]
    _write_json(output_dir / "motion_target_meta.json", meta)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return meta  # return: dict[str, Any]


def parse_args(
    argv: Optional[Sequence[str]] = None,  # argv: Sequence[str] | None
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='A3 data processing, cache auditing and offline RAFT motion-target CLI.\n\nTrain/val samples may read frozen DINO future targets and RAFT motion targets.\nTest samples never read either target cache (future_boxes/future_valid remain\ncurrent-cache evaluation labels, not model inputs or frozen future targets).\n\nCLI:\n  python data.py audit\n  python data.py precompute-motion\n  python data.py prepare-calibration\n  python data.py audit-calibration\n\nCalibration is independent sensor metadata for all splits, never a future target.\nThe motion command uses only local RAFT weights and manifest train+val rows.\nIt intentionally contains no DINO future-target precompute command.')  # parser: argparse.ArgumentParser
    subparsers = parser.add_subparsers(dest="command", required=True)  # subparsers: argparse._SubParsersAction

    audit = subparsers.add_parser("audit", help="verify the formal cache and target protocol")  # audit: argparse.ArgumentParser
    audit.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    audit.add_argument("--future-cache", type=Path, default=DEFAULT_FUTURE)
    audit.add_argument("--motion-cache", type=Path, default=DEFAULT_MOTION)
    audit.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    audit.add_argument("--output", type=Path, default=DEFAULT_AUDIT_OUTPUT)

    motion = subparsers.add_parser(
        "precompute-motion", help="compute only train+val RAFT motion targets"
    )  # motion: argparse.ArgumentParser
    motion.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    motion.add_argument("--output-dir", type=Path, default=DEFAULT_MOTION)
    motion.add_argument("--weights", type=Path, default=DEFAULT_RAFT_WEIGHTS)
    motion.add_argument("--device", default="cuda")
    motion.add_argument("--pair-batch-size", type=int, default=2)
    motion.add_argument("--flow-width", type=int, default=320)
    motion.add_argument("--flow-height", type=int, default=192)
    motion.add_argument("--log-every", type=int, default=50)

    calibration = subparsers.add_parser(
        "prepare-calibration", help="build current+history camera geometry for every token"
    )  # calibration: argparse.ArgumentParser
    calibration.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    calibration.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    calibration.add_argument("--raw-logs", type=Path)
    calibration.add_argument("--sensor-root", type=Path)
    calibration.add_argument("--output-dir", type=Path, default=DEFAULT_CALIBRATION)
    calibration.add_argument("--log-every", type=int, default=50)
    calibration.add_argument("--max-samples", type=int)

    calibration_audit = subparsers.add_parser(
        "audit-calibration", help="audit all calibration files against current labels"
    )  # calibration_audit: argparse.ArgumentParser
    calibration_audit.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    calibration_audit.add_argument("--calibration-root", type=Path, default=DEFAULT_CALIBRATION)
    calibration_audit.add_argument("--output", type=Path, default=DEFAULT_CALIBRATION / "audit.json")
    calibration_audit.add_argument("--max-samples", type=int)

    args = parser.parse_args(argv)  # args: argparse.Namespace
    if args.command == "precompute-motion":
        for name in ("pair_batch_size", "flow_width", "flow_height", "log_every"):  # name: str
            if getattr(args, name) <= 0:
                parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.command in {"prepare-calibration", "audit-calibration"}:
        if getattr(args, "log_every", 1) <= 0:
            parser.error("--log-every must be positive")
        if getattr(args, "max_samples", None) is not None and args.max_samples <= 0:
            parser.error("--max-samples must be positive")
    return args  # return: argparse.Namespace


def main(
    argv: Optional[Sequence[str]] = None,  # argv: Sequence[str] | None
) -> None:
    args = parse_args(argv)  # args: argparse.Namespace
    if args.command == "audit":
        report = audit_cache(args.cache_root, args.future_cache,
                             args.motion_cache, args.manifest, args.output)  # report: dict[str, Any]
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if report["status"] != "passed":
            raise RuntimeError(f"cache audit failed; JSON written to {args.output}")
    elif args.command == "precompute-motion":
        precompute_motion(args)
    elif args.command == "prepare-calibration":
        source = json.loads(args.manifest.read_text(encoding="utf-8"))["source"]  # source: dict[str, Any]
        prepare_calibration(
            args.cache_root, args.manifest,
            args.raw_logs or Path(source["raw_logs"]),
            args.sensor_root or Path(source["sensor_blobs"]),
            args.output_dir, log_every=args.log_every, max_samples=args.max_samples,
        )
    elif args.command == "audit-calibration":
        report = audit_calibration(args.cache_root, args.calibration_root,
                                   args.output, max_samples=args.max_samples)  # report: dict[str, Any]
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if report["status"] != "passed":
            raise RuntimeError(f"calibration audit failed; JSON written to {args.output}")
    else:
        raise ValueError(f"unknown command {args.command}")


__all__ = [
    "ROOT", "DEFAULT_CACHE", "DEFAULT_FUTURE", "DEFAULT_MOTION",
    "DEFAULT_MANIFEST", "DEFAULT_TOKEN_FILTER", "DEFAULT_RAFT_WEIGHTS",
    "DEFAULT_CALIBRATION", "CALIBRATION_SHAPES", "CALIBRATION_FRAME_OFFSET",
    "CALIBRATION_VIEW_NAMES", "prepare_calibration", "audit_calibration",
    "project_current_ego_to_camera",
    "FORMAL_COUNTS", "FUTURE_TARGET_SHAPE", "MOTION_TARGET_SHAPE",
    "FUTURE_TARGET_VALID_SHAPE", "MOTION_TARGET_VALID_SHAPE",
    "FUTURE_TOKEN_VALID_SHAPE", "NUM_HISTORY", "NUM_FUTURE", "CAMS_CURRENT", "Config",
    "DriveDataset", "A3JointDataset", "make_loader", "assert_formal_counts",
    "seed_everything", "seed_worker", "move_batch", "sha256", "load_rgb",
    "valid_file", "samples_from", "audit_cache", "precompute_motion", "resolve_device",
    "parse_args", "main",
]  # __all__: list[str] (len=40)


if __name__ == "__main__":
    main()
