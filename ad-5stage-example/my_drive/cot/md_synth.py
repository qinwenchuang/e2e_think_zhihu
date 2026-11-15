"""生成可复现的 CoT 场景数据（规则教师标签，用于 MiniMind SFT）。"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .md_chain import allowed_intents, teacher_intent
from .md_dataset import export_sft
from .md_schema import NAV_COMMANDS, normalize_scene

SIDES = ("left", "right")
CATEGORIES = (
    "follow_route",
    "keep_lane",
    "slow_down",
    "stop",
    "reroute",
    "prepare_left_lane_change",
    "prepare_right_lane_change",
)

# 6,000 条的默认配比；prepare 两类合计 23%，避免 keep_lane 退化。
DEFAULT_COUNTS = {
    "follow_route": 2400,
    "keep_lane": 900,
    "slow_down": 600,
    "stop": 360,
    "reroute": 360,
    "prepare_left_lane_change": 690,
    "prepare_right_lane_change": 690,
}


def _base_scene(rng: random.Random, token: str, command: str, speed: float) -> Dict[str, object]:
    return {
        "token": token,
        "navigation_command": command,
        "ego_speed_mps": round(speed, 2),
        "lead_vehicle_distance_m": None,
        "lead_vehicle_speed_mps": None,
        "route_lane_change_needed": False,
        "overtake_benefit": False,
        "following_too_close": False,
        "route_missed": False,
        "emergency_stop_required": False,
        "left_lane_exists": None,
        "right_lane_exists": None,
        "left_lane_change_legal": None,
        "right_lane_change_legal": None,
        "left_gap_safe": None,
        "right_gap_safe": None,
        "left_rear_ttc_s": None,
        "right_rear_ttc_s": None,
        "planner_final_x_m": round(rng.uniform(8.0, 28.0), 2),
        "planner_final_y_m": round(rng.uniform(-2.0, 2.0), 2),
        "planner_max_abs_y_m": round(rng.uniform(0.0, 2.5), 2),
        "planner_geo_oob_max": round(rng.uniform(0.0, 0.3), 3),
    }


def _lane_values(rng: random.Random, scene: Dict[str, object], side: str, safe: bool) -> None:
    scene[f"{side}_lane_exists"] = True
    scene[f"{side}_lane_change_legal"] = True if safe else rng.choice([False, None])
    scene[f"{side}_gap_safe"] = True if safe else rng.choice([False, None])
    ttc = rng.uniform(2.0, 8.0) if safe else rng.uniform(0.5, 2.0)
    scene[f"{side}_rear_ttc_s"] = round(ttc, 2)


def _lead_values(rng: random.Random, scene: Dict[str, object], close: bool) -> None:
    distance = rng.uniform(3.0, 8.0) if close else rng.uniform(12.0, 40.0)
    scene["lead_vehicle_distance_m"] = round(distance, 1)
    scene["lead_vehicle_speed_mps"] = round(max(0.0, float(scene["ego_speed_mps"]) - rng.uniform(1.0, 5.0)), 1)


def sample_scene(rng: random.Random, category: str, index: int) -> Dict[str, object]:
    """按目标类别构造一个场景，并断言规则教师确实得到该类别。"""
    token = f"cot_synth_{index:06d}"
    command = rng.choice(NAV_COMMANDS)
    speed = rng.uniform(0.0, 18.0)
    scene = _base_scene(rng, token, command, speed)

    if category == "follow_route":
        scene["navigation_command"] = rng.choice(("left", "straight", "right"))
        scene["route_lane_change_needed"] = False
        scene["overtake_benefit"] = False
        for side in SIDES:
            scene[f"{side}_lane_exists"] = rng.choice([True, False, None])
            scene[f"{side}_lane_change_legal"] = rng.choice([True, False, None])
            scene[f"{side}_gap_safe"] = rng.choice([True, False, None])

    elif category == "keep_lane":
        mode = rng.random()
        if mode < 0.35:
            scene["navigation_command"] = "unknown"
            scene["route_lane_change_needed"] = rng.choice([False, True])
        else:
            scene["navigation_command"] = rng.choice(("left", "right"))
            scene["route_lane_change_needed"] = True
            side = scene["navigation_command"]
            _lane_values(rng, scene, side, safe=False)

    elif category == "slow_down":
        scene["following_too_close"] = True
        _lead_values(rng, scene, close=True)
        scene["route_lane_change_needed"] = False

    elif category == "stop":
        scene["emergency_stop_required"] = True
        scene["ego_speed_mps"] = round(rng.uniform(0.0, 5.0), 2)
        scene["route_lane_change_needed"] = rng.choice([False, True])

    elif category == "reroute":
        scene["route_missed"] = True
        scene["navigation_command"] = rng.choice(("left", "straight", "right"))
        scene["route_lane_change_needed"] = rng.choice([False, True])

    elif category in ("prepare_left_lane_change", "prepare_right_lane_change"):
        side = "left" if category.endswith("_left_lane_change") else "right"
        scene["navigation_command"] = side
        scene["route_lane_change_needed"] = True
        _lane_values(rng, scene, side, safe=True)
        if rng.random() < 0.25:
            scene["overtake_benefit"] = True
        # 另一侧可以未知，不能污染教师判定。
        other = "right" if side == "left" else "left"
        scene[f"{other}_lane_exists"] = rng.choice([True, False, None])
        scene[f"{other}_lane_change_legal"] = rng.choice([True, False, None])

    else:
        raise ValueError(f"未知类别：{category}")

    scene = normalize_scene(scene)
    got = teacher_intent(scene)
    if got != category:
        raise AssertionError(f"{token} 类别 {category} 的规则教师标签为 {got}")
    if got not in allowed_intents(scene):
        raise AssertionError(f"{token} 教师标签不在 allowed_intents 中")
    return scene


def generate_scenes(
    counts: Dict[str, int] | None = None, seed: int = 42
) -> List[Dict[str, object]]:
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    rng = random.Random(seed)
    scenes: List[Dict[str, object]] = []
    index = 0
    for category, number in counts.items():
        for _ in range(int(number)):
            scenes.append(sample_scene(rng, category, index))
            index += 1
    rng.shuffle(scenes)
    return scenes


def split_scenes(
    scenes: Sequence[Dict[str, object]],
    n_train: int = 5000,
    n_val: int = 500,
    n_challenge: int = 300,
) -> Dict[str, List[Dict[str, object]]]:
    """固定顺序切分；额外 test 取剩余场景，保证不重叠。"""
    total = len(scenes)
    if n_train + n_val + n_challenge > total:
        raise ValueError("切分数量超过总场景数")
    return {
        "train": list(scenes[:n_train]),
        "val": list(scenes[n_train:n_train + n_val]),
        "challenge": list(scenes[n_train + n_val:n_train + n_val + n_challenge]),
        "test": list(scenes[n_train + n_val + n_challenge:]),
    }


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_dataset(out_dir: Path, seed: int = 42) -> Dict[str, int]:
    """生成 6,000 场景、切分并导出 SFT JSONL。"""
    out_dir = Path(out_dir)
    scenes = generate_scenes(seed=seed)
    splits = split_scenes(scenes)
    stats: Dict[str, int] = {}
    for name, rows in splits.items():
        scene_path = out_dir / f"scenes_{name}.jsonl"
        sft_path = out_dir / f"sft_{name}.jsonl"
        stats[f"scenes_{name}"] = write_jsonl(scene_path, rows)
        stats[f"sft_{name}"] = export_sft(scene_path, sft_path)
    return stats
