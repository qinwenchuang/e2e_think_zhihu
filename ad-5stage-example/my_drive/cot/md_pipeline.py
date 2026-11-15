"""把现有 MyDriveModel 输出接入 MiniMind CoT 高层意图链。"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .md_chain import MiniMindCoTChain
from .md_schema import NAV_COMMANDS, normalize_scene


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def scene_from_drive_output(
    batch: Dict[str, Any], pred: Dict[str, Any]
) -> Dict[str, Any]:
    """从当前缓存与模型输出提取**确实存在**的 CoT 观测。

    NAVSIM 缓存的 ``ego_status[-1, 7:11]`` 顺序为 left/straight/right/unknown。
    当前模型没有显式输出目标车道合法性、后方间隙或 TTC，因此这些字段保持
    ``None``；安全门控会据此拒绝模型的变道建议，而不是臆测安全。
    """
    ego_status = _numpy(batch["ego_status"])
    if ego_status.ndim != 3 or ego_status.shape[1] < 1 or ego_status.shape[2] < 11:
        raise ValueError("ego_status 应为 (B,T,>=11)")
    latest = ego_status[0, -1]
    command_vector = latest[7:11]
    command_index = int(np.argmax(command_vector)) if command_vector.max() > 0 else 3
    trajectory = _numpy(pred["trajectory"])
    if trajectory.ndim == 3:
        trajectory = trajectory[0]
    if trajectory.ndim != 2 or trajectory.shape[-1] < 2 or len(trajectory) == 0:
        raise ValueError("trajectory 应为 (B,K,3) 或 (K,3)")
    token = batch.get("token", "unknown")
    if isinstance(token, (list, tuple)):
        token = token[0]
    scene = {
        "token": str(token),
        "navigation_command": NAV_COMMANDS[command_index],
        "ego_speed_mps": float(latest[3]),
        "planner_final_x_m": float(trajectory[-1, 0]),
        "planner_final_y_m": float(trajectory[-1, 1]),
        "planner_max_abs_y_m": float(np.abs(trajectory[:, 1]).max()),
        # 现有感知头未提供以下高层安全语义，显式保持未知。
        "route_lane_change_needed": None,
        "left_lane_exists": None,
        "right_lane_exists": None,
        "left_lane_change_legal": None,
        "right_lane_change_legal": None,
        "left_gap_safe": None,
        "right_gap_safe": None,
    }
    if "geo_oob" in pred:
        scene["planner_geo_oob_max"] = float(_numpy(pred["geo_oob"])[0].max())
    return normalize_scene(scene)


class DriveCoTPipeline:
    """评估期组合管线：MyDrive 轨迹输出 + MiniMind CoT 审计决策。

    该包装器刻意不修改 ``pred['trajectory']``。高层意图通过后续安全接口消费前，
    仍需连接真实的车道/间隙感知与轨迹级安全校验。
    """

    def __init__(
        self,
        drive_model: Any,
        cot_chain: MiniMindCoTChain,
        forward_flags: Optional[Dict[str, Any]] = None,
    ):
        self.drive_model = drive_model
        self.cot_chain = cot_chain
        self.forward_flags = forward_flags or {
            "with_planner": True,
            "with_bev": True,
            "dino_no_grad": True,
            "with_occ": False,
        }

    def run(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        was_training = self.drive_model.training
        self.drive_model.eval()
        try:
            with torch.no_grad():
                pred = self.drive_model(batch, **self.forward_flags)
            scene = scene_from_drive_output(batch, pred)
            decision = self.cot_chain.decide(scene)
        finally:
            self.drive_model.train(was_training)
        pred["cot_scene"] = scene
        pred["cot_decision"] = decision
        return pred
