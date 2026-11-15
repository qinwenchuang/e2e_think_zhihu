"""MiniMind CoT 的场景协议、提示词和结构化输出解析。

CoT 只处理高层驾驶意图。所有安全相关布尔量均来自外部感知/规则模块；
``None`` 表示未知，绝不能被解释为安全。
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

NAV_COMMANDS = ("left", "straight", "right", "unknown")
INTENTS = (
    "keep_lane",
    "follow_route",
    "slow_down",
    "stop",
    "prepare_left_lane_change",
    "prepare_right_lane_change",
    "reroute",
)

SYSTEM_PROMPT = """你是自动驾驶系统的高层意图决策器，不是车辆控制器。
只能使用输入场景中明确给出的事实，不得补充不存在的车辆、车道或安全条件。
null 表示未知，未知不等于安全。准备变道只是高层意图，不代表可以执行变道。
最终只输出一个 JSON 对象，格式为：
{"intent":"keep_lane|follow_route|slow_down|stop|prepare_left_lane_change|prepare_right_lane_change|reroute","reason_codes":["简短理由"],"confidence":0.0}
confidence 仅作诊断，安全校验不会信任它。"""

_OPTIONAL_BOOL_FIELDS = (
    "route_lane_change_needed",
    "left_lane_exists",
    "right_lane_exists",
    "left_lane_change_legal",
    "right_lane_change_legal",
    "left_gap_safe",
    "right_gap_safe",
)
_BOOL_FIELDS = (
    "overtake_benefit",
    "following_too_close",
    "route_missed",
    "emergency_stop_required",
)
_FLOAT_FIELDS = (
    "ego_speed_mps",
    "lead_vehicle_distance_m",
    "lead_vehicle_speed_mps",
    "left_rear_ttc_s",
    "right_rear_ttc_s",
    "planner_final_x_m",
    "planner_final_y_m",
    "planner_max_abs_y_m",
    "planner_geo_oob_max",
)
_NON_NEGATIVE_FIELDS = {
    "lead_vehicle_distance_m",
    "left_rear_ttc_s",
    "right_rear_ttc_s",
    "planner_max_abs_y_m",
    "planner_geo_oob_max",
}

_DEFAULTS: Dict[str, Any] = {
    "navigation_command": "unknown",
    "ego_speed_mps": 0.0,
    "lead_vehicle_distance_m": None,
    "lead_vehicle_speed_mps": None,
    "route_lane_change_needed": None,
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
    "planner_final_x_m": None,
    "planner_final_y_m": None,
    "planner_max_abs_y_m": None,
    "planner_geo_oob_max": None,
}


class CoTParseError(ValueError):
    """MiniMind 输出不符合高层意图协议。"""


def _optional_bool(value: Any, name: str) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes"):
            return True
        if normalized in ("false", "0", "no"):
            return False
        if normalized in ("", "null", "unknown"):
            return None
    raise ValueError(f"{name} 必须是 true、false 或 null，实际为 {value!r}")


def _bool(value: Any, name: str) -> bool:
    parsed = _optional_bool(value, name)
    if parsed is None:
        raise ValueError(f"{name} 不能为 null")
    return parsed


def _float(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} 不能是布尔值")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值或 null") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} 不能是 NaN 或无穷大")
    if name in _NON_NEGATIVE_FIELDS and result < 0:
        raise ValueError(f"{name} 不能为负数")
    return result


def normalize_scene(scene: Dict[str, Any]) -> Dict[str, Any]:
    """校验并补全场景字段；保留 token 等附加诊断字段。"""
    if not isinstance(scene, dict):
        raise TypeError("scene 必须是 JSON 对象")
    result = dict(scene)
    for key, default in _DEFAULTS.items():
        result[key] = result.get(key, default)
    command = str(result["navigation_command"]).strip().lower()
    if command not in NAV_COMMANDS:
        raise ValueError(f"navigation_command 必须属于 {NAV_COMMANDS}，实际为 {command!r}")
    result["navigation_command"] = command
    for key in _OPTIONAL_BOOL_FIELDS:
        result[key] = _optional_bool(result[key], key)
    for key in _BOOL_FIELDS:
        result[key] = _bool(result[key], key)
    for key in _FLOAT_FIELDS:
        result[key] = _float(result[key], key)
    return result


def build_messages(scene: Dict[str, Any]) -> List[Dict[str, str]]:
    """构造 MiniMind chat_template 消息；场景 JSON 与指令分离，便于 SFT 复用。"""
    normalized = normalize_scene(scene)
    protocol_scene = {key: normalized[key] for key in _DEFAULTS}
    scene_json = json.dumps(protocol_scene, ensure_ascii=False, sort_keys=True)
    user = (
        "请按“理解导航需求→检查外部安全条件→选择高层意图”的顺序分析，"
        "再按规定格式输出最终 JSON。不得把 null 当成安全，不得输出方向盘、油门、"
        "刹车或轨迹控制指令。\n场景：\n" + scene_json
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_model_output(text: str) -> Dict[str, Any]:
    """从含 ``<think>`` 的文本中提取最后一个合法意图 JSON。

    思考文本仅用于审计，不参与安全判定。解析失败会抛出 ``CoTParseError``，
    由链路安全门控执行确定性回退。
    """
    if not isinstance(text, str) or not text.strip():
        raise CoTParseError("MiniMind 返回空文本")
    think_match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    think = think_match.group(1).strip() if think_match else ""
    decoder = json.JSONDecoder()
    candidates = []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "intent" in value:
            candidates.append(value)
    if not candidates:
        raise CoTParseError("未找到包含 intent 的 JSON 对象")
    value = candidates[-1]
    intent = value.get("intent")
    if intent not in INTENTS:
        raise CoTParseError(f"未知 intent：{intent!r}")
    codes = value.get("reason_codes", [])
    if isinstance(codes, str):
        codes = [codes]
    if not isinstance(codes, list) or not all(isinstance(code, str) for code in codes):
        raise CoTParseError("reason_codes 必须是字符串数组")
    confidence = value.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError) as exc:
            raise CoTParseError("confidence 必须是数值") from exc
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise CoTParseError("confidence 必须位于 [0, 1]")
    return {
        "intent": intent,
        "reason_codes": codes[:8],
        "confidence": confidence,
        "think": think,
        "raw_text": text,
    }
