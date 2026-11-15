"""五环节 MiniMind CoT 链路：观察→导航→提议→校验→定稿。

MiniMind 只能在 ``allowed_intents`` 内做选择。安全集合由确定性规则根据外部
感知输入重新计算，不使用模型生成的理由或 confidence 作为安全证据。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol

from .md_schema import build_messages, normalize_scene, parse_model_output


class ReasonerBackend(Protocol):
    """文本推理后端接口，便于 MiniMind 与无模型测试共用链路。"""

    def generate(self, messages: List[Dict[str, str]]) -> str:
        ...


def _prepare_intent(side: str) -> str:
    return f"prepare_{side}_lane_change"


def allowed_intents(scene: Dict[str, Any]) -> List[str]:
    """根据明确输入计算可接受意图；变道所需任一项未知即不允许。"""
    scene = normalize_scene(scene)
    if scene["emergency_stop_required"]:
        return ["stop"]
    allowed = {"keep_lane", "slow_down"}
    command = scene["navigation_command"]
    if command != "unknown" and not scene["route_missed"]:
        allowed.add("follow_route")
    if scene["route_missed"]:
        allowed.add("reroute")
    for side in ("left", "right"):
        navigation_requires = (
            scene["route_lane_change_needed"] is True
            and command == side
            and not scene["route_missed"]
        )
        maneuver_relevant = navigation_requires or scene["overtake_benefit"]
        explicitly_safe = (
            scene[f"{side}_lane_exists"] is True
            and scene[f"{side}_lane_change_legal"] is True
            and scene[f"{side}_gap_safe"] is True
        )
        if maneuver_relevant and explicitly_safe:
            allowed.add(_prepare_intent(side))
    return sorted(allowed)


def teacher_intent(scene: Dict[str, Any]) -> str:
    """可解释规则教师，用于 SFT 数据导出、无模型演示和安全回退。"""
    scene = normalize_scene(scene)
    if scene["emergency_stop_required"]:
        return "stop"
    if scene["following_too_close"]:
        return "slow_down"
    command = scene["navigation_command"]
    if scene["route_missed"]:
        return "reroute"
    if scene["route_lane_change_needed"] is True and command in ("left", "right"):
        candidate = _prepare_intent(command)
        return candidate if candidate in allowed_intents(scene) else "keep_lane"
    if scene["overtake_benefit"]:
        for side in ("left", "right"):
            candidate = _prepare_intent(side)
            if candidate in allowed_intents(scene):
                return candidate
        return "keep_lane"
    if command != "unknown":
        return "follow_route"
    return "keep_lane"


def teacher_reason_codes(scene: Dict[str, Any]) -> List[str]:
    """生成与规则教师实际判定一致的简短理由代码。"""
    scene = normalize_scene(scene)
    intent = teacher_intent(scene)
    codes = []
    if scene["emergency_stop_required"]:
        codes.append("external_emergency_stop_required")
    elif scene["following_too_close"]:
        codes.append("following_distance_too_close")
    if scene["route_lane_change_needed"] is True:
        codes.append(f"route_requires_{scene['navigation_command']}_lane_change")
    if scene["route_missed"]:
        codes.append("route_window_missed")
    if intent.startswith("prepare_"):
        side = "left" if "_left_" in intent else "right"
        codes.extend([
            f"{side}_lane_exists",
            f"{side}_lane_change_legal",
            f"{side}_gap_verified_safe",
        ])
    elif intent == "keep_lane" and scene["route_lane_change_needed"] is True:
        codes.append("lane_change_conditions_missing_or_unsafe")
    if not codes:
        codes.append("no_explicit_maneuver_condition")
    return codes


def teacher_trace(scene: Dict[str, Any]) -> str:
    """生成短推理摘要作为 SFT 的 reasoning_content，不伪造未知观测。"""
    scene = normalize_scene(scene)
    command = scene["navigation_command"]
    if scene["route_missed"]:
        route_step = "当前路线窗口已经错过，应避免强行修正轨迹。"
    elif scene["route_lane_change_needed"] is True and command in ("left", "right"):
        route_step = f"导航场景明确要求提前向{command}侧准备变道。"
    else:
        route_step = f"当前导航命令为 {command}，没有明确的强制变道事实。"
    if scene["emergency_stop_required"]:
        safety_step = "外部安全模块给出紧急停车要求，其优先级最高。"
    elif scene["following_too_close"]:
        safety_step = "外部跟车规则判定距离过近，需要先减速。"
    elif scene["route_missed"]:
        safety_step = "路线窗口已错过，即使间隙安全也不能据此强行执行原路线变道。"
    else:
        side = command if command in ("left", "right") else "left"
        safety_step = (
            f"{side}侧车道存在={scene[f'{side}_lane_exists']}，"
            f"变道合法={scene[f'{side}_lane_change_legal']}，"
            f"间隙安全={scene[f'{side}_gap_safe']}；仅三项均为 true 才允许准备变道。"
        )
    final_intent = teacher_intent(scene)
    return f"1. {route_step}\n2. {safety_step}\n3. 因此高层意图为 {final_intent}。"


class MiniMindCoTChain:
    """MiniMind 高层 CoT 决策链，默认仅提供建议，不改写 Planner 轨迹。"""

    STAGES = ("observe", "route", "propose", "verify", "finalize")

    def __init__(self, backend: Optional[ReasonerBackend] = None):
        self.backend = backend

    def decide(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        normalized = normalize_scene(scene)
        allowed = allowed_intents(normalized)
        fallback = teacher_intent(normalized)
        proposal: Dict[str, Any]
        source = "minimind" if self.backend is not None else "rule_teacher"
        error = None
        raw = ""
        if self.backend is not None:
            try:
                raw = self.backend.generate(build_messages(normalized))
                proposal = parse_model_output(raw)
            except Exception as exc:  # 模型/解析异常必须进入安全回退
                error = f"{type(exc).__name__}: {exc}"
                proposal = {
                    "intent": fallback,
                    "reason_codes": teacher_reason_codes(normalized),
                    "confidence": None,
                    "think": "",
                    "raw_text": raw,
                }
        else:
            proposal = {
                "intent": fallback,
                "reason_codes": teacher_reason_codes(normalized),
                "confidence": None,
                "think": teacher_trace(normalized),
                "raw_text": "",
            }
        proposed_intent = proposal["intent"]
        accepted = error is None and proposed_intent in allowed
        executed = proposed_intent if accepted else fallback
        if accepted:
            verify_status = "accepted"
        elif error:
            verify_status = "fallback_after_backend_error"
        else:
            verify_status = "fallback_intent_not_allowed"
        return {
            "schema_version": 1,
            "mode": "advisory_only",
            "planner_trajectory_changed": False,
            "stages": {
                "observe": "passed",
                "route": normalized["navigation_command"],
                "propose": source,
                "verify": verify_status,
                "finalize": executed,
            },
            "proposal": proposal,
            "allowed_intents": allowed,
            "accepted": accepted,
            "executed_intent": executed,
            "fallback_intent": fallback,
            "fallback_reason_codes": teacher_reason_codes(normalized),
            "backend_error": error,
        }
