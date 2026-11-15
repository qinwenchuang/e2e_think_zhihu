"""MiniMind CoT 链路回归测试（不下载模型、不依赖 GPU）。"""
import json

import numpy as np

from my_drive.cot.md_chain import MiniMindCoTChain, allowed_intents
from my_drive.cot.md_dataset import scene_to_sft_record
from my_drive.cot.md_pipeline import scene_from_drive_output
from my_drive.cot.md_schema import parse_model_output


class FakeBackend:
    def __init__(self, text):
        self.text = text
        self.messages = None

    def generate(self, messages):
        self.messages = messages
        return self.text


def lane_scene(**updates):
    scene = {
        "navigation_command": "left",
        "ego_speed_mps": 8.0,
        "route_lane_change_needed": True,
        "left_lane_exists": True,
        "left_lane_change_legal": True,
        "left_gap_safe": True,
    }
    scene.update(updates)
    return scene


def test_safe_minimind_proposal_is_accepted():
    backend = FakeBackend(
        '<think>导航需要向左，三个条件均满足。</think>'
        '{"intent":"prepare_left_lane_change","reason_codes":["gap_verified"],"confidence":0.8}'
    )
    decision = MiniMindCoTChain(backend).decide(lane_scene())
    assert decision["accepted"] is True
    assert decision["executed_intent"] == "prepare_left_lane_change"
    assert decision["planner_trajectory_changed"] is False
    assert "导航" in backend.messages[1]["content"]


def test_unknown_gap_rejects_lane_change():
    scene = lane_scene(left_gap_safe=None)
    backend = FakeBackend('{"intent":"prepare_left_lane_change"}')
    decision = MiniMindCoTChain(backend).decide(scene)
    assert "prepare_left_lane_change" not in allowed_intents(scene)
    assert decision["accepted"] is False
    assert decision["executed_intent"] == "keep_lane"
    assert decision["stages"]["verify"] == "fallback_intent_not_allowed"


def test_invalid_model_output_falls_back():
    decision = MiniMindCoTChain(FakeBackend("无法解析的回答")).decide(lane_scene())
    assert decision["executed_intent"] == "prepare_left_lane_change"
    assert decision["stages"]["verify"] == "fallback_after_backend_error"
    assert "CoTParseError" in decision["backend_error"]
    assert decision["proposal"]["raw_text"] == "无法解析的回答"


def test_emergency_stop_overrides_model():
    scene = lane_scene(emergency_stop_required=True)
    backend = FakeBackend('{"intent":"follow_route"}')
    decision = MiniMindCoTChain(backend).decide(scene)
    assert decision["allowed_intents"] == ["stop"]
    assert decision["executed_intent"] == "stop"


def test_missed_route_forces_reroute_even_with_safe_gap():
    scene = lane_scene(route_missed=True)
    backend = FakeBackend('{"intent":"prepare_left_lane_change"}')
    decision = MiniMindCoTChain(backend).decide(scene)
    assert "prepare_left_lane_change" not in decision["allowed_intents"]
    assert decision["executed_intent"] == "reroute"


def test_parse_output_uses_final_intent_json():
    parsed = parse_model_output(
        '<think>示例 {"intent":"slow_down"} 不是最终答案</think>'
        '最终：{"intent":"keep_lane","reason_codes":["safe"]}'
    )
    assert parsed["intent"] == "keep_lane"
    assert parsed["reason_codes"] == ["safe"]


def test_sft_record_matches_minimind_reasoning_format():
    record = scene_to_sft_record(lane_scene())
    messages = record["conversations"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "reasoning_content" in messages[-1]
    answer = json.loads(messages[-1]["content"])
    assert answer["intent"] == "prepare_left_lane_change"
    assert "left_gap_verified_safe" in answer["reason_codes"]


def test_drive_adapter_reads_navsim_command_and_trajectory():
    ego_status = np.zeros((1, 4, 11), dtype=np.float32)
    ego_status[0, -1, 3] = 4.5
    ego_status[0, -1, 7 + 1] = 1.0  # left/straight/right/unknown 中的 straight
    trajectory = np.zeros((1, 8, 3), dtype=np.float32)
    trajectory[0, :, 0] = np.arange(1, 9)
    trajectory[0, -1, 1] = 0.75
    scene = scene_from_drive_output(
        {"ego_status": ego_status, "token": ["t0"]}, {"trajectory": trajectory}
    )
    assert scene["navigation_command"] == "straight"
    assert scene["ego_speed_mps"] == 4.5
    assert scene["planner_final_x_m"] == 8.0
    assert scene["planner_final_y_m"] == 0.75
    assert scene["left_gap_safe"] is None
