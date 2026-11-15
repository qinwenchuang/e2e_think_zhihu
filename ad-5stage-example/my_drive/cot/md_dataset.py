"""把结构化驾驶场景导出为 MiniMind 当前主线的 CoT SFT JSONL。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable

from .md_chain import teacher_intent, teacher_reason_codes, teacher_trace
from .md_schema import build_messages, normalize_scene


def scene_to_sft_record(scene: Dict[str, Any]) -> Dict[str, Any]:
    """生成一条含 ``reasoning_content`` 的 MiniMind 对话样本。"""
    normalized = normalize_scene(scene)
    messages = build_messages(normalized)
    answer = {
        "intent": teacher_intent(normalized),
        "reason_codes": teacher_reason_codes(normalized),
    }
    messages.append({
        "role": "assistant",
        "reasoning_content": teacher_trace(normalized),
        "content": json.dumps(answer, ensure_ascii=False),
    })
    return {"conversations": messages}


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 不是 JSON 对象")
            yield value


def export_sft(input_path: Path, output_path: Path) -> int:
    """流式转换场景 JSONL，返回写出的样本数。"""
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for scene in read_jsonl(input_path):
            record = scene_to_sft_record(scene)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
