"""MiniMind CoT 高层意图链的无模型演示、SFT 数据导出和缓存场景推理。

示例（在 ad-5stage-example 目录执行）：

  # 不加载大模型，验证规则教师与安全门控
  python -m my_drive.eval.md_cot demo

  # 使用 MiniMind Transformers 权重
  python -m my_drive.eval.md_cot demo --minimind-path /path/to/minimind-3

  # 场景 JSONL → MiniMind 当前主线的 reasoning_content SFT 数据
  python -m my_drive.eval.md_cot export-sft \
    --input my_drive/cot/examples/scenes.jsonl --output /tmp/cot_drive.jsonl

  # 已有 MyDrive checkpoint + 缓存样本 + MiniMind 的端到端审计
  python -m my_drive.eval.md_cot run-cache \
    --checkpoint my_drive/workspace/runs/stage3/best_val.pt \
    --cache-root my_drive/workspace/cache \
    --minimind-path /path/to/minimind-3 --index 0

CoT SFT 可在 MiniMind 仓库继续训练（需已有 PyTorch full_sft 权重）：
  cd /path/to/minimind/trainer
  python train_full_sft.py --data_path /tmp/cot_drive.jsonl \
    --from_weight full_sft --save_weight cot_drive --hidden_size 768 \
    --num_hidden_layers 8 --max_seq_len 768 --epochs 3 --learning_rate 5e-6

注意：本模块只增加高层意图与审计，不直接改写方向盘、油门、刹车或 Planner 轨迹。
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Dict

from ..cot.md_chain import MiniMindCoTChain
from ..cot.md_dataset import export_sft, read_jsonl
from ..cot.md_minimind import build_minimind_backend
from ..cot.md_pipeline import DriveCoTPipeline
from ..md_common import WORK_ROOT

DEFAULT_SCENES = Path(__file__).resolve().parents[1] / "cot" / "examples" / "scenes.jsonl"


def _print_json(value: Dict[str, Any]) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _make_backend(args: argparse.Namespace, required: bool = False):
    if not args.minimind_path:
        if required:
            raise ValueError("该命令需要 --minimind-path")
        return None
    return build_minimind_backend(
        args.minimind_path,
        weight=args.minimind_weight,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        open_thinking=not args.no_thinking,
        trust_remote_code=args.trust_remote_code,
        hidden_size=args.minimind_hidden_size,
        num_hidden_layers=args.minimind_layers,
        use_moe=args.minimind_use_moe,
    )


def _demo(args: argparse.Namespace) -> None:
    scene_path = Path(args.scene)
    scenes = itertools.islice(read_jsonl(scene_path), args.index, args.index + 1)
    try:
        scene = next(iter(scenes))
    except StopIteration as exc:
        raise IndexError(f"{scene_path} 中不存在 index={args.index} 的场景") from exc
    chain = MiniMindCoTChain(_make_backend(args))
    _print_json(chain.decide(scene))


def _export(args: argparse.Namespace) -> None:
    count = export_sft(Path(args.input), Path(args.output))
    print(f"已导出 {count} 条 MiniMind CoT SFT 样本 → {args.output}")


def _run_cache(args: argparse.Namespace) -> None:
    import torch

    from ..data.md_data import OverfitDataset
    from ..md_common import Config
    from ..train.md_model import MyDriveModel

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(**checkpoint.get("cfg", {}))
    model = MyDriveModel(cfg)
    # 旧 checkpoint 可能缺少后来新增的模块（如 map_ccl_proj）：
    # 形状匹配的键才载入，避免 CoT 审计因结构演进直接不可用。
    own = model.state_dict()
    compatible = {k: v for k, v in checkpoint["model"].items()
                  if k in own and own[k].shape == v.shape}
    skipped = [k for k in checkpoint["model"] if k not in compatible]
    model.load_state_dict(compatible, strict=False)
    if skipped:
        print(f"CoT run-cache: 跳过 {len(skipped)} 个不匹配键（如 {skipped[0]}）", flush=True)
    model.to(device).eval()
    dataset = OverfitDataset(Path(args.cache_root), cfg, split=args.split)
    if not 0 <= args.index < len(dataset):
        raise IndexError(f"index 应位于 [0, {len(dataset) - 1}]")
    sample = dataset[args.index]
    batch = {
        key: (value[None].to(device) if torch.is_tensor(value) else [value])
        for key, value in sample.items()
    }
    backend = _make_backend(args, required=True)
    pipeline = DriveCoTPipeline(model, MiniMindCoTChain(backend))
    pred = pipeline.run(batch)
    trajectory = pred["trajectory"][0].detach().float().cpu().tolist()
    _print_json({
        "token": sample["token"],
        "scene": pred["cot_scene"],
        "decision": pred["cot_decision"],
        "trajectory": trajectory,
        "note": "trajectory 保持 MyDrive 原输出，CoT 仅作高层意图审计",
    })


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--minimind-path", type=str, default=None,
                        help="MiniMind 本地训练根目录（model/+out/*.pth）或 Transformers 目录")
    parser.add_argument("--minimind-weight", type=str, default=None,
                        help="原生 .pth 权重；默认 <root>/out/grpo_768.pth")
    parser.add_argument("--minimind-hidden-size", type=int, default=768)
    parser.add_argument("--minimind-layers", type=int, default=8)
    parser.add_argument("--minimind-use-moe", action="store_true")
    parser.add_argument("--device", type=str, default="auto",
                        help="auto/cpu/cuda/cuda:0/mps（默认 auto）")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-thinking", action="store_true",
                        help="关闭 MiniMind open_thinking")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="仅在自定义模型确有需要时开启")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="单场景 CoT 链路演示")
    demo.add_argument("--scene", type=str, default=str(DEFAULT_SCENES),
                      help="场景 JSONL 文件")
    demo.add_argument("--index", type=int, default=0)
    _add_model_args(demo)
    demo.set_defaults(func=_demo)

    export = sub.add_parser("export-sft", help="导出 MiniMind CoT SFT JSONL")
    export.add_argument("--input", type=str, required=True, help="场景 JSONL")
    export.add_argument("--output", type=str, required=True)
    export.set_defaults(func=_export)

    run_cache = sub.add_parser("run-cache", help="MyDrive 缓存样本 + MiniMind 联合推理")
    run_cache.add_argument("--checkpoint", type=str, required=True)
    run_cache.add_argument("--cache-root", type=str,
                           default=str(WORK_ROOT / "cache"))
    run_cache.add_argument("--split", type=str, default="val",
                           choices=["train", "val", "test"])
    run_cache.add_argument("--index", type=int, default=0)
    _add_model_args(run_cache)
    run_cache.set_defaults(func=_run_cache)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
