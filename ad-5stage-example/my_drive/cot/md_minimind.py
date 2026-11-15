"""MiniMind 推理后端（Transformers 目录或本地原生 .pth，延迟导入）。"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Dict, List, Optional


class MiniMindBackend:
    """加载 MiniMind Transformers 格式模型并生成高层意图文本。"""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 256,
        open_thinking: bool = True,
        trust_remote_code: bool = False,
    ):
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须为正整数")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "MiniMind 后端需要 torch 与 transformers，请先安装对应依赖"
            ) from exc
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA")
        if self.device.type == "cuda":
            use_bf16 = torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if use_bf16 else torch.float16
        else:
            dtype = torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        ).to(self.device)
        self.model.eval()
        self.max_new_tokens = int(max_new_tokens)
        self.open_thinking = bool(open_thinking)

    def generate(self, messages: List[Dict[str, str]]) -> str:
        """运行一次确定性生成，返回保留 ``<think>`` 标签的增量文本。"""
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=self.open_thinking,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_length = inputs["input_ids"].shape[1]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=pad_id,
            )
        return self.tokenizer.decode(
            output[0, input_length:], skip_special_tokens=False
        )


class MiniMindNativeBackend:
    """加载 MiniMind 本地训练目录中的 ``model/`` + ``out/*.pth``。

    不依赖 Transformers ``from_pretrained`` 权重目录格式，直接复用 MiniMind
    仓库的 ``MiniMindConfig`` / ``MiniMindForCausalLM`` 和 ``tokenizer.json``。
    """

    def __init__(
        self,
        root: str,
        weight: Optional[str] = None,
        device: str = "auto",
        max_new_tokens: int = 256,
        open_thinking: bool = True,
        hidden_size: int = 768,
        num_hidden_layers: int = 8,
        use_moe: bool = False,
    ):
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须为正整数")
        try:
            import torch
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "MiniMind 原生后端需要 torch 与 transformers"
            ) from exc
        self.torch = torch
        self.root = Path(root).expanduser().resolve()
        model_dir = self.root if (self.root / "model_minimind.py").is_file() else self.root / "model"
        if not (model_dir / "model_minimind.py").is_file():
            raise FileNotFoundError(
                f"未找到 {model_dir / 'model_minimind.py'}；请把 --minimind-path "
                "指向 MiniMind 训练根目录或其中的 model/ 目录"
            )
        # root 也可能直接指向 model/；out/ 始终在 model/ 的同级。
        root_dir = model_dir.parent if model_dir.name == "model" else self.root
        if weight:
            weight_path = Path(weight).expanduser()
        else:
            weight_path = root_dir / "out" / "grpo_768.pth"
        if not weight_path.is_file():
            raise FileNotFoundError(f"未找到 MiniMind 权重：{weight_path}")

        # 按文件路径加载，避免把 MiniMind 仓库整体塞进 my_drive 的包搜索路径。
        module_name = f"_minimind_native_{abs(hash(str(model_dir))) & 0xFFFFFFFF}"
        spec = importlib.util.spec_from_file_location(
            module_name, model_dir / "model_minimind.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载 MiniMind 模型定义：{model_dir}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        cfg = module.MiniMindConfig(
            hidden_size=int(hidden_size),
            num_hidden_layers=int(num_hidden_layers),
            use_moe=bool(use_moe),
            vocab_size=len(self.tokenizer),
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        self.model = module.MiniMindForCausalLM(cfg)
        state = torch.load(str(weight_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"MiniMind 权重不匹配：missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        self.model.to(device=self.device, dtype=dtype).eval()
        self.max_new_tokens = int(max_new_tokens)
        self.open_thinking = bool(open_thinking)

    def generate(self, messages: List[Dict[str, str]]) -> str:
        """确定性生成；原生 generate 已内置 KV cache。"""
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=self.open_thinking,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        input_length = input_ids.shape[1]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        with self.torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            output[0, input_length:], skip_special_tokens=False
        )


def is_native_minimind(path: str) -> bool:
    """判断路径是否为本地 MiniMind 训练目录（model/ + out/*.pth）。"""
    p = Path(path).expanduser()
    return (p / "model_minimind.py").is_file() or (p / "model" / "model_minimind.py").is_file()


def build_minimind_backend(
    path: str,
    *,
    weight: Optional[str] = None,
    device: str = "auto",
    max_new_tokens: int = 256,
    open_thinking: bool = True,
    trust_remote_code: bool = False,
    hidden_size: int = 768,
    num_hidden_layers: int = 8,
    use_moe: bool = False,
):
    """按目录形态自动选择原生 .pth 或 Transformers 后端。"""
    if is_native_minimind(path):
        return MiniMindNativeBackend(
            path,
            weight=weight,
            device=device,
            max_new_tokens=max_new_tokens,
            open_thinking=open_thinking,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            use_moe=use_moe,
        )
    return MiniMindBackend(
        path,
        device=device,
        max_new_tokens=max_new_tokens,
        open_thinking=open_thinking,
        trust_remote_code=trust_remote_code,
    )
