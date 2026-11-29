# SPDX-License-Identifier: MIT
# Adapted from Microsoft LoRA. Copyright (c) Microsoft Corporation.
"""
LoRA 的注入、训练状态、保存、加载与权重合并工具。

训练流程：
    config = LoRAConfig(
        base_model_path="outputs/simple_full_sft",
        r=8,
        alpha=16,
        target_modules=("q_proj", "v_proj"),
    )
    inject_lora(model, config)           # 1. 将目标层替换为 LoRA 层
    freeze_except_lora(model, config)    # 2. 冻结基础模型，只训练 LoRA
    ...                                  # 3. 执行正常训练循环
    save_adapter(model, config, "out/") # 4. 只保存 adapter

推理流程：
    load_adapter(base_model, "out/")    # 注入、加载并合并 LoRA 权重
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .layers import Embedding, Linear, LoRALayer

__all__ = [
    "LoRAConfig",
    "inject_lora",
    "freeze_except_lora",
    "save_adapter",
    "load_adapter",
]

CONFIG_FILE = "adapter_config.json"
WEIGHT_FILE = "adapter_model.pt"


# =============================================================================
# 1. 配置：训练与加载共用同一份，保存为 adapter_config.json
# =============================================================================

@dataclass
class LoRAConfig:
    """训练和加载共用的 LoRA 配置。"""

    base_model_path: str | None = None                     # adapter 对应的基础模型
    r: int = 8                                             # 低秩矩阵的秩
    alpha: float = 16.0                                    # 缩放系数，实际 scaling=alpha/r
    dropout: float = 0.0                                   # LoRA 分支的 dropout
    target_modules: tuple[str, ...] = ("q_proj", "v_proj") # 按模块末级名称匹配
    exclude_keywords: tuple[str, ...] = ()                 # 路径含这些关键词时跳过
    include_embedding: bool = False                        # 是否允许注入 Embedding
    bias: str = "none"                                    # none / all / lora_only
    target_names: list[str] | None = None                  # 注入后记录完整模块路径

    def __post_init__(self):
        if self.r <= 0:
            raise ValueError("LoRA rank 必须大于 0")
        if self.bias not in {"none", "all", "lora_only"}:
            raise ValueError(f"不支持的 LoRA bias：{self.bias}")
        self.target_modules = tuple(self.target_modules)
        self.exclude_keywords = tuple(self.exclude_keywords)

    def layer_kwargs(self) -> dict:
        return {
            "r": self.r,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "merge_weights": True,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "LoRAConfig":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"没有找到 LoRA 配置文件：{path}")
        data = json.loads(path.read_text(encoding="utf-8"))

        # 兼容项目之前保存的 rank/alpha 配置。
        if "r" not in data and "rank" in data:
            data["r"] = data.pop("rank")
        if "alpha" not in data and "lora_alpha" in data:
            data["alpha"] = data.pop("lora_alpha")

        known_fields = cls.__dataclass_fields__
        data = {key: value for key, value in data.items() if key in known_fields}
        return cls(**data)


# =============================================================================
# 2. 注入：查找目标层，并替换为权重相同的 LoRA 层
# =============================================================================

def _find_target_names(model: nn.Module, config: LoRAConfig) -> list[str]:
    """按末级模块名筛选目标层，返回模型中的完整路径。"""
    # include_embedding=False 时只处理 Linear，这是 Transformer LoRA 的常见用法。
    module_types = (nn.Linear, nn.Embedding) if config.include_embedding else (nn.Linear,)
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, module_types)
        and not isinstance(module, LoRALayer)
        and name.rsplit(".", 1)[-1] in config.target_modules
        and not any(keyword in name for keyword in config.exclude_keywords)
    ]


def _build_lora_layer(module: nn.Module, config: LoRAConfig) -> nn.Module:
    """创建与原模块权重及设备一致的 LoRA 模块。"""
    kwargs = config.layer_kwargs()
    if isinstance(module, nn.Linear):
        new_module = Linear(
            module.in_features, module.out_features,
            bias=module.bias is not None, **kwargs,
        )
    elif isinstance(module, nn.Embedding):
        kwargs.pop("lora_dropout")
        new_module = Embedding(
            module.num_embeddings, module.embedding_dim,
            padding_idx=module.padding_idx,
            max_norm=module.max_norm,
            norm_type=module.norm_type,
            scale_grad_by_freq=module.scale_grad_by_freq,
            sparse=module.sparse,
            **kwargs,
        )
    else:
        raise TypeError(f"不支持的 LoRA 目标模块：{type(module)}")

    # 新模块必须和原模块位于相同设备并使用相同精度，再复制基础权重。
    new_module = new_module.to(device=module.weight.device, dtype=module.weight.dtype)
    new_module.load_state_dict(module.state_dict(), strict=False)
    return new_module


def _replace_module(model: nn.Module, name: str, module: nn.Module) -> None:
    """根据完整路径找到目标层的父模块，并替换最后一级子模块。"""
    parent_name, _, child_name = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    if child_name.isdigit():
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def inject_lora(model: nn.Module, config: LoRAConfig) -> list[str]:
    """将目标模块替换为 LoRA 模块，并记录实际注入的完整路径。"""
    # 加载 adapter 时优先使用保存的完整路径；首次训练时再按末级名称搜索。
    target_names = config.target_names or _find_target_names(model, config)
    if not target_names:
        raise ValueError(f"没有找到 LoRA 目标层：{config.target_modules}")

    for name in tqdm(target_names, desc="Adding LoRA", dynamic_ncols=True):
        old_module = model.get_submodule(name)
        if isinstance(old_module, LoRALayer):
            continue
        _replace_module(model, name, _build_lora_layer(old_module, config))

    config.target_names = list(target_names)
    return config.target_names


# =============================================================================
# 3. 训练状态：冻结基础参数，并提取需要保存的 adapter 权重
# =============================================================================

def freeze_except_lora(model: nn.Module, config: LoRAConfig) -> None:
    """只训练 LoRA 参数以及配置指定的 bias。"""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = "lora_" in name or (
            config.bias == "all" and "bias" in name
        )

    if config.bias == "lora_only":
        for module in model.modules():
            if isinstance(module, LoRALayer) and getattr(module, "bias", None) is not None:
                module.bias.requires_grad = True


def _lora_state_dict(model: nn.Module, bias: str = "none") -> Dict[str, torch.Tensor]:
    """提取 LoRA 参数以及配置指定的 bias。"""
    state = model.state_dict()
    if bias == "none":
        return {name: value for name, value in state.items() if "lora_" in name}
    if bias == "all":
        return {name: value for name, value in state.items() if "lora_" in name or "bias" in name}
    if bias == "lora_only":
        result = {}
        for name, value in state.items():
            if "lora_" not in name:
                continue
            result[name] = value
            bias_name = name.split("lora_", 1)[0] + "bias"
            if bias_name in state:
                result[bias_name] = state[bias_name]
        return result
    raise ValueError(f"不支持的 LoRA bias：{bias}")


# =============================================================================
# 4. Merge / Unmerge：在独立 LoRA 分支和完整权重之间切换
# =============================================================================

@torch.no_grad()
def _apply_to_lora(model: nn.Module, names: list[str] | None, method: str) -> None:
    targets = set(names) if names is not None else None
    for name, module in model.named_modules():
        if isinstance(module, LoRALayer) and (targets is None or name in targets):
            getattr(module, method)()


# =============================================================================
# 5. Adapter 保存与加载
# =============================================================================

def save_adapter(model: nn.Module, config: LoRAConfig, path: str | Path) -> Path:
    """将配置和可移植的 CPU adapter 权重保存到目录。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    config.save(path / CONFIG_FILE)
    # adapter 通常很小，统一转到 CPU 后保存，避免文件携带原 GPU 设备信息。
    state = {
        name: value.detach().cpu()
        for name, value in _lora_state_dict(model, config.bias).items()
    }
    torch.save(state, path / WEIGHT_FILE)
    return path


def load_adapter(
    model: nn.Module,
    path: str | Path,
    map_location: str | torch.device = "cpu",
    merge: bool = True,
) -> nn.Module:
    """向基础模型注入并加载 adapter；默认合并 LoRA 权重用于推理。"""
    path = Path(path)
    weight_path = path / WEIGHT_FILE
    if not weight_path.is_file():
        raise FileNotFoundError(f"没有找到 LoRA 权重文件：{weight_path}")

    config = LoRAConfig.load(path / CONFIG_FILE)
    # 必须先恢复 LoRA 模块结构，state_dict 中的 lora_A/lora_B 才有加载目标。
    inject_lora(model, config)
    adapter_state = torch.load(weight_path, map_location=map_location, weights_only=True)
    load_result = model.load_state_dict(adapter_state, strict=False)
    invalid_keys = [
        name for name in load_result.missing_keys if "lora_" in name
    ] + list(load_result.unexpected_keys)
    if invalid_keys:
        raise ValueError(f"LoRA 权重与模型不匹配：{invalid_keys}")

    # eval() 会使当前 LoRA 层进入推理状态；随后显式保证 merge 参数得到遵守。
    model.eval()
    if merge:
        _apply_to_lora(model, config.target_names, "merge")
    else:
        _apply_to_lora(model, config.target_names, "unmerge")
    return model
