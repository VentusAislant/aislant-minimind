"""将项目自定义 LoRA adapter 与基础模型合并为完整 Hugging Face 模型。"""

import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import LoRAConfig, load_adapter


def convert_to_full_model(
    adapter_path: str | Path,
    output_dir: str | Path,
    base_model_path: str | Path | None = None,
) -> Path:
    """加载 Base + LoRA，合并后保存不含 LoRA 参数的完整模型。"""
    adapter_path = Path(adapter_path)
    output_dir = Path(output_dir)
    config_path = adapter_path / "adapter_config.json"

    if not config_path.is_file():
        raise FileNotFoundError(f"没有找到 LoRA 配置文件：{config_path}")
    if not (adapter_path / "adapter_model.pt").is_file():
        raise FileNotFoundError(f"没有找到 LoRA 权重文件：{adapter_path / 'adapter_model.pt'}")

    adapter_config = LoRAConfig.load(config_path)
    if base_model_path is None and adapter_config.base_model_path is None:
        raise ValueError("没有指定基础模型路径，且 adapter_config.json 中不存在 base_model_path")
    base_model_path = Path(base_model_path or adapter_config.base_model_path)

    if output_dir.resolve() in {adapter_path.resolve(), base_model_path.resolve()}:
        raise ValueError("output_dir 不能覆盖 adapter_path 或 base_model_path")

    # load_adapter 会注入 LoRA、加载 adapter，并合并权重。
    model = AutoModelForCausalLM.from_pretrained(base_model_path)
    model = load_adapter(model, adapter_path)

    # 只保存合并后的完整权重，不把 lora_A/lora_B 写入最终模型。
    merged_state = {
        name: value
        for name, value in model.state_dict().items()
        if ".lora_A" not in name and ".lora_B" not in name
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        output_dir,
        state_dict=merged_state,
        safe_serialization=True,
    )

    tokenizer_path = adapter_path if (adapter_path / "tokenizer_config.json").is_file() else base_model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description="将 Base Model 与 LoRA 合并为完整模型")
    parser.add_argument("--adapter_path", type=Path, required=True, help="项目自定义 LoRA adapter 目录")
    parser.add_argument("--output_dir", type=Path, required=True, help="完整 Hugging Face 模型输出目录")
    parser.add_argument(
        "--base_model_path",
        type=Path,
        default=None,
        help="基础模型目录；默认读取 adapter_config.json 中的 base_model_path",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = convert_to_full_model(
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        base_model_path=args.base_model_path,
    )
    print(f"完整模型已保存到：{output_dir}")
