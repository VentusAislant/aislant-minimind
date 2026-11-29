"""MiniMind 单卡 Sequence Distillation（黑盒蒸馏）。"""

import argparse
import gc
import json
import math
from contextlib import nullcontext
from pathlib import Path

import datasets
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..dataset.lm_dataset import SeqDistillCollator, SeqDistillDataset
from ..dataset.lm_dataset.sft import CHAT_FEATURES
from ..model.modeling_minimind_llama import MiniMindLlamaForCausalLM
from .utils import Logger, resolve_dtype, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Aislant MiniMind 单卡 Sequence Distillation")
    parser.add_argument("--student_model_path", required=True)
    parser.add_argument("--teacher_model_path", required=True)
    parser.add_argument("--data_path", type=Path, required=True, help="待 Teacher 回答的问题 JSONL")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/simple_seq_distill_single"))
    parser.add_argument(
        "--seq_data_path",
        type=Path,
        default=None,
        help="Teacher 生成的标准 conversations JSONL；默认保存在 output_dir 中",
    )
    parser.add_argument("--generate_only", action="store_true", help="只生成响应数据，供多卡入口训练")

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--response_batch_size", type=int, default=1)
    parser.add_argument("--max_prompt_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--max_seq_len", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="Aislant-MiniMind-Seq-Distill")
    return parser.parse_args()


def extract_prompts(sample):
    """把文本或多轮对话整理成 chat messages；每个 user 轮次产生一个 Prompt。"""
    for key in ("prompt", "question", "text"):
        if isinstance(sample.get(key), str) and sample[key].strip():
            return [[{"role": "user", "content": sample[key].strip()}]]

    prompts, conversation = [], []
    for message in sample.get("conversations", []):
        if not message.get("role") or not message.get("content"):
            continue
        conversation.append({
            "role": message["role"],
            "content": message["content"],
        })
        if message["role"] == "user":
            prompts.append(conversation.copy())
    if not prompts:
        raise ValueError("没有找到 prompt、question、text 或 user conversation")
    return prompts


def load_prompts(data_path, max_samples=None):
    """读取文本或对话 JSONL，并提取用于 Teacher 生成的 Prompt。"""
    # 对话数据必须显式使用与 SFTDataset 相同的完整 schema；纯文本数据结构
    # 简单，可以继续交给 datasets 自动推断。
    first_sample = None
    with open(data_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                first_sample = json.loads(line)
                break
    if first_sample is None:
        return []

    features = CHAT_FEATURES if "conversations" in first_sample else None
    samples = datasets.load_dataset(
        "json",
        data_files=str(data_path),
        split="train",
        features=features,
    )

    prompts = []
    for sample in samples:
        prompts.extend(extract_prompts(sample))
        if max_samples is not None and len(prompts) >= max_samples:
            return prompts[:max_samples]
    return prompts


def split_response(text):
    text = text.strip()
    if "</think>" not in text:
        return "", text
    reasoning, answer = text.split("</think>", 1)
    return reasoning.removeprefix("<think>").strip(), answer.strip()


if __name__ == "__main__":
    args = parse_args()
    if args.temperature <= 0:
        raise ValueError("temperature 必须大于 0")
    setup_seed(args.seed)

    Logger("#" * 80, level="info")
    Logger("## 1. Teacher 生成响应数据", level="info")
    Logger("#" * 80, level="info")

    # 1. 设备、精度和路径
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.dtype = resolve_dtype(args.dtype, device)
    dtype = getattr(torch, args.dtype)
    autocast_ctx = nullcontext() if device.type == "cpu" else torch.amp.autocast("cuda", dtype=dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    response_path = args.seq_data_path or args.output_dir / "seq_distill.jsonl"
    response_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = response_path.with_name(f".{response_path.name}.raw.jsonl")
    complete_path = response_path.with_name(f".{response_path.name}.complete.json")

    # 2. 从原始数据提取 Prompt：每个 user 轮次对应一个 Prompt
    prompts = load_prompts(args.data_path, args.max_samples)
    if not prompts:
        raise ValueError(f"没有从 {args.data_path} 读取到问题")
    generation_complete = complete_path.exists() and response_path.exists()
    if generation_complete:
        metadata = json.loads(complete_path.read_text(encoding="utf-8"))
        if metadata.get("total_prompts") != len(prompts):
            raise ValueError("已有蒸馏数据使用了不同的 max_samples，请更换 seq_data_path")
    elif response_path.exists() and not raw_path.exists():
        # 兼容旧版直接写最终文件的断点，将其转成隐藏原始文件继续生成。
        response_path.replace(raw_path)

    completed = len(prompts) if generation_complete else 0
    if raw_path.exists() and not generation_complete:
        with raw_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                generated_sample = json.loads(line)
                conversations = generated_sample.get("conversations")
                if not conversations:
                    raise ValueError(
                        f"{raw_path} 第 {line_number} 行不是有效的 conversations 格式"
                    )
                if conversations[-1].get("role") != "assistant":
                    raise ValueError(
                        f"{raw_path} 第 {line_number} 行最后一条消息不是 assistant 回复"
                    )
                if completed >= len(prompts):
                    raise ValueError("响应数据行数多于输入 Prompt 数")
                if conversations[:-1] != prompts[completed]:
                    raise ValueError(
                        f"{raw_path} 第 {line_number} 行与当前输入数据中的 Prompt 不一致，"
                        "请更换 seq_data_path 后重新生成"
                    )
                completed += 1
    if completed > len(prompts):
        raise ValueError("响应数据行数多于输入问题数")
    if completed:
        Logger(f"发现已有 Teacher 响应: {completed}/{len(prompts)}", level="info")

    # 3. Teacher 对所有 Prompt 生成 response，保存为标准 SFT conversations JSONL
    remaining = prompts[completed:]
    if remaining:
        teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
        teacher_tokenizer.padding_side = "left"
        if teacher_tokenizer.pad_token_id is None:
            teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model_path,
            dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
        ).eval()
        if device.type == "cpu":
            teacher = teacher.to(device)

        progress = tqdm(
            total=len(prompts),
            initial=completed,
            desc="Teacher responses",
            unit="response",
            dynamic_ncols=True,
        )
        with raw_path.open("a", encoding="utf-8") as output_file:
            for start in range(0, len(remaining), args.response_batch_size):
                batch_prompts = remaining[start:start + args.response_batch_size]
                texts = [
                    teacher_tokenizer.apply_chat_template(
                        prompt,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for prompt in batch_prompts
                ]
                inputs = teacher_tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=args.max_prompt_length,
                ).to(teacher.device)
                with torch.inference_mode():
                    generated = teacher.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        pad_token_id=teacher_tokenizer.pad_token_id,
                        eos_token_id=teacher_tokenizer.eos_token_id,
                    )
                continuation_ids = generated[:, inputs.input_ids.shape[1]:]
                responses = teacher_tokenizer.batch_decode(
                    continuation_ids,
                    skip_special_tokens=True,
                )
                finished_flags = continuation_ids.eq(
                    teacher_tokenizer.eos_token_id
                ).any(dim=1).tolist()
                for prompt, response, finished in zip(batch_prompts, responses, finished_flags):
                    # 隐藏原始文件保留空占位用于断点续跑；最终文件不会保存空回复。
                    reasoning, answer = split_response(response) if finished else ("", "")
                    sample = {
                        "conversations": prompt + [{
                            "role": "assistant",
                            "reasoning_content": reasoning,
                            "content": answer,
                        }],
                    }
                    output_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    output_file.flush()
                # 一次更新整个 batch，避免把整批耗时错误显示成单条样本耗时。
                progress.update(len(responses))
        progress.close()
        del teacher, teacher_tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not generation_complete:
        # 原始文件必须与 Prompt 一一对应；合并到最终文件时只写入完整有效样本。
        with raw_path.open("r", encoding="utf-8") as file:
            generated_count = sum(1 for line in file if line.strip())
        if generated_count != len(prompts):
            raise RuntimeError(
                f"Teacher 响应数量不一致: prompts={len(prompts)}, responses={generated_count}"
            )

        temporary_path = response_path.with_suffix(response_path.suffix + ".tmp")
        valid_count = 0
        with raw_path.open("r", encoding="utf-8") as source_file, \
                temporary_path.open("w", encoding="utf-8") as output_file:
            for line in source_file:
                if not line.strip():
                    continue
                sample = json.loads(line)
                response = sample["conversations"][-1]
                if (response.get("content") or "").strip():
                    output_file.write(line)
                    valid_count += 1
        temporary_path.replace(response_path)
        complete_path.write_text(
            json.dumps(
                {"total_prompts": len(prompts), "valid_samples": valid_count},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        raw_path.unlink()
        metadata = {"total_prompts": len(prompts), "valid_samples": valid_count}

    Logger(
        f"Teacher 响应数据已完整: {response_path} "
        f"(有效 {metadata['valid_samples']}/{metadata['total_prompts']})",
        level="info",
    )
    if args.generate_only:
        raise SystemExit(0)

    Logger("#" * 80, level="info")
    Logger("## 2. Student 单卡序列级蒸馏", level="info")
    Logger("#" * 80, level="info")

    # 4. Student 使用中间文件进行监督训练
    tokenizer = AutoTokenizer.from_pretrained(args.student_model_path)
    student = MiniMindLlamaForCausalLM.from_pretrained(args.student_model_path).to(device).train()
    dataset = SeqDistillDataset(response_path, tokenizer, max_length=args.max_seq_len)
    Logger(
        f"有效蒸馏样本: {dataset.valid_samples}/{dataset.total_samples}",
        level="info",
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=SeqDistillCollator(tokenizer.pad_token_id), num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    optimizer = optim.AdamW(student.parameters(), lr=args.learning_rate)
    updates_per_epoch = math.ceil(len(loader) / args.accumulation_steps)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=updates_per_epoch * args.epochs,
        eta_min=args.learning_rate * 0.1,
    )

    wandb_run = None
    if args.use_wandb:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name="seq-distill-single", mode="offline")

    # 5. 使用 Teacher 响应监督 Student
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=len(loader) * args.epochs, dynamic_ncols=True)
    for epoch in range(args.epochs):
        tail_steps = len(loader) % args.accumulation_steps
        for step, (input_ids, labels) in enumerate(loader, 1):
            input_ids, labels = input_ids.to(device), labels.to(device)
            accumulation = tail_steps if tail_steps and step > len(loader) - tail_steps else args.accumulation_steps
            with autocast_ctx:
                outputs = student(input_ids, labels=labels)
                loss = (outputs.loss + outputs.aux_loss) / accumulation
            scaler.scale(loss).backward()
            if step % args.accumulation_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            progress.update(1)
            if step % args.log_interval == 0 or step == len(loader):
                log_loss = loss.item() * accumulation
                with tqdm.external_write_mode():
                    Logger(
                        f"Epoch [{epoch + 1}/{args.epochs}] Step [{step}/{len(loader)}] "
                        f"loss={log_loss:.4f} lr={optimizer.param_groups[0]['lr']:.8f}", level="train"
                    )
                if wandb_run:
                    wandb_run.log(
                        {"loss": log_loss, "learning_rate": optimizer.param_groups[0]["lr"], "epoch": epoch + 1})
    progress.close()

    Logger("#" * 80, level="info")
    Logger("## 3. 保存蒸馏模型", level="info")
    Logger("#" * 80, level="info")

    # 6. 保存 Student
    student.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    Logger(f"模型已保存到 {args.output_dir}", level="save")
    if wandb_run:
        wandb_run.finish()
