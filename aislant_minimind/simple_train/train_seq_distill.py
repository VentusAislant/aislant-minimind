"""MiniMind 多卡 Sequence Distillation（读取 Teacher 生成序列训练 Student）。"""

import argparse
import gc
import json
import math
import os
import sys
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

# 使用 python xxx/train_seq_distill.py 直接运行时，补充当前模块所属的包。
__package__ = "aislant_minimind.simple_train"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist
from torch import optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..dataset.lm_dataset import SeqDistillCollator, SeqDistillDataset
from ..model.modeling_minimind_llama import MiniMindLlamaForCausalLM
from .train_seq_distill_single import load_prompts, split_response
from .utils import Logger, resolve_dtype, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Aislant MiniMind Sequence Distillation（支持多卡）")
    parser.add_argument("--teacher_model_path", type=str, required=True, help="Teacher 模型目录")
    parser.add_argument("--student_model_path", type=str, required=True, help="学生模型 Hugging Face 目录")
    parser.add_argument("--data_path", type=Path, required=True, help="用于提取 Prompt 的原始 JSONL")
    parser.add_argument("--seq_data_path", type=Path, required=True, help="Teacher 响应中间文件")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/simple_seq_distill"))

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--response_batch_size", type=int, default=1)
    parser.add_argument("--max_prompt_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--max_seq_len", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32, help="每张卡的 batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--num_workers", type=int, default=8, help="每个进程的 worker 数")
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="Aislant-MiniMind-Distillation")
    return parser.parse_args()


def init_distributed():
    """初始化分布式环境；没用 torchrun 启动时自动退化为单卡。"""
    if "RANK" not in os.environ:
        return False, 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    # rank 0 会先独自执行耗时较长的 Teacher 生成，其他 rank 需要等待。
    # 默认 10 分钟超时不够，这里允许最长等待 7 天。
    dist.init_process_group(backend=backend, timeout=timedelta(days=7))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def rank_range(total, rank, world_size):
    """把连续的 Prompt 均分给各 rank，例如 10000/2 -> [0,5000)、[5000,10000)。"""
    return total * rank // world_size, total * (rank + 1) // world_size


def shard_path(data_path, rank):
    """生成中断时保留的隐藏分片文件路径。"""
    return data_path.with_name(f".{data_path.name}.rank{rank}.jsonl")


def completion_path(data_path):
    """记录全部 Prompt 已尝试完成，避免过滤后因样本变少而被误判为未完成。"""
    return data_path.with_name(f".{data_path.name}.complete.json")


def validate_seq_file(path, prompts, start_index=0, expected_count=None):
    """检查响应文件与对应 Prompt 是否逐条一致，并返回有效样本数。"""
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            sample = json.loads(line)
            conversations = sample.get("conversations")
            prompt_index = start_index + count
            if (
                not conversations
                or conversations[-1].get("role") != "assistant"
                or prompt_index >= len(prompts)
                or conversations[:-1] != prompts[prompt_index]
            ):
                raise ValueError(f"{path} 第 {line_number} 行与 Prompt 不一致")
            count += 1
    if expected_count is not None and count > expected_count:
        raise ValueError(f"{path} 响应数量 {count} 超过分片大小 {expected_count}")
    return count


if __name__ == "__main__":
    """
    从项目根目录运行（4 卡示例）：

    torchrun --nproc_per_node=4 -m aislant_minimind.simple_train.train_seq_distill \
        --teacher_model_path model_weights/DeepSeek-R1-Distill-Qwen-1.5B \
        --student_model_path outputs/simple_full_sft \
        --data_path data/sft_t2t_mini.jsonl \
        --seq_data_path outputs/seq_distill_data/deepseek_qwen_1_5b.jsonl \
        --output_dir outputs/simple_seq_distill
    """
    args = parse_args()
    if args.temperature <= 0:
        raise ValueError("temperature 必须大于 0")

    # 0. 分布式初始化
    ddp, rank, local_rank, world_size = init_distributed()
    is_main = rank == 0
    setup_seed(args.seed + rank)

    # 1. 设备与混合精度
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    args.dtype = resolve_dtype(args.dtype, device)
    dtype = getattr(torch, args.dtype)
    autocast_ctx = nullcontext() if device.type == "cpu" else torch.amp.autocast("cuda", dtype=dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    # 2. 每个 rank 在自己的 GPU 上加载 Teacher，并生成一段连续的 Prompt。
    if is_main:
        Logger("#" * 80, level="info")
        Logger("## 1. Teacher 多卡生成响应数据", level="info")
        Logger("#" * 80, level="info")

    args.seq_data_path.parent.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.data_path, args.max_samples)
    if not prompts:
        raise ValueError(f"没有从 {args.data_path} 读取到问题")

    ranges = [rank_range(len(prompts), current_rank, world_size) for current_rank in range(world_size)]
    shard_paths = [shard_path(args.seq_data_path, current_rank) for current_rank in range(world_size)]
    complete_path = completion_path(args.seq_data_path)

    # 兼容之前单卡生成的部分最终文件：首次切换多卡时把已有响应迁移到对应分片。
    generation_complete = False
    if is_main:
        if complete_path.exists() and args.seq_data_path.exists():
            metadata = json.loads(complete_path.read_text(encoding="utf-8"))
            if metadata.get("total_prompts") != len(prompts):
                raise ValueError(
                    "已有蒸馏数据使用了不同的 max_samples，请更换 seq_data_path"
                )
            generation_complete = True

        final_count = 0 if generation_complete else validate_seq_file(args.seq_data_path, prompts)
        if final_count and not any(path.exists() for path in shard_paths):
            shard_files = [path.open("w", encoding="utf-8") for path in shard_paths]
            try:
                with args.seq_data_path.open("r", encoding="utf-8") as source_file:
                    prompt_index = 0
                    for line in source_file:
                        if not line.strip():
                            continue
                        owner = min(
                            current_rank
                            for current_rank, (_, end) in enumerate(ranges)
                            if prompt_index < end
                        )
                        shard_files[owner].write(line)
                        prompt_index += 1
            finally:
                for file in shard_files:
                    file.close()

    complete_flag = torch.tensor([int(generation_complete)], device=device)
    if ddp:
        dist.broadcast(complete_flag, src=0)
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)
    generation_complete = bool(complete_flag.item())

    if not generation_complete:
        range_start, range_end = ranges[rank]
        rank_prompts = prompts[range_start:range_end]
        rank_shard = shard_paths[rank]
        rank_shard.touch(exist_ok=True)
        completed = validate_seq_file(
            rank_shard,
            prompts,
            start_index=range_start,
            expected_count=len(rank_prompts),
        )
        Logger(
            f"Rank {rank}: Prompt [{range_start}, {range_end}), "
            f"已有 {completed}/{len(rank_prompts)}",
            level="info",
        )

        remaining = rank_prompts[completed:]
        if remaining:
            teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
            teacher_tokenizer.padding_side = "left"
            if teacher_tokenizer.pad_token_id is None:
                teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
            teacher = AutoModelForCausalLM.from_pretrained(
                args.teacher_model_path,
                dtype=dtype,
            ).to(device).eval()

            progress = tqdm(
                total=len(rank_prompts),
                initial=completed,
                desc=f"Teacher rank {rank}",
                unit="response",
                position=rank,
                dynamic_ncols=True,
            )
            with rank_shard.open("a", encoding="utf-8") as output_file:
                for batch_start in range(0, len(remaining), args.response_batch_size):
                    batch_prompts = remaining[batch_start:batch_start + args.response_batch_size]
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
                    ).to(device)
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
                        # 没有自然生成 EOS 的回复属于长度截断样本，保留空占位以维持索引对齐。
                        reasoning, answer = split_response(response) if finished else ("", "")
                        sample = {
                            "conversations": prompt + [{
                                "role": "assistant",
                                "reasoning_content": reasoning,
                                "content": answer,
                            }]
                        }
                        output_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        output_file.flush()
                    progress.update(len(responses))
            progress.close()
            del teacher, teacher_tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if ddp:
            dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

        # rank 0 按 rank 顺序合并连续分片，因此最终顺序与原始 Prompt 完全一致。
        if is_main:
            temporary_path = args.seq_data_path.with_suffix(args.seq_data_path.suffix + ".tmp")
            valid_count = 0
            with temporary_path.open("w", encoding="utf-8") as output_file:
                for current_rank, path in enumerate(shard_paths):
                    start, end = ranges[current_rank]
                    count = validate_seq_file(
                        path,
                        prompts,
                        start_index=start,
                        expected_count=end - start,
                    )
                    if count != end - start:
                        raise RuntimeError(
                            f"Rank {current_rank} 响应不完整: {count}/{end - start}"
                        )
                    with path.open("r", encoding="utf-8") as shard_file:
                        for line in shard_file:
                            if not line.strip():
                                continue
                            sample = json.loads(line)
                            response = sample["conversations"][-1]
                            if (response.get("content") or "").strip():
                                output_file.write(line)
                                valid_count += 1
            temporary_path.replace(args.seq_data_path)
            complete_path.write_text(
                json.dumps(
                    {"total_prompts": len(prompts), "valid_samples": valid_count},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            for path in shard_paths:
                path.unlink()

        if ddp:
            dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    if is_main:
        metadata = json.loads(complete_path.read_text(encoding="utf-8"))
        Logger(
            f"Teacher 响应数据已完整: {args.seq_data_path} "
            f"(有效 {metadata['valid_samples']}/{metadata['total_prompts']})",
            level="info",
        )

    if is_main:
        Logger("#" * 80, level="info")
        Logger("## 2. Student 多卡序列级蒸馏", level="info")
        Logger("#" * 80, level="info")

    # 3. 加载 Student 和 tokenizer；Teacher 已经在数据生成阶段完成推理
    tokenizer = AutoTokenizer.from_pretrained(args.student_model_path)
    student = MiniMindLlamaForCausalLM.from_pretrained(args.student_model_path).to(device).train()

    if is_main:
        Logger(f"Student Params: {sum(p.numel() for p in student.parameters()) / 1e6:.3f}M", level="info")

    raw_student = student
    if ddp:
        student = DDP(student, device_ids=[local_rank] if device.type == "cuda" else None)

    # 4. 数据、优化器与学习率
    dataset = SeqDistillDataset(args.seq_data_path, tokenizer, max_length=args.max_seq_len)
    collator = SeqDistillCollator(tokenizer.pad_token_id)
    if is_main:
        Logger(
            f"有效蒸馏样本: {dataset.valid_samples}/{dataset.total_samples}",
            level="info",
        )
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed,
    ) if ddp else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    optimizer = optim.AdamW(student.parameters(), lr=args.learning_rate)
    updates_per_epoch = math.ceil(len(loader) / args.accumulation_steps)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=updates_per_epoch * args.epochs,
        eta_min=args.learning_rate * 0.1,
    )

    wandb_run = None
    if args.use_wandb and is_main:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=f"seq-distill-ddp-{world_size}gpu",
            mode="offline",
        )
        Logger(f"W&B offline 日志目录: {wandb_run.dir}", level="wandb")

    # 5. 蒸馏训练
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=len(loader) * args.epochs, disable=not is_main, dynamic_ncols=True)
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        tail_steps = len(loader) % args.accumulation_steps

        for step, (input_ids, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            accumulation = args.accumulation_steps
            if tail_steps and step > len(loader) - tail_steps:
                accumulation = tail_steps
            is_update = step % args.accumulation_steps == 0 or step == len(loader)

            sync_ctx = student.no_sync() if (ddp and not is_update) else nullcontext()
            with sync_ctx:
                with autocast_ctx:
                    student_outputs = student(input_ids, labels=labels)
                    loss = (student_outputs.loss + student_outputs.aux_loss) / accumulation

                scaler.scale(loss).backward()

            if is_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if is_main:
                progress.update(1)

            if step % args.log_interval == 0 or step == len(loader):
                log_loss = loss.detach() * accumulation
                if ddp:
                    dist.all_reduce(log_loss, op=dist.ReduceOp.AVG)
                if is_main:
                    with tqdm.external_write_mode():
                        Logger(
                            f"Epoch [{epoch + 1}/{args.epochs}] Step [{step}/{len(loader)}] "
                            f"loss={log_loss.item():.4f} "
                            f"lr={optimizer.param_groups[0]['lr']:.8f}",
                            level="train",
                        )
                    if wandb_run:
                        wandb_run.log({
                            "loss": log_loss.item(),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "epoch": epoch + 1,
                        })
    progress.close()

    # 6. 保存蒸馏后的完整 Student 模型
    if ddp:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)
    if is_main:
        Logger("#" * 80, level="info")
        Logger("## 3. 保存蒸馏模型", level="info")
        Logger("#" * 80, level="info")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        raw_student.save_pretrained(args.output_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.output_dir)
        Logger(f"模型已保存到 {args.output_dir}", level="save")
        if wandb_run:
            wandb_run.finish()

    if ddp:
        dist.destroy_process_group()
