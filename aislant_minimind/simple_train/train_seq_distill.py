"""MiniMind 多卡 Sequence Distillation（读取 Teacher 生成序列训练 Student）。"""

import argparse
import gc
import json
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path

# 使用 python xxx/train_seq_distill.py 直接运行时，补充当前模块所属的包。
__package__ = "aislant_minimind.simple_train"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround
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
from .train_seq_distill_single import extract_prompts, split_response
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
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--max_seq_len", type=int, default=340)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=32, help="每张卡的 batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-6)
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
    dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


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

    # 2. rank 0 使用 Teacher 生成响应，其他 rank 在 barrier 等待。
    if is_main:
        Logger("#" * 80, level="info")
        Logger("## 1. Teacher 生成响应数据", level="info")
        Logger("#" * 80, level="info")

        args.seq_data_path.parent.mkdir(parents=True, exist_ok=True)
        source_samples = datasets.load_dataset(
            "json", data_files=str(args.data_path), split="train"
        )
        prompts = []
        for sample in source_samples:
            prompts.extend(extract_prompts(sample))
            if args.max_samples is not None and len(prompts) >= args.max_samples:
                prompts = prompts[:args.max_samples]
                break
        if not prompts:
            raise ValueError(f"没有从 {args.data_path} 读取到问题")

        completed = 0
        if args.seq_data_path.exists():
            with args.seq_data_path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    generated_sample = json.loads(line)
                    conversations = generated_sample.get("conversations")
                    if not conversations or conversations[-1].get("role") != "assistant":
                        raise ValueError(
                            f"{args.seq_data_path} 第 {line_number} 行不是有效的蒸馏样本"
                        )
                    if completed >= len(prompts) or conversations[:-1] != prompts[completed]:
                        raise ValueError(
                            f"{args.seq_data_path} 第 {line_number} 行与当前 Prompt 不一致，"
                            "请更换 seq_data_path 后重新生成"
                        )
                    completed += 1
        if completed:
            Logger(f"发现已有 Teacher 响应: {completed}/{len(prompts)}", level="info")

        remaining = prompts[completed:]
        if remaining:
            teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
            teacher_tokenizer.padding_side = "left"
            if teacher_tokenizer.pad_token_id is None:
                teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
            teacher = AutoModelForCausalLM.from_pretrained(
                args.teacher_model_path,
                torch_dtype=dtype,
            ).to(device).eval()

            progress = tqdm(total=len(remaining), desc="Teacher responses", dynamic_ncols=True)
            with args.seq_data_path.open("a", encoding="utf-8") as output_file:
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
                    responses = teacher_tokenizer.batch_decode(
                        generated[:, inputs.input_ids.shape[1]:],
                        skip_special_tokens=True,
                    )
                    for prompt, response in zip(batch_prompts, responses):
                        reasoning, answer = split_response(response)
                        sample = {
                            "conversations": prompt + [{
                                "role": "assistant",
                                "reasoning_content": reasoning,
                                "content": answer,
                            }]
                        }
                        output_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        output_file.flush()
                        progress.update(1)
            progress.close()
            del teacher, teacher_tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with args.seq_data_path.open("r", encoding="utf-8") as file:
            generated_count = sum(1 for line in file if line.strip())
        if generated_count != len(prompts):
            raise RuntimeError(
                f"Teacher 响应数量不一致: prompts={len(prompts)}, responses={generated_count}"
            )
        Logger(
            f"Teacher 响应数据已完整: {args.seq_data_path} "
            f"({generated_count}/{len(prompts)})",
            level="info",
        )

    if ddp:
        dist.barrier()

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
        dist.barrier()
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
