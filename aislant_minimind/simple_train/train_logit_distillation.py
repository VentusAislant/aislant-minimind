"""MiniMind 多卡 Logit Distillation（白盒蒸馏，DDP）。"""

import argparse
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path

__package__ = "aislant_minimind.simple_train"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import datasets  # noqa: F401
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..dataset.lm_dataset import SFTCollator, SFTDataset
from ..model.modeling_minimind_llama import MiniMindLlamaForCausalLM
from .utils import Logger, resolve_dtype, setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Aislant MiniMind Logit Distillation（支持多卡）")
    parser.add_argument("--student_model_path", required=True)
    parser.add_argument("--teacher_model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/simple_logit_distillation"))
    parser.add_argument("--max_seq_len", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="Aislant-MiniMind-Logits-Distillation")
    return parser.parse_args()


def init_distributed():
    if "RANK" not in os.environ:
        return False, 0, 0, 1
    rank, local_rank, world_size = map(int, (
        os.environ["RANK"], os.environ["LOCAL_RANK"], os.environ["WORLD_SIZE"]
    ))
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def distillation_loss(student_logits, teacher_logits, temperature):
    if student_logits.numel() == 0:
        return student_logits.sum()
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * temperature ** 2


if __name__ == "__main__":
    args = parse_args()
    if not 0 <= args.alpha <= 1 or args.temperature <= 0:
        raise ValueError("alpha 必须在 [0,1]，temperature 必须大于 0")
    ddp, rank, local_rank, world_size = init_distributed()
    is_main = rank == 0
    setup_seed(args.seed + rank)

    # 1. 设备与混合精度
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    args.dtype = resolve_dtype(args.dtype, device)
    dtype = getattr(torch, args.dtype)
    autocast_ctx = nullcontext() if device.type == "cpu" else torch.amp.autocast("cuda", dtype=dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    # 2. Student、Teacher 与相同 tokenizer；每个进程各持有一份 Teacher
    tokenizer = AutoTokenizer.from_pretrained(args.student_model_path)
    student = MiniMindLlamaForCausalLM.from_pretrained(args.student_model_path).to(device).train()
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_model_path).to(device).eval()
    teacher.requires_grad_(False)
    if student.config.vocab_size != teacher.config.vocab_size:
        raise ValueError("Logits 蒸馏要求 Student 与 Teacher 的词表和 token ID 映射完全一致")
    raw_student = student
    if ddp:
        student = DDP(student, device_ids=[local_rank] if device.type == "cuda" else None)

    # 3. 数据、优化器与学习率
    dataset = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    sampler = DistributedSampler(dataset, world_size, rank, shuffle=True, seed=args.seed) if ddp else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        collate_fn=SFTCollator(tokenizer.pad_token_id), num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    optimizer = optim.AdamW(student.parameters(), lr=args.learning_rate)
    updates_per_epoch = math.ceil(len(loader) / args.accumulation_steps)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=updates_per_epoch * args.epochs,
        eta_min=args.learning_rate * 0.1,
    )
    wandb_run = None
    if args.use_wandb and is_main:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=f"logits-distillation-{world_size}gpu", mode="offline")

    # 4. CE + KL 蒸馏训练
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=len(loader) * args.epochs, disable=not is_main, dynamic_ncols=True)
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        tail_steps = len(loader) % args.accumulation_steps
        for step, (input_ids, labels) in enumerate(loader, 1):
            input_ids, labels = input_ids.to(device), labels.to(device)
            valid_tokens = labels[..., 1:].ne(-100)
            accumulation = tail_steps if tail_steps and step > len(loader) - tail_steps else args.accumulation_steps
            is_update = step % args.accumulation_steps == 0 or step == len(loader)
            sync_ctx = student.no_sync() if ddp and not is_update else nullcontext()
            with sync_ctx:
                with autocast_ctx:
                    student_outputs = student(input_ids, labels=labels)
                    student_logits = student_outputs.logits[..., :-1, :]
                    with torch.no_grad():
                        teacher_logits = teacher(input_ids).logits[..., :-1, :]
                    soft_loss = distillation_loss(
                        student_logits[valid_tokens], teacher_logits[valid_tokens], args.temperature
                    )
                    hard_loss = student_outputs.loss + student_outputs.aux_loss
                    loss = (args.alpha * hard_loss + (1 - args.alpha) * soft_loss) / accumulation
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
                values = torch.stack((loss.detach() * accumulation, hard_loss.detach(), soft_loss.detach()))
                if ddp:
                    dist.all_reduce(values, op=dist.ReduceOp.AVG)
                if is_main:
                    with tqdm.external_write_mode():
                        Logger(
                            f"Epoch [{epoch + 1}/{args.epochs}] Step [{step}/{len(loader)}] "
                            f"loss={values[0].item():.4f} hard={values[1].item():.4f} "
                            f"soft={values[2].item():.4f} lr={optimizer.param_groups[0]['lr']:.8f}", level="train"
                        )
                    if wandb_run:
                        wandb_run.log(
                            {"loss": values[0].item(), "hard_loss": values[1].item(), "soft_loss": values[2].item(),
                             "epoch": epoch + 1})
    progress.close()

    # 5. 保存 Student
    if ddp:
        dist.barrier()
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        raw_student.save_pretrained(args.output_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.output_dir)
        Logger(f"模型已保存到 {args.output_dir}", level="save")
        if wandb_run:
            wandb_run.finish()
    if ddp:
        dist.destroy_process_group()
