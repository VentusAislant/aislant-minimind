"""MiniMind 单卡 PPO。"""

import os
import sys
from pathlib import Path

__package__ = "aislant_minimind.simple_train"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import math
import re
import warnings
import torch
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from ..model.modeling_minimind_llama import MiniMindLlamaConfig as MiniMindConfig, MiniMindLlamaForCausalLM as MiniMindForCausalLM
from ..dataset.lm_dataset import RLAIFDataset
from .utils import Logger, is_main_process, init_distributed_mode, setup_seed, SkipBatchSampler, LMForRewardModel
from .rollout_engine import create_rollout_engine

warnings.filterwarnings('ignore')


def rep_penalty(text, n=3, cap=0.5):
    toks = re.findall(r"\w+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0


# 自定义的Critic模型，继承自MiniMindLM
class CriticModel(MiniMindForCausalLM):
    def __init__(self, params):
        super().__init__(params)
        # lm_head 不参与 forward，仅靠 tie_word_embeddings 与 embed_tokens 共享权重，解绑后 DDP 会报未使用参数
        self.value_head = nn.Linear(params.hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        # 使用基础模型获取隐藏状态
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        # MiniMindLlamaModel 已经在返回前执行最终 RMSNorm，无需再次归一化。
        hidden_states = outputs[0]
        # 使用value_head获取价值估计
        values = self.value_head(hidden_states).squeeze(-1)
        return values


def calculate_rewards(prompts, responses, reward_model):
    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []
        for i, (prompt, response) in enumerate(zip(prompts, responses)):
            pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
            matches = re.findall(pattern, prompt, re.DOTALL)
            messages = [{"role": role, "content": content.strip()} for role, content in matches]
            answer = response
            rewards[i] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
            if '</think>' in response:
                thinking_content, answer_content = response.split('</think>', 1)
                rewards[i] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
                rewards[i] += 0.25 if response.count('</think>') == 1 else -0.25
                answer = answer_content.strip()
            rewards[i] -= rep_penalty(answer)

            score = reward_model.get_score(messages, answer)
            reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores

    return rewards


if __name__ == "__main__":
    if "RANK" in os.environ:
        raise RuntimeError("单卡入口不能使用 torchrun，请直接使用 python -m 启动")
    parser = argparse.ArgumentParser(description="MiniMind PPO (Proximal Policy Optimization)")
    parser.add_argument("--model_path", type=str, required=True, help="SFT 模型 Hugging Face 目录")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/simple_ppo_single"))
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="Actor学习率")
    parser.add_argument("--critic_learning_rate", type=float, default=5e-7, help="Critic学习率")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--policy_sync_interval", type=int, default=10, help="SGLang rollout 模型权重同步间隔")
    parser.add_argument('--max_seq_len', default=768, type=int, help="Prompt最大长度")
    parser.add_argument("--max_gen_len", type=int, default=1024, help="生成的最大长度")
    parser.add_argument("--data_path", type=str, required=True, help="RLAIF 数据路径")
    parser.add_argument("--clip_epsilon", type=float, default=0.2, help="PPO裁剪参数")
    parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function系数")
    parser.add_argument("--kl_coef", type=float, default=0.02, help="KL散度惩罚系数")
    parser.add_argument("--gamma", type=float, default=1.0, help="GAE折扣因子")
    parser.add_argument("--lam", type=float, default=0.95, help="GAE lambda参数")
    parser.add_argument("--cliprange_value", type=float, default=0.2, help="Value function裁剪范围")
    parser.add_argument("--ppo_update_iters", type=int, default=2, help="同一批rollout重复更新次数")
    parser.add_argument("--early_stop_kl", type=float, default=0.25, help="PPO early stop 的 KL 阈值")
    parser.add_argument("--mini_batch_size", type=int, default=2, help="PPO每次更新的minibatch大小")
    parser.add_argument("--reward_model_path", type=str, required=True, help="Reward 模型目录")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-PPO", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--debug_mode", action="store_true", help="是否打印训练调试采样")
    parser.add_argument("--debug_interval", type=int, default=20, help="debug模式下每隔多少step打印一次采样")
    parser.add_argument("--debug_log_ratio", action="store_true", help="打印首轮首个minibatch的log_ratio差异量级，用于核查ratio≈1是否成立")
    parser.add_argument("--thinking_ratio", type=float, default=0.9, help="按概率开启thinking（0.0~1.0）")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout引擎类型")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8998", help="SGLang服务器URL")
    parser.add_argument("--sglang_model_path", type=str, default="../model", help="SGLang tokenizer路径")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_ppo", help="SGLang共享存储路径")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    args.device = f"cuda:{local_rank}" if torch.cuda.is_available() and dist.is_initialized() else ("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    ckp_data = None

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import wandb
        wandb_run_name = f"MiniMind-PPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, mode="offline")

    # ========== 5. 初始化模型和数据 ==========
    # Actor模型
    actor_model = MiniMindForCausalLM.from_pretrained(args.model_path).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    lm_config = actor_model.config
    ref_model = MiniMindForCausalLM.from_pretrained(args.model_path).to(args.device)
    ref_model = ref_model.eval().requires_grad_(False)
    critic_model = CriticModel(lm_config)
    critic_model.load_state_dict(actor_model.state_dict(), strict=False)
    critic_model = critic_model.to(args.device)
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=torch.float16)
    # Rollout引擎
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=actor_model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=(args.max_seq_len + args.max_gen_len), thinking_ratio=args.thinking_ratio)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    actor_optimizer = optim.AdamW(actor_model.parameters(), lr=args.learning_rate)
    critic_optimizer = optim.AdamW(critic_model.parameters(), lr=args.critic_learning_rate)
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    mb_factor = max(1, math.ceil(args.batch_size / args.mini_batch_size))
    total_optimizer_steps = math.ceil(iters * args.epochs * args.ppo_update_iters * mb_factor / args.accumulation_steps)
    actor_scheduler = CosineAnnealingLR(actor_optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)
    critic_scheduler = CosineAnnealingLR(critic_optimizer, T_max=total_optimizer_steps, eta_min=args.critic_learning_rate / 10)

    start_epoch, start_step = 0, 0
    if ckp_data:
        actor_model.load_state_dict(ckp_data['model'])
        critic_model.load_state_dict(ckp_data['critic_model'])
        actor_optimizer.load_state_dict(ckp_data['optimizer'])
        critic_optimizer.load_state_dict(ckp_data['critic_optimizer'])
        actor_scheduler.load_state_dict(ckp_data['scheduler'])
        critic_scheduler.load_state_dict(ckp_data['critic_scheduler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        actor_model = torch.compile(actor_model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        # freqs_cos/freqs_sin 各 rank 由 config 确定性算出，默认每步广播一次纯属浪费
        actor_model = DistributedDataParallel(actor_model, device_ids=[local_rank], broadcast_buffers=False)
        critic_model = DistributedDataParallel(critic_model, device_ids=[local_rank], broadcast_buffers=False)
    if args.rollout_engine == "sglang":
        rollout_engine.update_policy(actor_model)

    # ========== 8. 开始训练 ==========
    progress = tqdm(total=iters * args.epochs, dynamic_ncols=True)
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
        iters = len(loader) + skip
        start_at = start_step if skip > 0 else 0
        actor_model.train()
        critic_model.train()
        grad_accum_step = 0

        for step, batch in enumerate(loader, start=start_at + 1):
            prompts = batch["prompt"]  # list[str], length B
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_len,
                            padding_side="left").to(args.device)  # input_ids: [B, P], attention_mask: [B, P]

            rollout_result = rollout_engine.rollout(
                prompt_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                num_generations=1,
                max_new_tokens=args.max_gen_len,
                temperature=0.8,
            )
            gen_out = rollout_result.output_ids
            completion_ids = rollout_result.completion_ids
            prompt_lens = rollout_result.prompt_lens.to(args.device)
            responses_text = rollout_result.completions
            old_resp_logp = rollout_result.per_token_logps.to(args.device)
            rewards = calculate_rewards(prompts, responses_text, reward_model)  # [B]

            if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
                for i in range(len(prompts)):
                    Logger(f"[DEBUG] step={step}, sample[{i}]")
                    Logger('-'*100)
                    Logger(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                    Logger(prompts[i])
                    Logger(f"{'=' * 31} [DEBUG] sample[{i}] CONTEXT_END {'=' * 31}")
                    Logger(f"[DEBUG] prompt_len={prompt_lens[i].item()}, response_len={len(responses_text[i])}")
                    Logger(f"{'=' * 28} [DEBUG] sample[{i}] RESPONSE_BEGIN {'=' * 28}")
                    Logger(responses_text[i])
                    Logger(f"{'=' * 29} [DEBUG] sample[{i}] RESPONSE_END {'=' * 29}")
                    Logger(f"[DEBUG] reward={rewards[i].item():.4f}")
                    Logger('='*100)

            full_mask = (gen_out != tokenizer.pad_token_id).long()  # [B, P+R]
            labels = gen_out[:, 1:].clone()  # [B, P+R-1]
            B = len(prompts)
            resp_labels = completion_ids
            resp_idx = torch.arange(resp_labels.size(1), device=gen_out.device).unsqueeze(0)
            logp_pos = prompt_lens.unsqueeze(1) - 1 + resp_idx
            resp_pad_mask = rollout_result.completion_mask.to(args.device).bool()
            full_mask.scatter_(1, logp_pos + 1, resp_pad_mask.to(full_mask.dtype))
            resp_lengths = resp_pad_mask.sum(dim=1); valid_resp = resp_lengths > 0; eos_mask = resp_labels.eq(tokenizer.eos_token_id) & resp_pad_mask
            has_eos = eos_mask.any(dim=1); eos_pos = torch.argmax(eos_mask.int(), dim=1)
            resp_lengths = torch.where(has_eos, eos_pos + 1, resp_lengths).long().clamp(min=1)
            resp_policy_mask = ((resp_idx < resp_lengths.unsqueeze(1)) & resp_pad_mask).float()
            resp_value_mask = resp_policy_mask.clone()

            with torch.no_grad():  # Rollout阶段只需推理获取old_logp和old_values，切断梯度省显存
                critic_for_rollout = critic_model.module if isinstance(critic_model, DistributedDataParallel) else critic_model
                values_seq = critic_for_rollout(input_ids=gen_out, attention_mask=full_mask)
                old_resp_values = values_seq.gather(1, logp_pos) * resp_value_mask

                ref_resp_logp = F.log_softmax(ref_model(input_ids=gen_out, attention_mask=full_mask).logits[:, :-1], dim=-1).gather(2, labels.unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)
                token_rewards = torch.zeros_like(old_resp_logp)
                last_idx = resp_lengths - 1  # [B]
                token_rewards[torch.arange(B, device=args.device)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]  # 末尾加外部奖励

                gen_len = old_resp_values.size(1); lastgaelam = torch.zeros(B, device=args.device); advs_rev = []
                for t in reversed(range(gen_len)):
                    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
                    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam
                    advs_rev.append(lastgaelam)
                advantages = torch.stack(advs_rev[::-1], dim=1)  # [B, R]
                returns = advantages + old_resp_values  # [B, R]

                adv_mean = (advantages * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
                adv_var = ((advantages - adv_mean) ** 2 * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
                advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask

            mb_size = max(1, min(args.mini_batch_size, B))
            stop_ppo = False
            policy_loss_sum = 0.0
            value_loss_sum = 0.0
            kl_sum = 0.0
            kl_ref_sum = 0.0
            clipfrac_sum = 0.0
            aux_loss_sum = 0.0
            log_count = 0
            for ppo_epoch in range(args.ppo_update_iters):
                if stop_ppo:
                    break
                b_inds = torch.randperm(B, device=args.device)
                for i in range(0, B, mb_size):
                    inds = b_inds[i:i + mb_size]

                    mb_values_seq = critic_model(input_ids=gen_out[inds], attention_mask=full_mask[inds])
                    mb_resp_values = mb_values_seq.gather(1, logp_pos[inds])

                    with autocast_ctx:
                        res = actor_model(input_ids=gen_out[inds], attention_mask=full_mask[inds])
                        aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                        mb_resp_logp = F.log_softmax(res.logits[:, :-1], dim=-1).gather(2, labels[inds].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos[inds])

                    log_ratio = mb_resp_logp - old_resp_logp[inds]

                    # 可开关的诊断：观察首轮首个 minibatch 的 mb 与 old logp 差异。
                    if args.debug_log_ratio and ppo_epoch == 0 and i == 0 and is_main_process():
                        _lr = log_ratio.detach()
                        _m = resp_policy_mask[inds].bool()
                        if _m.any():
                            _lrv = _lr[_m]
                            Logger(f"[DBG log_ratio] step={step} max|lr|={_lrv.abs().max().item():.6e} "
                                   f"mean|lr|={_lrv.abs().mean().item():.6e} "
                                   f"ratio_max={torch.exp(_lrv).max().item():.6f} "
                                   f"ratio_min={torch.exp(_lrv).min().item():.6f} "
                                   f"dropout={getattr(lm_config, 'dropout', None)} "
                                   f"training={actor_model.training}")
                    approx_kl = (0.5 * (log_ratio ** 2) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)

                    # 同步各卡的 approx_kl，防止某卡 break 而其它卡继续导致 DDP 死锁
                    approx_kl_val = approx_kl.detach().clone()
                    if dist.is_initialized():
                        dist.all_reduce(approx_kl_val, op=dist.ReduceOp.AVG)

                    if approx_kl_val > args.early_stop_kl:
                        stop_ppo = True

                    ratio = torch.exp(log_ratio)
                    clipfrac = ((((ratio - 1.0).abs() > args.clip_epsilon).float() * resp_policy_mask[inds]).sum()
                                / resp_policy_mask[inds].sum().clamp(min=1))
                    kl_ref_penalty = ((torch.exp(ref_resp_logp[inds] - mb_resp_logp) - (ref_resp_logp[inds] - mb_resp_logp) - 1.0)
                                      * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
                    policy_loss = ((torch.max(-advantages[inds] * ratio,
                                              -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon))
                                   * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
                                   + args.kl_coef * kl_ref_penalty)
                    value_loss = 0.5 * (torch.max((mb_resp_values - returns[inds]) ** 2,
                                                  (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value,
                                                               old_resp_values[inds] + args.cliprange_value) - returns[inds]) ** 2)
                                        * resp_value_mask[inds]).sum() / resp_value_mask[inds].sum().clamp(min=1)

                    kl = approx_kl_val
                    kl_ref = kl_ref_penalty.detach()

                    # 早停时必须保证 forward-backward 闭环，故只截断 loss 不中断 DDP 通信
                    if stop_ppo:
                        loss = (policy_loss + args.vf_coef * value_loss + aux_loss) * 0.0
                    else:
                        loss = (policy_loss + args.vf_coef * value_loss + aux_loss) / args.accumulation_steps

                    loss.backward()

                    policy_loss_sum += policy_loss.item()
                    value_loss_sum += value_loss.item()
                    kl_sum += kl.item()
                    kl_ref_sum += kl_ref.item()
                    clipfrac_sum += clipfrac.item()
                    aux_loss_sum += aux_loss.item()
                    log_count += 1

                    grad_accum_step += 1

                    if grad_accum_step % args.accumulation_steps == 0:
                        clip_grad_norm_(actor_model.parameters(), args.grad_clip)
                        clip_grad_norm_(critic_model.parameters(), args.grad_clip)
                        actor_optimizer.step()
                        critic_optimizer.step()
                        actor_scheduler.step()
                        critic_scheduler.step()
                        actor_optimizer.zero_grad()
                        critic_optimizer.zero_grad()

            if grad_accum_step % args.accumulation_steps != 0:
                clip_grad_norm_(actor_model.parameters(), args.grad_clip)
                clip_grad_norm_(critic_model.parameters(), args.grad_clip)
                actor_optimizer.step()
                critic_optimizer.step()
                actor_scheduler.step()
                critic_scheduler.step()
                actor_optimizer.zero_grad()
                critic_optimizer.zero_grad()

            if args.rollout_engine == "sglang" and (
                step % args.policy_sync_interval == 0 or step == iters
            ):
                rollout_engine.update_policy(actor_model)

            if is_main_process():
                critic_loss_val = value_loss_sum / max(log_count, 1)
                reward_val = rewards.mean().item()
                approx_kl_val = kl_sum / max(log_count, 1)
                kl_ref_val = kl_ref_sum / max(log_count, 1)
                clipfrac_val = clipfrac_sum / max(log_count, 1)
                avg_len_val = resp_lengths.float().mean().item()
                actor_lr, critic_lr = actor_optimizer.param_groups[0]['lr'], critic_optimizer.param_groups[0]['lr']

                if wandb is not None:
                    wandb.log({
                        "reward": reward_val,
                        "kl_ref": kl_ref_val,
                        "approx_kl": approx_kl_val,
                        "clipfrac": clipfrac_val,
                        "critic_loss": critic_loss_val,
                        "avg_response_len": avg_len_val,
                        "actor_lr": actor_lr,
                        "critic_lr": critic_lr,
                    })

                with tqdm.external_write_mode():
                    Logger(f"Epoch [{epoch + 1}/{args.epochs}] Step [{step}/{iters}] "
                           f"reward={reward_val:.4f} kl_ref={kl_ref_val:.4f} "
                           f"approx_kl={approx_kl_val:.4f} clip_frac={clipfrac_val:.4f} "
                           f"critic_loss={critic_loss_val:.4f} avg_len={avg_len_val:.2f} "
                           f"actor_lr={actor_lr:.8f} critic_lr={critic_lr:.8f}", level="train")

            if step == iters and is_main_process():
                actor_model.eval()
                raw_actor = actor_model.module if isinstance(actor_model, DistributedDataParallel) else actor_model
                raw_actor = getattr(raw_actor, '_orig_mod', raw_actor)
                args.output_dir.mkdir(parents=True, exist_ok=True)
                raw_actor.save_pretrained(args.output_dir, safe_serialization=True)
                tokenizer.save_pretrained(args.output_dir)
                raw_critic = critic_model.module if isinstance(critic_model, DistributedDataParallel) else critic_model
                torch.save(raw_critic.state_dict(), args.output_dir / "critic_model.pt")
                actor_model.train()

            progress.update(1)

            del enc, gen_out, completion_ids, responses_text, rewards, full_mask, values_seq, advantages
            del labels, resp_labels, resp_idx, resp_pad_mask, valid_resp, eos_mask, has_eos, eos_pos, resp_lengths, resp_policy_mask, resp_value_mask, old_resp_logp, ref_resp_logp
            del kl, kl_ref, policy_loss, value_loss, loss, token_rewards, returns, old_resp_values, prompt_lens, logp_pos


    progress.close()

    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
