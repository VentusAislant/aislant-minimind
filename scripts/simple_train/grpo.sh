#!/usr/bin/env bash
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

torchrun --nproc_per_node=gpu -m aislant_minimind.simple_train.train_grpo \
    --model_path outputs/simple_full_sft \
    --data_path data/rlaif.jsonl \
    --reward_model_path model_weights/internlm2-1_8b-reward \
    --output_dir outputs/simple_grpo \
    --batch_size 64 \
    --max_gen_len 512 \
    --use_wandb "$@"

## 单卡版本：
# python -m aislant_minimind.simple_train.train_grpo_single \
#     --model_path outputs/simple_full_sft \
#     --data_path data/rlaif.jsonl \
#     --reward_model_path model_weights/internlm2-1_8b-reward \
#     --output_dir outputs/simple_grpo_single \
#     --batch_size 64 \
#     --max_gen_len 512 \
#     --use_wandb "$@"
