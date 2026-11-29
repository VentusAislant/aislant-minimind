#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# 多卡：Teacher 生成由 rank 0 执行，完成后所有 rank 训练 Student。
torchrun --standalone --nproc_per_node=gpu \
    -m aislant_minimind.simple_train.train_seq_distill \
    --teacher_model_path model_weights/DeepSeek-R1-Distill-Qwen-1.5B \
    --student_model_path outputs/simple_full_sft \
    --data_path data/sft_t2t_mini.jsonl \
    --seq_data_path outputs/seq_distill_data/sft_t2t_mini.jsonl \
    --output_dir outputs/simple_full_sft/distill/simple_seq_distill \
    --max_samples 10000 \
    --response_batch_size 128 \
    --use_wandb \
    "$@"

# 单卡
#python -m aislant_minimind.simple_train.train_seq_distill_single \
#    --teacher_model_path model_weights/DeepSeek-R1-Distill-Qwen-1.5B \
#    --student_model_path outputs/simple_full_sft_single \
#    --data_path data/sft_t2t_mini.jsonl \
#    --seq_data_path outputs/seq_distill_data/deepseek_qwen_1_5b.jsonl \
#    --output_dir outputs/simple_full_sft_single/distill/simple_seq_distill \
#    --max_samples 10000 \
#    --response_batch_size 8 \
#    --use_wandb \
#    "$@"
