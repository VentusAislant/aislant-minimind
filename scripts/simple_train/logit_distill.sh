#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# 多卡：每个 rank 各加载一份 Student 和 Teacher，使用 CE + KL 训练 Student。
torchrun --nproc_per_node=gpu \
    -m aislant_minimind.simple_train.train_logit_distillation \
    --student_model_path outputs/simple_full_sft \
    --teacher_model_path outputs/simple_full_sft/distill/simple_lora_exam_seq_distill \
    --data_path data/lora_exam.jsonl \
    --output_dir outputs/simple_full_sft/distill/simple_lora_exam_logit_distill \
    --use_wandb \
    "$@"

# 单卡
#python -m aislant_minimind.simple_train.train_logit_distillation_single \
#    --student_model_path outputs/simple_full_sft \
#    --teacher_model_path outputs/simple_full_sft/distill/simple_lora_exam_distill \
#    --data_path data/lora_exam.jsonl \
#    --output_dir outputs/simple_full_sft/distill/simple_lora_exam_logit_distill_single \
#    --use_wandb \
#    "$@"

