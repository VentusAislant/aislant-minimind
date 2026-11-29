#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# Sequence Distillation 多卡：读取已经生成好的 Teacher 序列数据
torchrun --nproc_per_node=gpu -m aislant_minimind.simple_train.train_sequence_distillation \
    --student_model_path outputs/simple_full_sft \
    --data_path data/sequence_distillation_deepseek_7b.jsonl \
    --output_dir outputs/simple_sequence_distillation \
    --use_wandb \
    "$@"

## Sequence Distillation 单卡：Teacher 生成数据后释放，再训练 Student
#python -m aislant_minimind.simple_train.train_sequence_distillation_single \
#    --student_model_path outputs/simple_full_sft_single \
#    --teacher_model_path model_weights/models/DeepSeek-R1-Distill-Qwen-7B \
#    --data_path data/distillation_questions.jsonl \
#    --sequence_data_path data/sequence_distillation_deepseek_7b.jsonl \
#    --output_dir outputs/simple_sequence_distillation_single \
#    --use_wandb \
#    "$@"

## Logit Distillation 多卡：Teacher 和 Student 必须共享 tokenizer 与词表映射
#torchrun --nproc_per_node=gpu -m aislant_minimind.simple_train.train_logit_distillation \
#    --student_model_path outputs/simple_full_sft \
#    --teacher_model_path outputs/simple_full_sft/merged/simple_lora_medical \
#    --data_path data/sft_t2t_mini.jsonl \
#    --output_dir outputs/simple_logit_distillation \
#    --use_wandb \
#    "$@"

## Logit Distillation 单卡
#python -m aislant_minimind.simple_train.train_logit_distillation_single \
#    --student_model_path outputs/simple_full_sft_single \
#    --teacher_model_path outputs/simple_full_sft_single/merged/simple_lora_medical \
#    --data_path data/sft_t2t_mini.jsonl \
#    --output_dir outputs/simple_logit_distillation_single \
#    --use_wandb \
#    "$@"
