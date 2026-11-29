"""Sequence Distillation 中间数据集。"""

import json

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

__all__ = ["SequenceDistillationDataset", "SequenceDistillationCollator"]


class SequenceDistillationCollator:
    """将蒸馏样本动态补齐到当前 batch 的最长长度。"""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        input_ids, labels = zip(*batch)
        return (
            pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id),
            pad_sequence(labels, batch_first=True, padding_value=-100),
        )


class SequenceDistillationDataset(Dataset):
    """
    读取 Teacher 生成的 prompt-response JSONL，只监督 response。

    每行格式：
        {
            "prompt": [{"role": "user", "content": "..."}],
            "response": {
                "role": "assistant",
                "reasoning_content": "...",
                "content": "..."
            }
        }

    prompt 也可以是普通字符串，用于文本续写蒸馏。
    """

    def __init__(self, data_path, tokenizer, max_length=768):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                sample = json.loads(line)
                if "prompt" not in sample or "response" not in sample:
                    raise ValueError(f"{data_path} 第 {line_number} 行缺少 prompt 或 response")
                self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        prompt, response = sample["prompt"], sample["response"]

        if isinstance(prompt, list):
            prompt_text = self.tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = self.tokenizer.apply_chat_template(
                prompt + [response],
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
            input_ids = self.tokenizer(full_text, add_special_tokens=False).input_ids
        else:
            reasoning = response.get("reasoning_content", "")
            response_text = response.get("content", "")
            if reasoning:
                response_text = f"<think>\n{reasoning}\n</think>\n\n{response_text}"
            prompt_ids = self.tokenizer(prompt).input_ids
            input_ids = self.tokenizer(prompt + response_text).input_ids

        # 从左侧截掉过长的历史，优先保留 Teacher 新生成的 response。
        removed = max(len(input_ids) - self.max_length, 0)
        input_ids = input_ids[removed:]
        prompt_length = max(len(prompt_ids) - removed, 0)

        labels = [-100] * min(prompt_length, len(input_ids))
        labels.extend(input_ids[len(labels):])
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
