"""Sequence Distillation 数据集：使用多轮上下文，只监督最后一轮 Teacher 回复。"""

import json

import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .sft import CHAT_FEATURES

__all__ = ["SeqDistillDataset", "SeqDistillCollator"]


class SeqDistillCollator:
    """将蒸馏样本动态补齐到当前 batch 的最长长度。"""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        input_ids, labels = zip(*batch)
        input_ids = pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        labels = pad_sequence(
            labels,
            batch_first=True,
            padding_value=-100,
        )
        return input_ids, labels


class SeqDistillDataset(Dataset):
    """
    读取标准 SFT conversations JSONL，只监督最后一条 assistant 回复。

    每行格式：
        {
            "conversations": [
                {"role": "user", "content": "什么是人工智能？"},
                {
                    "role": "assistant",
                    "reasoning_content": "需要简洁解释。",
                    "content": "人工智能是……"
                }
            ]
        }

    与普通 SFTDataset 的区别：
        1. 不随机添加 system prompt，也不修改 Teacher 生成的思考格式；
        2. 多轮历史只作为上下文，只有最后一条 assistant 回复参与 loss；
        3. 序列过长时从左侧截断，优先保留最后一轮 Teacher 回复。
    """

    def __init__(self, jsonl_path, tokenizer, max_length=768):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.samples = load_dataset(
            "json",
            data_files=str(jsonl_path),
            split="train",
            features=CHAT_FEATURES,
        )
        self.total_samples = self.samples.num_rows

        # 只要求最终回答非空；reasoning_content 可以为空。
        self.samples = self.samples.filter(
            lambda sample: bool(sample["conversations"])
            and sample["conversations"][-1].get("role") == "assistant"
            and bool((sample["conversations"][-1].get("content") or "").strip()),
            desc="Filtering Teacher answers",
        )
        self.valid_samples = self.samples.num_rows
        if self.valid_samples == 0:
            raise ValueError("没有包含完整 content 的 Teacher 响应")

        self.assistant_start_ids = tokenizer(
            "<|im_start|>assistant\n",
            add_special_tokens=False,
        ).input_ids
        self.assistant_end_ids = tokenizer(
            "<|im_end|>\n",
            add_special_tokens=False,
        ).input_ids

    def __len__(self):
        return self.samples.num_rows

    def create_chat_prompt(self, conversations):
        """保持 Teacher 数据原样，仅整理工具字段并套用 Student chat template。"""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
        )

    def generate_labels(self, input_ids):
        """屏蔽全部上下文，只保留最后一段 assistant 回复的标签。"""
        last_span = None
        index = 0
        while index < len(input_ids):
            if input_ids[index:index + len(self.assistant_start_ids)] != self.assistant_start_ids:
                index += 1
                continue

            start = index + len(self.assistant_start_ids)
            end = start
            while end < len(input_ids):
                if input_ids[end:end + len(self.assistant_end_ids)] == self.assistant_end_ids:
                    break
                end += 1

            stop = min(end + len(self.assistant_end_ids), len(input_ids))
            last_span = (start, stop)
            index = stop

        if last_span is None:
            raise ValueError("蒸馏样本中没有找到 assistant 回复")

        labels = [-100] * len(input_ids)
        start, stop = last_span
        labels[start:stop] = input_ids[start:stop]
        return labels

    def __getitem__(self, index):
        conversations = self.samples[index]["conversations"]
        prompt = self.create_chat_prompt(conversations)

        # 先在完整序列上生成 labels，再同步左截断；即使截掉 assistant 起始标记，
        # 已确定的 Teacher 回复 token 仍然能够保留正确标签。
        input_ids = self.tokenizer(prompt).input_ids
        labels = self.generate_labels(input_ids)
        input_ids = input_ids[-self.max_length:]
        labels = labels[-self.max_length:]

        if all(label == -100 for label in labels):
            raise ValueError("最后一轮 Teacher 回复在截断后没有留下可监督 token")

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
