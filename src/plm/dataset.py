from dataclasses import dataclass
import json
from typing import Sequence, Dict

import torch
from datasets import Dataset as HFDataset
from torch.utils.data import Dataset

from plm.utils import IGNORE_INDEX
from plm.model.meta_model import PLMProcessor


def add_seps(conversation: list[dict]) -> list[str]:
    ret = []
    for conv in conversation:
        assert conv['role'] in ["system", "user", "assistant"], f"Unexpected role: {conv['role']}"
        ret.append(f"<|im_start|>{conv['role']}\n{conv['content']}<|im_end|>\n")

    return ret


def normalize_protein_sequences(value):
    """规范化 protein_sequences 字段为 list[str]。

    数据中该字段可能是 str / list[str] / None / 空，统一为：
      - 非空 → [seq, ...]（list 包裹）
      - 空/None/[] → []（纯文本样本，processor 会跳过蛋白编码走纯文本路径）
    避免把 str 直接交给 processor 的 flatten（虽然 flatten 不会拆字符，但统一为 list 更清晰）。
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [v for v in value if v]
    return []


class SupervisedDataset(Dataset):
    """Supervised fine-tuning 数据集，支持单文件 / 多文件混合（蛋白任务 + 通用文本）。

    data_paths 可传：单路径字符串 / 逗号分隔的多路径字符串 / list[str]。
    每份文件为 JSON 数组，逐条加载拼接。蛋白样本含 protein_sequences（多模态路径），
    通用文本样本不含该字段（纯文本路径）。
    """

    def __init__(self, data_paths):
        super().__init__()
        self.list_data_dict = self._load(data_paths)

    @staticmethod
    def _load(data_paths) -> list:
        if isinstance(data_paths, str):
            data_paths = data_paths.split(",")
        paths = [p.strip() for p in data_paths if p.strip()]
        samples = []
        for path in paths:
            with open(path, "r", encoding="utf-8") as f:
                samples.extend(json.load(f))
        return samples

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict:
        sources = self.list_data_dict[i]
        prompt = "".join(add_seps(sources["message"]))
        protein_sequences = normalize_protein_sequences(sources.get("protein_sequences", []))
        return {"prompt": prompt, "protein_sequences": protein_sequences}


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning.

    loss 口径：
      - padding、user/system 整段、<|im_start|>assistant\n 前缀 → mask；
      - assistant 正文 → 计算 loss；
      - 若正文的 think 块内容为空（纯空白），该 <think>...</think> 块不计算 loss
        （空 think 是推理时强制注入的前缀，无需学习预测）；含真实推理的 think 块保留。
    """
    processor: PLMProcessor

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        prompts = [item["prompt"] for item in instances]
        protein_sequences = [item["protein_sequences"] for item in instances]

        # 校验 <sequence> 占位与蛋白序列一一对应，避免 masked_scatter 错位。
        seq_tok = self.processor.sequence_token
        for prompt, protos in zip(prompts, protein_sequences):
            assert prompt.count(seq_tok) == len(protos), (
                f"<sequence> placeholder count ({prompt.count(seq_tok)}) != protein_sequences count ({len(protos)}). "
                f"Each <sequence> must pair with exactly one protein sequence."
            )

        inputs = self.processor(text=prompts, protein_sequences=protein_sequences,
                                padding=True, padding_side="right", add_special_tokens=False)

        labels = self._build_labels(inputs["input_ids"], inputs["attention_mask"])

        max_len = self.processor.tokenizer.model_max_length
        return {
            "input_ids": inputs["input_ids"][:, :max_len],
            "attention_mask": inputs["attention_mask"][:, :max_len],
            "labels": labels[:, :max_len],
            "protein_sequences": inputs["protein_sequences"],
        }

    def _build_labels(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        tokenizer = self.processor.tokenizer
        im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        assistant = tokenizer.convert_tokens_to_ids("assistant")
        think_open = tokenizer.convert_tokens_to_ids("<think>")
        think_close = tokenizer.convert_tokens_to_ids("</think>")

        labels = input_ids.clone()
        labels[attention_mask == 0] = IGNORE_INDEX

        for i, seq in enumerate(input_ids):
            for start, end in zip((seq == im_start).nonzero(as_tuple=True)[0],
                                  (seq == im_end).nonzero(as_tuple=True)[0]):
                if seq[start + 1].item() != assistant:
                    labels[i, start:end + 2] = IGNORE_INDEX   # user/system 整段，含 <|im_end|>\n
                else:
                    labels[i, start:start + 3] = IGNORE_INDEX  # <|im_start|>assistant\n

            self._mask_empty_think(labels, i, seq, think_open, think_close, tokenizer)

        return labels

    @staticmethod
    def _mask_empty_think(labels: torch.Tensor, i: int, seq: torch.Tensor,
                          think_open: int, think_close: int, tokenizer) -> None:
        """空 think 块不参与 loss：仅当 assistant 的 <think>...</think> 内容为纯空白时，
        把该块（含两侧标记）连同 </think> 后的分隔空白整段 mask，使监督信号从正文开始；
        含真实推理或标记不配对（无/多对）时不动。"""
        opens = (seq == think_open).nonzero(as_tuple=True)[0]
        closes = (seq == think_close).nonzero(as_tuple=True)[0]
        if len(opens) != 1 or len(closes) != 1:
            return
        s, e = opens[0].item(), closes[0].item()
        if s >= e:
            return
        if tokenizer.decode(seq[s + 1:e].tolist()).strip() != "":
            return
        # 连同 </think> 后的分隔空白（\n\n）一起 mask，监督信号从正文开始（与常见做法一致）
        while e + 1 < len(seq) and tokenizer.decode([seq[e + 1].item()]).strip() == "":
            e += 1
        labels[i, s:e + 1] = IGNORE_INDEX


def load_prompt_dataset(data_path: str) -> HFDataset:
    """读取 GRPO prompt 集（JSONL，每行一个样本），返回 ``datasets.Dataset``。

    每行字段：``protein_id`` / ``task`` / ``question`` / ``protein_sequences`` / ``given_entry`` /
    ``fragment`` / ``given_term`` / ``choices``。``prompt`` 按 Qwen 对话格式拼好（与
    SupervisedDataset 口径一致），序列只以单个 ``<sequence>`` 占位符进入；其余字段由
    GRPOTrainer 作为 reward 函数的 kwargs 透传（``remove_unused_columns`` 默认为 False）。

    返回 ``datasets.Dataset`` 而非 ``torch.utils.data.Dataset``：TRL 的 GRPOTrainer 以
    datasets 库的类型做 isinstance 校验，仅接受前者。
    """
    rows = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            messages = [{"role": "user", "content": "<sequence> " + row["question"]}]
            rows.append({
                "prompt": "".join(add_seps(messages)) + "<|im_start|>assistant\n",
                "protein_sequences": normalize_protein_sequences(row.get("protein_sequences", [])),
                "protein_id": row["protein_id"],
                "task": row["task"],
                "given_entry": row.get("given_entry"),
                "fragment": row.get("fragment"),
                "given_term": row.get("given_term"),
                "choices": row.get("choices"),
            })
    return HFDataset.from_list(rows)
