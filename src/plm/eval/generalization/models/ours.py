"""本方法的模型适配器：Qwen3 底座 + ESM2 编码器 + mm_projector。

thinking 开关控制 assistant 侧起始内容：开启时留空，由模型自行生成推理链，两种评分
口径都只在 think 段之后取答案位置；关闭时预填空 think 块，模型直接作答。
"""

from typing import Sequence

import torch

from plm.dataset import add_seps
from plm.eval.generalization.models.base import (
    argmax_candidate,
    join_lead_in,
    surface_candidates,
)
from plm.reward.parsers import split_think_answer
from plm.utils import ModelArguments

# non-thinking 模式的起始内容：预填空 think 块，模型据此直接续写答案
EMPTY_THINK = "<think>\n\n</think>\n\n"

_IM_END = "<|im_end|>\n"
_THINK_CLOSE = "</think>"


def extract_think_prefix(text: str) -> str:
    """截取生成文本的 think 段（含 `</think>` 及其后的换行），用作答案位置的输入前缀。

    未产出 `</think>`（如被 max_new_tokens 截断）时返回空串，此时定位不到答案位置。
    """
    end = text.find(_THINK_CLOSE)
    if end < 0:
        return ""
    end += len(_THINK_CLOSE)
    while end < len(text) and text[end] == "\n":
        end += 1
    return text[:end]


class OursAdapter:
    name = "OursQwen"

    def __init__(
        self,
        llm_name_or_path: str,
        device: str = "cuda",
        max_new_tokens: int = 1024,
        thinking: bool = True,
    ):
        from plm.load_model import load_model

        model_args = ModelArguments(llm_name_or_path=llm_name_or_path)
        self.model, self.processor = load_model(model_args, device_map=device)
        self.tokenizer = self.processor.tokenizer
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        # 上一次 generate 的 think 段，供 score_tokens 复用，避免重复生成
        self._think_cache: tuple[list[str], list[str], list[str]] | None = None

    def _build_inputs(
        self,
        sequences: list[str],
        questions: list[str],
        prefixes: list[str] | None = None,
    ):
        """组装输入；prefixes 为 assistant 侧起始内容，缺省时按 thinking 开关取。"""
        if prefixes is None:
            prefixes = ["" if self.thinking else EMPTY_THINK] * len(questions)

        conversations = []
        for question, prefix in zip(questions, prefixes):
            # 与训练数据同构：只有 user / assistant 两轮，无 system 轮
            messages = [
                {"role": "user", "content": "<sequence> " + question},
                {"role": "assistant", "content": prefix},
            ]
            # 去掉末尾的 <|im_end|>，让模型从 assistant 侧继续生成
            conversations.append("".join(add_seps(messages))[: -len(_IM_END)])

        return self.processor(
            text=conversations,
            protein_sequences=sequences,
            add_special_tokens=False,
            padding=True,
            padding_side="left",
        ).to(self.model.device)

    def generate(self, sequences: list[str], questions: list[str]) -> list[str]:
        inputs = self._build_inputs(sequences, questions)
        inputs["inputs"] = inputs.pop("input_ids")

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        # 走 inputs_embeds 的生成路径只回传新 token，decode 结果即纯净的生成内容
        texts = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        self._think_cache = (list(sequences), list(questions), [extract_think_prefix(t) for t in texts])
        return texts

    def _answer_prefixes(self, sequences: list[str], questions: list[str]) -> list[str]:
        """答案位置的输入前缀：non-thinking 用空 think 块，thinking 复用或生成 think 段。"""
        if not self.thinking:
            return [EMPTY_THINK] * len(questions)
        cached = self._think_cache
        if cached is not None and cached[0] == list(sequences) and cached[1] == list(questions):
            return cached[2]
        self.generate(sequences, questions)
        return self._think_cache[2]  # type: ignore[index]

    def score_tokens(
        self,
        sequences: list[str],
        questions: list[str],
        classes: Sequence[str],
        lead_in: str = "",
    ) -> list[str | None]:
        think_prefixes = self._answer_prefixes(sequences, questions)
        prefixes = [join_lead_in(prefix, lead_in) for prefix in think_prefixes]
        inputs = self._build_inputs(sequences, questions, prefixes)
        with torch.no_grad():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                protein_sequences=inputs["protein_sequences"],
            )
        picked = argmax_candidate(
            outputs.logits[:, -1, :], self.tokenizer, surface_candidates(prefixes, classes)
        )
        # 有效性只看 think 段本身，引导前缀非空也不能让未产出 think 段的样本变得可判定
        return [value if prefix else None for value, prefix in zip(picked, think_prefixes)]
