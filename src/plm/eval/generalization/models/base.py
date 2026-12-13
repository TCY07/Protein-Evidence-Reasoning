"""模型适配器接口与共享的评分工具。

适配器把「蛋白序列 + 问题文本」组装成各家模型的输入，对外提供两种评分口径：
`generate`（自由生成，返回回复文本）与 `score_tokens`（在答案位置比较候选首 token
的 logits 取 argmax）。执行层只依赖这两个方法。
"""

from functools import lru_cache
from typing import Protocol, Sequence

import torch


@lru_cache(maxsize=None)
def first_token_id(tokenizer, text: str) -> int:
    """候选文本的首 token id。"""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"候选文本分词为空：{text!r}")
    return ids[0]


def _needs_leading_space(prefix: str) -> bool:
    return bool(prefix) and not prefix[-1].isspace()


def join_lead_in(base_prefix: str, lead_in: str) -> str:
    """把答案引导前缀接到答案前缀之后，使下一个 token 落在答案词上。"""
    if not lead_in:
        return base_prefix
    separator = " " if _needs_leading_space(base_prefix) else ""
    return f"{base_prefix}{separator}{lead_in}"


def surface_candidates(prefixes: Sequence[str], classes: Sequence[str]) -> dict[str, str]:
    """按答案前缀的结尾字符决定候选词是否带前导空格，返回 {候选面形: 规范答案}。

    续写位置紧跟前缀之后：前缀不以空白结尾时，候选词需自带前导空格才落在同一位置。
    同一批样本的引导前缀一致，结尾字符理应相同，不一致时报错而非用错面形比较 logits。
    """
    pads = {" " if _needs_leading_space(prefix) else "" for prefix in prefixes}
    if len(pads) > 1:
        raise ValueError(f"批内答案前缀结尾不一致，无法共用一组候选面形：{sorted(pads)}")
    pad = pads.pop()
    return {f"{pad}{name}": name for name in classes}


def validate_candidates(tokenizer, candidates: dict[str, str]) -> None:
    """校验候选答案的首 token 互不相同——共享首 token 时单步 logits 无法区分。"""
    grouped: dict[int, list[str]] = {}
    for text in candidates:
        grouped.setdefault(first_token_id(tokenizer, text), []).append(text)
    conflicts = [texts for texts in grouped.values() if len(texts) > 1]
    if conflicts:
        detail = "；".join(str(texts) for texts in conflicts)
        raise ValueError(f"候选答案首 token 冲突，无法区分：{detail}")


def argmax_candidate(
    logits: torch.Tensor, tokenizer, candidates: dict[str, str]
) -> list[str]:
    """在最后一个位置比较候选首 token 的 logits，返回每个样本 argmax 对应的答案。"""
    validate_candidates(tokenizer, candidates)
    token_ids = [first_token_id(tokenizer, text) for text in candidates]
    picked = logits[:, token_ids].argmax(dim=-1)
    values = list(candidates.values())
    return [values[i] for i in picked.tolist()]


class ModelAdapter(Protocol):
    """所有被评测模型的统一接口。"""

    name: str

    def generate(self, sequences: list[str], questions: list[str]) -> list[str]:
        """批量生成回复，返回与输入等长的文本列表。"""
        ...

    def score_tokens(
        self,
        sequences: list[str],
        questions: list[str],
        classes: Sequence[str],
        lead_in: str = "",
    ) -> list[str | None]:
        """在答案位置比较候选答案首 token 的 logits 取 argmax，返回答案列表。

        classes 是该任务的答案集合，lead_in 是答案位置的引导前缀。列表项为 None 表示
        该样本在此口径下无法判定（例如 thinking 模式下未产出 think 段）。
        """
        ...
