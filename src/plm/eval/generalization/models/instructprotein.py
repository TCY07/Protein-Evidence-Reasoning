"""InstructProtein（hicai-zju/InstructProtein）适配器。

该模型以逐字符的蛋白序列标记为输入，指令与输出以 `Instruction:` / `Output:` 拼接，
生成在换行处终止。
"""

from typing import Sequence

import torch
import transformers

from plm.eval.generalization.models.base import (
    argmax_candidate,
    join_lead_in,
    surface_candidates,
)


class InstructProteinAdapter:
    name = "InstructProtein"

    def __init__(
        self,
        model_id: str = "hicai-zju/InstructProtein",
        cache_dir: str | None = None,
        device: str = "cuda",
        max_new_tokens: int = 512,
    ):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = transformers.OPTForCausalLM.from_pretrained(
            model_id, cache_dir=cache_dir, device_map=device
        ).eval()
        self.max_new_tokens = max_new_tokens

    def _build_prompts(
        self, sequences: list[str], questions: list[str], lead_in: str = ""
    ) -> list[str]:
        """组装 prompt；lead_in 只用于首 token 口径。"""
        prompts = []
        for sequence, question in zip(sequences, questions):
            tokenized_seq = "<protein>Ƥ" + "Ƥ".join(list(sequence)) + "</protein>"
            prompts.append(join_lead_in(f"{tokenized_seq}Instruction: {question}\n\nOutput:", lead_in))
        return prompts

    def _encode(self, prompts: list[str]):
        return self.tokenizer(
            prompts,
            return_tensors="pt",
            add_special_tokens=True,
            padding=True,
            padding_side="left",
        ).to(self.model.device)

    def generate(self, sequences: list[str], questions: list[str]) -> list[str]:
        inputs = self._encode(self._build_prompts(sequences, questions))
        input_len = inputs["input_ids"].shape[1]
        inputs["inputs"] = inputs.pop("input_ids")

        eos_token_id = self.tokenizer("\n", add_special_tokens=False).input_ids[0]
        # OPT 的位置编码上限是 max_position_embeddings（2048），长输入叠加满额生成会越界，
        # 报 device-side assert；按剩余位置压缩生成长度
        headroom = self.model.config.max_position_embeddings - input_len
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max(1, min(self.max_new_tokens, headroom)),
                eos_token_id=eos_token_id,
            )

        # 该模型的 generate 回传完整序列，截掉 prompt：模板里含 "Yes or No" 字样，
        # 不截断会让答案解析误匹配到提示词中的 No
        return self.tokenizer.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)

    def score_tokens(
        self,
        sequences: list[str],
        questions: list[str],
        classes: Sequence[str],
        lead_in: str = "",
    ) -> list[str | None]:
        prompts = self._build_prompts(sequences, questions, lead_in)
        inputs = self._encode(prompts)
        with torch.no_grad():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
        return argmax_candidate(
            outputs.logits[:, -1, :], self.tokenizer, surface_candidates(prompts, classes)
        )
