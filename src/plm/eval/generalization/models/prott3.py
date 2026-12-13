"""ProtT3 适配器。

依赖 ProtT3 项目源码（需加入 sys.path）与其 BLIP2 结构：蛋白序列经 PLM + Qformer
编码成前缀 token，再与文本侧的 embedding 拼接。

文本侧统一拼成 `Question: {q} Answer:`，三个下游 checkpoint 共用同一套 prompt 变体，
文本侧不构成方法间的差异。
"""

import argparse
import sys
from typing import Sequence

import torch

from plm.eval.generalization.models.base import (
    argmax_candidate,
    surface_candidates,
)


class ProtT3Adapter:
    name = "ProtT3"

    def __init__(
        self,
        checkpoint: str,
        prott3_root: str,
        device: str = "cuda",
        max_new_tokens: int = 512,
    ):
        if prott3_root not in sys.path:
            sys.path.insert(0, prott3_root)

        from model.blip2_stage2 import Blip2Stage2

        self.args = self._build_args(Blip2Stage2, checkpoint)
        self.model = (
            Blip2Stage2.load_from_checkpoint(
                checkpoint, args=self.args, strict=False, map_location=device
            )
            .float()
            .eval()
        )
        self.tokenizer = self.model.blip2.llm_tokenizer
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def _build_args(blip2_cls, checkpoint: str) -> argparse.Namespace:
        """拼出 ProtT3 模型所需的参数命名空间（其参数由类自身注册）。"""
        from data_provider.stage2_dm import Stage2DM

        parser = argparse.ArgumentParser()
        parser.add_argument("--enable_flash", action="store_true", default=False)
        parser = blip2_cls.add_model_specific_args(parser)
        parser = Stage2DM.add_model_specific_args(parser)
        args, _ = parser.parse_known_args()
        args.llm_tune = "mid_lora"
        args.init_checkpoint = checkpoint
        return args

    def _build_prompts(self, questions: list[str]) -> list[str]:
        """组装文本侧输入，问题文本随 prompt 变体变化。"""
        return [f"Question: {question} Answer:" for question in questions]

    def _build_inputs(self, sequences: list[str], prompts: list[str]):
        prot_batch = self.model.blip2.plm_tokenizer(
            sequences,
            truncation=True,
            max_length=self.args.prot_max_len,
            padding="max_length",
            return_tensors="pt",
            return_attention_mask=True,
            return_token_type_ids=False,
        ).to(self.model.device)
        prompt_batch = self.model.blip2.llm_tokenizer(
            prompts,
            truncation=True,
            padding=True,
            padding_side="left",
            add_special_tokens=True,
            max_length=self.model.max_inference_len,
            return_tensors="pt",
            return_attention_mask=True,
            return_token_type_ids=True,
        ).to(self.model.device)

        prot_embeds = self.model.blip2.plm(**prot_batch, return_dict=True).last_hidden_state
        prot_embeds = self.model.blip2.ln_layer(prot_embeds)

        query_tokens = self.model.blip2.query_tokens.expand(prot_embeds.shape[0], -1, -1)
        query_output = self.model.blip2.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=prot_embeds,
            encoder_attention_mask=prot_batch.attention_mask,
            return_dict=True,
        )
        prot_tokens = self.model.blip2.opt_proj(query_output.last_hidden_state)

        prompt_embeds = self.model.blip2.llm_model.get_input_embeddings()(prompt_batch.input_ids)
        inputs_embeds = torch.cat((prot_tokens, prompt_embeds), dim=1)
        prot_mask = torch.ones(
            prot_tokens.shape[:2],
            dtype=prompt_batch.attention_mask.dtype,
            device=prompt_embeds.device,
        )
        attention_mask = torch.cat([prot_mask, prompt_batch.attention_mask], dim=1)

        return {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}

    def generate(self, sequences: list[str], questions: list[str]) -> list[str]:
        inputs = self._build_inputs(sequences, self._build_prompts(questions))

        with torch.no_grad():
            output_ids = self.model.blip2.llm_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=self.model.blip2.eos_token_id,
            )

        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    def score_tokens(
        self,
        sequences: list[str],
        questions: list[str],
        classes: Sequence[str],
        lead_in: str = "",
    ) -> list[str | None]:
        """在答案位置比较候选首 token 的 logits。

        lead_in 不参与拼装：ProtT3 的答案紧跟文本侧结尾，插入引导前缀会偏移候选位置。
        """
        prompts = self._build_prompts(questions)
        inputs = self._build_inputs(sequences, prompts)
        with torch.no_grad():
            outputs = self.model.blip2.llm_model(**inputs)
        return argmax_candidate(
            outputs.logits[:, -1, :], self.tokenizer, surface_candidates(prompts, classes)
        )
