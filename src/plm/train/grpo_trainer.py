"""PLMGRPOTrainer：在 TRL 1.13 的 GRPOTrainer 上接入蛋白模态与 vLLM rollout。

蛋白序列以 ``<sequence>`` 占位写进 prompt，由 PLMProcessor 按实际残基数展开成相应数量的占位
token，模型前向时经 ESM encoder + mm_projector 投影后散射进这些位置的 embedding。

rollout 走 TRL 的官方扩展点 ``rollout_func``：蛋白特征在训练侧算好后以 prompt embeddings
交给 vLLM（见 ``plm.infer.PLMVLLMRollout``）。TRL 自带的 vLLM 集成保持关闭
（``use_vllm=False``）——它只接受文本与图像输入，没有蛋白模态的通道。

相对 TRL 原版 GRPOTrainer 的改动（升级 TRL 时需逐条复核）：

1. ``_set_signature_columns_if_needed``：把 ``protein_sequences`` 加入列白名单，否则会被
   Trainer 按 remove_unused_columns 丢弃。
2. ``_generate_and_score_completions``：薄包装——暂存本 batch 的蛋白序列供 rollout 取用，
   并把编码后的蛋白 token ids 补进输出 dict（TRL 的输出只透传固定键，loss 前向需要它）。
3. ``_compute_loss``：把切分后的 ``protein_sequences`` 存入实例状态。
4. ``_get_per_token_logps_and_entropies``：重写以透传蛋白张量——TRL 原版对多模态键是硬编码
   白名单（pixel_values / image_grid_thw / ...），没有通用的 kwargs 通道。
5. ``_rollout``：ZeRO-3 的 gather 用 TRL 的 ``DistributedBackend.gather_params``，不经
   ``unwrap_model_for_generation``（后者的 hook 摘挂依赖 deepspeed 0.15.4 里没有的方法）。

advantage 归一化沿用 TRL 原版：``scale_rewards="none"`` 时只做组内中心化、不做标准差除法。
"""
from __future__ import annotations

from typing import Any, Optional, Union

import torch
from trl import GRPOTrainer
from trl.distributed import DistributedBackend
from trl.trainer.utils import entropy_from_logits, selective_log_softmax

from plm.infer import PLMVLLMRollout


class PLMGRPOTrainer(GRPOTrainer):
    """GRPO 训练器：蛋白模态 + vLLM rollout。"""

    def __init__(self, *args, rollout_engine: PLMVLLMRollout, **kwargs):
        self.rollout_engine = rollout_engine
        # 本 batch 的原始蛋白序列（rollout 用）与编码后的 token ids（loss 前向用）。
        # 二者都经实例状态传递：TRL 只把 prompt 文本交给生成，也不给 loss 透传自定义键。
        self._protein_sequences: Optional[list] = None
        self._protein_ids: Optional[torch.Tensor] = None
        self._last_synced_step = -1
        kwargs["rollout_func"] = self._rollout
        super().__init__(*args, **kwargs)
        if self.use_vllm:
            # TRL 自带的 vLLM 集成只认文本与图像输入，蛋白模态由 rollout_func 接管
            raise ValueError(
                "PLMGRPOTrainer 由 rollout_func 自行接管 vLLM 生成，请设置 use_vllm=False"
            )

    # ------------------------------------------------------------ 数据集列白名单
    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        if "protein_sequences" not in self._signature_columns:
            self._signature_columns.append("protein_sequences")

    # -------------------------------------------------------------------- rollout
    def _rollout(self, prompts: list, trainer) -> dict:
        """TRL rollout 扩展点。

        ``prompts`` 已由 RepeatSampler 按组重复（每组 num_generations 条相同），去重后以
        ``n=num_generations`` 一次生成，同一 prompt 的 G 条 completion 共享一次 prefill。
        """
        num_generations = self.num_generations if self.model.training else self.num_generations_eval
        unique_prompts = prompts[::num_generations]
        unique_sequences = self._protein_sequences[::num_generations]

        # ZeRO-3 下参数是分片的，权重合并与蛋白前向都需要完整参数，故在 gather 上下文中执行。
        # 不用 TRL 的 unwrap_model_for_generation：它会在生成期间摘掉 DeepSpeed 的参数 hook、
        # 之后再重新注册，而重新注册走的 _register_deepspeed_module 在本项目钉住的
        # deepspeed 0.15.4 里不存在。此处全程不摘 hook —— gather 期间参数已完整，hook 会
        # 自行跳过，无需摘除也能正确前向。
        unwrapped_model = self.accelerator.unwrap_model(self.model_wrapped)
        with DistributedBackend(self.accelerator).gather_params(unwrapped_model.parameters()):
            if self.state.global_step != self._last_synced_step:
                self.rollout_engine.sync_weights(unwrapped_model)
                self._last_synced_step = self.state.global_step
            embeds, unique_prompt_ids, protein_ids = self.rollout_engine.build_prompt_embeds(
                unique_prompts,
                unique_sequences,
                unwrapped_model,
                self.processing_class,
                self.accelerator.device,
            )
            pad_id = unwrapped_model.get_model().protein_encoder.config.pad_token_id

        completion_ids, logprobs = self.rollout_engine.generate(
            embeds,
            n=num_generations,
            temperature=self.args.temperature,
            top_p=self.args.top_p,
            top_k=self.args.top_k,
            max_tokens=self.max_completion_length,
        )
        # 唯一 prompt 的结果展开回与 prompts 等长同序；蛋白张量同步展开，供 loss 多模态前向
        prompt_ids = [ids for ids in unique_prompt_ids for _ in range(num_generations)]
        self._protein_ids = torch.nn.utils.rnn.pad_sequence(
            protein_ids, batch_first=True, padding_value=pad_id
        ).repeat_interleave(num_generations, dim=0).to(self.accelerator.device)
        return {"prompt_ids": prompt_ids, "completion_ids": completion_ids, "logprobs": logprobs}

    # --------------------------------------------------- 生成 + 打分 + 蛋白透传
    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        # rollout 只拿得到 prompt 文本，蛋白序列在此暂存供其取用
        self._protein_sequences = [sample["protein_sequences"] for sample in inputs]
        output = super()._generate_and_score_completions(inputs)
        # 蛋白 token ids 补进输出：TRL 只透传固定键，_compute_loss 的多模态前向需要它
        output["protein_sequences"] = self._protein_ids
        return output

    # --------------------------------------------------------------- logps / loss
    def _compute_loss(self, model, inputs):
        # 切分后的蛋白张量存入实例状态：_get_per_token_logps_and_entropies 拿不到自定义键
        self._protein_ids = inputs.get("protein_sequences")
        return super()._compute_loss(model, inputs)

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: Optional[int] = None,
        compute_entropy: bool = False,
        compute_aux_loss: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """逐 token log 概率（可选 entropy）。

        相比 TRL 原版只保留本模型需要的路径：透传 ``protein_sequences``，去掉图像与 MoE 分支。
        """
        protein_sequences = self._protein_ids
        batch_size = batch_size or input_ids.size(0)
        all_logps, all_entropies = [], []
        for start in range(0, input_ids.size(0), batch_size):
            end = min(start + batch_size, input_ids.size(0))
            model_inputs = {
                "input_ids": input_ids[start:end],
                "attention_mask": attention_mask[start:end],
                "use_cache": False,
            }
            if protein_sequences is not None:
                model_inputs["protein_sequences"] = protein_sequences[start:end]
            if "logits_to_keep" in self.model_kwarg_keys:
                model_inputs["logits_to_keep"] = logits_to_keep + 1

            logits = model(**model_inputs).logits
            logits = logits[:, :-1, :][:, -logits_to_keep:, :] / self.temperature
            completion_ids = input_ids[start:end][:, -logits_to_keep:]
            all_logps.append(selective_log_softmax(logits, completion_ids))
            if compute_entropy:
                # entropy 只作监控量，恒在 no_grad 下计算；若启用 entropy bonus
                # （entropy_coef > 0），该损失项需要梯度，此处要一并调整。
                with torch.no_grad():
                    all_entropies.append(entropy_from_logits(logits))

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies, None
