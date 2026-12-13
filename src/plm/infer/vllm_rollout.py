"""Stage3 GRPO 的 vLLM rollout 引擎。

蛋白特征在训练侧计算后以 prompt embeddings 交给 vLLM，因此 vLLM 只加载纯 Qwen3
decoder（不含 ESM encoder 与 mm_projector），权重同步也只覆盖 LLM 部分；mm_projector
在训练中更新，每步重新计算蛋白特征即可自然生效。

一次 ``generate`` 内用 ``n=num_generations`` 采样：同一 prompt 的 G 条 completion 共享
一次 prefill，并回传逐 token logprob。TRL 把它记为 ``sampling_per_token_logps``，仅在
vLLM 重要性采样校正开启时才参与 loss；本方案的策略前向仍由训练侧重算一遍。
"""
from __future__ import annotations

import os

from plm.data import config

# vLLM 的环境开关按 key 缓存，必须在首次 import vllm 之前设置。
# V1 默认让 EngineCore 跑在子进程里，此时 LLMEngine 上不挂 model_executor，
# sync_weights 依赖的 driver_worker 属性链不存在，故本方案要求 in-process 引擎。
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
# 无默认路由时 vLLM 的 get_ip() 可能退化成 0.0.0.0，固定回环地址避免绑定异常
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
# torch.compile 的缓存键不含设备序号（DeviceConfig.compute_hash 无因子），而编译产物内含
# CUDA graph 等设备相关状态；colocate 下多个 rank 共用同一缓存目录会互相串用，表现为
# 前向里张量跨设备。故按 rank 分目录（默认落在项目 tmp/ 下）。
os.environ.setdefault(
    "VLLM_CACHE_ROOT",
    os.path.join(config.REPO_ROOT, "tmp", "vllm_cache", f"rank{os.environ.get('LOCAL_RANK', '0')}"),
)

import torch
from vllm import LLM, SamplingParams


# vLLM 的 Qwen3 把 q/k/v 与 gate/up 打包成合并权重（vllm/model_executor/models/qwen2.py
# 的 stacked_params_mapping），load_weights 回报的是打包后的名字。
_PACKED_PARAM_NAMES = {
    "q_proj": "qkv_proj",
    "k_proj": "qkv_proj",
    "v_proj": "qkv_proj",
    "gate_proj": "gate_up_proj",
    "up_proj": "gate_up_proj",
}


def _to_vllm_param_name(name: str) -> str:
    """把训练侧的参数名映射成 vLLM 侧的名字（合并权重用合并后的名字）。"""
    head, _, tail = name.rpartition(".")
    for source, packed in _PACKED_PARAM_NAMES.items():
        if head.endswith(f".{source}"):
            return f"{head[:-len(source)]}{packed}.{tail}"
    return name


def _patch_local_rank_device() -> None:
    """让 vLLM 的 UniProcExecutor 跟随 ``LOCAL_RANK`` 选卡。

    vLLM 从 ``device_config.device`` 推 local_rank，而 ``EngineArgs`` 把它固定成平台
    类型（``"cuda"``，不带序号），于是 ``tensor_parallel_size=1`` 时每个进程都会落到
    cuda:0。deepspeed 启动器给每个 rank 设 ``LOCAL_RANK``，但不会按 rank 收窄
    ``CUDA_VISIBLE_DEVICES``，因此需要在此跟随它，否则多卡下所有 rank 的引擎会挤在
    同一张卡上。
    """
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    if getattr(UniProcExecutor, "_plm_local_rank_patched", False):
        return
    original = UniProcExecutor._distributed_args

    def _distributed_args(self):
        init_method, rank, local_rank = original(self)
        return init_method, rank, int(os.environ.get("LOCAL_RANK", local_rank))

    UniProcExecutor._distributed_args = _distributed_args
    UniProcExecutor._plm_local_rank_patched = True


class PLMVLLMRollout:
    """vLLM rollout 引擎（colocate：与训练共享同一批 GPU）。"""

    def __init__(
        self,
        model_path: str,
        *,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.3,
        max_model_len: int = 4096,
        dtype: str = "bfloat16",
    ):
        _patch_local_rank_device()
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            # 蛋白特征以 prompt embeddings 注入，vLLM 侧没有对应的模型结构
            enable_prompt_embeds=True,
            disable_log_stats=True,
        )

    @torch.no_grad()
    def build_prompt_embeds(self, prompts, protein_sequences, model, processor, device):
        """展开 ``<sequence>`` 占位并注入蛋白特征。

        返回逐条的 ``(inputs_embeds, prompt_ids, protein_ids)``：前两者给 vLLM，蛋白 token ids
        另需随 rollout 结果返回，供后续 loss 前向重走多模态路径。

        逐条处理：vLLM 的 prompt embeddings 不接受 batch padding，且各样本的蛋白长度不同。
        """
        all_embeds, all_ids, all_protein_ids = [], [], []
        for prompt, sequences in zip(prompts, protein_sequences, strict=True):
            encoded = processor(
                text=[prompt],
                protein_sequences=[sequences],
                return_tensors="pt",
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(device)
            protein_ids = encoded["protein_sequences"].to(device)
            inputs_embeds = model.get_model().prepare_inputs_labels_for_multimodal(
                input_ids, None, None, None, None, protein_ids
            )[4]
            all_embeds.append(inputs_embeds[0].float().cpu())
            all_ids.append(input_ids[0].tolist())
            all_protein_ids.append(protein_ids[0].cpu())
        return all_embeds, all_ids, all_protein_ids

    @torch.no_grad()
    def generate(self, prompt_embeds, n, temperature, top_p, top_k, max_tokens):
        """采样 completion，返回按 prompt 顺序展开的 ``(completion_ids, logprobs)``。"""
        params = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            logprobs=0,  # 只回传被采样 token 的 logprob
        )
        outputs = self.llm.generate(
            [{"prompt_embeds": embeds} for embeds in prompt_embeds], params, use_tqdm=False
        )
        completion_ids, logprobs = [], []
        for output in outputs:
            for sequence in output.outputs:
                completion_ids.append(list(sequence.token_ids))
                logprobs.append([next(iter(lp.values())).logprob for lp in sequence.logprobs])
        return completion_ids, logprobs

    @torch.no_grad()
    def sync_weights(self, model):
        """把训练侧最新的 LLM 权重推给 vLLM。

        LoRA 需先合并进基座才能取出完整权重；ESM encoder 与 mm_projector 不在 vLLM 的
        模型定义内（蛋白特征在训练侧已注入 embedding），同步时跳过。同步后核对 vLLM
        确实接收了全部参数，避免静默漏加载。
        """
        is_peft = hasattr(model, "merge_adapter")
        if is_peft:
            model.merge_adapter()
        try:
            weights = []
            for name, param in model.named_parameters():
                if "original_module" in name or "lora_" in name:
                    continue  # 基座副本 / 已合并进 base_layer 的 adapter 分量
                full_name = name.removeprefix("base_model.model.")
                full_name = full_name.replace(".base_layer", "")
                full_name = full_name.replace("modules_to_save.default.", "")
                if "protein_encoder" in full_name or "mm_projector" in full_name:
                    continue  # vLLM 侧无对应结构
                weights.append((full_name, param.data))
            executor = self.llm.llm_engine.model_executor
            loaded = executor.driver_worker.model_runner.model.load_weights(weights)
            # load_weights 返回的是**已加载**的名字集合；漏加载不会抛错，只会让 vLLM
            # 一直用陈旧权重（表现为"训练在跑但指标不动"），故在此显式核对。
            # lm_head 在训练侧 tie 到 embed_tokens，vLLM 侧本就跳过，不算漏加载。
            expected = {_to_vllm_param_name(name) for name, _ in weights}
            missing = {name for name in expected - loaded if not name.startswith("lm_head.")}
            if missing:
                raise RuntimeError(
                    f"权重同步：{len(missing)}/{len(expected)} 个参数未被 vLLM 接收，"
                    f"例如 {sorted(missing)[:8]}"
                )
        finally:
            if is_peft:
                model.unmerge_adapter()
