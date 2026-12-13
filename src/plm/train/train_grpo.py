"""Stage3 GRPO 训练入口。

- **数据**：``data/rl_data/grpo_train.jsonl``（9 个任务混合的 prompt）+ ``grpo_dev.jsonl``
  （选 checkpoint）+ ``gt_index.jsonl``（reward 的参照索引，只含 entries 与 sequence 派生量，
  不含蛋白级标注）。``--rl_tasks`` 可把训练限定在任务子集上（单任务消融）。
- **Reward**：逐任务 correctness，定位任务的退化基线对比由 `scripts/eval/probe_localization.py`
  离线聚合。
- **模型**：Stage2 SFT 产物；只训 LLM 的 LoRA adapter 与 mm_projector，冻结 ESM encoder。
- **Rollout**：vLLM 采样（``plm.infer.PLMVLLMRollout``）。蛋白特征在训练侧算好后以 prompt
  embeddings 交给 vLLM，故 vLLM 加载的是纯 Qwen3 基座（``vllm_model_path``），不含 ESM 与投影层。

"""
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dataclasses import dataclass, field
from typing import Optional

import deepspeed
import torch
import transformers

# deepspeed ZeRO 保存的 checkpoint 含自定义类，反序列化前需登记为 safe global。
torch.serialization.add_safe_globals([deepspeed.runtime.zero.config.ZeroStageEnum,
                                      deepspeed.runtime.fp16.loss_scaler.LossScaler])

from trl import GRPOConfig

from plm.data import config
from plm.dataset import load_prompt_dataset
from plm.infer import PLMVLLMRollout
from plm.load_model import load_model
from plm.reward import GroundTruthIndex, correctness
from plm.train.grpo_trainer import PLMGRPOTrainer
from plm.train.monitor import ResourceMonitorCallback
from plm.utils import ModelArguments


@dataclass
class Stage3Arguments(GRPOConfig):
    """GRPO 配置：在 GRPOConfig 基础上补数据路径、reward 权重与 load_model 需要的字段。"""

    dataset: str = field(default="data/rl_data/grpo_train.jsonl")
    eval_dataset: Optional[str] = field(default="data/rl_data/grpo_dev.jsonl")
    gt_index: str = field(default="data/rl_data/gt_index.jsonl")
    # 逗号分隔的任务子集；空串用全部任务。用于单任务消融：此时 RL_TASK_WEIGHTS 只剩缩放作用
    # （权重是"任务之间的相对量"，单任务下它等价于对学习率乘一个常数）。
    rl_tasks: str = field(default="")
    model_max_length: int = field(default=4096)
    resume_from_checkpoint: Optional[str] = field(default=None)
    # vLLM rollout 加载的纯 Qwen3 基座；蛋白特征由训练侧注入 prompt embeddings
    vllm_model_path: str = field(default=config.VLLM_BASE_PATH)
    # load_model 读取的字段
    freeze_llm: bool = field(default=False)
    train_input_embeddings: bool = field(default=False)
    lora_enable: bool = field(default=True)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    lora_bias: str = field(default="none")


def build_reward_funcs(gt_index: GroundTruthIndex):
    """构造 reward 函数（TRL 会把数据集列作为 kwargs 传进来）。

    无参照的蛋白（索引里没有）返回 None —— TRL 记为 NaN 并在加权求和时跳过。
    reward = 逐任务 correctness × ``config.RL_TASK_WEIGHTS[task]``：组内优势值 = reward − 组均值，
    且不做组内标准化（``scale_rewards="none"``），权重因此直接决定该任务每组采样的梯度量级。
    另借 TRL 给 reward 函数的 ``log_extra`` 钩子把样本标识与未加权的原始分补进 completions 表，
    使落盘的每条 completion 都能对回它自己的蛋白与任务、按任务复算能力；定位任务的退化基线对比
    （口径见 ``correctness.localization_probe``）据此用 ``scripts/eval/probe_localization.py`` 离线聚合。

    ``log_extra`` / ``log_metric`` 内部按 key 做跨进程 gather，**只能无条件调用**：只在部分
    样本上调用会让各 rank 的 key 集合不一致，集合通信错位、训练挂死（4 卡实测复现）。
    """

    def correctness_reward(completions, protein_id, task, given_entry, fragment,
                           given_term, choices, log_extra=None, **kwargs):
        scores = []
        for completion, pid, tsk, given, frag, term, opts in zip(
                completions, protein_id, task, given_entry, fragment, given_term, choices):
            gt = gt_index.get(pid)
            scores.append(None if gt is None
                          else correctness.score(tsk, completion, gt, given, frag, term, opts))
        if log_extra is not None:
            log_extra("task_score", scores)          # 未加权的原始分
            log_extra("protein_id", list(protein_id))
            log_extra("task", list(task))
            log_extra("given_entry", list(given_entry))
            log_extra("given_term", list(given_term))
            # 题面参数也落盘：否则 fragment_entry / entry_choice 无法离线复算真值
            log_extra("fragment", list(fragment))
            log_extra("choices", list(choices))
        return [None if s is None else s * config.RL_TASK_WEIGHTS[tsk]
                for s, tsk in zip(scores, task)]

    return [correctness_reward]


def select_tasks(dataset, tasks: set[str]):
    """按 ``task`` 列筛出指定任务的 prompt；``tasks`` 为空时原样返回。

    用于单任务消融：把奖励信号限定在一个任务上，排除多任务共用一份 LoRA 时的梯度互相抵消。
    """
    if dataset is None or not tasks:
        return dataset
    keep = [i for i, t in enumerate(dataset["task"]) if t in tasks]
    found = {dataset["task"][i] for i in keep}
    unknown = tasks - found
    if unknown:
        raise ValueError(f"数据集里没有这些任务：{sorted(unknown)}")
    return dataset.select(keep)


def check_inputs(model, processor, gt_index, datasets, training_args):
    """启动前的输入自检。

    这几项错了训练不会崩，只会静默跑偏（reward 被稀释、权重同步形状不符、prompt 与蛋白
    序列错位），故在开跑前显式核对。
    """
    # 1) reward 的参照索引须覆盖全部 prompt：缺 gt 的样本 reward 记 NaN，组内可用样本变少，
    #    该样本的梯度被稀释。
    missing = set()
    for ds in datasets:
        if ds is None:
            continue
        for pid in ds["protein_id"]:
            if gt_index.get(pid) is None:
                missing.add(pid)
    if missing:
        raise ValueError(
            f"gt_index 缺少 {len(missing)} 个蛋白的证据真值，例如 {sorted(missing)[:5]}"
        )

    # 2) 词表：训练模型 / 分词器 / vLLM 基座三者必须一致，否则 sync_weights 推
    #    embed_tokens 时形状不符，且 vLLM 可能采样出训练侧不存在的 token id。
    #    词表大小取自 config：ZeRO-3 下参数被分片，读 weight.shape 只能拿到分片维度。
    train_vocab = model.get_model().config.vocab_size
    tokenizer_vocab = len(processor.tokenizer)
    with open(os.path.join(training_args.vllm_model_path, "config.json"), encoding="utf-8") as f:
        vllm_vocab = json.load(f)["vocab_size"]
    if not train_vocab == tokenizer_vocab == vllm_vocab:
        raise ValueError(
            f"词表不一致：训练模型 {train_vocab} / 分词器 {tokenizer_vocab} / "
            f"vLLM 基座 {vllm_vocab}（vLLM 基座须为 PLM 词表，见 scripts/setup/build_vllm_base.py）"
        )

    # 3) 蛋白 pad id：processor 的 padding 值与 encoder config 的 pad id 必须一致，
    #    meta_model 以 pad_token_id 构造蛋白 attention mask，不一致会把 pad 当真实残基。
    processor_pad = processor.protein_processor.pad_token_id
    encoder_pad = model.get_model().protein_encoder.config.pad_token_id
    if processor_pad != encoder_pad:
        raise ValueError(
            f"蛋白 pad id 不一致：processor {processor_pad} / encoder {encoder_pad}"
        )

    # 4) rollout 在本地生成批按 prompts[::num_generations] 去重，要求每张卡的 batch 恰好是整数个
    #    完整的组，否则同组 completion 会跨卡、蛋白序列与 prompt 错位。
    #    注意 TRL 的切片单位是 per_device_train_batch_size（生成批 = 该值 × steps_per_generation，
    #    再切成 steps_per_generation 片），故这里只看 per_device_train_batch_size。
    batch = training_args.per_device_train_batch_size
    if batch % training_args.num_generations != 0:
        raise ValueError(
            f"per_device_train_batch_size={batch} 无法被 "
            f"num_generations={training_args.num_generations} 整除"
        )

    # 5) reward 权重须覆盖数据集里出现的全部任务：缺一条会在训练中途 KeyError，奖励算不出来。
    tasks = {task for ds in datasets if ds is not None for task in set(ds["task"])}
    missing_weights = tasks - set(config.RL_TASK_WEIGHTS)
    if missing_weights:
        raise ValueError(f"RL_TASK_WEIGHTS 缺任务权重：{sorted(missing_weights)}")


def train():
    parser = transformers.HfArgumentParser((ModelArguments, Stage3Arguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

    # ZeRO-3 下 load_model 分区加载基座需要 torch.distributed 已初始化（deepspeed 启动器只设环境变量）
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            deepspeed.init_distributed()

    model, processor = load_model(model_args, training_args)

    gt_index = GroundTruthIndex(training_args.gt_index)
    dataset_train = load_prompt_dataset(training_args.dataset)
    dataset_eval = load_prompt_dataset(training_args.eval_dataset) if training_args.eval_dataset else None

    selected = {t.strip() for t in training_args.rl_tasks.split(",") if t.strip()}
    if selected:
        dataset_train = select_tasks(dataset_train, selected)
        dataset_eval = select_tasks(dataset_eval, selected)

    check_inputs(model, processor, gt_index, [dataset_train, dataset_eval], training_args)

    tasks_in_data = sorted({t for ds in (dataset_train, dataset_eval) if ds is not None
                            for t in set(ds["task"])})
    print("=== Stage3 GRPO ===")
    print(f"  基座       : {model_args.llm_name_or_path}")
    print(f"  train/dev  : {len(dataset_train)} / {len(dataset_eval) if dataset_eval else 0} prompt")
    print(f"  参照索引   : {len(gt_index)} 蛋白")
    print(f"  训练任务   : {tasks_in_data}")
    print(f"  有效权重   : { {t: config.RL_TASK_WEIGHTS[t] for t in tasks_in_data} }"
          + ("（单任务下权重只等价于对学习率乘一个常数）" if len(tasks_in_data) == 1 else ""))
    print(f"  rollout    : num_generations={training_args.num_generations} "
          f"steps_per_generation={training_args.steps_per_generation} "
          f"gradient_accumulation_steps={training_args.gradient_accumulation_steps} "
          f"generation_batch_size={training_args.generation_batch_size} "
          f"max_completion_length={training_args.max_completion_length}")
    print(f"  vLLM 基座  : {training_args.vllm_model_path} "
          f"(gpu_memory_utilization={training_args.vllm_gpu_memory_utilization})")

    rollout_engine = PLMVLLMRollout(
        training_args.vllm_model_path,
        tensor_parallel_size=training_args.vllm_tensor_parallel_size,
        gpu_memory_utilization=training_args.vllm_gpu_memory_utilization,
        max_model_len=training_args.model_max_length,
    )
    print(f"  rollout 设备: LOCAL_RANK={os.environ.get('LOCAL_RANK')} "
          f"cuda:{torch.cuda.current_device()}")

    trainer = PLMGRPOTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        train_dataset=dataset_train,
        eval_dataset=dataset_eval,
        reward_funcs=build_reward_funcs(gt_index),
        callbacks=[ResourceMonitorCallback()],
        rollout_engine=rollout_engine,
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)


if __name__ == "__main__":
    train()
