import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from typing import Optional
from dataclasses import dataclass, field

import torch
import transformers

import deepspeed
# deepspeed ZeRO 保存的旧 checkpoint 含自定义类，反序列化前需登记为 safe global。
torch.serialization.add_safe_globals([deepspeed.runtime.zero.config.ZeroStageEnum,
                                      deepspeed.runtime.fp16.loss_scaler.LossScaler])

from plm.dataset import SupervisedDataset, DataCollatorForSupervisedDataset
from plm.train.monitor import ResourceMonitorCallback
from plm.utils import ModelArguments
from plm.load_model import load_model


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    dataset: Optional[str] = field(default="data/data_list_train.json")
    # 额外数据集（逗号分隔），用于 Stage2 混合通用文本数据（不含 <sequence>）。
    # 与 dataset 一起拼给 SupervisedDataset（支持多文件混合）。为空时退化为单文件。
    extra_datasets: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    output_dir: str = field(default="output/test")
    model_max_length: int = field(default=1024)
    bf16: bool = field(default=True)
    num_train_epochs: int = field(default=1)
    remove_unused_columns: bool = field(default=False)
    # 累计已见 token 数，供监控回调换算 tokens/s（见 plm/train/monitor.py）。
    # 收窄为 str：上游声明是 Union[str, bool]，HfArgumentParser 会按 bool 解析，"non_padding" 传不进去。
    include_num_input_tokens_seen: str = field(default="non_padding")
    freeze_llm: bool = field(default=False)
    resume_from_checkpoint: Optional[str] = field(default=None)
    train_input_embeddings: bool = field(default=False)
    # LoRA 配置：Stage2/Stage3 以 LoRA 训练 LLM 主干、同时全参数训练 mm_projector
    # （见 load_model.py）；Stage1 只训 projector，保持 lora_enable=False。
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"


def train():
    parser = transformers.HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

    # ZeRO-3 下 load_model 的基座分区加载（zero.Init）与合并 LoRA 的 GatheredParameters
    # 都要求 torch.distributed 已初始化；deepspeed 启动器只设环境变量、进程组要到 Trainer
    # 才建，故在此提前初始化（已初始化则跳过）。
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            deepspeed.init_distributed()

    model, processor = load_model(model_args, training_args)

    # 拼接主数据集 + 额外数据集（通用文本）。SupervisedDataset 支持多文件混合。
    data_paths = [training_args.dataset]
    if training_args.extra_datasets:
        data_paths.extend([p.strip() for p in training_args.extra_datasets.split(",") if p.strip()])
    dataset_train = SupervisedDataset(data_paths)
    collator = DataCollatorForSupervisedDataset(processor=processor)

    print('Start training...')
    trainer = transformers.Trainer(model=model,
                                   args=training_args,
                                   train_dataset=dataset_train,
                                   data_collator=collator,
                                   processing_class=processor,
                                   callbacks=[ResourceMonitorCallback()])

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)


if __name__ == "__main__":
    train()
