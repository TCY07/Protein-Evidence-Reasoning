"""PLM 模型与 processor 的加载入口。

`llm_name_or_path` 指向 LoRA checkpoint（目录内含 adapter_config.json）时，先从
adapter_config.json 记录的基座加载，再挂上该 adapter；否则直接加载该目录。
是否继续训练 adapter 由 `training_args.lora_enable` 决定：True 保持 adapter 可训
（Stage2/Stage3/下游微调），False 把 adapter 合并回基座（推理）。

训练时的可训练范围按阶段分三档（见 `_setup_trainable_scope`）：
  - lora_enable=True                LoRA adapter + 投影层训练副本
  - freeze_llm=True                 仅投影层（Stage1 投影层预训练）
  - 两者皆 False                    LLM 主干 + 投影层全参数，ESM encoder 冻结
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils.other import ModulesToSaveWrapper
from transformers.integrations import is_deepspeed_zero3_enabled, deepspeed_config

from plm.model.meta_model import PLMProcessor
from plm.model.qwen3_model import CausalLMWithQwen3

ADAPTER_CONFIG = "adapter_config.json"
# 基座统一以 bfloat16 加载：checkpoint 的 config.json 里没有 torch_dtype，不指定就会按
# fp32 载入再由 DeepSpeed 转 bf16，host 内存与加载时间都翻倍。
BASE_DTYPE = torch.bfloat16


def find_all_linear_names(model):
    """LoRA 作用目标：除 mm_projector / protein_encoder / lm_head 外的所有 Linear 的模块名。"""
    names = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and not any(keyword in name for keyword in ("mm_projector", "protein_encoder", "lm_head"))
    }
    return sorted(names)


def _read_base_model_path(adapter_dir):
    with open(os.path.join(adapter_dir, ADAPTER_CONFIG), "r") as f:
        return json.load(f)["base_model_name_or_path"]


def _load_base_model(path, **kwargs):
    """加载基座。ZeRO-3 下用 zero.Init 分区构造，避免每个 rank 都完整加载一份权重。"""
    if not is_deepspeed_zero3_enabled():
        return CausalLMWithQwen3.from_pretrained(path, dtype=BASE_DTYPE, **kwargs)

    import deepspeed

    with deepspeed.zero.Init(config_dict_or_path=deepspeed_config()):
        return CausalLMWithQwen3.from_pretrained(path, dtype=BASE_DTYPE, **kwargs)


def _merge_lora(model):
    """把 adapter 合并进基座。ZeRO-3 下参数是分片的，需先 gather 出完整权重。"""
    if not is_deepspeed_zero3_enabled():
        return model.merge_and_unload()

    import deepspeed

    with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
        return model.merge_and_unload()


def _lora_config(model, training_args):
    return LoraConfig(
        r=training_args.lora_r,
        lora_alpha=training_args.lora_alpha,
        lora_dropout=training_args.lora_dropout,
        bias=training_args.lora_bias,
        target_modules=find_all_linear_names(model),
        task_type="CAUSAL_LM",
        # mm_projector 是全参数训练的（非 adapter），必须登记为 modules_to_save，
        # 否则 PeftModel.save_pretrained 只写 adapter，projector 的训练结果会丢失。
        modules_to_save=["model.mm_projector"],
    )


def _set_projector_trainable(model):
    """打开投影层的训练副本。

    PEFT 的 ModulesToSaveWrapper 持有两个子模块：modules_to_save（前向实际调用的训练副本）
    与 original_module（切回基座用，永不参与前向）。requires_grad_ 会递归到两者，
    故只打开训练副本、显式冻结 original_module，避免多出永远拿不到梯度的参数。
    """
    projector = model.get_model().mm_projector
    if isinstance(projector, ModulesToSaveWrapper):
        for module in projector.modules_to_save.values():
            module.requires_grad_(True)
        projector.original_module.requires_grad_(False)
    else:
        projector.requires_grad_(True)


def _setup_trainable_scope(model, training_args):
    """设置可训练范围。整模型开关会覆盖投影层，故顺序固定为：整模型 → 投影层 → input embedding。"""
    if not getattr(training_args, "lora_enable", False):
        model.requires_grad_(False)
        if not getattr(training_args, "freeze_llm", False):
            model.get_model().requires_grad_(True)
            # tie_word_embeddings=True 时输出头与 embed_tokens 是同一张量，二者只能同开同关
            model.lm_head.requires_grad_(True)
            model.get_model().protein_encoder.requires_grad_(False)

    _set_projector_trainable(model)
    model.get_input_embeddings().requires_grad_(getattr(training_args, "train_input_embeddings", False))

    if getattr(training_args, "gradient_checkpointing", False):
        model.enable_input_require_grads()


def _log_trainable_parameters(model):
    """统计并打印可训练参数。

    ZeRO-3 下参数被分片/offload，未 gather 时 p.numel() 返回 0（导致除零），
    故先把参数 gather 到本机再统计。
    """
    params = list(model.parameters())
    if is_deepspeed_zero3_enabled():
        import deepspeed

        with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
            trainable = sum(p.numel() for p in params if p.requires_grad)
            total = sum(p.numel() for p in params)
    else:
        trainable = sum(p.numel() for p in params if p.requires_grad)
        total = sum(p.numel() for p in params)

    pct = 100 * trainable / total if total else 0.0
    print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {pct:.4f}")


def load_model(model_args, training_args=None, **kwargs):
    """加载模型与 processor；kwargs 透传给基座的 from_pretrained（如推理的 device_map）。"""
    path = model_args.llm_name_or_path
    adapter_dir = path if os.path.exists(os.path.join(path, ADAPTER_CONFIG)) else None
    base_path = _read_base_model_path(adapter_dir) if adapter_dir else path

    model = _load_base_model(base_path, **kwargs)
    processor = PLMProcessor.from_pretrained(base_path)

    lora_enable = getattr(training_args, "lora_enable", False)
    if adapter_dir:
        print(f"Loading LoRA adapter from {adapter_dir} (base model: {base_path}).")
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=lora_enable)
        if lora_enable:
            print("WARNING: Using existing LoRA adapters. New LoRA config from training args will be ignored.")
        else:
            model = _merge_lora(model)
            print("LoRA weights have been merged.")
    elif lora_enable:
        print("Adding LoRA adapters...")
        model = get_peft_model(model, _lora_config(model, training_args))

    if training_args is not None:
        _setup_trainable_scope(model, training_args)
        if getattr(training_args, "model_max_length", None):
            processor.tokenizer.model_max_length = training_args.model_max_length
        _log_trainable_parameters(model)

    return model, processor
