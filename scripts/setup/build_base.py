"""组装项目 base checkpoint（Stage1 训练起点）。

指向本地已下载的 Qwen3-4B + ESM2-t30，输出到 models/。组装内容：
  1. PLMConfig: Qwen3-4B config + protein_encoder_config(ESM2-t30)
  2. tokenizer add <sequence> special token，resize embedding
  3. CausalLMWithQwen3.from_pretrained(Qwen3-4B) 挂载 ESM encoder
  4. MMProjector 由 MetaLM.__init__ 自动构造（mlp2x_gelu: 640->4096）
  5. <sequence> token 的 embedding 行用现有 embedding 均值初始化
  6. processor (PLMProcessor) 与 model 一起保存

输出：models/base

运行：
  python scripts/setup/build_base.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import transformers
import torch

from plm.data import config
from plm.model.qwen3_model import PLMConfig, CausalLMWithQwen3
from plm.model.meta_model import PLMProcessor

QWEN_PATH = config.QWEN_PATH
ESM_PATH = config.ESM_PATH
OUT_DIR = config.BASE_PATH


def build_base():
    print(f"[1/6] 加载 Qwen3-4B config: {QWEN_PATH}")
    config = PLMConfig.from_pretrained(QWEN_PATH)
    config.protein_encoder_config = transformers.AutoConfig.from_pretrained(ESM_PATH)
    print(f"      hidden={config.hidden_size}, layers={config.num_hidden_layers}, vocab={config.vocab_size}")

    print(f"[2/6] 加载 tokenizer 并 add <sequence> special token")
    protein_tokenizer = transformers.AutoTokenizer.from_pretrained(ESM_PATH)
    tokenizer = transformers.AutoTokenizer.from_pretrained(QWEN_PATH, trust_remote_code=True)
    num_new_tokens = tokenizer.add_special_tokens({'additional_special_tokens': ['<sequence>']})
    tokenizer.sequence_token = config.sequence_token
    config.sequence_token_id = tokenizer.convert_tokens_to_ids(config.sequence_token)
    print(f"      added {num_new_tokens} new token, sequence_token_id={config.sequence_token_id}, vocab={len(tokenizer)}")

    print(f"[3/6] 构造 processor (PLMProcessor)")
    processor = PLMProcessor(protein_processor=protein_tokenizer, tokenizer=tokenizer)

    print(f"[4/6] 加载 Qwen3-4B 权重到 CausalLMWithQwen3 (bfloat16)")
    model = CausalLMWithQwen3.from_pretrained(
        QWEN_PATH, config=config, torch_dtype=torch.bfloat16, ignore_mismatched_sizes=True
    )

    print(f"[5/6] 挂载 ESM encoder + resize embedding")
    model.get_model().protein_encoder = transformers.AutoModel.from_pretrained(ESM_PATH)
    model.resize_token_embeddings(len(tokenizer))
    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg
        print(f"      <sequence> embedding 用均值初始化")
    # projector 由 MetaLM.__init__ 已构造
    proj = model.get_model().mm_projector
    print(f"      mm_projector: {proj}")

    print(f"[6/6] 保存到 {OUT_DIR}")
    os.makedirs(OUT_DIR, exist_ok=True)
    processor.save_pretrained(OUT_DIR, max_shard_size="10GB")
    model.save_pretrained(OUT_DIR, max_shard_size="10GB")
    print(f"      saved. files: {sorted(os.listdir(OUT_DIR))}")

    # 校验：重新加载确认可用
    print("[校验] 重新加载 base 确认可用")
    m = CausalLMWithQwen3.from_pretrained(OUT_DIR, torch_dtype=torch.bfloat16)
    p = PLMProcessor.from_pretrained(OUT_DIR)
    print(f"      reload OK. sequence_token_id={p.sequence_token_id}, "
          f"protein_encoder layers={m.get_model().protein_encoder.config.num_hidden_layers}, "
          f"vocab={len(p.tokenizer)}")
    print("DONE.")


if __name__ == "__main__":
    build_base()
