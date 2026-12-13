"""构造 vLLM rollout 加载的纯 Qwen3 decoder 基座。

Stage3 的蛋白特征在训练侧算好后以 prompt embeddings 交给 vLLM，因此 vLLM 侧只需 Qwen3
decoder（不含 ESM encoder 与 mm_projector）。但它必须与训练侧**同词表**：PLM 分词器加了
<sequence> 特殊 token，`len(tokenizer)=151670`，比 Qwen3-4B 的填充词表 151936 少 266 行。
直接加载 Qwen3-4B 会导致 sync_weights 推 embed_tokens 时形状不符，且 vLLM 会从 151936
词表采样、产出训练侧不存在的 token id。

组装内容：
  1. Qwen3-4B 的 config.json，vocab_size 改为 PLM 分词器长度
  2. PLM 侧的分词器文件（与 models/base 一致）
  3. Qwen3-4B 的 safetensors，仅把 model.embed_tokens.weight 截断到 PLM 词表长度
     （sync_weights 在首个 step 会全量覆盖 decoder 权重，此处只需形状正确）

输出：models/qwen3_decoder_plm

运行：
  python scripts/setup/build_vllm_base.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import transformers
from safetensors import safe_open
from safetensors.torch import save_file

from plm.data import config

SRC_DIR = config.QWEN_PATH
TOKENIZER_DIR = config.BASE_PATH
OUT_DIR = config.VLLM_BASE_PATH

# 与训练侧对齐的分词器文件（与 models/base 一致）
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
]
EXTRA_FILES = ["generation_config.json"]

EMBED_KEY = "model.embed_tokens.weight"


def build_vllm_base():
    print(f"[1/4] 读取 PLM 侧分词器: {TOKENIZER_DIR}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    vocab_size = len(tokenizer)
    print(f"      len(tokenizer)={vocab_size}, <sequence>={tokenizer.convert_tokens_to_ids('<sequence>')}")

    print(f"[2/4] 写 config.json（vocab_size: {vocab_size}）")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(SRC_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("model_type") != "qwen3":
        raise ValueError(f"基座 config 的 model_type 应为 qwen3，实际为 {cfg.get('model_type')}")
    print(f"      {SRC_DIR} vocab_size={cfg['vocab_size']} -> {vocab_size}")
    cfg["vocab_size"] = vocab_size
    with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"[3/4] 复制分词器文件")
    for name in TOKENIZER_FILES:
        src = os.path.join(TOKENIZER_DIR, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(OUT_DIR, name))
    for name in EXTRA_FILES:
        src = os.path.join(SRC_DIR, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(OUT_DIR, name))
    print(f"      {sorted(os.listdir(OUT_DIR))}")

    print(f"[4/4] 复制权重分片（{EMBED_KEY} 截断到 {vocab_size} 行）")
    with open(os.path.join(SRC_DIR, "model.safetensors.index.json"), encoding="utf-8") as f:
        index = json.load(f)
    shards = sorted(set(index["weight_map"].values()))
    for shard in shards:
        tensors = {}
        with safe_open(os.path.join(SRC_DIR, shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key == EMBED_KEY:
                    print(f"      {shard}: {key} {tuple(tensor.shape)} -> {tuple(tensor[:vocab_size].shape)}")
                    tensor = tensor[:vocab_size].contiguous()
                tensors[key] = tensor
        save_file(tensors, os.path.join(OUT_DIR, shard), metadata={"format": "pt"})
        del tensors
    # 分片文件名与权重名映射不变，index 原样复制
    shutil.copyfile(
        os.path.join(SRC_DIR, "model.safetensors.index.json"),
        os.path.join(OUT_DIR, "model.safetensors.index.json"),
    )

    print("[校验] 重新读取产物")
    with safe_open(os.path.join(OUT_DIR, shards[0]), framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if k == EMBED_KEY]
        if keys:
            print(f"      {EMBED_KEY} shape={tuple(f.get_tensor(EMBED_KEY).shape)}")
    with open(os.path.join(OUT_DIR, "config.json"), encoding="utf-8") as f:
        out_cfg = json.load(f)
    out_tok = transformers.AutoTokenizer.from_pretrained(OUT_DIR)
    print(f"      config vocab_size={out_cfg['vocab_size']}, len(tokenizer)={len(out_tok)}")
    assert out_cfg["vocab_size"] == len(out_tok) == vocab_size, "产物词表与 config 不一致"
    print(f"DONE. 产物目录：{OUT_DIR}")


if __name__ == "__main__":
    build_vllm_base()
