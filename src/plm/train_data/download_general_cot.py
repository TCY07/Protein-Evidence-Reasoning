"""下载通用 CoT 语料原始数据到本地（datasets 缓存）。

通过 HF 镜像（config.HF_ENDPOINT）把 config.GENERAL_COT_SOURCES 里各数据集下载到本地
cache_dir（config.GENERAL_COT_RAW_DIR），供 build_general_cot.py 读取。
幂等：已缓存的数据集自动跳过；网络抖动重试 3 次（datasets 自带断点续传）。

用法：
  python -m plm.train_data.download_general_cot [--only key1,key2] [--cache-dir PATH]
"""
from __future__ import annotations

import argparse
import os
import time

from plm.data import config

if config.HF_ENDPOINT:
    os.environ.setdefault("HF_ENDPOINT", config.HF_ENDPOINT)


def download_one(key: str, spec: dict, cache_dir: str) -> None:
    from datasets import load_dataset

    hf = spec["hf"]
    name = spec.get("config")
    split = spec["split"]
    label = hf + (f" (config={name})" if name else "") + f" [{split}]"
    print(f"[download] {label}")
    last_err: Exception | None = None
    for attempt in range(1, 4):  # 网络抖动重试 3 次（如 ChunkedEncodingError）
        try:
            if name:
                ds = load_dataset(hf, name, split=split, cache_dir=cache_dir)
            else:
                ds = load_dataset(hf, split=split, cache_dir=cache_dir)
            print(f"  ok: {key} -> {len(ds)} 条")
            return
        except Exception as e:  # noqa: BLE001 —— 单源失败不阻断其余源
            last_err = e
            print(f"  [retry {attempt}/3] {key}: {type(e).__name__}: {e}")
            time.sleep(10 * attempt)
    print(f"  [error] {key}: {type(last_err).__name__}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔的源 key，默认全部")
    ap.add_argument("--cache-dir", default=config.GENERAL_COT_RAW_DIR)
    args = ap.parse_args()

    sources = config.GENERAL_COT_SOURCES
    if args.only:
        keys = [k.strip() for k in args.only.split(",") if k.strip()]
        sources = {k: sources[k] for k in keys}

    os.makedirs(args.cache_dir, exist_ok=True)
    for key, spec in sources.items():
        download_one(key, spec, args.cache_dir)
    print(f"全部下载完成。cache_dir = {args.cache_dir}")


if __name__ == "__main__":
    main()
