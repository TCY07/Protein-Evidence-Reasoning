"""Download base models (Qwen3-4B and ESM-2 150M) into models/.

Set HF_ENDPOINT if you need a Hugging Face mirror.
Usage: python scripts/setup/download_base_models.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import snapshot_download

from plm.data import config

MODELS = {
    "Qwen/Qwen3-4B": config.QWEN_PATH,
    "facebook/esm2_t30_150M_UR50D": config.ESM_PATH,
}


def main() -> None:
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    for repo_id, local_dir in MODELS.items():
        print(f"[download] {repo_id} -> {local_dir}")
        snapshot_download(repo_id=repo_id, local_dir=local_dir)
        print(f"[done] {local_dir}")
    print("全部下载完成")


if __name__ == "__main__":
    main()
