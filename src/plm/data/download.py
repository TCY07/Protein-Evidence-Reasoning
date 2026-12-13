"""下载原始数据（官方批量 release 文件），带断点续传、校验与来源记录。

下载项：
  1. UniProt 当前 Swiss-Prot release（.dat.gz）
  2. UniProt 旧 release（t₀ 快照，.tar.gz，解包出 uniprot_sprot.dat）
  3. InterPro entry 元数据（interpro.xml.gz）
  4. GO 本体（go-basic.obo）
  5. InterPro 蛋白→entry 映射（protein2ipr.dat.gz，带坐标，约 13.3GB）
  6. UniProt reviewed 蛋白的带 rank lineage（lineage.tsv）

用法：
  python -m plm.data.download          # 下载全部
  python -m plm.data.download --only current|old|interpro|obo|protein2ipr|lineage
"""
from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from . import config

USER_AGENT = "Mozilla/5.0 (PLM-data-prep)"
CHUNK = 1024 * 1024  # 1MB


def _http_get(url: str, resume_from: int = 0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if resume_from > 0:
        req.add_header("Range", f"bytes={resume_from}-")
    return urllib.request.urlopen(req, timeout=300)


def download(url: str, dest: str, resume: bool = True, retries: int = 5) -> None:
    """下载 url 到 dest，支持断点续传；网络超时自动重试；记录 .meta.json 来源信息。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"

    # 已完整则跳过
    if os.path.exists(dest):
        print(f"[skip] {os.path.basename(dest)} 已存在")
        return

    for attempt in range(1, retries + 1):
        existing = os.path.getsize(tmp) if (os.path.exists(tmp) and resume) else 0
        print(f"[download] {url} -> {dest}" + (f" (resume {existing})" if existing else ""))
        try:
            with _http_get(url, existing) as resp, open(tmp, "ab") as f:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
            os.rename(tmp, dest)
            _write_meta(dest, url)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == retries:
                raise
            wait = attempt * 30
            print(f"  [retry {attempt}/{retries}] {e}，{wait}s 后重试（断点续传）")
            time.sleep(wait)


def _head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return int(resp.headers.get("Content-Length", 0))


def _download_block(url: str, part: str, start: int, end: int, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT,
                "Range": f"bytes={start}-{end}",
            })
            with urllib.request.urlopen(req, timeout=300) as resp, open(part, "wb") as f:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == retries:
                raise
            time.sleep(attempt * 10)


def download_parallel(url: str, dest: str, num_threads: int = 16) -> None:
    """多线程分块下载大文件（用于被单连接限速的源，如 protein2ipr）。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"[skip] {os.path.basename(dest)} 已存在")
        return
    total = _head_size(url)
    print(f"[parallel] {url} -> {dest} ({total/1e9:.2f} GB, {num_threads} threads)")
    block = (total + num_threads - 1) // num_threads
    ranges = []
    for i in range(num_threads):
        start = i * block
        if start >= total:
            break
        end = min(start + block - 1, total - 1)
        ranges.append((start, end))

    parts = [f"{dest}.part.{i}" for i in range(len(ranges))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as ex:
        futures = [ex.submit(_download_block, url, parts[i], r[0], r[1])
                   for i, r in enumerate(ranges)]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    merged = dest + ".merged"
    with open(merged, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out)
            os.remove(p)
    os.rename(merged, dest)
    _write_meta(dest, url)


def _write_meta(dest: str, url: str) -> None:
    size = os.path.getsize(dest)
    md5 = _md5(dest)
    meta = {
        "url": url,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "size_bytes": size,
        "md5": md5,
    }
    with open(dest + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  done: {size/1e6:.1f} MB, md5={md5[:8]}...")


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(chunk)
    return h.hexdigest()


def download_current_dat() -> str:
    dest = os.path.join(config.RAW_DIR, "uniprot_sprot_current.dat.gz")
    download(config.UNIPROT_CURRENT_URL, dest)
    return dest


def download_old_dat() -> str:
    """下载旧 release tar.gz 并解包出 uniprot_sprot.dat.gz（t₀ 快照，保持 gz 压缩）。"""
    tarball = os.path.join(config.RAW_DIR, f"uniprot_sprot_{config.T0_RELEASE}.tar.gz")
    dat = config.UNIPROT_OLD_DAT
    if os.path.exists(dat):
        print(f"[skip] {os.path.basename(dat)} 已存在")
        return dat
    download(config.UNIPROT_OLD_URL, tarball)
    print(f"[extract] {os.path.basename(tarball)}")
    with tarfile.open(tarball, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith("uniprot_sprot.dat.gz")]
        assert members, "tar.gz 内未找到 uniprot_sprot.dat.gz"
        tmp = dat + ".part"
        with tf.extractfile(members[0]) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=CHUNK * 4)
        os.rename(tmp, dat)
    print(f"  extracted: {dat}")
    return dat


def download_interpro() -> str:
    dest = os.path.join(config.RAW_DIR, "interpro.xml.gz")
    download(config.INTERPRO_XML_URL, dest)
    return dest


def download_obo() -> str:
    dest = os.path.join(config.RAW_DIR, "go-basic.obo")
    download(config.GO_OBO_URL, dest)
    return dest


def download_protein2ipr() -> str:
    """下载 InterPro protein2ipr.dat.gz（带坐标的蛋白→entry 映射，约 13.3GB，多线程）。"""
    download_parallel(config.PROTEIN2IPR_URL, config.PROTEIN2IPR_DAT)
    return config.PROTEIN2IPR_DAT


def download_lineage() -> str:
    """下载 UniProt reviewed 蛋白的带 rank lineage（accession + lineage TSV）。"""
    download(config.LINEAGE_TSV_URL, config.LINEAGE_TSV)
    return config.LINEAGE_TSV


def main() -> None:
    config.ensure_dirs()
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]

    jobs = {
        "current": download_current_dat,
        "old": download_old_dat,
        "interpro": download_interpro,
        "obo": download_obo,
        "lineage": download_lineage,
        "protein2ipr": download_protein2ipr,
    }
    if only:
        jobs = {only: jobs[only]}

    for name, fn in jobs.items():
        print(f"--- {name} ---")
        fn()
    print("全部下载完成。")


if __name__ == "__main__":
    main()
