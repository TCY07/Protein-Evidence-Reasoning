"""通用 CoT 语料构造 v2：读本地 arrow 缓存 → 归一化 → 去污染 → 去重 → 配额采样 → 输出。

与 v1 的差异：
  - 数学源只保留有「直接答案字段」的（openmath: expected_answer / openr1math: answer），
    不再用启发式从 CoT 文本抽取最终答案；
  - 新增 SmolTalk2 think 子集（对话 CoT，Qwen3-32B 生成，本身即 <think> 格式）与
    SCoRe（非数学通用推理），降低数学占比；
  - openthoughts 清洗 R1 标记（<|begin_of_thought|>/<|end_of_thought|>/
    <|begin_of_solution|>/<|end_of_solution|>）为 Qwen3 格式。

输出格式与 SupervisedDataset 兼容：JSON 数组（indent=2），每元素
  {"message": [{role, content}, ...], "source": "<源 key>"}
通用文本样本不含 protein_sequences 字段，走纯文本路径。

依赖：huggingface datasets（新依赖：pip install datasets）。

用法：
  python -m plm.train_data.build_general_cot [--limit N] [--sources key1,key2]
                                          [--output PATH] [--contam PATH] [--no-dedup]
                                          [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

from plm.data import config
from plm.train_data import common

if config.HF_ENDPOINT:
    os.environ.setdefault("HF_ENDPOINT", config.HF_ENDPOINT)


# ---------------------------------------------------------------------------
# 归一化：每个函数 (example) -> message 列表 或 None（该样本丢弃）
# ---------------------------------------------------------------------------
def _pick(example: dict, *keys: str):
    for k in keys:
        v = example.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _msg(user: str, assistant: str) -> list[dict]:
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": assistant}]


def _wrap(reasoning: str, answer: str) -> str:
    """reasoning + answer → <think>…</think>\n\nanswer（Qwen3 格式，</think> 后 2 个换行）。"""
    return f"<think>\n{reasoning.strip()}\n</think>\n\n{answer.strip()}"


def _norm_smoltalk(ex: dict):
    """SmolTalk2 think 子集：messages 本身已是 <think> 的 Qwen3 格式，直接透传。"""
    msgs = ex.get("messages")
    if not isinstance(msgs, list):
        return None
    out = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            out.append({"role": role, "content": content.strip()})
    if not out or out[-1]["role"] != "assistant":
        return None
    last = out[-1]["content"]
    if "<think>" not in last:
        return None  # 只要含 CoT 的
    if "</think>" in last and not last.split("</think>", 1)[1].strip():
        return None  # </think> 后须有非空 answer
    return out


def _norm_score(ex: dict):
    # SCoRe：question / generated_cot（推理）/ answer（直接答案）
    q = _pick(ex, "question")
    cot = _pick(ex, "generated_cot")
    ans = _pick(ex, "answer")
    if not (q and cot and ans):
        return None
    return _msg(q, _wrap(cot, ans))


def _norm_openmath(ex: dict):
    # OpenMathInstruct-2：problem / generated_solution（推理）/ expected_answer（直接答案）
    q = _pick(ex, "problem")
    cot = _pick(ex, "generated_solution")
    ans = _pick(ex, "expected_answer")
    if not (q and cot and ans):
        return None
    return _msg(q, _wrap(cot, ans))


def _norm_openr1math(ex: dict):
    # OpenR1-Math-220k（default）：problem / solution（推理）/ answer（直接答案）
    q = _pick(ex, "problem")
    cot = _pick(ex, "solution")
    ans = _pick(ex, "answer")
    if not (q and cot and ans):
        return None
    return _msg(q, _wrap(cot, ans))


def _between(text: str, start: str, end: str):
    i = text.find(start)
    j = text.find(end)
    if i == -1 or j == -1 or j <= i:
        return None
    return text[i + len(start):j].strip()


def _norm_openthoughts(ex: dict):
    """OpenThoughts-114k：清洗 R1 标记，thought 作 CoT、solution 作 answer。"""
    convs = ex.get("conversations")
    if not isinstance(convs, list):
        return None
    q = a = None
    for t in convs:
        role = t.get("from") or t.get("role")
        val = t.get("value") or t.get("content")
        if not isinstance(val, str):
            continue
        if role in ("human", "user") and q is None:
            q = val.strip()
        elif role in ("gpt", "assistant"):
            a = val
    if not (q and a):
        return None
    thought = _between(a, "<|begin_of_thought|>", "<|end_of_thought|>")
    solution = _between(a, "<|begin_of_solution|>", "<|end_of_solution|>")
    if not thought or not solution:
        return None
    return _msg(q, _wrap(thought, solution))


NORMALIZERS = {
    "smoltalk_systemchats": _norm_smoltalk,
    "smoltalk_multiturn": _norm_smoltalk,
    "smoltalk_table": _norm_smoltalk,
    "smoltalk_aya": _norm_smoltalk,
    "smoltalk_everyday": _norm_smoltalk,
    "smoltalk_multiling8": _norm_smoltalk,
    "score": _norm_score,
    "openmath": _norm_openmath,
    "openr1math": _norm_openr1math,
    "openthoughts": _norm_openthoughts,
}


# ---------------------------------------------------------------------------
# 文本哈希 / 评测集污染 / 数据加载
# ---------------------------------------------------------------------------
def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _hash(text: str) -> int:
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], "big")


def _user_key(message: list[dict]) -> str:
    """去重键：拼接所有 user 轮内容。"""
    return "\n".join(m["content"] for m in message if m["role"] == "user")


def load_eval_hashes(path: str | None) -> set[int]:
    """加载评测集问题哈希（去污染）。JSONL 每行 {"question"/"problem"/"prompt": ...} 或纯字符串。"""
    if not path:
        return set()
    if not os.path.exists(path):
        print(f"[warn] 去污染语料 {path} 不存在，跳过去污染")
        return set()
    out: set[int] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                out.add(_hash(_norm_text(line)))
                continue
            q = obj.get("question") or obj.get("problem") or obj.get("prompt")
            if q:
                out.add(_hash(_norm_text(q)))
    print(f"[contam] 加载评测集问题 {len(out)} 条")
    return out


def _iter_source(key: str, spec: dict):
    """加载 HF 数据集（config/split 按 spec），逐条 yield（arrow 缓存 memory-mapped，不整体入内存）。"""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("缺少 datasets 库，请先 pip install datasets") from e
    hf = spec["hf"]
    name = spec.get("config")
    split = spec["split"]
    if name:
        ds = load_dataset(hf, name, split=split, cache_dir=config.GENERAL_COT_RAW_DIR)
    else:
        ds = load_dataset(hf, split=split, cache_dir=config.GENERAL_COT_RAW_DIR)
    yield from ds


# ---------------------------------------------------------------------------
# 主流程：两遍（统计 → 配额采样），与 build_stage1 一致
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="每源最多处理 N 条（试点用）")
    ap.add_argument("--sources", default=None, help="逗号分隔的源 key，默认全部")
    ap.add_argument("--output", default=config.GENERAL_COT_TRAIN)
    ap.add_argument("--stats-file", default=config.GENERAL_COT_STATS)
    ap.add_argument("--contam", default=None, help="评测集污染语料 JSONL（可选）")
    ap.add_argument("--no-dedup", action="store_true", help="关闭去重")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写文件")
    args = ap.parse_args()

    sources = config.GENERAL_COT_SOURCES
    if args.sources:
        keys = [k.strip() for k in args.sources.split(",") if k.strip()]
        sources = {k: sources[k] for k in keys}

    eval_hashes = load_eval_hashes(args.contam)

    def keepable(key: str, ex: dict):
        """归一化 → 去污染。去重由调用方维护 seen 集。"""
        norm = NORMALIZERS[key](ex)
        if norm is None:
            return None
        if _hash(_norm_text(_user_key(norm))) in eval_hashes:
            return None
        return norm

    # 第一遍：统计每源过滤后（含去重）条数
    counts: dict[str, int] = {}
    seen: set[int] = set()
    for key, spec in sources.items():
        n = 0
        for ex in _iter_source(key, spec):
            kr = keepable(key, ex)
            if kr is None:
                continue
            kh = _hash(_norm_text(_user_key(kr)))
            if not args.no_dedup:
                if kh in seen:
                    continue
                seen.add(kh)
            n += 1
            if args.limit and n >= args.limit:
                break
        counts[key] = n
        print(f"[pass1] {key}: {n} 条 (quota={spec['quota']})")

    rates: dict[str, float] = {}
    for key, spec in sources.items():
        n = counts.get(key, 0)
        rates[key] = min(1.0, spec["quota"] / n) if n else 0.0

    stats = {"counts": counts, "rates": rates}
    if not args.dry_run:
        os.makedirs(os.path.dirname(args.stats_file), exist_ok=True)
        with open(args.stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

    expect = sum(int(counts[k] * rates[k]) for k in sources)
    print(f"[pass2] 预期条数: {expect}")
    if args.dry_run:
        return

    # 第二遍：按保留率确定性采样，写入 JSON 数组（indent=2，与 SupervisedDataset 兼容）
    total = 0
    seen2: set[int] = set()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    f = open(args.output, "w", encoding="utf-8")
    f.write("[\n")
    first = True
    for key, spec in sources.items():
        rate = rates[key]
        n_out = 0
        for ex in _iter_source(key, spec):
            kr = keepable(key, ex)
            if kr is None:
                continue
            kh = _hash(_norm_text(_user_key(kr)))
            if not args.no_dedup:
                if kh in seen2:
                    continue
                seen2.add(kh)
            if common.rng_for(f"{key}:{kh}").random() >= rate:
                continue
            sample = {"message": kr, "source": key}
            if not first:
                f.write(",\n")
            dumped = json.dumps(sample, ensure_ascii=False, indent=2)
            f.write("  " + dumped.replace("\n", "\n  "))
            first = False
            total += 1
            n_out += 1
            if args.limit and n_out >= args.limit:
                break
    f.write("\n]\n")
    f.close()

    print(f"通用 CoT 数据: total={total} -> {args.output}")


if __name__ == "__main__":
    main()
