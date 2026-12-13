"""M2 蒸馏公共工具：数据加载、entry 证据/描述文本格式化、质量过滤、LLM 客户端（OpenAI 兼容）。

读取 M1 聚合产物 data/aggregated/train_core.json（自包含 entries + target）。
纯函数复用自旧 preprocess.py，但不再依赖其已删除的旧数据文件与硬编码 API key。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time

from plm.data import config


# ---------------------------------------------------------------------------
# 纯函数（复用自 preprocess.py）
# ---------------------------------------------------------------------------
def remove_citation(text: str) -> str:
    """去掉 InterPro/UniProt 描述里的 PubMed / ECO 引文标注。"""
    return re.sub(r"(\s\(PubMed.+?\))|(\s\{ECO.+?\}.)", "", text).strip()


def subsequence(sequence: str, start: int, end: int) -> str:
    """按 1-based 坐标 [start, end] 切子序列。"""
    return sequence[int(start) - 1:int(end)]


# ---------------------------------------------------------------------------
# 流式 JSON 数组读取（train_core.json 较大，避免一次性全量 load 占用过高内存）
# ---------------------------------------------------------------------------
def iter_records(path: str, limit: int | None = None):
    """逐条 yield JSON 数组元素（dict），limit 非空时最多 yield 前 limit 条。

    基于 json.JSONDecoder.raw_decode 按 1MiB 块解码，内存占用与单条记录同量级。
    """
    decoder = json.JSONDecoder()
    count = 0
    buf = ""
    with open(path, encoding="utf-8") as f:
        while True:
            chunk = f.read(1 << 20)  # 1 MiB
            if not chunk:
                break
            buf += chunk
            while True:
                buf = buf.lstrip()
                if not buf:
                    break
                if buf[0] == "]":
                    return
                if buf[0] in "[,":
                    buf = buf[1:]
                    continue
                try:
                    obj, idx = decoder.raw_decode(buf)
                except json.JSONDecodeError:
                    break  # 对象不完整，继续读块
                yield obj
                count += 1
                buf = buf[idx:]
                if limit is not None and count >= limit:
                    return


# ---------------------------------------------------------------------------
# entry → 文本格式化
# ---------------------------------------------------------------------------
def format_taxa(taxa: list[dict]) -> str:
    """[{name, proteins_count}] → "Eukaryota (19898); Metazoa (7517)"，空则 ""。"""
    return "; ".join(
        f"{t.get('name', '')} ({t.get('proteins_count', 0)})"
        for t in (taxa or []) if t.get("name")
    )


def format_entry_evidence(entries: list[dict]) -> str:
    """把蛋白的 entries 整理成可读「细粒度证据」文本（只含 entry 级信息，不含蛋白级标签）。

    供蒸馏 step1/step2 喂给 teacher LLM。
    """
    lines: list[str] = []
    for i, e in enumerate(entries, 1):
        name = e.get("name", "")
        etype = e.get("type", "").replace("_", " ").lower()
        locs = ", ".join(f"{s}-{t}" for s, t in e.get("locations", []))
        desc = remove_citation(e.get("description", ""))
        go = e.get("go_terms", {}) or {}
        go_parts: list[str] = []
        for cat in ("molecular_function", "biological_process", "cellular_component"):
            for g in go.get(cat, []):
                gid = g.get("id", "")
                gname = g.get("name", "")
                go_parts.append(f"{gname} ({gid})" if gid else gname)
        lines.append(f"[Entry {i}] {name} ({etype})")
        if locs:
            lines.append(f"  Positions: {locs}")
        if desc:
            lines.append(f"  Description: {desc}")
        if go_parts:
            lines.append(f"  GO terms: " + "; ".join(go_parts))
        taxa = format_taxa(e.get("taxonomy_distribution", []))
        if taxa:
            lines.append(f"  Taxonomic distribution: {taxa}")
        key_sp = format_taxa(e.get("key_species", []))
        if key_sp:
            lines.append(f"  Key species: {key_sp}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 质量过滤
# ---------------------------------------------------------------------------
_NON_ANSWER = [
    "not provided", "cannot be determined", "not mentioned",
    "no information", "without the sequence", "i cannot answer",
    "insufficient information", "not specified",
]


def check_content(text: str) -> bool:
    """False = 文本为空 / 含 <sequence> 占位 / 是明显的「无法回答」表述，应丢弃。"""
    if not text or not text.strip():
        return False
    if "<sequence>" in text or "<sequence_" in text:
        return False
    low = text.lower()
    return not any(p in low for p in _NON_ANSWER)


# ---------------------------------------------------------------------------
# 确定性 RNG 与 JSONL 读写
# ---------------------------------------------------------------------------
def rng_for(key: str) -> random.Random:
    """基于字符串 key 的确定性 RNG（同一蛋白每次运行选同一组问题，保证断点续跑一致）。"""
    seed = int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:8], "big")
    return random.Random(seed)


def iter_jsonl(path: str):
    """流式逐行 yield JSONL 对象（文件不存在则不 yield），避免整文件读入内存。"""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: str) -> list[dict]:
    """读 JSONL，返回行列表（文件不存在返回空）。"""
    return list(iter_jsonl(path))


def append_jsonl(path: str, obj: dict) -> None:
    """向 JSONL 追加一行（自动建目录，供断点续跑）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# LLM 客户端（OpenAI 兼容接口，读 configs/distill_api.yaml，默认 Qwen3.7-Flash）
# ---------------------------------------------------------------------------
def load_llm_config(cfg_path: str | None = None) -> dict:
    """读蒸馏 API 配置文件（YAML），返回 {"model", "base_url", "api_key"}。

    优先级：环境变量 > 配置文件。可用 DASHSCOPE_API_KEY / DASHSCOPE_BASE_URL
    覆盖配置文件里的 api_key / base_url（便于在共享机器上不落盘密钥）。
    """
    import yaml
    path = cfg_path or config.DISTILL_API_CONFIG
    cfg: dict = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    return {
        "model": cfg.get("model") or "qwen3.7-flash",
        "base_url": os.environ.get("DASHSCOPE_BASE_URL") or cfg.get("base_url") or "",
        "api_key": os.environ.get("DASHSCOPE_API_KEY") or cfg.get("api_key") or "",
    }


def load_batch_config(cfg_path: str | None = None) -> dict:
    """读蒸馏 API 配置里的 batch 段，返回 {size, completion_window, poll_interval, poll_timeout}。

    未配置时用默认值；poll_timeout=0 表示不设客户端轮询超时（一直轮询到 batch 终态）。
    """
    import yaml
    path = cfg_path or config.DISTILL_API_CONFIG
    batch: dict = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            batch = (yaml.safe_load(f) or {}).get("batch") or {}
    return {
        "size": int(batch.get("size") or 20000),
        "completion_window": batch.get("completion_window") or "24h",
        "poll_interval": int(batch.get("poll_interval") or 60),
        "poll_timeout": int(batch.get("poll_timeout") or 0),
    }


class LLMClient:
    def __init__(self, cfg: dict | None = None):
        from openai import OpenAI
        cfg = cfg or load_llm_config()
        self.model = cfg["model"]
        base_url = cfg.get("base_url") or ""
        api_key = cfg.get("api_key") or ""
        if not api_key:
            raise RuntimeError("未配置 api_key：请填写 configs/distill_api.yaml，或 export DASHSCOPE_API_KEY")
        if not base_url:
            raise RuntimeError("未配置 base_url：请填写 configs/distill_api.yaml，或 export DASHSCOPE_BASE_URL")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, system: str, user: str, temperature: float = 0.0,
             max_tokens: int = 2048, max_retries: int = 3) -> str:
        """单轮 chat，带简单重试（网络抖动/限流）。"""
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as e:  # noqa: BLE001 —— 网络/限流错误统一重试
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM 调用失败（重试 {max_retries} 次后）: {last_err}")


# ---------------------------------------------------------------------------
# batch API（OpenAI 兼容批处理：提交 JSONL → 异步处理 → 下载结果）
# 半价、异步、不占本地并发，用于全量蒸馏；断点续跑靠 batch_state.jsonl 记录 batch_id。
# ---------------------------------------------------------------------------
def batch_custom_id(pid: str, q: str) -> str:
    """batch 请求 custom_id（≤256 字符、唯一）：{pid}__{md5(q) 前 12 位}。"""
    return f"{pid}__{hashlib.md5(q.encode('utf-8')).hexdigest()[:12]}"


def build_batch_request(custom_id: str, model: str, system: str, user: str,
                        temperature: float, max_tokens: int) -> dict:
    """构造一条 OpenAI Batch API 请求行（DashScope 兼容）。"""
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    }


# 状态文件中 batch 的终态。discarded = 结果已作废（不再查询/下载，也不重新提交）；
# failed/expired/cancelled 为服务端终态异常（提交阶段其任务会重新生成提交）
BATCH_TERMINAL_STATUS = ("joined", "discarded", "failed", "expired", "cancelled")
BATCH_ABNORMAL_STATUS = ("failed", "expired", "cancelled")


def read_batch_state(state_path: str) -> list[dict]:
    """读 batch 状态文件（batch_state.jsonl），返回已提交 batch 的记录列表。"""
    return read_jsonl(state_path)


def latest_batch_state(state_path: str) -> dict[str, dict]:
    """读 batch 状态文件，返回 {batch_id: 最新记录}（同一 batch 后写的记录覆盖先写的）。

    无 batch_id 的记录（如提交阶段完成标记）不在此返回。
    """
    out: dict[str, dict] = {}
    for st in read_batch_state(state_path):
        bid = st.get("batch_id")
        if bid:
            out[bid] = st
    return out


def set_batch_status(state_path: str, batch_id: str, status: str) -> None:
    """把 batch 状态写回状态文件（追加一条同 batch_id 的完整记录，读时后写覆盖先写）。"""
    rec = latest_batch_state(state_path).get(batch_id)
    if rec:
        append_jsonl(state_path, {**rec, "status": status})


def next_batch_no(batch_dir: str, kind: str) -> int:
    """下一批 {kind}_input_N.jsonl 的编号 = 已有最大编号 + 1。

    已提交 batch 的 task_map 仍被状态文件引用，序号从 1 重排会把旧文件覆盖掉，
    其结果就再也 join 不回来。
    """
    n = 0
    for name in os.listdir(batch_dir):
        m = re.fullmatch(rf"{re.escape(kind)}_input_(\d+)\.jsonl", name)
        if m:
            n = max(n, int(m.group(1)))
    return n + 1


def submit_batch(client: LLMClient, input_path: str, task_map_path: str,
                 kind: str, state_path: str, window: str = "24h") -> str:
    """上传 batch 输入文件、创建 batch 任务，并把状态追加到 state_path。返回 batch_id。"""
    with open(input_path, "rb") as f:
        file_obj = client.client.files.create(file=f, purpose="batch")
    batch = client.client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window=window,
    )
    append_jsonl(state_path, {
        "batch_id": batch.id,
        "input_file_id": file_obj.id,
        "task_map": task_map_path,
        "kind": kind,
        "status": "submitted",
    })
    return batch.id


def poll_batch(client: LLMClient, batch_id: str) -> str:
    """查询 batch 状态（非阻塞），返回状态字符串。"""
    return client.client.batches.retrieve(batch_id).status


def download_batch_result(client: LLMClient, batch_id: str, out_path: str) -> bool:
    """下载已完成 batch 的结果 JSONL 到 out_path。返回是否成功下载。"""
    batch = client.client.batches.retrieve(batch_id)
    if batch.status != "completed" or not batch.output_file_id:
        return False
    client.client.files.content(batch.output_file_id).write_to_file(out_path)
    return True


def read_batch_result(result_path: str) -> dict[str, str]:
    """读 batch 结果 JSONL，返回 {custom_id: content}（仅 status_code==200 的成功行）。"""
    out: dict[str, str] = {}
    with open(result_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            resp = row.get("response", {}) or {}
            if resp.get("status_code") != 200:
                continue
            body = resp.get("body", {}) or {}
            choices = body.get("choices", [])
            if not choices:
                continue
            msg = choices[0].get("message", {}) or {}
            out[row.get("custom_id", "")] = (msg.get("content") or "").strip()
    return out


def join_batch_result(result_path: str, task_map_path: str, write_row,
                      stats: dict | None = None) -> int:
    """把 batch 结果 join 回 task_map（流式读 task_map），对每条调 write_row(meta, content)。

    write_row 返回 True 表示该条有效并已写出；返回 False 表示丢弃（如 check_content 不过）。
    返回有效条数。stats 非空时填入 {"result_rows", "map_rows", "matched"}，供调用方校验
    map 与结果是否匹配（结果条数多于 map 条数、或一条都匹配不上，说明 map 与结果不对应）。
    """
    result = read_batch_result(result_path)  # {custom_id: content}
    n = 0
    map_rows = 0
    matched = 0
    with open(task_map_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            map_rows += 1
            meta = json.loads(line)
            content = result.get(meta.get("custom_id", ""))
            if content is None:
                continue
            matched += 1
            if write_row(meta, content):
                n += 1
    if stats is not None:
        stats.update(result_rows=len(result), map_rows=map_rows, matched=matched)
    return n


def harvest_batches(client: LLMClient, batch_ids: list[str], task_map_of: dict[str, str],
                    batch_dir: str, state_path: str, kind: str, write_row, counters: dict,
                    poll_interval: int = 60, poll_timeout: int = 0) -> tuple[int, int]:
    """轮询 batch：completed → 下载结果 join 并把状态记为 joined，处理中的打印当前状态。

    返回 (join 有效条数, 退出时仍未收割的 batch 数)。counters 的 "dropped"/"dup" 由 write_row
    累加，此处只报告增量。poll_timeout>0 时为最长等待秒数，超过即退出（batch 仍在服务端跑，
    重跑可续传）；poll_timeout<=0 表示不设超时，轮询到全部完成。

    结果条数多于 task_map 条数、或一条都命中不上，说明 map 与结果不对应（例如 map 被覆盖），
    此时打印警告且不标记 joined，避免静默丢数据。
    """
    pending = list(batch_ids)
    total = 0
    stuck = 0
    start = time.time()
    while pending:
        still: list[str] = []
        for bid in pending:
            task_map = task_map_of.get(bid, "")
            try:
                status = poll_batch(client, bid)
            except Exception as e:  # noqa: BLE001 —— 查询抖动重试
                print(f"[{kind}] 查询 batch {bid} 失败: {e}，稍后重试")
                still.append(bid)
                continue
            if status == "completed":
                result_path = os.path.join(batch_dir, f"{kind}_result_{bid}.jsonl")
                if not download_batch_result(client, bid, result_path):
                    print(f"[{kind}] batch {bid} 结果下载失败，稍后重试")
                    still.append(bid)
                    continue
                before = (counters.get("dropped", 0), counters.get("dup", 0))
                stats: dict = {}
                n = join_batch_result(result_path, task_map, write_row, stats)
                total += n
                print(f"[{kind}] 收割 batch {bid}: joined {n}，不合格丢弃 "
                      f"{counters.get('dropped', 0) - before[0]}，重复跳过 "
                      f"{counters.get('dup', 0) - before[1]}")
                if stats["result_rows"] and (stats["matched"] == 0
                                             or stats["result_rows"] > stats["map_rows"]):
                    print(f"[{kind}] 警告: batch {bid} 结果 {stats['result_rows']} 条与 task_map "
                          f"{stats['map_rows']} 条不匹配（命中 {stats['matched']} 条），"
                          f"本次不标记 joined，需先修复 {task_map}")
                    stuck += 1
                    continue
                set_batch_status(state_path, bid, "joined")
            elif status in BATCH_ABNORMAL_STATUS:
                set_batch_status(state_path, bid, status)
                print(f"[{kind}] batch {bid} 终态异常: {status}，其任务未写入")
            else:
                print(f"[{kind}] batch {bid} 处理中: {status}")
                still.append(bid)
        pending = still
        if not pending:
            break
        waited = time.time() - start
        if poll_timeout > 0 and waited >= poll_timeout:
            print(f"[{kind}] 轮询超时（{poll_timeout}s），剩余 {len(pending)} 个 batch 未完成；重跑可续传")
            break
        time.sleep(poll_interval if poll_timeout <= 0 else min(poll_interval, poll_timeout - waited))
    return total, len(pending) + stuck
