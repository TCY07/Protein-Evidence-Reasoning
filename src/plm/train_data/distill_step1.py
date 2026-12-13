"""蒸馏 step1 获取回答：喂 entry 证据 + 问题，让 teacher LLM（Qwen3.7-Flash）生成无 CoT 回答。

改用 DashScope batch API（OpenAI 兼容批处理）：流式生成任务 → 分批写 JSONL → 上传创建
batch → 轮询 → 下载结果 → join 回 qa_step1.jsonl。半价、异步、不占本地并发，且天然流式
（不会把全量任务收进内存）。

默认只查询已提交 batch 的状态并收割结果：读 batch_dir/step1_state.jsonl，对未到终态的 batch
查状态，completed 的下载结果 join 回 qa_step1.jsonl。不扫描 train_core.json、不构造请求、
不提交新任务（也不需要读 task_map 之外的训练数据）。每个 batch 的终态写回状态文件，
状态为 joined 的 batch 不再重复查询与下载。

提交新任务需显式加 --submit：扫描 train_core.json，提交未完成/未提交的任务。此时按
done ∪ submitted ∪ 已丢弃 跳过，避免重复提交（不重复计费）；终态异常（failed/expired/
cancelled）的 batch 其任务会重新生成提交。

构造优化：判断题（答案仅 Yes/No）与选择题（答案仅字母）的 ground_truth 本身就是答案，
不必调用 teacher——这类任务（ground_truth 非 None）直接由 ground truth 生成 answer 写入
qa_step1.jsonl；只有答案为开放形式的问题（属性开放 / 宽泛开放，ground_truth 为 None）才
提交 batch 让 teacher 作答。两类行合并写入同一个 qa_step1.jsonl。

不合格的回答（check_content 不过：空回答 / 含 <sequence> 占位 / 「无法回答」类表述）直接丢弃，
不写入 qa_step1.jsonl，并在命令行打印数量；其任务 key 记入 batch_dir/step1_dropped.jsonl，
重跑 --submit 时跳过，不会反复重投。

用法：python -m plm.train_data.distill_step1 [--submit] [--limit N]
                                              [--qa-file PATH] [--batch-dir PATH]
"""
from __future__ import annotations

import argparse
import json
import os

from plm.data import config
from plm.train_data import common, questions

SYSTEM_PROMPT = (
    "You are an expert protein scientist. You are given the fine-grained entries "
    "(domains, families, conserved sites, etc.) identified within a protein's sequence, "
    "together with their positions and functional descriptions. Answer the user's question "
    "about the protein by reasoning from these entries only. Do not invent information not "
    "supported by the entries. If the evidence is insufficient, give a cautious, hedged answer "
    "rather than a confident fabrication. Never mention that you were given entries or data; "
    "answer in natural English as if you had analyzed the protein sequence yourself. "
    "Output only the answer, with no step-by-step reasoning."
)

TEMPERATURE = 0.0
MAX_TOKENS = 2048


def qa_key(pid: str, q: str) -> str:
    return f"{pid}||{q}"


def _state_path(batch_dir: str) -> str:
    return os.path.join(batch_dir, "step1_state.jsonl")


def _dropped_path(batch_dir: str) -> str:
    return os.path.join(batch_dir, "step1_dropped.jsonl")


def _load_state_map(batch_dir: str) -> dict[str, str]:
    """读 step1_state.jsonl，返回 {batch_id: task_map_path}。"""
    return {bid: st["task_map"]
            for bid, st in common.latest_batch_state(_state_path(batch_dir)).items()
            if st.get("kind") == "step1" and st.get("task_map")}


def _task_keys(task_map_path: str) -> set[str]:
    """流式读 task_map，返回其中任务的 {qa_key} 集合（文件不存在返回空）。"""
    keys: set[str] = set()
    if not task_map_path or not os.path.exists(task_map_path):
        return keys
    with open(task_map_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            keys.add(qa_key(row["pid"], row["question"]))
    return keys


def _dropped_keys(batch_dir: str) -> set[str]:
    """已判定不合格而丢弃的任务 {qa_key}（供 --submit 跳过，避免反复重投）。"""
    return {row["qa_key"] for row in common.iter_jsonl(_dropped_path(batch_dir))
            if row.get("qa_key")}


def _iter_new_tasks(skip: set[str], limit: int | None):
    """流式 yield (cid, pid, question, gt, evidence) 未完成且未提交的任务。

    先判 skip 再格式化证据文本：已覆盖的蛋白不做无用的 evidence 构造。
    """
    for rec in common.iter_records(config.AGG_TRAIN_CORE, limit=limit):
        pid = rec.get("id", "")
        entries = rec.get("entries", [])
        if not entries:
            continue
        rng = common.rng_for(pid)
        for q, gt in questions.select_questions(rec, rng):
            if qa_key(pid, q) in skip:
                continue
            yield common.batch_custom_id(pid, q), pid, q, gt, common.format_entry_evidence(entries)


def main() -> None:
    ap = argparse.ArgumentParser(description="蒸馏 step1（默认只查询状态并收割结果，不提交新任务）")
    ap.add_argument("--submit", action="store_true",
                    help="扫描 train_core.json 并提交未提交的任务（默认不扫描、不提交）")
    ap.add_argument("--limit", type=int, default=None, help="配合 --submit：只处理前 N 个蛋白")
    ap.add_argument("--qa-file", default=config.TRAIN_DATA_STEP1_QA)
    ap.add_argument("--batch-dir", default=config.TRAIN_DATA_BATCH_DIR)
    args = ap.parse_args()

    client = common.LLMClient()
    model = client.model
    bc = common.load_batch_config()
    batch_size = bc["size"]
    completion_window = bc["completion_window"]
    poll_interval = bc["poll_interval"]
    poll_timeout = bc["poll_timeout"]
    os.makedirs(args.batch_dir, exist_ok=True)
    state_path = _state_path(args.batch_dir)

    # 已收割的 (pid, q)，只在真正要收割时惰性流式载入（纯查进度不写回时不读 qa 文件）
    done: set[str] = set()
    done_loaded = False
    counters = {"dropped": 0, "dup": 0}

    def load_done() -> set[str]:
        nonlocal done, done_loaded
        if not done_loaded:
            done = {qa_key(x["protein_id"], x["question"])
                    for x in common.iter_jsonl(args.qa_file)}
            done_loaded = True
        return done

    def write_row(meta: dict, content: str) -> bool:
        key = qa_key(meta["pid"], meta["question"])
        if not common.check_content(content):
            counters["dropped"] += 1
            common.append_jsonl(_dropped_path(args.batch_dir), {"qa_key": key})
            return False
        if key in load_done():
            counters["dup"] += 1
            return False
        common.append_jsonl(args.qa_file, {
            "protein_id": meta["pid"],
            "question": meta["question"],
            "answer": content,
            "evidence": meta["evidence"],
            "ground_truth": meta["gt"],
        })
        done.add(key)
        return True

    # 1) 读 state.jsonl：仍未到终态的 batch 需要查询，终态异常的需要提示
    state = {bid: st for bid, st in common.latest_batch_state(state_path).items()
             if st.get("kind") == "step1"}
    task_map_of = {bid: st["task_map"] for bid, st in state.items() if st.get("task_map")}
    to_query = [bid for bid, st in state.items()
                if st.get("status") not in common.BATCH_TERMINAL_STATUS]
    n_abnormal = sum(1 for st in state.values()
                     if st.get("status") in common.BATCH_ABNORMAL_STATUS)

    # 2) 查询状态并收割已完成的结果（默认路径到此结束：不扫描训练数据、不提交新任务）
    n_joined, n_pending = common.harvest_batches(client, to_query, task_map_of, args.batch_dir,
                                                 state_path, "step1", write_row, counters,
                                                 poll_interval, poll_timeout)

    if not args.submit:
        print(f"step1: joined={n_joined}，不合格丢弃={counters['dropped']}，"
              f"重复跳过={counters['dup']}，未收割 {n_pending} 个 batch（未提交新任务）")
        if n_abnormal:
            print(f"[step1] {len(state)} 个 batch 中有 {n_abnormal} 个终态异常"
                  f"（failed/expired/cancelled），加 --submit 重跑可重新生成提交")
        return

    # 3) --submit：扫描 train_core.json，提交未完成的任务（跳过 done ∪ submitted ∪ 已丢弃）
    submitted: set[str] = set()
    for bid in to_query:  # 处理中的 batch，其任务本次不重复提交
        submitted |= _task_keys(task_map_of.get(bid, ""))
    for bid, st in state.items():
        if st.get("status") in common.BATCH_ABNORMAL_STATUS:
            print(f"[step1] batch {bid} 终态异常，其任务本次重新生成提交")

    skip = load_done() | submitted | _dropped_keys(args.batch_dir)
    batch_requests: list[dict] = []
    task_map_rows: list[dict] = []
    batch_no = common.next_batch_no(args.batch_dir, "step1") - 1  # flush 时 +1，接着已有编号往后排
    pending_ids: list[str] = []
    n_submitted = 0

    def flush() -> None:
        nonlocal batch_no, n_submitted
        if not batch_requests:
            return
        batch_no += 1
        input_path = os.path.join(args.batch_dir, f"step1_input_{batch_no}.jsonl")
        map_path = os.path.join(args.batch_dir, f"step1_map_{batch_no}.jsonl")
        with open(input_path, "w", encoding="utf-8") as f:
            for req in batch_requests:
                f.write(json.dumps(req, ensure_ascii=False) + "\n")
        with open(map_path, "w", encoding="utf-8") as f:
            for row in task_map_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        bid = common.submit_batch(client, input_path, map_path, "step1",
                                  state_path, window=completion_window)
        pending_ids.append(bid)
        n_submitted += len(batch_requests)
        print(f"[step1] 提交 batch {bid}: {len(batch_requests)} 条")
        batch_requests.clear()
        task_map_rows.clear()

    n_direct = 0
    for cid, pid, q, gt, evidence in _iter_new_tasks(skip, args.limit):
        if gt is not None:
            # 判断题 Yes/No、选择题字母：答案即 ground truth，直接写入，不调用 teacher
            meta = {"pid": pid, "question": q, "gt": gt, "evidence": evidence}
            if write_row(meta, gt):
                n_direct += 1
            continue
        user = f"Protein entries:\n{evidence}\n\nQuestion: {q}"
        batch_requests.append(common.build_batch_request(
            cid, model, SYSTEM_PROMPT, user, TEMPERATURE, MAX_TOKENS))
        task_map_rows.append({"custom_id": cid, "pid": pid, "question": q,
                              "gt": gt, "evidence": evidence})
        if len(batch_requests) >= batch_size:
            flush()
    flush()

    if n_direct:
        print(f"[step1] 答案由 ground truth 直接确定，未调用 API: {n_direct} 条")

    # 4) 新提交的 batch 查一轮状态（poll_timeout 决定是否等待）
    joined_more, _ = common.harvest_batches(client, pending_ids, _load_state_map(args.batch_dir),
                                            args.batch_dir, state_path, "step1", write_row,
                                            counters, poll_interval, poll_timeout)
    n_joined += joined_more

    print(f"step1: submitted={n_submitted}，直接生成={n_direct}，joined={n_joined}，"
          f"不合格丢弃={counters['dropped']}，重复跳过={counters['dup']} -> {args.qa_file}")


if __name__ == "__main__":
    main()
