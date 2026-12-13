"""蒸馏 finetune 数据的 CoT：喂「蛋白注释 + entry 证据 + 问题 + 最终答案」，让 teacher LLM
（Qwen3.7-Flash）生成与答案匹配的思考过程。

与 Stage2 蒸馏 step2 的差别只在喂给 teacher 的信息面：这里给的是蛋白级注释（t₀ 的功能描述 /
GO / EC / 亚细胞定位 / 通路 / 物种）加 entry 证据，Stage2 只给 entry 级证据。答案不经 teacher
生成——finetune 的答案由 t₀ 注释唯一确定，已由 ``build_finetune_qa`` 落盘。

用 DashScope batch API（OpenAI 兼容批处理）：流式读 finetune_qa.jsonl → 分批写 JSONL → 上传
创建 batch → 轮询 → 下载结果 → join 回 finetune_cot.jsonl。半价、异步、不占本地并发，且流式读
（不把全量行收进内存）。

默认只查询已提交 batch 的状态并收割结果：读 batch_dir/ft_cot_state.jsonl，对未到终态的 batch
查状态，completed 的下载结果 join 回 finetune_cot.jsonl。不读 qa 文件、不构造请求、不提交新
任务。每个 batch 的终态写回状态文件，状态为 joined 的 batch 不再重复查询与下载。

提交新任务需显式加 --submit：流式读 finetune_qa.jsonl，提交未完成/未提交的任务。此时按
done ∪ submitted 跳过，避免重复提交（不重复计费）；终态异常（failed/expired/cancelled）的
batch 其任务会重新生成提交。

不合格的 CoT（check_content 不过：空回答 / 含 <sequence> 占位 / 「无法回答」类表述）直接丢弃，
不写入 cot 文件，并在命令行打印数量；TEMPERATURE=0.6，重采样有可能得到合格 CoT，重跑 --submit
时允许再试。

用法：python -m plm.train_data.distill_finetune [--submit]
                                                [--qa-file PATH] [--cot-file PATH] [--batch-dir PATH]
"""
from __future__ import annotations

import argparse
import json
import os

from plm.data import config
from plm.train_data import common

SYSTEM_PROMPT = (
    "You are an expert protein scientist writing out your own analysis of a protein, ending in "
    "the answer to the question below. The protein's properties are known to you: its global "
    "attributes (function, GO terms, EC number, catalytic activity, subcellular location, "
    "pathway, source organism) and the fine-grained features found within its sequence (domains, "
    "families, conserved sites, etc.) with their positions and descriptions; the final answer is "
    "given as well. Produce the step-by-step reasoning that leads to that answer. The reasoning "
    "must: (1) first describe which features the sequence contains and where they lie; (2) then "
    "explain what those features and the protein's properties imply about the answer; (3) finally "
    "reach a conclusion consistent with the answer. Write every sentence as a statement about the "
    "protein itself, in the voice of an expert who has just analyzed it; do not describe "
    "documents, records or datasets, and never refer to where information came from - no "
    "'the annotations say', no 'the entries show', no 'the evidence', no 'the provided/available "
    "data'. For example, write 'The protein contains a Myb DNA-binding domain (residues 12-105) "
    "and acts as a transcription factor', not 'The annotations state that the protein acts as a "
    "transcription factor'. Do not contradict the answer. Do not use '<sequence>' tags. Output "
    "only the reasoning, with no headings or meta-commentary."
)

TEMPERATURE = 0.6
MAX_TOKENS = 4096

KIND = "ft_cot"


def qa_key(pid: str, q: str) -> str:
    return f"{pid}||{q}"


def _state_path(batch_dir: str) -> str:
    return os.path.join(batch_dir, f"{KIND}_state.jsonl")


def _load_state_map(batch_dir: str) -> dict[str, str]:
    """读 ft_cot_state.jsonl，返回 {batch_id: task_map_path}。"""
    return {bid: st["task_map"]
            for bid, st in common.latest_batch_state(_state_path(batch_dir)).items()
            if st.get("kind") == KIND and st.get("task_map")}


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


def _iter_new_qa(qa_file: str, skip: set[str]):
    """流式 yield 未完成且未提交的 qa 行（dict，含 task/question/answer/evidence）。"""
    for r in common.iter_jsonl(qa_file):
        if qa_key(r["protein_id"], r["question"]) in skip:
            continue
        yield r


def main() -> None:
    ap = argparse.ArgumentParser(description="蒸馏 finetune CoT（默认只查询状态并收割结果，不提交新任务）")
    ap.add_argument("--submit", action="store_true",
                    help="读 finetune_qa.jsonl 并提交未提交的任务（默认不扫描、不提交）")
    ap.add_argument("--qa-file", default=config.FINETUNE_QA)
    ap.add_argument("--cot-file", default=config.FINETUNE_COT)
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

    # 已收割的 (pid, q)，只在真正要收割时惰性流式载入（文件不存在视为空）
    done: set[str] = set()
    done_loaded = False
    counters = {"dropped": 0, "dup": 0}

    def load_done() -> set[str]:
        nonlocal done, done_loaded
        if not done_loaded:
            done = {qa_key(r["protein_id"], r["question"])
                    for r in common.iter_jsonl(args.cot_file)}
            done_loaded = True
        return done

    def write_row(meta: dict, content: str) -> bool:
        key = qa_key(meta["pid"], meta["question"])
        if not common.check_content(content):
            counters["dropped"] += 1
            return False
        if key in load_done():
            counters["dup"] += 1
            return False
        common.append_jsonl(args.cot_file, {
            "protein_id": meta["pid"],
            "task": meta["task"],
            "question": meta["question"],
            "answer": meta["answer"],
            "think": content,
        })
        done.add(key)
        return True

    # 1) 读 state.jsonl：仍未到终态的 batch 需要查询，终态异常的需要提示
    state = {bid: st for bid, st in common.latest_batch_state(state_path).items()
             if st.get("kind") == KIND}
    task_map_of = {bid: st["task_map"] for bid, st in state.items() if st.get("task_map")}
    to_query = [bid for bid, st in state.items()
                if st.get("status") not in common.BATCH_TERMINAL_STATUS]
    n_abnormal = sum(1 for st in state.values()
                     if st.get("status") in common.BATCH_ABNORMAL_STATUS)

    # 2) 查询状态并收割已完成的结果（默认路径到此结束：不读 qa、不提交新任务）
    n_joined, n_pending = common.harvest_batches(client, to_query, task_map_of, args.batch_dir,
                                                 state_path, KIND, write_row, counters,
                                                 poll_interval, poll_timeout)

    if not args.submit:
        print(f"finetune CoT: joined={n_joined}，不合格丢弃={counters['dropped']}，"
              f"重复跳过={counters['dup']}，未收割 {n_pending} 个 batch（未提交新任务）")
        if n_abnormal:
            print(f"[{KIND}] {len(state)} 个 batch 中有 {n_abnormal} 个终态异常"
                  f"（failed/expired/cancelled），加 --submit 重跑可重新生成提交")
        return

    # 3) --submit：流式读 finetune_qa.jsonl，提交未完成的任务（跳过 done ∪ submitted）
    submitted: set[str] = set()
    for bid in to_query:  # 处理中的 batch，其任务本次不重复提交
        submitted |= _task_keys(task_map_of.get(bid, ""))
    for bid, st in state.items():
        if st.get("status") in common.BATCH_ABNORMAL_STATUS:
            print(f"[{KIND}] batch {bid} 终态异常，其任务本次重新生成提交")

    skip = load_done() | submitted
    batch_requests: list[dict] = []
    task_map_rows: list[dict] = []
    batch_no = common.next_batch_no(args.batch_dir, KIND) - 1  # flush 时 +1，接着已有编号往后排
    pending_ids: list[str] = []
    n_submitted = 0

    def flush() -> None:
        nonlocal batch_no, n_submitted
        if not batch_requests:
            return
        batch_no += 1
        input_path = os.path.join(args.batch_dir, f"{KIND}_input_{batch_no}.jsonl")
        map_path = os.path.join(args.batch_dir, f"{KIND}_map_{batch_no}.jsonl")
        with open(input_path, "w", encoding="utf-8") as f:
            for req in batch_requests:
                f.write(json.dumps(req, ensure_ascii=False) + "\n")
        with open(map_path, "w", encoding="utf-8") as f:
            for row in task_map_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        bid = common.submit_batch(client, input_path, map_path, KIND,
                                  state_path, window=completion_window)
        pending_ids.append(bid)
        n_submitted += len(batch_requests)
        print(f"[{KIND}] 提交 batch {bid}: {len(batch_requests)} 条")
        batch_requests.clear()
        task_map_rows.clear()

    for r in _iter_new_qa(args.qa_file, skip):
        pid = r["protein_id"]
        q = r["question"]
        cid = common.batch_custom_id(pid, q)
        user = (f"Protein information:\n{r.get('evidence', '')}\n\n"
                f"Question: {q}\n\nFinal answer: {r['answer']}")
        batch_requests.append(common.build_batch_request(
            cid, model, SYSTEM_PROMPT, user, TEMPERATURE, MAX_TOKENS))
        task_map_rows.append({"custom_id": cid, "pid": pid, "task": r.get("task", ""),
                              "question": q, "answer": r["answer"]})
        if len(batch_requests) >= batch_size:
            flush()
    flush()

    # 4) 新提交的 batch 查一轮状态（poll_timeout 决定是否等待）
    joined_more, _ = common.harvest_batches(client, pending_ids, _load_state_map(args.batch_dir),
                                            args.batch_dir, state_path, KIND, write_row,
                                            counters, poll_interval, poll_timeout)
    n_joined += joined_more

    print(f"finetune CoT: submitted={n_submitted}，joined={n_joined}，"
          f"不合格丢弃={counters['dropped']}，重复跳过={counters['dup']} -> {args.cot_file}")


if __name__ == "__main__":
    main()
