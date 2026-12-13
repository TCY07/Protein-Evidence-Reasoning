"""M3 Stage3 (GRPO) 数据构造：从 train_core 的 entries 构造任务 prompt + reward 参照索引。

**数据边界**：只读 ``id`` / ``sequence`` / ``entries`` 三个字段，
``target``（蛋白级 GO / EC / 亚细胞定位 / 催化活性 / function / pathway）不进入 prompt，
也不进入 reward 参照。脚本出口做三项审计：

1. 读字段白名单——每条记录进入处理前被裁成 ``{id, sequence, entries}``；
2. prompt 泄漏扫描——除"指代式提问"任务按其白名单注入的 entry 名外，prompt 中不得出现
   该蛋白其它 entry 的名字；
3. 题面形态——每个 prompt 恰好一个 ``<sequence>`` 占位符，且题面不含残基序列片段。

任务共 9 个（口径见 ``src/plm/reward/correctness.py``）：``entry_list`` / ``entry_locate`` /
``entry_locate_fmt`` / ``fragment_entry`` / ``entry_present`` / ``go_judge`` / ``go_choice`` /
``entry_choice`` / ``seq_property``。判断题与选择题的题型、以及"负例取同源术语"的做法对齐
Stage2 的蒸馏数据（``plm.train_data.questions``），使 RL 在 SFT 学过的作答形态上精修。

流程（三遍流式处理，内存占用与单条记录同量级）：

```
pass 0  train_core → 全库哈希采样出的蛋白 id 集合（--limit）
pass 1  train_core → entry 名池 + 频次（负例兜底池）
pass 2  train_core → 候选 prompt（candidates_{train,dev}.jsonl）+ 参照索引（gt_index.jsonl）+ 审计
pass 3  candidates → 按任务配额下采样 → grpo_train.jsonl / grpo_dev.jsonl + stats.json
```

用法：
  python -m plm.train_data.build_rl_prompts              # 全量
  python -m plm.train_data.build_rl_prompts --limit 300  # 全库随机取 300 个蛋白
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

from plm.data import config
from plm.reward import parsers
from plm.reward.gt_index import covering_entry_ids
from plm.train_data import common, questions

# ---------------------------------------------------------------------------
# 任务定义
# ---------------------------------------------------------------------------
MIN_FRAGMENT_LEN = 20          # fragment_entry 出题所需的最小区间长度
CHOICE_N = 4                   # entry_choice 的选项数（go_choice 的见 config.RL_GO_CHOICE_N）
# 残基序列片段（题面里不应出现）。要求整词为大写残基字母且不短于 8 个：CRISPR 这类全大写缩写
# 恰好由残基字母组成，阈值放宽到 6 会把 "CRISPR-associated endonuclease" 误判成序列。
RESIDUE_RUN_RE = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]{8,}\b")
# 选择题的选项行（``A) 名称``）：题面必须展示的部分，泄漏扫描前整行掩掉
CHOICE_LINE_RE = re.compile(rf"^[{parsers.CHOICE_LETTERS}]\) .*$", re.MULTILINE)

QUESTIONS = {
    "entry_list": (
        "List every InterPro entry present in this protein.\n"
        'Output one entry name per line, each line starting with "- ", and nothing else.'
    ),
    "entry_locate": 'Which residues of this protein are covered by the "{name}" entry? Give the residue range(s).',
    "entry_locate_fmt": (
        'Which residues of this protein are covered by the "{name}" entry? '
        'Output one range per line, each written as "start-end" (e.g. "12-45"), and nothing else.'
    ),
    "fragment_entry": (
        "The region {start}-{end} of this protein is a functional unit. Which InterPro entry "
        "does it represent? State its name."
    ),
    "entry_present": 'Based on its sequence, does this protein contain the "{name}" entry? Answer only Yes or No.',
    "entry_choice": (
        "Which of the following InterPro entries is present in this protein?\n"
        "A) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer only the letter."
    ),
    "go_choice": (
        "Which of the following GO terms is associated with this protein?\n"
        "{opts}\nAnswer only the letter."
    ),
    "seq_property": "Is this protein sequence longer than {n} residues? Answer only Yes or No.",
}
# go_judge 的三套模板，与 Stage2 的 JUDGEMENT_TEMPLATES 同款（按 GO aspect 选）
GO_JUDGE_TEMPLATES = {
    "F": 'Based on its sequence, does this protein exhibit "{term}" activity? Answer only Yes or No.',
    "P": 'Based on its sequence, is this protein involved in "{term}"? Answer only Yes or No.',
    "C": 'Based on its sequence, is this protein localized to the "{term}"? Answer only Yes or No.',
}
# "指代式提问"任务：prompt 中按白名单注入一个 entry 名（其余任务不得出现 entry 名）
REFERENTIAL_TASKS = ("entry_locate", "entry_locate_fmt", "entry_present", "entry_choice")


def _option_block(option_ids: list[str], names: dict[str, str]) -> str:
    """选择题的选项块：每行一个 ``字母) 名称``，字母取自 ``parsers.CHOICE_LETTERS``。"""
    return "\n".join(f"{parsers.CHOICE_LETTERS[i]}) {names.get(eid, '')}"
                     for i, eid in enumerate(option_ids))


def is_dev(protein_id: str, permille: int) -> bool:
    """按蛋白 id 哈希确定性划分 dev（与流式顺序无关）。"""
    digest = hashlib.md5(protein_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 1000 < permille


def _keep(protein_id: str, task: str, question: str, total: int, quota: int) -> bool:
    """按确定性哈希近似下采样（total/quota 为下采样前的计数与配额）。"""
    if quota >= total:
        return True
    digest = hashlib.md5(f"{protein_id}|{task}|{question}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % total < quota


# ---------------------------------------------------------------------------
# pass 0：蛋白采样
# ---------------------------------------------------------------------------
def sample_protein_ids(limit: int | None) -> set[str] | None:
    """全库哈希采样：按 ``md5(蛋白 id)`` 排序取前 ``limit`` 个；``limit`` 为空则返回 None（全量）。

    不取文件序前 N 个：``train_core`` 的记录顺序是数据准备的副产物，按序截取会带进与内容
    无关的偏置，且扩规模时样本整体换掉。哈希序与顺序无关、可复现，扩规模只是在尾部追加。
    """
    if not limit:
        return None
    ranked = sorted(
        (hashlib.md5(raw["id"].encode("utf-8")).hexdigest(), raw["id"])
        for raw in common.iter_records(config.AGG_TRAIN_CORE) if raw.get("id")
    )
    return {pid for _, pid in ranked[:limit]}


# ---------------------------------------------------------------------------
# pass 1：entry 名池与频次
# ---------------------------------------------------------------------------
def collect_entry_pool(sample: set[str] | None) -> tuple[dict[str, str], Counter]:
    """流式统计 top-k entry 的名字与出现蛋白数（负例兜底池）。"""
    top_k = set(json.load(open(config.TOP_K_ENTRIES_JSON, encoding="utf-8")))
    names: dict[str, str] = {}
    freq: Counter = Counter()
    for raw in common.iter_records(config.AGG_TRAIN_CORE):
        if sample is not None and raw.get("id") not in sample:
            continue
        for entry in raw.get("entries", []):
            entry_id = entry.get("entry_id", "")
            if entry_id in top_k:
                names.setdefault(entry_id, entry.get("name", ""))
                freq[entry_id] += 1
    return names, freq


def negative_pool(names: dict[str, str], freq: Counter, size: int) -> list[str]:
    """负例兜底池：按覆盖蛋白数取前 size 个高频 entry。"""
    ranked = sorted(freq, key=lambda k: (-freq[k], k))
    return [k for k in ranked[:size] if names.get(k)]


# ---------------------------------------------------------------------------
# 难负例：与本体条目功能同源的条目
# ---------------------------------------------------------------------------
def load_entry_go(path: str) -> tuple[dict[str, set[str]], dict[str, list[str]], dict[str, str]]:
    """读 entry_info.json，返回 (entry → GO 编号集合, GO 编号 → 条目列表, GO 编号 → 术语名)。"""
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    entry_go: dict[str, set[str]] = {}
    go_to_entries: dict[str, list[str]] = defaultdict(list)
    go_names: dict[str, str] = {}
    for entry_id, entry in info.items():
        ids = {t.get("id", "") for terms in (entry.get("go_terms") or {}).values() for t in terms}
        ids.discard("")
        if not ids:
            continue
        entry_go[entry_id] = ids
        for go_id in sorted(ids):
            go_to_entries[go_id].append(entry_id)
        for terms in (entry.get("go_terms") or {}).values():
            for term in terms:
                if term.get("id") and term.get("name"):
                    go_names.setdefault(term["id"], term["name"])
    return entry_go, dict(go_to_entries), go_names


def hard_negative_pool(own_ids: set[str], own_go: set[str], top_k: set[str],
                       go_to_entries: dict[str, list[str]], fallback: list[str]) -> list[str]:
    """与本体条目功能同源的候选负例：其 GO 术语与本体条目的 GO 术语互为 sibling。

    随机高频条目与本题蛋白多半八竿子打不着，模型不看序列也能答对，组内 8 条采样全对、
    这组就没有梯度。同源条目才是"看着该有、实际没有"的难负例。无同源条目可用时退回高频池。
    """
    sibling_go: set[str] = set()
    for go_id in own_go:
        sibling_go.update(questions.sibling_go_ids(go_id))
    cands = {eid for g in sibling_go for eid in go_to_entries.get(g, ())}
    cands = sorted(cands & top_k - own_ids)
    return cands or fallback


# ---------------------------------------------------------------------------
# pass 2：候选 prompt 与参照索引
# ---------------------------------------------------------------------------
def _norm_entries(raw_entries: list[dict], top_k: set[str]) -> list[dict]:
    """把 entries 裁成参照所需的最小结构（id / name / type / locations / go）。"""
    out: list[dict] = []
    for entry in raw_entries:
        entry_id = entry.get("entry_id", "")
        if entry_id not in top_k:
            continue
        go_pairs: list[list[str]] = []
        seen_go: set[str] = set()
        for terms in (entry.get("go_terms", {}) or {}).values():
            for term in terms:
                go_id, go_name = term.get("id", ""), term.get("name", "")
                if go_id and go_id not in seen_go:
                    seen_go.add(go_id)
                    go_pairs.append([go_id, go_name])
        out.append({
            "id": entry_id,
            "name": entry.get("name", ""),
            "type": entry.get("type", ""),
            "locations": [[int(s), int(e)] for s, e in entry.get("locations", [])],
            "go": go_pairs,
        })
    return out


def _candidates(protein_id: str, seq_len: int, entries: list[dict], pool: list[str],
                top_k: set[str], names: dict[str, str],
                go_to_entries: dict[str, list[str]], go_names: dict[str, str]) -> list[dict]:
    """为一个蛋白生成候选 prompt（确定性 RNG，同输入重复运行结果一致）。

    每个任务先备齐它的候选，再由 ``emit`` 按 ``RL_CANDS_PER_TASK`` 取样。判断题的两种极性放在
    同一个候选池里取：配额降到 1 时两极性各落在约一半蛋白上，题面比例不失衡；配额为 2 时两种
    极性都会出题。

    真值特异性过滤：entry_locate 的真值须覆盖链长的 [RL_MIN_TRUTH_COVERAGE,
    RL_MAX_TRUTH_COVERAGE]。覆盖整条链时"答 1..L"本身即是解；覆盖过窄时任何作答都趋近 0、
    组内只剩噪声。
    """
    rng = common.rng_for(protein_id)
    # 题面变体用独立 RNG：取样顺序若与主 RNG 交织，会连带改变后续任务的选题。
    fmt_rng = common.rng_for(f"{protein_id}:entry_locate_fmt")
    rows: list[dict] = []

    def emit(task: str, cands: list[dict], picker=rng) -> None:
        """按配额从该任务的候选里取样，落成 prompt 行（候选少于配额时全取）。"""
        for cand in picker.sample(cands, min(config.RL_CANDS_PER_TASK[task], len(cands))):
            rows.append({
                "protein_id": protein_id,
                "task": task,
                "given_entry": None,
                "fragment": None,
                "given_term": None,
                "choices": None,
                **cand,
            })

    own_ids = {e["id"] for e in entries}
    own_keys = {parsers.name_token_key(e["name"]) for e in entries if e["name"]}
    own_go = {go_id for e in entries for go_id, _ in e["go"]}
    negatives = [eid for eid in hard_negative_pool(own_ids, own_go, top_k, go_to_entries, pool)
                 if names.get(eid) and parsers.name_token_key(names[eid]) not in own_keys]

    # T1 列全 entry（entry 数过多时答案不可穷举，跳过）
    if 1 <= len(entries) <= config.RL_MAX_ENTRIES_E1:
        emit("entry_list", [{"question": QUESTIONS["entry_list"]}])

    # T2 给 entry 名问区间（真值过宽或过窄、或区段过多的条目都不出题）。
    # 同一批条目出两种题面：自由文本与"每行一个 start-end"，后者判据多一道格式门控。
    lo = config.RL_MIN_TRUTH_COVERAGE * seq_len
    hi = config.RL_MAX_TRUTH_COVERAGE * seq_len
    loc_entries = [
        e for e in entries
        if e["locations"]
        and len(e["locations"]) <= config.RL_MAX_TRUTH_SEGMENTS
        and lo <= len(parsers.covered_residues(e["locations"])) <= hi
    ]
    emit("entry_locate", [
        {"question": QUESTIONS["entry_locate"].format(name=e["name"]), "given_entry": e["id"]}
        for e in loc_entries
    ])
    emit("entry_locate_fmt", [
        {"question": QUESTIONS["entry_locate_fmt"].format(name=e["name"]), "given_entry": e["id"]}
        for e in loc_entries
    ], fmt_rng)

    # T3 给区间问 entry。窗口取某条目最长的一段位置；真值取"单段位置完整包含该窗口"的条目
    #（与 reward 侧同一口径）。真值集过大时答案含该蛋白多数条目，该题跳过。窗口去重：多个条目
    # 共用同一段位置时重复出题只是同一道题的副本。
    windows = set()
    for entry in entries:
        if not entry["locations"]:
            continue
        start, end = max(entry["locations"], key=lambda loc: loc[1] - loc[0])
        if end - start + 1 < MIN_FRAGMENT_LEN:
            continue
        truth = covering_entry_ids(((e["id"], e["locations"]) for e in entries), (start, end))
        if 0 < len(truth) <= config.RL_MAX_WINDOW_TRUTH:
            windows.add((start, end))
    emit("fragment_entry", [
        {"question": QUESTIONS["fragment_entry"].format(start=start, end=end), "fragment": [start, end]}
        for start, end in sorted(windows)
    ])

    # T4 是否含有某 entry（正例 + 难负例）
    present = []
    if entries:
        entry = rng.choice(entries)
        present.append({"question": QUESTIONS["entry_present"].format(name=entry["name"]),
                        "given_entry": entry["id"]})
    if negatives:
        neg_id = rng.choice(negatives)
        present.append({"question": QUESTIONS["entry_present"].format(name=names[neg_id]),
                        "given_entry": neg_id})
    emit("entry_present", present)

    # T5 是否具有某个功能（正例 + 难负例；题面按正例的 aspect 选模板）
    judged = []
    pos_terms = [(go_id, go_name) for e in entries for go_id, go_name in e["go"] if go_name]
    if pos_terms:
        go_id, term = rng.choice(pos_terms)
        aspect = questions.go_term_aspect(go_id)
        if aspect in GO_JUDGE_TEMPLATES:
            judged.append({"question": GO_JUDGE_TEMPLATES[aspect].format(term=term),
                           "given_term": go_id})
            sib_ids = [g for g in questions.sibling_go_ids(go_id)
                       if g not in own_go and go_names.get(g)]
            if sib_ids:
                neg_go = rng.choice(sib_ids)
                judged.append({"question": GO_JUDGE_TEMPLATES[aspect].format(term=go_names[neg_go]),
                               "given_term": neg_go})
    emit("go_judge", judged)

    # T5b GO 术语 N 选 1：把 T5 的 Yes/No 判断换成选择题，正确项取正例术语、干扰项取其兄弟术语
    #（选项数见 config.RL_GO_CHOICE_N）。选项位置用逐候选独立 RNG 打乱，取样顺序不依赖遍历顺序。
    pos_go = list(dict.fromkeys(pos_terms))
    go_choices = []
    for go_id, term in pos_go:
        sibs = [g for g in questions.sibling_go_ids(go_id)
                if g not in own_go and go_names.get(g) and go_names[g] != term]
        if len(sibs) < config.RL_GO_CHOICE_N - 1:
            continue
        opts = [go_id] + sibs[:config.RL_GO_CHOICE_N - 1]
        common.rng_for(f"{protein_id}:go_choice:{go_id}").shuffle(opts)
        go_choices.append({
            "question": QUESTIONS["go_choice"].format(opts=_option_block(opts, go_names)),
            "given_term": go_id,
            "choices": opts,
        })
    emit("go_choice", go_choices, common.rng_for(f"{protein_id}:go_choice"))

    # T6 4 选 1：哪个 entry 在该蛋白里（1 个正确项 + 3 个难负例，正确项位置随机）
    if entries and len(negatives) >= CHOICE_N - 1:
        choices_cands = []
        for correct in entries:
            opts = [correct["id"]] + rng.sample(negatives, CHOICE_N - 1)
            rng.shuffle(opts)
            choices_cands.append({
                "question": QUESTIONS["entry_choice"].format(
                    **{k: names.get(eid, "") for k, eid in zip("abcd", opts)}),
                "given_entry": correct["id"],
                "choices": opts,
            })
        emit("entry_choice", choices_cands)

    # T7 序列长度阈值判断题（真值只由序列长度给出）
    emit("seq_property", [{"question": QUESTIONS["seq_property"].format(n=config.RL_SEQ_LENGTH_THRESHOLD)}])

    return rows


def _leak_violations(row: dict, keys: dict[tuple[str, ...], str], own_ids: set[str]) -> int:
    """prompt 中出现的、该蛋白自己条目的名字个数（白名单除外，应为 0）。

    ``keys`` 取**全库**条目名词表：题面里的名字要先按最长匹配整体认出来，否则负例的名字会被拆成
    子串——题面问 ``Cytochrome P450, E-class, group IV``（该蛋白没有，正解是 No），它的前缀
    ``Cytochrome P450`` 却是该蛋白的真条目，只拿本蛋白的词表匹配就会报出一处并不存在的泄漏。
    但全库词表会连带命中"与该蛋白无关的条目名"——题面提到的名字本可以是任意条目——故判定还要
    取 ``hits ∩ own_ids``：只有命中的条目确实属于该蛋白，才算题面透露了它有哪些条目。

    白名单是"指代式提问"任务按题面注入的那一个 entry。选择题的选项行整行掩掉后再扫：选项必须
    展示，干扰项名字与其它条目名重合不透露答案。``go_judge`` 与 ``go_choice`` 不作此判定：
    它们的题面含 GO 术语名，而术语与该蛋白条目名同源（术语本就取自条目），这处重合是题面主题本身。
    """
    if row["task"] in ("go_judge", "go_choice"):
        return 0
    question = row["question"]
    if row.get("choices"):
        question = CHOICE_LINE_RE.sub(" ", question)
    allowed = row["given_entry"] if row["task"] in REFERENTIAL_TASKS else None
    tokens = parsers.tokenize(question)
    hits = {v for v, _, _ in parsers.match_name_mentions(tokens, keys)}
    leaked = (hits & own_ids) - ({allowed} if allowed else set())
    return len(leaked)


def _mask_known_names(question: str, known_names: tuple[str, ...]) -> str:
    """把题面里的已知名称（条目名 / GO 术语名）替换成空白。

    这些名称本身可能含氨基酸单字母串——``Homing endonuclease, LAGLIDADG domain`` 的
    ``LAGLIDADG`` 是结构域保守模体的名字，``DEAD`` / ``RGD`` 同理——形态检查须先掩掉它们，
    否则会把名称判成残基序列文本。``known_names`` 须按长度降序：名称互为前缀时（``Homing
    endonuclease`` 对上面那条），短名先替换会吃掉长名的前半段，把它尾部的字母串留在题面里。
    只在题面已命中残基串正则时才调用，避免对每道题遍历名称池。
    """
    for name in known_names:
        if name and name in question:
            question = question.replace(name, " ")
    return question


def _malformed(question: str, known_names: tuple[str, ...] = ()) -> int:
    """题面形态违规数（应为 0）：题面自带 ``<sequence>`` 占位符、或含残基序列片段。

    序列只以 ``<sequence>`` 占位符进入 prompt（拼 prompt 时统一注入一个，由 processor 换成
    蛋白特征），题面里不写残基字符串；答案也不要求模型输出序列，故判据无需处理序列文本。
    """
    if "<sequence>" in question:
        return 1
    if not RESIDUE_RUN_RE.search(question):
        return 0
    return 1 if RESIDUE_RUN_RE.search(_mask_known_names(question, known_names)) else 0


def build_candidates(args) -> tuple[Counter, dict]:
    """pass 2：写候选 prompt 与参照索引，返回 (任务计数, 审计信息)。"""
    top_k = set(json.load(open(config.TOP_K_ENTRIES_JSON, encoding="utf-8")))
    sample = sample_protein_ids(args.limit)
    names, freq = collect_entry_pool(sample)
    pool = negative_pool(names, freq, config.RL_NEGATIVE_POOL)
    _, go_to_entries, go_names = load_entry_go(config.ENTRY_INFO_JSON)

    # 形态检查要在"掩掉已知名称后"的题面上做，名称池在这里拼一次供全部题面复用（按长度降序，
    # 理由见 _mask_known_names）
    known_names = tuple(sorted((n for n in (*names.values(), *go_names.values()) if n),
                               key=len, reverse=True))
    # 泄漏扫描的词表取全库条目名（理由见 _leak_violations），同样每题复用
    leak_keys = {parsers.name_token_key(v): k for k, v in names.items() if v}
    paths = {True: args.candidates_dev, False: args.candidates_train}
    handles = {k: open(v, "w", encoding="utf-8") for k, v in paths.items()}
    gt_handle = open(args.gt_index, "w", encoding="utf-8")
    task_counts: Counter = Counter()
    audit = {"read_fields": ["id", "sequence", "entries"], "skipped_no_entry": 0,
             "leak_violations": 0, "malformed_questions": 0, "proteins": 0, "dev_proteins": 0,
             "sampled": len(sample) if sample is not None else "all"}
    try:
        for raw in common.iter_records(config.AGG_TRAIN_CORE):
            # 读字段白名单：只取三个允许字段，其余（含 target）立即丢弃
            protein_id = raw["id"]
            if sample is not None and protein_id not in sample:
                continue
            entries = _norm_entries(raw.get("entries", []), top_k)
            if not entries:
                audit["skipped_no_entry"] += 1
                continue
            audit["proteins"] += 1
            dev = is_dev(protein_id, args.dev_permille)
            if dev:
                audit["dev_proteins"] += 1
            rows = _candidates(protein_id, len(raw["sequence"]), entries, pool, top_k, names,
                               go_to_entries, go_names)
            if not rows:
                continue
            own_ids = {e["id"] for e in entries}
            for row in rows:
                audit["leak_violations"] += _leak_violations(row, leak_keys, own_ids)
                audit["malformed_questions"] += _malformed(row["question"], known_names)
                row["protein_sequences"] = [raw["sequence"]]
                handles[dev].write(json.dumps(row, ensure_ascii=False) + "\n")
                task_counts[row["task"]] += 1
            gt_handle.write(json.dumps({
                "protein_id": protein_id,
                "length": len(raw["sequence"]),
                "entries": entries,
            }, ensure_ascii=False) + "\n")
    finally:
        for handle in handles.values():
            handle.close()
        gt_handle.close()
    return task_counts, audit


# ---------------------------------------------------------------------------
# pass 3：按任务配额下采样
# ---------------------------------------------------------------------------
def quotas(counts: dict[str, int], max_ratio: float,
           even: tuple[str, ...] = (), cap: int | None = None) -> dict[str, int]:
    """逐任务配额：先按单任务占比上限迭代收敛，再给 ``even`` 里的任务取等量配额。

    等量取这批任务候选数的最小值（``cap`` 可再压一层绝对上限）。多任务混训里配比一旦不等，
    任务间的差异就无法与配比差异分开，故混合训练的任务集走等量。
    """
    total = sum(counts.values())
    result = dict(counts)
    for _ in range(10):
        capped = {t: min(c, max_ratio * total) for t, c in counts.items()}
        total = sum(capped.values())
        result = {t: int(min(c, max_ratio * total)) for t, c in counts.items()}
    targeted = [t for t in even if t in result]
    if targeted:
        target = min(result[t] for t in targeted)
        if cap is not None:
            target = min(target, cap)
        for t in targeted:
            result[t] = target
    return result


def rebalance(src: str, dst: str, quota: dict[str, int], counts: dict[str, int]) -> Counter:
    """按配额确定性下采样一个候选文件。"""
    kept: Counter = Counter()
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task = row["task"]
            if _keep(row["protein_id"], task, row["question"], counts.get(task, 1), quota.get(task, 0)):
                fout.write(line + "\n")
                kept[task] += 1
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="全库哈希采样的蛋白数（默认全量）")
    ap.add_argument("--dev-permille", type=int, default=config.RL_DEV_PERMILLE)
    ap.add_argument("--out-dir", default=config.RL_DATA_DIR)
    ap.add_argument("--max-task-ratio", type=float, default=config.RL_TASK_MAX_RATIO)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    args.candidates_train = os.path.join(args.out_dir, "candidates_train.jsonl")
    args.candidates_dev = os.path.join(args.out_dir, "candidates_dev.jsonl")
    args.gt_index = os.path.join(args.out_dir, "gt_index.jsonl")

    print("=== [1-2/3] 构造候选 prompt 与参照索引 ===")
    train_counts, audit = build_candidates(args)
    print(f"候选：train={sum(train_counts.values())} 任务分布={dict(train_counts)}")

    dev_counts: Counter = Counter()
    with open(args.candidates_dev, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                dev_counts[json.loads(line)["task"]] += 1

    print("=== [3/3] 按任务配额下采样 ===")
    train_quota = quotas(dict(train_counts), args.max_task_ratio, even=config.RL_MIX_TASKS)
    dev_quota = quotas(dict(dev_counts), args.max_task_ratio,
                       even=config.RL_MIX_TASKS, cap=config.RL_DEV_MAX_PER_TASK)
    kept_train = rebalance(args.candidates_train, os.path.join(args.out_dir, "grpo_train.jsonl"),
                           train_quota, dict(train_counts))
    kept_dev = rebalance(args.candidates_dev, os.path.join(args.out_dir, "grpo_dev.jsonl"),
                         dev_quota, dict(dev_counts))

    stats = {
        "candidates": {"train": dict(train_counts), "dev": dict(dev_counts)},
        "quota": {"train": train_quota, "dev": dev_quota},
        "kept": {"train": dict(kept_train), "dev": dict(kept_dev)},
        "audit": audit,
        "config": {
            "limit": args.limit,
            "dev_permille": args.dev_permille,
            "max_task_ratio": args.max_task_ratio,
            "mix_tasks": list(config.RL_MIX_TASKS),
            "dev_max_per_task": config.RL_DEV_MAX_PER_TASK,
            "max_entries_e1": config.RL_MAX_ENTRIES_E1,
            "min_truth_coverage": config.RL_MIN_TRUTH_COVERAGE,
            "max_truth_coverage": config.RL_MAX_TRUTH_COVERAGE,
            "max_window_truth": config.RL_MAX_WINDOW_TRUTH,
            "seq_length_threshold": config.RL_SEQ_LENGTH_THRESHOLD,
        },
    }
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"训练 prompt: {sum(kept_train.values())} -> grpo_train.jsonl")
    print(f"dev prompt : {sum(kept_dev.values())} -> grpo_dev.jsonl")
    print(f"参照索引   : {audit['proteins']} 个蛋白 -> gt_index.jsonl")
    print(f"审计       : prompt 泄漏 {audit['leak_violations']} 处，题面形态违规 "
          f"{audit['malformed_questions']} 处，无 entry 蛋白 {audit['skipped_no_entry']} 个")


if __name__ == "__main__":
    main()
