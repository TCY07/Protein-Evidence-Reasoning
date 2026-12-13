"""逐任务比对答案段的结论与该蛋白的参照集合。

参照集合全部由 ``entries`` 与 ``sequence`` 派生。当前实现范围：

| 任务 | 口径 |
|---|---|
| ``entry_list`` | 列表行 F1：命中真值的行记 TP，没命中的行记 FP，漏掉的真值条目记 FN |
| ``entry_locate`` | 答案段区间与该 entry 坐标的**一对一匹配 F1**（匈牙利分配） |
| ``entry_locate_fmt`` | 同上，前置一道格式门控：答案段每行须是一个 ``start-end`` |
| ``fragment_entry`` | 首个提名命中真值 → 1.0，否则 0 |
| ``entry_present`` | 答案段首个 Yes/No 与真值一致 → 1.0 / 0 |
| ``go_judge`` | 同上；真值为该 GO 术语是否属于该蛋白条目的 GO 并集 |
| ``entry_choice`` | 答案段首个选项字母与正确项一致 → 1.0 / 0 |
| ``go_choice`` | 同上；选项与唯一性判据都换成 GO 术语 |
| ``seq_property`` | 同上；真值由序列长度与 ``RL_SEQ_LENGTH_THRESHOLD`` 给出 |

定位任务用一对一匹配 F1：每个真值区段要由作答里一个**不同的**区间对上，反之亦然——漏一个真值段
罚召回，多报一个区间罚精度，配对质量用 IoU 值本身（不设阈值），边界越准分越高。并集口径（两侧
各自取并集后算残基级 IoU）能惩罚过报，却表达不了"区段数不对"：把真值的两段合成一段作答，并集口径
只按中间多出的空隙扣分（0.914），配对口径给 0.306。两个口径都不做阈值化，因为 IoU ≥ 阈值 的硬匹配
会让 0.14 与 0.49 同样记 0，信号比连续口径更稀疏。
真值窗口另在数据侧做了双侧收窄（``RL_MIN_TRUTH_COVERAGE`` / ``RL_MAX_TRUTH_COVERAGE``）与区段数
上限（``RL_MAX_TRUTH_SEGMENTS``），把"答整条链"与"真值区段过多"的题排除在训练信号之外。
作答端点不设边界：写到链外的端点不在真值里，匹配质量随过报单调下降。
``entry_locate_fmt`` 是同一判据的题面变体：题面要求答案段每行一个 ``start-end``，评分前因此先按
行校验格式，不合格式的作答记 0；区间本身的语义（端点形态、长度下限）与 ``entry_locate`` 共用同一
处判定，两个任务的差别只有这道格式门控。

无法判定时返回 None（缺标识符、该蛋白无对应参照、选择题的选项不止一个属于该蛋白），由 TRL
记为 NaN 并在 reward 加权求和时跳过；输出缺少推理链或答案段时返回 0（门控条件）。
"""
from __future__ import annotations

from plm.data import config
from plm.reward import citations, parsers
from plm.reward.gt_index import GtProtein, covering_entry_ids

LOCATE_TASK = "entry_locate"
LOCATE_FMT_TASK = "entry_locate_fmt"


def score(
    task: str,
    completion: str,
    gt: GtProtein | None,
    given_entry: str | None = None,
    fragment: list[int] | None = None,
    given_term: str | None = None,
    choices: list[str] | None = None,
) -> float | None:
    """按任务给答案段打分，返回 [0,1] 或 None。

    ``given_entry`` 为题面所指的 entry 编号，``given_term`` 为 GO 编号，``choices`` 为选择题
    的选项编号（显示顺序），``fragment`` 为片段窗口。
    """
    if gt is None:
        return None
    if not parsers.well_formed(completion):
        return 0.0
    _, answer = parsers.split_think_answer(completion)
    if task == "entry_list":
        return _entry_list(answer, gt)
    if task in (LOCATE_TASK, LOCATE_FMT_TASK):
        return _range_by_task(task, answer, gt.loc_by_id.get(given_entry or ""))
    if task == "fragment_entry":
        return _fragment_entry(answer, gt, fragment)
    if task == "entry_present":
        return _yes_no(answer, "Yes" if (given_entry or "") in gt.ids else "No", given_entry)
    if task == "go_judge":
        return _yes_no(answer, "Yes" if (given_term or "") in gt.go_ids else "No", given_term)
    if task == "entry_choice":
        return _choice(answer, gt.ids, given_entry, choices)
    if task == "go_choice":
        return _choice(answer, gt.go_ids, given_term, choices)
    if task == "seq_property":
        return _yes_no(answer, "Yes" if gt.length > config.RL_SEQ_LENGTH_THRESHOLD else "No",
                       gt.protein_id)
    raise ValueError(f"未知任务类型: {task}")


def _entry_list(answer: str, gt: GtProtein) -> float:
    """列表行 F1：把"列了但没命中"的行算作 FP，多列因此有代价。

    只读列表行（``- 条目名``）里的名称，列表之外的行不计入。"一行一个条目"是题面给的格式，
    也是 FP 可数的前提：一旦某个行里出现了多于行数的命中（多个条目挤在一行），精度会算出
    大于 1 的值，故这种未按格式作答一律记 0。
    """
    items = parsers.list_items(answer)
    cited = citations.extract_citations("\n".join(items), gt)
    tp = len(cited.entry_cited)
    if tp > len(items):
        return 0.0
    return parsers.f1(tp=tp, fp=len(items) - tp, fn=len(gt.ids - cited.entry_cited))


def _yes_no(answer: str, expected: str, given: str | None) -> float | None:
    """判断题：首个独立 Yes/No 与真值一致 → 1.0，否则 0.0；缺标识符时不可判定。"""
    if not given:
        return None
    return 1.0 if parsers.extract_yesno(answer) == expected else 0.0


def _choice(answer: str, pool: set[str], given: str | None,
            choices: list[str] | None) -> float | None:
    """选择题：作答字母与正确项一致 → 1.0。

    正确项位置由 ``choices`` 与参照集合 ``pool`` 共同确定：属于该参照集合的选项必须恰为
    ``given`` 一个，否则题面与参照不一致，记不可判定而不是给分。``entry_choice`` 的参照是
    该蛋白的 entry 集合，``go_choice`` 的是 GO 术语集合，两者共用本函数。
    """
    if choices is None or not given:
        return None
    opts = [str(c) for c in choices]          # datasets 会把列转成数组，统一成 list
    if not opts or len(opts) > len(parsers.CHOICE_LETTERS):
        return None
    if [c for c in opts if c in pool] != [given]:
        return None
    expected = parsers.CHOICE_LETTERS[opts.index(given)]
    return 1.0 if parsers.extract_choice_letter(answer) == expected else 0.0


def _match_pairs(pred: list[tuple[int, int]],
                 truth: list[tuple[int, int]]) -> list[tuple[int, int, float]]:
    """作答区间与真值区段的一对一配对（总 IoU 最大的分配），返回 (作答下标, 真值下标, IoU)。

    每个下标至多出现一次，故"两个真值段共用一个作答区间"不被允许——这正是配对口径与"各自取
    最大 IoU"的软匹配的分界（实测差 0.052）。
    实现是标准 O(n²m) 增广路版本；行数多于列数时按转置处理（配对本身对称）。
    """
    if not pred or not truth:
        return []
    orig = [[parsers.iou([p], [t]) for t in truth] for p in pred]
    w = orig
    transposed = len(w) > len(w[0])
    if transposed:
        w = [list(row) for row in zip(*w)]
    n, m = len(w), len(w[0])
    cost = [[-v for v in row] for row in w]        # 最大化总 IoU → 最小化代价
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)                              # p[j]：与第 j 列配对的行的 1-based 下标
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = INF, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0], j0 = p[j1], j1
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    if transposed:
        pairs = [(c, r) for r, c in pairs]
    return [(i, j, orig[i][j]) for i, j in pairs]


def _matched_f1(pred: list[tuple[int, int]], truth: list[tuple[int, int]]) -> float:
    """一对一配对下的 F1：漏一个真值段罚召回，多报一个区间罚精度。

    配对质量用 IoU 值本身（不设阈值），故边界越准分越高；阈值化会让 0.14 与 0.49 同样记 0，
    信号反而更稀疏。
    """
    if not pred or not truth:
        return 0.0
    pairs = _match_pairs(pred, truth)
    matched = sum(iou for _, _, iou in pairs)
    precision = matched / len(pred)
    recall = matched / len(truth)
    if precision + recall <= 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _range_score(answer: str, truth: list[tuple[int, int]] | None) -> float | None:
    """答案段区间与该 entry 参照坐标的一对一匹配 F1（该 entry 的坐标）。

    端点不设边界，链长由 IoU 处理：写到链外的端点不在真值里，匹配质量随过报单调下降。
    """
    if not truth:
        return None
    cited = [(s, e) for s, e, _ in parsers.extract_ranges(parsers.tokenize(answer))]
    return _matched_f1(cited, truth)


def _range_score_fmt(answer: str, truth: list[tuple[int, int]] | None) -> float | None:
    """格式化定位：答案段须逐行给出 ``start-end``，过了这道门控再算一对一匹配 F1。

    题面（``QUESTIONS["entry_locate_fmt"]``）已把行格式写明，故不合格式的作答记 0；格式通过后的
    区间解析仍走 ``_range_score``，两任务的区间语义因此完全一致。
    """
    if not truth:
        return None
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    for line in lines:
        parts = line.split("-")
        if len(parts) != 2 or not all(p.strip().isdecimal() for p in parts):
            return 0.0
    return _range_score(answer, truth)


def _range_by_task(task: str, answer: str, truth: list[tuple[int, int]] | None) -> float | None:
    """按任务选定位判据：``entry_locate`` 读自由文本，``entry_locate_fmt`` 带格式门控。"""
    if task == LOCATE_FMT_TASK:
        return _range_score_fmt(answer, truth)
    return _range_score(answer, truth)


def localization_probe(
    completion: str, gt: GtProtein | None, task: str, given_entry: str | None = None
) -> tuple[float, float] | None:
    """退化基线对比：返回 (模型答案段的分数, 无脑答 1..L 的分数)，非定位任务返回 None。

    "报一个覆盖整条链的大区间"本就能拿到一定分数，故 reward 上升不足以证明模型学会了定位。
    两个数在同一判据下并排算出来才有判据：**模型必须显著高于退化基线**。

    模型侧与 correctness 同门控：输出缺推理链或答案段时记 0。两个定位任务共用本函数，各自按
    自己的判据给分。
    """
    if gt is None or task not in (LOCATE_TASK, LOCATE_FMT_TASK):
        return None
    truth = gt.loc_by_id.get(given_entry or "")
    if not truth:
        return None
    naive = _matched_f1([(1, gt.length)], truth)
    if not parsers.well_formed(completion):
        return 0.0, naive
    _, answer = parsers.split_think_answer(completion)
    return (_range_by_task(task, answer, truth) or 0.0), naive


def _fragment_entry(answer: str, gt: GtProtein, fragment: list[int] | None) -> float | None:
    if not fragment or len(fragment) != 2:
        return None
    window = (int(fragment[0]), int(fragment[1]))
    truth = covering_entry_ids(((entry.id, entry.locations) for entry in gt.entries), window)
    if not truth:
        return None
    first = citations.first_entry_mention(answer, gt)
    return 1.0 if first is not None and first in truth else 0.0
