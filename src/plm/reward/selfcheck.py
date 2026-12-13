"""reward 的自检（合成用例，不依赖训练数据与 GPU）。

覆盖：抽取（编号/名称/别名/大小写与复数/区间/Yes-No/选项字母）、输出门控、逐任务
correctness（9 个任务）、定位任务的段数口径与退化基线探针、区间抽取的形态回归。

用法：python -m plm.reward.selfcheck
"""
from __future__ import annotations

from plm.reward import citations, correctness, parsers
from plm.reward.gt_index import GtEntry, GtProtein

GT = GtProtein(
    protein_id="TEST01",
    length=200,
    entries=[
        GtEntry(id="IPR001005", name="SANT/Myb domain", type="Domain",
                locations=[(14, 61), (67, 112)], go=[("GO:0003677", "DNA binding")]),
        GtEntry(id="IPR000001", name="Kringle", type="Domain",
                locations=[(100, 180)], go=[]),
        GtEntry(id="IPR000099", name="Some active site", type="Active_site",
                locations=[(50, 55)], go=[]),
    ],
).prepare()

# 长度高于阈值的长蛋白（seq_property 的正例侧）
GT_LONG = GtProtein(protein_id="TEST02", length=400, entries=[]).prepare()

# 两个条目名互为前缀：全长名不能被同一个位置上的别名抢走归属
GT_PREFIX = GtProtein(
    protein_id="TEST03",
    length=400,
    entries=[
        GtEntry(id="IPR025110", name="AMP-binding enzyme, C-terminal domain", type="Domain",
                locations=[(1, 50)]),
        GtEntry(id="IPR045851", name="AMP-binding enzyme domain superfamily", type="Domain",
                locations=[(238, 347)]),
    ],
).prepare()

# 两个 GO 术语属于该蛋白：核对"选择题的选项须恰有一个属于该蛋白"
GT_GO = GtProtein(
    protein_id="TEST05",
    length=200,
    entries=[
        GtEntry(id="IPR001005", name="SANT/Myb domain", type="Domain",
                locations=[(14, 61)],
                go=[("GO:0003677", "DNA binding"),
                    ("GO:0006355", "regulation of DNA-templated transcription")]),
    ],
).prepare()

# 两段真值、段间留空隙：核对"作答段数须与真值段数匹配"
GT_TWO = GtProtein(
    protein_id="TEST04",
    length=400,
    entries=[
        GtEntry(id="IPR100001", name="Two-part domain", type="Domain",
                locations=[(1, 100), (120, 220)]),
    ],
).prepare()

CASES: list[tuple[str, str, bool]] = []


def case(name: str, got, want, tol: float = 1e-6) -> None:
    if isinstance(got, float) or isinstance(want, float):
        ok = got is not None and want is not None and abs(float(got) - float(want)) <= tol
    else:
        ok = got == want
    CASES.append((name, f"{got}", ok))


def rel(name: str, got: float, ref: float, op: str) -> None:
    """比大小关系的断言（用于"某策略必须劣于另一策略"这类性质）。"""
    ok = {"<": got < ref, ">": got > ref, "<=": got <= ref, ">=": got >= ref}[op]
    CASES.append((name, f"{got:.4f} {op} {ref:.4f}", ok))


def completion(think: str, answer: str) -> str:
    return f"<think>\n{think}\n</think>\n\n{answer}"


# ---------------------------------------------------------------- 输出门控
case("G 缺 <think> → 0", correctness.score("entry_list", "- IPR001005 SANT/Myb domain", GT), 0.0)
case("G <think> 未闭合（答案段空）→ 0",
     correctness.score("entry_list", "<think>reasoning without close", GT), 0.0)

# ---------------------------------------------------------------- entry_list
# 一行一个条目；命中真值的行记 TP，没命中的行记 FP（多列因此有代价）
_ALL3 = "- SANT/Myb domain\n- Kringle\n- Some active site"
case("E1 三行全对", correctness.score("entry_list", completion("t", _ALL3), GT), 1.0)
case("E1 两行全对（漏一个真值）→ P=1, R=2/3", correctness.score(
    "entry_list", completion("t", "- SANT/Myb domain\n- Kringle"), GT), 2 * 1 * (2 / 3) / (1 + 2 / 3))
case("E1 五行里两行是编造的 → P=3/5", correctness.score(
    "entry_list", completion("t", _ALL3 + "\n- Zinc finger\n- Kinase domain"), GT),
    2 * 0.6 * 1.0 / 1.6)
case("E1 重复行按未命中计（TP 去重）", correctness.score(
    "entry_list", completion("t", _ALL3 + "\n- Kringle"), GT), 2 * 0.75 * 1.0 / 1.75)
case("E1 别名同样计入（Myb domain → SANT/Myb domain）", correctness.score(
    "entry_list", completion("t", "- Myb domain\n- Kringle\n- Some active site"), GT), 1.0)
case("E1 散文作答（无列表行）→ 0", correctness.score(
    "entry_list", completion("t", "It has SANT/Myb domain, Kringle and an active site."), GT), 0.0)
case("E1 多个条目挤在一行 → 0（未按格式）", correctness.score(
    "entry_list", completion("t", "- SANT/Myb domain, Kringle"), GT), 0.0)
case("E1 列表行之外的散文不计入", correctness.score(
    "entry_list", completion("t", _ALL3 + "\nI am confident about these."), GT), 1.0)
case("E1 空答案 → 0", correctness.score("entry_list", completion("t", ""), GT), 0.0)

# -------------------------------------------------------------- entry_locate
# 一对一的区间匹配：真值段数与作答区间数都要对得上。SANT/Myb = (14-61)+(67-112)，链长 200。
# m = 匹配上的 IoU 之和，P = m/作答区间数，R = m/真值段数；故"只对上一段"（m=1、R=1/2）为 2/3。
case("E2 两段都答对", correctness.score(
    "entry_locate", completion("t", "Residues 14-61 and 67-112."), GT, "IPR001005"), 1.0)
case("E2 只给一段 → 召回减半", correctness.score(
    "entry_locate", completion("t", "Residues 14-61."), GT, "IPR001005"), 2 / 3)
case("E2 大区间（过报 5 残基）→ 匹配质量 48/99", correctness.score(
    "entry_locate", completion("t", "Residues 14-112."), GT, "IPR001005"), 2 / 3 * 48 / 99)
case("E2 无脑答整条链 → 一段对两段真值", correctness.score(
    "entry_locate", completion("t", "Residues 1-200."), GT, "IPR001005"), 2 / 3 * 48 / 200)
rel("E2 整条链必须劣于精确作答",
    correctness.score("entry_locate", completion("t", "Residues 1-200."), GT, "IPR001005"),
    correctness.score("entry_locate", completion("t", "Residues 14-61 and 67-112."), GT, "IPR001005"), "<")
rel("E2 整条链必须劣于只答对一段",
    correctness.score("entry_locate", completion("t", "Residues 1-200."), GT, "IPR001005"),
    correctness.score("entry_locate", completion("t", "Residues 14-61."), GT, "IPR001005"), "<")
case("E2 无参照 → None", correctness.score(
    "entry_locate", completion("t", "Residues 1-10."), GT, "IPR000000"), None)
# 端点写到链外：多出的残基不在真值里，匹配质量随过报下降（无边界、无裁剪）
case("E2 终点略微越界（100-211）→ 单段对单段即 IoU = 81/112", correctness.score(
    "entry_locate", completion("t", "Residues 100-211."), GT, "IPR000001"), 81 / 112)
case("E2 远超链长 → 接近 0", correctness.score(
    "entry_locate", completion("t", "Residues 1-100000."), GT, "IPR001005"), 2 / 3 * 48 / 100000)
rel("E2 远超链长必须劣于答整条链",
    correctness.score("entry_locate", completion("t", "Residues 1-100000."), GT, "IPR001005"),
    correctness.score("entry_locate", completion("t", "Residues 1-200."), GT, "IPR001005"), "<")


def _two(ans: str) -> float:
    """段数口径的用例：真值 IPR100001 = [1,100] + [120,220]（链长 400）。"""
    return correctness.score("entry_locate", completion("t", ans), GT_TWO, "IPR100001")


case("L 两段都答对", _two("Residues 1-100 and 120-220."), 1.0)
case("L 起点偏 9（10-100）→ 匹配质量 91/100", _two("Residues 10-100 and 120-220."), 0.955)
case("L 合并成一段（1-220）→ 召回减半", _two("Residues 1-220."), 2 / 3 * 101 / 220)
case("L 多答一段（300-350）→ 精度 2/3", _two("Residues 1-100, 120-220 and 300-350."), 0.8)
case("L 拆成三段 → 有一个区间配不上", _two("Residues 1-50, 51-100 and 120-220."), 0.6)
rel("L 合并成一段必须劣于两段作答",
    _two("Residues 1-220."), _two("Residues 1-100 and 120-220."), "<")
rel("L 多答一段必须劣于精确作答",
    _two("Residues 1-100, 120-220 and 300-350."), _two("Residues 1-100 and 120-220."), "<")
rel("L 拆碎必须劣于两段作答",
    _two("Residues 1-50, 51-100 and 120-220."), _two("Residues 1-100 and 120-220."), "<")
rel("L 起点更准的作答必须更高",
    _two("Residues 1-100 and 120-220."), _two("Residues 10-100 and 120-220."), ">")

# ------------------------------------------------------- entry_locate_fmt
# 同一份真值、同一套区间语义，前置一道"每行一个 start-end"的格式门控
def _fmt(ans: str) -> float:
    """格式化定位的用例：真值 IPR100001 = [1,100] + [120,220]（链长 400）。"""
    return correctness.score("entry_locate_fmt", completion("t", ans), GT_TWO, "IPR100001")


case("F 两行都答对", _fmt("1-100\n120-220"), 1.0)
case("F 行间空行不影响", _fmt("1-100\n\n120-220"), 1.0)
case("F 合并成一行 → 召回减半", _fmt("1-220"), 2 / 3 * 101 / 220)
case("F 多答一行 → 精度 2/3", _fmt("1-100\n120-220\n300-350"), 0.8)
case("F 散文作答（区间对但不在行上）→ 0", _fmt("Residues 1-100 and 120-220."), 0.0)
case("F 一行塞两段（逗号分隔）→ 0", _fmt("1-100, 120-220"), 0.0)
case("F 行内带说明文字 → 0", _fmt("1-100 (N-terminal)\n120-220"), 0.0)
case("F 空答案段 → 0", correctness.score(
    "entry_locate_fmt", completion("t", ""), GT_TWO, "IPR100001"), 0.0)
rel("F 格式合规的两段作答必须高于合并成一行",
    _fmt("1-100\n120-220"), _fmt("1-220"), ">")

# ------------------------------------------------------------ fragment_entry
# 真值 = 某一段位置完整包含该窗口的条目
case("E3 窗口 130-150 命中 Kringle", correctness.score(
    "fragment_entry", completion("t", "This is the Kringle domain."), GT, None, [130, 150]), 1.0)
case("E3 窗口 130-150 答同类型的 SANT/Myb（非真值）→ 0", correctness.score(
    "fragment_entry", completion("t", "This is the SANT/Myb domain."), GT, None, [130, 150]), 0.0)
case("E3 未提名 → 0", correctness.score(
    "fragment_entry", completion("t", "It is a folded unit."), GT, None, [130, 150]), 0.0)
case("E3 窗口被两条目完整包含，命中其一 → 1", correctness.score(
    "fragment_entry", completion("t", "This is the SANT/Myb domain."), GT, None, [100, 112]), 1.0)
case("E3 无条目完整包含该窗口 → None", correctness.score(
    "fragment_entry", completion("t", "This is the Kringle domain."), GT, None, [150, 190]), None)
# 两条目名互为前缀时，写全名须归属到全名对应的条目（同一位置上别名更长则另说）
case("E3 写全名归属到全名条目", correctness.score(
    "fragment_entry", completion("t", "AMP-binding enzyme domain superfamily."),
    GT_PREFIX, None, [238, 347]), 1.0)
case("E3 写别名归属到别名条目", correctness.score(
    "fragment_entry", completion("t", "AMP-binding enzyme."), GT_PREFIX, None, [1, 50]), 1.0)

# ------------------------------------------------------------ entry_present
case("E4 正例答 Yes", correctness.score(
    "entry_present", completion("t", "Yes."), GT, "IPR001005"), 1.0)
case("E4 负例答 No", correctness.score(
    "entry_present", completion("t", "No."), GT, "IPR123456"), 1.0)
case("E4 负例答 Yes → 0", correctness.score(
    "entry_present", completion("t", "Yes."), GT, "IPR123456"), 0.0)
case("E4 缺 given_entry → None", correctness.score(
    "entry_present", completion("t", "Yes."), GT), None)
case("E4 作答含糊（无 Yes/No）→ 0", correctness.score(
    "entry_present", completion("t", "It might contain it."), GT, "IPR001005"), 0.0)

# ----------------------------------------------------------------- go_judge
case("E5 术语属于该蛋白 → Yes", correctness.score(
    "go_judge", completion("t", "Yes."), GT, None, None, "GO:0003677"), 1.0)
case("E5 术语不属于该蛋白 → No", correctness.score(
    "go_judge", completion("t", "No."), GT, None, None, "GO:0009999"), 1.0)
case("E5 该答 No 却答 Yes → 0", correctness.score(
    "go_judge", completion("t", "Yes."), GT, None, None, "GO:0009999"), 0.0)
case("E5 缺 given_term → None", correctness.score(
    "go_judge", completion("t", "Yes."), GT), None)

# -------------------------------------------------------------- entry_choice
_CHOICES = ["IPR999999", "IPR001005", "IPR888888", "IPR777777"]   # 正确项在 B，其余非本体条目
case("E6 选中正确项", correctness.score(
    "entry_choice", completion("t", "B"), GT, "IPR001005", None, None, _CHOICES), 1.0)
case("E6 答选项文字（B) ...）", correctness.score(
    "entry_choice", completion("t", "B) Kringle"), GT, "IPR001005", None, None, _CHOICES), 1.0)
case("E6 选错 → 0", correctness.score(
    "entry_choice", completion("t", "A"), GT, "IPR001005", None, None, _CHOICES), 0.0)
case("E6 选项里有两个属于该蛋白 → None", correctness.score(
    "entry_choice", completion("t", "B"), GT, "IPR001005", None, None,
    ["IPR000001", "IPR001005", "IPR000099", "IPR999999"]), None)
case("E6 缺 choices → None", correctness.score(
    "entry_choice", completion("t", "B"), GT, "IPR001005"), None)
case("E6 小写 a 不算选项（英文冠词）", parsers.extract_choice_letter("a Kringle domain"), None)
case("E6 全文只有小写 → None", parsers.extract_choice_letter("answer: b"), None)
case("E6 首个大写字母即为答案", parsers.extract_choice_letter("The answer is C."), "C")
case("E6 选项字母扩到 H（6 选 1 的末位）", parsers.extract_choice_letter("F) DNA binding"), "F")
case("E6 八选一的末位 H", parsers.extract_choice_letter("H"), "H")
case("E6 字母表外的 I 不算选项", parsers.extract_choice_letter("I"), None)

# ----------------------------------------------------------------- go_choice
# 与 entry_choice 同构，参照集合换成 GO 术语集合，选项字母上限同为 CHOICE_LETTERS
_GO_CHOICES = ["GO:0009999", "GO:0003677", "GO:0008888", "GO:0007777", "GO:0006666", "GO:0005555"]
case("E8 选中正确项（B）", correctness.score(
    "go_choice", completion("t", "B"), GT, None, None, "GO:0003677", _GO_CHOICES), 1.0)
case("E8 答选项文字（B) ...）", correctness.score(
    "go_choice", completion("t", "B) DNA binding"), GT, None, None, "GO:0003677", _GO_CHOICES), 1.0)
case("E8 选错 → 0", correctness.score(
    "go_choice", completion("t", "A"), GT, None, None, "GO:0003677", _GO_CHOICES), 0.0)
case("E8 选项里有两个属于该蛋白 → None", correctness.score(
    "go_choice", completion("t", "B"), GT_GO, None, None, "GO:0003677",
    ["GO:0003677", "GO:0006355", "GO:0007777", "GO:0006666", "GO:0005555", "GO:0004444"]), None)
case("E8 正确项在六选一的末位（F）", correctness.score(
    "go_choice", completion("t", "F"), GT_GO, None, None, "GO:0006355",
    ["GO:0007777", "GO:0006666", "GO:0005555", "GO:0004444", "GO:0003333", "GO:0006355"]), 1.0)
case("E8 正确项在八选一的末位（H）", correctness.score(
    "go_choice", completion("t", "H"), GT_GO, None, None, "GO:0006355",
    ["GO:0007777", "GO:0006666", "GO:0005555", "GO:0004444", "GO:0003333",
     "GO:0002222", "GO:0001111", "GO:0006355"]), 1.0)
case("E8 九个选项（超出字母表）→ None", correctness.score(
    "go_choice", completion("t", "H"), GT_GO, None, None, "GO:0006355",
    ["GO:0007777", "GO:0006666", "GO:0005555", "GO:0004444", "GO:0003333",
     "GO:0002222", "GO:0001111", "GO:0001000", "GO:0006355"]), None)
case("E8 缺 choices → None", correctness.score(
    "go_choice", completion("t", "B"), GT, None, None, "GO:0003677"), None)
case("E8 缺 given_term → None", correctness.score(
    "go_choice", completion("t", "B"), GT, None, None, None, _GO_CHOICES), None)

# ------------------------------------------------------------- seq_property
case("E7 短于阈值 → No", correctness.score(
    "seq_property", completion("t", "No."), GT), 1.0)
case("E7 长于阈值 → Yes", correctness.score(
    "seq_property", completion("t", "Yes."), GT_LONG), 1.0)
case("E7 答错 → 0", correctness.score(
    "seq_property", completion("t", "Yes."), GT), 0.0)

# --------------------------------- 退化基线探针
_probe = correctness.localization_probe(
    completion("t", "Residues 14-61 and 67-112."), GT, "entry_locate", "IPR001005")
case("P 精确作答的模型分", _probe[0], 1.0)
case("P 退化基线（答整条链）", _probe[1], 2 / 3 * 48 / 200)
case("P 无脑答整条链时模型分＝基线", correctness.localization_probe(
    completion("t", "Residues 1-200."), GT, "entry_locate", "IPR001005")[0], 2 / 3 * 48 / 200)
case("P 非定位任务不参与探针", correctness.localization_probe(
    completion("t", "Yes."), GT, "entry_present", "IPR001005"), None)
case("P 畸形输出记 0（与 correctness 同门控）", correctness.localization_probe(
    "Residues 14-61 and 67-112.", GT, "entry_locate", "IPR001005")[0], 0.0)
_fmt_probe = correctness.localization_probe(
    completion("t", "1-100\n120-220"), GT_TWO, "entry_locate_fmt", "IPR100001")
case("P 格式化版的模型分", _fmt_probe[0], 1.0)
case("P 格式化版的退化基线（一行 1-400）", _fmt_probe[1], 2 / 3 * 101 / 400)
case("P 格式化版按自己的判据给分（散文作答记 0）", correctness.localization_probe(
    completion("t", "Residues 1-100 and 120-220."), GT_TWO, "entry_locate_fmt", "IPR100001")[0], 0.0)

# ------------------------------------------- 区间抽取的形态回归（取自真实蒸馏 CoT）
_r = parsers.extract_ranges(parsers.tokenize("spanning between residues 20 and 172"))
case("R 'between residues 20 and 172' 为一段", len(_r), 1)
case("R 上例起点", _r[0][0], 20)
case("R 上例终点", _r[0][1], 172)
case("R 'between strands 2 and 3' 不是残基区间",
     len(parsers.extract_ranges(parsers.tokenize("between strands 2 and 3"))), 0)
case("R 4Fe-4S 不是残基区间",
     len(parsers.extract_ranges(parsers.tokenize("a 4Fe-4S cluster"))), 0)
# '③'/'²' 这类 Unicode "digit" 字符 isdigit 为真但 int() 会抛；判据须是 isdecimal
case("R '③' 不是数字 token", parsers.tokenize("③")[0].kind == parsers.WORD, True)
case("R '²' 不是数字 token", parsers.tokenize("²")[0].kind == parsers.WORD, True)
case("R 'between residues 20 and ②' 不解析为区间",
     len(parsers.extract_ranges(parsers.tokenize("between residues 20 and ②"))), 0)
case("R '14③61' 不解析为区间",
     len(parsers.extract_ranges(parsers.tokenize("14③61"))), 0)
# 解析阶段不看链长：端点原样返回，越界与否交给 IoU 的集合口径
case("R 终点越过链端原样返回",
     parsers.extract_ranges(parsers.tokenize("residues 1-211"))[0][:2], (1, 211))
case("R 整段落在链外同样返回",
     parsers.extract_ranges(parsers.tokenize("residues 300-400"))[0][:2], (300, 400))

# --------------------------------------------------------------- 引用抽取
case("C 只按名称识别条目，编号不参与（IPR001005）",
     sorted(citations.extract_citations("I cite IPR001005.", GT).entry_cited), [])
case("C 名称命中", sorted(citations.extract_citations("It has a Kringle domain.", GT).entry_cited),
     ["IPR000001"])
case("C 蛋白内唯一别名命中（Myb domain → SANT/Myb domain）",
     sorted(citations.extract_citations("The Myb domain is present.", GT).entry_cited), ["IPR001005"])
case("C 复数与大小写不敏感（two sant/myb domains）",
     sorted(citations.extract_citations("two sant/myb domains.", GT).entry_cited), ["IPR001005"])
case("C 组合名优先于同一位置上的短别名", citations.first_entry_mention(
    "AMP-binding enzyme domain superfamily", GT_PREFIX), "IPR045851")


def main() -> int:
    failed = [name for name, _, ok in CASES if not ok]
    for name, got, ok in CASES:
        print(f"[{'OK ' if ok else 'FAIL'}] {name:52s} got={got}")
    print(f"\n{len(CASES) - len(failed)}/{len(CASES)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
