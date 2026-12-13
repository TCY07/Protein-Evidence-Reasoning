"""引用抽取：把一段文本（think 或答案段）映射到某个蛋白的参照集合上。

产出 `CitationSet`，供按集合计分的任务（``entry_list``、``fragment_entry``）使用：

- ``entry_cited``：文本按**名称**提到的、且确实属于该蛋白的 entry 编号。

匹配只按名称进行：模型能理解的标识就是条目名，编号（IPR / GO）无法从序列推出，认它只会
给判据引入一条与任务无关的通道。名称在该蛋白自己的参照集合内匹配，含两套 key——严格名，
以及"**该蛋白内**唯一"的宽松别名（逗号/斜杠切分片段、括号内容）；别名命中即唯一确定一个
条目，故与严格名同等计分。

"提到了库里真实存在、但不属于该蛋白的条目名"在本模块内不作判定：全局条目名词典会把
flavoprotein / metalloenzyme / leucine-rich repeat 这类通用描述词判成幻觉引用（实测 67 处
"幻觉"没有一处是真的）。这类假阳性由 ``entry_list`` 的
列表行计数与 ``entry_present``/``entry_choice`` 的判定来约束，而不是靠名字词典。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from plm.reward import parsers
from plm.reward.gt_index import GtProtein


@dataclass
class CitationSet:
    entry_cited: set[str] = field(default_factory=set)


def extract_citations(text: str, gt: GtProtein) -> CitationSet:
    """从文本抽出全部可核查的条目引用（按名称匹配）。空文本返回空 CitationSet。"""
    result = CitationSet()
    if not text or not text.strip():
        return result
    for value, _, _ in parsers.match_name_mentions(parsers.tokenize(text), gt.keys):
        result.entry_cited.add(value)
    return result


def first_entry_mention(text: str, gt: GtProtein) -> str | None:
    """文本中最早出现的条目提名（按名称），返回 entry 编号；无则 None。"""
    if not text or not text.strip():
        return None
    mentions = parsers.match_name_mentions(parsers.tokenize(text), gt.keys)
    if not mentions:
        return None
    # 同一位置只会有一个最长匹配，故按起始位置取最早者即可
    return min((start, value) for value, start, _ in mentions)[1]
