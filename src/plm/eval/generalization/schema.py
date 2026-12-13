"""评测样本与结果的数据结构。

Sample 是「某个测试蛋白上的一个命题」，Result 是模型对该命题的作答与解析后的判定。
`label` 与 `predict` 统一为字符串（Yes/No、类别名或生成文本）；`kind` 与 `classes`
随记录落盘，指标层据此分派算法，无需查阅任务注册表。
"""

from dataclasses import asdict, dataclass, field


@dataclass
class Sample:
    """一条评测样本。

    question 是已实例化的问题文本（不含 `<sequence> ` 前缀），适配器各自决定如何组装
    进自家输入格式。classes 是有限类任务的答案集合（生成任务为空），执行层据此构造
    首 token 口径的候选；lead_in 是该口径在答案位置前的引导前缀，为空表示直接续写。
    prompt_id 标识该样本属于哪一条 prompt 变体，指标层据此分组求均值与方差。
    """

    protein_id: str
    sequence: str      # 随评测样本携带，避免各分片重复扫描聚合产物
    task: str          # go_mf / go_bp / go_cc / sub / catalytic / ec / function
    label: str         # 规范化的真值答案
    question: str
    kind: str = ""     # binary | multiclass | generation
    classes: list[str] = field(default_factory=list)
    lead_in: str = ""
    term: str = ""     # GO 任务的术语名；其余任务为空
    term_go_id: str = ""
    prompt_id: str = ""  # prompt 变体标识（v0–v4）


@dataclass
class Result:
    """一条评测结果。

    两种评分口径并存：`predict` 为自由生成的解析结果，`predict_ft` 为首 token 判定
    结果。任一为 None 表示该口径下未能判定。
    """

    protein_id: str
    division: str      # 该结果所属的泛化维度（d1 / time / d3 / inter）
    task: str
    label: str
    predict: str | None
    predict_ft: str | None
    raw_output: str
    seed: int
    kind: str = ""
    classes: list[str] = field(default_factory=list)
    term: str = ""
    term_go_id: str = ""
    prompt_id: str = ""  # 该结果对应的 prompt 变体标识

    def to_json_line(self) -> str:
        import json

        return json.dumps(asdict(self), ensure_ascii=False)
