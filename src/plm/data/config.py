"""全局配置：路径、数据源 URL、划分阈值。

所有可复现参数集中于此（纳入 git），运行 `scripts/data/run_data_prep.sh` 时无需额外传参。
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# 路径（相对于项目根目录）
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

DATA_DIR = os.path.join(REPO_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
INTERMEDIATE_DIR = os.path.join(DATA_DIR, "intermediate")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
AGGREGATED_DIR = os.path.join(DATA_DIR, "aggregated")

# ---------------------------------------------------------------------------
# 数据源 URL（统一官方批量 release 文件）
# ---------------------------------------------------------------------------
# 当前 UniProt Swiss-Prot release（.dat.gz）
UNIPROT_CURRENT_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/complete/uniprot_sprot.dat.gz"
)

# 旧 release（t₀ 快照）。旧 release 以 tar.gz 打包，内含 uniprot_sprot.dat。
T0_RELEASE = "release-2024_01"
UNIPROT_OLD_URL = (
    f"https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/"
    f"{T0_RELEASE}/knowledgebase/uniprot_sprot-only{T0_RELEASE.split('-')[1]}.tar.gz"
)

# 旧 release 解包产物（tar.gz 内含 uniprot_sprot.dat.gz，保持 .gz 不解压）
UNIPROT_OLD_DAT = os.path.join(RAW_DIR, f"uniprot_sprot_{T0_RELEASE}.dat.gz")

# 下载到 raw 的本地路径
PROTEIN2IPR_DAT = os.path.join(RAW_DIR, "protein2ipr.dat.gz")
LINEAGE_TSV = os.path.join(RAW_DIR, "lineage.tsv")

# InterPro 当前 release：完整 entry 元数据（name/type/description/class_list GO）
INTERPRO_XML_URL = "https://ftp.ebi.ac.uk/pub/databases/interpro/current_release/interpro.xml.gz"

# GO 本体（basic 版，含 is_a 层级，用于 Fmax / NK-LK-PK）
GO_OBO_URL = "https://purl.obolibrary.org/obo/go/go-basic.obo"

# InterPro 蛋白→entry 映射（带坐标，全量含 TrEMBL，约 13.3GB）
PROTEIN2IPR_URL = "https://ftp.ebi.ac.uk/pub/databases/interpro/current_release/protein2ipr.dat.gz"

# UniProt REST 导出：reviewed 蛋白的带 rank lineage（accession + lineage）
LINEAGE_TSV_URL = (
    "https://rest.uniprot.org/uniprotkb/stream"
    "?query=reviewed:true&format=tsv&fields=accession,lineage"
)

# ---------------------------------------------------------------------------
# 蛋白→entry 映射与显式 rank 谱系（由 raw 解析生成）
# ---------------------------------------------------------------------------
# 蛋白→entry 映射（带坐标）：parse_protein2ipr.py 从 InterPro protein2ipr.dat 解析 Swiss-Prot 子集。
ENTRY_MAPPING_JSON = os.path.join(INTERMEDIATE_DIR, "protein2entries.json")
# 显式 rank 谱系（含 "Chordata (phylum)" 等，用于 D3 门/纲留出）：parse_lineage.py 从 lineage TSV 解析。
LINEAGE_JSON = os.path.join(INTERMEDIATE_DIR, "lineage.json")

# ---------------------------------------------------------------------------
# 划分阈值
# ---------------------------------------------------------------------------
D1_IDENTITY = 0.3            # D1 序列相似度阈值（MMseqs2 --min-seq-id）
D1_COVERAGE = 0.8            # MMseqs2 -c（对齐覆盖率）
DEDUP_IDENTITY = 0.9         # 全局去冗余阈值
LENGTH_MIN = 1               # 蛋白长度下限
LENGTH_MAX = 1000            # 蛋白长度上限
TOP_K_ENTRIES = 5000         # 高频 entry 保留数（README「细粒度证据的界定」）
TRAIN_CORE_TARGET = 100000   # train_core 目标蛋白数（8–10 万）
D1_TEST_FRACTION = 0.1       # D1 留出比例（按蛋白数，留出整个簇）
SEED = 2025                  # 随机种子（划分/采样可复现）

# D3 留出物种（门/纲层级）。留空则自动按频率分布选取（留出除第一大门口外的前 N 个门）。
D3_HOLDOUT_PHYLA: list[str] = []
D3_AUTO_HOLDOUT_N = 2        # 自动模式：留出频率第 2、3 高的门作为 test

# ---------------------------------------------------------------------------
# 中间产物 / 输出文件名
# ---------------------------------------------------------------------------
UNIPROT_CURRENT_JSON = os.path.join(INTERMEDIATE_DIR, "uniprot_current.json")
UNIPROT_OLD_JSON = os.path.join(INTERMEDIATE_DIR, "uniprot_old.json")
ENTRY_INFO_JSON = os.path.join(INTERMEDIATE_DIR, "entry_info.json")
GO_TERMS_JSON = os.path.join(INTERMEDIATE_DIR, "go_terms.json")
POOL_JSON = os.path.join(INTERMEDIATE_DIR, "pool.json")
POOL_FASTA = os.path.join(INTERMEDIATE_DIR, "pool.fasta")
ENTRY_FREQ_JSON = os.path.join(INTERMEDIATE_DIR, "entry_frequency.json")
TOP_K_ENTRIES_JSON = os.path.join(INTERMEDIATE_DIR, "top_k_entries.json")

# 划分产物（蛋白 ID 列表，按维度）
SPLIT_TRAIN_CORE = os.path.join(SPLITS_DIR, "train_core_ids.json")
SPLIT_D1_TEST = os.path.join(SPLITS_DIR, "d1_test_ids.json")
SPLIT_D2_TEST = os.path.join(SPLITS_DIR, "d2_test_ids.json")
SPLIT_D2_KNOWN_T0 = os.path.join(SPLITS_DIR, "d2_known_t0_ids.json")
SPLIT_D2_PRESENT_T0 = os.path.join(SPLITS_DIR, "d2_present_t0_ids.json")
SPLIT_D3_TEST = os.path.join(SPLITS_DIR, "d3_test_ids.json")

# D2 diff 产物（{protein: {GO, EC, text_fields}}）
D2_NEW_JSON = os.path.join(INTERMEDIATE_DIR, "d2_new.json")

# 聚合产物（统一 schema）
AGG_TRAIN_CORE = os.path.join(AGGREGATED_DIR, "train_core.json")
AGG_D1_TEST = os.path.join(AGGREGATED_DIR, "D1_test.json")
AGG_D2_TEST = os.path.join(AGGREGATED_DIR, "D2_test.json")
AGG_D3_TEST = os.path.join(AGGREGATED_DIR, "D3_test.json")

REPORT_JSON = os.path.join(SPLITS_DIR, "report.json")

# ---------------------------------------------------------------------------
# M2 训练数据产物与参数（Stage1 数据 + 蒸馏 + 拼接）
# ---------------------------------------------------------------------------
TRAIN_DATA_DIR = os.path.join(DATA_DIR, "train_data")

# 蒸馏 teacher 模型 API 配置（OpenAI 兼容接口；base_url/api_key 用户手动填写，不提交）
DISTILL_API_CONFIG = os.path.join(REPO_ROOT, "configs", "distill_api.yaml")

STAGE1_TRAIN = os.path.join(TRAIN_DATA_DIR, "stage1_train.json")        # Stage1 投影层预训练数据
TRAIN_DATA_STEP1_QA = os.path.join(TRAIN_DATA_DIR, "qa_step1.jsonl")    # 蒸馏 step1 获取回答（JSONL）
TRAIN_DATA_STEP2_COT = os.path.join(TRAIN_DATA_DIR, "cot_step2.jsonl")  # 蒸馏 step2 伪造 CoT（JSONL）
STAGE2_TRAIN = os.path.join(TRAIN_DATA_DIR, "stage2_train.json")        # 最终 SFT 训练数据（Stage2 微调用）

# batch 蒸馏临时目录（输入/结果/状态文件）；分批大小、完成窗口、轮询超时等 API 参数
# 见 configs/distill_api.yaml 的 batch 段（common.load_batch_config 读取）。
TRAIN_DATA_BATCH_DIR = os.path.join(TRAIN_DATA_DIR, "batch")

# finetune 阶段（针对评测任务的针对性微调）数据产物。任务与评测逐字一致，答案取自
# train_core 的 t₀ 注释，只有 CoT 由 teacher 伪造。
FINETUNE_QA = os.path.join(TRAIN_DATA_DIR, "finetune_qa.jsonl")        # 任务样本 + 答案（不调 API）
FINETUNE_COT = os.path.join(TRAIN_DATA_DIR, "finetune_cot.jsonl")      # teacher 伪造的 CoT（batch API）
FINETUNE_TRAIN = os.path.join(TRAIN_DATA_DIR, "finetune_train.json")   # 最终微调训练数据

PILOT_N = 50                    # 试点蛋白数（确认质量后切全量）
MIN_SLICE = 20                  # Stage1 entry 切片最小长度
ALLOWED_ENTRY_TYPES = {         # Stage1 允许的 entry 类型
    "Domain", "Family", "Homologous_superfamily", "Repeat",
    "Conserved_site", "Active_site", "Binding_site", "PTM",
}

# Stage1 均衡采样参数（控制最终 ~10 万条，缓解 entry 类型 / 单个术语长尾不均衡）
STAGE1_CAP_PER_ENTRY = 300      # 每个 entry_id 最多保留的切片数（保护稀有术语）
STAGE1_TYPE_QUOTA = 28000       # 每个 entry type 最多保留的切片数（压三大类、保稀有类）
STAGE1_STATS = os.path.join(TRAIN_DATA_DIR, "stage1_stats.json")  # 第一遍统计缓存

# ---------------------------------------------------------------------------
# M3 Stage3 (GRPO) 训练数据与参数
# ---------------------------------------------------------------------------
RL_DATA_DIR = os.path.join(DATA_DIR, "rl_data")

# 产物
RL_CANDIDATES_TRAIN = os.path.join(RL_DATA_DIR, "candidates_train.jsonl")  # 均衡采样前的候选 prompt
RL_CANDIDATES_DEV = os.path.join(RL_DATA_DIR, "candidates_dev.jsonl")
RL_TRAIN_PROMPTS = os.path.join(RL_DATA_DIR, "grpo_train.jsonl")           # RL 训练 prompt（最终）
RL_DEV_PROMPTS = os.path.join(RL_DATA_DIR, "grpo_dev.jsonl")              # dev 集（选 checkpoint / 监控）
RL_GT_INDEX = os.path.join(RL_DATA_DIR, "gt_index.jsonl")                 # reward 参照（只含 entries 派生量）
RL_STATS = os.path.join(RL_DATA_DIR, "stats.json")

RL_DEV_PERMILLE = 50            # dev 留出比例（千分比，按蛋白 id 哈希确定性划分）
RL_MAX_ENTRIES_E1 = 8           # entry_list 的蛋白 entry 数上限：超出则该蛋白不出此题
RL_NEGATIVE_POOL = 2000         # 负例兜底池：按频次取前 N 个高频 entry

# 真值特异性：正确答案须"小而具体"，否则组内无方差、reward 无法区分。
# 覆盖整条链的真值使"无脑答 1..L"成为最优解；真值过窄时任何作答都趋近 0、梯度被噪声吞掉。
# 实测只有覆盖 [5%, 40%] 链长这一段模型能稳定优于退化基线。
RL_MIN_TRUTH_COVERAGE = 0.05    # entry_locate：真值覆盖链长的下限
RL_MAX_TRUTH_COVERAGE = 0.40    # entry_locate：真值覆盖链长的上限
RL_MAX_WINDOW_TRUTH = 3         # fragment_entry：覆盖窗口的条目数上限
RL_MAX_TRUTH_SEGMENTS = 3       # entry_locate：真值的独立区段数上限

RL_SEQ_LENGTH_THRESHOLD = 300   # seq_property：长度判断题的阈值（全库长度中位数 p50 = 307）

# go_choice 的选项数（1 个正确术语 + RL_GO_CHOICE_N - 1 个兄弟术语干扰）。
# 判断题只有两个答案、基座已基本会做，扩成选择题才重新有区分度；选项数由标定选定：4 选 1
# 的通过率与 Yes/No 相当（0.802），6 选 1 降到 0.646 且组内有方差的比例升到 75%，是落点最好的一档。
RL_GO_CHOICE_N = 6

# 每蛋白各任务的候选条数上限。多候选任务按此上限在候选池里确定性取样：entry_list 与
# seq_property 每个蛋白只有一道固定题（配额恒为 1），其余任务的候选数受真值与负例供给限制，
# 实际常少于上限。
RL_CANDS_PER_TASK = {
    "entry_list": 1,
    "entry_locate": 2,
    "entry_locate_fmt": 2,
    "fragment_entry": 2,
    "entry_present": 1,
    "go_judge": 1,
    "go_choice": 2,
    "entry_choice": 2,
    "seq_property": 1,
}

# 逐任务 reward 权重。组内优势值 = reward − 组均值，且 loss 不做组内标准化（scale_rewards
# 为 "none"），故权重直接决定该任务每组采样的梯度量级；权重 ≤ 1 保证单组优势的幅度不超过原始分。
# 三个证据层任务（列出全部条目 / 定位区间 / 由区间反推条目）离饱和最远，给满权重；两个判断题的
# 组内方差最小（实测全对组占比最高），降到一半，让训练信号少花在已经会的题上。
# entry_locate_fmt 是 entry_locate 的格式化题面变体（判据多一道格式门控），权重与之一致。
RL_TASK_WEIGHTS = {
    "entry_list": 1.0,
    "entry_locate": 1.0,
    "entry_locate_fmt": 1.0,
    "fragment_entry": 1.0,
    "entry_present": 0.5,
    "go_judge": 0.5,
    "go_choice": 1.0,
    "entry_choice": 1.0,
    "seq_property": 1.0,
}

# 最终训练集的单任务占比上限（超出部分确定性下采样）
RL_TASK_MAX_RATIO = 0.3

# 多任务混合训练的保留任务集。这批任务在训练集里取等量配额，于是每个优化步里各任务的 prompt
# 数相同——配比不再是变量，任务间的差异才能单变量归因。
RL_MIX_TASKS = ("entry_list", "entry_locate", "fragment_entry", "go_choice", "seq_property")

# dev 集的单任务条数上限。dev 蛋白随蛋白池一起扩，不封顶时 1000 步训练的 eval 开销会追平训练本身。
RL_DEV_MAX_PER_TASK = 60

# ---------------------------------------------------------------------------
# 通用 CoT 语料（保持底座通用推理/语言能力，与领域 CoT 混合训练）
# ---------------------------------------------------------------------------
GENERAL_COT_DIR = os.path.join(DATA_DIR, "general_cot")

GENERAL_COT_RAW_DIR = os.path.join(GENERAL_COT_DIR, "raw_hf")   # 各源原始数据下载缓存（datasets cache_dir）

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "")

GENERAL_COT_TRAIN = os.path.join(GENERAL_COT_DIR, "general_cot_train.json")  # 最终混合数据（~500k）
GENERAL_COT_DEV = os.path.join(GENERAL_COT_DIR, "general_cot_dev.json")      # 抽查集（~2k）
GENERAL_COT_STATS = os.path.join(GENERAL_COT_DIR, "general_cot_stats.json")  # 各源过滤/去重统计

GENERAL_COT_TARGET = 500000        # 最终混合数据条数目标
GENERAL_COT_DEV_N = 2000           # dev 抽查集条数
GENERAL_COT_MAX_CHARS = 16000      # 单条长度上限（字符近似，约 8k tokens）

# 各源规格与配额（条）。全部为含 CoT 的推理型数据；不保留中文专用子集、不保留无思考过程样本。
# key -> dict(hf, config, split, quota)。config 为 None 表示默认 config。
# 数学类仅保留有「直接答案字段」的源（openmath: expected_answer / openr1math: answer），
# 不再从 CoT 文本启发式抽取最终答案。
GENERAL_COT_SOURCES = {
    # —— 对话/通用 CoT（SmolTalk2 think 子集，Qwen3-32B 生成，本身即 <think> 格式）——
    "smoltalk_systemchats": {"hf": "HuggingFaceTB/smoltalk2", "config": "SFT", "split": "smoltalk_systemchats_Qwen3_32B_think", "quota": 30000},
    "smoltalk_multiturn":   {"hf": "HuggingFaceTB/smoltalk2", "config": "SFT", "split": "multi_turn_reasoning_if_think", "quota": 30000},
    "smoltalk_table":       {"hf": "HuggingFaceTB/smoltalk2", "config": "SFT", "split": "table_gpt_Qwen3_32B_think", "quota": 15000},
    "smoltalk_aya":         {"hf": "HuggingFaceTB/smoltalk2", "config": "SFT", "split": "aya_dataset_Qwen3_32B_think", "quota": 15000},
    "smoltalk_everyday":    {"hf": "HuggingFaceTB/smoltalk2", "config": "SFT", "split": "smoltalk_everyday_convs_reasoning_Qwen3_32B_think", "quota": 3000},
    "smoltalk_multiling8":  {"hf": "HuggingFaceTB/smoltalk2", "config": "SFT", "split": "smoltalk_multilingual8_Qwen3_32B_think", "quota": 60000},
    # —— 通用推理（非数学）——
    "score":       {"hf": "jon7009/SCoRe", "config": None, "split": "train", "quota": 80000},
    # —— 数学（有直接答案字段）——
    "openmath":    {"hf": "nvidia/OpenMathInstruct-2", "config": None, "split": "train", "quota": 70000},
    "openr1math":  {"hf": "open-r1/OpenR1-Math-220k", "config": "default", "split": "train", "quota": 86000},
    # —— R1 通用推理（清洗 <|begin_of_thought|> 等标记后，thought→CoT、solution→answer）——
    "openthoughts": {"hf": "open-thoughts/OpenThoughts-114k", "config": None, "split": "train", "quota": 114000},
}

# ---------------------------------------------------------------------------
# 模型路径（基座模型下载 / base 组装 / 训练 checkpoint）
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(REPO_ROOT, "models")
QWEN_PATH = os.path.join(MODEL_DIR, "Qwen3-4B")
ESM_PATH = os.path.join(MODEL_DIR, "esm2_t30")
BASE_PATH = os.path.join(MODEL_DIR, "base")
STAGE1_OUTPUT = os.path.join(MODEL_DIR, "stage1")
# vLLM rollout 加载的纯 Qwen3 decoder（词表与 PLM 侧对齐，见 scripts/setup/build_vllm_base.py）
VLLM_BASE_PATH = os.path.join(MODEL_DIR, "qwen3_decoder_plm")


def ensure_dirs() -> None:
    """创建输出目录。"""
    for d in (RAW_DIR, INTERMEDIATE_DIR, SPLITS_DIR, AGGREGATED_DIR, TRAIN_DATA_DIR, TRAIN_DATA_BATCH_DIR,
              RL_DATA_DIR):
        os.makedirs(d, exist_ok=True)
