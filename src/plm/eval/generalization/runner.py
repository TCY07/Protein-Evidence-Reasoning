"""评测执行层：构造评测样本、分片推理、落盘。

评测在若干泛化维度（division）上分别进行，每个维度给出一个测试蛋白集合。分两步使用：

    python -m plm.eval.generalization.runner build --task sub --division d1 \\
        --out_dir tmp/eval_generalization
    python -m plm.eval.generalization.runner run --task sub --model OursQwen --division d1 \\
        --llm_name_or_path models/stage2/checkpoint-10672 --shard_idx 0 --num_shards 4

build 每个（任务, 划分）只做一次（CPU），run 按分片在各卡上并行。
"""

import argparse
import json
import os
import random
from dataclasses import asdict

from plm.data import config
from plm.eval.generalization.prompts import expand_variants
from plm.eval.generalization.schema import Result
from plm.eval.generalization.tasks import BUILD_TASKS, TASKS, build_samples_for
from plm.eval.generalization.tasks.go import ASPECTS

# 泛化维度：每个划分给出一个测试蛋白集合，三者在数据构造上彼此正交
DIVISIONS = {
    "d1": "序列隔离：MMseqs2 簇与 train_core 不相交（identity ≤ 30%）",
    "time": "时间隔离：t0 release 中尚不存在的蛋白",
    "d3": "物种隔离：属于留出的门/纲",
    "inter": "三重隔离：d1 ∩ d2 ∩ d3，序列、时间、物种同时未见",
}

# 各划分对应的聚合产物。不需要 `new` 标记的任务直接取各自划分的测试集，覆盖面更完整；
# d1/inter 用体积最小的 D1 产物。
DIVISION_SOURCES = {
    "d1": config.AGG_D1_TEST,
    "time": config.AGG_D2_TEST,
    "d3": config.AGG_D3_TEST,
    "inter": config.AGG_D1_TEST,
}

# 构建域：一次扫描产出若干细粒度任务
BUILD_GROUPS = ("go", "sub", "catalytic", "function", "ec")


def division_help() -> str:
    # argparse 会用 % 做格式化，描述里的百分号需转义
    text = "泛化维度：" + "；".join(f"{key} = {value}" for key, value in DIVISIONS.items())
    return text.replace("%", "%%")


def source_for(group: str, division: str) -> str:
    """该（构建域, 划分）的真值来源。

    GO 的命题取自 t1 新增标记，而新增标记只存在于 D2 聚合产物中，故 GO 恒用 D2。
    """
    return config.AGG_D2_TEST if group == "go" else DIVISION_SOURCES[division]


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------

def iter_json_array(path: str, chunk_size: int = 1 << 22):
    """流式迭代 JSON 数组的元素：聚合产物最大数 GB，不能整体载入内存。"""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf = f.read(chunk_size)
        if not buf:
            return
        pos = buf.index("[") + 1
        while True:
            while pos < len(buf) and buf[pos] in " \n\r\t,":
                pos += 1
            if pos >= len(buf):
                buf = f.read(chunk_size)
                if not buf:
                    return
                pos = 0
                continue
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except ValueError:
                rest = buf[pos:]
                more = f.read(chunk_size)
                if not more:
                    return
                buf = rest + more
                pos = 0
                continue
            yield obj
            pos = end


def _load_ids(path: str) -> set[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return set(data) if isinstance(data, list) else set(data)


def load_division_ids(division: str) -> set[str]:
    """返回某个泛化维度对应的测试蛋白 id 集合。"""
    if division == "d1":
        return _load_ids(config.SPLIT_D1_TEST)
    if division == "time":
        # t0 release 中不存在的蛋白：其全部注释都是 t0 之后才出现的
        return _load_ids(config.POOL_JSON) - _load_ids(config.SPLIT_D2_PRESENT_T0)
    if division == "d3":
        return _load_ids(config.SPLIT_D3_TEST)
    if division == "inter":
        ids: set[str] | None = None
        for path in (config.SPLIT_D1_TEST, config.SPLIT_D2_TEST, config.SPLIT_D3_TEST):
            current = _load_ids(path)
            ids = current if ids is None else (ids & current)
        return ids or set()
    raise ValueError(f"未知划分：{division}")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# 评测样本构造
# ---------------------------------------------------------------------------

def _sample_eligible_ids(
    path: str, wanted: set[str], group: str, seed: int, aspects, n_pos: int, n_neg: int
) -> set[str]:
    """先扫一遍确定能产出样本的蛋白池，再从中随机抽取（同 seed 可复现）。

    Sub 等任务只有部分蛋白能产出样本，直接在划分的蛋白集合里抽会浪费额度；
    按产物顺序截断则引入顺序偏差。
    """
    probe_rng = random.Random(seed)
    eligible = [
        record["id"]
        for record in iter_json_array(path)
        if record.get("id") in wanted
        and build_samples_for(group, record, probe_rng, aspects, n_pos, n_neg)
    ]
    return set(eligible)


def build_samples(
    out_path: str,
    group: str,
    division: str,
    seed: int,
    aspects: tuple[str, ...] = ASPECTS,
    n_pos: int = 1,
    n_neg: int = 1,
    test_size: int | None = None,
    only_tasks: set[str] | None = None,
    max_per_task: int | None = None,
    expand: bool = True,
    variants: tuple[str, ...] | None = None,
) -> tuple[int, int]:
    """扫描聚合产物，为该划分构造该构建域的全部评测样本；返回 (蛋白数, 样本数)。

    默认每条命题按 `prompts.PROMPT_VARIANTS` 展开成 5 条 prompt 变体，故样本数是命题数的
    5 倍；``expand=False`` 时不展开，问题文本即构建器产出的原始模板（与训练 prompt 逐字一致）；
    ``variants`` 限定只展开这些变体（如 ``("v0",)`` 只取官方模板），默认全部。

    ``only_tasks`` restricts output to the specified fine-grained tasks (e.g., ``go_mf``), and ``max_per_task`` caps each task.
    任务设样本数上限：达到上限的任务不再接收样本，全部目标任务都满即停止扫描。
    """
    if only_tasks is not None:
        unknown = only_tasks - set(BUILD_TASKS[group])
        if unknown:
            raise ValueError(f"构建域 {group} 不产出这些任务：{sorted(unknown)}")

    wanted = load_division_ids(division)
    path = source_for(group, division)
    if test_size:
        eligible = _sample_eligible_ids(path, wanted, group, seed, aspects, n_pos, n_neg)
        if len(eligible) > test_size:
            eligible = set(random.Random(seed).sample(sorted(eligible), test_size))
        wanted = wanted & eligible

    rng = random.Random(seed)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    targets = only_tasks or set(BUILD_TASKS[group])
    counts: dict[str, int] = {}

    n_proteins = n_samples = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for record in iter_json_array(path):
            if record.get("id") not in wanted:
                continue
            samples = build_samples_for(group, record, rng, aspects, n_pos, n_neg)
            if only_tasks is not None:
                samples = [s for s in samples if s.task in only_tasks]
            if expand:
                samples = expand_variants(samples, variants)
            if max_per_task is not None:
                kept = []
                for sample in samples:
                    if counts.get(sample.task, 0) < max_per_task:
                        counts[sample.task] = counts.get(sample.task, 0) + 1
                        kept.append(sample)
                samples = kept
            for sample in samples:
                f.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
            n_samples += len(samples)
            n_proteins += bool(samples)
            if max_per_task is not None and all(
                counts.get(task, 0) >= max_per_task for task in targets
            ):
                break
    return n_proteins, n_samples


# ---------------------------------------------------------------------------
# 推理
# ---------------------------------------------------------------------------

def run_shard(
    samples: list[dict],
    adapter,
    division: str,
    shard_idx: int,
    num_shards: int,
    batch_size: int,
    out_path: str,
    seed: int,
    scoring: str,
) -> tuple[int, int]:
    """按蛋白分片后推理，逐批写结果 jsonl；返回 (处理的样本数, 跳过的生成任务样本数)。

    scoring 取 generate / first_token / both；生成任务没有候选答案，只在自由生成口径下有值。
    同一命题的各 prompt 变体共用 protein_id，故按蛋白分片不会把变体拆散。
    """
    proteins = sorted({p["protein_id"] for p in samples})
    mine = set(proteins[shard_idx::num_shards])
    selected = [p for p in samples if p["protein_id"] in mine]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_skipped = 0
    with open(out_path, "w", encoding="utf-8") as f:
        # 同一批样本必须共用一组候选答案与同一个答案引导前缀，故先按 (细粒度任务,
        # prompt 变体) 分区，再在分区内分批：不同变体的问题文本与引导前缀都不同
        for task, prompt_id in sorted({(p["task"], p.get("prompt_id", "")) for p in selected}):
            group = [
                p
                for p in selected
                if p["task"] == task and p.get("prompt_id", "") == prompt_id
            ]
            task_spec = TASKS[task]
            lead_in = group[0].get("lead_in", "")
            if task_spec.kind == "generation" and scoring == "first_token":
                n_skipped += len(group)
                continue
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                sequences = [p["sequence"] for p in batch]
                questions = [p["question"] for p in batch]

                outputs = [""] * len(batch)
                if scoring in ("generate", "both") or task_spec.kind == "generation":
                    outputs = adapter.generate(sequences, questions)
                ft_preds: list[str | None] = [None] * len(batch)
                if task_spec.classes and scoring in ("first_token", "both"):
                    ft_preds = list(
                        adapter.score_tokens(sequences, questions, task_spec.classes, lead_in)
                    )

                for sample, output, ft in zip(batch, outputs, ft_preds):
                    result = Result(
                        protein_id=sample["protein_id"],
                        division=division,
                        task=sample["task"],
                        kind=sample["kind"],
                        label=sample["label"],
                        predict=task_spec.parse(output) if output else None,
                        predict_ft=ft,
                        raw_output=output,
                        seed=seed,
                        classes=sample["classes"],
                        term=sample.get("term", ""),
                        term_go_id=sample.get("term_go_id", ""),
                        prompt_id=prompt_id,
                    )
                    f.write(result.to_json_line() + "\n")
                f.flush()
    return len(selected), n_skipped


def build_adapter(args):
    """按 --model 装配对应的模型适配器。"""
    if args.model == "OursQwen":
        from plm.eval.generalization.models.ours import OursAdapter

        return OursAdapter(
            args.llm_name_or_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            thinking=not args.no_thinking,
        )
    if args.model == "InstructProtein":
        from plm.eval.generalization.models.instructprotein import InstructProteinAdapter

        return InstructProteinAdapter(
            cache_dir=args.cache_dir, device=args.device, max_new_tokens=args.max_new_tokens
        )
    if args.model == "ProtT3":
        from plm.eval.generalization.models.prott3 import ProtT3Adapter

        return ProtT3Adapter(
            args.prott3_checkpoint,
            args.prott3_root,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
    raise ValueError(f"未知模型：{args.model}")


def load_tokenizer(args):
    """只加载分词器，用于校验候选答案的可区分性（比装配完整模型便宜得多）。"""
    if args.model == "OursQwen":
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(args.llm_name_or_path)
    if args.model == "InstructProtein":
        import transformers

        return transformers.AutoTokenizer.from_pretrained(
            "hicai-zju/InstructProtein", cache_dir=args.cache_dir
        )
    if args.model == "ProtT3":
        return build_adapter(args).tokenizer
    raise ValueError(f"未知模型：{args.model}")


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, choices=["OursQwen", "InstructProtein", "ProtT3"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--llm_name_or_path", default=None, help="OursQwen 的权重路径")
    parser.add_argument("--cache_dir", default=None, help="InstructProtein 的权重缓存目录")
    parser.add_argument("--prott3_checkpoint", default=None)
    parser.add_argument("--prott3_root", default=os.environ.get("PROTT3_ROOT", "ProtT3"),
                        help="ProtT3 源码目录（默认取环境变量 PROTT3_ROOT，否则为项目同级 ProtT3/）")


def samples_path(out_dir: str, group: str, division: str, seed: int) -> str:
    return os.path.join(out_dir, f"samples_{group}_{division}_seed{seed}.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="多任务泛化评测")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="构造评测样本（CPU，每个任务与划分只跑一次）")
    build.add_argument("--out_dir", default="tmp/eval_generalization")
    build.add_argument("--task", default="go", choices=[*BUILD_GROUPS, "all"])
    build.add_argument("--division", default="inter", choices=list(DIVISIONS), help=division_help())
    build.add_argument("--aspects", nargs="+", default=list(ASPECTS), choices=list(ASPECTS))
    build.add_argument("--seed", type=int, default=2025)
    build.add_argument("--n_pos", type=int, default=1)
    build.add_argument("--n_neg", type=int, default=1)
    build.add_argument(
        "--test_size",
        type=int,
        default=None,
        help="从能产出样本的蛋白里随机抽取的蛋白数上限，用于非全量试跑（默认全量）",
    )
    build.add_argument(
        "--only_tasks",
        nargs="+",
        default=None,
        help="Optional subset of fine-grained tasks (e.g., go_mf sub); defaults to all tasks in the group",
    )
    build.add_argument(
        "--max_per_task",
        type=int,
        default=None,
        help="每个细粒度任务的评测样本数上限；达到上限的任务不再接收样本",
    )
    build.add_argument(
        "--no_variants",
        action="store_true",
        help="不展开 prompt 变体：问题文本取构建器产出的原始模板，与训练 prompt 逐字一致",
    )
    build.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="只展开这些 prompt 变体（如 v0 取官方模板）；默认展开全部，--no_variants 时不展开",
    )

    run = sub.add_parser("run", help="跑评测")
    add_model_args(run)
    run.add_argument("--out_dir", default="tmp/eval_generalization")
    run.add_argument("--task", default="go", choices=[*BUILD_GROUPS, "all"])
    run.add_argument("--division", default="inter", choices=list(DIVISIONS), help=division_help())
    run.add_argument("--seed", type=int, default=2025)
    run.add_argument("--shard_idx", type=int, default=0)
    run.add_argument("--num_shards", type=int, default=1)
    run.add_argument("--batch_size", type=int, default=8)
    run.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="生成上限；thinking 模式下需容纳推理链",
    )
    run.add_argument(
        "--no_thinking",
        action="store_true",
        help="关闭 thinking：预填空 think 块让模型直接作答（仅 OursQwen）",
    )
    run.add_argument(
        "--scoring",
        default="both",
        choices=["generate", "first_token", "both"],
        help="评分口径：自由生成 / 首 token 判定 / 两者都算",
    )

    validate = sub.add_parser("validate", help="校验候选答案在各模型分词器下是否可区分")
    add_model_args(validate)
    validate.add_argument("--task", default="all", choices=[*BUILD_GROUPS, "all"])

    args = parser.parse_args()

    if args.command == "validate":
        from plm.eval.generalization.models.base import surface_candidates, validate_candidates

        tokenizer = load_tokenizer(args)
        groups = BUILD_GROUPS if args.task == "all" else (args.task,)
        for group in groups:
            for name in BUILD_TASKS[group]:
                spec = TASKS[name]
                if not spec.classes:
                    print(f"[{args.model}] {name}：生成任务，无候选答案")
                    continue
                # 是否产出 think 段决定候选面形，两种情形都要查
                for label, prefix in (("think 完成", "</think>\n\n"), ("think 截断", "")):
                    surface = surface_candidates([prefix + spec.lead_in], spec.classes)
                    validate_candidates(tokenizer, surface)
                    firsts = [
                        tokenizer(text, add_special_tokens=False)["input_ids"][0] for text in surface
                    ]
                    print(
                        f"[{args.model}] {name}（{label}）：{len(surface)} 个候选"
                        f"首 token 互不相同 ✓  {firsts}"
                    )
        return

    samples_files = [
        samples_path(args.out_dir, group, args.division, args.seed)
        for group in (BUILD_GROUPS if args.task == "all" else (args.task,))
    ]

    if args.command == "build":
        specs = list(zip((BUILD_GROUPS if args.task == "all" else (args.task,)), samples_files))
        for group, path in specs:
            n_proteins, n_samples = build_samples(
                path,
                group,
                args.division,
                args.seed,
                tuple(args.aspects),
                args.n_pos,
                args.n_neg,
                args.test_size,
                set(args.only_tasks) if args.only_tasks else None,
                args.max_per_task,
                not args.no_variants,
                tuple(args.variants) if args.variants else None,
            )
            print(
                f"[{group}] 评测样本已写入 {path}：{n_proteins} 个蛋白，"
                f"{n_samples} 条评测样本（命题 × prompt 变体）"
            )
        return

    missing = [path for path in samples_files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"评测样本文件不存在，请先执行 build：{missing}")

    samples = [sample for path in samples_files for sample in read_jsonl(path)]
    adapter = build_adapter(args)
    result_path = os.path.join(
        args.out_dir,
        f"results_{args.model}_{args.task}_{args.division}_seed{args.seed}_{args.scoring}"
        f"_shard{args.shard_idx}.jsonl",
    )
    n, n_skipped = run_shard(
        samples,
        adapter,
        args.division,
        args.shard_idx,
        args.num_shards,
        args.batch_size,
        result_path,
        args.seed,
        args.scoring,
    )
    skip_note = f"，跳过 {n_skipped} 条生成任务样本（无候选答案）" if n_skipped else ""
    print(f"[{args.model}] shard {args.shard_idx}/{args.num_shards}：{n} 条结果{skip_note} -> {result_path}")


if __name__ == "__main__":
    main()
