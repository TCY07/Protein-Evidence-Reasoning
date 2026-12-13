"""PLM 模型测试入口：交互式对话与按文件批量推理。

两种模式共用同一条生成路径：
  - messages 用 ``add_seps`` 拼成 prompt（与 `dataset.py` 训练时的口径一致），末尾补
    ``<|im_start|>assistant\\n`` 作为生成起点；
  - ``protein_sequences`` 交给 processor 展开 ``<sequence>`` 占位并注入蛋白特征；
  - 单次 ``generate``，``<think>`` 块由模型自行产出（不做 eval.py 的 think 两段式拼装）。

推理口径加载：``training_args=None`` → 目录内若有 LoRA adapter 会合并回基座。

用法（需在有 GPU 的节点上执行）：
    python -m plm.infer.chat chat  --llm_name_or_path models/stage2/checkpoint-5000
    python -m plm.infer.chat batch --llm_name_or_path models/stage2/checkpoint-5000 \\
        --input data/messages.json --output tmp/messages_out.json

交互模式的命令：
    :seq <氨基酸序列>   追加一条蛋白序列，与提问中的 <sequence> 按出现顺序一一对应
    :clear              清空对话历史与已设置的序列
    :exit               退出
"""
import argparse
import json

import torch

from plm.dataset import add_seps, normalize_protein_sequences
from plm.load_model import load_model
from plm.utils import ModelArguments

ASSISTANT_PREFIX = "<|im_start|>assistant\n"
DEFAULT_MAX_NEW_TOKENS = 512


def load_chat_model(model_path, device="cuda"):
    """加载模型与 processor，返回 ``(model, processor)``。"""
    model, processor = load_model(ModelArguments(llm_name_or_path=model_path), device_map=device)
    model.eval()
    return model, processor


def strip_trailing_assistant(messages):
    """去掉末尾的 assistant 轮：本次要生成的就是最后一条 assistant 回复。

    训练数据里 assistant 段是标签（如 Stage1 的 entry 描述），把它当上下文喂回去
    等于提前给出答案，故一律丢弃。
    """
    messages = list(messages)
    while messages and messages[-1]["role"] == "assistant":
        messages.pop()
    return messages


def build_prompt(messages):
    return "".join(add_seps(messages)) + ASSISTANT_PREFIX


@torch.no_grad()
def generate_reply(model, processor, messages, protein_sequences=None, max_new_tokens=DEFAULT_MAX_NEW_TOKENS):
    """单条生成，返回模型的完整回复（含其自行产出的 ``<think>`` 块）。"""
    protein_sequences = protein_sequences or []
    prompt = build_prompt(messages)
    n_placeholder = prompt.count(processor.sequence_token)
    if n_placeholder != len(protein_sequences):
        raise ValueError(
            f"<sequence> 占位数量（{n_placeholder}）与蛋白序列数量（{len(protein_sequences)}）不一致："
            "每个 <sequence> 必须对应一条序列，并按出现顺序配对。"
        )

    inputs = processor(
        text=[prompt],
        protein_sequences=[protein_sequences],
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    output_ids = model.generate(
        inputs=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        protein_sequences=inputs["protein_sequences"],
        max_new_tokens=max_new_tokens,
    )
    # 走 inputs_embeds 的路径只回传新生成的 token（不含 prompt，与 eval.py 的 Base.generate 同一口径）。
    # <think>/</think> 不是 special token，skip_special_tokens 不会把它们去掉。
    return processor.tokenizer.decode(output_ids[0], skip_special_tokens=True)


def run_chat(model, processor, max_new_tokens):
    """交互式多轮对话，历史按 add_seps 逐轮拼接。"""
    messages, sequences = [], []
    print("进入交互模式。提问中出现 <sequence> 时，用 :seq <序列> 设置对应序列。")
    print("命令：:seq <序列> / :clear / :exit\n")

    while True:
        try:
            line = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == ":exit":
            break
        if line == ":clear":
            messages, sequences = [], []
            print("[已清空对话历史与序列]")
            continue
        if line.startswith(":seq"):
            sequence = line[len(":seq"):].strip()
            if not sequence:
                print("[用法] :seq <氨基酸序列>")
                continue
            sequences.append(sequence)
            preview = sequence[:40] + ("…" if len(sequence) > 40 else "")
            print(f"[已设置 {len(sequences)} 条序列，最新一条：{preview}]")
            continue
        if line.startswith(":"):
            print(f"[未知命令] {line}")
            continue

        messages.append({"role": "user", "content": line})
        try:
            reply = generate_reply(model, processor, messages, sequences, max_new_tokens)
        except ValueError as exc:
            messages.pop()
            print(f"[输入有误] {exc}")
            continue
        messages.append({"role": "assistant", "content": reply})
        print(f"模型：{reply}\n")


def run_batch(model, processor, input_path, output_path, max_new_tokens):
    """逐条推理：读 ``[{message, protein_sequences}, ...]``，结果写回同结构 + ``response``。"""
    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    results = []
    for i, record in enumerate(records):
        messages = strip_trailing_assistant(record["message"])
        sequences = normalize_protein_sequences(record.get("protein_sequences", []))
        reply = generate_reply(model, processor, messages, sequences, max_new_tokens)
        results.append({**record, "response": reply})
        preview = reply[:80].replace("\n", " ")
        print(f"[{i + 1}/{len(records)}] {preview}{'…' if len(reply) > 80 else ''}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {output_path}（{len(results)} 条）")


def main():
    parser = argparse.ArgumentParser(description="PLM 模型测试：交互式对话 / 按文件批量推理")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    def add_common_args(subparser):
        subparser.add_argument("--llm_name_or_path", type=str, required=True,
                               help="模型目录，或含 adapter_config.json 的 LoRA checkpoint 目录")
        subparser.add_argument("--device", type=str, default="cuda", help="模型加载设备")
        subparser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)

    chat_parser = subparsers.add_parser("chat", help="交互式对话")
    add_common_args(chat_parser)

    batch_parser = subparsers.add_parser("batch", help="从文件读 message 列表，结果写文件")
    add_common_args(batch_parser)
    batch_parser.add_argument("--input", type=str, required=True,
                              help="输入 JSON 数组，每条含 message 与 protein_sequences")
    batch_parser.add_argument("--output", type=str, required=True,
                              help="输出 JSON 数组，为输入记录追加 response 字段")

    args = parser.parse_args()

    model, processor = load_chat_model(args.llm_name_or_path, args.device)
    if args.mode == "chat":
        run_chat(model, processor, args.max_new_tokens)
    else:
        run_batch(model, processor, args.input, args.output, args.max_new_tokens)


if __name__ == "__main__":
    main()
