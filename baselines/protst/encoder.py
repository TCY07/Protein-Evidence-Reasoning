"""ProtST-ESM2 表征编码器：装配官方预训练权重，输出蛋白侧与文本侧的对齐 embedding。

蛋白侧 = ESM-2-650M 的残基均值表征 → `graph_mlp`；文本侧 = PubMedBERT 的 token 均值表征
→ `text_mlp`。两侧同为 512 维且处在 ProtST 对比学习对齐后的同一空间，可直接拼接或算相似度。

按 ProtST 的权重命名直接装配等价结构，不依赖 torchdrug 的编译扩展——本机的 `torch_scatter`
与 `torch_cluster` 均无法加载，`torchdrug.layers`/`torchdrug.models` 不可用。
"""

import contextlib
import os

import torch
from torch import nn


@contextlib.contextmanager
def _weights_only_false():
    """fair-esm 的权重文件含 argparse.Namespace，torch>=2.6 的默认 weights_only=True 会拒载。"""
    original = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


class _Projection(nn.Module):
    """torchdrug `layers.MLP` 的等价结构：逐层 Linear，末层之外接 ReLU（无 dropout）。"""

    def __init__(self, in_dim: int, hidden_dims: list[int]):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            features = torch.relu(layer(features))
        return self.layers[-1](features)


# ProtST 的残基体系只覆盖 20 种标准氨基酸，非标准残基先映射再剔除
_STANDARD_AAS = frozenset("ACDEFGHIKLMNPQRSTVWY")
_AMBIGUOUS_TRANS = str.maketrans({"B": "N", "Z": "Q", "U": "C", "O": "L", "J": "L", "X": "G"})


class ProtSTEncoder:
    """冻结的 ProtST 双塔编码器。"""

    def __init__(
        self,
        ckpt_path: str,
        esm_ckpt_path: str,
        text_model_dir: str,
        device: str = "cuda",
        max_protein_length: int = 550,
        max_text_length: int = 128,
        output_dim: int = 512,
    ):
        import esm
        from transformers import BertModel, BertTokenizer

        self.device = torch.device(device)
        self.max_protein_length = max_protein_length
        self.max_text_length = max_text_length
        self.output_dim = output_dim

        with _weights_only_false():
            model_data = torch.load(esm_ckpt_path, map_location="cpu")
        # 不走 load_model_and_alphabet_local：它按文件名判定 650M 需要 contact-regression
        # 权重文件，而本机只有主权重，该文件不存在且与本编码器无关。
        model_name = os.path.basename(esm_ckpt_path).removesuffix(".pt")
        self.esm, self.alphabet = esm.pretrained.load_model_and_alphabet_core(
            model_name, model_data, None
        )
        self.repr_layer = self.esm.num_layers
        esm_hidden = self.esm.embed_dim

        self.tokenizer = BertTokenizer.from_pretrained(text_model_dir)
        # ProtST 的文本塔只用到编码器输出，不含 pooler 层
        self.bert = BertModel.from_pretrained(text_model_dir, add_pooling_layer=False)
        bert_hidden = self.bert.config.hidden_size

        self.graph_mlp = _Projection(esm_hidden, [esm_hidden, output_dim])
        self.text_mlp = _Projection(bert_hidden, [bert_hidden, output_dim])

        self._load_pretrain(ckpt_path)

        self.esm.to(self.device).eval().requires_grad_(False)
        self.bert.to(self.device).eval().requires_grad_(False)
        self.graph_mlp.to(self.device).eval().requires_grad_(False)
        self.text_mlp.to(self.device).eval().requires_grad_(False)

    def _load_pretrain(self, ckpt_path: str) -> None:
        """从 ProtST 预训练权重里按前缀拆出蛋白侧与文本侧，分别灌进对应结构。"""
        state = torch.load(os.path.expanduser(ckpt_path), map_location="cpu", weights_only=False)
        state = state["model"] if isinstance(state, dict) and "model" in state else state

        def take(prefix: str) -> dict[str, torch.Tensor]:
            return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}

        plan = (
            (self.esm, take("protein_model.model."), "蛋白侧 ESM-2"),
            (self.graph_mlp, take("protein_model.graph_mlp."), "蛋白侧投影"),
            (self.bert, take("text_model.model.bert."), "文本侧 BERT"),
            (self.text_mlp, take("text_model.text_mlp."), "文本侧投影"),
        )
        for module, weights, tag in plan:
            missing, unexpected = module.load_state_dict(weights, strict=False)
            real_missing = [k for k in missing if not k.endswith("position_ids")]
            if real_missing:
                raise RuntimeError(f"[ProtST] {tag} 缺少权重：{real_missing[:5]}")
            print(f"[ProtST] {tag}：载入 {len(weights)} 项，未命中 {len(real_missing)} 项，多余 {len(unexpected)} 项")

    # ------------------------------------------------------------------
    # 编码
    # ------------------------------------------------------------------

    def _sanitize_sequence(self, sequence: str) -> str:
        """非标准残基映射为标准残基，并剔除其余字符；空串回落为单残基。"""
        sequence = sequence.translate(_AMBIGUOUS_TRANS)
        sequence = "".join(c for c in sequence if c in _STANDARD_AAS)
        return sequence or "G"

    @torch.no_grad()
    def encode_proteins(self, sequences: list[str], batch_size: int = 16) -> torch.Tensor:
        """蛋白序列 → [N, output_dim]，逐行 L2 归一化。"""
        cls_idx = self.alphabet.cls_idx
        eos_idx = self.alphabet.eos_idx
        pad_idx = self.alphabet.padding_idx
        features = []
        for start in range(0, len(sequences), batch_size):
            chunk = sequences[start:start + batch_size]
            token_lists = []
            for sequence in chunk:
                residues = self._sanitize_sequence(sequence)[:self.max_protein_length]
                tokens = [self.alphabet.get_idx(c) for c in residues]
                token_lists.append([cls_idx] + tokens + [eos_idx])

            width = max(len(tokens) for tokens in token_lists)
            input_ids = torch.full((len(chunk), width), pad_idx, dtype=torch.long, device=self.device)
            residue_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for row, tokens in enumerate(token_lists):
                length = len(tokens)
                input_ids[row, :length] = torch.tensor(tokens, device=self.device)
                residue_mask[row, 1:length - 1] = True  # 排除首 BOS 与末 EOS

            hidden = self.esm(input_ids, repr_layers=[self.repr_layer])["representations"][self.repr_layer]
            weights = residue_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1.0)
            features.append(self.graph_mlp(pooled).cpu())

        if not features:
            return torch.empty(0, self.output_dim)
        return self._normalize(torch.cat(features, dim=0))

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        """文本 → [N, output_dim]，逐行 L2 归一化。"""
        cls_idx = self.tokenizer.cls_token_id
        pad_idx = self.tokenizer.pad_token_id
        special = {cls_idx, self.tokenizer.sep_token_id, pad_idx}
        features = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            token_lists = [
                [cls_idx] + self.tokenizer.encode(
                    text, max_length=self.max_text_length, truncation=True, add_special_tokens=False
                )
                for text in chunk
            ]
            width = max(len(tokens) for tokens in token_lists)
            input_ids = torch.full((len(chunk), width), pad_idx, dtype=torch.long, device=self.device)
            attention_mask = torch.zeros_like(input_ids)
            for row, tokens in enumerate(token_lists):
                input_ids[row, :len(tokens)] = torch.tensor(tokens, device=self.device)
                attention_mask[row, :len(tokens)] = 1

            hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            keep = ~torch.isin(input_ids, torch.tensor(sorted(special), device=self.device))
            weights = keep.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1.0)
            features.append(self.text_mlp(pooled).cpu())

        if not features:
            return torch.empty(0, self.output_dim)
        return self._normalize(torch.cat(features, dim=0))

    @staticmethod
    def _normalize(features: torch.Tensor) -> torch.Tensor:
        return features / (features.norm(dim=-1, keepdim=True) + 1e-12)
