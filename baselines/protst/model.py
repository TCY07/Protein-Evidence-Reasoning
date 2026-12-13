"""ProtST 的匹配头与配对数据集。"""

import torch
from torch import nn
from torch.utils.data import Dataset


class PairClassifier(nn.Module):
    """输入蛋白 / 文本两侧的对齐 embedding，输出一个匹配 logit。

    特征拼接 `[prot, text, prot*text, |prot-text|, cos]`，共 4*dim+1 维，再经 2 层 MLP。
    既保留对齐相似度信号，也允许模型学习交互特征。
    """

    def __init__(self, dim: int = 512, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        in_dim = 4 * dim + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, prot: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        cos = (prot * text).sum(dim=-1, keepdim=True)
        feat = torch.cat([prot, text, prot * text, (prot - text).abs(), cos], dim=-1)
        return self.mlp(feat).squeeze(-1)


class PairDataset(Dataset):
    """(蛋白, 候选文本) 配对数据集，直接从预计算的 embedding 表查表。"""

    def __init__(self, items, protein_index: dict, text_index: dict, protein_emb, text_emb):
        self.items = items
        self.protein_index = protein_index
        self.text_index = text_index
        self.protein_emb = protein_emb
        self.text_emb = text_emb

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        protein_id, text, target = self.items[i]
        return (
            self.protein_emb[self.protein_index[protein_id]],
            self.text_emb[self.text_index[text]],
            target,
        )
