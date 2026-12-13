"""ESM-2 冻结编码器 + 分类头（线性探针）。

编码器（`models/esm2_t30`）全程冻结、不参与梯度；只训练一个从残基平均表征到类别
logits 的头。ESM-2 没有 [CLS] 语义，故在残基位置取平均，排除 <cls>/<pad>/<eos>。
"""

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


class Esm2Classifier(nn.Module):
    """冻结的 ESM-2 表征 + 可训练分类头。"""

    def __init__(self, esm_path: str, n_classes: int, mlp_hidden: int | None = None,
                 dropout: float = 0.1):
        super().__init__()
        # 走均值池化，不需要 EsmModel 的 pooler 层（预训练权重也不含它）
        self.esm = AutoModel.from_pretrained(esm_path, add_pooling_layer=False)
        self.esm.requires_grad_(False)
        self.esm.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(esm_path)
        self.hidden_size = self.esm.config.hidden_size
        self.n_classes = n_classes
        # 非残基位置的特殊 token：均值池化时排除，等价官方示例的 repr[1:len(seq)+1]
        self.special_ids = {
            self.tokenizer.convert_tokens_to_ids(token)
            for token in ("<cls>", "<pad>", "<eos>")
        }
        if mlp_hidden:
            self.head = nn.Sequential(
                nn.Linear(self.hidden_size, mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, n_classes),
            )
        else:
            self.head = nn.Linear(self.hidden_size, n_classes)

    def mean_pool(self, hidden_state: torch.Tensor, input_ids: torch.Tensor,
                  attention_mask: torch.Tensor) -> torch.Tensor:
        """在残基位置取平均。

        ESM-2 的 <cls>/<eos> 是序列边界 token 而非氨基酸残基，各占一个位置编码；
        <pad> 位置经 LayerNorm 后并非精确零，故三者都须显式排除。返回 fp32 供头使用。
        """
        keep = attention_mask.bool()
        for token_id in self.special_ids:
            keep = keep & (input_ids != token_id)
        weights = keep.unsqueeze(-1).to(hidden_state.dtype)
        pooled = (hidden_state * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return pooled.float()

    def embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
              autocast_dtype: torch.dtype | None = None) -> torch.Tensor:
        """冻结编码器的残基平均表征。"""
        with torch.no_grad():
            if autocast_dtype is not None:
                with torch.autocast("cuda", dtype=autocast_dtype):
                    out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
            else:
                out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pool(out.last_hidden_state, input_ids, attention_mask)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                autocast_dtype: torch.dtype | None = None) -> torch.Tensor:
        return self.head(self.embed(input_ids, attention_mask, autocast_dtype))

    def save_head(self, path: str, classes: list[str], task: str, **meta) -> None:
        """只保存头与类别表；ESM-2 权重从 config.ESM_PATH 重新加载，不重复落盘。"""
        torch.save(
            {
                "head": self.head.state_dict(),
                "classes": list(classes),
                "task": task,
                "hidden_size": self.hidden_size,
                "n_classes": self.n_classes,
                **meta,
            },
            path,
        )
