import torch
import torch.nn as nn

import os
import re
from typing import Optional, List, Union, Tuple
from abc import ABC, abstractmethod

import transformers
from transformers import ProcessorMixin, AutoModel, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import logging

logger = logging.get_logger(__name__)

class PLMProcessor(ProcessorMixin):
    attributes = ["protein_processor", "tokenizer"]
    protein_processor_class = "EsmTokenizer"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, protein_processor, tokenizer, **kwargs):
        self.sequence_token = "<sequence>" if not hasattr(tokenizer, "sequence_token") else tokenizer.sequence_token
        self.sequence_token_id = (
            tokenizer.sequence_token_id
            if getattr(tokenizer, "sequence_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.sequence_token)
        )
        self.protein_processor = protein_processor
        self.tokenizer = tokenizer
        super().__init__(protein_processor=protein_processor, tokenizer=tokenizer, **kwargs)

    def __call__(self, text=None, protein_sequences=None, return_tensors="pt", add_special_tokens=False, **kwargs):
        def flatten(lst):
            result = []
            for i in lst:
                if i is None:
                    continue
                result.extend(flatten(i) if isinstance(i, list) else [i])
            return result
        
        if protein_sequences is not None:
            if not isinstance(protein_sequences, list):
                protein_sequences = [protein_sequences]
            protein_sequences_flat = flatten(protein_sequences)
            if len(protein_sequences_flat) == 0:
                protein_inputs = {}
            else:
                protein_inputs = self.protein_processor(protein_sequences_flat, return_tensors=return_tensors, padding=True)
        else:
            protein_inputs = {}

        if isinstance(text, str):
            text = [text]
        
        text = text.copy()
        if protein_sequences is not None and protein_inputs:
            # 按文本内 <sequence> 实际出现次数顺序消费扁平蛋白列表；
            # 无 <sequence> 的纯文本样本不进入 while、不递增 index，因此混合 batch
            # （部分含蛋白、部分纯文本）下占位与蛋白特征仍能正确对齐。
            index = 0
            for i in range(len(text)):
                while self.sequence_token in text[i]:
                    n = protein_inputs['attention_mask'][index].sum().item()
                    text[i] = text[i].replace(self.sequence_token, f"<|placeholder|>" * n, 1)
                    index += 1
            for i in range(len(text)):
                text[i] = text[i].replace("<|placeholder|>", self.sequence_token)
        
        text_inputs = self.tokenizer(text, return_tensors=return_tensors, add_special_tokens=add_special_tokens, **kwargs)
        
        return_dict = text_inputs
        return_dict["protein_sequences"] = protein_inputs.get("input_ids", None)

        return return_dict

    def save_pretrained(self, save_directory, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        
        self.tokenizer.save_pretrained(save_directory, **kwargs)
        self.protein_processor.save_pretrained(os.path.join(save_directory, "protein_tokenizer"), **kwargs)

    @classmethod
    def from_pretrained(cls, save_directory, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(save_directory, trust_remote_code=True, **kwargs)
        if os.path.isdir(save_directory):
            protein_processor = transformers.EsmTokenizer.from_pretrained(
                os.path.join(save_directory, "protein_tokenizer"), **kwargs
            )
        else:
            protein_processor = transformers.EsmTokenizer.from_pretrained(
                save_directory, subfolder="protein_tokenizer", **kwargs
            )

        return cls(protein_processor=protein_processor, tokenizer=tokenizer)


class MMProjector(nn.Module):
    def __init__(self, in_dim, out_dim, mm_projector_type='linear'):
        super().__init__()

        if mm_projector_type == 'linear':
            self.projector = nn.Linear(in_dim, out_dim)
            return
        else:
            mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', mm_projector_type)
            if mlp_gelu_match:
                mlp_depth = int(mlp_gelu_match.group(1))
                modules = [nn.Linear(in_dim, out_dim)]
                for _ in range(1, mlp_depth):
                    modules.append(nn.GELU())
                    modules.append(nn.Linear(out_dim, out_dim))
                self.projector = nn.Sequential(*modules)
                return

        raise ValueError(f'Unknown projector type: {mm_projector_type}')
    
    def forward(self, x):
        return self.projector(x)


class MetaLM(ABC, nn.Module):
    def __init__(self, config):
        super(MetaLM, self).__init__(config)
        self.config = config

        self.protein_encoder = AutoModel.from_config(config.protein_encoder_config)
        self.mm_projector = MMProjector(
            in_dim=self.protein_encoder.config.hidden_size,
            out_dim=config.hidden_size,
            mm_projector_type=getattr(config, 'mm_projector_type', 'linear')
        )

    @abstractmethod
    def get_model(self):
        pass

    def encode_proteins(self, proteins):
        features = self.get_model().protein_encoder(
            input_ids=proteins.to(self.device),
            attention_mask=proteins.ne(self.protein_encoder.config.pad_token_id).to(self.device)
            ).last_hidden_state
        features = self.get_model().mm_projector(features)
        return features
    
    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        sequence_features: Optional[torch.FloatTensor] = None,
        features_mask: Optional[torch.FloatTensor] = None,
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_sequence_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.sequence_token_id, dtype=torch.long, device=self.device)
            )
            special_sequence_mask = special_sequence_mask.all(-1)
        else:
            special_sequence_mask = input_ids == self.config.sequence_token_id
        
        n_sequence_tokens = special_sequence_mask.sum()
        special_sequence_mask = special_sequence_mask.unsqueeze(-1).expand_as(inputs_embeds).to(self.device)
        if sequence_features is not None and inputs_embeds[special_sequence_mask].numel() < sequence_features[features_mask.bool()].numel():
            logger.warning(f"Sequence features and sequence tokens do not match: tokens: {n_sequence_tokens}, features {sequence_features[features_mask.bool()].shape[0]}. This could be caused by truncation.")
        if sequence_features is not None and inputs_embeds[special_sequence_mask].numel() > sequence_features[features_mask.bool()].numel():
            logger.error(f"More sequence tokens than sequence features: tokens: {n_sequence_tokens}, features {sequence_features[features_mask.bool()].shape[0]}. This should not happen.")

        return special_sequence_mask

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels, sequences=None
    ):
        # input_ids, attention_mask, labels, sequences = \
        #     map(lambda x: x.to(self.device) if x is not None else x, [input_ids, attention_mask, labels, sequences])

        # 混合数据下 batch 可能完全不含蛋白（通用 CoT 的纯文本样本）。此时仍要让编码器与
        # 投影层参与前向：数据并行的梯度归约要求各 rank 的 micro-batch 执行同一组模块，
        # 否则投影层的梯度只在含蛋白的 rank 上产生，集合通信会互相等待而挂起。
        has_protein = sequences is not None and len(sequences) > 0
        if has_protein:
            protein_features = self.encode_proteins(sequences)
        else:
            # 占位蛋白：单个 ESM <cls> token（id 0），特征不注入 embedding，只用来让编码器与
            # 投影层进入计算图。这里的 token 不能用 <mask>：ESM 在 token_dropout=True 时按
            # 1/(1 - mask 占比) 反比例缩放 embedding，整条序列都是 <mask> 时分母为 0、输出 NaN。
            # 也不能用 <pad>：encode_proteins 以 ne(pad_token_id) 构造 attention mask，
            # 用 pad 会得到全零掩码，attention 对全掩码行求 softmax 同样得到 NaN。
            placeholder = torch.full((1, 1), 0, dtype=torch.long, device=self.device)
            protein_features = self.encode_proteins(placeholder)

        inputs_embeds = self.get_model().get_input_embeddings()(input_ids)

        if has_protein:
            protein_features = protein_features.to(inputs_embeds.dtype)
            features_mask = sequences != self.protein_encoder.config.pad_token_id
            sequence_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, sequence_features=protein_features, features_mask=features_mask
            )
            inputs_embeds = inputs_embeds.masked_scatter(sequence_mask, protein_features[features_mask])
        else:
            # 零系数并入：输入数值不变，只是把投影层的输出接进计算图，使它在本 rank 上
            # 也得到（零）梯度，从而让梯度归约在每个 rank 上对称发生。
            inputs_embeds = inputs_embeds + protein_features.mean() * 0.0

        # if position_ids is None:
        #     position_ids = (torch.cumsum(attention_mask, dim=1, dtype=torch.long) - 1).masked_fill(attention_mask == 0, 1)
        
        return None, position_ids, attention_mask, past_key_values, inputs_embeds, labels
    
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        protein_sequences: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels
            ) = self.get_model().prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                protein_sequences
            )

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            **kwargs
        )
