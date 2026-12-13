import torch
import torch.nn as nn

from typing import List, Tuple, Optional, Union

import transformers
from transformers import Qwen3Config, Qwen3Model, Qwen3ForCausalLM
from transformers.generation.utils import GenerateOutput

from plm.model.meta_model import MetaLM


class PLMConfig(Qwen3Config):

    model_type = "plm_qwen3"
    sub_configs = {"protein_encoder_config": transformers.AutoConfig}

    def __init__(
        self,
        protein_encoder_config=None,
        mm_projector_type='mlp2x_gelu',
        sequence_token='<sequence>',
        sequence_token_id = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mm_projector_type = mm_projector_type
        self.sequence_token = sequence_token
        self.sequence_token_id = sequence_token_id

        if protein_encoder_config is None:
            # 默认 ESM-2 t30（150M）：hidden 640 / 30 层。仅作 fallback，
            # build_base.py 会从 ESM 路径读真实 config 覆盖。
            protein_encoder_config = {
                "hidden_act": "gelu",
                "hidden_size": 640,
                "initializer_range": 0.02,
                "intermediate_size": 2560,
                "layer_norm_eps": 1e-05,
                "mask_token_id": 32,
                "max_position_embeddings": 1026,
                "model_type": "esm",
                "num_attention_heads": 20,
                "num_hidden_layers": 30,
                "pad_token_id": 1,
                "position_embedding_type": "rotary",
                "vocab_size": 33
            }

        if isinstance(protein_encoder_config, dict):
            protein_encoder_config["model_type"] = protein_encoder_config.get("model_type", "esm")
            protein_encoder_config = transformers.CONFIG_MAPPING[protein_encoder_config["model_type"]](**protein_encoder_config)
        
        self.protein_encoder_config = protein_encoder_config


class ModelWithQwen3(MetaLM, Qwen3Model):
    
    config_class = PLMConfig

    def __init__(self, config: PLMConfig):
        super(ModelWithQwen3, self).__init__(config)
    
    def get_model(self):
        return self


class CausalLMWithQwen3(Qwen3ForCausalLM):

    config_class = PLMConfig

    def __init__(self, config):
        super(CausalLMWithQwen3, self).__init__(config)
        self.model = ModelWithQwen3(config)
        # self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.post_init()

    def get_model(self):
        return self.model

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        protein_sequences: Union[List[str], None] = None,  # new
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")
        if protein_sequences is not None and len(protein_sequences) > 0:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.get_model().prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                protein_sequences
            )
        else:
            inputs_embeds = self.get_model().get_input_embeddings()(inputs)
        # f = super().generate
        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )
