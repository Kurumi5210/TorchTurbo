"""Flash-Next multi-token prediction from the backbone's hyper-connection streams."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import nn
from transformers.masking_utils import bidirectional_mask_function, create_causal_mask

from ...utils.flash_attn_utils import cu_seqlens_to_segment_ids
from ..modules.moe.moe_layer import BaseMoELayer, MoERuntimeInputs
from .configuration_qwen4_exp import Qwen4ExpTextConfig
from .modeling_qwen4_exp import (
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
)


class Qwen4ExpMultiTokenPredictor(Qwen4ExpPreTrainedModel):
    """Predict one extra token using a shared QSA/MoE layer and the actual VLM embeddings."""

    config_class = Qwen4ExpTextConfig

    def __init__(self, config: Qwen4ExpTextConfig) -> None:
        mtp = config.mtp or {}
        if config.mtp_num_hidden_layers != 1 or mtp.get("num_hidden_layers", 1) != 1:
            raise ValueError("Flash-Next MTP requires one prediction layer.")
        layer_types = mtp.get("layer_types")
        if layer_types is not None and list(layer_types) != ["full_attention"]:
            raise ValueError("Flash-Next MTP requires a full_attention prediction layer.")
        if config.mtp_use_dedicated_embeddings or mtp.get("mtp_use_dedicated_embeddings"):
            raise ValueError("Flash-Next MTP requires shared token embeddings.")
        if mtp.get("mtp_use_hidden_state_from_layer") not in (None, -1, config.num_hidden_layers - 1):
            raise ValueError("Flash-Next MTP requires the final backbone layer's unmixed HC states.")

        config = deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.ple_layer_ids = []
        if mtp.get("rope_theta") is not None:
            config.rope_parameters["rope_theta"] = mtp["rope_theta"]
        super().__init__(config)
        hidden_size = config.hidden_size
        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(hidden_size * config.hc_count, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size, bias=False)
        self.layers = nn.ModuleList([Qwen4ExpTextDecoderLayer(config, 0)])
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config)
        self.sp_size = 1
        self.sp_rank = 0
        self.post_init()

    def set_sequence_parallel(self, sp_size: int, sp_rank: int) -> None:
        """Use the same contiguous sequence partition as the backbone."""
        self.sp_size = sp_size
        self.sp_rank = sp_rank

    def fuse_inputs(self, hidden_states: torch.Tensor, next_embeddings: torch.Tensor) -> torch.Tensor:
        """Normalize the full HC width, then apply one projection shared by all streams."""
        token = self.fc_embedding(self.pre_fc_norm_embedding(next_embeddings))
        hidden = self.pre_fc_norm_hidden(hidden_states)
        streams = hidden.unflatten(-1, (self.config.hc_count, self.config.hidden_size))
        return (self.fc_hidden(streams) + token.unsqueeze(-2)).flatten(-2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
        *,
        mtp_detach_heads: bool = False,
        **kwargs: Any,
    ) -> list[torch.Tensor]:
        """Return the local prediction stream for targets two tokens ahead."""
        if mtp_detach_heads:
            hidden_states = hidden_states.detach()
            inputs_embeds = inputs_embeds.detach()

        batch_size, length = inputs_embeds.shape[:2]
        local_length = hidden_states.size(1)
        if length != local_length * self.sp_size:
            raise ValueError("MTP needs global VLM embeddings and SP-local HC states.")
        start = self.sp_rank * local_length
        stop = start + local_length
        indices = torch.arange(start, stop, device=inputs_embeds.device)
        next_indices = (indices + 1).clamp(max=length - 1)
        valid = (indices + 1 < length).expand(batch_size, -1)
        boundaries = kwargs.get("cu_seq_lens_q")
        if boundaries is not None:
            segments = cu_seqlens_to_segment_ids(boundaries, length).to(inputs_embeds.device)
            local_segments = segments[:, start:stop]
            valid = valid & (local_segments != 0) & (local_segments == segments.index_select(1, next_indices))
        elif self.sp_size != 1:
            raise ValueError("Sequence-parallel MTP requires packed sequence boundaries.")
        if attention_mask is not None and attention_mask.ndim == 2:
            tokens = attention_mask.bool()
            valid = valid & tokens[:, start:stop] & tokens.index_select(1, next_indices)

        next_embeddings = inputs_embeds.index_select(1, next_indices).masked_fill(~valid.unsqueeze(-1), 0)
        runtime_inputs = MoERuntimeInputs(padding_mask=~valid)
        for module in self.layers.modules():
            if isinstance(module, BaseMoELayer):
                module.set_runtime_inputs(runtime_inputs)
        hidden_states = self.fuse_inputs(hidden_states, next_embeddings)

        if position_ids is None:
            position_ids = torch.arange(length, device=inputs_embeds.device).expand(batch_size, -1)
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0)
        # Three-axis inputs contain only mRoPE coordinates. Temporal coordinates
        # may repeat within an image and must not split its causal attention mask.
        text_positions = None if position_ids.size(0) == 3 else position_ids[0]
        rope_positions = position_ids[1:] if position_ids.size(0) == 4 else position_ids.expand(3, -1, -1)
        # Flash-Next draft prefill shifts the token embeddings while retaining
        # each target row's position, including its three multimodal coordinates.
        position_embeddings = self.rotary_emb(hidden_states, rope_positions[..., start:stop])
        if boundaries is None:
            attention_mask = create_causal_mask(
                config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                past_key_values=None, position_ids=text_positions,
                and_mask_function=bidirectional_mask_function,
            )
        hidden_states = self.layers[0](
            hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, past_key_values=None, **kwargs,
        )
        return [self.hyper_connection_mixer(hidden_states)]
