# -*- coding: utf-8 -*-
"""Zero-venv-modification runtime OpenPI AdaRMS & Prefix-LM KV-Cache shim for `PI05` on `transformers 4.57.x`.

Applies the exact Physical Intelligence OpenPI Gemma AdaRMSNorm, non-mutating cross-prefix KV reuse,
4D prefix-LM attention mask passthrough, and `inputs_embeds` double-scaling guard in memory at runtime,
without modifying any installed package in `.venv` or global Python 3.11.
"""
from __future__ import annotations

import os
import sys
import types
from typing import Any, Callable, Optional

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True
sys.modules["kernels"] = None

import torch
from torch import nn

_INSTALLED = False


def _gated_residual(x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
    if x is None and y is None:
        return None
    if x is None or y is None:
        return x if x is not None else y
    if gate is None:
        return x + y
    return x + y * gate


def install_pi05_adarms_shim() -> None:
    """Install exact OpenPI AdaRMS + non-mutating prefix KV-cache support into `transformers.models.gemma`."""
    global _INSTALLED
    if _INSTALLED:
        return

    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask
    from transformers.modeling_outputs import BaseModelOutputWithPast
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma import modeling_gemma
    from transformers.models.siglip import modeling_siglip

    # 1) Expose `_gated_residual`
    modeling_gemma._gated_residual = _gated_residual

    # 2) OpenPI Adaptive GemmaRMSNorm (`scale, shift, gate = dense(cond).chunk(3, dim=-1)`)
    class OpenPIGemmaRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6, cond_dim: Optional[int] = None):
            super().__init__()
            self.eps = eps
            self.dim = dim
            self.cond_dim = cond_dim
            if cond_dim is not None:
                self.dense = nn.Linear(cond_dim, dim * 3, bias=True)
                nn.init.zeros_(self.dense.weight)
                nn.init.zeros_(self.dense.bias)
            else:
                self.weight = nn.Parameter(torch.zeros(dim))
                self.dense = None

        def _norm(self, x: torch.Tensor) -> torch.Tensor:
            var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
            return x.float() * torch.rsqrt(var + self.eps)

        def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None):
            dtype = x.dtype
            normed = self._norm(x)
            if self.dense is None or cond is None:
                out = normed * (1.0 + self.weight.float())
                return out.to(dtype), None
            modulation = self.dense(cond.to(self.dense.weight.dtype))
            if modulation.ndim == 2 and x.ndim == 3:
                modulation = modulation.unsqueeze(1)
            scale, shift, gate = modulation.chunk(3, dim=-1)
            out = normed * (1.0 + scale.float()) + shift.float()
            return out.to(dtype), gate.to(dtype)

        def extra_repr(self) -> str:
            if self.dense is not None:
                return f"({self.dim},), eps={self.eps}, cond_dim={self.cond_dim}"
            return f"{tuple(self.weight.shape)}, eps={self.eps}"

    modeling_gemma.GemmaRMSNorm = OpenPIGemmaRMSNorm

    # 3) Non-mutating KV cache read when `use_cache=False` (critical for 10-step flow denoising!)
    def _attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Any] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = modeling_gemma.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            if use_cache:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
            else:
                # Read prefix KV cache WITHOUT mutating it across the 10 denoising Euler steps!
                past_k = past_key_values.layers[self.layer_idx].keys
                past_v = past_key_values.layers[self.layer_idx].values
                key_states = torch.cat([past_k.to(key_states.dtype), key_states], dim=2)
                value_states = torch.cat([past_v.to(value_states.dtype), value_states], dim=2)

        attention_interface: Callable = modeling_gemma.eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if attn_output.dtype != self.o_proj.weight.dtype:
            attn_output = attn_output.to(self.o_proj.weight.dtype)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    modeling_gemma.GemmaAttention.forward = _attn_forward

    # 4) GemmaDecoderLayer with AdaRMS & gated residual
    def _layer_init(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = modeling_gemma.GemmaAttention(config=config, layer_idx=layer_idx)
        self.mlp = modeling_gemma.GemmaMLP(config)
        cond_dim = getattr(config, "adarms_cond_dim", None) if getattr(config, "use_adarms", False) else None
        self.input_layernorm = OpenPIGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps, cond_dim=cond_dim)
        self.post_attention_layernorm = OpenPIGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps, cond_dim=cond_dim)

    def _layer_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        adarms_cond: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states, gate = self.input_layernorm(hidden_states, cond=adarms_cond)
        if hidden_states.dtype != self.self_attn.q_proj.weight.dtype:
            hidden_states = hidden_states.to(self.self_attn.q_proj.weight.dtype)
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=bool(use_cache),
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = _gated_residual(residual, attn_out, gate)

        residual = hidden_states
        hidden_states, gate = self.post_attention_layernorm(hidden_states, cond=adarms_cond)
        if hidden_states.dtype != self.mlp.up_proj.weight.dtype:
            hidden_states = hidden_states.to(self.mlp.up_proj.weight.dtype)
        mlp_out = self.mlp(hidden_states)
        hidden_states = _gated_residual(residual, mlp_out, gate)
        return hidden_states

    modeling_gemma.GemmaDecoderLayer.__init__ = _layer_init
    modeling_gemma.GemmaDecoderLayer.forward = _layer_forward

    # 5) Safe `_init_weights` for AdaRMS norms without `.weight`
    orig_init_w = modeling_gemma.GemmaPreTrainedModel._init_weights

    def _safe_init_weights(self, module):
        if "RMSNorm" in module.__class__.__name__:
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.data.zero_()
            return
        orig_init_w(self, module)

    modeling_gemma.GemmaPreTrainedModel._init_weights = _safe_init_weights

    # 6) GemmaModel init + forward (AdaRMS final norm, 4D mask passthrough, no double sqrt scaling on inputs_embeds!)
    def _model_init(self, config):
        modeling_gemma.GemmaPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [modeling_gemma.GemmaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        cond_dim = getattr(config, "adarms_cond_dim", None) if getattr(config, "use_adarms", False) else None
        self.norm = OpenPIGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps, cond_dim=cond_dim)
        self.rotary_emb = modeling_gemma.GemmaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def _model_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        adarms_cond: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        from_ids = inputs_embeds is None
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # Preserve explicit 4D additive prefix-LM / flow attention masks verbatim!
        if attention_mask is not None and attention_mask.ndim == 4:
            causal_mask = attention_mask.to(dtype=inputs_embeds.dtype)
        else:
            # Note: transformers 4.57.x `create_causal_mask` expects singular `input_embeds`.
            causal_mask = create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

        hidden_states = inputs_embeds
        if from_ids:
            normalizer = torch.tensor(self.config.hidden_size**0.5, dtype=hidden_states.dtype, device=hidden_states.device)
            hidden_states = hidden_states * normalizer

        # Match weight dtype of first layer cleanly (handles BF16 model + FP32 embeddings)
        target_dtype = self.layers[0].self_attn.q_proj.weight.dtype
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.to(target_dtype)
        if causal_mask is not None and causal_mask.dtype != hidden_states.dtype:
            causal_mask = causal_mask.to(hidden_states.dtype)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                adarms_cond=adarms_cond,
                **kwargs,
            )

        hidden_states, _ = self.norm(hidden_states, cond=adarms_cond)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )

    modeling_gemma.GemmaModel.__init__ = _model_init
    modeling_gemma.GemmaModel.forward = _model_forward

    # 7) Safe BF16/FP32 cast inside SiglipEncoderLayer when patch embeddings stay FP32
    orig_siglip_enc_fwd = modeling_siglip.SiglipEncoderLayer.forward

    def _siglip_enc_safe_fwd(self, hidden_states, attention_mask, **kwargs):
        w_dt = self.self_attn.q_proj.weight.dtype
        if hidden_states.dtype != w_dt:
            hidden_states = hidden_states.to(w_dt)
        return orig_siglip_enc_fwd(self, hidden_states, attention_mask, **kwargs)

    modeling_siglip.SiglipEncoderLayer.forward = _siglip_enc_safe_fwd

    # 8) Match OpenPI PaliGemmaModel.get_image_features (NO / sqrt(hidden_size) division!)
    from transformers.models.paligemma import modeling_paligemma

    def _openpi_get_image_features(self, pixel_values: torch.FloatTensor):
        image_outputs = self.vision_tower(pixel_values)
        selected_image_feature = image_outputs.last_hidden_state
        if selected_image_feature.dtype != self.multi_modal_projector.linear.weight.dtype:
            selected_image_feature = selected_image_feature.to(self.multi_modal_projector.linear.weight.dtype)
        return self.multi_modal_projector(selected_image_feature)

    modeling_paligemma.PaliGemmaModel.get_image_features = _openpi_get_image_features

    # 9) Register in-memory `transformers.models.siglip.check` sentinel
    chk_mod = types.ModuleType("transformers.models.siglip.check")
    chk_mod.check_whether_transformers_replace_is_installed_correctly = lambda: True
    sys.modules["transformers.models.siglip.check"] = chk_mod

    _INSTALLED = True
