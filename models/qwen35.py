
"""
Nerona's text-only, manual PyTorch implementation of Qwen/Qwen3.5-0.8B.

Scope:
- Text path only. Vision tower, image/video inputs, MTP head and multimodal
  preprocessing are intentionally excluded.
- No Transformers imports or runtime dependency.
- Implements the checkpoint's hybrid 3:1 Gated DeltaNet / gated full-attention
  stack, SwiGLU MLP, zero-centered RMSNorm and tied token embedding output.
- Pure PyTorch reference recurrence/convolution/attention. This is for correctness
  and learning, not performance parity with fused FLA/FlashAttention kernels.

Checkpoint keys are kept under:
    model.language_model.*

Public API:
    model = Qwen35ForCausalLM.from_pretrained(snapshot_dir, device="cuda",
                                               dtype=torch.float16)
    logits, state = model.nerona_step(input_ids, state=None)

`nerona_step` accepts the complete current context from Nerona's generation
adapter. On the first call it processes the full prompt; when state is supplied
it consumes only the final token, preventing cached tokens from being replayed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention.interface import ContiguousKVCache, KVCache
from engine.cache.attention import cached_attention, dense_causal_attention
from engine.loader import load_safetensors, read_config, resolve_snapshot


MODEL_ID = "Qwen/Qwen3.5-0.8B"
supports_thinking = True


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class Qwen35TextConfig:
    """Minimal config object populated from config.json['text_config']."""

    def __init__(self, values: dict[str, Any]):
        if not isinstance(values, dict):
            raise TypeError("Qwen3.5 config values must be a dict")
        self.__dict__.update(values)

        required = (
            "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "vocab_size", "layer_types", "linear_num_key_heads",
            "linear_num_value_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_conv_kernel_dim",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Qwen3.5 text_config missing required fields: {missing}")

        self.layer_types = list(self.layer_types)
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length does not match num_hidden_layers")
        allowed_layer_types = {"linear_attention", "full_attention"}
        bad_types = sorted(set(self.layer_types) - allowed_layer_types)
        if bad_types:
            raise ValueError(f"Unsupported Qwen3.5 layer_types: {bad_types}")
        if self.hidden_size <= 0 or self.head_dim <= 0:
            raise ValueError("Invalid hidden/head dimensions")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Invalid attention head counts")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads <= 0:
            raise ValueError("Invalid linear attention head counts")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear value heads must be divisible by linear key heads")
        if self.linear_key_head_dim <= 0 or self.linear_value_head_dim <= 0:
            raise ValueError("Invalid linear attention head dimensions")
        if self.linear_conv_kernel_dim < 1:
            raise ValueError("linear_conv_kernel_dim must be >= 1")
        if self.vocab_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("Invalid vocabulary or intermediate size")

        self.rms_norm_eps = float(getattr(self, "rms_norm_eps", 1e-6))
        self.hidden_act = getattr(self, "hidden_act", "silu")
        if self.hidden_act != "silu":
            raise ValueError(f"Unsupported Qwen3.5 activation: {self.hidden_act!r}")
        self.attention_bias = bool(getattr(self, "attention_bias", False))
        self.attention_dropout = float(getattr(self, "attention_dropout", 0.0))
        self.tie_word_embeddings = bool(getattr(self, "tie_word_embeddings", True))
        self.eos_token_id = getattr(self, "eos_token_id", None)
        self.pad_token_id = getattr(self, "pad_token_id", None)
        self.max_position_embeddings = int(
            getattr(self, "max_position_embeddings", 262144)
        )

        rope_parameters = getattr(
            self,
            "rope_parameters",
            {"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
        )
        if not isinstance(rope_parameters, dict):
            raise ValueError("rope_parameters must be a dict")
        self.rope_parameters = dict(rope_parameters)
        self.rope_type = self.rope_parameters.get("rope_type", "default")
        if self.rope_type not in (None, "default"):
            raise ValueError(f"Unsupported Qwen3.5 rope_type: {self.rope_type!r}")
        self.rope_theta = float(self.rope_parameters.get("rope_theta", 10_000_000.0))
        self.partial_rotary_factor = float(
            self.rope_parameters.get("partial_rotary_factor", 1.0)
        )
        if not 0.0 < self.partial_rotary_factor <= 1.0:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        if rotary_dim <= 0 or rotary_dim % 2:
            raise ValueError(f"Invalid partial rotary dimension: {rotary_dim}")
        self.rotary_dim = rotary_dim

        self.num_linear_layers = sum(
            1 for layer_type in self.layer_types if layer_type == "linear_attention"
        )
        self.num_full_attention_layers = sum(
            1 for layer_type in self.layer_types if layer_type == "full_attention"
        )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "Qwen35TextConfig":
        if not isinstance(raw, dict):
            raise ValueError("config.json must contain a JSON object")
        text = raw.get("text_config", raw)
        if not isinstance(text, dict):
            raise ValueError("text_config must be a JSON object")
        values = dict(text)
        for key in ("tie_word_embeddings", "eos_token_id", "pad_token_id"):
            if key not in values and key in raw:
                values[key] = raw[key]
        if values.get("model_type") not in (None, "qwen3_5_text"):
            raise ValueError(f"Expected qwen3_5_text config, got {values.get('model_type')}")
        return cls(values)

    @classmethod
    def from_json(cls, config_path: str | Path) -> "Qwen35TextConfig":
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_mapping(raw)


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class Qwen35RMSNorm(nn.Module):
    """Qwen3.5 zero-centered RMSNorm: scale = 1 + weight."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Qwen35RMSNormGated(nn.Module):
    """Gated RMSNorm used at the output of GatedDeltaNet linear attention."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply partial RoPE to query/key shaped [batch, heads, seq, head_dim]."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]

    q_rot, q_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    k_rot, k_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return (
        torch.cat((q_embed, q_pass), dim=-1),
        torch.cat((k_embed, k_pass), dim=-1),
    )


def _rope_cos_sin(
    positions: torch.Tensor,
    config: Qwen35TextConfig,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute text-only partial RoPE cos/sin identical to the mRoPE text path."""
    dim = config.rotary_dim
    inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim)
    )
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    cos_half = freqs.cos()
    sin_half = freqs.sin()
    # For text-only inputs all four mRoPE grids carry identical positions, so
    # recomposition duplicates the half-frequency layout.
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return expanded.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential gated delta rule recurrence in float32.

    Args:
        query, key: [batch, seq, num_k_heads, k_head_dim]
        value:      [batch, seq, num_v_heads, v_head_dim]
        g:          [batch, seq, num_v_heads] log decay (<= 0)
        beta:       [batch, seq, num_v_heads]
        initial_state: optional [batch, num_v_heads, k_head_dim, v_head_dim]
    Returns:
        output [batch, seq, num_v_heads, v_head_dim] in input dtype and
        final recurrent state in float32.
    """
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]

    if num_k_heads != num_v_heads:
        if num_v_heads % num_k_heads:
            raise ValueError("num_v_heads must be divisible by num_k_heads")
        repeats = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query = _l2norm(query, dim=-1, eps=1e-6)
    key = _l2norm(key, dim=-1, eps=1e-6)
    query = query / (query.shape[-1] ** 0.5)

    if initial_state is None:
        state = torch.zeros(
            (batch_size, num_v_heads, k_head_dim, v_head_dim),
            dtype=torch.float32,
            device=value.device,
        )
    else:
        expected_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        if tuple(initial_state.shape) != expected_shape:
            raise ValueError(
                f"Recurrent state shape mismatch: expected {expected_shape}, "
                f"got {tuple(initial_state.shape)}"
            )
        state = initial_state.to(device=value.device, dtype=torch.float32)

    core_attn_out = torch.zeros_like(value)
    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        decay_t = decay[:, :, i].exp()[..., None, None]
        state = state * decay_t
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)

    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, state


class Qwen35MLP(nn.Module):
    def __init__(self, config: Qwen35TextConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Attention layers
# ---------------------------------------------------------------------------

class Qwen35GatedDeltaNet(nn.Module):
    """Gated DeltaNet linear-attention token mixer with conv and recurrence state."""

    def __init__(self, config: Qwen35TextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_state_len = self.conv_kernel_size - 1
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.layer_idx = layer_idx
        self.eps = config.rms_norm_eps

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen35RMSNormGated(self.head_v_dim, eps=self.eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        state: "Qwen35State | None",
        layer_idx: int,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(
            batch_size, seq_len, self.num_v_heads, self.head_v_dim
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        conv_state = None if state is None else state.conv_states[layer_idx]
        if conv_state is None:
            padded = F.pad(mixed_qkv, (self.conv_state_len, 0))
        else:
            if conv_state.shape[-1] != self.conv_state_len:
                raise ValueError(
                    f"Conv state length mismatch in layer {layer_idx}: expected "
                    f"{self.conv_state_len}, got {conv_state.shape[-1]}"
                )
            padded = torch.cat((conv_state, mixed_qkv), dim=-1)

        conv_weight = self.conv1d.weight
        conv_out = F.conv1d(
            padded.to(dtype=conv_weight.dtype),
            conv_weight,
            bias=self.conv1d.bias,
            groups=self.conv_dim,
        )
        conv_out = F.silu(conv_out).to(hidden_states.dtype)

        if state is not None:
            if self.conv_state_len > 0:
                state.conv_states[layer_idx] = (
                    padded[:, :, -self.conv_state_len :].detach().clone()
                )
            else:
                state.conv_states[layer_idx] = padded.new_empty(
                    (batch_size, self.conv_dim, 0)
                )

        mixed_qkv = conv_out.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        initial_state = None if state is None else state.recurrent_states[layer_idx]
        core_attn_out, new_recurrent_state = _recurrent_gated_delta_rule(
            query, key, value, g, beta, initial_state=initial_state
        )
        if state is not None:
            state.recurrent_states[layer_idx] = new_recurrent_state

        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(batch_size, seq_len, self.value_dim)
        return self.out_proj(core_attn_out)


class Qwen35Attention(nn.Module):
    """Gated grouped-query full attention with partial RoPE and KV cache."""

    def __init__(self, config: Qwen35TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: "Qwen35State | None",
        layer_idx: int,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states, key_states = _apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if state is not None:
            attn_output = cached_attention(
                state.kv_cache,
                layer_idx,
                query_states,
                key_states,
                value_states,
                scaling=self.scaling,
                dropout=self.attention_dropout,
                training=self.training,
            )
        else:
            attn_output = dense_causal_attention(
                query_states,
                key_states,
                value_states,
                scaling=self.scaling,
                dropout=self.attention_dropout,
                training=self.training,
            )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(
            batch_size, seq_len, -1
        )
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


class Qwen35DecoderLayer(nn.Module):
    def __init__(self, config: Qwen35TextConfig, layer_idx: int):
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen35GatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen35Attention(config, layer_idx)
        else:
            raise ValueError(f"Unsupported layer type: {self.block_type}")
        self.mlp = Qwen35MLP(config)
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen35RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: "Qwen35State | None",
        layer_idx: int,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, state, layer_idx)
        else:
            hidden_states = self.self_attn(
                hidden_states, cos, sin, state, layer_idx
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


# ---------------------------------------------------------------------------
# State, text backbone, causal LM
# ---------------------------------------------------------------------------

@dataclass
class Qwen35State:
    """Mutable per-sequence inference state for all Qwen3.5 layers.

    ``kv_cache`` stores full-attention K/V through an injectable KVCache backend.
    Linear-attention layers keep their convolution tails and float32 recurrent
    states per layer. Generation treats this object as opaque.
    """

    kv_cache: KVCache
    conv_states: list[torch.Tensor | None]
    recurrent_states: list[torch.Tensor | None]
    seq_len: int = 0
    batch_size: int = 0


class Qwen35TextModel(nn.Module):
    def __init__(self, config: Qwen35TextConfig):
        super().__init__()
        self.config = config
        pad_token_id = getattr(config, "pad_token_id", None)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=pad_token_id
        )
        self.layers = nn.ModuleList(
            [Qwen35DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        state: Qwen35State | None = None,
        *,
        last_only: bool = False,
    ) -> torch.Tensor:
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [batch, seq], got {tuple(input_ids.shape)}"
            )
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")
        if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
            raise TypeError("input_ids must have an integer dtype")

        device = self.embed_tokens.weight.device
        if input_ids.device != device:
            raise ValueError(
                f"input_ids device {input_ids.device} does not match model device {device}"
            )
        input_ids = input_ids.to(dtype=torch.long)
        batch_size, seq_len = input_ids.shape

        if state is not None:
            if not isinstance(state, Qwen35State):
                raise TypeError(f"state must be Qwen35State, got {type(state).__name__}")
            if state.batch_size == 0:
                state.batch_size = batch_size
            elif state.batch_size != batch_size:
                raise ValueError(
                    f"State batch size {state.batch_size} does not match input batch {batch_size}"
                )
            if self.config.num_full_attention_layers and state.kv_cache.seq_len != state.seq_len:
                raise ValueError(
                    f"KV cache length {state.kv_cache.seq_len} does not match "
                    f"state.seq_len {state.seq_len}"
                )
            past_len = state.seq_len
        else:
            past_len = 0

        hidden_states = self.embed_tokens(input_ids)
        positions = torch.arange(
            past_len, past_len + seq_len, dtype=torch.long, device=device
        ).unsqueeze(0)
        cos, sin = _rope_cos_sin(positions, self.config, hidden_states.dtype)

        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states, cos, sin, state, layer_idx
            )

        if state is not None:
            state.seq_len = past_len + seq_len

        hidden_states = self.norm(hidden_states)
        if last_only:
            return hidden_states[:, -1, :]
        return hidden_states


def _resolve_torch_dtype(dtype: torch.dtype | None, config: Qwen35TextConfig) -> torch.dtype:
    dtype_names = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype is None:
        raw = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        if raw is None:
            return torch.float32
        if isinstance(raw, torch.dtype):
            if not raw.is_floating_point:
                raise ValueError("Config dtype must be floating point")
            return raw
        if isinstance(raw, str):
            if raw.startswith("torch."):
                raw = raw[len("torch.") :]
            if raw in dtype_names:
                return dtype_names[raw]
        raise ValueError(f"Unsupported config dtype: {raw!r}")
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype or None, got {type(dtype).__name__}")
    if not dtype.is_floating_point:
        raise ValueError(f"Qwen3.5 requires a floating-point dtype, got {dtype}")
    return dtype


def _map_checkpoint_key(key: str) -> str | None:
    """Map a multimodal Qwen3.5 checkpoint key to this text-only CausalLM."""
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    if key.startswith("model.visual.") or key.startswith("mtp."):
        return None
    if key.startswith("lm_head."):
        return key
    raise ValueError(f"Unexpected Qwen3.5 checkpoint key: {key}")


class Qwen35ForCausalLM(nn.Module):
    """Text-only Qwen3.5 causal language model."""

    supports_thinking = True

    def __init__(
        self,
        config: Qwen35TextConfig,
        *,
        kv_cache_factory: Callable[[], KVCache] | None = None,
    ):
        super().__init__()
        if not isinstance(config, Qwen35TextConfig):
            raise TypeError("config must be a Qwen35TextConfig")
        self.config = config
        self.vocab_size = config.vocab_size
        self.kv_cache_factory = kv_cache_factory or ContiguousKVCache
        if not callable(self.kv_cache_factory):
            raise TypeError("kv_cache_factory must be callable or None")
        self.model = Qwen35TextModel(config)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @staticmethod
    def format_prompt(prompt: str, enable_thinking: bool = False) -> str:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be str")
        if not isinstance(enable_thinking, bool):
            raise TypeError("enable_thinking must be bool")
        content = prompt.strip()
        think_open = "\u003cthink\u003e"
        think_close = "\u003c/think\u003e"
        if enable_thinking:
            assistant_prefix = f"<|im_start|>assistant\n{think_open}\n"
        else:
            assistant_prefix = (
                f"<|im_start|>assistant\n{think_open}\n\n{think_close}\n\n"
            )
        return f"<|im_start|>user\n{content}<|im_end|>\n{assistant_prefix}"

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden_states, self.model.embed_tokens.weight)
        return self.lm_head(hidden_states)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.model(input_ids, state=None, last_only=False)
        return self._project(hidden_states)

    def _new_state(self) -> Qwen35State:
        num_layers = self.config.num_hidden_layers
        return Qwen35State(
            kv_cache=self.kv_cache_factory(),
            conv_states=[None] * num_layers,
            recurrent_states=[None] * num_layers,
            seq_len=0,
            batch_size=0,
        )

    @torch.inference_mode()
    def nerona_step(
        self,
        input_ids: torch.Tensor,
        state: Qwen35State | None = None,
    ) -> tuple[torch.Tensor, Qwen35State]:
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        elif input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [batch, seq] or [seq], got {tuple(input_ids.shape)}"
            )
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")
        if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
            raise TypeError("input_ids must have an integer dtype")

        if state is None:
            state = self._new_state()
        else:
            if not isinstance(state, Qwen35State):
                raise TypeError(f"state must be Qwen35State, got {type(state).__name__}")
            # Contract: when state is active, consume only the newly appended token.
            if input_ids.shape[1] > 1:
                input_ids = input_ids[:, -1:]

        hidden_states = self.model(input_ids, state=state, last_only=True)
        logits = self._project(hidden_states)
        return logits, state

    @torch.inference_mode()
    def nerona_extend(
        self,
        input_ids: torch.Tensor,
        state: Qwen35State,
    ) -> tuple[torch.Tensor, Qwen35State]:
        """Consume a multi-token suffix for an existing restored state."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if state is None:
            raise ValueError("nerona_extend requires an existing state")
        if not isinstance(state, Qwen35State):
            raise TypeError(f"state must be Qwen35State, got {type(state).__name__}")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        elif input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [batch, seq] or [seq], got {tuple(input_ids.shape)}"
            )
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")
        if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
            raise TypeError("input_ids must have an integer dtype")
        hidden_states = self.model(input_ids, state=state, last_only=True)
        logits = self._project(hidden_states)
        return logits, state

    def nerona_memory_spec(self) -> dict[str, Any]:
        config = self.config
        spec: dict[str, Any] = {
            "kv": {
                "layers": config.num_full_attention_layers,
                "num_kv_heads": config.num_key_value_heads,
                "head_dim": config.head_dim,
            }
        }
        if config.num_linear_layers:
            conv_dim = (
                config.linear_num_key_heads * config.linear_key_head_dim * 2
                + config.linear_num_value_heads * config.linear_value_head_dim
            )
            spec["state"] = {
                "recurrent": {
                    "layers": config.num_linear_layers,
                    "num_heads": config.linear_num_value_heads,
                    "key_head_dim": config.linear_key_head_dim,
                    "value_head_dim": config.linear_value_head_dim,
                    "bytes_per_element": 4,
                },
                "conv": {
                    "layers": config.num_linear_layers,
                    "channels": conv_dim,
                    "state_length": config.linear_conv_kernel_dim - 1,
                },
            }
        return spec

    @classmethod
    def from_pretrained(
        cls,
        snapshot_dir: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        *,
        kv_cache_factory: Callable[[], KVCache] | None = None,
        max_memory_bytes: int | None = None,
    ) -> "Qwen35ForCausalLM":
        snapshot = resolve_snapshot(snapshot_dir)
        raw_config = read_config(snapshot)
        config = Qwen35TextConfig.from_mapping(raw_config)
        target_dtype = _resolve_torch_dtype(dtype, config)
        target_device = torch.device(device)

        with torch.device("meta"):
            model = cls(config, kv_cache_factory=kv_cache_factory)

        expected_keys = set(model.state_dict().keys())
        excluded_counts = {"visual": 0, "mtp": 0}

        def key_filter(key: str) -> bool:
            if key.startswith("model.language_model.") or key.startswith("lm_head."):
                return True
            if key.startswith("model.visual."):
                excluded_counts["visual"] += 1
                return False
            if key.startswith("mtp."):
                excluded_counts["mtp"] += 1
                return False
            # Unknown keys are loaded so mapping can report them explicitly.
            return True

        def preserve_dtype(key: str, tensor: torch.Tensor) -> bool:
            return (
                tensor.dtype == torch.float32
                and key.startswith("model.language_model.layers.")
                and (
                    key.endswith(".linear_attn.A_log")
                    or key.endswith(".linear_attn.norm.weight")
                )
            )

        mapped_state: dict[str, torch.Tensor] = {}

        def on_tensor(key: str, tensor: torch.Tensor) -> None:
            mapped = _map_checkpoint_key(key)
            if mapped is None:
                return
            if mapped in mapped_state:
                raise ValueError(f"Duplicate mapped checkpoint key: {mapped}")
            mapped_state[mapped] = tensor

        load_safetensors(
            snapshot,
            device=target_device,
            dtype=target_dtype,
            preserve_dtype=preserve_dtype,
            key_filter=key_filter,
            max_memory_bytes=max_memory_bytes,
            on_tensor=on_tensor,
        )

        loaded_keys = set(mapped_state.keys())
        missing_keys = sorted(expected_keys - loaded_keys)
        unexpected_keys = sorted(loaded_keys - expected_keys)
        if missing_keys or unexpected_keys:
            parts = []
            if missing_keys:
                preview = missing_keys[:8]
                suffix = " ..." if len(missing_keys) > 8 else ""
                parts.append(f"missing {len(missing_keys)} key(s): {preview}{suffix}")
            if unexpected_keys:
                preview = unexpected_keys[:8]
                suffix = " ..." if len(unexpected_keys) > 8 else ""
                parts.append(f"unexpected {len(unexpected_keys)} key(s): {preview}{suffix}")
            raise RuntimeError(
                "Qwen3.5 checkpoint does not match the text-only model: " + "; ".join(parts)
            )

        model.load_state_dict(mapped_state, strict=True, assign=True)

        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        model.checkpoint_report = {
            "snapshot": str(snapshot),
            "device": str(target_device),
            "dtype": str(target_dtype),
            "expected_keys": len(expected_keys),
            "loaded_keys": len(loaded_keys),
            "excluded_visual_keys": excluded_counts["visual"],
            "excluded_mtp_keys": excluded_counts["mtp"],
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }
        return model


MODEL_CLASS = Qwen35ForCausalLM

__all__ = [
    "MODEL_ID",
    "MODEL_CLASS",
    "supports_thinking",
    "Qwen35TextConfig",
    "Qwen35RMSNorm",
    "Qwen35RMSNormGated",
    "Qwen35MLP",
    "Qwen35GatedDeltaNet",
    "Qwen35Attention",
    "Qwen35DecoderLayer",
    "Qwen35State",
    "Qwen35TextModel",
    "Qwen35ForCausalLM",
]
