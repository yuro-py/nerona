"""
Nerona's text-only, manual PyTorch implementation of LiquidAI/LFM2.5-350M.

Architecture (LFM2 hybrid stack):
- Token embedding followed by a final ``embedding_norm`` and tied LM head.
- 16 decoder layers: 10 short-convolution blocks interspersed with 6 full
  grouped-query attention blocks. Every layer has ``operator_norm`` before the
  token mixer and ``ffn_norm`` before a SwiGLU feed-forward block.
- Short convolution mixer: ``in_proj`` produces B, C and x; the block computes
  B*x, applies a causal depthwise Conv1d (kernel 3) with a rolling conv state,
  multiplies by C and projects through ``out_proj``.
- Full attention: per-head RMSNorm on Q/K, full-head RoPE (theta 1e6), GQA and
  standard causal attention.
- Feed-forward width is adjusted from the raw block width 6656 to 4608 using
  LFM2's ``2/3`` + multiple-of-256 rule, matching the checkpoint shape.

Checkpoint keys are under ``model.*`` and are mapped strictly one-to-one. No
Transformers imports or runtime dependency are used.

Public API:
    model = Lfm2ForCausalLM.from_pretrained(snapshot_dir, device="cuda",
                                            dtype=torch.float16)
    logits, state = model.nerona_step(input_ids, state=None)

The LFM tokenizer post-processor inserts BOS (``<|startoftext|>``) itself, so
``format_prompt`` emits the ChatML text without a literal BOS token to avoid
producing a duplicate BOS after tokenization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from attention.interface import ContiguousKVCache, KVCache
from engine.cache.attention import cached_attention, dense_causal_attention
from engine.loader import load_safetensors, read_config, resolve_snapshot

MODEL_ID = "LiquidAI/LFM2.5-350M"
supports_thinking = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class Lfm2Config:
    """Minimal LFM2 configuration populated from config.json."""

    def __init__(self, values: dict[str, Any]):
        if not isinstance(values, dict):
            raise TypeError("LFM2 config values must be a dict")
        self.__dict__.update(values)

        required = (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "layer_types",
            "conv_L_cache",
            "norm_eps",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"LFM2 config missing required fields: {missing}")

        self.hidden_size = int(self.hidden_size)
        self.intermediate_size = int(self.intermediate_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.num_attention_heads = int(self.num_attention_heads)
        self.num_key_value_heads = int(self.num_key_value_heads)
        self.vocab_size = int(self.vocab_size)
        self.conv_L_cache = int(self.conv_L_cache)
        self.norm_eps = float(self.norm_eps)

        if self.hidden_size <= 0 or self.vocab_size <= 0:
            raise ValueError("Invalid LFM2 hidden or vocabulary size")
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be > 0")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Invalid LFM2 attention head counts")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.conv_L_cache < 1:
            raise ValueError("conv_L_cache must be >= 1")

        head_dim = getattr(self, "head_dim", None)
        if head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError(
                    "hidden_size must be divisible by num_attention_heads when head_dim is absent"
                )
            head_dim = self.hidden_size // self.num_attention_heads
        self.head_dim = int(head_dim)
        if self.head_dim <= 0:
            raise ValueError("Invalid LFM2 head_dim")

        self.layer_types = list(self.layer_types)
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length does not match num_hidden_layers")
        allowed_layer_types = {"conv", "full_attention"}
        bad_types = sorted(set(self.layer_types) - allowed_layer_types)
        if bad_types:
            raise ValueError(f"Unsupported LFM2 layer_types: {bad_types}")
        self.num_conv_layers = sum(
            1 for layer_type in self.layer_types if layer_type == "conv"
        )
        self.num_full_attention_layers = self.num_hidden_layers - self.num_conv_layers

        self.conv_bias = bool(getattr(self, "conv_bias", False))
        self.use_cache = bool(getattr(self, "use_cache", True))
        if not bool(getattr(self, "use_pos_enc", True)):
            raise ValueError(
                "LFM2 use_pos_enc=False is not supported by this checkpoint"
            )
        if not bool(getattr(self, "block_use_swiglu", True)):
            raise ValueError("LFM2 block_use_swiglu=False is not supported")

        raw_ff = int(getattr(self, "block_ff_dim", self.intermediate_size))
        self.block_auto_adjust_ff_dim = bool(
            getattr(self, "block_auto_adjust_ff_dim", True)
        )
        self.block_ffn_dim_multiplier = getattr(self, "block_ffn_dim_multiplier", 1.0)
        self.block_multiple_of = int(getattr(self, "block_multiple_of", 256))
        if raw_ff <= 0:
            raise ValueError("Invalid LFM2 intermediate size")
        if self.block_auto_adjust_ff_dim:
            intermediate_size = int(2 * raw_ff / 3)
            if self.block_ffn_dim_multiplier is not None:
                intermediate_size = int(
                    self.block_ffn_dim_multiplier * intermediate_size
                )
                if self.block_multiple_of <= 0:
                    raise ValueError("block_multiple_of must be > 0")
                intermediate_size = self.block_multiple_of * (
                    (intermediate_size + self.block_multiple_of - 1)
                    // self.block_multiple_of
                )
        else:
            intermediate_size = raw_ff
        if intermediate_size <= 0:
            raise ValueError("Adjusted LFM2 intermediate size must be > 0")
        self.effective_intermediate_size = intermediate_size

        self.tie_word_embeddings = bool(
            values.get(
                "tie_word_embeddings",
                values.get("tie_embedding", True),
            )
        )
        self.max_position_embeddings = int(
            getattr(self, "max_position_embeddings", 128_000)
        )

        rope_parameters = getattr(self, "rope_parameters", None)
        if rope_parameters is not None and not isinstance(rope_parameters, dict):
            raise ValueError("rope_parameters must be a dict")
        if isinstance(rope_parameters, dict):
            self.rope_type = rope_parameters.get("rope_type", "default")
            self.rope_theta = float(
                rope_parameters.get(
                    "rope_theta", getattr(self, "rope_theta", 1_000_000.0)
                )
            )
            partial = float(rope_parameters.get("partial_rotary_factor", 1.0))
        else:
            self.rope_type = getattr(self, "rope_type", "default")
            self.rope_theta = float(getattr(self, "rope_theta", 1_000_000.0))
            partial = 1.0
        if self.rope_type not in (None, "default"):
            raise ValueError(f"Unsupported LFM2 rope_type: {self.rope_type!r}")
        if partial != 1.0:
            raise ValueError(f"Unsupported LFM2 partial rotary factor: {partial!r}")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be > 0")

        self.eos_token_id = getattr(self, "eos_token_id", None)
        self.pad_token_id = getattr(self, "pad_token_id", None)
        self.bos_token_id = getattr(self, "bos_token_id", None)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> Lfm2Config:
        if not isinstance(raw, dict):
            raise TypeError("config.json must contain a JSON object")
        if raw.get("model_type") not in (None, "lfm2"):
            raise ValueError(f"Expected lfm2 config, got {raw.get('model_type')}")
        return cls(dict(raw))

    @classmethod
    def from_json(cls, config_path: str | Path) -> Lfm2Config:
        import json

        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_mapping(raw)


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------


class Lfm2RMSNorm(nn.Module):
    """T5-style RMSNorm used throughout LFM2 (weight is applied directly)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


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
    """Apply full-head RoPE to query/key shaped [batch, heads, seq, head_dim]."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (query * cos) + (_rotate_half(query) * sin)
    k_embed = (key * cos) + (_rotate_half(key) * sin)
    return q_embed, k_embed


def _rope_cos_sin(
    positions: torch.Tensor,
    config: Lfm2Config,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    dim = config.head_dim
    inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim)
    )
    freqs = positions.to(torch.float32).unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return expanded.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------


class Lfm2MLP(nn.Module):
    def __init__(self, config: Lfm2Config):
        super().__init__()
        intermediate_size = config.effective_intermediate_size
        self.w1 = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Lfm2ShortConv(nn.Module):
    """Double-gated short causal convolution mixer with a minimal conv state."""

    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.conv_kernel_size = config.conv_L_cache
        self.conv_state_len = self.conv_kernel_size - 1
        self.bias = config.conv_bias

        # padding=0 here because forward applies explicit left context/state
        # padding before calling F.conv1d.
        self.conv = nn.Conv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=config.hidden_size,
            bias=self.bias,
            padding=0,
        )
        self.in_proj = nn.Linear(
            config.hidden_size, 3 * config.hidden_size, bias=self.bias
        )
        self.out_proj = nn.Linear(
            config.hidden_size, config.hidden_size, bias=self.bias
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        state: Lfm2State | None,
        layer_idx: int,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        projected = self.in_proj(hidden_states).transpose(1, 2)
        b_gate, c_gate, x = projected.chunk(3, dim=1)
        gated = b_gate * x

        conv_state = None if state is None else state.conv_states[layer_idx]
        if conv_state is None:
            padded = F.pad(gated, (self.conv_state_len, 0))
        else:
            if conv_state.shape[-1] != self.conv_state_len:
                raise ValueError(
                    f"Conv state length mismatch in layer {layer_idx}: expected "
                    f"{self.conv_state_len}, got {conv_state.shape[-1]}"
                )
            padded = torch.cat(
                (conv_state.to(device=gated.device, dtype=gated.dtype), gated),
                dim=-1,
            )

        conv_weight = self.conv.weight
        conv_out = F.conv1d(
            padded.to(dtype=conv_weight.dtype),
            conv_weight,
            bias=self.conv.bias,
            groups=self.hidden_size,
        ).to(hidden_states.dtype)

        if state is not None:
            if self.conv_state_len > 0:
                state.conv_states[layer_idx] = (
                    padded[:, :, -self.conv_state_len :].detach().clone()
                )
            else:
                state.conv_states[layer_idx] = padded.new_empty(
                    (batch_size, self.hidden_size, 0)
                )

        y = c_gate * conv_out
        y = y.transpose(1, 2).contiguous()
        return self.out_proj(y)


class Lfm2Attention(nn.Module):
    """Grouped-query full attention with Q/K RMSNorm and full-head RoPE."""

    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.out_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.q_layernorm = Lfm2RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_layernorm = Lfm2RMSNorm(self.head_dim, eps=config.norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: Lfm2State | None,
        layer_idx: int,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_layernorm(
            self.q_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        key_states = self.k_layernorm(
            self.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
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
            )
        else:
            attn_output = dense_causal_attention(
                query_states,
                key_states,
                value_states,
                scaling=self.scaling,
            )
        attn_output = (
            attn_output.transpose(1, 2).contiguous().reshape(batch_size, seq_len, -1)
        )
        return self.out_proj(attn_output)


class Lfm2DecoderLayer(nn.Module):
    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.is_attention_layer = config.layer_types[layer_idx] == "full_attention"
        if self.is_attention_layer:
            self.self_attn = Lfm2Attention(config, layer_idx)
        else:
            self.conv = Lfm2ShortConv(config, layer_idx)
        self.feed_forward = Lfm2MLP(config)
        self.operator_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: Lfm2State | None,
        layer_idx: int,
    ) -> torch.Tensor:
        residual = hidden_states
        normed = self.operator_norm(hidden_states)
        if self.is_attention_layer:
            hidden_states = self.self_attn(normed, cos, sin, state, layer_idx)
        else:
            hidden_states = self.conv(normed, state, layer_idx)
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))
        return hidden_states


# ---------------------------------------------------------------------------
# State, text backbone, causal LM
# ---------------------------------------------------------------------------


@dataclass
class Lfm2State:
    """Mutable per-sequence inference state for all LFM2 layers.

    ``kv_cache`` stores full-attention K/V through an injectable KVCache backend.
    Short-convolution layers keep the minimal prior ``kernel_size - 1`` inputs.
    """

    kv_cache: KVCache
    conv_states: list[torch.Tensor | None]
    seq_len: int = 0
    batch_size: int = 0


class Lfm2Model(nn.Module):
    def __init__(self, config: Lfm2Config):
        super().__init__()
        self.config = config
        pad_token_id = getattr(config, "pad_token_id", None)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=pad_token_id
        )
        self.layers = nn.ModuleList(
            [
                Lfm2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.embedding_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        state: Lfm2State | None = None,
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
        if (
            input_ids.is_floating_point()
            or input_ids.is_complex()
            or input_ids.dtype == torch.bool
        ):
            raise TypeError("input_ids must have an integer dtype")

        device = self.embed_tokens.weight.device
        if input_ids.device != device:
            raise ValueError(
                f"input_ids device {input_ids.device} does not match model device {device}"
            )
        input_ids = input_ids.to(dtype=torch.long)
        batch_size, seq_len = input_ids.shape

        if state is not None:
            if not isinstance(state, Lfm2State):
                raise TypeError(f"state must be Lfm2State, got {type(state).__name__}")
            if state.batch_size == 0:
                state.batch_size = batch_size
            elif state.batch_size != batch_size:
                raise ValueError(
                    f"State batch size {state.batch_size} does not match input batch {batch_size}"
                )
            if (
                self.config.num_full_attention_layers
                and state.kv_cache.seq_len != state.seq_len
            ):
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
            hidden_states = decoder_layer(hidden_states, cos, sin, state, layer_idx)

        if state is not None:
            state.seq_len = past_len + seq_len

        hidden_states = self.embedding_norm(hidden_states)
        if last_only:
            return hidden_states[:, -1, :]
        return hidden_states


def _resolve_torch_dtype(dtype: torch.dtype | None, config: Lfm2Config) -> torch.dtype:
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
            raw = raw.removeprefix("torch.")
            if raw in dtype_names:
                return dtype_names[raw]
        raise ValueError(f"Unsupported config dtype: {raw!r}")
    if not isinstance(dtype, torch.dtype):
        raise TypeError(
            f"dtype must be a torch.dtype or None, got {type(dtype).__name__}"
        )
    if not dtype.is_floating_point:
        raise ValueError(f"LFM2.5 requires a floating-point dtype, got {dtype}")
    return dtype


def _map_checkpoint_key(key: str) -> str:
    """LFM2.5 checkpoint keys map directly to the manual model."""
    return key


class Lfm2ForCausalLM(nn.Module):
    """Text-only LFM2.5 causal language model."""

    supports_thinking = False

    def __init__(
        self,
        config: Lfm2Config,
        *,
        kv_cache_factory: Any = None,
    ):
        super().__init__()
        if not isinstance(config, Lfm2Config):
            raise TypeError("config must be an Lfm2Config")
        self.config = config
        self.vocab_size = config.vocab_size
        self.kv_cache_factory = kv_cache_factory or ContiguousKVCache
        if not callable(self.kv_cache_factory):
            raise TypeError("kv_cache_factory must be callable or None")
        self.model = Lfm2Model(config)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @staticmethod
    def format_prompt(prompt: str) -> str:
        """Format a single user turn using LFM2.5's ChatML template.

        The template's leading BOS token is supplied by the tokenizer's
        post-processor, so it is intentionally not included here.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be str")
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden_states, self.model.embed_tokens.weight)
        return self.lm_head(hidden_states)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.model(input_ids, state=None, last_only=False)
        return self._project(hidden_states)

    def _new_state(self) -> Lfm2State:
        return Lfm2State(
            kv_cache=self.kv_cache_factory(),
            conv_states=[None] * self.config.num_hidden_layers,
            seq_len=0,
            batch_size=0,
        )

    @torch.inference_mode()
    def nerona_step(
        self,
        input_ids: torch.Tensor,
        state: Lfm2State | None = None,
    ) -> tuple[torch.Tensor, Lfm2State]:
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
        if (
            input_ids.is_floating_point()
            or input_ids.is_complex()
            or input_ids.dtype == torch.bool
        ):
            raise TypeError("input_ids must have an integer dtype")

        if state is None:
            state = self._new_state()
        else:
            if not isinstance(state, Lfm2State):
                raise TypeError(f"state must be Lfm2State, got {type(state).__name__}")
            if input_ids.shape[1] > 1:
                input_ids = input_ids[:, -1:]

        hidden_states = self.model(input_ids, state=state, last_only=True)
        logits = self._project(hidden_states)
        return logits, state

    @torch.inference_mode()
    def nerona_extend(
        self,
        input_ids: torch.Tensor,
        state: Lfm2State,
    ) -> tuple[torch.Tensor, Lfm2State]:
        """Consume a multi-token suffix for an existing restored state."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if state is None:
            raise ValueError("nerona_extend requires an existing state")
        if not isinstance(state, Lfm2State):
            raise TypeError(f"state must be Lfm2State, got {type(state).__name__}")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        elif input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [batch, seq] or [seq], got {tuple(input_ids.shape)}"
            )
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")
        if (
            input_ids.is_floating_point()
            or input_ids.is_complex()
            or input_ids.dtype == torch.bool
        ):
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
        if config.num_conv_layers:
            spec["state"] = {
                "conv": {
                    "layers": config.num_conv_layers,
                    "channels": config.hidden_size,
                    "state_length": config.conv_L_cache - 1,
                }
            }
        else:
            spec["state"] = {"extra_bytes_per_sequence": 0}
        return spec

    @classmethod
    def from_pretrained(
        cls,
        snapshot_dir: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        *,
        kv_cache_factory: Any = None,
        max_memory_bytes: int | None = None,
    ) -> Lfm2ForCausalLM:
        snapshot = resolve_snapshot(snapshot_dir)
        raw_config = read_config(snapshot)
        config = Lfm2Config.from_mapping(raw_config)
        target_dtype = _resolve_torch_dtype(dtype, config)
        target_device = torch.device(device)

        with torch.device("meta"):
            model = cls(config, kv_cache_factory=kv_cache_factory)

        expected_keys = set(model.state_dict().keys())
        mapped_state: dict[str, torch.Tensor] = {}

        def on_tensor(key: str, tensor: torch.Tensor) -> None:
            mapped = _map_checkpoint_key(key)
            if mapped in mapped_state:
                raise ValueError(f"Duplicate mapped checkpoint key: {mapped}")
            mapped_state[mapped] = tensor

        load_safetensors(
            snapshot,
            device=target_device,
            dtype=target_dtype,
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
                parts.append(
                    f"unexpected {len(unexpected_keys)} key(s): {preview}{suffix}"
                )
            raise RuntimeError(
                "LFM2.5 checkpoint does not match the model: " + "; ".join(parts)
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
            "excluded_keys": 0,
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }
        return model


MODEL_CLASS = Lfm2ForCausalLM

__all__ = [
    "MODEL_CLASS",
    "MODEL_ID",
    "Lfm2Attention",
    "Lfm2Config",
    "Lfm2DecoderLayer",
    "Lfm2ForCausalLM",
    "Lfm2MLP",
    "Lfm2Model",
    "Lfm2RMSNorm",
    "Lfm2ShortConv",
    "Lfm2State",
    "supports_thinking",
]
