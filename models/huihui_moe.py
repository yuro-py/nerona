"""
Nerona's text-only, manual PyTorch implementation of
huihui-ai/Huihui-MoE-0.8B-2E (Qwen3MoE architecture).

Architecture:
- 28 decoder layers, hidden size 1024, 16 attention heads / 8 KV heads at
  explicit head dimension 128 (Qwen3 QK RMSNorm included).
- Full RoPE (theta 1e6), grouped-query causal attention, no sliding window.
- Every layer uses a sparse MoE MLP with 2 experts and top-1 routing:
  float32 softmax router, top-k selection, optional normalization of the
  selected probabilities, and SwiGLU experts with intermediate width 3072.
- Tied input/output embeddings, final RMSNorm, and no attention/MLP biases.

Checkpoint keys are under ``model.*`` and map strictly one-to-one to the
separate per-expert tensors in the checkpoint. No Transformers imports or
runtime dependency are used.

Public API:
    model = Qwen3MoeForCausalLM.from_pretrained(snapshot_dir, device="cuda",
                                                dtype=torch.float16)
    logits, state = model.nerona_step(input_ids, state=None)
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

MODEL_ID = "huihui-ai/Huihui-MoE-0.8B-2E"
supports_thinking = True


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class Qwen3MoeConfig:
    """Minimal Qwen3MoE configuration populated from config.json."""

    def __init__(self, values: dict[str, Any]):
        if not isinstance(values, dict):
            raise TypeError("Qwen3MoE config values must be a dict")
        self.__dict__.update(values)

        required = (
            "hidden_size",
            "intermediate_size",
            "moe_intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "num_experts",
            "num_experts_per_tok",
            "decoder_sparse_step",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Qwen3MoE config missing required fields: {missing}")

        self.hidden_size = int(self.hidden_size)
        self.intermediate_size = int(self.intermediate_size)
        self.moe_intermediate_size = int(self.moe_intermediate_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.num_attention_heads = int(self.num_attention_heads)
        self.num_key_value_heads = int(self.num_key_value_heads)
        self.vocab_size = int(self.vocab_size)
        self.num_experts = int(self.num_experts)
        self.num_experts_per_tok = int(self.num_experts_per_tok)
        self.decoder_sparse_step = int(self.decoder_sparse_step)

        if self.hidden_size <= 0 or self.vocab_size <= 0:
            raise ValueError("Invalid Qwen3MoE hidden or vocabulary size")
        if self.intermediate_size <= 0 or self.moe_intermediate_size <= 0:
            raise ValueError("Invalid Qwen3MoE intermediate size")
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be > 0")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Invalid Qwen3MoE attention head counts")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

        head_dim = getattr(self, "head_dim", None)
        if head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError(
                    "hidden_size must be divisible by num_attention_heads when head_dim is absent"
                )
            head_dim = self.hidden_size // self.num_attention_heads
        self.head_dim = int(head_dim)
        if self.head_dim <= 0:
            raise ValueError("Invalid Qwen3MoE head_dim")

        if self.num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if self.num_experts_per_tok < 1 or self.num_experts_per_tok > self.num_experts:
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        if self.decoder_sparse_step < 1:
            raise ValueError("decoder_sparse_step must be >= 1")

        self.norm_topk_prob = bool(getattr(self, "norm_topk_prob", False))
        self.rms_norm_eps = float(getattr(self, "rms_norm_eps", 1e-6))
        self.hidden_act = getattr(self, "hidden_act", "silu")
        if self.hidden_act != "silu":
            raise ValueError(f"Unsupported Qwen3MoE activation: {self.hidden_act!r}")
        self.attention_bias = bool(getattr(self, "attention_bias", False))
        self.attention_dropout = float(getattr(self, "attention_dropout", 0.0))
        self.tie_word_embeddings = bool(getattr(self, "tie_word_embeddings", False))
        self.max_position_embeddings = int(
            getattr(self, "max_position_embeddings", 32768)
        )

        self.mlp_only_layers = list(getattr(self, "mlp_only_layers", []) or [])
        for layer_idx in self.mlp_only_layers:
            if (
                not isinstance(layer_idx, int)
                or not 0 <= layer_idx < self.num_hidden_layers
            ):
                raise ValueError(f"Invalid mlp_only_layers entry: {layer_idx!r}")

        use_sliding_window = bool(getattr(self, "use_sliding_window", False))
        sliding_window = getattr(self, "sliding_window", None)
        effective_sliding_window = sliding_window if use_sliding_window else None
        if effective_sliding_window is not None:
            raise ValueError(
                "Qwen3MoE sliding-window attention is not supported by this model"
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
            rope_scaling = getattr(self, "rope_scaling", None)
            if rope_scaling not in (None, {}):
                raise ValueError(f"Unsupported Qwen3MoE rope_scaling: {rope_scaling!r}")
            self.rope_type = "default"
            self.rope_theta = float(getattr(self, "rope_theta", 1_000_000.0))
            partial = 1.0
        if self.rope_type not in (None, "default"):
            raise ValueError(f"Unsupported Qwen3MoE rope_type: {self.rope_type!r}")
        if partial != 1.0:
            raise ValueError(f"Unsupported Qwen3MoE partial rotary factor: {partial!r}")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be > 0")

        self.eos_token_id = getattr(self, "eos_token_id", None)
        self.pad_token_id = getattr(self, "pad_token_id", None)
        self.bos_token_id = getattr(self, "bos_token_id", None)

        self.num_moe_layers = sum(
            1
            for layer_idx in range(self.num_hidden_layers)
            if self.is_moe_layer(layer_idx)
        )
        self.num_dense_mlp_layers = self.num_hidden_layers - self.num_moe_layers

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            layer_idx not in self.mlp_only_layers
            and self.num_experts > 0
            and (layer_idx + 1) % self.decoder_sparse_step == 0
        )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> Qwen3MoeConfig:
        if not isinstance(raw, dict):
            raise TypeError("config.json must contain a JSON object")
        text = raw.get("text_config", raw)
        if not isinstance(text, dict):
            raise TypeError("text_config must be a JSON object")
        values = dict(text)
        for key in (
            "tie_word_embeddings",
            "eos_token_id",
            "pad_token_id",
            "bos_token_id",
        ):
            if key not in values and key in raw:
                values[key] = raw[key]
        if values.get("model_type") not in (None, "qwen3_moe"):
            raise ValueError(
                f"Expected qwen3_moe config, got {values.get('model_type')}"
            )
        return cls(values)

    @classmethod
    def from_json(cls, config_path: str | Path) -> Qwen3MoeConfig:
        import json

        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_mapping(raw)


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------


class Qwen3MoeRMSNorm(nn.Module):
    """Qwen3 RMSNorm: float32 normalization, direct weight scaling."""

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
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (query * cos) + (_rotate_half(query) * sin)
    k_embed = (key * cos) + (_rotate_half(key) * sin)
    return q_embed, k_embed


def _rope_cos_sin(
    positions: torch.Tensor,
    config: Qwen3MoeConfig,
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
# Attention, MoE MLP and decoder layer
# ---------------------------------------------------------------------------


class Qwen3MoeAttention(nn.Module):
    """Grouped-query full attention with Q/K RMSNorm and full RoPE."""

    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: Qwen3MoeState | None,
        layer_idx: int,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(
            self.q_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        key_states = self.k_norm(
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
        attn_output = (
            attn_output.transpose(1, 2).contiguous().reshape(batch_size, seq_len, -1)
        )
        return self.o_proj(attn_output)


class Qwen3MoeMLP(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, intermediate_size: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(
            config.hidden_size, self.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(config.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(
            self.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3MoeTopKRouter(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        nn.init.normal_(
            self.weight, mean=0.0, std=float(getattr(config, "initializer_range", 0.02))
        )

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(
                dim=-1, keepdim=True
            )
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                Qwen3MoeMLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.num_experts)
            ]
        )
        self.gate = Qwen3MoeTopKRouter(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat_states = hidden_states.reshape(-1, hidden_dim)
        _, routing_weights, selected_experts = self.gate(flat_states)

        final_hidden_states = torch.zeros_like(flat_states)
        for expert_idx, expert in enumerate(self.experts):
            mask = selected_experts == expert_idx
            if not bool(mask.any()):
                continue
            token_idx, top_k_pos = torch.where(mask)
            current_state = flat_states[token_idx]
            current_hidden_states = expert(current_state)
            current_hidden_states = (
                current_hidden_states * routing_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0,
                token_idx,
                current_hidden_states.to(final_hidden_states.dtype),
            )
        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3MoeAttention(config, layer_idx)
        if config.is_moe_layer(layer_idx):
            self.mlp = Qwen3MoeSparseMoeBlock(config)
        else:
            self.mlp = Qwen3MoeMLP(config, intermediate_size=config.intermediate_size)
        self.input_layernorm = Qwen3MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.hidden_size = config.hidden_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: Qwen3MoeState | None,
        layer_idx: int,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, state, layer_idx)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


# ---------------------------------------------------------------------------
# State, text backbone, causal LM
# ---------------------------------------------------------------------------


@dataclass
class Qwen3MoeState:
    """Mutable per-sequence inference state for Qwen3MoE."""

    kv_cache: KVCache
    seq_len: int = 0
    batch_size: int = 0


class Qwen3MoeModel(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.config = config
        pad_token_id = getattr(config, "pad_token_id", None)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=pad_token_id
        )
        self.layers = nn.ModuleList(
            [
                Qwen3MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        state: Qwen3MoeState | None = None,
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
            if not isinstance(state, Qwen3MoeState):
                raise TypeError(
                    f"state must be Qwen3MoeState, got {type(state).__name__}"
                )
            if state.batch_size == 0:
                state.batch_size = batch_size
            elif state.batch_size != batch_size:
                raise ValueError(
                    f"State batch size {state.batch_size} does not match input batch {batch_size}"
                )
            if state.kv_cache.seq_len != state.seq_len:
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

        hidden_states = self.norm(hidden_states)
        if last_only:
            return hidden_states[:, -1, :]
        return hidden_states


def _resolve_torch_dtype(
    dtype: torch.dtype | None, config: Qwen3MoeConfig
) -> torch.dtype:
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
        raise ValueError(f"Qwen3MoE requires a floating-point dtype, got {dtype}")
    return dtype


def _map_checkpoint_key(key: str) -> str:
    """Qwen3MoE checkpoint keys map directly to the manual model."""
    return key


class Qwen3MoeForCausalLM(nn.Module):
    """Text-only Qwen3MoE causal language model."""

    supports_thinking = True

    def __init__(
        self,
        config: Qwen3MoeConfig,
        *,
        kv_cache_factory: Any = None,
    ):
        super().__init__()
        if not isinstance(config, Qwen3MoeConfig):
            raise TypeError("config must be a Qwen3MoeConfig")
        self.config = config
        self.vocab_size = config.vocab_size
        self.kv_cache_factory = kv_cache_factory or ContiguousKVCache
        if not callable(self.kv_cache_factory):
            raise TypeError("kv_cache_factory must be callable or None")
        self.model = Qwen3MoeModel(config)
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
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        if not enable_thinking:
            text += "\u003cthink\u003e\n\n\u003c/think\u003e\n\n"
        return text

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden_states, self.model.embed_tokens.weight)
        return self.lm_head(hidden_states)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.model(input_ids, state=None, last_only=False)
        return self._project(hidden_states)

    def _new_state(self) -> Qwen3MoeState:
        return Qwen3MoeState(
            kv_cache=self.kv_cache_factory(),
            seq_len=0,
            batch_size=0,
        )

    @torch.inference_mode()
    def nerona_step(
        self,
        input_ids: torch.Tensor,
        state: Qwen3MoeState | None = None,
    ) -> tuple[torch.Tensor, Qwen3MoeState]:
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
            if not isinstance(state, Qwen3MoeState):
                raise TypeError(
                    f"state must be Qwen3MoeState, got {type(state).__name__}"
                )
            if input_ids.shape[1] > 1:
                input_ids = input_ids[:, -1:]

        hidden_states = self.model(input_ids, state=state, last_only=True)
        logits = self._project(hidden_states)
        return logits, state

    @torch.inference_mode()
    def nerona_extend(
        self,
        input_ids: torch.Tensor,
        state: Qwen3MoeState,
    ) -> tuple[torch.Tensor, Qwen3MoeState]:
        """Consume a multi-token suffix for an existing restored state."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if state is None:
            raise ValueError("nerona_extend requires an existing state")
        if not isinstance(state, Qwen3MoeState):
            raise TypeError(
                f"state must be Qwen3MoeState, got {type(state).__name__}"
            )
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
        return {
            "kv": {
                "layers": config.num_hidden_layers,
                "num_kv_heads": config.num_key_value_heads,
                "head_dim": config.head_dim,
            },
            # All per-sequence state is represented by the KV cache.
            "state": {"extra_bytes_per_sequence": 0},
        }

    @classmethod
    def from_pretrained(
        cls,
        snapshot_dir: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        *,
        kv_cache_factory: Any = None,
        max_memory_bytes: int | None = None,
    ) -> Qwen3MoeForCausalLM:
        snapshot = resolve_snapshot(snapshot_dir)
        raw_config = read_config(snapshot)
        config = Qwen3MoeConfig.from_mapping(raw_config)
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
                "Qwen3MoE checkpoint does not match the model: " + "; ".join(parts)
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


MODEL_CLASS = Qwen3MoeForCausalLM

__all__ = [
    "MODEL_CLASS",
    "MODEL_ID",
    "Qwen3MoeAttention",
    "Qwen3MoeConfig",
    "Qwen3MoeDecoderLayer",
    "Qwen3MoeForCausalLM",
    "Qwen3MoeMLP",
    "Qwen3MoeModel",
    "Qwen3MoeRMSNorm",
    "Qwen3MoeSparseMoeBlock",
    "Qwen3MoeState",
    "Qwen3MoeTopKRouter",
    "supports_thinking",
]
