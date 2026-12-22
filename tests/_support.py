from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


def lfm_config_dict() -> dict[str, Any]:
    return {
        "architectures": ["Lfm2ForCausalLM"],
        "model_type": "lfm2",
        "hidden_size": 32,
        "intermediate_size": 64,
        "block_ff_dim": 64,
        "block_auto_adjust_ff_dim": True,
        "block_ffn_dim_multiplier": 1.0,
        "block_multiple_of": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "layer_types": ["conv", "full_attention", "conv", "full_attention"],
        "conv_L_cache": 3,
        "conv_bias": False,
        "norm_eps": 1e-5,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "tie_embedding": True,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "dtype": "float32",
    }


def moe_config_dict() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 32,
        # Deliberately different from num_attention_heads * head_dim (4 * 12 = 48).
        "head_dim": 12,
        "intermediate_size": 64,
        "moe_intermediate_size": 48,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "initializer_range": 0.02,
        "torch_dtype": "float32",
    }


def make_lfm(seed: int = 0):
    from models.lfm25 import Lfm2Config, Lfm2ForCausalLM

    torch.manual_seed(seed)
    config = Lfm2Config.from_mapping(lfm_config_dict())
    return Lfm2ForCausalLM(config).eval()


def make_moe(seed: int = 0):
    from models.huihui_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(seed)
    config = Qwen3MoeConfig.from_mapping(moe_config_dict())
    return Qwen3MoeForCausalLM(config).eval()


def qwen_config_dict() -> dict[str, Any]:
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 2,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "max_position_embeddings": 64,
        "eos_token_id": 2,
    }


def make_qwen(seed: int = 0):
    from models.qwen35 import Qwen35ForCausalLM, Qwen35TextConfig

    torch.manual_seed(seed)
    config = Qwen35TextConfig.from_mapping(qwen_config_dict())
    return Qwen35ForCausalLM(config).eval()


def write_snapshot(
    directory: Path,
    config: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(dict(config)), encoding="utf-8")
    tensors = {
        key: tensor.detach().cpu().contiguous() for key, tensor in state_dict.items()
    }
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


def greedy_rollout(model, prompt_ids, steps: int) -> list[int]:
    prompt_ids = torch.as_tensor(prompt_ids, dtype=torch.long)
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    tokens: list[int] = []
    with torch.inference_mode():
        logits, state = model.nerona_step(prompt_ids, state=None)
        for step in range(steps):
            token = int(torch.argmax(logits.reshape(-1)).item())
            tokens.append(token)
            if step + 1 < steps:
                next_ids = prompt_ids.new_tensor([[token]])
                logits, state = model.nerona_step(next_ids, state=state)
    return tokens


def reference_attention(
    module, hidden_states: torch.Tensor, positions: torch.Tensor, rope_theta: float
) -> torch.Tensor:
    """Manual dense causal GQA reference for the two model attention blocks."""
    batch, seq_len, _ = hidden_states.shape
    head_dim = module.head_dim
    num_heads = module.num_heads
    num_kv_heads = module.num_kv_heads

    if hasattr(module, "q_norm"):
        q_norm, k_norm = module.q_norm, module.k_norm
    else:
        q_norm, k_norm = module.q_layernorm, module.k_layernorm
    out_proj = module.o_proj if hasattr(module, "o_proj") else module.out_proj

    query = q_norm(
        module.q_proj(hidden_states).view(batch, seq_len, num_heads, head_dim)
    ).transpose(1, 2)
    key = k_norm(
        module.k_proj(hidden_states).view(batch, seq_len, num_kv_heads, head_dim)
    ).transpose(1, 2)
    value = (
        module.v_proj(hidden_states)
        .view(batch, seq_len, num_kv_heads, head_dim)
        .transpose(1, 2)
    )

    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    inv_freq = 1.0 / (
        rope_theta
        ** (
            torch.arange(
                0, head_dim, 2, dtype=torch.float32, device=hidden_states.device
            )
            / head_dim
        )
    )
    freqs = (
        positions.to(device=hidden_states.device, dtype=torch.float32).unsqueeze(-1)
        * inv_freq
    )
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype=hidden_states.dtype).unsqueeze(1)
    sin = emb.sin().to(dtype=hidden_states.dtype).unsqueeze(1)

    def rotate_half(tensor: torch.Tensor) -> torch.Tensor:
        first = tensor[..., : head_dim // 2]
        second = tensor[..., head_dim // 2 :]
        return torch.cat((-second, first), dim=-1)

    query = query * cos + rotate_half(query) * sin
    key = key * cos + rotate_half(key) * sin

    repeat = num_heads // num_kv_heads
    if repeat != 1:
        key = (
            key[:, :, None, :, :]
            .expand(batch, num_kv_heads, repeat, seq_len, head_dim)
            .reshape(batch, num_heads, seq_len, head_dim)
        )
        value = (
            value[:, :, None, :, :]
            .expand(batch, num_kv_heads, repeat, seq_len, head_dim)
            .reshape(batch, num_heads, seq_len, head_dim)
        )

    scores = torch.matmul(query, key.transpose(2, 3)) * (head_dim**-0.5)
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device),
        diagonal=1,
    )
    scores = scores.masked_fill(causal_mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    context = torch.matmul(probs, value).transpose(1, 2).contiguous()
    return out_proj(context.reshape(batch, seq_len, -1))


class TinyTokenizer:
    """Minimal tokenizer contract used by engine.generation tests."""

    def __init__(self, prompt_ids: tuple[int, ...] = (1, 2, 3)):
        self.prompt_ids = tuple(int(token_id) for token_id in prompt_ids)
        self.vocab_size = 64

    def encode_tensor(
        self, text: str, *, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        return torch.tensor([list(self.prompt_ids)], dtype=torch.long, device=device)

    def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:
        return "".join(f"[{int(token_id)}]" for token_id in token_ids)

    def incremental_decoder(self, *, skip_special_tokens: bool = False):
        return _TinyIncrementalDecoder()


class _TinyIncrementalDecoder:
    def add(self, token_id: int) -> str:
        return f"[{int(token_id)}]"

    def flush(self) -> str:
        return ""
