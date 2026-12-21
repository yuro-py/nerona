from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from attention.interface import ContiguousKVCache
from engine.memory import estimate_memory
from models.lfm25 import (
    Lfm2Attention,
    Lfm2Config,
    Lfm2ForCausalLM,
    Lfm2MLP,
    Lfm2RMSNorm,
    Lfm2ShortConv,
    Lfm2State,
    _map_checkpoint_key,
    _rope_cos_sin,
)
from tests._support import (
    lfm_config_dict,
    make_lfm,
    reference_attention,
    write_snapshot,
)

LFM_REAL_LAYER_TYPES = [
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
]


def test_config_adjusts_ffn_width_and_classifies_layers():
    config = Lfm2Config.from_mapping(lfm_config_dict())
    assert config.intermediate_size == 64
    assert config.effective_intermediate_size == 48
    assert config.head_dim == 8
    assert config.num_conv_layers == 2
    assert config.num_full_attention_layers == 2

    real_like = lfm_config_dict() | {
        "hidden_size": 1024,
        "intermediate_size": 6656,
        "block_ff_dim": 6656,
        "block_ffn_dim_multiplier": 1.0,
        "block_multiple_of": 256,
        "block_auto_adjust_ff_dim": True,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "layer_types": LFM_REAL_LAYER_TYPES,
    }
    real = Lfm2Config.from_mapping(real_like)
    assert real.effective_intermediate_size == 4608
    assert real.head_dim == 64
    assert real.num_conv_layers == 10
    assert real.num_full_attention_layers == 6


def test_rmsnorm_matches_float32_reference():
    torch.manual_seed(0)
    norm = Lfm2RMSNorm(8, eps=1e-5)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 4, 8)
    expected = norm.weight * (
        x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    )
    torch.testing.assert_close(norm(x), expected, atol=1e-6, rtol=1e-5)


def test_short_conv_matches_reference_and_rolls_incremental_state():
    torch.manual_seed(1)
    config = Lfm2Config.from_mapping(lfm_config_dict())
    conv = Lfm2ShortConv(config, layer_idx=0).eval()
    x = torch.randn(2, 6, config.hidden_size)

    full = conv(x, state=None, layer_idx=0)

    projected = conv.in_proj(x).transpose(1, 2)
    gate_b, gate_c, gated_x = projected.chunk(3, dim=1)
    bx = gate_b * gated_x
    conv_ref = F.conv1d(
        bx,
        conv.conv.weight,
        conv.conv.bias,
        padding=config.conv_L_cache - 1,
        groups=conv.hidden_size,
    )[..., : x.shape[1]]
    expected = conv.out_proj((gate_c * conv_ref).transpose(1, 2))
    torch.testing.assert_close(full, expected, atol=1e-6, rtol=1e-5)

    state = Lfm2State(
        kv_cache=ContiguousKVCache(), conv_states=[None], seq_len=0, batch_size=0
    )
    pieces = [
        conv(x[:, :2], state=state, layer_idx=0),
        conv(x[:, 2:3], state=state, layer_idx=0),
        conv(x[:, 3:], state=state, layer_idx=0),
    ]
    incremental = torch.cat(pieces, dim=1)
    torch.testing.assert_close(incremental, full, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(state.conv_states[0], bx[..., -2:], atol=1e-6, rtol=0)


def test_attention_matches_reference_and_cached_chunks():
    torch.manual_seed(2)
    config = Lfm2Config.from_mapping(lfm_config_dict())
    attn = Lfm2Attention(config, layer_idx=1).eval()
    x = torch.randn(2, 5, config.hidden_size)
    positions = torch.arange(5).unsqueeze(0)
    cos, sin = _rope_cos_sin(positions, config, x.dtype)
    full = attn(x, cos, sin, state=None, layer_idx=1)

    expected = reference_attention(attn, x, positions, config.rope_theta)
    torch.testing.assert_close(full, expected, atol=1e-5, rtol=1e-5)

    state = Lfm2State(
        kv_cache=ContiguousKVCache(),
        conv_states=[None] * config.num_hidden_layers,
        seq_len=0,
        batch_size=0,
    )
    pieces = []
    for start, end in [(0, 1), (1, 3), (3, 4), (4, 5)]:
        chunk_positions = torch.arange(start, end).unsqueeze(0)
        chunk_cos, chunk_sin = _rope_cos_sin(chunk_positions, config, x.dtype)
        pieces.append(
            attn(
                x[:, start:end],
                chunk_cos,
                chunk_sin,
                state=state,
                layer_idx=1,
            )
        )
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=1e-5, rtol=1e-5)


def test_swiglu_mlp_matches_reference():
    torch.manual_seed(3)
    config = Lfm2Config.from_mapping(lfm_config_dict())
    mlp = Lfm2MLP(config).eval()
    x = torch.randn(2, 5, config.hidden_size)
    expected = mlp.w2(F.silu(mlp.w1(x)) * mlp.w3(x))
    torch.testing.assert_close(mlp(x), expected, atol=1e-6, rtol=1e-5)


def test_model_forward_and_incremental_cache_parity():
    config = Lfm2Config.from_mapping(lfm_config_dict())
    model = make_lfm(4)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)

    with torch.inference_mode():
        full = model(ids)
        prefill_logits, prefill_state = model.nerona_step(ids, state=None)
        step_logits, state = model.nerona_step(ids[:, :1], state=None)
        per_position = [step_logits[0].clone()]
        for pos in range(1, ids.shape[1]):
            step_logits, state = model.nerona_step(ids[:, pos : pos + 1], state=state)
            per_position.append(step_logits[0].clone())

    assert model.lm_head is None
    assert full.shape == (1, ids.shape[1], config.vocab_size)
    torch.testing.assert_close(prefill_logits[0], full[0, -1], atol=1e-5, rtol=1e-5)
    assert prefill_state.seq_len == ids.shape[1]
    assert prefill_state.kv_cache.seq_len == ids.shape[1]
    for pos, logits in enumerate(per_position):
        torch.testing.assert_close(logits, full[0, pos], atol=1e-5, rtol=1e-5)
    assert state.seq_len == ids.shape[1]


def test_memory_spec_accounts_for_kv_and_conv_state():
    model = make_lfm(5)
    spec = model.nerona_memory_spec()
    assert spec["kv"] == {"layers": 2, "num_kv_heads": 2, "head_dim": 8}
    assert spec["state"]["conv"] == {
        "layers": 2,
        "channels": 32,
        "state_length": 2,
    }

    estimate = estimate_memory(
        model, prompt_tokens=4, output_tokens=3, dtype=torch.float16
    )
    assert estimate.kv_bytes == 2 * 2 * 2 * 8 * 2 * (4 + 3)
    assert estimate.state_bytes == 2 * 32 * 2 * 2
    assert estimate.total_bytes == estimate.kv_bytes + estimate.state_bytes
    assert estimate.state_accounted is True


def test_checkpoint_mapping_identity_and_strict_load(tmp_path):
    torch.manual_seed(6)
    config = Lfm2Config.from_mapping(lfm_config_dict())
    source = Lfm2ForCausalLM(config).eval()
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    state = {
        key: tensor.detach().clone() for key, tensor in source.state_dict().items()
    }

    assert all(_map_checkpoint_key(key) == key for key in state)
    assert "model.embedding_norm.weight" in state
    assert "model.layers.0.conv.conv.weight" in state
    assert "model.layers.1.self_attn.q_layernorm.weight" in state
    assert "lm_head.weight" not in state

    snapshot = write_snapshot(tmp_path / "lfm", lfm_config_dict(), state)
    loaded = Lfm2ForCausalLM.from_pretrained(
        snapshot, device="cpu", dtype=torch.float32
    )
    report = loaded.checkpoint_report
    assert report["expected_keys"] == report["loaded_keys"] == len(state)
    assert report["excluded_keys"] == 0
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    for key, tensor in state.items():
        assert torch.equal(loaded.state_dict()[key], tensor)

    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(ids), source(ids), atol=1e-6, rtol=1e-5)


def test_checkpoint_mapping_rejects_missing_and_unexpected_keys(tmp_path):
    torch.manual_seed(7)
    config = Lfm2Config.from_mapping(lfm_config_dict())
    source = Lfm2ForCausalLM(config).eval()
    state = {
        key: tensor.detach().clone() for key, tensor in source.state_dict().items()
    }

    missing = dict(state)
    missing.pop("model.embedding_norm.weight")
    missing_snapshot = write_snapshot(tmp_path / "missing", lfm_config_dict(), missing)
    with pytest.raises(RuntimeError, match=r"missing 1 key"):
        Lfm2ForCausalLM.from_pretrained(
            missing_snapshot, device="cpu", dtype=torch.float32
        )

    unexpected = dict(state)
    unexpected["model.unexpected.weight"] = torch.zeros(1)
    unexpected_snapshot = write_snapshot(
        tmp_path / "unexpected", lfm_config_dict(), unexpected
    )
    with pytest.raises(RuntimeError, match=r"unexpected 1 key"):
        Lfm2ForCausalLM.from_pretrained(
            unexpected_snapshot, device="cpu", dtype=torch.float32
        )


def test_prompt_formatting_contract():
    assert Lfm2ForCausalLM.supports_thinking is False
    assert Lfm2ForCausalLM.format_prompt("  Hi  ") == (
        "<|im_start|>user\n  Hi  <|im_end|>\n<|im_start|>assistant\n"
    )
    with pytest.raises(TypeError):
        Lfm2ForCausalLM.format_prompt(123)  # type: ignore[arg-type]
