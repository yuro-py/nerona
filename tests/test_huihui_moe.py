from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from attention.interface import ContiguousKVCache
from engine.memory import estimate_memory
from models.huihui_moe import (
    Qwen3MoeAttention,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
    Qwen3MoeRMSNorm,
    Qwen3MoeSparseMoeBlock,
    Qwen3MoeState,
    Qwen3MoeTopKRouter,
    _map_checkpoint_key,
    _rope_cos_sin,
)
from tests._support import (
    make_moe,
    moe_config_dict,
    reference_attention,
    write_snapshot,
)


def test_config_moe_layer_selection_and_validation():
    config = Qwen3MoeConfig.from_mapping(moe_config_dict())
    assert config.head_dim == 12
    assert config.num_attention_heads * config.head_dim != config.hidden_size
    assert config.num_moe_layers == 3
    assert config.num_dense_mlp_layers == 0

    mixed = Qwen3MoeConfig.from_mapping(
        moe_config_dict()
        | {"num_hidden_layers": 4, "decoder_sparse_step": 2, "mlp_only_layers": [1]}
    )
    assert [mixed.is_moe_layer(i) for i in range(4)] == [False, False, False, True]
    assert mixed.num_moe_layers == 1
    assert mixed.num_dense_mlp_layers == 3

    with pytest.raises(ValueError):
        Qwen3MoeConfig(moe_config_dict() | {"num_experts_per_tok": 3})

    # Reference config ignores sliding_window when use_sliding_window is False.
    inactive_window = Qwen3MoeConfig(
        moe_config_dict() | {"use_sliding_window": False, "sliding_window": 4096}
    )
    assert inactive_window.sliding_window == 4096
    with pytest.raises(ValueError):
        Qwen3MoeConfig(
            moe_config_dict() | {"use_sliding_window": True, "sliding_window": 4096}
        )


def test_rmsnorm_matches_float32_reference():
    torch.manual_seed(0)
    norm = Qwen3MoeRMSNorm(8, eps=1e-5)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 4, 8)
    expected = norm.weight * (
        x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    )
    torch.testing.assert_close(norm(x), expected, atol=1e-6, rtol=1e-5)


def test_router_softmax_topk_and_normalization():
    config = Qwen3MoeConfig(
        moe_config_dict()
        | {"num_experts": 3, "num_experts_per_tok": 2, "norm_topk_prob": True}
    )
    torch.manual_seed(1)
    router = Qwen3MoeTopKRouter(config).eval()
    with torch.no_grad():
        router.weight.normal_()
    x = torch.randn(2, 3, config.hidden_size)

    logits, weights, indices = router(x)
    flat_x = x.reshape(-1, config.hidden_size)
    expected_logits = F.linear(flat_x, router.weight)
    expected_probs = torch.softmax(expected_logits, dim=-1, dtype=torch.float32)
    expected_values, expected_indices = torch.topk(
        expected_probs, config.num_experts_per_tok, dim=-1
    )
    expected_raw = expected_values
    expected_values = expected_values / expected_values.sum(dim=-1, keepdim=True)

    torch.testing.assert_close(logits, expected_logits)
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(
        weights, expected_values.to(expected_logits.dtype), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(weights.float().sum(dim=-1), torch.ones(flat_x.shape[0]))

    unnormalized_config = Qwen3MoeConfig(
        moe_config_dict()
        | {"num_experts": 3, "num_experts_per_tok": 2, "norm_topk_prob": False}
    )
    unnormalized = Qwen3MoeTopKRouter(unnormalized_config).eval()
    with torch.no_grad():
        unnormalized.weight.copy_(router.weight)
    _, raw_weights, _ = unnormalized(x)
    torch.testing.assert_close(
        raw_weights, expected_raw.to(expected_logits.dtype), atol=1e-6, rtol=1e-6
    )
    assert bool((raw_weights.float().sum(dim=-1) < 1.0).all())


def test_sparse_moe_block_matches_manual_expert_accumulation():
    config = Qwen3MoeConfig(
        moe_config_dict()
        | {"num_experts": 3, "num_experts_per_tok": 2, "norm_topk_prob": True}
    )
    torch.manual_seed(2)
    block = Qwen3MoeSparseMoeBlock(config).eval()
    with torch.no_grad():
        block.gate.weight.normal_()
    x = torch.randn(2, 4, config.hidden_size)

    output = block(x)
    flat_x = x.reshape(-1, config.hidden_size)
    _, routing_weights, selected_experts = block.gate(flat_x)
    expected = torch.zeros_like(flat_x)
    for token_idx in range(flat_x.shape[0]):
        for slot in range(config.num_experts_per_tok):
            expert_idx = int(selected_experts[token_idx, slot].item())
            expert_output = block.experts[expert_idx](
                flat_x[token_idx : token_idx + 1]
            )[0]
            expected[token_idx] += expert_output * routing_weights[token_idx, slot]
    torch.testing.assert_close(output, expected.reshape_as(x), atol=1e-5, rtol=1e-5)


def test_attention_matches_reference_and_cached_chunks():
    torch.manual_seed(3)
    config = Qwen3MoeConfig.from_mapping(moe_config_dict())
    attn = Qwen3MoeAttention(config, layer_idx=0).eval()
    x = torch.randn(2, 5, config.hidden_size)
    positions = torch.arange(5).unsqueeze(0)
    cos, sin = _rope_cos_sin(positions, config, x.dtype)
    full = attn(x, cos, sin, state=None, layer_idx=0)

    expected = reference_attention(attn, x, positions, config.rope_theta)
    torch.testing.assert_close(full, expected, atol=1e-5, rtol=1e-5)

    state = Qwen3MoeState(kv_cache=ContiguousKVCache(), seq_len=0, batch_size=0)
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
                layer_idx=0,
            )
        )
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=1e-5, rtol=1e-5)


def test_model_forward_and_incremental_cache_parity():
    config = Qwen3MoeConfig.from_mapping(moe_config_dict())
    model = make_moe(4)
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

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


def test_memory_spec_accounts_for_all_attention_layers():
    model = make_moe(5)
    spec = model.nerona_memory_spec()
    assert spec["kv"] == {"layers": 3, "num_kv_heads": 2, "head_dim": 12}
    assert spec["state"] == {"extra_bytes_per_sequence": 0}

    estimate = estimate_memory(
        model, prompt_tokens=4, output_tokens=3, dtype=torch.float16
    )
    assert estimate.kv_bytes == 2 * 3 * 2 * 12 * 2 * (4 + 3)
    assert estimate.state_bytes == 0
    assert estimate.total_bytes == estimate.kv_bytes
    assert estimate.state_accounted is True


def test_checkpoint_mapping_identity_and_strict_load(tmp_path):
    torch.manual_seed(6)
    config = Qwen3MoeConfig.from_mapping(moe_config_dict())
    source = Qwen3MoeForCausalLM(config).eval()
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    state = {
        key: tensor.detach().clone() for key, tensor in source.state_dict().items()
    }

    assert all(_map_checkpoint_key(key) == key for key in state)
    assert "model.layers.0.mlp.gate.weight" in state
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" in state
    assert "model.layers.0.mlp.experts.1.down_proj.weight" in state
    assert "model.layers.0.self_attn.q_norm.weight" in state
    assert "lm_head.weight" not in state

    snapshot = write_snapshot(tmp_path / "moe", moe_config_dict(), state)
    loaded = Qwen3MoeForCausalLM.from_pretrained(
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
    config = Qwen3MoeConfig.from_mapping(moe_config_dict())
    source = Qwen3MoeForCausalLM(config).eval()
    state = {
        key: tensor.detach().clone() for key, tensor in source.state_dict().items()
    }

    missing = dict(state)
    missing.pop("model.norm.weight")
    missing_snapshot = write_snapshot(tmp_path / "missing", moe_config_dict(), missing)
    with pytest.raises(RuntimeError, match=r"missing 1 key"):
        Qwen3MoeForCausalLM.from_pretrained(
            missing_snapshot, device="cpu", dtype=torch.float32
        )

    unexpected = dict(state)
    unexpected["model.unexpected.weight"] = torch.zeros(1)
    unexpected_snapshot = write_snapshot(
        tmp_path / "unexpected", moe_config_dict(), unexpected
    )
    with pytest.raises(RuntimeError, match=r"unexpected 1 key"):
        Qwen3MoeForCausalLM.from_pretrained(
            unexpected_snapshot, device="cpu", dtype=torch.float32
        )


def test_prompt_formatting_thinking_modes():
    assert Qwen3MoeForCausalLM.supports_thinking is True
    think_open = "\u003cthink\u003e"
    think_close = "\u003c/think\u003e"
    base = "<|im_start|>user\n  Hi  <|im_end|>\n<|im_start|>assistant\n"
    assert Qwen3MoeForCausalLM.format_prompt("  Hi  ", enable_thinking=True) == base
    assert Qwen3MoeForCausalLM.format_prompt("  Hi  ", enable_thinking=False) == (
        base + f"{think_open}\n\n{think_close}\n\n"
    )
    with pytest.raises(TypeError):
        Qwen3MoeForCausalLM.format_prompt("Hi", enable_thinking="yes")  # type: ignore[arg-type]
