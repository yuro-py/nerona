from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from engine.loader import read_config, resolve_snapshot
from engine.tokenizer import NeronaTokenizer
from models.huihui_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM
from models.lfm25 import Lfm2Config, Lfm2ForCausalLM


def _snapshot_or_skip(model_id: str) -> Path:
    try:
        return resolve_snapshot(model_id)
    except FileNotFoundError as exc:
        pytest.skip(f"cached snapshot unavailable: {model_id} ({exc})")


def _checkpoint_shapes(snapshot: Path) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as checkpoint:
            for key in list(checkpoint.keys()):
                shapes[key] = tuple(checkpoint.get_slice(key).get_shape())
    return shapes


def test_lfm_real_checkpoint_headers_and_prompt_tokens():
    snapshot = _snapshot_or_skip("LiquidAI/LFM2.5-350M")
    config = Lfm2Config.from_mapping(read_config(snapshot))
    assert config.effective_intermediate_size == 4608
    assert config.head_dim == 64
    assert config.num_conv_layers == 10
    assert config.num_full_attention_layers == 6

    with torch.device("meta"):
        model = Lfm2ForCausalLM(config)
    model_shapes = {
        key: tuple(value.shape) for key, value in model.state_dict().items()
    }
    checkpoint_shapes = _checkpoint_shapes(snapshot)
    assert model_shapes == checkpoint_shapes
    assert len(model_shapes) == 148
    assert "lm_head.weight" not in model_shapes

    tokenizer = NeronaTokenizer.from_snapshot(snapshot)
    prompt = Lfm2ForCausalLM.format_prompt("Hi")
    ids = tokenizer.encode(prompt).tolist()
    assert ids == [1, 6, 6423, 708, 42120, 7, 708, 6, 64015, 708]
    assert ids[0] == tokenizer.bos_token_id == 1
    assert tokenizer.encode(prompt, add_special_tokens=False).tolist() == ids[1:]


def test_huihui_real_checkpoint_headers_and_prompt_tokens():
    snapshot = _snapshot_or_skip("huihui-ai/Huihui-MoE-0.8B-2E")
    config = Qwen3MoeConfig.from_mapping(read_config(snapshot))
    assert config.head_dim == 128
    assert config.num_attention_heads == 16
    assert config.num_key_value_heads == 8
    assert config.num_experts == 2
    assert config.num_experts_per_tok == 1
    assert config.norm_topk_prob is True
    assert config.num_moe_layers == 28
    assert config.num_dense_mlp_layers == 0

    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(config)
    model_shapes = {
        key: tuple(value.shape) for key, value in model.state_dict().items()
    }
    checkpoint_shapes = _checkpoint_shapes(snapshot)
    assert model_shapes == checkpoint_shapes
    assert len(model_shapes) == 422
    assert "lm_head.weight" not in model_shapes

    tokenizer = NeronaTokenizer.from_snapshot(snapshot)
    no_think = Qwen3MoeForCausalLM.format_prompt("Hi", enable_thinking=False)
    think = Qwen3MoeForCausalLM.format_prompt("Hi", enable_thinking=True)
    assert tokenizer.encode(no_think).tolist() == [
        151644,
        872,
        198,
        13048,
        151645,
        198,
        151644,
        77091,
        198,
        151667,
        271,
        151668,
        271,
    ]
    assert tokenizer.encode(think).tolist() == [
        151644,
        872,
        198,
        13048,
        151645,
        198,
        151644,
        77091,
        198,
    ]
