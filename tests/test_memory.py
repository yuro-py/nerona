from __future__ import annotations

import pytest
import torch

import main as cli
from engine.memory import (
    GPU_MEMORY_UTILIZATION_DEFAULT,
    GPU_MEMORY_UTILIZATION_MAX,
    GPU_MEMORY_UTILIZATION_MIN,
    calculate_gpu_memory_budget,
    get_gpu_memory_budget,
)
from models.huihui_moe import Qwen3MoeForCausalLM
from models.lfm25 import Lfm2ForCausalLM
from models.qwen35 import Qwen35ForCausalLM, Qwen35TextConfig
from tests._support import (
    lfm_config_dict,
    make_lfm,
    make_moe,
    moe_config_dict,
    write_snapshot,
)


def test_gpu_memory_utilization_prompt_default_and_bounds(monkeypatch):
    prompts: list[str] = []
    answers = iter(["", "20", "95", " 42 "])

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    assert cli._ask_gpu_memory_utilization() == GPU_MEMORY_UTILIZATION_DEFAULT == 80
    assert cli._ask_gpu_memory_utilization() == GPU_MEMORY_UTILIZATION_MIN == 20
    assert cli._ask_gpu_memory_utilization() == GPU_MEMORY_UTILIZATION_MAX == 95
    assert cli._ask_gpu_memory_utilization() == 42
    assert prompts == ["GPU memory utilization (20-95%) [default: 80]:"] * 4


def test_gpu_memory_utilization_prompt_rejects_invalid_and_reprompts(
    monkeypatch, capsys
):
    answers = iter(["", "19", "96", "abc", "50.5", "-5", "+20", "2_0", "75"])
    # Drop the leading empty answer to test only invalid inputs before 75.
    next(answers)
    calls = 0

    def fake_input(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    assert cli._ask_gpu_memory_utilization() == 75
    assert calls == 8
    output = capsys.readouterr().out
    assert output.count("Please enter an integer between 20 and 95.") == 7


def test_calculate_gpu_memory_budget_respects_occupied_memory():
    budget = calculate_gpu_memory_budget(
        total_bytes=1000,
        free_bytes=700,
        utilization_percent=80,
    )
    assert budget.total_bytes == 1000
    assert budget.free_bytes == 700
    assert budget.occupied_bytes == 300
    assert budget.utilization_percent == 80
    assert budget.budget_bytes == 800
    assert budget.available_bytes == 500

    low = calculate_gpu_memory_budget(1000, 700, 20)
    assert low.utilization_percent == 20
    assert low.budget_bytes == 200
    assert low.available_bytes == 0

    high = calculate_gpu_memory_budget(1000, 700, 95)
    assert high.utilization_percent == 95
    assert high.budget_bytes == 950
    assert high.available_bytes == 650


def test_calculate_gpu_memory_budget_does_not_change_requested_percent():
    budget = calculate_gpu_memory_budget(1000, 100, 20)
    assert budget.utilization_percent == 20
    assert budget.budget_bytes == 200
    assert budget.occupied_bytes == 900
    assert budget.available_bytes == 0


def test_calculate_gpu_memory_budget_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        calculate_gpu_memory_budget(1000, 700, 19)
    with pytest.raises(ValueError):
        calculate_gpu_memory_budget(1000, 700, 96)
    with pytest.raises(TypeError):
        calculate_gpu_memory_budget(1000, 700, True)
    with pytest.raises(TypeError):
        calculate_gpu_memory_budget(1000, 700, "80")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_gpu_memory_budget(1000, 1001, 80)
    with pytest.raises(ValueError):
        calculate_gpu_memory_budget(0, 0, 80)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_get_gpu_memory_budget_uses_live_vram_and_existing_usage():
    torch.cuda.empty_cache()
    total_bytes = int(torch.cuda.get_device_properties(0).total_memory)
    before = get_gpu_memory_budget("cuda", 80)
    assert before.total_bytes == total_bytes
    assert before.budget_bytes == (total_bytes * 80) // 100
    assert 0 <= before.free_bytes <= total_bytes
    assert before.occupied_bytes == total_bytes - before.free_bytes
    assert before.available_bytes == max(
        0, before.budget_bytes - before.occupied_bytes
    )

    tensor = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    try:
        during = get_gpu_memory_budget("cuda", 80)
        assert during.occupied_bytes > before.occupied_bytes
        assert during.available_bytes < before.available_bytes
    finally:
        del tensor
        torch.cuda.empty_cache()


def test_model_loading_enforces_memory_budget(tmp_path):
    source = make_lfm(11)
    state = {
        key: tensor.detach().clone() for key, tensor in source.state_dict().items()
    }
    total_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in state.values()
    )
    snapshot = write_snapshot(tmp_path / "lfm-budget", lfm_config_dict(), state)

    with pytest.raises(MemoryError, match="memory budget"):
        Lfm2ForCausalLM.from_pretrained(
            snapshot,
            device="cpu",
            dtype=torch.float32,
            max_memory_bytes=total_bytes - 1,
        )

    loaded = Lfm2ForCausalLM.from_pretrained(
        snapshot,
        device="cpu",
        dtype=torch.float32,
        max_memory_bytes=total_bytes,
    )
    assert loaded.checkpoint_report["loaded_keys"] == len(state)


def test_moe_model_loading_enforces_memory_budget(tmp_path):
    source = make_moe(12)
    state = {
        key: tensor.detach().clone() for key, tensor in source.state_dict().items()
    }
    total_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in state.values()
    )
    snapshot = write_snapshot(tmp_path / "moe-budget", moe_config_dict(), state)

    with pytest.raises(MemoryError, match="memory budget"):
        Qwen3MoeForCausalLM.from_pretrained(
            snapshot,
            device="cpu",
            dtype=torch.float32,
            max_memory_bytes=total_bytes - 1,
        )

    loaded = Qwen3MoeForCausalLM.from_pretrained(
        snapshot,
        device="cpu",
        dtype=torch.float32,
        max_memory_bytes=total_bytes,
    )
    assert loaded.checkpoint_report["loaded_keys"] == len(state)


def test_qwen35_model_loading_enforces_memory_budget(tmp_path):
    config_dict = {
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
    config = Qwen35TextConfig.from_mapping(config_dict)
    torch.manual_seed(13)
    source = Qwen35ForCausalLM(config).eval()
    state: dict[str, torch.Tensor] = {}
    for key, tensor in source.state_dict().items():
        mapped = (
            "model.language_model." + key[len("model.") :]
            if key.startswith("model.")
            else key
        )
        state[mapped] = tensor.detach().clone()
    state["model.visual.dummy.weight"] = torch.ones(4, 4)
    state["mtp.fc.weight"] = torch.ones(4, 4)
    accepted_keys = {
        key for key in state if not key.startswith(("model.visual.", "mtp."))
    }
    total_bytes = sum(
        state[key].numel() * state[key].element_size() for key in accepted_keys
    )
    snapshot = write_snapshot(tmp_path / "qwen-budget", config_dict, state)

    with pytest.raises(MemoryError, match="memory budget"):
        Qwen35ForCausalLM.from_pretrained(
            snapshot,
            device="cpu",
            dtype=torch.float32,
            max_memory_bytes=total_bytes - 1,
        )

    loaded = Qwen35ForCausalLM.from_pretrained(
        snapshot,
        device="cpu",
        dtype=torch.float32,
        max_memory_bytes=total_bytes,
    )
    assert loaded.checkpoint_report["loaded_keys"] == len(source.state_dict())
    assert loaded.checkpoint_report["excluded_visual_keys"] == 1
    assert loaded.checkpoint_report["excluded_mtp_keys"] == 1
