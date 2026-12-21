from __future__ import annotations

from main import discover_plugins
from models.huihui_moe import Qwen3MoeForCausalLM
from models.lfm25 import Lfm2ForCausalLM
from models.qwen35 import Qwen35ForCausalLM


def test_cli_plugin_discovery_registers_all_models():
    plugins = discover_plugins()
    assert set(plugins) == {
        "LiquidAI/LFM2.5-350M",
        "huihui-ai/Huihui-MoE-0.8B-2E",
        "Qwen/Qwen3.5-0.8B",
    }
    assert plugins["LiquidAI/LFM2.5-350M"].model_class is Lfm2ForCausalLM
    assert plugins["LiquidAI/LFM2.5-350M"].supports_thinking is False
    assert plugins["huihui-ai/Huihui-MoE-0.8B-2E"].model_class is Qwen3MoeForCausalLM
    assert plugins["huihui-ai/Huihui-MoE-0.8B-2E"].supports_thinking is True
    assert plugins["Qwen/Qwen3.5-0.8B"].model_class is Qwen35ForCausalLM
    assert plugins["Qwen/Qwen3.5-0.8B"].supports_thinking is True
