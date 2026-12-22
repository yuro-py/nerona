from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import main as cli
from engine.cache.runtime import CacheConfig, CacheRuntime
from tests._support import make_lfm


class _CliTokenizer:
    eos_token_id = None

    def encode(self, text: str, *, add_special_tokens: bool = True):
        if not isinstance(text, str):
            raise TypeError("text must be str")
        return [1, 2, 3]

    def encode_tensor(self, text: str, *, device: str | torch.device = "cpu"):
        return torch.tensor([[1, 2, 3]], dtype=torch.long, device=device)

    def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:
        return "".join(f"[{int(token_id)}]" for token_id in token_ids)

    def incremental_decoder(self, *, skip_special_tokens: bool = False):
        return _CliIncrementalDecoder()


class _CliIncrementalDecoder:
    def add(self, token_id: int) -> str:
        return f"[{int(token_id)}]"

    def flush(self) -> str:
        return ""


@pytest.fixture
def feed_inputs(monkeypatch):
    responses: list[str] = []

    def fake_input(_prompt: str) -> str:
        if not responses:
            raise AssertionError("CLI requested more input than expected")
        return responses.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)

    def feed(*values: str) -> None:
        responses.extend(values)

    return feed


def test_ask_cache_config_reprompts_invalid_values(feed_inputs, capsys):
    feed_inputs(
        "maybe",       # invalid yes/no -> re-prompt
        "yes",         # paged enabled
        "0",           # invalid block size -> re-prompt
        "-4",          # invalid block size -> re-prompt
        "not-a-number",  # invalid block size -> re-prompt
        "8",           # valid block size
        "sure",        # invalid yes/no -> re-prompt
        "Y",           # radix enabled
        "0",           # invalid capacity -> re-prompt
        "abc",         # invalid capacity -> re-prompt
        "32",          # valid capacity
    )
    config = cli._ask_cache_config()
    assert config == CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=True,
        block_size=8,
        radix_cache_capacity=32,
    )
    output = capsys.readouterr().out
    assert "Please answer yes or no." in output
    assert output.count("Please enter a positive integer.") >= 5

    line = cli._format_cache_config(config)
    assert "PagedAttention: enabled (block size 8)" in line
    assert "RadixAttention: enabled (capacity 32 tokens, policy lru)" in line


def test_ask_cache_config_disabled_defaults_and_conditional_prompts(feed_inputs):
    feed_inputs("n", "no")
    config = cli._ask_cache_config()
    assert config == CacheConfig()
    line = cli._format_cache_config(config)
    assert "PagedAttention: disabled" in line
    assert "RadixAttention: disabled" in line

    # Defaults are accepted for enabled features, and block size/capacity are
    # only prompted when their feature is enabled.
    feed_inputs("y", "", "y", "")
    config = cli._ask_cache_config()
    assert config == CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=True,
    )


def test_interactive_cli_configures_runtime_and_prints_selected_config(
    monkeypatch, feed_inputs, capsys
):
    created: list[CacheRuntime] = []

    class RecordingRuntime(CacheRuntime):
        def __init__(self, config: CacheConfig | None = None) -> None:
            super().__init__(config)
            self.attached = False
            self.closed_by_cli = False
            created.append(self)

        def attach(self, model):
            self.attached = True
            return super().attach(model)

        def close(self):
            self.closed_by_cli = True
            super().close()

    class FakeModelClass(torch.nn.Module):
        @classmethod
        def from_pretrained(
            cls,
            snapshot,
            device="cpu",
            dtype=None,
            max_memory_bytes=None,
        ):
            return make_lfm(seed=31)

    plugin = cli.ModelPlugin(
        model_id="fake/test-model",
        module=SimpleNamespace(__name__="models.fake"),
        model_class=FakeModelClass,
        supports_thinking=False,
    )
    tokenizer = _CliTokenizer()

    monkeypatch.setattr(cli, "CacheRuntime", RecordingRuntime)
    monkeypatch.setattr(cli, "discover_plugins", lambda: {plugin.model_id: plugin})
    monkeypatch.setattr(cli, "find_cached_checkpoints", list)
    monkeypatch.setattr(cli, "resolve_snapshot", lambda _model_id: Path("/tmp/fake-nerona-snapshot"))
    monkeypatch.setattr(cli, "read_config", lambda _snapshot: {"eos_token_id": None})
    monkeypatch.setattr(
        cli.NeronaTokenizer,
        "from_snapshot",
        classmethod(lambda cls, _snapshot: tokenizer),
    )
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        cli,
        "estimate_memory",
        lambda *args, **kwargs: SimpleNamespace(total_bytes=0),
    )
    monkeypatch.setattr(cli, "print_estimate", lambda _estimate: None)

    feed_inputs(
        "1",      # select model
        "nope",   # invalid yes/no
        "y",      # enable PagedAttention
        "-1",     # invalid block size
        "2",      # block size
        "y",      # enable RadixAttention
        "bogus",  # invalid capacity
        "16",     # capacity
        "",       # default GPU utilization
        "hello",  # prompt
        "2",      # max output tokens
    )

    code = cli.main()
    assert code == 0
    assert len(created) == 1
    runtime = created[0]
    assert runtime.attached is True
    assert runtime.closed_by_cli is True
    assert runtime.config == CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=True,
        block_size=2,
        radix_cache_capacity=16,
    )

    output = capsys.readouterr().out
    display = (
        "Cache configuration: PagedAttention: enabled (block size 2); "
        "RadixAttention: enabled (capacity 16 tokens, policy lru)"
    )
    assert output.count(display) >= 2
    assert output.index(display) < output.index("Device: ")
    assert output.index(display) < output.index("Response:")
    assert "Generated tokens: 2" in output
