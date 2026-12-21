"""Model-independent parameter/KV/state memory estimation utilities.

The estimator intentionally does not guess hybrid recurrent-state sizes. For exact
model-specific accounting, each model class can expose `nerona_memory_spec()`:
{
  "kv": {"layers": int, "num_kv_heads": int, "head_dim": int, "bytes_per_element": int},
  "state_bytes_per_sequence": int,  # optional non-KV recurrent/convolution state
}
The common config-based fallback estimates conventional attention KV only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class MemoryEstimate:
    prompt_tokens: int
    output_tokens: int
    kv_bytes: int
    state_bytes: int
    total_bytes: int

    @property
    def total_gib(self) -> float:
        return self.total_bytes / (1024 ** 3)

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1000 ** 3)


def _get(obj: Any, key: str, default=None):
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def estimate_memory(
    model_or_config: Any,
    *,
    prompt_tokens: int,
    output_tokens: int,
    batch_size: int = 1,
    dtype: torch.dtype = torch.float16,
    memory_spec: Mapping[str, Any] | None = None,
) -> MemoryEstimate:
    """Estimate per-request attention KV plus declared recurrent state.

    `prompt_tokens + output_tokens` is the maximum resident sequence length.
    For paged caches, this is logical payload size; actual allocated block capacity
    can be higher due to block rounding and allocator metadata.
    """
    if min(prompt_tokens, output_tokens) < 0 or batch_size < 1:
        raise ValueError("Token counts must be >= 0 and batch_size must be >= 1")

    spec = memory_spec
    if spec is None:
        provider = getattr(model_or_config, "nerona_memory_spec", None)
        if callable(provider):
            spec = provider()
    spec = spec or {}

    kv = spec.get("kv", {}) if isinstance(spec, Mapping) else {}
    layers = kv.get("layers", _get(model_or_config, "num_hidden_layers"))
    heads = kv.get("num_kv_heads", _get(model_or_config, "num_key_value_heads"))
    head_dim = kv.get("head_dim", _get(model_or_config, "head_dim"))

    # Some configs expose hidden_size and attention heads instead of head_dim.
    if head_dim is None:
        hidden = _get(model_or_config, "hidden_size")
        attention_heads = _get(model_or_config, "num_attention_heads")
        if hidden and attention_heads:
            head_dim = hidden // attention_heads

    element_bytes = kv.get("bytes_per_element")
    if element_bytes is None:
        element_bytes = torch.tensor([], dtype=dtype).element_size()

    if layers is None or heads is None or head_dim is None:
        kv_bytes = 0
    else:
        kv_bytes = (
            2 * int(layers) * int(heads) * int(head_dim)
            * int(element_bytes) * batch_size * (prompt_tokens + output_tokens)
        )

    state_per_sequence = int(spec.get("state_bytes_per_sequence", 0))
    state_bytes = state_per_sequence * batch_size
    total = kv_bytes + state_bytes
    return MemoryEstimate(prompt_tokens, output_tokens, kv_bytes, state_bytes, total)


def format_bytes(num_bytes: int) -> str:
    return f"{num_bytes:,} bytes | {num_bytes / 1e9:.4f} GB | {num_bytes / (1024**3):.4f} GiB"


def print_estimate(estimate: MemoryEstimate) -> None:
    print(f"Prompt tokens:  {estimate.prompt_tokens}")
    print(f"Output tokens:  {estimate.output_tokens}")
    print(f"KV payload:     {format_bytes(estimate.kv_bytes)}")
    print(f"Other state:    {format_bytes(estimate.state_bytes)}")
    print(f"Total estimate: {format_bytes(estimate.total_bytes)}")
