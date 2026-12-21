"""Model-independent parameter/KV/state memory estimation utilities.

The estimator intentionally does not guess hybrid recurrent-state sizes. For exact
model-specific accounting, each model can expose ``nerona_memory_spec()``:

```
{
  "kv": {
      "layers": int,              # full-attention layers only
      "num_kv_heads": int,
      "head_dim": int,
      "bytes_per_element": int,   # optional; defaults to requested dtype
  },
  # Either a legacy scalar:
  "state_bytes_per_sequence": int,
  # Or structured recurrent/convolution state:
  "state": {
      "recurrent": {
          "layers": int, "num_heads": int,
          "key_head_dim": int, "value_head_dim": int,
          "bytes_per_element": int,   # optional; defaults to requested dtype
      },
      "conv": {
          "layers": int, "channels": int,
          "state_length": int,        # optional if kernel_size is given
          "kernel_size": int,         # state_length = kernel_size - 1
          "bytes_per_element": int,   # optional; defaults to requested dtype
      },
      "extra_bytes_per_sequence": int,  # optional
  },
}
```

The common config-based fallback estimates conventional attention KV only and
reports that other recurrence/convolution state was not accounted for.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

GPU_MEMORY_UTILIZATION_MIN = 20
GPU_MEMORY_UTILIZATION_MAX = 95
GPU_MEMORY_UTILIZATION_DEFAULT = 80


@dataclass(frozen=True)
class GpuMemoryBudget:
    total_bytes: int
    free_bytes: int
    occupied_bytes: int
    utilization_percent: int
    budget_bytes: int
    available_bytes: int


def _validate_utilization_percent(utilization_percent: int) -> None:
    if isinstance(utilization_percent, bool) or not isinstance(utilization_percent, int):
        raise TypeError("utilization_percent must be an integer")
    if not (
        GPU_MEMORY_UTILIZATION_MIN
        <= utilization_percent
        <= GPU_MEMORY_UTILIZATION_MAX
    ):
        raise ValueError(
            "utilization_percent must be between "
            f"{GPU_MEMORY_UTILIZATION_MIN} and {GPU_MEMORY_UTILIZATION_MAX}"
        )


def calculate_gpu_memory_budget(
    total_bytes: int,
    free_bytes: int,
    utilization_percent: int,
) -> GpuMemoryBudget:
    """Calculate a process memory budget while respecting current GPU usage.

    ``occupied_bytes`` is derived from total minus currently free device memory,
    so memory used by other processes (and any existing CUDA context allocations)
    reduces the capacity available under the requested utilization percentage.
    """
    _validate_utilization_percent(utilization_percent)
    if isinstance(total_bytes, bool) or not isinstance(total_bytes, int) or total_bytes <= 0:
        raise ValueError("total_bytes must be a positive integer")
    if isinstance(free_bytes, bool) or not isinstance(free_bytes, int):
        raise TypeError("free_bytes must be an integer")
    if free_bytes < 0 or free_bytes > total_bytes:
        raise ValueError("free_bytes must be between 0 and total_bytes")

    occupied_bytes = total_bytes - free_bytes
    budget_bytes = (total_bytes * utilization_percent) // 100
    available_bytes = max(0, budget_bytes - occupied_bytes)
    return GpuMemoryBudget(
        total_bytes=total_bytes,
        free_bytes=free_bytes,
        occupied_bytes=occupied_bytes,
        utilization_percent=utilization_percent,
        budget_bytes=budget_bytes,
        available_bytes=available_bytes,
    )


def get_gpu_memory_budget(
    device: str | torch.device = "cuda",
    utilization_percent: int = GPU_MEMORY_UTILIZATION_DEFAULT,
) -> GpuMemoryBudget:
    """Query the selected CUDA device and calculate its memory budget."""
    _validate_utilization_percent(utilization_percent)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot calculate a GPU memory budget")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError(f"GPU memory budget requires a CUDA device, got {target}")
    index = target.index
    if index is None:
        index = torch.cuda.current_device()
    total_bytes = int(torch.cuda.get_device_properties(index).total_memory)
    free_bytes, _ = torch.cuda.mem_get_info(index)
    return calculate_gpu_memory_budget(
        total_bytes,
        int(free_bytes),
        utilization_percent,
    )


@dataclass(frozen=True)
class MemoryEstimate:
    prompt_tokens: int
    output_tokens: int
    kv_bytes: int
    state_bytes: int
    total_bytes: int
    state_accounted: bool = False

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


def _state_bytes(spec: Mapping[str, Any], batch_size: int, element_bytes: int) -> tuple[int, bool]:
    if "state_bytes_per_sequence" in spec:
        per_sequence = int(spec["state_bytes_per_sequence"])
        if per_sequence < 0:
            raise ValueError("state_bytes_per_sequence must be >= 0")
        return per_sequence * batch_size, True

    state = spec.get("state")
    if not isinstance(state, Mapping) or not state:
        return 0, False

    total_per_sequence = 0
    accounted = False

    recurrent = state.get("recurrent")
    if recurrent is not None:
        if not isinstance(recurrent, Mapping):
            raise ValueError("memory spec 'state.recurrent' must be a mapping")
        for key in ("layers", "num_heads", "key_head_dim", "value_head_dim"):
            if key not in recurrent:
                raise ValueError(f"memory spec 'state.recurrent' missing {key!r}")
        bpe = int(recurrent.get("bytes_per_element", element_bytes))
        total_per_sequence += (
            int(recurrent["layers"])
            * int(recurrent["num_heads"])
            * int(recurrent["key_head_dim"])
            * int(recurrent["value_head_dim"])
            * bpe
        )
        accounted = True

    conv = state.get("conv")
    if conv is not None:
        if not isinstance(conv, Mapping):
            raise ValueError("memory spec 'state.conv' must be a mapping")
        for key in ("layers", "channels"):
            if key not in conv:
                raise ValueError(f"memory spec 'state.conv' missing {key!r}")
        if "state_length" in conv:
            state_length = int(conv["state_length"])
        elif "kernel_size" in conv:
            state_length = int(conv["kernel_size"]) - 1
        else:
            raise ValueError("memory spec 'state.conv' needs 'state_length' or 'kernel_size'")
        if state_length < 0:
            raise ValueError("conv state length must be >= 0")
        bpe = int(conv.get("bytes_per_element", element_bytes))
        total_per_sequence += (
            int(conv["layers"]) * int(conv["channels"]) * state_length * bpe
        )
        accounted = True

    if "extra_bytes_per_sequence" in state:
        total_per_sequence += int(state["extra_bytes_per_sequence"])
        accounted = True

    if not accounted:
        return 0, False
    if total_per_sequence < 0:
        raise ValueError("state memory estimate must be >= 0")
    return total_per_sequence * batch_size, True


def estimate_memory(
    model_or_config: Any,
    *,
    prompt_tokens: int,
    output_tokens: int,
    batch_size: int = 1,
    dtype: torch.dtype = torch.float16,
    memory_spec: Mapping[str, Any] | None = None,
) -> MemoryEstimate:
    """Estimate per-request attention KV plus declared recurrent/convolution state.

    ``prompt_tokens + output_tokens`` is the maximum resident sequence length.
    For paged caches this is logical payload size; actual allocated block capacity
    can be higher due to block rounding and allocator metadata.
    """
    if prompt_tokens < 0 or output_tokens < 0 or batch_size < 1:
        raise ValueError("Token counts must be >= 0 and batch_size must be >= 1")

    spec = memory_spec
    if spec is None:
        provider = getattr(model_or_config, "nerona_memory_spec", None)
        if callable(provider):
            spec = provider()
    spec = spec or {}
    if not isinstance(spec, Mapping):
        raise TypeError("memory_spec must be a mapping")

    element_bytes = torch.tensor([], dtype=dtype).element_size()

    kv = spec.get("kv", {})
    if kv is None:
        kv = {}
    if not isinstance(kv, Mapping):
        raise ValueError("memory spec 'kv' must be a mapping")
    layers = kv.get("layers", _get(model_or_config, "num_hidden_layers"))
    heads = kv.get("num_kv_heads", _get(model_or_config, "num_key_value_heads"))
    head_dim = kv.get("head_dim", _get(model_or_config, "head_dim"))

    # Some configs expose hidden_size and attention heads instead of head_dim.
    if head_dim is None:
        hidden = _get(model_or_config, "hidden_size")
        attention_heads = _get(model_or_config, "num_attention_heads")
        if hidden and attention_heads:
            head_dim = hidden // attention_heads

    kv_element_bytes = int(kv.get("bytes_per_element", element_bytes))
    if layers is None or heads is None or head_dim is None:
        kv_bytes = 0
    else:
        kv_bytes = (
            2
            * int(layers)
            * int(heads)
            * int(head_dim)
            * kv_element_bytes
            * batch_size
            * (prompt_tokens + output_tokens)
        )

    state_bytes, state_accounted = _state_bytes(spec, batch_size, element_bytes)
    total = kv_bytes + state_bytes
    return MemoryEstimate(
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        kv_bytes=kv_bytes,
        state_bytes=state_bytes,
        total_bytes=total,
        state_accounted=state_accounted,
    )


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 0:
        raise ValueError("num_bytes must be >= 0")
    gib = num_bytes / (1024 ** 3)
    gb = num_bytes / (1000 ** 3)
    return f"{num_bytes:,} bytes | {gb:.4f} GB | {gib:.4f} GiB"


def print_estimate(estimate: MemoryEstimate) -> None:
    print(f"Prompt tokens:  {estimate.prompt_tokens}")
    print(f"Output tokens:  {estimate.output_tokens}")
    print(f"KV payload:     {format_bytes(estimate.kv_bytes)}")
    if estimate.state_accounted:
        print(f"Other state:    {format_bytes(estimate.state_bytes)}")
    else:
        print(
            "Other state:    not estimated "
            "(model did not declare recurrent/convolution state)"
        )
    suffix = "" if estimate.state_accounted else " [other state not included]"
    print(f"Total estimate: {format_bytes(estimate.total_bytes)}{suffix}")
