
"""Nerona interactive entry point.

Model plugins live in nerona/models/*.py. Each plugin should expose:
    MODEL_ID = "org/repository"
    MODEL_CLASS = SomeTorchModule

MODEL_CLASS must implement:
    @classmethod
    from_pretrained(snapshot_dir, device=..., dtype=...)
and either:
    forward(input_ids) -> logits / {"logits": ...} / object.logits
or:
    nerona_step(input_ids, state=None) -> (logits, new_state)

Optional plugin hooks:
    supports_thinking = True
    model.format_prompt(prompt, enable_thinking=bool) -> str
    model.nerona_memory_spec() -> dict

No Transformers dependency. Checkpoint/tokenizer discovery uses the local HF
Hub cache; the actual model implementation remains in its architecture module.
"""
from __future__ import annotations

import contextlib
import importlib
import inspect
import pkgutil
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch

from engine.cache.runtime import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RADIX_CACHE_CAPACITY,
    CacheConfig,
    CacheRuntime,
)
from engine.generation import generate_stream
from engine.loader import find_cached_checkpoints, read_config, resolve_snapshot
from engine.memory import (
    GPU_MEMORY_UTILIZATION_DEFAULT,
    GPU_MEMORY_UTILIZATION_MAX,
    GPU_MEMORY_UTILIZATION_MIN,
    GpuMemoryBudget,
    estimate_memory,
    format_bytes,
    get_gpu_memory_budget,
    print_estimate,
)
from engine.tokenizer import NeronaTokenizer

MODEL_PACKAGE = "models"
DEFAULT_DTYPE = torch.float16
GPU_MEMORY_UTILIZATION_PROMPT = (
    f"GPU memory utilization ({GPU_MEMORY_UTILIZATION_MIN}-"
    f"{GPU_MEMORY_UTILIZATION_MAX}%) "
    f"[default: {GPU_MEMORY_UTILIZATION_DEFAULT}]:"
)


@dataclass
class ModelPlugin:
    model_id: str
    module: ModuleType
    model_class: type[torch.nn.Module]
    supports_thinking: bool


def _discover_model_class(module: ModuleType) -> type[torch.nn.Module] | None:
    declared = getattr(module, "MODEL_CLASS", None)
    if declared is not None:
        if not inspect.isclass(declared) or not issubclass(declared, torch.nn.Module):
            raise TypeError(f"{module.__name__}.MODEL_CLASS must be a torch.nn.Module class")
        return declared

    candidates = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if (
            obj.__module__ == module.__name__
            and issubclass(obj, torch.nn.Module)
            and callable(getattr(obj, "from_pretrained", None))
        ):
            candidates.append(obj)

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f"{module.__name__} has multiple candidate model classes; "
            "export MODEL_CLASS explicitly."
        )
    return None


def discover_plugins() -> dict[str, ModelPlugin]:
    package = importlib.import_module(MODEL_PACKAGE)
    plugins: dict[str, ModelPlugin] = {}
    package_paths = getattr(package, "__path__", None)
    if not package_paths:
        return plugins

    for item in pkgutil.iter_modules(package_paths):
        if item.name.startswith("_"):
            continue
        module = importlib.import_module(f"{MODEL_PACKAGE}.{item.name}")
        model_class = _discover_model_class(module)
        if model_class is None:
            continue

        model_id = getattr(module, "MODEL_ID", None)
        if not model_id:
            # Keep plugin registration independent of the selected checkpoint.
            # Model files should declare MODEL_ID to avoid ambiguous matching.
            continue
        if not isinstance(model_id, str):
            raise TypeError(f"{module.__name__}.MODEL_ID must be a string")
        if model_id in plugins:
            other = plugins[model_id].module.__name__
            raise RuntimeError(
                f"Duplicate MODEL_ID {model_id!r} in {module.__name__} and {other}"
            )

        supports_thinking = bool(
            getattr(module, "supports_thinking", False)
            or getattr(model_class, "supports_thinking", False)
        )
        plugins[model_id] = ModelPlugin(
            model_id=model_id,
            module=module,
            model_class=model_class,
            supports_thinking=supports_thinking,
        )
    return plugins


def _choose_model(
    plugins: dict[str, ModelPlugin],
    cached_ids: set[str],
) -> ModelPlugin:
    model_ids = sorted(plugins)
    print("Implemented models:")
    for index, model_id in enumerate(model_ids, start=1):
        status = "cached" if model_id in cached_ids else "not found in local HF cache"
        print(f"  [{index}] {model_id} ({status})")

    while True:
        choice = input("Select model (number or model ID): ").strip()
        if choice.isdigit():
            number = int(choice)
            if 1 <= number <= len(model_ids):
                return plugins[model_ids[number - 1]]
        elif choice in plugins:
            return plugins[choice]
        print("Invalid selection. Enter one of the listed numbers or model IDs.")


def _ask_nonempty_text(label: str) -> str:
    while True:
        value = input(label)
        if value.strip():
            return value
        print("Please enter a non-empty value.")


def _ask_yes_no(label: str) -> bool:
    while True:
        value = input(label).strip().lower()
        if value in ("y", "yes"):
            return True
        if value in ("", "n", "no"):
            return False
        print("Please answer yes or no.")


def _ask_positive_int(label: str, *, default: int | None = None) -> int:
    while True:
        value = input(label).strip()
        if value == "" and default is not None:
            return default
        try:
            number = int(value)
        except ValueError:
            print("Please enter a positive integer.")
            continue
        if number <= 0:
            print("Please enter a positive integer.")
            continue
        return number


def _ask_cache_config() -> CacheConfig:
    paged = _ask_yes_no("Enable PagedAttention? [y/N]: ")
    block_size = DEFAULT_BLOCK_SIZE
    if paged:
        block_size = _ask_positive_int(
            f"PagedAttention block size [default: {DEFAULT_BLOCK_SIZE}]: ",
            default=DEFAULT_BLOCK_SIZE,
        )
    radix = _ask_yes_no("Enable RadixAttention? [y/N]: ")
    radix_capacity = DEFAULT_RADIX_CACHE_CAPACITY
    if radix:
        radix_capacity = _ask_positive_int(
            "RadixAttention cache capacity in tokens "
            f"[default: {DEFAULT_RADIX_CACHE_CAPACITY}]: ",
            default=DEFAULT_RADIX_CACHE_CAPACITY,
        )
    return CacheConfig(
        enable_paged_attention=paged,
        enable_radix_attention=radix,
        block_size=block_size,
        radix_cache_capacity=radix_capacity,
    )


def _format_cache_config(config: CacheConfig) -> str:
    paged = (
        f"enabled (block size {config.block_size})"
        if config.enable_paged_attention
        else "disabled"
    )
    radix = (
        f"enabled (capacity {config.radix_cache_capacity} tokens, "
        f"policy {config.radix_eviction_policy})"
        if config.enable_radix_attention
        else "disabled"
    )
    return f"Cache configuration: PagedAttention: {paged}; RadixAttention: {radix}"


def _ask_gpu_memory_utilization() -> int:
    while True:
        value = input(GPU_MEMORY_UTILIZATION_PROMPT).strip()
        if value == "":
            return GPU_MEMORY_UTILIZATION_DEFAULT
        if not (value.isascii() and value.isdigit()):
            print(
                f"Please enter an integer between {GPU_MEMORY_UTILIZATION_MIN} "
                f"and {GPU_MEMORY_UTILIZATION_MAX}."
            )
            continue
        percent = int(value)
        if GPU_MEMORY_UTILIZATION_MIN <= percent <= GPU_MEMORY_UTILIZATION_MAX:
            return percent
        print(
            f"Please enter an integer between {GPU_MEMORY_UTILIZATION_MIN} "
            f"and {GPU_MEMORY_UTILIZATION_MAX}."
        )


def _print_gpu_memory_budget(budget: GpuMemoryBudget) -> None:
    print(f"GPU memory utilization: {budget.utilization_percent}%")
    print(f"GPU total VRAM: {format_bytes(budget.total_bytes)}")
    print(f"GPU memory occupied: {format_bytes(budget.occupied_bytes)}")
    print(f"GPU memory budget: {format_bytes(budget.budget_bytes)}")
    print(f"GPU memory available: {format_bytes(budget.available_bytes)}")


def _model_memory_bytes(model: torch.nn.Module) -> int:
    total = sum(
        tensor.numel() * tensor.element_size() for tensor in model.parameters()
    )
    total += sum(
        tensor.numel() * tensor.element_size() for tensor in model.buffers()
    )
    return total


def _collect_token_ids(value: Any, target: set[int]) -> None:
    if value is None:
        return
    if isinstance(value, int):
        target.add(int(value))
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            if isinstance(item, int):
                target.add(int(item))
        return


def _config_eos_ids(config: dict[str, Any]) -> set[int]:
    ids: set[int] = set()
    _collect_token_ids(config.get("eos_token_id"), ids)
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        _collect_token_ids(text_config.get("eos_token_id"), ids)
    return ids


def _format_prompt_for(
    model: torch.nn.Module,
    plugin: ModelPlugin,
    prompt: str,
    thinking: bool,
) -> str:
    formatter = getattr(model, "format_prompt", None)
    if not callable(formatter):
        formatter = getattr(plugin.model_class, "format_prompt", None)
    if not callable(formatter):
        return prompt

    if plugin.supports_thinking:
        return formatter(prompt, enable_thinking=thinking)

    try:
        params = inspect.signature(formatter).parameters
        accepts_thinking = "enable_thinking" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_thinking = False
    if accepts_thinking:
        return formatter(prompt, enable_thinking=False)
    return formatter(prompt)


def _cuda_description(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return f"{device} ({torch.cuda.get_device_name(index)})"
    return str(device)


def main() -> int:
    try:
        plugins = discover_plugins()
        if not plugins:
            print(
                "No implemented models found. Add a plugin module with MODEL_ID and "
                "MODEL_CLASS under models/.",
                file=sys.stderr,
            )
            return 1

        cached = find_cached_checkpoints()
        cached_ids = {checkpoint.model_id for checkpoint in cached}
        plugin = _choose_model(plugins, cached_ids)
        cache_config = _ask_cache_config()
        print(_format_cache_config(cache_config))
        utilization_percent = _ask_gpu_memory_utilization()

        snapshot = resolve_snapshot(plugin.model_id)
        config = read_config(snapshot)
        tokenizer = NeronaTokenizer.from_snapshot(snapshot)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_budget: GpuMemoryBudget | None = None
        if device.type == "cuda":
            gpu_budget = get_gpu_memory_budget(device, utilization_percent)
            _print_gpu_memory_budget(gpu_budget)
            if gpu_budget.available_bytes <= 0:
                print(
                    f"Error: requested GPU memory utilization "
                    f"{utilization_percent}% provides a budget of "
                    f"{format_bytes(gpu_budget.budget_bytes)}, but "
                    f"{format_bytes(gpu_budget.occupied_bytes)} is already occupied; "
                    "no memory remains for the model.",
                    file=sys.stderr,
                )
                return 1
        else:
            print(
                f"GPU memory utilization: {utilization_percent}% "
                "(skipped: CUDA is not available)"
            )

        print(
            f"Loading {plugin.model_id} from {snapshot} "
            f"on {_cuda_description(device)} with dtype {DEFAULT_DTYPE}..."
        )
        try:
            load_kwargs = (
                {"max_memory_bytes": gpu_budget.available_bytes}
                if gpu_budget is not None
                else {}
            )
            model = plugin.model_class.from_pretrained(
                snapshot, device=device, dtype=DEFAULT_DTYPE, **load_kwargs
            )
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            if gpu_budget is not None:
                print(
                    f"Error: requested GPU memory utilization "
                    f"{utilization_percent}% cannot accommodate model loading: {exc}",
                    file=sys.stderr,
                )
            else:
                print(f"Error: model loading ran out of memory: {exc}", file=sys.stderr)
            return 1

        runtime = CacheRuntime(cache_config)
        stream = None
        try:
            runtime.attach(model)
            prompt = _ask_nonempty_text("Prompt: ")
            thinking = False
            if plugin.supports_thinking:
                thinking = _ask_yes_no("Enable thinking? [y/N]: ")
            else:
                print("Thinking mode: not supported by this model.")
            max_new_tokens = _ask_positive_int("Max output tokens: ")

            formatted_prompt = _format_prompt_for(model, plugin, prompt, thinking)
            prompt_ids = tokenizer.encode(formatted_prompt)
            prompt_tokens = len(prompt_ids)

            print(f"Device: {_cuda_description(device)}")
            print(f"Thinking: {'enabled' if thinking else 'disabled'}")
            print(_format_cache_config(cache_config))
            weight_bytes = sum(
                path.stat().st_size for path in snapshot.glob("*.safetensors") if path.is_file()
            )
            print(f"Checkpoint weights: {format_bytes(weight_bytes)}")

            memory_spec = None
            memory_spec_fn = getattr(model, "nerona_memory_spec", None)
            if callable(memory_spec_fn):
                memory_spec = memory_spec_fn()
            estimate_target = getattr(model, "config", None) or config
            estimate = estimate_memory(
                estimate_target,
                prompt_tokens=prompt_tokens,
                output_tokens=max_new_tokens,
                dtype=DEFAULT_DTYPE,
                memory_spec=memory_spec,
            )
            print_estimate(estimate)

            if gpu_budget is not None:
                model_weight_bytes = _model_memory_bytes(model)
                required_bytes = model_weight_bytes + estimate.total_bytes
                if required_bytes > gpu_budget.available_bytes:
                    print(
                        f"Error: requested GPU memory utilization "
                        f"{utilization_percent}% cannot accommodate the model and "
                        f"workload: model weights {format_bytes(model_weight_bytes)} + "
                        f"workload {format_bytes(estimate.total_bytes)} = "
                        f"{format_bytes(required_bytes)}, but only "
                        f"{format_bytes(gpu_budget.available_bytes)} is available after "
                        f"{format_bytes(gpu_budget.occupied_bytes)} already occupied "
                        f"under the {utilization_percent}% budget.",
                        file=sys.stderr,
                    )
                    return 1
                print(
                    f"GPU memory check: model {format_bytes(model_weight_bytes)} + "
                    f"workload {format_bytes(estimate.total_bytes)} = "
                    f"{format_bytes(required_bytes)} <= "
                    f"{format_bytes(gpu_budget.available_bytes)} available "
                    f"at {utilization_percent}%"
                )

            eos_ids = _config_eos_ids(config)
            if tokenizer.eos_token_id is not None:
                eos_ids.add(int(tokenizer.eos_token_id))
            stream = generate_stream(
                model,
                tokenizer,
                formatted_prompt,
                max_new_tokens=max_new_tokens,
                device=device,
                eos_token_id=eos_ids or None,
                cache_runtime=runtime,
            )

            print("\nResponse:")
            wrote_text = False
            for chunk in stream:
                print(chunk, end="", flush=True)
                wrote_text = True
            result = stream.result
            if result is None:
                raise RuntimeError("Generation stream ended without a final result")
            if wrote_text:
                print()
            else:
                print("(empty response)")
            print(
                f"\nPrompt tokens: {result.prompt_tokens} | "
                f"Generated tokens: {result.generated_tokens} | "
                f"Finish reason: {result.finish_reason}"
            )
            return 0
        finally:
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
            runtime.close()
    except (KeyboardInterrupt, EOFError):
        print("\nInput cancelled.", file=sys.stderr)
        return 130
    except torch.cuda.OutOfMemoryError as exc:
        print(
            f"Error: GPU ran out of memory during inference: {exc}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level CLI error reporting
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
