"""OpenAI-compatible inference service and HTTP routes for Nerona.

All HTTP/API behavior lives in this module. Model loading, tokenization and
generation are delegated to the existing Nerona engine and model plugins.
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import inspect
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import torch
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from engine.cache.runtime import CacheConfig, CacheRuntime
from engine.generation import generate_stream
from engine.loader import read_config, resolve_snapshot
from engine.memory import (
    GPU_MEMORY_UTILIZATION_DEFAULT,
    GPU_MEMORY_UTILIZATION_MAX,
    GPU_MEMORY_UTILIZATION_MIN,
    GpuMemoryBudget,
    estimate_memory,
    get_gpu_memory_budget,
)
from engine.tokenizer import NeronaTokenizer
from server.schemas import (
    ChatCompletionRequest,
    ChatContentPart,
    ChatMessage,
    CompletionRequest,
    HealthResponse,
    ModelInfo,
    ModelList,
    Usage,
)

logger = logging.getLogger("nerona.server")

DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_MIN_NEW_TOKENS = 0
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 50


class OpenAIAPIError(Exception):
    """An error that is rendered as an OpenAI-compatible JSON response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.param = param
        self.code = code


@dataclass(frozen=True)
class LoadedModel:
    model_id: str
    plugin: Any
    model: torch.nn.Module
    tokenizer: Any
    snapshot: Path
    config: dict[str, Any]
    device: torch.device
    dtype: torch.dtype
    weight_bytes: int
    budget: GpuMemoryBudget | None
    runtime: CacheRuntime | None = None


@dataclass(frozen=True)
class PreparedRequest:
    handle: LoadedModel
    prompt: str
    prompt_tokens: int
    max_new_tokens: int
    min_new_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    seed: int | None
    stop: tuple[str, ...]
    eos_token_ids: frozenset[int]


@dataclass(frozen=True)
class GenerationOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class LockLease:
    """Idempotent cross-thread lease around a ``threading.Lock``.

    A streaming response is prepared in a worker thread and cleaned up on the
    event-loop thread, so the underlying lock must not require owner-thread
    release (unlike ``threading.RLock``).
    """

    def __init__(self, lock: threading.Lock) -> None:
        self.lock = lock
        self._guard = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._guard:
            if self._released:
                return
            self._released = True
            self.lock.release()


def _validate_utilization(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("GPU memory utilization must be an integer")
    if not GPU_MEMORY_UTILIZATION_MIN <= value <= GPU_MEMORY_UTILIZATION_MAX:
        raise ValueError(
            "GPU memory utilization must be between "
            f"{GPU_MEMORY_UTILIZATION_MIN} and {GPU_MEMORY_UTILIZATION_MAX}"
        )
    return value


def _validate_min_new_tokens(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("min_new_tokens must be an integer")
    if value < 0:
        raise ValueError("min_new_tokens must be >= 0")
    return value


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


def _eos_token_ids(handle: LoadedModel) -> frozenset[int]:
    ids: set[int] = set()
    for config in (handle.config, getattr(handle.model, "config", None)):
        if isinstance(config, Mapping):
            _collect_token_ids(config.get("eos_token_id"), ids)
            text_config = config.get("text_config")
            if isinstance(text_config, Mapping):
                _collect_token_ids(text_config.get("eos_token_id"), ids)
        else:
            _collect_token_ids(getattr(config, "eos_token_id", None), ids)
    _collect_token_ids(getattr(handle.tokenizer, "eos_token_id", None), ids)
    return frozenset(ids)


def _formatter_for(handle: LoadedModel):
    formatter = getattr(handle.model, "format_prompt", None)
    if not callable(formatter):
        formatter = getattr(handle.plugin.model_class, "format_prompt", None)
    return formatter if callable(formatter) else None


def _accepts_enable_thinking(formatter) -> bool:
    try:
        params = inspect.signature(formatter).parameters
    except (TypeError, ValueError):
        return False
    return "enable_thinking" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _supports_thinking(handle: LoadedModel) -> bool:
    return bool(
        getattr(handle.plugin, "supports_thinking", False)
        or getattr(handle.plugin.model_class, "supports_thinking", False)
    )


def _format_single_prompt(
    handle: LoadedModel,
    text: str,
    *,
    enable_thinking: bool,
) -> str:
    formatter = _formatter_for(handle)
    if formatter is None:
        return text
    if _accepts_enable_thinking(formatter):
        return formatter(
            text,
            enable_thinking=enable_thinking if _supports_thinking(handle) else False,
        )
    return formatter(text)


def _message_text(message: ChatMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if content is None:
        raise OpenAIAPIError(
            "message content must be a string or a list of text parts",
            param="messages",
            code="invalid_message_content",
        )
    pieces: list[str] = []
    for part in content:
        if not isinstance(part, ChatContentPart):
            raise OpenAIAPIError(
                "invalid message content part",
                param="messages",
                code="invalid_message_content",
            )
        if part.type != "text":
            raise OpenAIAPIError(
                f"content part type {part.type!r} is not supported",
                param="messages",
                code="unsupported_content_type",
            )
        if part.text is None:
            raise OpenAIAPIError(
                "text content parts must include a text field",
                param="messages",
                code="invalid_message_content",
            )
        pieces.append(part.text)
    return "".join(pieces)


def _chatml_message(role: str, text: str, *, trim: bool = False) -> str:
    normalized = "system" if role == "developer" else role
    if trim:
        text = text.strip()
    return f"<|im_start|>{normalized}\n{text}<|im_end|>\n"


def _prompt_profile(handle: LoadedModel) -> str:
    """Identify which cached chat-template family a model uses."""
    plugin_class = getattr(handle.plugin, "model_class", None)
    class_names = {
        getattr(plugin_class, "__name__", ""),
        type(handle.model).__name__,
    }
    if "Lfm2ForCausalLM" in class_names or handle.model_id == "LiquidAI/LFM2.5-350M":
        return "lfm2"
    if "Qwen35ForCausalLM" in class_names or handle.model_id == "Qwen/Qwen3.5-0.8B":
        return "qwen35"
    if (
        "Qwen3MoeForCausalLM" in class_names
        or handle.model_id == "huihui-ai/Huihui-MoE-0.8B-2E"
    ):
        return "huihui"
    return "chatml"


def _assistant_prefix(handle: LoadedModel, *, enable_thinking: bool) -> str:
    template = _format_single_prompt(
        handle, "", enable_thinking=enable_thinking
    )
    marker = "<|im_end|>\n"
    index = template.find(marker)
    if index >= 0:
        return template[index + len(marker) :]
    return "<|im_start|>assistant\n"


def _message_text_field(message: ChatMessage, *names: str) -> str | None:
    for name in names:
        value = getattr(message, name, None)
        if isinstance(value, str):
            return value
    return None


def _split_qwen_thinking(content: str) -> tuple[str, str]:
    before, _, after = content.partition("</think>")
    reasoning = before.rstrip("\n").split("<think>")[-1].lstrip("\n")
    return reasoning, after.lstrip("\n")


def _format_qwen35_turns(
    messages: Sequence[tuple[str, str, ChatMessage]],
    *,
    last_query_index: int,
) -> str:
    parts: list[str] = []
    for index, (role, text, message) in enumerate(messages):
        if role == "assistant":
            content = text.strip()
            reasoning = _message_text_field(message, "reasoning_content")
            if reasoning is None:
                if "</think>" in content:
                    reasoning, content = _split_qwen_thinking(content)
                else:
                    reasoning = ""
            if index > last_query_index:
                parts.append(
                    f"<|im_start|>assistant\n<think>\n{reasoning.strip()}\n"
                    f"</think>\n\n{content}<|im_end|>\n"
                )
            else:
                parts.append(
                    f"<|im_start|>assistant\n{content}<|im_end|>\n"
                )
        else:
            parts.append(_chatml_message(role, text, trim=True))
    return "".join(parts)


def _first_truthy(values: Sequence[str | None]) -> str:
    for value in values:
        if value:
            return value
    return ""


def _format_lfm2_turns(
    messages: Sequence[tuple[str, str, ChatMessage]],
) -> str:
    remaining = list(messages)
    prefix = ""
    if remaining and remaining[0][0] == "system":
        _, system_text, _ = remaining.pop(0)
        if system_text:
            prefix = _chatml_message("system", system_text)
    last_assistant_index = -1
    for index, (role, _, _) in enumerate(remaining):
        if role == "assistant":
            last_assistant_index = index
    parts = [prefix]
    for index, (role, text, message) in enumerate(remaining):
        if role != "assistant":
            parts.append(_chatml_message(role, text))
            continue
        keep_thinking = index == last_assistant_index
        reasoning = _first_truthy(
            (
                _message_text_field(message, "thinking"),
                _message_text_field(message, "reasoning"),
                _message_text_field(message, "reasoning_content"),
            )
        )
        content = text
        think_prefix = ""
        if reasoning and keep_thinking:
            think_prefix = f"<think>{reasoning}</think>"
        if not keep_thinking and "</think>" in content:
            content = content.split("</think>")[-1].strip()
        parts.append(
            f"<|im_start|>assistant\n{think_prefix}{content}<|im_end|>\n"
        )
    return "".join(parts)


def _format_huihui_turns(
    messages: Sequence[tuple[str, str, ChatMessage]],
    *,
    last_query_index: int,
) -> str:
    parts: list[str] = []
    for index, (role, text, message) in enumerate(messages):
        if role == "system" and index == 0:
            parts.append(_chatml_message("system", text))
            continue
        if role != "assistant":
            parts.append(_chatml_message(role, text))
            continue
        content = text
        reasoning = _message_text_field(message, "reasoning_content")
        if reasoning is None:
            if "</think>" in content:
                before, after = content.split("</think>", 1)
                content = after.lstrip("\n")
                reasoning = (
                    before.rstrip("\n").split("<think>")[-1].lstrip("\n")
                )
            else:
                reasoning = ""
        if index > last_query_index and (index == len(messages) - 1 or reasoning):
            reasoning_text = reasoning.strip("\n")
            content_text = content.lstrip("\n")
            parts.append(
                f"<|im_start|>assistant\n<think>\n{reasoning_text}\n"
                f"</think>\n\n{content_text}<|im_end|>\n"
            )
        else:
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
    return "".join(parts)


def format_chat_prompt(
    handle: LoadedModel,
    messages: Sequence[ChatMessage],
    *,
    enable_thinking: bool,
) -> str:
    """Build a multi-turn prompt while reusing each model's formatter.

    Previous turns follow the model's cached ChatML-family template (system
    handling, trimming and assistant thinking history), while the generation
    prompt for the final turn comes from the model plugin's ``format_prompt``.
    """
    if not messages:
        raise OpenAIAPIError("messages must not be empty", param="messages")

    texts: list[tuple[str, str, ChatMessage]] = []
    for message in messages:
        role = "system" if message.role == "developer" else message.role
        texts.append((role, _message_text(message), message))

    last_role, last_text, _ = texts[-1]
    last_query_index = max(
        (index for index, (role, _, _) in enumerate(texts) if role == "user"),
        default=len(texts) - 1,
    )

    def format_turns(turns) -> str:
        profile = _prompt_profile(handle)
        if profile == "qwen35":
            return _format_qwen35_turns(
                turns, last_query_index=last_query_index
            )
        if profile == "lfm2":
            return _format_lfm2_turns(turns)
        if profile == "huihui":
            return _format_huihui_turns(
                turns, last_query_index=last_query_index
            )
        return "".join(_chatml_message(role, text) for role, text, _ in turns)

    if last_role == "user":
        prefix = format_turns(texts[:-1])
        return prefix + _format_single_prompt(
            handle, last_text, enable_thinking=enable_thinking
        )

    # Continue after all supplied messages (including a final assistant turn
    # or a system-only conversation) using the model-specific assistant prefix.
    prefix = format_turns(texts)
    return prefix + _assistant_prefix(
        handle, enable_thinking=enable_thinking
    )


def _normalize_stop(stop: str | list[str] | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    values = [stop] if isinstance(stop, str) else list(stop)
    if len(values) > 4:
        raise OpenAIAPIError(
            "stop may contain at most 4 sequences",
            param="stop",
            code="invalid_stop",
        )
    result: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise OpenAIAPIError(
                "stop sequences must be non-empty strings",
                param="stop",
                code="invalid_stop",
            )
        if value not in result:
            result.append(value)
    return tuple(result)


def _requested_thinking(request: ChatCompletionRequest) -> bool:
    value: Any = request.enable_thinking
    kwargs = request.chat_template_kwargs or {}
    if value is None and "enable_thinking" in kwargs:
        value = kwargs["enable_thinking"]
    if value is None:
        value = False
    if not isinstance(value, bool):
        raise OpenAIAPIError(
            "enable_thinking must be a boolean",
            param="chat_template_kwargs.enable_thinking",
            code="invalid_request",
        )
    return value


@contextmanager
def _seed_generation(
    seed: int | None, device: torch.device
) -> Iterator[None]:
    if seed is None:
        yield
        return

    cpu_state = torch.get_rng_state()
    cuda_states = None
    if device.type == "cuda":
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class _CountingIncrementalDecoder:
    def __init__(self, decoder, token_ids: list[int]) -> None:
        self._decoder = decoder
        self._token_ids = token_ids

    def add(self, token_id: int) -> str:
        self._token_ids.append(int(token_id))
        return self._decoder.add(token_id)

    def flush(self) -> str:
        return self._decoder.flush()


class _CountingTokenizer:
    """Delegate to a tokenizer while recording accepted token IDs."""

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self.token_ids: list[int] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def incremental_decoder(self, **kwargs):
        return _CountingIncrementalDecoder(
            self._tokenizer.incremental_decoder(**kwargs),
            self.token_ids,
        )


class StopSequenceFilter:
    """Buffer decoded text just enough to suppress OpenAI stop strings."""

    def __init__(self, stop_sequences: Sequence[str]) -> None:
        self._stops = tuple(stop_sequences)
        self._max_len = max((len(stop) for stop in self._stops), default=0)
        self._pending = ""
        self.stopped = False

    def _find(self) -> tuple[int, str] | None:
        best: tuple[int, str] | None = None
        for stop in self._stops:
            index = self._pending.find(stop)
            if index < 0:
                continue
            if best is None or index < best[0]:
                best = (index, stop)
        return best

    def feed(self, text: str) -> tuple[str, bool]:
        if self.stopped or not text:
            return "", self.stopped
        if not self._stops:
            return text, False

        self._pending += text
        match = self._find()
        if match is not None:
            index, _ = match
            output = self._pending[:index]
            self._pending = ""
            self.stopped = True
            return output, True

        keep = self._max_len - 1
        if keep <= 0:
            output = self._pending
            self._pending = ""
            return output, False
        if len(self._pending) <= keep:
            return "", False
        output = self._pending[:-keep]
        self._pending = self._pending[-keep:]
        return output, False

    def finish(self) -> str:
        if self.stopped:
            return ""
        if not self._stops:
            return ""
        match = self._find()
        if match is not None:
            index, _ = match
            self._pending = self._pending[:index]
            self.stopped = True
        output = self._pending
        self._pending = ""
        return output


def _finish_reason(value: str) -> str:
    if value in ("eos", "stop"):
        return "stop"
    if value == "length":
        return "length"
    return value or "stop"


class GenerationRun:
    """Synchronous text iterator with a final ``GenerationOutput``."""

    def __init__(self, prepared: PreparedRequest) -> None:
        self.prepared = prepared
        self.result: GenerationOutput | None = None
        self._closed = False
        self._generator = self._run()

    def __iter__(self) -> GenerationRun:
        return self

    def __next__(self) -> str:
        return next(self._generator)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._generator.close()

    def _run(self) -> Iterator[str]:
        prepared = self.prepared
        handle = prepared.handle
        counting = _CountingTokenizer(handle.tokenizer)
        stop_filter = StopSequenceFilter(prepared.stop)
        stream = None
        try:
            with _seed_generation(prepared.seed, handle.device):
                stream = generate_stream(
                    handle.model,
                    counting,
                    prepared.prompt,
                    max_new_tokens=prepared.max_new_tokens,
                    min_new_tokens=prepared.min_new_tokens,
                    device=handle.device,
                    temperature=prepared.temperature,
                    top_k=prepared.top_k,
                    top_p=prepared.top_p,
                    eos_token_id=set(prepared.eos_token_ids) or None,
                    prompt_formatter=None,
                    use_cache=True,
                )
                for piece in stream:
                    text, stopped = stop_filter.feed(piece)
                    if text:
                        yield text
                    if stopped:
                        break
                else:
                    tail = stop_filter.finish()
                    if tail:
                        yield tail

                if stop_filter.stopped:
                    finish = "stop"
                    completion_tokens = len(counting.token_ids)
                    prompt_tokens = prepared.prompt_tokens
                else:
                    result = stream.result
                    if result is None:
                        raise RuntimeError(
                            "generation stream ended without a result"
                        )
                    finish = _finish_reason(result.finish_reason)
                    completion_tokens = result.generated_tokens
                    prompt_tokens = result.prompt_tokens

                self.result = GenerationOutput(
                    text="",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    finish_reason=finish,
                )
        finally:
            if stream is not None:
                stream.close()


class _StreamProducer:
    """Run a ``GenerationRun`` in a worker thread for an async consumer."""

    def __init__(
        self,
        run: GenerationRun,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.run = run
        self.loop = loop
        self.queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self.cancel_event = threading.Event()
        self._consumed = threading.Event()
        self.thread = threading.Thread(target=self._work, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _emit(self, kind: str, payload: Any) -> None:
        try:
            self.loop.call_soon_threadsafe(
                self.queue.put_nowait, (kind, payload)
            )
        except RuntimeError:
            pass  # event loop already closed during shutdown

    def _wait_for_consumer(self) -> bool:
        while not self.cancel_event.is_set():
            if self._consumed.wait(timeout=0.05):
                break
        self._consumed.clear()
        return not self.cancel_event.is_set()

    def _work(self) -> None:
        try:
            if self.cancel_event.is_set():
                self._emit("cancelled", None)
                return
            for chunk in self.run:
                if self.cancel_event.is_set():
                    self._emit("cancelled", None)
                    return
                self._emit("chunk", chunk)
                # Generate at most one chunk ahead of the SSE consumer.
                if not self._wait_for_consumer():
                    return
            if self.cancel_event.is_set():
                self._emit("cancelled", None)
            else:
                self._emit("done", None)
        except Exception as exc:  # noqa: BLE001 - propagated to the request task
            self._emit("error", exc)
        finally:
            try:
                self.run.close()
            except Exception:
                logger.exception("failed to close generation run")

    def cancel(self) -> None:
        self.cancel_event.set()
        self._consumed.set()

    def consume(self) -> None:
        self._consumed.set()

    def join(self) -> None:
        if self.thread.ident is not None:
            self.thread.join()


class NeronaModelManager:
    """Lazy, single-resident-model manager using Nerona plugin discovery."""

    def __init__(
        self,
        plugins: Mapping[str, Any],
        *,
        model_ids: Sequence[str] | None = None,
        default_model: str | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        gpu_memory_utilization: int = GPU_MEMORY_UTILIZATION_DEFAULT,
        min_new_tokens: int = DEFAULT_MIN_NEW_TOKENS,
        cache_config: CacheConfig | None = None,
        tokenizer_factory: Callable[[Path], Any] | None = None,
        snapshot_resolver: Callable[[str], Path] | None = None,
        config_reader: Callable[[Path], dict[str, Any]] | None = None,
    ) -> None:
        self.plugins = dict(plugins)
        if model_ids is None:
            selected = sorted(self.plugins)
        else:
            selected = list(model_ids)
        for model_id in selected:
            if model_id not in self.plugins:
                raise ValueError(f"model {model_id!r} was not discovered")
        self.model_ids = sorted(dict.fromkeys(selected))
        if not self.model_ids:
            raise ValueError("no Nerona model plugins are available")
        self.default_model = default_model or self.model_ids[0]
        if self.default_model not in self.model_ids:
            raise ValueError(
                f"default model {self.default_model!r} is not in the model list"
            )
        self.gpu_memory_utilization = _validate_utilization(gpu_memory_utilization)
        self.min_new_tokens = _validate_min_new_tokens(min_new_tokens)
        if cache_config is None:
            cache_config = CacheConfig()
        if not isinstance(cache_config, CacheConfig):
            raise TypeError("cache_config must be a CacheConfig or None")
        self.cache_config = cache_config
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False"
            )
        if dtype is None:
            self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        else:
            if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
                raise ValueError("dtype must be a floating-point torch.dtype")
            self.dtype = dtype
        self._tokenizer_factory = tokenizer_factory or NeronaTokenizer.from_snapshot
        self._snapshot_resolver = snapshot_resolver or resolve_snapshot
        self._config_reader = config_reader or read_config
        self.created = int(time.time())
        self.lock = threading.Lock()
        self._loaded: LoadedModel | None = None

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded.model_id if self._loaded is not None else None

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(id=model_id, created=self.created, owned_by="nerona")
            for model_id in self.model_ids
        ]

    def ensure_loaded(self, model_id: str) -> LoadedModel:
        """Load ``model_id`` while holding the model lock."""
        with self.lock:
            return self.ensure_loaded_locked(model_id)

    def ensure_loaded_locked(self, model_id: str) -> LoadedModel:
        """Load ``model_id``; callers must already hold ``self.lock``."""
        if model_id not in self.model_ids:
            raise OpenAIAPIError(
                f"The model {model_id!r} does not exist.",
                status_code=404,
                error_type="invalid_request_error",
                param="model",
                code="model_not_found",
            )
        if self._loaded is not None and self._loaded.model_id == model_id:
            return self._loaded
        self._unload_locked()

        plugin = self.plugins[model_id]
        try:
            snapshot = self._snapshot_resolver(model_id)
            config = self._config_reader(snapshot)
            tokenizer = self._tokenizer_factory(snapshot)
            budget = None
            if self.device.type == "cuda":
                budget = get_gpu_memory_budget(
                    self.device, self.gpu_memory_utilization
                )
                if budget.available_bytes <= 0:
                    raise OpenAIAPIError(
                        f"requested GPU memory utilization "
                        f"{self.gpu_memory_utilization}% leaves no room for model "
                        f"{model_id!r}",
                        status_code=503,
                        error_type="server_error",
                        param=None,
                        code="insufficient_gpu_memory",
                    )
            load_kwargs = (
                {"max_memory_bytes": budget.available_bytes}
                if budget is not None
                else {}
            )
            model = plugin.model_class.from_pretrained(
                snapshot,
                device=self.device,
                dtype=self.dtype,
                **load_kwargs,
            )
        except OpenAIAPIError:
            raise
        except FileNotFoundError as exc:
            raise OpenAIAPIError(
                f"model {model_id!r} is not available locally: {exc}",
                status_code=404,
                error_type="invalid_request_error",
                param="model",
                code="model_not_found",
            ) from exc
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            self._empty_cuda_cache()
            raise OpenAIAPIError(
                f"requested GPU memory utilization "
                f"{self.gpu_memory_utilization}% cannot accommodate model "
                f"{model_id!r}: {exc}",
                status_code=503,
                error_type="server_error",
                param=None,
                code="insufficient_gpu_memory",
            ) from exc
        except Exception as exc:
            self._empty_cuda_cache()
            raise OpenAIAPIError(
                f"failed to load model {model_id!r}: {exc}",
                status_code=500,
                error_type="server_error",
                param=None,
                code="model_load_failed",
            ) from exc

        runtime = CacheRuntime(self.cache_config)
        try:
            runtime.attach(model)
        except Exception as exc:
            with contextlib.suppress(Exception):
                runtime.close()
            self._empty_cuda_cache()
            raise OpenAIAPIError(
                f"failed to initialize cache runtime for model {model_id!r}: {exc}",
                status_code=500,
                error_type="server_error",
                param=None,
                code="model_load_failed",
            ) from exc

        loaded = LoadedModel(
            model_id=model_id,
            plugin=plugin,
            model=model,
            tokenizer=tokenizer,
            snapshot=Path(snapshot),
            config=config,
            device=self.device,
            dtype=self.dtype,
            weight_bytes=_model_memory_bytes(model),
            budget=budget,
            runtime=runtime,
        )
        self._loaded = loaded
        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                logger.debug("failed to reset CUDA peak stats", exc_info=True)
        logger.info(
            "loaded model %s on %s (%s bytes)",
            model_id,
            self.device,
            f"{loaded.weight_bytes:,}",
        )
        return loaded

    def _unload_locked(self) -> None:
        if self._loaded is None:
            return
        loaded = self._loaded
        logger.info("unloading model %s", loaded.model_id)
        self._loaded = None
        runtime = getattr(loaded, "runtime", None)
        if runtime is not None:
            runtime.close()
        gc.collect()
        self._empty_cuda_cache()

    def diagnostics(self) -> dict[str, Any]:
        loaded = self._loaded
        runtime = getattr(loaded, "runtime", None) if loaded is not None else None
        payload: dict[str, Any] = {
            "cache_config": self.cache_config.to_dict(),
            "cache_mode": self.cache_config.mode,
            "loaded_model": loaded.model_id if loaded is not None else None,
            "runtime": runtime.stats() if runtime is not None else None,
        }
        if loaded is not None and torch.cuda.is_available():
            try:
                device = loaded.device
                index = (
                    device.index
                    if device.index is not None
                    else torch.cuda.current_device()
                )
                payload["gpu_memory"] = {
                    "device": int(index),
                    "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                    "reserved_bytes": int(torch.cuda.memory_reserved(index)),
                    "peak_allocated_bytes": int(
                        torch.cuda.max_memory_allocated(index)
                    ),
                    "peak_reserved_bytes": int(
                        torch.cuda.max_memory_reserved(index)
                    ),
                }
            except Exception:
                logger.debug("failed to collect CUDA memory stats", exc_info=True)
        return payload

    def unload(self) -> None:
        with self.lock:
            self._unload_locked()

    def close(self) -> None:
        self.unload()

    def _empty_cuda_cache(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                logger.debug("CUDA cache cleanup failed", exc_info=True)


class OpenAIService:
    def __init__(
        self,
        manager: NeronaModelManager,
        *,
        min_new_tokens: int | None = None,
    ) -> None:
        self.manager = manager
        self._min_new_tokens_override = (
            None
            if min_new_tokens is None
            else _validate_min_new_tokens(min_new_tokens)
        )

    @property
    def min_new_tokens(self) -> int:
        if self._min_new_tokens_override is not None:
            return self._min_new_tokens_override
        return _validate_min_new_tokens(
            getattr(self.manager, "min_new_tokens", DEFAULT_MIN_NEW_TOKENS)
        )

    def _validate_request_min_tokens(self, max_new_tokens: int) -> int:
        min_new_tokens = self.min_new_tokens
        if min_new_tokens > max_new_tokens:
            raise OpenAIAPIError(
                f"min_new_tokens ({min_new_tokens}) must not exceed the "
                f"request's maximum completion tokens ({max_new_tokens})",
                param="min_new_tokens",
                code="invalid_min_new_tokens",
            )
        return min_new_tokens

    def list_models(self) -> list[ModelInfo]:
        return self.manager.list_models()

    def diagnostics(self) -> dict[str, Any]:
        return self.manager.diagnostics()

    def acquire(self) -> LockLease:
        self.manager.lock.acquire()
        return LockLease(self.manager.lock)

    async def acquire_async(self) -> LockLease:
        """Wait for the model lock without occupying a worker thread."""
        while not self.manager.lock.acquire(blocking=False):
            await anyio.sleep(0.01)
        return LockLease(self.manager.lock)

    def prepare_chat(self, request: ChatCompletionRequest) -> PreparedRequest:
        max_new_tokens = request.output_tokens
        min_new_tokens = self._validate_request_min_tokens(max_new_tokens)
        stop = _normalize_stop(request.stop)
        requested_thinking = _requested_thinking(request)
        handle = self.manager.ensure_loaded_locked(request.model)
        thinking = requested_thinking and _supports_thinking(handle)
        prompt = format_chat_prompt(
            handle, request.messages, enable_thinking=thinking
        )
        return self._prepare(
            handle,
            prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            seed=request.seed,
            stop=stop,
        )

    def prepare_completions(
        self, request: CompletionRequest
    ) -> list[PreparedRequest]:
        prompts = (
            [request.prompt]
            if isinstance(request.prompt, str)
            else list(request.prompt)
        )
        if not prompts:
            raise OpenAIAPIError(
                "prompt must not be empty",
                param="prompt",
                code="invalid_prompt",
            )
        if any(not isinstance(prompt, str) or not prompt for prompt in prompts):
            raise OpenAIAPIError(
                "prompts must be non-empty strings",
                param="prompt",
                code="invalid_prompt",
            )
        max_new_tokens = request.output_tokens
        min_new_tokens = self._validate_request_min_tokens(max_new_tokens)
        stop = _normalize_stop(request.stop)
        handle = self.manager.ensure_loaded_locked(request.model)
        return [
            self._prepare(
                handle,
                prompt,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                seed=request.seed,
                stop=stop,
            )
            for prompt in prompts
        ]

    def _prepare(
        self,
        handle: LoadedModel,
        prompt: str,
        *,
        max_new_tokens: int,
        min_new_tokens: int,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        seed: int | None,
        stop: tuple[str, ...],
    ) -> PreparedRequest:
        min_new_tokens = _validate_min_new_tokens(min_new_tokens)
        if min_new_tokens > max_new_tokens:
            raise OpenAIAPIError(
                f"min_new_tokens ({min_new_tokens}) must not exceed the "
                f"request's maximum completion tokens ({max_new_tokens})",
                param="min_new_tokens",
                code="invalid_min_new_tokens",
            )
        prompt_tokens = len(handle.tokenizer.encode(prompt))
        if prompt_tokens <= 0:
            raise OpenAIAPIError(
                "the formatted prompt is empty",
                param="prompt",
                code="invalid_prompt",
            )
        if handle.budget is not None:
            spec = None
            provider = getattr(handle.model, "nerona_memory_spec", None)
            if callable(provider):
                spec = provider()
            estimate_target = getattr(handle.model, "config", None) or handle.config
            try:
                estimate = estimate_memory(
                    estimate_target,
                    prompt_tokens=prompt_tokens,
                    output_tokens=max_new_tokens,
                    dtype=handle.dtype,
                    memory_spec=spec,
                )
            except Exception as exc:
                raise OpenAIAPIError(
                    f"failed to estimate request memory: {exc}",
                    status_code=500,
                    error_type="server_error",
                    code="memory_estimation_failed",
                ) from exc
            required = handle.weight_bytes + estimate.total_bytes
            if required > handle.budget.available_bytes:
                raise OpenAIAPIError(
                    f"requested prompt/output workload requires "
                    f"{required:,} bytes of GPU memory, but only "
                    f"{handle.budget.available_bytes:,} bytes are available "
                    f"under the {self.manager.gpu_memory_utilization}% budget",
                    status_code=400,
                    error_type="invalid_request_error",
                    param="max_tokens",
                    code="context_length_exceeded",
                )

        resolved_top_k = None if top_k is None or top_k < 0 else top_k
        return PreparedRequest(
            handle=handle,
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=DEFAULT_TEMPERATURE if temperature is None else temperature,
            top_p=DEFAULT_TOP_P if top_p is None else top_p,
            top_k=DEFAULT_TOP_K if top_k is None else resolved_top_k,
            seed=seed,
            stop=stop,
            eos_token_ids=_eos_token_ids(handle),
        )

    def complete(self, prepared: PreparedRequest) -> GenerationOutput:
        run = GenerationRun(prepared)
        try:
            chunks = list(run)
        finally:
            run.close()
        if run.result is None:
            raise OpenAIAPIError(
                "generation ended without a result",
                status_code=500,
                error_type="server_error",
                code="generation_failed",
            )
        return GenerationOutput(
            text="".join(chunks),
            prompt_tokens=run.result.prompt_tokens,
            completion_tokens=run.result.completion_tokens,
            finish_reason=run.result.finish_reason,
        )

    def complete_many(
        self, prepared: Sequence[PreparedRequest]
    ) -> list[GenerationOutput]:
        return [self.complete(item) for item in prepared]

    def open_stream(self, prepared: PreparedRequest) -> GenerationRun:
        return GenerationRun(prepared)


def _usage(output: GenerationOutput) -> Usage:
    return Usage(
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        total_tokens=output.prompt_tokens + output.completion_tokens,
    )


def _sse(payload: Mapping[str, Any]) -> str:
    return (
        f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
    )


def _sse_done() -> str:
    return "data: [DONE]\n\n"


def _completion_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def _chat_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    choices: list[dict[str, Any]],
    usage: Usage | None = None,
    include_usage: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if include_usage:
        payload["usage"] = usage.model_dump() if usage is not None else None
    return payload


def _completion_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    choices: list[dict[str, Any]],
    usage: Usage | None = None,
    include_usage: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if include_usage:
        payload["usage"] = usage.model_dump() if usage is not None else None
    return payload


def _chat_choice(
    *,
    index: int = 0,
    delta: Mapping[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "index": index,
        "delta": dict(delta),
        "logprobs": None,
        "finish_reason": finish_reason,
    }


def _completion_choice(
    *,
    index: int = 0,
    text: str = "",
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "index": index,
        "text": text,
        "logprobs": None,
        "finish_reason": finish_reason,
    }


async def _iter_stream_text(producer: _StreamProducer) -> AsyncIterator[str]:
    while True:
        kind, payload = await producer.queue.get()
        if kind == "chunk":
            if payload:
                yield payload
            producer.consume()
            continue
        if kind in ("cancelled", "done"):
            return
        if kind == "error":
            if isinstance(payload, BaseException):
                raise payload
            raise RuntimeError(str(payload))
        raise RuntimeError(f"unknown stream event: {kind}")


def _error_payload(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, OpenAIAPIError):
        return {
            "error": {
                "message": exc.message,
                "type": exc.error_type,
                "param": exc.param,
                "code": exc.code,
            }
        }
    return {
        "error": {
            "message": f"generation failed: {exc}",
            "type": "server_error",
            "param": None,
            "code": "generation_failed",
        }
    }


def _chat_content_event(
    *,
    completion_id: str,
    created: int,
    model: str,
    text: str,
    include_usage: bool,
) -> str:
    return _sse(
        _chat_chunk(
            completion_id=completion_id,
            created=created,
            model=model,
            choices=[_chat_choice(delta={"content": text})],
            include_usage=include_usage,
        )
    )


def _completion_content_event(
    *,
    completion_id: str,
    created: int,
    model: str,
    text: str,
    include_usage: bool,
) -> str:
    return _sse(
        _completion_chunk(
            completion_id=completion_id,
            created=created,
            model=model,
            choices=[_completion_choice(text=text)],
            include_usage=include_usage,
        )
    )


class _LeasedStreamingResponse(StreamingResponse):
    """Streaming response that always closes its producer and frees its lease."""

    def __init__(self, event_stream, lease: LockLease) -> None:
        super().__init__(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        self._lease = lease

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            body = self.body_iterator
            aclose = getattr(body, "aclose", None)
            if callable(aclose):
                try:
                    with anyio.CancelScope(shield=True):
                        await aclose()
                except Exception:
                    logger.exception("failed to close streaming response")
            self._lease.release()


def _streaming_response(event_stream, lease: LockLease) -> StreamingResponse:
    return _LeasedStreamingResponse(event_stream, lease)


def _chat_streaming_response(
    service: OpenAIService,
    body: ChatCompletionRequest,
    prepared: PreparedRequest,
    lease: LockLease,
) -> StreamingResponse:
    completion_id = _completion_id("chatcmpl")
    created = int(time.time())
    include_usage = body.include_usage

    async def event_stream():
        run = service.open_stream(prepared)
        producer = _StreamProducer(run, asyncio.get_running_loop())
        try:
            producer.start()
            yield _sse(
                _chat_chunk(
                    completion_id=completion_id,
                    created=created,
                    model=body.model,
                    choices=[
                        _chat_choice(delta={"role": "assistant", "content": ""})
                    ],
                    include_usage=include_usage,
                )
            )
            async for text in _iter_stream_text(producer):
                yield _chat_content_event(
                    completion_id=completion_id,
                    created=created,
                    model=body.model,
                    text=text,
                    include_usage=include_usage,
                )
            if producer.cancel_event.is_set():
                return
            output = run.result
            if output is None:
                raise OpenAIAPIError(
                    "generation ended without a result",
                    status_code=500,
                    error_type="server_error",
                    code="generation_failed",
                )
            yield _sse(
                _chat_chunk(
                    completion_id=completion_id,
                    created=created,
                    model=body.model,
                    choices=[
                        _chat_choice(delta={}, finish_reason=output.finish_reason)
                    ],
                    include_usage=include_usage,
                )
            )
            if include_usage:
                yield _sse(
                    _chat_chunk(
                        completion_id=completion_id,
                        created=created,
                        model=body.model,
                        choices=[],
                        usage=_usage(output),
                        include_usage=True,
                    )
                )
            yield _sse_done()
        except Exception as exc:
            logger.exception("streaming chat completion failed")
            yield _sse(_error_payload(exc))
            yield _sse_done()
        finally:
            producer.cancel()
            try:
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(producer.join)
            finally:
                lease.release()

    return _streaming_response(event_stream, lease)


def _completion_streaming_response(
    service: OpenAIService,
    body: CompletionRequest,
    prepared: PreparedRequest,
    lease: LockLease,
) -> StreamingResponse:
    completion_id = _completion_id("cmpl")
    created = int(time.time())
    include_usage = body.include_usage

    async def event_stream():
        run = service.open_stream(prepared)
        producer = _StreamProducer(run, asyncio.get_running_loop())
        try:
            producer.start()
            async for text in _iter_stream_text(producer):
                yield _completion_content_event(
                    completion_id=completion_id,
                    created=created,
                    model=body.model,
                    text=text,
                    include_usage=include_usage,
                )
            if producer.cancel_event.is_set():
                return
            output = run.result
            if output is None:
                raise OpenAIAPIError(
                    "generation ended without a result",
                    status_code=500,
                    error_type="server_error",
                    code="generation_failed",
                )
            yield _sse(
                _completion_chunk(
                    completion_id=completion_id,
                    created=created,
                    model=body.model,
                    choices=[
                        _completion_choice(
                            text="", finish_reason=output.finish_reason
                        )
                    ],
                    include_usage=include_usage,
                )
            )
            if include_usage:
                yield _sse(
                    _completion_chunk(
                        completion_id=completion_id,
                        created=created,
                        model=body.model,
                        choices=[],
                        usage=_usage(output),
                        include_usage=True,
                    )
                )
            yield _sse_done()
        except Exception as exc:
            logger.exception("streaming completion failed")
            yield _sse(_error_payload(exc))
            yield _sse_done()
        finally:
            producer.cancel()
            try:
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(producer.join)
            finally:
                lease.release()

    return _streaming_response(event_stream, lease)


async def _run_locked(service: OpenAIService, callback):
    lease = await service.acquire_async()
    try:
        return await run_in_threadpool(callback)
    finally:
        lease.release()


async def _acquire_and_prepare(
    service: OpenAIService,
    prepare: Callable[[], PreparedRequest],
) -> tuple[PreparedRequest, LockLease]:
    lease = await service.acquire_async()
    try:
        prepared = await run_in_threadpool(prepare)
    except BaseException:
        lease.release()
        raise
    return prepared, lease


def create_router(service: OpenAIService) -> APIRouter:
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", model=service.manager.loaded_model_id)

    @router.get("/diagnostics")
    async def diagnostics() -> dict[str, Any]:
        return service.diagnostics()

    @router.get("/v1/models", response_model=ModelList)
    async def models() -> ModelList:
        return ModelList(data=service.list_models())

    @router.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest):
        if body.stream:
            prepared, lease = await _acquire_and_prepare(
                service, lambda: service.prepare_chat(body)
            )
            return _chat_streaming_response(service, body, prepared, lease)

        output = await _run_locked(
            service,
            lambda: service.complete(service.prepare_chat(body)),
        )
        completion_id = _completion_id("chatcmpl")
        created = int(time.time())
        usage = _usage(output)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": body.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": output.text},
                    "logprobs": None,
                    "finish_reason": output.finish_reason,
                }
            ],
            "usage": usage.model_dump(),
        }

    @router.post("/v1/completions")
    async def completions(body: CompletionRequest):
        if body.stream:
            prompts = (
                [body.prompt]
                if isinstance(body.prompt, str)
                else list(body.prompt)
            )
            if len(prompts) != 1:
                raise OpenAIAPIError(
                    "streaming completions currently require a single prompt",
                    param="prompt",
                    code="unsupported_prompt_batch",
                )
            prepared, lease = await _acquire_and_prepare(
                service, lambda: service.prepare_completions(body)[0]
            )
            return _completion_streaming_response(service, body, prepared, lease)

        outputs = await _run_locked(
            service,
            lambda: service.complete_many(service.prepare_completions(body)),
        )
        completion_id = _completion_id("cmpl")
        created = int(time.time())
        prompt_tokens = sum(output.prompt_tokens for output in outputs)
        completion_tokens = sum(output.completion_tokens for output in outputs)
        return {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": body.model,
            "choices": [
                {
                    "index": index,
                    "text": output.text,
                    "logprobs": None,
                    "finish_reason": output.finish_reason,
                }
                for index, output in enumerate(outputs)
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return router
