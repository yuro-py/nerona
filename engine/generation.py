"""Model-independent autoregressive generation over a small Nerona model contract.

A model should implement ``forward(input_ids, ...)`` and return logits as a Tensor,
an object with ``.logits``, or a dict containing ``logits``. Optional KV/state
caching is supported through the conventional ``past_key_values``
argument/result. Models with nonstandard recurrent state can implement
``nerona_step(input_ids, state=...)`` and return ``(logits, new_state)``.

When ``nerona_step`` is used with cache enabled, the prompt is consumed once and
each subsequent call receives only the newly sampled token, so recurrent/KV
state is never replayed. With ``use_cache=False`` the full context is recomputed
from scratch for every token as a correctness fallback.

Finish reasons are:
  - ``"eos"``    when ``eos_token_id`` was sampled,
  - ``"stop"``   when a token in ``stop_token_ids`` was sampled,
  - ``"length"`` when ``max_new_tokens`` tokens were produced.

Terminating EOS/stop tokens are not included in ``token_ids`` or
``generated_tokens``.

Minimum output length:
  - ``min_new_tokens`` (default ``0``) suppresses all supplied EOS and stop
    token IDs from sampling until that many new tokens have been generated.
  - Once ``min_new_tokens`` tokens have been accepted, normal EOS/stop
    classification is restored. It counts generated tokens only, never prompt
    tokens.

Streaming decode:
  - ``generate(..., on_text=callback)`` invokes ``callback`` with decoded text
    deltas as tokens are accepted, then returns the final ``GenerationResult``.
  - ``generate_stream(...)`` returns an iterator of decoded text deltas. After
    iteration finishes, its ``.result`` attribute holds the final
    ``GenerationResult``.
"""
from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch

from engine.cache.runtime import CacheRuntime
from engine.cache.state import release_state, restore_state


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str


class _PrefixStreamDecoder:
    """Fallback incremental decoder for tokenizers without ``incremental_decoder``."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._token_ids: list[int] = []
        self._emitted = ""

    def _decode(self) -> str:
        decoded = self.tokenizer.decode(self._token_ids)
        if isinstance(decoded, bytes):
            return decoded.decode("utf-8", errors="replace")
        return str(decoded)

    def add(self, token_id: int) -> str:
        self._token_ids.append(int(token_id))
        decoded = self._decode()
        return self._emit(decoded.rstrip("\ufffd"))

    def flush(self) -> str:
        if not self._token_ids:
            return ""
        return self._emit(self._decode())

    def _emit(self, decoded: str) -> str:
        if not decoded.startswith(self._emitted):
            return ""
        delta = decoded[len(self._emitted) :]
        if delta:
            self._emitted += delta
        return delta


def _make_stream_decoder(tokenizer):
    factory = getattr(tokenizer, "incremental_decoder", None)
    if callable(factory):
        return factory()
    return _PrefixStreamDecoder(tokenizer)


class GenerationStream:
    """Iterator of decoded text deltas with a final ``.result`` attribute.

    Iterate over the object to receive streamed text chunks. Once iteration is
    exhausted, ``result`` contains the complete ``GenerationResult``. Errors
    raised during generation propagate out of ``next()``.
    """

    def __init__(self, iterator: Iterator[str]):
        self._iterator = iterator
        self.result: GenerationResult | None = None
        self._done = False

    def __iter__(self) -> GenerationStream:
        return self

    def close(self) -> None:
        """Close the underlying generator and release any held model state."""
        if self._done:
            return
        self._done = True
        close = getattr(self._iterator, "close", None)
        if callable(close):
            close()

    def __del__(self) -> None:  # pragma: no cover - safety net for leaks
        with contextlib.suppress(Exception):
            self.close()

    def __next__(self) -> str:
        if self._done:
            raise StopIteration
        with torch.inference_mode():
            try:
                return next(self._iterator)
            except StopIteration as stop:
                self._done = True
                if isinstance(stop.value, GenerationResult):
                    self.result = stop.value
                raise


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    logits = getattr(output, "logits", None)
    if logits is None:
        raise TypeError("Model output must be logits Tensor, .logits, or {'logits': ...}")
    return logits


def _extract_past_key_values(output: Any) -> Any:
    if isinstance(output, dict):
        return output.get("past_key_values")
    return getattr(output, "past_key_values", None)


def _last_token_logits(output: Any) -> torch.Tensor:
    logits = _extract_logits(output)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("Model logits must be a torch.Tensor")
    if logits.ndim == 1:
        return logits.unsqueeze(0)
    if logits.ndim == 2:
        if logits.shape[0] != 1:
            raise ValueError(
                f"Generation expects batch size 1, got logits shape {tuple(logits.shape)}"
            )
        return logits
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError(
                f"Generation expects batch size 1, got logits shape {tuple(logits.shape)}"
            )
        return logits[:, -1, :]
    raise ValueError(f"Unsupported logits rank {logits.ndim}: shape {tuple(logits.shape)}")


def _sample(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None,
    top_p: float,
) -> torch.Tensor:
    logits = logits.float()
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature

    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        if k < logits.shape[-1]:
            top_values, top_indices = torch.topk(logits, k, dim=-1)
            filtered = torch.full_like(logits, float("-inf"))
            logits = filtered.scatter(-1, top_indices, top_values)

    if 0 < top_p < 1:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(probs, dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(logits, float("-inf"))
        logits = filtered.scatter(-1, sorted_indices, sorted_logits)

    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1).squeeze(-1)


def _token_id_set(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    try:
        return {int(token_id) for token_id in value}
    except TypeError as exc:
        raise TypeError("Token ID sets must be an int or iterable of ints") from exc


def _suppress_token_ids(
    logits: torch.Tensor,
    token_ids: set[int],
) -> torch.Tensor:
    """Return logits with ``token_ids`` masked out of sampling."""
    if not token_ids:
        return logits
    vocab_size = logits.shape[-1]
    suppressed = [token_id for token_id in token_ids if 0 <= token_id < vocab_size]
    if not suppressed:
        return logits
    masked = logits.clone()
    masked[..., suppressed] = float("-inf")
    return masked


def _forward_capabilities(
    model: torch.nn.Module,
) -> tuple[Callable[..., Any], bool, bool]:
    forward_fn = getattr(model, "forward", model)
    try:
        params = inspect.signature(forward_fn).parameters
    except (TypeError, ValueError):
        return forward_fn, False, False
    var_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    accepts_past = "past_key_values" in params or var_kwargs
    accepts_use_cache = "use_cache" in params or var_kwargs
    return forward_fn, accepts_past, accepts_use_cache


def _prepare_generation(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    min_new_tokens: int,
    device: str | torch.device | None,
    temperature: float,
    top_k: int | None,
    top_p: float,
    eos_token_id: int | set[int] | list[int] | tuple[int, ...] | None,
    stop_token_ids: set[int] | list[int] | tuple[int, ...] | None,
    prompt_formatter: Callable[[str], str] | None,
) -> tuple[torch.Tensor, int, set[int], set[int]]:
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be an integer >= 0")
    if (
        isinstance(min_new_tokens, bool)
        or not isinstance(min_new_tokens, int)
        or min_new_tokens < 0
    ):
        raise ValueError("min_new_tokens must be an integer >= 0")
    if min_new_tokens > max_new_tokens:
        raise ValueError(
            "min_new_tokens must not exceed max_new_tokens "
            f"({min_new_tokens} > {max_new_tokens})"
        )
    if not 0 <= top_p <= 1:
        raise ValueError("top_p must be in [0, 1]")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be >= 0 or None")
    if prompt_formatter is not None and not callable(prompt_formatter):
        raise TypeError("prompt_formatter must be callable or None")

    formatted = prompt_formatter(prompt) if prompt_formatter else prompt
    if not isinstance(formatted, str):
        raise TypeError("Formatted prompt must be str")

    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device(device or "cpu")
    target_device = torch.device(device) if device is not None else model_device

    input_ids = tokenizer.encode_tensor(formatted, device=target_device)
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("tokenizer.encode_tensor must return a torch.Tensor")
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            "tokenizer.encode_tensor must return shape "
            f"[1, sequence], got {tuple(input_ids.shape)}"
        )
    if input_ids.shape[1] == 0:
        raise ValueError("Encoded prompt is empty")
    input_ids = input_ids.to(dtype=torch.long)

    prompt_tokens = int(input_ids.shape[1])
    eos_ids = _token_id_set(eos_token_id)
    stop_ids = _token_id_set(stop_token_ids) - eos_ids
    return input_ids, prompt_tokens, eos_ids, stop_ids


def _resolve_cache_runtime(
    model: torch.nn.Module,
    cache_runtime: CacheRuntime | None,
) -> CacheRuntime | None:
    runtime = cache_runtime
    if runtime is None:
        runtime = getattr(model, "_nerona_cache_runtime", None)
    if runtime is None:
        return None
    if not isinstance(runtime, CacheRuntime):
        raise TypeError(
            "cache_runtime must be a CacheRuntime or None, got "
            f"{type(runtime).__name__}"
        )
    attached = getattr(model, "_nerona_cache_runtime", None)
    if attached is None:
        runtime.attach(model)
    elif attached is not runtime:
        raise RuntimeError(
            "model already has a different CacheRuntime attached"
        )
    return runtime


def _iter_generated_token_ids(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float,
    eos_ids: set[int],
    stop_ids: set[int],
    use_cache: bool,
    cache_runtime: CacheRuntime | None = None,
) -> Iterator[int]:
    """Yield accepted token IDs and return the finish reason via StopIteration."""
    if max_new_tokens == 0:
        return "length"

    suppressing_ids = bool(eos_ids or stop_ids)
    suppress_ids = eos_ids | stop_ids

    def pick_next(logits: torch.Tensor, generated: int) -> int:
        if generated < min_new_tokens and suppressing_ids:
            logits = _suppress_token_ids(logits, suppress_ids)
        sampled = _sample(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        return int(sampled.reshape(-1)[0].item())

    def classify(token_id: int) -> str | None:
        if token_id in eos_ids:
            return "eos"
        if token_id in stop_ids:
            return "stop"
        return None

    nerona_step = getattr(model, "nerona_step", None)
    if callable(nerona_step):
        runtime = _resolve_cache_runtime(model, cache_runtime)
        if (
            use_cache
            and runtime is not None
            and (runtime.paged_enabled or runtime.radix_enabled)
            and not callable(getattr(model, "_new_state", None))
        ):
            raise RuntimeError(
                "PagedAttention/RadixAttention requires a stateful model "
                "implementing nerona_step() and _new_state()"
            )

        if use_cache:
            prompt_ids = [int(token_id) for token_id in input_ids[0].tolist()]
            radix = (
                runtime
                if runtime is not None and runtime.radix_enabled
                else None
            )
            if runtime is not None:
                runtime.record_sequence_start(prompt_tokens=len(prompt_ids))

            state = None
            full_prefix_hit = False
            try:
                if radix is not None:
                    match = radix.lookup_prefix(prompt_ids)
                    if match is not None:
                        matched = int(match.matched_tokens)
                        snapshot = match.state
                        if matched <= 0 or matched > len(prompt_ids):
                            radix.release_match(match)
                            raise RuntimeError(
                                f"radix cache returned invalid prefix length "
                                f"{matched} for a {len(prompt_ids)}-token prompt"
                            )
                        try:
                            restored = restore_state(model, snapshot)
                            snapshot_logits = getattr(snapshot, "last_logits", None)
                        finally:
                            radix.release_match(match)
                        state = restored
                        suffix = input_ids[:, matched:]
                        suffix_tokens = int(suffix.shape[1])
                        if suffix_tokens == 0:
                            if not isinstance(snapshot_logits, torch.Tensor):
                                raise RuntimeError(
                                    "radix prefix hit has no prompt-end logits"
                                )
                            logits = _last_token_logits(snapshot_logits)
                            if logits.device != input_ids.device:
                                logits = logits.to(input_ids.device)
                            radix.record_radix_hit(
                                matched_tokens=matched,
                                prompt_tokens=len(prompt_ids),
                                suffix_tokens=0,
                            )
                            full_prefix_hit = True
                        else:
                            extend_fn = getattr(model, "nerona_extend", None)
                            if not callable(extend_fn):
                                raise RuntimeError(
                                    "RadixAttention suffix prefill requires the "
                                    "model to implement nerona_extend()"
                                )
                            logits, state = extend_fn(suffix, state=state)
                            logits = _last_token_logits(logits)
                            radix.record_radix_hit(
                                matched_tokens=matched,
                                prompt_tokens=len(prompt_ids),
                                suffix_tokens=suffix_tokens,
                            )
                    else:
                        radix.record_radix_miss(
                            prompt_tokens=len(prompt_ids)
                        )

                if state is None:
                    logits, state = nerona_step(input_ids, state=None)
                    logits = _last_token_logits(logits)

                if radix is not None and not full_prefix_hit:
                    radix.insert_prefix(
                        prompt_ids,
                        state,
                        last_logits=logits,
                        model=model,
                    )

                for step in range(max_new_tokens):
                    next_id = pick_next(logits, step)
                    reason = classify(next_id)
                    if reason is not None:
                        return reason
                    yield next_id
                    if step + 1 >= max_new_tokens:
                        return "length"
                    if runtime is not None:
                        runtime.record_decode_step()
                    next_token = input_ids.new_tensor([[next_id]])
                    logits, state = nerona_step(next_token, state=state)
                    logits = _last_token_logits(logits)
            finally:
                release_state(state)
        else:
            current_ids = input_ids
            for step in range(max_new_tokens):
                logits, temp_state = nerona_step(current_ids, state=None)
                try:
                    logits = _last_token_logits(logits)
                    next_id = pick_next(logits, step)
                    reason = classify(next_id)
                    if reason is not None:
                        return reason
                    yield next_id
                    if step + 1 >= max_new_tokens:
                        return "length"
                    current_ids = torch.cat(
                        [current_ids, input_ids.new_tensor([[next_id]])], dim=1
                    )
                finally:
                    release_state(temp_state)
        return "length"

    runtime = _resolve_cache_runtime(model, cache_runtime)
    if use_cache and runtime is not None and (
        runtime.paged_enabled or runtime.radix_enabled
    ):
        raise RuntimeError(
            "PagedAttention/RadixAttention requires a model implementing "
            "nerona_step() and _new_state()"
        )
    forward_fn, accepts_past, accepts_use_cache = _forward_capabilities(model)

    def call_forward(ids: torch.Tensor, past=None, cache_enabled: bool = False):
        kwargs = {}
        if accepts_past:
            kwargs["past_key_values"] = past
        if accepts_use_cache and cache_enabled:
            kwargs["use_cache"] = True
        return forward_fn(ids, **kwargs)

    cache_active = bool(use_cache and accepts_past)
    full_ids = input_ids
    past = None
    logits = None
    if cache_active:
        output = call_forward(full_ids, past=None, cache_enabled=True)
        logits = _last_token_logits(output)
        past = _extract_past_key_values(output)
        if past is None:
            cache_active = False
    if logits is None:
        output = call_forward(full_ids)
        logits = _last_token_logits(output)

    for step in range(max_new_tokens):
        next_id = pick_next(logits, step)
        reason = classify(next_id)
        if reason is not None:
            return reason
        yield next_id
        if step + 1 >= max_new_tokens:
            return "length"

        token = input_ids.new_tensor([[next_id]])
        full_ids = torch.cat([full_ids, token], dim=1)
        if cache_active:
            output = call_forward(token, past=past, cache_enabled=True)
            new_past = _extract_past_key_values(output)
            logits = _last_token_logits(output)
            if new_past is None:
                cache_active = False
                output = call_forward(full_ids)
                logits = _last_token_logits(output)
            else:
                past = new_past
        else:
            output = call_forward(full_ids)
            logits = _last_token_logits(output)
    return "length"

def _collect_generation(
    tokenizer,
    token_iter: Iterator[int],
    prompt_tokens: int,
    *,
    on_text: Callable[[str], None] | None = None,
) -> GenerationResult:
    generated_ids: list[int] = []
    finish_reason = "length"
    decoder = _make_stream_decoder(tokenizer) if on_text is not None else None
    try:
        while True:
            try:
                token_id = next(token_iter)
            except StopIteration as stop:
                finish_reason = stop.value if isinstance(stop.value, str) else "length"
                break
            generated_ids.append(token_id)
            if decoder is not None:
                piece = decoder.add(token_id)
                if piece:
                    on_text(piece)

        if decoder is not None:
            tail = decoder.flush()
            if tail:
                on_text(tail)
    finally:
        close = getattr(token_iter, "close", None)
        if callable(close):
            close()

    text = tokenizer.decode(generated_ids) if generated_ids else ""
    return GenerationResult(
        text=text,
        token_ids=generated_ids,
        prompt_tokens=prompt_tokens,
        generated_tokens=len(generated_ids),
        finish_reason=finish_reason,
    )


def _stream_text_chunks(
    tokenizer,
    token_iter: Iterator[int],
    prompt_tokens: int,
) -> Iterator[str]:
    generated_ids: list[int] = []
    finish_reason = "length"
    decoder = _make_stream_decoder(tokenizer)
    try:
        while True:
            try:
                token_id = next(token_iter)
            except StopIteration as stop:
                finish_reason = stop.value if isinstance(stop.value, str) else "length"
                break
            generated_ids.append(token_id)
            piece = decoder.add(token_id)
            if piece:
                yield piece

        tail = decoder.flush()
        if tail:
            yield tail

        text = tokenizer.decode(generated_ids) if generated_ids else ""
        return GenerationResult(
            text=text,
            token_ids=generated_ids,
            prompt_tokens=prompt_tokens,
            generated_tokens=len(generated_ids),
            finish_reason=finish_reason,
        )
    finally:
        close = getattr(token_iter, "close", None)
        if callable(close):
            close()


@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    min_new_tokens: int = 0,
    device: str | torch.device | None = None,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float = 0.9,
    eos_token_id: int | set[int] | list[int] | tuple[int, ...] | None = None,
    stop_token_ids: set[int] | list[int] | tuple[int, ...] | None = None,
    prompt_formatter: Callable[[str], str] | None = None,
    use_cache: bool = True,
    on_text: Callable[[str], None] | None = None,
    cache_runtime: CacheRuntime | None = None,
) -> GenerationResult:
    if on_text is not None and not callable(on_text):
        raise TypeError("on_text must be callable or None")
    runtime = _resolve_cache_runtime(model, cache_runtime)

    input_ids, prompt_tokens, eos_ids, stop_ids = _prepare_generation(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        device=device,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_token_id,
        stop_token_ids=stop_token_ids,
        prompt_formatter=prompt_formatter,
    )
    token_iter = _iter_generated_token_ids(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_ids=eos_ids,
        stop_ids=stop_ids,
        use_cache=use_cache,
        cache_runtime=runtime,
    )
    return _collect_generation(
        tokenizer,
        token_iter,
        prompt_tokens,
        on_text=on_text,
    )


@torch.inference_mode()
def generate_stream(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    min_new_tokens: int = 0,
    device: str | torch.device | None = None,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float = 0.9,
    eos_token_id: int | set[int] | list[int] | tuple[int, ...] | None = None,
    stop_token_ids: set[int] | list[int] | tuple[int, ...] | None = None,
    prompt_formatter: Callable[[str], str] | None = None,
    use_cache: bool = True,
    cache_runtime: CacheRuntime | None = None,
) -> GenerationStream:
    """Return a streaming iterator of decoded text deltas.

    The stream keeps the same generation semantics as :func:`generate`. After
    exhausting the iterator, ``stream.result`` contains the final
    :class:`GenerationResult`.
    """
    runtime = _resolve_cache_runtime(model, cache_runtime)
    input_ids, prompt_tokens, eos_ids, stop_ids = _prepare_generation(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        device=device,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_token_id,
        stop_token_ids=stop_token_ids,
        prompt_formatter=prompt_formatter,
    )
    token_iter = _iter_generated_token_ids(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_ids=eos_ids,
        stop_ids=stop_ids,
        use_cache=use_cache,
        cache_runtime=runtime,
    )
    return GenerationStream(
        _stream_text_chunks(tokenizer, token_iter, prompt_tokens)
    )
