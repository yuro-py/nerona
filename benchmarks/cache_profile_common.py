"""Shared helpers for Phase 2 cache-profiling drivers and analyzers.

This module is benchmark-only tooling.  It mirrors the request preparation,
radix-cache lifecycle, greedy sampling and decode loop in
:mod:`engine.generation` while adding phase annotations and lightweight
measurements, without changing any inference implementation file.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = [
    "Qwen/Qwen3.5-0.8B",
    "LiquidAI/LFM2.5-350M",
    "huihui-ai/Huihui-MoE-0.8B-2E",
]
MODEL_SLUGS = {
    "Qwen/Qwen3.5-0.8B": "qwen35",
    "LiquidAI/LFM2.5-350M": "lfm25",
    "huihui-ai/Huihui-MoE-0.8B-2E": "huihui-moe",
}
MODES = {
    "off_off": {
        "enable_paged_attention": False,
        "enable_radix_attention": False,
    },
    "paged_only": {
        "enable_paged_attention": True,
        "enable_radix_attention": False,
    },
    "radix_only": {
        "enable_paged_attention": False,
        "enable_radix_attention": True,
    },
    "paged_radix": {
        "enable_paged_attention": True,
        "enable_radix_attention": True,
    },
}
MODE_ORDER = ["off_off", "paged_only", "radix_only", "paged_radix"]

SCENARIOS = [
    "repeated_prefix_cold",
    "repeated_prefix_suffix",
    "repeated_prefix_full",
    "unrelated_prompt_cold",
]
SCENARIO_LABELS = {
    "repeated_prefix_cold": "Repeated-prefix cold (seed prompt, no suffix)",
    "repeated_prefix_suffix": "Repeated-prefix radix suffix hit (shared base + Case 1)",
    "repeated_prefix_full": "Repeated-prefix radix full hit (same prompt repeated)",
    "unrelated_prompt_cold": "Unrelated-prompt fresh-runtime cold request",
}


def model_slug(model_id: str) -> str:
    return MODEL_SLUGS.get(model_id, model_id.split("/")[-1].lower().replace(".", "-"))


def load_benchmark_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or (REPO_ROOT / "benchmarks" / "configs" / "cache_modes.json")
    return json.loads(config_path.read_text(encoding="utf-8"))


def mode_cache_config(mode: str, config: dict[str, Any]) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    cache = config.get("cache", {})
    out = dict(MODES[mode])
    out.update(
        {
            "block_size": int(cache.get("block_size", 16)),
            "radix_cache_capacity": int(cache.get("radix_cache_capacity", 4096)),
            "radix_eviction_policy": str(cache.get("radix_eviction_policy", "lru")),
        }
    )
    return out


def load_rows(relative_path: str) -> list[dict[str, Any]]:
    path = Path(relative_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _accepts_enable_thinking(formatter: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(formatter).parameters
    except (TypeError, ValueError):
        return False
    return "enable_thinking" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def format_prompt_for_endpoint(
    model_class: type,
    text: str,
    endpoint_type: str,
) -> str:
    if endpoint_type == "completions":
        return text
    formatter = getattr(model_class, "format_prompt", None)
    if not callable(formatter):
        return text
    if _accepts_enable_thinking(formatter):
        # Phase 1 requests omit enable_thinking; server resolves that to False.
        return str(formatter(text, enable_thinking=False))
    return str(formatter(text))


def build_scenario_specs(
    model_class: type,
    config: dict[str, Any],
    *,
    seed_output_tokens: int = 1,
) -> dict[str, dict[str, Any]]:
    workloads = config.get("workloads", {})
    repeated_cfg = workloads.get(
        "repeated_prefix",
        {"path": "benchmarks/datasets/repeated_prefix.jsonl", "endpoint_type": "completions"},
    )
    unrelated_cfg = workloads.get(
        "unrelated_prompts",
        {"path": "benchmarks/datasets/unrelated_prompts.jsonl", "endpoint_type": "chat"},
    )
    repeated = load_rows(repeated_cfg["path"])
    unrelated = load_rows(unrelated_cfg["path"])
    repeated_endpoint = repeated_cfg.get("endpoint_type", "completions")
    unrelated_endpoint = unrelated_cfg.get("endpoint_type", "chat")

    def fmt(text: str, endpoint: str) -> str:
        return format_prompt_for_endpoint(model_class, text, endpoint)

    raw_base = fmt(repeated[0]["text"], repeated_endpoint)
    raw_suffix = fmt(repeated[1]["text"], repeated_endpoint)
    unrelated_prompt = fmt(unrelated[0]["text"], unrelated_endpoint)

    specs: dict[str, dict[str, Any]] = {
        "repeated_prefix_cold": {
            "seed": None,
            "target": raw_base,
            "seed_output_tokens": 0,
            "endpoint_type": repeated_endpoint,
            "seed_kind": None,
        },
        "repeated_prefix_suffix": {
            "seed": raw_base,
            "target": raw_suffix,
            "seed_output_tokens": seed_output_tokens,
            "endpoint_type": repeated_endpoint,
            "seed_kind": "shared_base",
        },
        "repeated_prefix_full": {
            "seed": raw_suffix,
            "target": raw_suffix,
            "seed_output_tokens": seed_output_tokens,
            "endpoint_type": repeated_endpoint,
            "seed_kind": "exact_prompt",
        },
        "unrelated_prompt_cold": {
            "seed": None,
            "target": unrelated_prompt,
            "seed_output_tokens": 0,
            "endpoint_type": unrelated_endpoint,
            "seed_kind": None,
        },
    }
    return specs


def collect_eos_ids(model: Any, tokenizer: Any, raw_config: dict[str, Any]) -> list[int]:
    ids: set[int] = set()

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, int) and not isinstance(value, bool):
            ids.add(int(value))
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if isinstance(item, int) and not isinstance(item, bool):
                    ids.add(int(item))

    add(raw_config.get("eos_token_id"))
    text_cfg = raw_config.get("text_config")
    if isinstance(text_cfg, dict):
        add(text_cfg.get("eos_token_id"))
    model_cfg = getattr(model, "config", None)
    if isinstance(model_cfg, dict):
        add(model_cfg.get("eos_token_id"))
    else:
        add(getattr(model_cfg, "eos_token_id", None))
    add(getattr(tokenizer, "eos_token_id", None))
    return sorted(ids)


def load_model_bundle(
    model_id: str,
    *,
    device_name: str = "cuda",
    dtype_name: str = "float16",
    gpu_memory_utilization: int = 80,
) -> dict[str, Any]:
    """Load a model/tokenizer through the same public entry points as the server."""
    # Import here so simple analysis helpers do not pay model-discovery cost.
    from engine.loader import read_config, resolve_snapshot
    from engine.memory import get_gpu_memory_budget
    from engine.tokenizer import NeronaTokenizer
    from main import discover_plugins

    plugins = discover_plugins()
    if model_id not in plugins:
        raise RuntimeError(f"model plugin {model_id!r} was not discovered")
    plugin = plugins[model_id]
    if dtype_name != "float16":
        raise ValueError("Phase 2 profiling scripts currently use float16 like Phase 1")
    device = torch.device(device_name)
    dtype = torch.float16
    snapshot = resolve_snapshot(model_id)
    raw_config = read_config(snapshot)
    tokenizer = NeronaTokenizer.from_snapshot(snapshot)
    budget = get_gpu_memory_budget(device, gpu_memory_utilization)
    model = plugin.model_class.from_pretrained(
        snapshot,
        device=device,
        dtype=dtype,
        max_memory_bytes=budget.available_bytes,
    )
    return {
        "model_id": model_id,
        "plugin": plugin,
        "model_class": plugin.model_class,
        "model": model,
        "tokenizer": tokenizer,
        "snapshot": str(snapshot),
        "raw_config": raw_config,
        "device": device,
        "dtype": dtype,
        "budget": budget,
        "eos_ids": collect_eos_ids(model, tokenizer, raw_config),
    }


def phase_range_name(prefix: str, phase: str) -> str:
    return f"{prefix}|{phase}"


@contextlib.contextmanager
def nvtx_range(name: str, *, record_function: bool = False) -> Iterator[None]:
    """Annotate a region for Nsight Systems (NVTX) and/or torch.profiler."""
    with contextlib.ExitStack() as stack:
        if record_function:
            stack.enter_context(torch.profiler.record_function(name))
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_push(name)
            stack.callback(torch.cuda.nvtx.range_pop)
        yield


_THROTTLE_REASON_BITS = {
    0x1: "GPU_IDLE",
    0x2: "APPLICATIONS_CLOCKS_SETTING",
    0x4: "SW_POWER_CAP",
    0x8: "HW_SLOWDOWN",
    0x10: "SYNC_BOOST",
    0x20: "SW_THERMAL_SLOWDOWN",
    0x40: "HW_THERMAL_SLOWDOWN",
    0x80: "HW_POWER_BRAKE_SLOWDOWN",
    0x100: "DISPLAY_CLOCK_SETTING",
}


def _decode_throttle_reasons(value: int) -> list[str]:
    if value == 0:
        return []
    reasons = [name for bit, name in _THROTTLE_REASON_BITS.items() if value & bit]
    known = 0
    for bit in _THROTTLE_REASON_BITS:
        if value & bit:
            known |= bit
    remainder = value & ~known
    if remainder:
        reasons.append(f"UNKNOWN_0x{remainder:x}")
    return reasons


class GpuTelemetrySampler:
    """Lightweight NVML sampler used to document GPU clocks/utilization state."""

    def __init__(self, *, interval_s: float = 0.25) -> None:
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self.error: str | None = None
        self._pynvml: Any = None
        self._handle: Any = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as exc:  # pragma: no cover - hardware/driver path
            self.error = f"{type(exc).__name__}: {exc}"

    def _sample_once(self) -> dict[str, Any]:
        pynvml = self._pynvml
        handle = self._handle
        assert pynvml is not None and handle is not None
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        throttle = int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
        try:
            pstate_raw = pynvml.nvmlDeviceGetPerformanceState(handle)
            pstate = f"P{int(pstate_raw)}"
        except Exception:
            pstate = None
        return {
            "t_s": round(time.perf_counter() - self._start_time, 4),
            "pstate": pstate,
            "temp_c": float(
                pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )
            ),
            "gpu_util_pct": float(util.gpu),
            "memory_util_pct": float(util.memory),
            "memory_used_mib": round(mem.used / (1024 * 1024), 2),
            "memory_total_mib": round(mem.total / (1024 * 1024), 2),
            "sm_clock_mhz": float(
                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
            ),
            "gfx_clock_mhz": float(
                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
            ),
            "mem_clock_mhz": float(
                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
            ),
            "power_w": round(
                pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 3
            ),
            "throttle_reasons": _decode_throttle_reasons(throttle),
            "throttle_reasons_hex": f"0x{throttle:016x}",
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self._sample_once()
                with self._lock:
                    if len(self.samples) < 20000:
                        self.samples.append(sample)
            except Exception as exc:  # pragma: no cover - driver path
                with self._lock:
                    self.error = f"{type(exc).__name__}: {exc}"
                break
            self._stop.wait(self.interval_s)

    def start(self) -> "GpuTelemetrySampler":
        if self._pynvml is None:
            return self
        self._start_time = time.perf_counter()
        self._stop.clear()
        try:
            with self._lock:
                self.samples.append(self._sample_once())
        except Exception as exc:  # pragma: no cover
            self.error = f"{type(exc).__name__}: {exc}"
            return self
        self._thread = threading.Thread(
            target=self._run, name="gpu-telemetry", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        self.stop()
        with self._lock:
            samples = list(self.samples)
        out: dict[str, Any] = {
            "error": self.error,
            "interval_s": self.interval_s,
            "sample_count": len(samples),
            "samples": samples,
        }
        if not samples:
            return out
        out["pstate_counts"] = dict(
            Counter(str(item.get("pstate")) for item in samples)
        )
        throttle_counts: Counter[str] = Counter()
        for item in samples:
            reasons = item.get("throttle_reasons") or []
            if not reasons:
                throttle_counts["NONE"] += 1
            for reason in reasons:
                throttle_counts[reason] += 1
        out["throttle_reason_counts"] = dict(throttle_counts)
        for key in (
            "sm_clock_mhz",
            "gfx_clock_mhz",
            "mem_clock_mhz",
            "power_w",
            "temp_c",
            "gpu_util_pct",
            "memory_util_pct",
            "memory_used_mib",
        ):
            values = [
                float(item[key])
                for item in samples
                if item.get(key) is not None
            ]
            if not values:
                continue
            out[key] = {
                "min": min(values),
                "max": max(values),
                "mean": round(sum(values) / len(values), 3),
            }
        return out


def _sample_next_id(
    logits: torch.Tensor,
    generated: int,
    *,
    min_new_tokens: int,
    suppress_ids: set[int],
    eos_ids: set[int],
    stop_ids: set[int],
) -> tuple[int, str | None]:
    """Mirror engine.generation._sample/classify under greedy sampling."""
    from engine.generation import _last_token_logits, _sample, _suppress_token_ids

    logits = _last_token_logits(logits)
    if generated < min_new_tokens and suppress_ids:
        logits = _suppress_token_ids(logits, suppress_ids)
    sampled = _sample(logits, temperature=0.0, top_k=None, top_p=1.0)
    token_id = int(sampled.reshape(-1)[0].item())
    reason = None
    if token_id in eos_ids:
        reason = "eos"
    elif token_id in stop_ids:
        reason = "stop"
    return token_id, reason


def _event_elapsed_ms(start: torch.cuda.Event, end: torch.cuda.Event) -> float:
    return float(start.elapsed_time(end))


def _phase_timer(
    *,
    use_cuda_events: bool,
    sync_boundaries: bool,
    phase: str,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "phase": phase,
        "wall_start": time.perf_counter(),
    }
    if use_cuda_events and torch.cuda.is_available():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        data["start_event"] = event
    return data


def _finish_phase(
    data: dict[str, Any],
    *,
    use_cuda_events: bool,
    sync_boundaries: bool,
) -> tuple[float, float | None]:
    end_event = None
    if use_cuda_events and torch.cuda.is_available() and "start_event" in data:
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        data["end_event"] = end_event
    if sync_boundaries and torch.cuda.is_available():
        torch.cuda.synchronize()
    end_wall = time.perf_counter()
    wall_ms = (end_wall - data["wall_start"]) * 1000.0
    event_ms = None
    if end_event is not None and sync_boundaries:
        event_ms = _event_elapsed_ms(data["start_event"], end_event)
    return wall_ms, event_ms


def run_profile_request(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    runtime: Any | None,
    device: torch.device,
    eos_ids: list[int] | set[int],
    max_new_tokens: int,
    min_new_tokens: int | None = None,
    annotate_prefix: str | None = None,
    phase_setter: Callable[[str | None], None] | None = None,
    sync_boundaries: bool = True,
    use_cuda_events: bool = True,
    record_timing: bool = True,
    record_phase_functions: bool = False,
    stop_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Run one request with the same semantics as engine.generation.generate.

    The target request is split into PREFILL (radix lookup/restore, forward or
    suffix extend, snapshot insert), SAMPLE0 (first greedy token), DECODE
    (31 inter-token intervals when max_new_tokens=32), and CLEANUP
    (release_state).  Timing excludes prompt tokenization, which is measured
    separately as ``tokenize_ms``.
    """
    from engine.cache import state as cache_state

    if min_new_tokens is None:
        min_new_tokens = max_new_tokens
    eos_set = {int(x) for x in eos_ids}
    stop_set = set(stop_ids or ())
    suppress_ids = eos_set | stop_set

    def set_phase(value: str | None) -> None:
        if phase_setter is not None:
            phase_setter(value)

    # ---- tokenization (outside PREFILL; same as engine _prepare_generation) --
    tok_start = time.perf_counter()
    input_ids = tokenizer.encode_tensor(prompt, device=device)
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("tokenizer.encode_tensor must return a torch.Tensor")
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            "tokenizer.encode_tensor must return shape [1, sequence], got "
            f"{tuple(input_ids.shape)}"
        )
    input_ids = input_ids.to(dtype=torch.long)
    prompt_ids = [int(x) for x in input_ids[0].tolist()]
    prompt_tokens = len(prompt_ids)
    tokenize_ms = (time.perf_counter() - tok_start) * 1000.0

    use_events = bool(record_timing and use_cuda_events and torch.cuda.is_available())
    sync = bool(record_timing and sync_boundaries and torch.cuda.is_available())
    if record_timing and torch.cuda.is_available():
        torch.cuda.synchronize()

    phases: dict[str, dict[str, Any]] = {}
    match_info: dict[str, Any] = {
        "radix_enabled": bool(runtime is not None and runtime.radix_enabled),
        "lookup_hit": False,
        "matched_tokens": 0,
        "suffix_tokens": prompt_tokens,
        "full_hit": False,
        "radix_miss": False,
    }
    state = None
    full_prefix_hit = False
    logits: torch.Tensor | None = None
    tokens: list[int] = []
    finish_reason = "length"
    run_error: str | None = None
    cleanup_ms = 0.0
    cleanup_event_ms: float | None = None

    prefill_timer = (
        _phase_timer(
            use_cuda_events=use_events, sync_boundaries=sync, phase="PREFILL"
        )
        if record_timing
        else None
    )
    set_phase("PREFILL")
    prefill_ctx = (
        nvtx_range(
            phase_range_name(annotate_prefix, "PREFILL"),
            record_function=record_phase_functions,
        )
        if annotate_prefix
        else contextlib.nullcontext()
    )
    try:
        with prefill_ctx:
            if runtime is not None:
                runtime.record_sequence_start(prompt_tokens=prompt_tokens)
            radix = runtime if runtime is not None and runtime.radix_enabled else None
            if radix is not None:
                match = radix.lookup_prefix(prompt_ids)
                if match is not None:
                    matched = int(match.matched_tokens)
                    snapshot = match.state
                    if matched <= 0 or matched > prompt_tokens:
                        radix.release_match(match)
                        raise RuntimeError(
                            f"radix cache returned invalid prefix length {matched} "
                            f"for a {prompt_tokens}-token prompt"
                        )
                    try:
                        restored = cache_state.restore_state(model, snapshot)
                        snapshot_logits = getattr(snapshot, "last_logits", None)
                    finally:
                        radix.release_match(match)
                    state = restored
                    suffix = input_ids[:, matched:]
                    suffix_tokens = int(suffix.shape[1])
                    match_info.update(
                        {
                            "lookup_hit": True,
                            "matched_tokens": matched,
                            "suffix_tokens": suffix_tokens,
                            "full_hit": suffix_tokens == 0,
                        }
                    )
                    if suffix_tokens == 0:
                        if not isinstance(snapshot_logits, torch.Tensor):
                            raise RuntimeError(
                                "radix prefix hit has no prompt-end logits"
                            )
                        from engine.generation import _last_token_logits

                        logits = _last_token_logits(snapshot_logits)
                        if logits.device != input_ids.device:
                            logits = logits.to(input_ids.device)
                        radix.record_radix_hit(
                            matched_tokens=matched,
                            prompt_tokens=prompt_tokens,
                            suffix_tokens=0,
                        )
                        full_prefix_hit = True
                    else:
                        extend_fn = getattr(model, "nerona_extend", None)
                        if not callable(extend_fn):
                            raise RuntimeError(
                                "radix suffix reuse requires model.nerona_extend()"
                            )
                        logits, state = extend_fn(suffix, state=state)
                        from engine.generation import _last_token_logits

                        logits = _last_token_logits(logits)
                        radix.record_radix_hit(
                            matched_tokens=matched,
                            prompt_tokens=prompt_tokens,
                            suffix_tokens=suffix_tokens,
                        )
                else:
                    radix.record_radix_miss(prompt_tokens=prompt_tokens)
                    match_info["radix_miss"] = True

            if state is None:
                logits, state = model.nerona_step(input_ids, state=None)
                from engine.generation import _last_token_logits

                logits = _last_token_logits(logits)

            if radix is not None and not full_prefix_hit:
                radix.insert_prefix(
                    prompt_ids,
                    state,
                    last_logits=logits,
                    model=model,
                )
        prefill_info = {"wall_ms": 0.0, "cuda_event_ms": None}
        if prefill_timer is not None:
            wall_ms, event_ms = _finish_phase(
                prefill_timer, use_cuda_events=use_events, sync_boundaries=sync
            )
            prefill_info = {
                "wall_ms": wall_ms,
                "cuda_event_ms": event_ms,
                "_timer": prefill_timer,
            }
        phases["prefill"] = prefill_info
        set_phase(None)
    except BaseException as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        set_phase(None)
        if state is not None:
            with contextlib.suppress(Exception):
                cache_state.release_state(state)
        raise

    # ---- first token sample -------------------------------------------------
    sample0_timer = (
        _phase_timer(use_cuda_events=use_events, sync_boundaries=sync, phase="SAMPLE0")
        if record_timing
        else None
    )
    set_phase("SAMPLE0")
    sample0_ctx = (
        nvtx_range(
            phase_range_name(annotate_prefix, "SAMPLE0"),
            record_function=record_phase_functions,
        )
        if annotate_prefix
        else contextlib.nullcontext()
    )
    try:
        with sample0_ctx:
            token_id, reason = _sample_next_id(
                logits,
                0,
                min_new_tokens=min_new_tokens,
                suppress_ids=suppress_ids,
                eos_ids=eos_set,
                stop_ids=stop_set,
            )
            if reason is None:
                tokens.append(token_id)
            else:
                finish_reason = reason
        sample0_info = {"wall_ms": 0.0, "cuda_event_ms": None}
        if sample0_timer is not None:
            wall_ms, event_ms = _finish_phase(
                sample0_timer, use_cuda_events=use_events, sync_boundaries=sync
            )
            sample0_info = {
                "wall_ms": wall_ms,
                "cuda_event_ms": event_ms,
                "_timer": sample0_timer,
            }
        phases["sample0"] = sample0_info
        set_phase(None)
    finally:
        pass

    # ---- decode loop --------------------------------------------------------
    decode_timer = (
        _phase_timer(use_cuda_events=use_events, sync_boundaries=sync, phase="DECODE")
        if record_timing
        else None
    )
    set_phase("DECODE")
    decode_ctx = (
        nvtx_range(
            phase_range_name(annotate_prefix, "DECODE"),
            record_function=record_phase_functions,
        )
        if annotate_prefix
        else contextlib.nullcontext()
    )
    try:
        with decode_ctx:
            if finish_reason == "length" and len(tokens) < max_new_tokens:
                for step in range(1, max_new_tokens):
                    if runtime is not None:
                        runtime.record_decode_step()
                    next_token = input_ids.new_tensor([[tokens[-1]]])
                    logits, state = model.nerona_step(next_token, state=state)
                    from engine.generation import _last_token_logits

                    logits = _last_token_logits(logits)
                    token_id, reason = _sample_next_id(
                        logits,
                        step,
                        min_new_tokens=min_new_tokens,
                        suppress_ids=suppress_ids,
                        eos_ids=eos_set,
                        stop_ids=stop_set,
                    )
                    if reason is not None:
                        finish_reason = reason
                        break
                    tokens.append(token_id)
                    if step + 1 >= max_new_tokens:
                        finish_reason = "length"
                        break
        decode_info = {"wall_ms": 0.0, "cuda_event_ms": None}
        if decode_timer is not None:
            wall_ms, event_ms = _finish_phase(
                decode_timer, use_cuda_events=use_events, sync_boundaries=sync
            )
            decode_info = {
                "wall_ms": wall_ms,
                "cuda_event_ms": event_ms,
                "_timer": decode_timer,
            }
        phases["decode"] = decode_info
        set_phase(None)
    except BaseException as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        set_phase(None)
        raise
    finally:
        cleanup_start = time.perf_counter()
        cleanup_ev_start = None
        if use_events and torch.cuda.is_available():
            cleanup_ev_start = torch.cuda.Event(enable_timing=True)
            cleanup_ev_start.record()
        set_phase("CLEANUP")
        cleanup_ctx = (
            nvtx_range(
            phase_range_name(annotate_prefix, "CLEANUP"),
            record_function=record_phase_functions,
        )
            if annotate_prefix
            else contextlib.nullcontext()
        )
        try:
            with cleanup_ctx:
                cache_state.release_state(state)
        finally:
            cleanup_end = None
            if use_events and torch.cuda.is_available() and cleanup_ev_start is not None:
                cleanup_end = torch.cuda.Event(enable_timing=True)
                cleanup_end.record()
            if record_timing and sync and torch.cuda.is_available():
                torch.cuda.synchronize()
            cleanup_ms = (time.perf_counter() - cleanup_start) * 1000.0
            if cleanup_ev_start is not None and cleanup_end is not None and sync:
                cleanup_event_ms = _event_elapsed_ms(cleanup_ev_start, cleanup_end)
            set_phase(None)

    # Resolve CUDA-event times when phase boundaries were not synchronized.
    if record_timing and use_events and not sync and torch.cuda.is_available():
        torch.cuda.synchronize()
        for info in phases.values():
            timer = info.get("_timer")
            if timer and "end_event" in timer:
                info["cuda_event_ms"] = _event_elapsed_ms(
                    timer["start_event"], timer["end_event"]
                )
            info.pop("_timer", None)
    else:
        for info in phases.values():
            info.pop("_timer", None)

    prefill_ms = float(phases.get("prefill", {}).get("wall_ms", 0.0))
    sample0_ms = float(phases.get("sample0", {}).get("wall_ms", 0.0))
    decode_ms = float(phases.get("decode", {}).get("wall_ms", 0.0))
    prefill_event = phases.get("prefill", {}).get("cuda_event_ms")
    sample0_event = phases.get("sample0", {}).get("cuda_event_ms")
    decode_event = phases.get("decode", {}).get("cuda_event_ms")

    def sum_events(*values: float | None) -> float | None:
        if not values or any(v is None for v in values):
            return None
        return float(sum(v for v in values if v is not None))

    ttft_ms = tokenize_ms + prefill_ms + sample0_ms
    total_ms = ttft_ms + decode_ms + cleanup_ms
    decode_steps = max(0, max_new_tokens - 1)
    timing = {
        "tokenize_ms": tokenize_ms,
        "prefill_ms": prefill_ms,
        "sample0_ms": sample0_ms,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "decode_steps": decode_steps,
        "itl_ms": (decode_ms / decode_steps) if decode_steps else None,
        "cleanup_ms": cleanup_ms,
        "total_ms": total_ms,
        "cuda_event": {
            "prefill_ms": prefill_event,
            "sample0_ms": sample0_event,
            "ttft_ms": sum_events(prefill_event, sample0_event),
            "decode_ms": decode_event,
            "itl_ms": (decode_event / decode_steps)
            if decode_event is not None and decode_steps
            else None,
            "cleanup_ms": cleanup_event_ms,
            "total_ms": sum_events(prefill_event, sample0_event, decode_event, cleanup_event_ms),
        },
        "phases": phases,
    }
    return {
        "prompt_tokens": prompt_tokens,
        "prompt_ids": prompt_ids,
        "tokens": tokens,
        "generated_tokens": len(tokens),
        "finish_reason": finish_reason,
        "match": match_info,
        "timing": timing if record_timing else None,
        "error": run_error,
    }
