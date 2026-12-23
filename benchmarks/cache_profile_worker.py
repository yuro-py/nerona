#!/usr/bin/env python3
"""Worker for one Phase 2 (model, cache mode) profiling cell.

Phases:
  timing      -- clean 32-token target runs + engine.generate reference check
  instrument  -- same runs with Python method timers around cache internals
  trace       -- 4-token target runs under torch.profiler with Chrome traces
  nsys        -- 4-token target runs with NVTX ranges for Nsight Systems

The worker never edits inference code; wrappers are installed and removed at
runtime by :mod:`benchmarks.cache_profile_instrumentation`.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Nsight Systems' injection deadlocks when a profiled process spawns
# ``/usr/bin/file`` (verified directly with ``nsys profile /usr/bin/file`` on
# this host).  Triton's runtime invokes ``platform.architecture()`` via
# ``triton.runtime.build.platform_key()`` on first driver initialization, and
# CPython's Linux ``platform.architecture`` shells out to ``file``.  Provide the
# equivalent static architecture answer for profiling workers only; this touches
# no inference code and avoids a profiler-tooling deadlock.
if sys.platform.startswith(("linux", "freebsd")):
    _STATIC_ARCHITECTURE = (
        "64bit" if struct.calcsize("P") == 8 else "32bit",
        "ELF",
    )

    def _static_architecture(
        executable: str = sys.executable, bits: str = "", linkage: str = ""
    ) -> tuple[str, str]:
        del executable
        return bits or _STATIC_ARCHITECTURE[0], linkage or _STATIC_ARCHITECTURE[1]

    platform.architecture = _static_architecture

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cache_profile_common import (  # noqa: E402
    MODE_ORDER,
    MODEL_ORDER,
    SCENARIOS,
    build_scenario_specs,
    GpuTelemetrySampler,
    load_benchmark_config,
    load_model_bundle,
    mode_cache_config,
    model_slug,
    run_profile_request,
)
from benchmarks.cache_profile_instrumentation import (  # noqa: E402
    CacheMethodInstrumentation,
)
from engine.cache import state as cache_state  # noqa: E402
from engine.cache.runtime import CacheConfig, CacheRuntime  # noqa: E402
from engine.generation import generate  # noqa: E402


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _make_runtime(model: Any, mode: str, config: dict[str, Any]) -> CacheRuntime:
    cfg_dict = mode_cache_config(mode, config)
    runtime = CacheRuntime(CacheConfig(**cfg_dict))
    runtime.attach(model)
    return runtime


def _close_runtime(runtime: CacheRuntime) -> str | None:
    try:
        runtime.close()
    except Exception as exc:  # pragma: no cover - diagnostic path
        return f"{type(exc).__name__}: {exc}"
    return None


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    if isinstance(value, bool):
        return out
    if isinstance(value, (int, float)):
        out[prefix] = value
        return out
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            out.update(_flatten_numeric(item, name))
    return out


def _stats_delta(before: Any, after: Any) -> dict[str, float | int]:
    flat_before = _flatten_numeric(before)
    flat_after = _flatten_numeric(after)
    delta: dict[str, float | int] = {}
    for key in sorted(set(flat_before) | set(flat_after)):
        if key not in flat_before or key not in flat_after:
            continue
        diff = flat_after[key] - flat_before[key]
        if diff != 0:
            delta[key] = diff
    return delta


def _memory_snapshot(*, reset_peak: bool) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    if reset_peak:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    raw_stats = torch.cuda.memory_stats()
    selected: dict[str, int | float] = {}
    for key, value in raw_stats.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if (
            "alloc" in key
            or "free" in key
            or "peak" in key
            or "retries" in key
            or "ooms" in key
            or "reserved" in key
            or "active" in key
        ):
            selected[key] = value
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "stats": selected,
    }


def _memory_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    ):
        if key in before and key in after:
            out[f"{key}_delta"] = after[key] - before[key]
    stats_before = before.get("stats", {})
    stats_after = after.get("stats", {})
    stat_delta: dict[str, int | float] = {}
    for key in sorted(set(stats_before) | set(stats_after)):
        if key in stats_before and key in stats_after:
            diff = stats_after[key] - stats_before[key]
            if diff:
                stat_delta[key] = diff
    out["stats_delta"] = stat_delta
    return out


def _scenario_timing_output(
    *,
    model_id: str,
    mode: str,
    scenario: str,
    spec: dict[str, Any],
    runtime: CacheRuntime,
    seed_run: dict[str, Any] | None,
    target_run: dict[str, Any],
    stats_before: Any,
    stats_after: Any,
    mem_before: dict[str, Any],
    mem_after: dict[str, Any],
    close_error: str | None,
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "mode": mode,
        "scenario": scenario,
        "scenario_label": spec.get("label"),
        "endpoint_type": spec.get("endpoint_type"),
        "seed_kind": spec.get("seed_kind"),
        "seed_tokens_prompt": len(seed_run["prompt_ids"]) if seed_run else 0,
        "seed_output_tokens": seed_run["generated_tokens"] if seed_run else 0,
        "seed_tokens": seed_run["tokens"] if seed_run else [],
        "prompt_tokens": target_run["prompt_tokens"],
        "output_tokens": target_run["generated_tokens"],
        "tokens": target_run["tokens"],
        "finish_reason": target_run["finish_reason"],
        "match": target_run["match"],
        "timing": target_run["timing"],
        "runtime_stats_before": stats_before,
        "runtime_stats_after": stats_after,
        "runtime_stats_delta": _stats_delta(stats_before, stats_after),
        "memory_before": mem_before,
        "memory_after": mem_after,
        "memory_delta": _memory_delta(mem_before, mem_after),
        "runtime_close_error": close_error,
    }


def _median(values: list[float]) -> float:
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    if count == 0:
        raise ValueError("median requires at least one value")
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _timing_metric_values(run: dict[str, Any]) -> dict[str, float | None]:
    timing = run.get("timing") or {}
    cuda_event = timing.get("cuda_event") or {}
    return {
        "tokenize_ms": timing.get("tokenize_ms"),
        "prefill_ms": timing.get("prefill_ms"),
        "sample0_ms": timing.get("sample0_ms"),
        "ttft_ms": timing.get("ttft_ms"),
        "decode_ms": timing.get("decode_ms"),
        "itl_ms": timing.get("itl_ms"),
        "cleanup_ms": timing.get("cleanup_ms"),
        "total_ms": timing.get("total_ms"),
        "cuda_prefill_ms": cuda_event.get("prefill_ms"),
        "cuda_sample0_ms": cuda_event.get("sample0_ms"),
        "cuda_ttft_ms": cuda_event.get("ttft_ms"),
        "cuda_decode_ms": cuda_event.get("decode_ms"),
        "cuda_itl_ms": cuda_event.get("itl_ms"),
        "cuda_cleanup_ms": cuda_event.get("cleanup_ms"),
        "cuda_total_ms": cuda_event.get("total_ms"),
    }


def _aggregate_timing_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse timing repetitions into a median row plus full rep details."""
    if not runs:
        raise ValueError("cannot aggregate zero timing runs")
    base = dict(runs[0])
    metric_rows = [_timing_metric_values(run) for run in runs]
    timing = dict(base.get("timing") or {})
    cuda_event = dict(timing.get("cuda_event") or {})
    summary: dict[str, dict[str, float | int]] = {}
    mapping = {
        "tokenize_ms": (timing, "tokenize_ms"),
        "prefill_ms": (timing, "prefill_ms"),
        "sample0_ms": (timing, "sample0_ms"),
        "ttft_ms": (timing, "ttft_ms"),
        "decode_ms": (timing, "decode_ms"),
        "itl_ms": (timing, "itl_ms"),
        "cleanup_ms": (timing, "cleanup_ms"),
        "total_ms": (timing, "total_ms"),
        "cuda_prefill_ms": (cuda_event, "prefill_ms"),
        "cuda_sample0_ms": (cuda_event, "sample0_ms"),
        "cuda_ttft_ms": (cuda_event, "ttft_ms"),
        "cuda_decode_ms": (cuda_event, "decode_ms"),
        "cuda_itl_ms": (cuda_event, "itl_ms"),
        "cuda_cleanup_ms": (cuda_event, "cleanup_ms"),
        "cuda_total_ms": (cuda_event, "total_ms"),
    }
    for key, (target, target_key) in mapping.items():
        values = [row[key] for row in metric_rows if row.get(key) is not None]
        if not values:
            continue
        numeric = [float(value) for value in values]
        median = _median(numeric)
        mean = sum(numeric) / len(numeric)
        target[target_key] = median
        summary[key] = {
            "median": median,
            "mean": mean,
            "min": min(numeric),
            "max": max(numeric),
            "cv_pct": (
                (max(numeric) - min(numeric)) / mean * 100.0 if mean else 0.0
            ),
            "samples": len(numeric),
        }
    timing["cuda_event"] = cuda_event
    base["timing"] = timing
    base["timing_summary"] = summary
    base["timing_repetitions"] = [dict(run.get("timing") or {}) for run in runs]
    base["repetitions"] = runs
    base["timing_repeat_count"] = len(runs)
    # Preserve deterministic token equality across repeats.
    all_tokens = [list(run.get("tokens") or []) for run in runs]
    base["tokens"] = list(base.get("tokens") or [])
    base["tokens_identical_across_repeats"] = all(
        tokens == all_tokens[0] for tokens in all_tokens
    )
    return base


def _warmup(bundle: dict[str, Any], config: dict[str, Any], mode: str) -> float:
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]
    runtime = _make_runtime(model, mode, config)
    start = time.perf_counter()
    try:
        run_profile_request(
            model,
            tokenizer,
            "Hello",
            runtime=runtime,
            device=device,
            eos_ids=bundle["eos_ids"],
            max_new_tokens=1,
            min_new_tokens=1,
            record_timing=False,
            sync_boundaries=False,
            use_cuda_events=False,
        )
    finally:
        err = _close_runtime(runtime)
        if err:
            raise RuntimeError(f"warmup runtime close failed: {err}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0


def _run_seed_and_target(
    bundle: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    scenario: str,
    spec: dict[str, Any],
    *,
    output_tokens: int,
    annotate_prefix: str | None,
    record_timing: bool,
    sync_boundaries: bool,
    use_cuda_events: bool,
    phase_setter=None,
) -> dict[str, Any]:
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]
    runtime = _make_runtime(model, mode, config)
    close_error: str | None = None
    try:
        seed_run = None
        if spec["seed"] is not None:
            seed_prefix = (
                f"P2SEED|{model_slug(bundle['model_id'])}|{mode}|{scenario}"
                if annotate_prefix
                else None
            )
            seed_run = run_profile_request(
                model,
                tokenizer,
                spec["seed"],
                runtime=runtime,
                device=device,
                eos_ids=bundle["eos_ids"],
                max_new_tokens=spec["seed_output_tokens"],
                min_new_tokens=spec["seed_output_tokens"],
                annotate_prefix=seed_prefix,
                record_timing=False,
                sync_boundaries=False,
                use_cuda_events=False,
            )
        stats_before = runtime.stats()
        mem_before = _memory_snapshot(reset_peak=True) if record_timing else {}
        target_run = run_profile_request(
            model,
            tokenizer,
            spec["target"],
            runtime=runtime,
            device=device,
            eos_ids=bundle["eos_ids"],
            max_new_tokens=output_tokens,
            min_new_tokens=output_tokens,
            annotate_prefix=annotate_prefix,
            phase_setter=phase_setter,
            record_timing=record_timing,
            sync_boundaries=sync_boundaries,
            use_cuda_events=use_cuda_events,
        )
        stats_after = runtime.stats()
        mem_after = _memory_snapshot(reset_peak=False) if record_timing else {}
    finally:
        close_error = _close_runtime(runtime)
    result = _scenario_timing_output(
        model_id=bundle["model_id"],
        mode=mode,
        scenario=scenario,
        spec=spec,
        runtime=runtime,
        seed_run=seed_run,
        target_run=target_run,
        stats_before=stats_before,
        stats_after=stats_after,
        mem_before=mem_before,
        mem_after=mem_after,
        close_error=close_error,
    )
    if close_error:
        raise RuntimeError(f"runtime close failed for {mode}/{scenario}: {close_error}")
    return result


def _reference_validation(
    bundle: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    timing_results: list[dict[str, Any]],
    *,
    validation_tokens: int,
) -> list[dict[str, Any]]:
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]
    eos_ids = set(bundle["eos_ids"])
    by_scenario = {row["scenario"]: row for row in timing_results}
    specs = build_scenario_specs(
        bundle["model_class"],
        config,
        seed_output_tokens=int(timing_results[0]["seed_output_tokens"])
        if timing_results and timing_results[0]["seed_output_tokens"]
        else 1,
    )
    # Rebuild with the configured seed length recorded on each scenario; the
    # seed length is supplied below by using the worker args through spec copy.
    validation: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        spec = specs[scenario]
        if scenario in by_scenario and by_scenario[scenario]["seed_kind"] is not None:
            spec = dict(spec)
            spec["seed_output_tokens"] = int(
                by_scenario[scenario]["seed_output_tokens"] or 1
            )
        runtime = _make_runtime(model, mode, config)
        try:
            if spec["seed"] is not None:
                generate(
                    model,
                    tokenizer,
                    spec["seed"],
                    max_new_tokens=spec["seed_output_tokens"],
                    min_new_tokens=spec["seed_output_tokens"],
                    device=device,
                    temperature=0.0,
                    top_k=None,
                    top_p=1.0,
                    eos_token_id=eos_ids or None,
                    prompt_formatter=None,
                    use_cache=True,
                )
            result = generate(
                model,
                tokenizer,
                spec["target"],
                max_new_tokens=validation_tokens,
                min_new_tokens=validation_tokens,
                device=device,
                temperature=0.0,
                top_k=None,
                top_p=1.0,
                eos_token_id=eos_ids or None,
                prompt_formatter=None,
                use_cache=True,
            )
        finally:
            close_error = _close_runtime(runtime)
        if close_error:
            raise RuntimeError(
                f"reference validation runtime close failed for {mode}/{scenario}: {close_error}"
            )
        reference_tokens = list(result.token_ids)
        timing_row = by_scenario.get(scenario)
        timing_tokens = timing_row["tokens"][: len(reference_tokens)] if timing_row else []
        validation.append(
            {
                "scenario": scenario,
                "reference_tokens": reference_tokens,
                "timing_tokens_prefix": timing_tokens,
                "reference_finish_reason": result.finish_reason,
                "reference_prompt_tokens": result.prompt_tokens,
                "match": timing_tokens == reference_tokens,
            }
        )
    return validation


def run_timing_phase(
    bundle: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    specs = build_scenario_specs(
        bundle["model_class"], config, seed_output_tokens=args.seed_output_tokens
    )
    for spec in specs.values():
        spec["label"] = None
    from benchmarks.cache_profile_common import SCENARIO_LABELS

    for name, spec in specs.items():
        spec["label"] = SCENARIO_LABELS[name]
    telemetry = GpuTelemetrySampler().start()
    warmup_ms = _warmup(bundle, config, mode)
    scenarios: list[dict[str, Any]] = []
    with torch.inference_mode():
        for scenario in SCENARIOS:
            runs: list[dict[str, Any]] = []
            for repetition in range(args.timing_repeats):
                result = _run_seed_and_target(
                    bundle,
                    config,
                    mode,
                    scenario,
                    specs[scenario],
                    output_tokens=args.output_tokens,
                    annotate_prefix=None,
                    record_timing=True,
                    sync_boundaries=True,
                    use_cuda_events=True,
                )
                result["repetition"] = repetition
                runs.append(result)
                print(
                    f"[timing] {mode}/{scenario} rep {repetition + 1}/"
                    f"{args.timing_repeats}: total="
                    f"{result['timing']['total_ms']:.1f}ms "
                    f"prefill={result['timing']['prefill_ms']:.1f}ms "
                    f"decode={result['timing']['decode_ms']:.1f}ms",
                    flush=True,
                )
            scenarios.append(_aggregate_timing_runs(runs))
        validation = _reference_validation(
            bundle,
            config,
            mode,
            scenarios,
            validation_tokens=min(4, args.output_tokens),
        )
    telemetry_summary = telemetry.summary()
    return {
        "phase": "timing",
        "model_id": bundle["model_id"],
        "model_slug": model_slug(bundle["model_id"]),
        "mode": mode,
        "cache_config": mode_cache_config(mode, config),
        "output_tokens": args.output_tokens,
        "seed_output_tokens": args.seed_output_tokens,
        "timing_repeats": args.timing_repeats,
        "warmup_ms": warmup_ms,
        "scenarios": scenarios,
        "reference_validation": validation,
        "telemetry": telemetry_summary,
        "device_name": str(bundle["device"]),
        "dtype": str(bundle["dtype"]),
        "completed_at": time.time(),
    }


def run_instrument_phase(
    bundle: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from benchmarks.cache_profile_common import SCENARIO_LABELS

    specs = build_scenario_specs(
        bundle["model_class"], config, seed_output_tokens=args.seed_output_tokens
    )
    for name, spec in specs.items():
        spec["label"] = SCENARIO_LABELS[name]
    telemetry = GpuTelemetrySampler().start()
    warmup_ms = _warmup(bundle, config, mode)
    scenarios: list[dict[str, Any]] = []
    with torch.inference_mode():
        for scenario in SCENARIOS:
            model = bundle["model"]
            tokenizer = bundle["tokenizer"]
            device = bundle["device"]
            spec = specs[scenario]
            runtime = _make_runtime(model, mode, config)
            close_error: str | None = None
            inst = CacheMethodInstrumentation(mode="timing")
            try:
                seed_run = None
                if spec["seed"] is not None:
                    seed_run = run_profile_request(
                        model,
                        tokenizer,
                        spec["seed"],
                        runtime=runtime,
                        device=device,
                        eos_ids=bundle["eos_ids"],
                        max_new_tokens=spec["seed_output_tokens"],
                        min_new_tokens=spec["seed_output_tokens"],
                        record_timing=False,
                        sync_boundaries=False,
                        use_cuda_events=False,
                    )
                stats_before = runtime.stats()
                mem_before = _memory_snapshot(reset_peak=True)
                inst.install()
                inst.reset_stats()
                target_run = run_profile_request(
                    model,
                    tokenizer,
                    spec["target"],
                    runtime=runtime,
                    device=device,
                    eos_ids=bundle["eos_ids"],
                    max_new_tokens=args.output_tokens,
                    min_new_tokens=args.output_tokens,
                    annotate_prefix=None,
                    phase_setter=inst.set_phase,
                    record_timing=True,
                    sync_boundaries=True,
                    use_cuda_events=True,
                )
                inst.set_phase(None)
                method_stats = inst.snapshot()
                inst.uninstall()
                stats_after = runtime.stats()
                mem_after = _memory_snapshot(reset_peak=False)
            finally:
                with contextlib.suppress(Exception):
                    inst.uninstall()
                close_error = _close_runtime(runtime)
            if close_error:
                raise RuntimeError(
                    f"instrument runtime close failed for {mode}/{scenario}: {close_error}"
                )
            result = _scenario_timing_output(
                model_id=bundle["model_id"],
                mode=mode,
                scenario=scenario,
                spec=spec,
                runtime=runtime,
                seed_run=seed_run,
                target_run=target_run,
                stats_before=stats_before,
                stats_after=stats_after,
                mem_before=mem_before,
                mem_after=mem_after,
                close_error=close_error,
            )
            result["methods"] = method_stats
            scenarios.append(result)
    telemetry_summary = telemetry.summary()
    return {
        "phase": "instrument",
        "model_id": bundle["model_id"],
        "model_slug": model_slug(bundle["model_id"]),
        "mode": mode,
        "cache_config": mode_cache_config(mode, config),
        "output_tokens": args.output_tokens,
        "seed_output_tokens": args.seed_output_tokens,
        "warmup_ms": warmup_ms,
        "scenarios": scenarios,
        "telemetry": telemetry_summary,
        "completed_at": time.time(),
    }


def _gzip_file(raw_path: Path) -> Path:
    gz_path = raw_path.with_suffix(raw_path.suffix + ".gz")
    with raw_path.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    raw_path.unlink()
    return gz_path


def run_trace_phase(
    bundle: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from benchmarks.cache_profile_common import SCENARIO_LABELS

    specs = build_scenario_specs(
        bundle["model_class"], config, seed_output_tokens=args.seed_output_tokens
    )
    for name, spec in specs.items():
        spec["label"] = SCENARIO_LABELS[name]
    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    telemetry = GpuTelemetrySampler().start()
    warmup_ms = _warmup(bundle, config, mode)
    scenarios: list[dict[str, Any]] = []
    model_slug_name = model_slug(bundle["model_id"])
    with torch.inference_mode():
        for scenario in SCENARIOS:
            spec = specs[scenario]
            model = bundle["model"]
            tokenizer = bundle["tokenizer"]
            device = bundle["device"]
            runtime = _make_runtime(model, mode, config)
            close_error: str | None = None
            inst = CacheMethodInstrumentation(mode="trace", record_prefix="P2M:")
            try:
                seed_run = None
                if spec["seed"] is not None:
                    seed_run = run_profile_request(
                        model,
                        tokenizer,
                        spec["seed"],
                        runtime=runtime,
                        device=device,
                        eos_ids=bundle["eos_ids"],
                        max_new_tokens=spec["seed_output_tokens"],
                        min_new_tokens=spec["seed_output_tokens"],
                        record_timing=False,
                        sync_boundaries=False,
                        use_cuda_events=False,
                    )
                stats_before = runtime.stats()
                mem_before = _memory_snapshot(reset_peak=True)
                prefix = f"P2|{model_slug_name}|{mode}|{scenario}"
                inst.install()
                inst.reset_stats()
                raw_path = trace_dir / f"{scenario}.json"
                profile_started = time.perf_counter()
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=False,
                    profile_memory=True,
                    with_stack=False,
                ) as prof:
                    target_run = run_profile_request(
                        model,
                        tokenizer,
                        spec["target"],
                        runtime=runtime,
                        device=device,
                        eos_ids=bundle["eos_ids"],
                        max_new_tokens=args.trace_output_tokens,
                        min_new_tokens=args.trace_output_tokens,
                        annotate_prefix=prefix,
                        phase_setter=None,
                        record_timing=True,
                        sync_boundaries=False,
                        use_cuda_events=False,
                        record_phase_functions=True,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                profile_elapsed_s = time.perf_counter() - profile_started
                inst.uninstall()
                export_start = time.perf_counter()
                prof.export_chrome_trace(str(raw_path))
                export_s = time.perf_counter() - export_start
                raw_bytes = raw_path.stat().st_size
                gz_path = _gzip_file(raw_path)
                gz_bytes = gz_path.stat().st_size
                stats_after = runtime.stats()
                mem_after = _memory_snapshot(reset_peak=False)
            finally:
                with contextlib.suppress(Exception):
                    inst.uninstall()
                close_error = _close_runtime(runtime)
            if close_error:
                raise RuntimeError(
                    f"trace runtime close failed for {mode}/{scenario}: {close_error}"
                )
            result = _scenario_timing_output(
                model_id=bundle["model_id"],
                mode=mode,
                scenario=scenario,
                spec=spec,
                runtime=runtime,
                seed_run=seed_run,
                target_run=target_run,
                stats_before=stats_before,
                stats_after=stats_after,
                mem_before=mem_before,
                mem_after=mem_after,
                close_error=close_error,
            )
            result.update(
                {
                    "trace_path": str(gz_path),
                    "trace_raw_bytes": raw_bytes,
                    "trace_gzip_bytes": gz_bytes,
                    "profile_elapsed_s": profile_elapsed_s,
                    "export_elapsed_s": export_s,
                    "trace_output_tokens": args.trace_output_tokens,
                }
            )
            scenarios.append(result)
    telemetry_summary = telemetry.summary()
    return {
        "phase": "trace",
        "model_id": bundle["model_id"],
        "model_slug": model_slug_name,
        "mode": mode,
        "cache_config": mode_cache_config(mode, config),
        "trace_output_tokens": args.trace_output_tokens,
        "seed_output_tokens": args.seed_output_tokens,
        "warmup_ms": warmup_ms,
        "scenarios": scenarios,
        "telemetry": telemetry_summary,
        "completed_at": time.time(),
    }


def run_nsys_phase(
    bundle: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from benchmarks.cache_profile_common import SCENARIO_LABELS

    specs = build_scenario_specs(
        bundle["model_class"], config, seed_output_tokens=args.seed_output_tokens
    )
    for name, spec in specs.items():
        spec["label"] = SCENARIO_LABELS[name]
    telemetry = GpuTelemetrySampler().start()
    warmup_ms = _warmup(bundle, config, mode)
    scenarios: list[dict[str, Any]] = []
    slug = model_slug(bundle["model_id"])
    with torch.inference_mode():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        try:
            for scenario in SCENARIOS:
                spec = specs[scenario]
                model = bundle["model"]
                tokenizer = bundle["tokenizer"]
                device = bundle["device"]
                runtime = _make_runtime(model, mode, config)
                close_error: str | None = None
                try:
                    seed_run = None
                    if spec["seed"] is not None:
                        seed_run = run_profile_request(
                            model,
                            tokenizer,
                            spec["seed"],
                            runtime=runtime,
                            device=device,
                            eos_ids=bundle["eos_ids"],
                            max_new_tokens=spec["seed_output_tokens"],
                            min_new_tokens=spec["seed_output_tokens"],
                            annotate_prefix=f"P2SEED|{slug}|{mode}|{scenario}",
                            record_timing=True,
                            sync_boundaries=True,
                            use_cuda_events=False,
                        )
                    stats_before = runtime.stats()
                    target_run = run_profile_request(
                        model,
                        tokenizer,
                        spec["target"],
                        runtime=runtime,
                        device=device,
                        eos_ids=bundle["eos_ids"],
                        max_new_tokens=args.nsys_output_tokens,
                        min_new_tokens=args.nsys_output_tokens,
                        annotate_prefix=f"P2|{slug}|{mode}|{scenario}",
                        record_timing=True,
                        sync_boundaries=True,
                        use_cuda_events=False,
                    )
                    stats_after = runtime.stats()
                finally:
                    close_error = _close_runtime(runtime)
                if close_error:
                    raise RuntimeError(
                        f"nsys runtime close failed for {mode}/{scenario}: {close_error}"
                    )
                scenarios.append(
                    {
                        "model_id": bundle["model_id"],
                        "mode": mode,
                        "scenario": scenario,
                        "scenario_label": spec.get("label"),
                        "seed_kind": spec.get("seed_kind"),
                        "seed_tokens_prompt": len(seed_run["prompt_ids"])
                        if seed_run
                        else 0,
                        "seed_output_tokens": seed_run["generated_tokens"]
                        if seed_run
                        else 0,
                        "prompt_tokens": target_run["prompt_tokens"],
                        "output_tokens": target_run["generated_tokens"],
                        "tokens": target_run["tokens"],
                        "finish_reason": target_run["finish_reason"],
                        "match": target_run["match"],
                        "runtime_stats_before": stats_before,
                        "runtime_stats_after": stats_after,
                        "runtime_stats_delta": _stats_delta(stats_before, stats_after),
                    }
                )
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
    telemetry_summary = telemetry.summary()
    return {
        "phase": "nsys",
        "model_id": bundle["model_id"],
        "model_slug": slug,
        "mode": mode,
        "cache_config": mode_cache_config(mode, config),
        "nsys_output_tokens": args.nsys_output_tokens,
        "seed_output_tokens": args.seed_output_tokens,
        "warmup_ms": warmup_ms,
        "scenarios": scenarios,
        "telemetry": telemetry_summary,
        "completed_at": time.time(),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=MODEL_ORDER)
    parser.add_argument("--mode", required=True, choices=MODE_ORDER)
    parser.add_argument(
        "--phase", required=True, choices=["timing", "instrument", "trace", "nsys"]
    )
    parser.add_argument("--config", default=str(REPO_ROOT / "benchmarks/configs/cache_modes.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace-dir", default=None)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--timing-repeats", type=int, default=1)
    parser.add_argument("--trace-output-tokens", type=int, default=4)
    parser.add_argument("--nsys-output-tokens", type=int, default=4)
    parser.add_argument("--seed-output-tokens", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--gpu-memory-utilization", type=int, default=80)
    parser.add_argument(
        "--capture-nsys",
        action="store_true",
        help="accepted for wrapper symmetry; nsys phase always starts/stops CUDA profiler API",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.phase == "trace" and not args.trace_dir:
        raise SystemExit("--trace-dir is required for --phase trace")
    config = load_benchmark_config(Path(args.config))
    bundle = load_model_bundle(
        args.model_id,
        device_name=args.device,
        dtype_name=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    if args.phase == "timing":
        payload = run_timing_phase(bundle, config, args.mode, args)
    elif args.phase == "instrument":
        payload = run_instrument_phase(bundle, config, args.mode, args)
    elif args.phase == "trace":
        payload = run_trace_phase(bundle, config, args.mode, args)
    else:
        payload = run_nsys_phase(bundle, config, args.mode, args)
    _write_json(Path(args.output), payload)
    print(
        f"[worker] {args.phase} {args.model_id} {args.mode} -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
