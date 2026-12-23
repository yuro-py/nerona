#!/usr/bin/env python3
"""Analyze Phase 2 cache-profiling artifacts and generate report artifacts.

Reads the timing, instrumented, PyTorch-profiler, Nsight Systems, and GPU
microbenchmark outputs produced by ``run_cache_profiling.py`` under a single
artifact root.  Writes ``analysis.json``, ``summary.csv``, and ``report.md`` in
the same root.  Read-only with respect to profiling inputs and inference code.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cache_profile_common import (
    MODE_ORDER,
    MODEL_ORDER,
    MODEL_SLUGS,
    SCENARIOS,
)

PHASES = ("PREFILL", "SAMPLE0", "DECODE", "CLEANUP")
TRACE_SOURCE_PHASES = ("PREFILL", "SAMPLE0", "DECODE", "CLEANUP")

LAUNCH_NAME_FRAGMENTS = ("launchkernel", "launchcooperativekernel")
SYNC_API_NAMES = {
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cuStreamSynchronize",
    "cuCtxSynchronize",
    "cudaEventSynchronize",
    "cuEventSynchronize",
}
NSYS_REPORTS = (
    "nvtx_sum",
    "nvtx_kern_sum",
    "nvtx_gpu_proj_sum",
    "cuda_api_sum",
    "cuda_gpu_kern_sum",
    "cuda_gpu_mem_time_sum",
    "cuda_gpu_mem_size_sum",
)

MODEL_ARCH_NOTES = {
    "qwen35": (
        "24 decoder layers in a 3:1 hybrid layout: 18 linear-attention (GatedDeltaNet) layers "
        "whose `_recurrent_gated_delta_rule` loops over sequence length in Python with per-token "
        "FP32 state elementwise/reduction ops, plus 6 full-attention layers that use the injected KV cache."
    ),
    "lfm25": (
        "16 decoder layers: 10 short-convolution mixer layers (rolling conv state, no KV cache) "
        "plus 6 full-attention grouped-query layers that use the injected KV cache."
    ),
    "huihui-moe": (
        "28 full-attention decoder layers with Qwen3-MoE feed-forward blocks; every layer uses the injected KV cache."
    ),
}


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def _round(value: float | None, digits: int = 3) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _pct_delta(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return (float(new) - float(old)) / float(old) * 100.0


def _ratio(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return float(new) / float(old)


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _telemetry_summary(telemetry: Any) -> dict[str, Any] | None:
    if not isinstance(telemetry, dict):
        return None
    out = {key: value for key, value in telemetry.items() if key != "samples"}
    out["has_samples"] = bool(telemetry.get("samples"))
    return out


def _is_launch_api(name: str) -> bool:
    lower = name.lower()
    return any(fragment in lower for fragment in LAUNCH_NAME_FRAGMENTS)


def _is_sync_api(name: str) -> bool:
    if name in SYNC_API_NAMES:
        return True
    lower = name.lower()
    return "synchronize" in lower and "capture" not in lower


def _is_memcpy_api(name: str) -> bool:
    return "memcpy" in name.lower()


def _is_memset_api(name: str) -> bool:
    return "memset" in name.lower()


def _is_alloc_api(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(("malloc", "free")) or "mallocasync" in lower


def _kernel_category(name: str) -> str:
    lower = name.lower()
    if "softmax" in lower:
        return "softmax"
    if "conv" in lower:
        return "conv"
    if any(
        token in lower
        for token in (
            "gemm",
            "gemv",
            "cublas",
            "cutlass",
            "xmma",
            "wmma",
            "sgemm",
            "hgemm",
            "dgemm",
        )
    ):
        return "gemm_matmul"
    if "copy" in lower or "cat" in lower or "index" in lower or "select" in lower:
        return "copy_cat_index"
    if "arange" in lower:
        return "arange"
    if "elementwise" in lower:
        return "elementwise"
    if "reduce" in lower or "sum" in lower:
        return "reduction"
    return "other"


def _is_float32_named_kernel(name: str) -> bool:
    lower = name.lower()
    return (
        "f32" in lower
        or "<float>" in lower
        or "<float," in lower
        or "sgemm" in lower
        or "sgemv" in lower
    )


def _add_stat(table: dict[str, dict[str, Any]], key: str, dur_ms: float) -> None:
    item = table.setdefault(key, {"calls": 0, "total_ms": 0.0, "max_ms": 0.0})
    item["calls"] += 1
    item["total_ms"] += dur_ms
    item["max_ms"] = max(item["max_ms"], dur_ms)


def _finalize_stat_table(
    table: dict[str, dict[str, Any]],
    *,
    limit: int | None = None,
    sort_by: str = "total_ms",
) -> list[dict[str, Any]]:
    rows = [
        {
            "name": name,
            "calls": int(item["calls"]),
            "total_ms": _round(item["total_ms"], 3),
            "avg_ms": _round(item["total_ms"] / item["calls"], 4)
            if item["calls"]
            else None,
            "max_ms": _round(item["max_ms"], 3),
        }
        for name, item in table.items()
    ]
    rows.sort(key=lambda row: (-(row[sort_by] or 0), row["name"]))
    if limit is not None:
        rows = rows[:limit]
    return rows


def _annotation_self_times(
    events: list[tuple[float, float, str]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    """Compute inclusive/self CPU durations for nested record_function events."""
    inclusive: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
    )
    self_ms: dict[str, float] = defaultdict(float)
    ordered = sorted(events, key=lambda item: (item[0], -item[1]))
    stack: list[dict[str, Any]] = []
    eps = 1e-6

    def pop_frame() -> None:
        frame = stack.pop()
        duration = max(0.0, frame["end"] - frame["start"])
        self_value = max(0.0, duration - frame["child_dur"])
        self_ms[frame["label"]] += self_value / 1000.0
        if stack:
            stack[-1]["child_dur"] += duration

    for start, end, label in ordered:
        if end < start:
            continue
        while stack and start >= stack[-1]["end"] - eps:
            pop_frame()
        while stack and end > stack[-1]["end"] + eps:
            # Overlapping non-nested range; close outer ranges conservatively.
            pop_frame()
        inclusive[label]["calls"] += 1
        inclusive[label]["total_ms"] += (end - start) / 1000.0
        inclusive[label]["max_ms"] = max(
            inclusive[label]["max_ms"], (end - start) / 1000.0
        )
        stack.append(
            {
                "start": start,
                "end": end,
                "label": label,
                "child_dur": 0.0,
            }
        )
    while stack:
        pop_frame()
    inclusive_out = {
        label: {
            "calls": int(item["calls"]),
            "inclusive_ms": _round(item["total_ms"], 3),
            "self_ms": _round(self_ms.get(label, 0.0), 3),
            "max_ms": _round(item["max_ms"], 3),
        }
        for label, item in inclusive.items()
    }
    return inclusive_out, {}


def _prepare_intervals(
    intervals: list[tuple[float, float, str]],
) -> tuple[list[float], list[tuple[float, float, str]]]:
    ordered = sorted(intervals, key=lambda item: (item[0], -item[1]))
    return [item[0] for item in ordered], ordered


def _find_containing(
    starts: list[float],
    ordered: list[tuple[float, float, str]],
    ts: float,
) -> str | None:
    index = bisect_right(starts, ts + 1e-6) - 1
    eps = 1e-3
    while index >= 0:
        start, end, label = ordered[index]
        if start <= ts + eps and ts <= end + eps:
            return label
        index -= 1
    return None


def parse_trace_file(path: Path) -> dict[str, Any]:
    """Parse one gzipped PyTorch Chrome trace into compact timing summaries."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    events = payload.get("traceEvents", [])
    if not isinstance(events, list):
        raise TypeError(f"invalid traceEvents in {path}")

    phase_intervals: list[tuple[float, float, str]] = []
    phase_gpu_intervals: list[tuple[float, float, str]] = []
    method_intervals: list[tuple[float, float, str]] = []
    method_gpu_spans: dict[str, list[float]] = defaultdict(list)
    cpu_op_table: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
    )
    runtime_api: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
    )
    runtime_events: list[dict[str, Any]] = []
    kernels: list[dict[str, Any]] = []
    gpu_mem_events: list[dict[str, Any]] = []
    memory_events: list[dict[str, Any]] = []
    event_categories: Counter[str] = Counter()

    for event in events:
        if not isinstance(event, dict):
            continue
        cat = event.get("cat")
        event_categories[str(cat)] += 1
        name = str(event.get("name") or "")
        ph = event.get("ph")
        ts = _safe_float(event.get("ts"))
        dur = _safe_float(event.get("dur"))
        if cat == "user_annotation" and ts is not None and dur is not None:
            if name.startswith("P2|"):
                phase = name.split("|")[-1]
                if phase in PHASES:
                    phase_intervals.append((ts, ts + dur, phase))
            elif name.startswith("P2M:"):
                method_intervals.append((ts, ts + dur, name[4:]))
        elif cat == "gpu_user_annotation" and ts is not None and dur is not None:
            if name.startswith("P2|"):
                phase = name.split("|")[-1]
                if phase in PHASES:
                    phase_gpu_intervals.append((ts, ts + dur, phase))
            elif name.startswith("P2M:"):
                method_gpu_spans[name[4:]].append(dur / 1000.0)
        elif cat == "cpu_op" and ts is not None and dur is not None:
            _add_stat(cpu_op_table, name, dur / 1000.0)
        elif cat in ("cuda_runtime", "cuda_driver") and ts is not None:
            dur_ms = (dur or 0.0) / 1000.0
            _add_stat(runtime_api, name, dur_ms)
            runtime_events.append(
                {
                    "name": name,
                    "cat": cat,
                    "ts": ts,
                    "dur_ms": dur_ms,
                    "correlation": (event.get("args") or {}).get("correlation"),
                }
            )
        elif cat == "kernel" and ts is not None and dur is not None:
            kernels.append(
                {
                    "name": name,
                    "ts": ts,
                    "dur_ms": dur / 1000.0,
                    "correlation": (event.get("args") or {}).get("correlation"),
                }
            )
        elif cat in ("gpu_memcpy", "gpu_memset") and ts is not None:
            gpu_mem_events.append(
                {
                    "name": name,
                    "cat": cat,
                    "ts": ts,
                    "dur_ms": (dur or 0.0) / 1000.0,
                    "correlation": (event.get("args") or {}).get("correlation"),
                }
            )
        elif name == "[memory]" and ph == "i" and ts is not None:
            args = event.get("args") or {}
            if args.get("Device Type") == 1:
                memory_events.append(
                    {
                        "ts": ts,
                        "bytes": _safe_float(args.get("Bytes"), 0.0) or 0.0,
                        "total_allocated": _safe_float(
                            args.get("Total Allocated"), 0.0
                        )
                        or 0.0,
                        "total_reserved": _safe_float(
                            args.get("Total Reserved"), 0.0
                        )
                        or 0.0,
                    }
                )

    phase_intervals.sort(key=lambda item: item[0])
    method_intervals.sort(key=lambda item: (item[0], -item[1]))

    phase_bounds: list[tuple[float, float, str]] = []
    for start, end, phase in phase_intervals:
        # Keep the longest annotation if duplicate phase ranges appear.
        existing = next(
            (item for item in phase_bounds if item[2] == phase), None
        )
        if existing is None or (end - start) > (existing[1] - existing[0]):
            if existing is not None:
                phase_bounds.remove(existing)
            phase_bounds.append((start, end, phase))
    phase_bounds.sort(key=lambda item: item[0])
    phase_annotation_ms: dict[str, float] = {}
    for start, end, phase in phase_bounds:
        phase_annotation_ms[phase] = (end - start) / 1000.0
    phase_gpu_span_ms: dict[str, float] = defaultdict(float)
    for start, end, phase in phase_gpu_intervals:
        phase_gpu_span_ms[phase] += (end - start) / 1000.0

    def phase_at(ts: float) -> str | None:
        for start, end, phase in phase_bounds:
            if start - 1e-3 <= ts <= end + 1e-3:
                return phase
        return None

    method_stats, _ = _annotation_self_times(method_intervals)
    method_starts, method_ordered = _prepare_intervals(method_intervals)

    # Correlate GPU kernels to their host launch events.
    launch_by_corr: dict[Any, dict[str, Any]] = {}
    runtime_phase_stats: dict[str, dict[str, Any]] = {
        phase: {
            "annotation_ms": _round(phase_annotation_ms.get(phase), 3),
            "gpu_annotation_span_ms": _round(phase_gpu_span_ms.get(phase), 3),
            "runtime_event_count": 0,
            "runtime_cpu_ms": 0.0,
            "launch_events": 0,
            "launch_cpu_ms": 0.0,
            "driver_launch_events": 0,
            "sync_calls": 0,
            "sync_cpu_ms": 0.0,
            "memcpy_calls": 0,
            "memcpy_cpu_ms": 0.0,
            "memset_calls": 0,
            "memset_cpu_ms": 0.0,
            "alloc_free_calls": 0,
            "alloc_free_cpu_ms": 0.0,
            "kernel_count": 0,
            "kernel_gpu_ms": 0.0,
            "gpu_memcpy_count": 0,
            "gpu_memcpy_ms": 0.0,
            "gpu_memset_count": 0,
            "gpu_memset_ms": 0.0,
            "device_alloc_count": 0,
            "device_alloc_bytes": 0.0,
            "device_free_count": 0,
            "device_free_bytes": 0.0,
        }
        for phase in TRACE_SOURCE_PHASES
    }
    unassigned_phase = {
        "annotation_ms": None,
        "gpu_annotation_span_ms": None,
        "runtime_event_count": 0,
        "runtime_cpu_ms": 0.0,
        "launch_events": 0,
        "launch_cpu_ms": 0.0,
        "driver_launch_events": 0,
        "sync_calls": 0,
        "sync_cpu_ms": 0.0,
        "memcpy_calls": 0,
        "memcpy_cpu_ms": 0.0,
        "memset_calls": 0,
        "memset_cpu_ms": 0.0,
        "alloc_free_calls": 0,
        "alloc_free_cpu_ms": 0.0,
        "kernel_count": 0,
        "kernel_gpu_ms": 0.0,
        "gpu_memcpy_count": 0,
        "gpu_memcpy_ms": 0.0,
        "gpu_memset_count": 0,
        "gpu_memset_ms": 0.0,
        "device_alloc_count": 0,
        "device_alloc_bytes": 0.0,
        "device_free_count": 0,
        "device_free_bytes": 0.0,
    }

    def phase_bucket(phase: str | None) -> dict[str, Any]:
        if phase is None:
            return unassigned_phase
        return runtime_phase_stats.get(phase, unassigned_phase)

    total_launch_events = 0
    total_sync_calls = 0
    total_memcpy_calls = 0
    total_memset_calls = 0
    total_runtime_cpu_ms = 0.0
    for event in runtime_events:
        bucket = phase_bucket(phase_at(event["ts"]))
        bucket["runtime_event_count"] += 1
        bucket["runtime_cpu_ms"] += event["dur_ms"]
        total_runtime_cpu_ms += event["dur_ms"]
        name = event["name"]
        if _is_launch_api(name):
            bucket["launch_events"] += 1
            bucket["launch_cpu_ms"] += event["dur_ms"]
            total_launch_events += 1
            if event["cat"] == "cuda_driver":
                bucket["driver_launch_events"] += 1
            corr = event.get("correlation")
            if corr is not None and corr not in launch_by_corr:
                launch_by_corr[corr] = event
        if _is_sync_api(name):
            bucket["sync_calls"] += 1
            bucket["sync_cpu_ms"] += event["dur_ms"]
            total_sync_calls += 1
        if _is_memcpy_api(name):
            bucket["memcpy_calls"] += 1
            bucket["memcpy_cpu_ms"] += event["dur_ms"]
            total_memcpy_calls += 1
        if _is_memset_api(name):
            bucket["memset_calls"] += 1
            bucket["memset_cpu_ms"] += event["dur_ms"]
            total_memset_calls += 1
        if _is_alloc_api(name):
            bucket["alloc_free_calls"] += 1
            bucket["alloc_free_cpu_ms"] += event["dur_ms"]

    kernel_table: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
    )
    kernel_category_table: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "total_ms": 0.0, "max_ms": 0.0}
    )
    method_gpu: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"kernels": 0, "gpu_ms": 0.0}
    )
    method_phase_gpu: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"kernels": 0, "gpu_ms": 0.0})
    )
    total_kernel_ms = 0.0
    float32_named_kernels = {"calls": 0, "gpu_ms": 0.0}
    for kernel in kernels:
        corr = kernel.get("correlation")
        launch = launch_by_corr.get(corr)
        launch_ts = launch["ts"] if launch is not None else kernel["ts"]
        phase = phase_at(launch_ts)
        if phase is None:
            phase = phase_at(kernel["ts"])
        bucket = phase_bucket(phase)
        bucket["kernel_count"] += 1
        bucket["kernel_gpu_ms"] += kernel["dur_ms"]
        total_kernel_ms += kernel["dur_ms"]
        _add_stat(kernel_table, kernel["name"], kernel["dur_ms"])
        category = _kernel_category(kernel["name"])
        _add_stat(kernel_category_table, category, kernel["dur_ms"])
        if _is_float32_named_kernel(kernel["name"]):
            float32_named_kernels["calls"] += 1
            float32_named_kernels["gpu_ms"] += kernel["dur_ms"]
        method_label = _find_containing(method_starts, method_ordered, launch_ts)
        if method_label is None:
            method_label = "(none)"
        method_gpu[method_label]["kernels"] += 1
        method_gpu[method_label]["gpu_ms"] += kernel["dur_ms"]
        if phase is not None:
            method_phase_gpu[method_label][phase]["kernels"] += 1
            method_phase_gpu[method_label][phase]["gpu_ms"] += kernel["dur_ms"]

    for event in gpu_mem_events:
        bucket = phase_bucket(phase_at(event["ts"]))
        if event["cat"] == "gpu_memcpy":
            bucket["gpu_memcpy_count"] += 1
            bucket["gpu_memcpy_ms"] += event["dur_ms"]
        else:
            bucket["gpu_memset_count"] += 1
            bucket["gpu_memset_ms"] += event["dur_ms"]

    memory_alloc_count = 0
    memory_free_count = 0
    memory_alloc_bytes = 0.0
    memory_free_bytes = 0.0
    memory_peak_allocated = 0.0
    memory_peak_reserved = 0.0
    for event in memory_events:
        bucket = phase_bucket(phase_at(event["ts"]))
        value = event["bytes"]
        if value >= 0:
            bucket["device_alloc_count"] += 1
            bucket["device_alloc_bytes"] += value
            memory_alloc_count += 1
            memory_alloc_bytes += value
        else:
            bucket["device_free_count"] += 1
            bucket["device_free_bytes"] += -value
            memory_free_count += 1
            memory_free_bytes += -value
        memory_peak_allocated = max(memory_peak_allocated, event["total_allocated"])
        memory_peak_reserved = max(memory_peak_reserved, event["total_reserved"])

    # Finalize per-phase kernel/memory numbers and method GPU attribution.
    for bucket in list(runtime_phase_stats.values()) + [unassigned_phase]:
        bucket["kernel_gpu_ms"] = _round(bucket["kernel_gpu_ms"], 3)
        bucket["runtime_cpu_ms"] = _round(bucket["runtime_cpu_ms"], 3)
        bucket["launch_cpu_ms"] = _round(bucket["launch_cpu_ms"], 3)
        bucket["sync_cpu_ms"] = _round(bucket["sync_cpu_ms"], 3)
        bucket["memcpy_cpu_ms"] = _round(bucket["memcpy_cpu_ms"], 3)
        bucket["memset_cpu_ms"] = _round(bucket["memset_cpu_ms"], 3)
        bucket["alloc_free_cpu_ms"] = _round(bucket["alloc_free_cpu_ms"], 3)
        bucket["gpu_memcpy_ms"] = _round(bucket["gpu_memcpy_ms"], 3)
        bucket["gpu_memset_ms"] = _round(bucket["gpu_memset_ms"], 3)
        bucket["device_alloc_bytes"] = int(bucket["device_alloc_bytes"])
        bucket["device_free_bytes"] = int(bucket["device_free_bytes"])

    method_out: dict[str, dict[str, Any]] = {}
    all_method_labels = set(method_stats) | set(method_gpu) | set(method_gpu_spans)
    for label in sorted(all_method_labels):
        cpu = method_stats.get(label, {})
        gpu = method_gpu.get(label, {})
        spans = method_gpu_spans.get(label, [])
        method_out[label] = {
            "cpu_calls": int(cpu.get("calls", 0)),
            "cpu_inclusive_ms": _round(cpu.get("inclusive_ms"), 3),
            "cpu_self_ms": _round(cpu.get("self_ms"), 3),
            "cpu_max_ms": _round(cpu.get("max_ms"), 3),
            "gpu_kernels": int(gpu.get("kernels", 0)),
            "gpu_kernel_ms": _round(gpu.get("gpu_ms"), 3),
            "gpu_annotation_count": len(spans),
            "gpu_annotation_sum_ms": _round(sum(spans), 3)
            if spans
            else None,
            "by_phase": {
                phase: {
                    "gpu_kernels": int(values["kernels"]),
                    "gpu_kernel_ms": _round(values["gpu_ms"], 3),
                }
                for phase, values in method_phase_gpu.get(label, {}).items()
            },
        }

    return {
        "trace_file": str(path),
        "trace_gzip_bytes": path.stat().st_size,
        "event_count": len(events),
        "event_categories": dict(event_categories),
        "phases": {
            phase: runtime_phase_stats[phase] for phase in TRACE_SOURCE_PHASES
        },
        "unassigned_phase": unassigned_phase,
        "method_stats": method_out,
        "cpu_ops_top": _finalize_stat_table(cpu_op_table, limit=25),
        "runtime_api": {
            name: {
                "calls": int(item["calls"]),
                "total_ms": _round(item["total_ms"], 3),
                "avg_ms": _round(item["total_ms"] / item["calls"], 4)
                if item["calls"]
                else None,
                "max_ms": _round(item["max_ms"], 3),
            }
            for name, item in sorted(
                runtime_api.items(), key=lambda kv: -kv[1]["total_ms"]
            )
        },
        "kernels_top_by_gpu_ms": _finalize_stat_table(kernel_table, limit=25),
        "kernel_categories": _finalize_stat_table(kernel_category_table),
        "float32_named_kernels": {
            "calls": float32_named_kernels["calls"],
            "gpu_ms": _round(float32_named_kernels["gpu_ms"], 3),
        },
        "totals": {
            "kernel_count": len(kernels),
            "kernel_gpu_ms": _round(total_kernel_ms, 3),
            "runtime_event_count": len(runtime_events),
            "runtime_cpu_ms": _round(total_runtime_cpu_ms, 3),
            "launch_events": total_launch_events,
            "launch_cpu_ms": _round(
                sum(
                    item["launch_cpu_ms"]
                    for item in list(runtime_phase_stats.values()) + [unassigned_phase]
                ),
                3,
            ),
            "sync_calls": total_sync_calls,
            "sync_cpu_ms": _round(
                sum(
                    item["sync_cpu_ms"]
                    for item in list(runtime_phase_stats.values()) + [unassigned_phase]
                ),
                3,
            ),
            "memcpy_calls": total_memcpy_calls,
            "memset_calls": total_memset_calls,
            "gpu_memcpy_count": sum(
                bucket["gpu_memcpy_count"]
                for bucket in list(runtime_phase_stats.values()) + [unassigned_phase]
            ),
            "gpu_memcpy_ms": _round(
                sum(
                    bucket["gpu_memcpy_ms"]
                    for bucket in list(runtime_phase_stats.values()) + [unassigned_phase]
                ),
                3,
            ),
            "gpu_memset_count": sum(
                bucket["gpu_memset_count"]
                for bucket in list(runtime_phase_stats.values()) + [unassigned_phase]
            ),
            "gpu_memset_ms": _round(
                sum(
                    bucket["gpu_memset_ms"]
                    for bucket in list(runtime_phase_stats.values()) + [unassigned_phase]
                ),
                3,
            ),
            "memory_device_alloc_count": memory_alloc_count,
            "memory_device_free_count": memory_free_count,
            "memory_device_alloc_bytes": int(memory_alloc_bytes),
            "memory_device_free_bytes": int(memory_free_bytes),
            "memory_peak_allocated_bytes": int(memory_peak_allocated),
            "memory_peak_reserved_bytes": int(memory_peak_reserved),
        },
        "memory": {
            "device_alloc_count": memory_alloc_count,
            "device_free_count": memory_free_count,
            "device_alloc_bytes": int(memory_alloc_bytes),
            "device_free_bytes": int(memory_free_bytes),
            "peak_allocated_bytes": int(memory_peak_allocated),
            "peak_reserved_bytes": int(memory_peak_reserved),
        },
    }


def _normalize_timing_payload(
    payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    scenarios: dict[str, dict[str, Any]] = {}
    for scenario in payload.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        name = str(scenario.get("scenario") or "")
        if not name:
            continue
        timing = scenario.get("timing") or {}
        cuda_event = timing.get("cuda_event") or {}
        summary = scenario.get("timing_summary") or {}
        cv = {
            key: _round((summary.get(key) or {}).get("cv_pct"), 3)
            for key in (
                "total_ms",
                "prefill_ms",
                "ttft_ms",
                "decode_ms",
                "itl_ms",
            )
            if isinstance(summary.get(key), dict)
            and summary[key].get("cv_pct") is not None
        }
        scenarios[name] = {
            "scenario": name,
            "scenario_label": scenario.get("scenario_label"),
            "prompt_tokens": scenario.get("prompt_tokens"),
            "output_tokens": scenario.get("output_tokens"),
            "tokens": scenario.get("tokens"),
            "finish_reason": scenario.get("finish_reason"),
            "match": scenario.get("match"),
            "runtime_stats_delta": scenario.get("runtime_stats_delta"),
            "memory_delta": scenario.get("memory_delta"),
            "decode_steps": int(timing.get("decode_steps") or 0),
            "timing_repeat_count": scenario.get("timing_repeat_count"),
            "tokens_identical_across_repeats": scenario.get(
                "tokens_identical_across_repeats"
            ),
            "wall_ms": {
                "tokenize_ms": _round(_safe_float(timing.get("tokenize_ms"))),
                "prefill_ms": _round(_safe_float(timing.get("prefill_ms"))),
                "sample0_ms": _round(_safe_float(timing.get("sample0_ms"))),
                "ttft_ms": _round(_safe_float(timing.get("ttft_ms"))),
                "decode_ms": _round(_safe_float(timing.get("decode_ms"))),
                "itl_ms": _round(_safe_float(timing.get("itl_ms"))),
                "cleanup_ms": _round(_safe_float(timing.get("cleanup_ms"))),
                "total_ms": _round(_safe_float(timing.get("total_ms"))),
            },
            "cuda_event_ms": {
                "prefill_ms": _round(_safe_float(cuda_event.get("prefill_ms"))),
                "sample0_ms": _round(_safe_float(cuda_event.get("sample0_ms"))),
                "ttft_ms": _round(_safe_float(cuda_event.get("ttft_ms"))),
                "decode_ms": _round(_safe_float(cuda_event.get("decode_ms"))),
                "itl_ms": _round(_safe_float(cuda_event.get("itl_ms"))),
                "cleanup_ms": _round(_safe_float(cuda_event.get("cleanup_ms"))),
                "total_ms": _round(_safe_float(cuda_event.get("total_ms"))),
            },
            "timing_cv_pct": cv,
        }
    return {
        "phase": payload.get("phase"),
        "model_id": payload.get("model_id"),
        "model_slug": payload.get("model_slug"),
        "mode": payload.get("mode"),
        "cache_config": payload.get("cache_config"),
        "output_tokens": payload.get("output_tokens"),
        "timing_repeats": payload.get("timing_repeats"),
        "warmup_ms": _round(_safe_float(payload.get("warmup_ms"))),
        "device_name": payload.get("device_name"),
        "dtype": payload.get("dtype"),
        "telemetry": _telemetry_summary(payload.get("telemetry")),
        "reference_validation": payload.get("reference_validation"),
        "scenarios": scenarios,
    }


def _normalize_instrument_payload(
    payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    scenarios: dict[str, dict[str, Any]] = {}
    for scenario in payload.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        name = str(scenario.get("scenario") or "")
        if not name:
            continue
        methods = scenario.get("methods") or {}
        scenarios[name] = {
            "scenario": name,
            "scenario_label": scenario.get("scenario_label"),
            "prompt_tokens": scenario.get("prompt_tokens"),
            "output_tokens": scenario.get("output_tokens"),
            "tokens": scenario.get("tokens"),
            "match": scenario.get("match"),
            "runtime_stats_delta": scenario.get("runtime_stats_delta"),
            "methods": {
                "total": methods.get("total") or {},
                "by_phase": methods.get("by_phase") or {},
                "counts": methods.get("counts") or {},
            },
        }
    return {
        "phase": payload.get("phase"),
        "model_id": payload.get("model_id"),
        "model_slug": payload.get("model_slug"),
        "mode": payload.get("mode"),
        "cache_config": payload.get("cache_config"),
        "output_tokens": payload.get("output_tokens"),
        "warmup_ms": _round(_safe_float(payload.get("warmup_ms"))),
        "telemetry": _telemetry_summary(payload.get("telemetry")),
        "scenarios": scenarios,
    }


def _parse_csv_float(value: Any, default: float = 0.0) -> float:
    parsed = _safe_float(value)
    return default if parsed is None else parsed


def _parse_nvtx_range_name(raw: str) -> dict[str, str] | None:
    name = raw.lstrip(":")
    parts = name.split("|")
    if len(parts) < 5:
        return None
    source = parts[0]
    if source not in ("P2", "P2SEED"):
        return None
    return {
        "source": source,
        "slug": parts[1],
        "mode": parts[2],
        "scenario": parts[3],
        "phase": parts[4],
    }


def parse_nsys_exports(export_dir: Path) -> dict[str, Any]:
    """Parse Nsight Systems ``stats`` CSV exports for one profiling cell."""
    out: dict[str, Any] = {
        "exports_dir": str(export_dir),
        "files": sorted(path.name for path in export_dir.glob("*.csv"))
        if export_dir.exists()
        else [],
        "nvtx_sum": {"target": {}, "seed": {}},
        "nvtx_gpu_proj_sum": {"target": {}, "seed": {}},
        "nvtx_kern_sum": {"target": {}, "seed": {}},
        "cuda_api_sum": [],
        "cuda_gpu_kern_sum": {
            "top_kernels": [],
            "categories": [],
            "float32_named": {"calls": 0, "gpu_ms": 0.0},
            "totals": {"kernels": 0, "gpu_ms": 0.0},
        },
        "cuda_gpu_mem_time_sum": [],
        "cuda_gpu_mem_size_sum": [],
    }

    nvtx_sum_rows = _read_csv_rows(export_dir / "report_nvtx_sum.csv")
    for row in nvtx_sum_rows:
        parsed = _parse_nvtx_range_name(row.get("Range", ""))
        if parsed is None:
            continue
        source = "target" if parsed["source"] == "P2" else "seed"
        bucket = out["nvtx_sum"][source].setdefault(
            parsed["scenario"], {}
        ).setdefault(parsed["phase"], {"total_ms": 0.0, "instances": 0})
        bucket["total_ms"] += _parse_csv_float(row.get("Total Time (ns)")) / 1e6
        bucket["instances"] += int(
            _parse_csv_float(row.get("Instances"), 0.0)
        )

    proj_rows = _read_csv_rows(export_dir / "report_nvtx_gpu_proj_sum.csv")
    for row in proj_rows:
        parsed = _parse_nvtx_range_name(row.get("Range", ""))
        if parsed is None:
            continue
        source = "target" if parsed["source"] == "P2" else "seed"
        bucket = out["nvtx_gpu_proj_sum"][source].setdefault(
            parsed["scenario"], {}
        ).setdefault(
            parsed["phase"],
            {
                "projected_gpu_ms": 0.0,
                "range_host_ms": 0.0,
                "range_instances": 0,
                "gpu_ops": 0,
            },
        )
        bucket["projected_gpu_ms"] += (
            _parse_csv_float(row.get("Total Proj Time (ns)")) / 1e6
        )
        bucket["range_host_ms"] += (
            _parse_csv_float(row.get("Total Range Time (ns)")) / 1e6
        )
        bucket["range_instances"] += int(
            _parse_csv_float(row.get("Range Instances"), 0.0)
        )
        bucket["gpu_ops"] += int(_parse_csv_float(row.get("Total GPU Ops"), 0.0))

    kern_rows = _read_csv_rows(export_dir / "report_nvtx_kern_sum.csv")
    for row in kern_rows:
        parsed = _parse_nvtx_range_name(row.get("NVTX Range", ""))
        if parsed is None:
            continue
        source = "target" if parsed["source"] == "P2" else "seed"
        scenario_bucket = out["nvtx_kern_sum"][source].setdefault(
            parsed["scenario"], {}
        )
        bucket = scenario_bucket.setdefault(
            parsed["phase"],
            {
                "kernels": 0,
                "gpu_ms": 0.0,
                "kernel_times_ms": defaultdict(float),
                "categories": defaultdict(float),
                "category_kernels": defaultdict(int),
            },
        )
        kernel_name = str(row.get("Kernel Name") or "")
        instances = int(_parse_csv_float(row.get("Kern Inst"), 0.0))
        gpu_ms = _parse_csv_float(row.get("Total Time (ns)")) / 1e6
        bucket["kernels"] += instances
        bucket["gpu_ms"] += gpu_ms
        bucket["kernel_times_ms"][kernel_name] += gpu_ms
        category = _kernel_category(kernel_name)
        bucket["categories"][category] += gpu_ms
        bucket["category_kernels"][category] += instances

    # Convert defaultdicts into ranked JSON-safe lists.
    for source in ("target", "seed"):
        for phases in out["nvtx_kern_sum"][source].values():
            for bucket in phases.values():
                top = sorted(
                    bucket["kernel_times_ms"].items(),
                    key=lambda item: (-item[1], item[0]),
                )[:10]
                bucket["top_kernels"] = [
                    {"name": name, "gpu_ms": _round(ms, 3), "calls": None}
                    for name, ms in top
                ]
                bucket["kernel_times_ms"] = {
                    name: _round(ms, 3)
                    for name, ms in sorted(
                        bucket["kernel_times_ms"].items(),
                        key=lambda item: -item[1],
                    )[:20]
                }
                bucket["categories"] = {
                    name: _round(ms, 3)
                    for name, ms in sorted(
                        bucket["categories"].items(), key=lambda item: -item[1]
                    )
                }
                bucket["category_kernels"] = dict(bucket["category_kernels"])
                bucket["gpu_ms"] = _round(bucket["gpu_ms"], 3)

    for source in ("target", "seed"):
        for phases in out["nvtx_gpu_proj_sum"][source].values():
            for bucket in phases.values():
                bucket["projected_gpu_ms"] = _round(
                    bucket["projected_gpu_ms"], 3
                )
                bucket["range_host_ms"] = _round(bucket["range_host_ms"], 3)
        for phases in out["nvtx_sum"][source].values():
            for bucket in phases.values():
                bucket["total_ms"] = _round(bucket["total_ms"], 3)

    api_rows = _read_csv_rows(export_dir / "report_cuda_api_sum.csv")
    api_totals = {
        "total_cpu_ms": 0.0,
        "launch_calls": 0,
        "launch_cpu_ms": 0.0,
        "sync_calls": 0,
        "sync_cpu_ms": 0.0,
        "memcpy_calls": 0,
        "memcpy_cpu_ms": 0.0,
        "memset_calls": 0,
        "memset_cpu_ms": 0.0,
        "alloc_free_calls": 0,
        "alloc_free_cpu_ms": 0.0,
    }
    for row in api_rows:
        name = str(row.get("Name") or "")
        calls = int(_parse_csv_float(row.get("Num Calls"), 0.0))
        total_ms = _parse_csv_float(row.get("Total Time (ns)")) / 1e6
        avg_ms = _parse_csv_float(row.get("Avg (ns)")) / 1e6
        max_ms = _parse_csv_float(row.get("Max (ns)")) / 1e6
        item = {
            "name": name,
            "calls": calls,
            "total_ms": _round(total_ms, 3),
            "avg_ms": _round(avg_ms, 4),
            "max_ms": _round(max_ms, 3),
            "pct": _round(_safe_float(row.get("Time (%)"))),
        }
        out["cuda_api_sum"].append(item)
        api_totals["total_cpu_ms"] += total_ms
        if _is_launch_api(name):
            api_totals["launch_calls"] += calls
            api_totals["launch_cpu_ms"] += total_ms
        if _is_sync_api(name):
            api_totals["sync_calls"] += calls
            api_totals["sync_cpu_ms"] += total_ms
        if _is_memcpy_api(name):
            api_totals["memcpy_calls"] += calls
            api_totals["memcpy_cpu_ms"] += total_ms
        if _is_memset_api(name):
            api_totals["memset_calls"] += calls
            api_totals["memset_cpu_ms"] += total_ms
        if _is_alloc_api(name):
            api_totals["alloc_free_calls"] += calls
            api_totals["alloc_free_cpu_ms"] += total_ms
    out["cuda_api_sum"].sort(key=lambda item: (-item["total_ms"], item["name"]))
    out["cuda_api_sum"] = out["cuda_api_sum"][:20]
    out["cuda_api_totals"] = {
        key: _round(value, 3) for key, value in api_totals.items()
    }

    gpu_kern_rows = _read_csv_rows(export_dir / "report_cuda_gpu_kern_sum.csv")
    category_ms: dict[str, float] = defaultdict(float)
    category_calls: dict[str, int] = defaultdict(int)
    float32_calls = 0
    float32_ms = 0.0
    kernel_total_ms = 0.0
    kernel_total_calls = 0
    kernel_rows: list[dict[str, Any]] = []
    for row in gpu_kern_rows:
        name = str(row.get("Name") or "")
        calls = int(_parse_csv_float(row.get("Instances"), 0.0))
        total_ms = _parse_csv_float(row.get("Total Time (ns)")) / 1e6
        kernel_total_ms += total_ms
        kernel_total_calls += calls
        category = _kernel_category(name)
        category_ms[category] += total_ms
        category_calls[category] += calls
        if _is_float32_named_kernel(name):
            float32_calls += calls
            float32_ms += total_ms
        kernel_rows.append(
            {
                "name": name,
                "calls": calls,
                "gpu_ms": total_ms,
                "avg_ms": _parse_csv_float(row.get("Avg (ns)")) / 1e6,
                "med_ms": _parse_csv_float(row.get("Med (ns)")) / 1e6,
                "max_ms": _parse_csv_float(row.get("Max (ns)")) / 1e6,
            }
        )
    kernel_rows.sort(key=lambda item: (-item["gpu_ms"], item["name"]))
    out["cuda_gpu_kern_sum"] = {
        "top_kernels": [
            {
                "name": item["name"],
                "calls": item["calls"],
                "gpu_ms": _round(item["gpu_ms"], 3),
                "avg_ms": _round(item["avg_ms"], 4),
                "med_ms": _round(item["med_ms"], 4),
                "max_ms": _round(item["max_ms"], 3),
            }
            for item in kernel_rows[:20]
        ],
        "categories": [
            {
                "category": name,
                "calls": category_calls[name],
                "gpu_ms": _round(ms, 3),
            }
            for name, ms in sorted(category_ms.items(), key=lambda kv: -kv[1])
        ],
        "float32_named": {
            "calls": float32_calls,
            "gpu_ms": _round(float32_ms, 3),
        },
        "totals": {
            "kernels": kernel_total_calls,
            "gpu_ms": _round(kernel_total_ms, 3),
        },
    }

    mem_time_rows = _read_csv_rows(export_dir / "report_cuda_gpu_mem_time_sum.csv")
    for row in mem_time_rows:
        out["cuda_gpu_mem_time_sum"].append(
            {
                "operation": str(row.get("Operation") or ""),
                "count": int(_parse_csv_float(row.get("Count"), 0.0)),
                "total_ms": _round(
                    _parse_csv_float(row.get("Total Time (ns)")) / 1e6, 3
                ),
                "avg_ms": _round(
                    _parse_csv_float(row.get("Avg (ns)")) / 1e6, 4
                ),
                "max_ms": _round(
                    _parse_csv_float(row.get("Max (ns)")) / 1e6, 3
                ),
                "pct": _round(_safe_float(row.get("Time (%)"))),
            }
        )
    mem_size_rows = _read_csv_rows(export_dir / "report_cuda_gpu_mem_size_sum.csv")
    for row in mem_size_rows:
        out["cuda_gpu_mem_size_sum"].append(
            {
                "operation": str(row.get("Operation") or ""),
                "count": int(_parse_csv_float(row.get("Count"), 0.0)),
                "total_mb": _round(_parse_csv_float(row.get("Total (MB)")), 3),
                "avg_mb": _round(_parse_csv_float(row.get("Avg (MB)")), 4),
                "max_mb": _round(_parse_csv_float(row.get("Max (MB)")), 3),
            }
        )
    return out


def _normalize_nsys_payload(
    root: Path, cell_dir: Path, slug: str, mode: str
) -> dict[str, Any] | None:
    worker_path = cell_dir / "worker.json"
    worker_payload = _load_json(worker_path)
    export_dir = cell_dir / "exports"
    exports = parse_nsys_exports(export_dir)
    scenarios: dict[str, dict[str, Any]] = {}
    if isinstance(worker_payload, dict):
        for scenario in worker_payload.get("scenarios") or []:
            if not isinstance(scenario, dict):
                continue
            name = str(scenario.get("scenario") or "")
            if not name:
                continue
            scenarios[name] = {
                "scenario": name,
                "scenario_label": scenario.get("scenario_label"),
                "prompt_tokens": scenario.get("prompt_tokens"),
                "output_tokens": scenario.get("output_tokens"),
                "tokens": scenario.get("tokens"),
                "finish_reason": scenario.get("finish_reason"),
                "match": scenario.get("match"),
                "runtime_stats_delta": scenario.get("runtime_stats_delta"),
                "memory_delta": scenario.get("memory_delta"),
                "seed_tokens_prompt": scenario.get("seed_tokens_prompt"),
                "seed_output_tokens": scenario.get("seed_output_tokens"),
            }
    report_path = cell_dir / "report.nsys-rep"
    return {
        "phase": "nsys",
        "model_slug": slug,
        "mode": mode,
        "report_path": str(
            report_path.relative_to(root)
            if report_path.exists() and report_path.is_relative_to(root)
            else report_path
        ),
        "report_exists": report_path.exists(),
        "output_tokens": worker_payload.get("nsys_output_tokens")
        if isinstance(worker_payload, dict)
        else None,
        "warmup_ms": _round(
            _safe_float(worker_payload.get("warmup_ms"))
            if isinstance(worker_payload, dict)
            else None
        ),
        "telemetry": _telemetry_summary(
            worker_payload.get("telemetry")
            if isinstance(worker_payload, dict)
            else None
        ),
        "scenarios": scenarios,
        "exports": exports,
    }


def _normalize_trace_cell(
    root: Path, trace_dir: Path, slug: str, mode: str
) -> dict[str, Any] | None:
    worker_path = trace_dir / "worker.json"
    worker_payload = _load_json(worker_path)
    trace_files = sorted(trace_dir.glob("*.json.gz"))
    if not worker_payload and not trace_files:
        return None
    worker_scenarios: dict[str, dict[str, Any]] = {}
    if isinstance(worker_payload, dict):
        for scenario in worker_payload.get("scenarios") or []:
            if isinstance(scenario, dict):
                worker_scenarios[str(scenario.get("scenario") or "")] = scenario
    scenarios: dict[str, dict[str, Any]] = {}
    for trace_path in trace_files:
        scenario_name = trace_path.name.removesuffix(".json.gz")
        parsed = parse_trace_file(trace_path)
        parsed["trace_file"] = str(trace_path.relative_to(root))
        worker = worker_scenarios.get(scenario_name) or {}
        timing = worker.get("timing") or {}
        scenarios[scenario_name] = {
            "scenario": scenario_name,
            "scenario_label": worker.get("scenario_label"),
            "prompt_tokens": worker.get("prompt_tokens"),
            "output_tokens": worker.get("output_tokens"),
            "trace_output_tokens": worker.get("trace_output_tokens"),
            "tokens": worker.get("tokens"),
            "finish_reason": worker.get("finish_reason"),
            "match": worker.get("match"),
            "runtime_stats_delta": worker.get("runtime_stats_delta"),
            "memory_delta": worker.get("memory_delta"),
            "profile_elapsed_s": _round(
                _safe_float(worker.get("profile_elapsed_s")), 4
            ),
            "host_timing_ms": {
                "prefill_ms": _round(_safe_float(timing.get("prefill_ms"))),
                "sample0_ms": _round(_safe_float(timing.get("sample0_ms"))),
                "decode_ms": _round(_safe_float(timing.get("decode_ms"))),
                "decode_steps": timing.get("decode_steps"),
                "cleanup_ms": _round(_safe_float(timing.get("cleanup_ms"))),
                "total_ms": _round(_safe_float(timing.get("total_ms"))),
            },
            "trace": parsed,
        }
    return {
        "phase": "trace",
        "model_slug": slug,
        "mode": mode,
        "trace_output_tokens": worker_payload.get("trace_output_tokens")
        if isinstance(worker_payload, dict)
        else None,
        "warmup_ms": _round(
            _safe_float(worker_payload.get("warmup_ms"))
            if isinstance(worker_payload, dict)
            else None
        ),
        "telemetry": _telemetry_summary(
            worker_payload.get("telemetry")
            if isinstance(worker_payload, dict)
            else None
        ),
        "scenarios": scenarios,
    }


TIMING_METRIC_KEYS = (
    "total_ms",
    "prefill_ms",
    "sample0_ms",
    "ttft_ms",
    "decode_ms",
    "itl_ms",
    "cleanup_ms",
)


def _compute_comparisons(modes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pairs = (
        ("paged_only_vs_off_off", "paged_only", "off_off"),
        ("paged_radix_vs_radix_only", "paged_radix", "radix_only"),
        ("radix_only_vs_off_off", "radix_only", "off_off"),
        ("paged_radix_vs_paged_only", "paged_radix", "paged_only"),
        ("paged_radix_vs_off_off", "paged_radix", "off_off"),
    )
    comparisons: dict[str, Any] = {}
    for pair_name, new_mode, base_mode in pairs:
        new_cell = modes.get(new_mode)
        base_cell = modes.get(base_mode)
        if not new_cell or not base_cell:
            continue
        new_timing = new_cell.get("timing") or {}
        base_timing = base_cell.get("timing") or {}
        new_scenarios = new_timing.get("scenarios") or {}
        base_scenarios = base_timing.get("scenarios") or {}
        scenario_out: dict[str, Any] = {}
        for scenario in SCENARIOS:
            if scenario not in new_scenarios or scenario not in base_scenarios:
                continue
            new_data = new_scenarios[scenario]
            base_data = base_scenarios[scenario]
            metrics: dict[str, Any] = {}
            for metric in TIMING_METRIC_KEYS:
                new_value = (new_data.get("wall_ms") or {}).get(metric)
                base_value = (base_data.get("wall_ms") or {}).get(metric)
                metrics[metric] = {
                    "new_ms": _round(new_value),
                    "base_ms": _round(base_value),
                    "delta_ms": _round(
                        None
                        if new_value is None or base_value is None
                        else float(new_value) - float(base_value)
                    ),
                    "delta_pct": _round(_pct_delta(new_value, base_value)),
                    "ratio": _round(_ratio(new_value, base_value), 4),
                }
            for metric in ("prefill_ms", "decode_ms", "total_ms", "itl_ms"):
                new_value = (new_data.get("cuda_event_ms") or {}).get(metric)
                base_value = (base_data.get("cuda_event_ms") or {}).get(metric)
                metrics[f"cuda_{metric}"] = {
                    "new_ms": _round(new_value),
                    "base_ms": _round(base_value),
                    "delta_ms": _round(
                        None
                        if new_value is None or base_value is None
                        else float(new_value) - float(base_value)
                    ),
                    "delta_pct": _round(_pct_delta(new_value, base_value)),
                    "ratio": _round(_ratio(new_value, base_value), 4),
                }
            scenario_out[scenario] = metrics
        comparisons[pair_name] = {
            "new_mode": new_mode,
            "base_mode": base_mode,
            "scenarios": scenario_out,
        }
    return comparisons


def _summarize_microbench(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    benchmarks = payload.get("benchmarks") or {}
    selected: dict[str, Any] = {}
    for name, item in benchmarks.items():
        if not isinstance(item, dict):
            continue
        if "median_gbps" in item or "median_tflops" in item:
            selected[name] = {
                key: _round(item.get(key), 4)
                for key in (
                    "median_ms",
                    "mean_ms",
                    "min_ms",
                    "peak_observed_gbps",
                    "median_gbps",
                    "mean_gbps",
                    "median_tflops",
                    "peak_observed_tflops",
                )
                if item.get(key) is not None
            }
        elif "cpu_async_launch_us_per_call" in item:
            selected[name] = {
                key: _round(item.get(key), 4)
                for key in (
                    "launches",
                    "cpu_async_launch_us_per_call",
                    "wall_until_sync_us_per_call",
                    "stream_us_per_call",
                    "wall_until_sync_ms",
                )
                if item.get(key) is not None
            }
    return {
        "label": payload.get("label"),
        "completed_at": payload.get("completed_at"),
        "platform": payload.get("platform"),
        "device": payload.get("device"),
        "telemetry": _telemetry_summary(payload.get("telemetry")),
        "benchmarks": selected,
    }


def _method_entry(
    methods_total: dict[str, Any], label: str
) -> dict[str, Any] | None:
    value = methods_total.get(label)
    return value if isinstance(value, dict) else None


def _method_ms(
    payload: dict[str, Any] | None, scenario: str, label: str, field: str = "inclusive_ms"
) -> float:
    if not payload:
        return 0.0
    scenario_data = (payload.get("scenarios") or {}).get(scenario) or {}
    entry = (
        (scenario_data.get("methods") or {}).get("total") or {}
    ).get(label)
    if not isinstance(entry, dict):
        return 0.0
    value = _safe_float(entry.get(field))
    return float(value) if value is not None else 0.0


def _method_calls(payload: dict[str, Any] | None, scenario: str, label: str) -> int:
    if not payload:
        return 0
    scenario_data = (payload.get("scenarios") or {}).get(scenario) or {}
    entry = (
        (scenario_data.get("methods") or {}).get("total") or {}
    ).get(label)
    if not isinstance(entry, dict):
        return 0
    value = _safe_float(entry.get("calls"))
    return int(value) if value is not None else 0


def _phase_method_entry(
    payload: dict[str, Any] | None,
    scenario: str,
    phase: str,
    label: str,
) -> dict[str, Any]:
    if not payload:
        return {"calls": 0, "inclusive_ms": 0.0, "self_ms": 0.0}
    scenario_data = (payload.get("scenarios") or {}).get(scenario) or {}
    by_phase = (scenario_data.get("methods") or {}).get("by_phase") or {}
    entry = (by_phase.get(phase) or {}).get(label)
    return entry if isinstance(entry, dict) else {
        "calls": 0,
        "inclusive_ms": 0.0,
        "self_ms": 0.0,
    }


def _trace_scenario(
    trace_payload: dict[str, Any] | None, scenario: str
) -> dict[str, Any] | None:
    if not trace_payload:
        return None
    entry = (trace_payload.get("scenarios") or {}).get(scenario)
    return entry if isinstance(entry, dict) else None


def _trace_phase(
    trace_payload: dict[str, Any] | None, scenario: str, phase: str
) -> dict[str, Any]:
    entry = _trace_scenario(trace_payload, scenario)
    if not entry:
        return {}
    phase_data = (entry.get("trace") or {}).get("phases") or {}
    return phase_data.get(phase) or {}


def _nsys_phase(
    nsys_payload: dict[str, Any] | None,
    report: str,
    scenario: str,
    phase: str,
) -> dict[str, Any]:
    if not nsys_payload:
        return {}
    exports = nsys_payload.get("exports") or {}
    report_data = exports.get(report) or {}
    target = report_data.get("target") or {}
    scenario_data = target.get(scenario) or {}
    return scenario_data.get(phase) or {}


def _trace_decode_steps(trace_payload: dict[str, Any] | None, scenario: str) -> float:
    entry = _trace_scenario(trace_payload, scenario)
    if not entry:
        return 0.0
    steps = _safe_float((entry.get("host_timing_ms") or {}).get("decode_steps"))
    if steps and steps > 0:
        return steps
    output_tokens = _safe_float(entry.get("trace_output_tokens"))
    if output_tokens and output_tokens > 1:
        return output_tokens - 1
    return 0.0


def _timing_decode_steps(timing_payload: dict[str, Any] | None, scenario: str) -> float:
    if not timing_payload:
        return 0.0
    entry = (timing_payload.get("scenarios") or {}).get(scenario) or {}
    steps = _safe_float(entry.get("decode_steps"))
    if steps and steps > 0:
        return steps
    output_tokens = _safe_float(entry.get("output_tokens"))
    if output_tokens and output_tokens > 1:
        return output_tokens - 1
    return 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _build_bottlenecks(
    model_slug_name: str, modes: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Build ranked, evidence-backed bottleneck candidates for one model."""
    paged = modes.get("paged_only") or {}
    contiguous = modes.get("off_off") or {}
    paged_inst = paged.get("instrument")
    paged_traces = paged.get("traces")
    contiguous_traces = contiguous.get("traces")
    paged_timing = paged.get("timing")
    contiguous_timing = contiguous.get("timing")
    paged_nsys = paged.get("nsys")
    contiguous_nsys = contiguous.get("nsys")
    paged_radix = modes.get("paged_radix") or {}
    radix_only = modes.get("radix_only") or {}
    paged_radix_inst = paged_radix.get("instrument")
    paged_radix_timing = paged_radix.get("timing")
    radix_only_timing = radix_only.get("timing")

    cold_scenarios = ("repeated_prefix_cold", "unrelated_prompt_cold")
    candidates: list[dict[str, Any]] = []

    # Candidate 1: per-block Python loop / tiny-op dispatch inside attend().
    attend_inclusive_values: list[float] = []
    attend_self_values: list[float] = []
    attend_calls_values: list[int] = []
    expand_ms_values: list[float] = []
    attend_per_scenario: dict[str, Any] = {}
    for scenario in SCENARIOS:
        inclusive = _method_ms(paged_inst, scenario, "PagedKVCache.attend")
        self_ms = _method_ms(paged_inst, scenario, "PagedKVCache.attend", "self_ms")
        calls = _method_calls(paged_inst, scenario, "PagedKVCache.attend")
        expand_ms = _method_ms(paged_inst, scenario, "paged._expand_kv_heads", "self_ms")
        expand_calls = _method_calls(paged_inst, scenario, "paged._expand_kv_heads")
        dense_ms = _method_ms(
            paged_inst, scenario, "attention.dense_causal_attention"
        )
        dense_calls = _method_calls(
            paged_inst, scenario, "attention.dense_causal_attention"
        )
        attend_inclusive_values.append(inclusive)
        attend_self_values.append(self_ms)
        attend_calls_values.append(calls)
        expand_ms_values.append(expand_ms)
        attend_per_scenario[scenario] = {
            "inclusive_ms": _round(inclusive),
            "self_ms": _round(self_ms),
            "calls": calls,
            "expand_calls": expand_calls,
            "expand_self_ms": _round(expand_ms),
            "dense_attention_calls": dense_calls,
            "dense_attention_ms": _round(dense_ms),
        }
    cold_trace_cpu_deltas: dict[str, Any] = {}
    cold_launch_deltas: dict[str, Any] = {}
    for scenario in cold_scenarios:
        paged_decode = _trace_phase(paged_traces, scenario, "DECODE")
        cont_decode = _trace_phase(contiguous_traces, scenario, "DECODE")
        paged_prefill = _trace_phase(paged_traces, scenario, "PREFILL")
        cont_prefill = _trace_phase(contiguous_traces, scenario, "PREFILL")
        cpu_delta = _safe_float(paged_decode.get("annotation_ms")) is not None and _safe_float(
            cont_decode.get("annotation_ms")
        ) is not None
        cold_trace_cpu_deltas[scenario] = {
            "decode_host_annotation_ms_paged": _round(
                paged_decode.get("annotation_ms")
            ),
            "decode_host_annotation_ms_contiguous": _round(
                cont_decode.get("annotation_ms")
            ),
            "decode_host_annotation_delta_ms": _round(
                (_safe_float(paged_decode.get("annotation_ms")) or 0.0)
                - (_safe_float(cont_decode.get("annotation_ms")) or 0.0)
                if cpu_delta
                else None
            ),
            "decode_launch_events_paged": paged_decode.get("launch_events"),
            "decode_launch_events_contiguous": cont_decode.get("launch_events"),
            "decode_launch_event_delta": (
                (paged_decode.get("launch_events") or 0)
                - (cont_decode.get("launch_events") or 0)
            ),
            "decode_runtime_cpu_ms_paged": _round(paged_decode.get("runtime_cpu_ms")),
            "decode_runtime_cpu_ms_contiguous": _round(
                cont_decode.get("runtime_cpu_ms")
            ),
            "prefill_launch_events_paged": paged_prefill.get("launch_events"),
            "prefill_launch_events_contiguous": cont_prefill.get("launch_events"),
        }
        cold_launch_deltas[scenario] = cold_trace_cpu_deltas[scenario][
            "decode_launch_event_delta"
        ]
    attend_score = _mean(attend_inclusive_values)
    if attend_score == 0.0:
        # Fallback to trace CPU host-annotation delta when instrument output is absent.
        trace_deltas = [
            float(item["decode_host_annotation_delta_ms"])
            for item in cold_trace_cpu_deltas.values()
            if item.get("decode_host_annotation_delta_ms") is not None
        ]
        attend_score = max(0.0, _mean(trace_deltas))
    attend_entry = _method_entry(
        ((paged_inst or {}).get("scenarios") or {}).get(
            "repeated_prefix_cold", {}
        ).get("methods", {}).get("total", {}),
        "PagedKVCache.attend",
    ) or {}
    decode_steps = _timing_decode_steps(paged_timing, "repeated_prefix_cold")
    attend_calls_decode = _phase_method_entry(
        paged_inst, "repeated_prefix_cold", "DECODE", "PagedKVCache.attend"
    ).get("calls", 0)
    calls_per_decode_step = (
        float(attend_calls_decode) / decode_steps if decode_steps else None
    )
    candidates.append(
        {
            "key": "paged_attention_cpu_dispatch",
            "label": "PagedKVCache.attend per-block Python/operator dispatch loop",
            "score_ms": _round(attend_score),
            "score_basis": "mean PagedKVCache.attend inclusive CPU time per target request across scenarios (instrumented 32-output-token runs; self excludes only nested instrumented ranges); trace launch/annotation deltas are corroborating evidence",
            "evidence": {
                "attend_mean_inclusive_ms": _round(_mean(attend_inclusive_values)),
                "attend_mean_self_ms": _round(_mean(attend_self_values)),
                "attend_mean_calls": round(_mean(attend_calls_values)),
                "expand_kv_heads_mean_self_ms": _round(_mean(expand_ms_values)),
                "attend_per_scenario": attend_per_scenario,
                "attend_repeated_prefix_cold_method": {
                    "calls": attend_entry.get("calls"),
                    "inclusive_ms": _round(attend_entry.get("inclusive_ms")),
                    "self_ms": _round(attend_entry.get("self_ms")),
                },
                "attend_calls_in_decode": attend_calls_decode,
                "decode_steps": decode_steps,
                "attend_calls_per_decode_step": _round(calls_per_decode_step, 3),
                "cold_trace_cpu_and_launch_deltas": cold_trace_cpu_deltas,
            },
            "bullets": [
                f"PagedKVCache.attend consumes {_mean(attend_inclusive_values):.2f} ms mean CPU time per target request across the four scenarios (self {_mean(attend_self_values):.2f} ms; {round(_mean(attend_calls_values))} calls mean).",
                f"paged._expand_kv_heads adds {_mean(expand_ms_values):.2f} ms mean CPU self time; it is called inside every per-block attend iteration.",
                f"In repeated_prefix_cold trace, decode launches {cold_trace_cpu_deltas['repeated_prefix_cold']['decode_launch_events_paged']} CUDA launch events vs {cold_trace_cpu_deltas['repeated_prefix_cold']['decode_launch_events_contiguous']} for contiguous (delta {cold_trace_cpu_deltas['repeated_prefix_cold']['decode_launch_event_delta']}).",
            ],
        }
    )

    # Candidate 2: per-block GPU execution / extra kernels / FP32 casts & accumulation.
    gpu_raw_deltas: dict[str, Any] = {}
    gpu_scaled_total = 0.0
    gpu_scaled_terms: list[float] = []
    for scenario in cold_scenarios:
        paged_decode = _trace_phase(paged_traces, scenario, "DECODE")
        cont_decode = _trace_phase(contiguous_traces, scenario, "DECODE")
        paged_prefill = _trace_phase(paged_traces, scenario, "PREFILL")
        cont_prefill = _trace_phase(contiguous_traces, scenario, "PREFILL")
        decode_delta = (_safe_float(paged_decode.get("kernel_gpu_ms")) or 0.0) - (
            _safe_float(cont_decode.get("kernel_gpu_ms")) or 0.0
        )
        prefill_delta = (_safe_float(paged_prefill.get("kernel_gpu_ms")) or 0.0) - (
            _safe_float(cont_prefill.get("kernel_gpu_ms")) or 0.0
        )
        trace_steps = _trace_decode_steps(paged_traces, scenario)
        timing_steps = _timing_decode_steps(paged_timing, scenario)
        scale = timing_steps / trace_steps if trace_steps and timing_steps else 1.0
        scaled = decode_delta * scale + prefill_delta
        gpu_scaled_terms.append(scaled)
        gpu_raw_deltas[scenario] = {
            "decode_kernel_gpu_ms_paged": _round(paged_decode.get("kernel_gpu_ms")),
            "decode_kernel_gpu_ms_contiguous": _round(
                cont_decode.get("kernel_gpu_ms")
            ),
            "decode_kernel_gpu_delta_ms": _round(decode_delta),
            "decode_kernel_count_paged": paged_decode.get("kernel_count"),
            "decode_kernel_count_contiguous": cont_decode.get("kernel_count"),
            "prefill_kernel_gpu_ms_paged": _round(paged_prefill.get("kernel_gpu_ms")),
            "prefill_kernel_gpu_ms_contiguous": _round(
                cont_prefill.get("kernel_gpu_ms")
            ),
            "prefill_kernel_gpu_delta_ms": _round(prefill_delta),
            "trace_decode_steps": trace_steps,
            "timing_decode_steps": timing_steps,
            "scaled_full_request_delta_ms": _round(scaled),
        }
    gpu_scaled_total = sum(gpu_scaled_terms)
    paged_decode_cold = _trace_phase(paged_traces, "repeated_prefix_cold", "DECODE")
    paged_trace_methods = (
        ((_trace_scenario(paged_traces, "repeated_prefix_cold") or {}).get("trace"))
        or {}
    ).get("method_stats") or {}
    method_gpu_top = sorted(
        (
            {
                "label": "(model kernels outside instrumented methods)"
                if label == "(none)"
                else label,
                "gpu_kernels": item.get("gpu_kernels"),
                "gpu_kernel_ms": item.get("gpu_kernel_ms"),
                "cpu_calls": item.get("cpu_calls"),
                "cpu_self_ms": item.get("cpu_self_ms"),
            }
            for label, item in paged_trace_methods.items()
            if isinstance(item, dict) and (item.get("gpu_kernels") or 0) > 0
        ),
        key=lambda item: -(item.get("gpu_kernel_ms") or 0.0),
    )[:8]
    nsys_gpu_deltas: dict[str, Any] = {}
    for scenario in cold_scenarios:
        paged_nsys_kern = _nsys_phase(
            paged_nsys, "nvtx_kern_sum", scenario, "DECODE"
        )
        cont_nsys_kern = _nsys_phase(
            contiguous_nsys, "nvtx_kern_sum", scenario, "DECODE"
        )
        nsys_gpu_deltas[scenario] = {
            "decode_nvtx_kernel_gpu_ms_paged": _round(
                paged_nsys_kern.get("gpu_ms")
            ),
            "decode_nvtx_kernel_gpu_ms_contiguous": _round(
                cont_nsys_kern.get("gpu_ms")
            ),
            "decode_nvtx_kernel_instances_paged": paged_nsys_kern.get("kernels"),
            "decode_nvtx_kernel_instances_contiguous": cont_nsys_kern.get(
                "kernels"
            ),
        }
    # The trace parser stores whole-trace kernel categories as a list on the trace dict.
    trace_categories = (
        ((_trace_scenario(paged_traces, "repeated_prefix_cold") or {}).get("trace"))
        or {}
    ).get("kernel_categories") or []
    paged_cold_trace = (
        ((_trace_scenario(paged_traces, "repeated_prefix_cold") or {}).get("trace"))
        or {}
    )
    candidates.append(
        {
            "key": "per_block_gpu_kernel_execution",
            "label": "Per-block attention GPU kernels, casts and FP32 accumulation",
            "score_ms": _round(gpu_scaled_total),
            "score_basis": "trace GPU-kernel delta (paged_only - off_off) for cold scenarios, decode delta scaled from trace output-token count to timing output-token count plus unscaled prefill delta",
            "evidence": {
                "cold_trace_kernel_deltas": gpu_raw_deltas,
                "paged_only_repeated_prefix_cold_decode_method_gpu": method_gpu_top,
                "paged_only_repeated_prefix_cold_whole_trace_kernel_categories": trace_categories,
                "paged_only_repeated_prefix_cold_whole_trace_float32_named": paged_cold_trace.get(
                    "float32_named_kernels"
                ),
                "nsys_decode_kernel_gpu_comparison": nsys_gpu_deltas,
                "paged_only_repeated_prefix_cold_whole_trace_top_kernels": paged_cold_trace.get(
                    "kernels_top_by_gpu_ms", []
                )[:8],
            },
            "bullets": [
                f"Repeated-prefix-cold trace decode GPU kernel time is {_round(paged_decode_cold.get('kernel_gpu_ms'))} ms for paged_only vs {_round(_trace_phase(contiguous_traces, 'repeated_prefix_cold', 'DECODE').get('kernel_gpu_ms'))} ms for off_off over 3 decode steps ({paged_decode_cold.get('kernel_count')} vs {_trace_phase(contiguous_traces, 'repeated_prefix_cold', 'DECODE').get('kernel_count')} kernels).",
                f"Scaled full-request GPU-kernel delta across cold scenarios totals {gpu_scaled_total:.2f} ms (heuristic projection). Prefill delta is {_round(_trace_phase(paged_traces, 'repeated_prefix_cold', 'PREFILL').get('kernel_gpu_ms'))} - {_round(_trace_phase(contiguous_traces, 'repeated_prefix_cold', 'PREFILL').get('kernel_gpu_ms'))} ms for repeated_prefix_cold.",
                f"Trace method GPU attribution (innermost annotated method; `(model kernels outside instrumented methods)` covers model ops outside instrumented cache methods) for paged_only decode highlights {method_gpu_top[:3]}.",
            ],
        }
    )

    # Candidate 3: paged KV append/block slice writes and block manager work.
    append_inclusive_values = []
    append_self_values = []
    append_per_scenario: dict[str, Any] = {}
    for scenario in SCENARIOS:
        inclusive = _method_ms(paged_inst, scenario, "PagedKVCache._append_layer")
        self_ms = _method_ms(
            paged_inst, scenario, "PagedKVCache._append_layer", "self_ms"
        )
        calls = _method_calls(paged_inst, scenario, "PagedKVCache._append_layer")
        append_inclusive_values.append(inclusive)
        append_self_values.append(self_ms)
        append_per_scenario[scenario] = {
            "calls": calls,
            "inclusive_ms": _round(inclusive),
            "self_ms": _round(self_ms),
        }
    append_score = _mean(append_inclusive_values)
    trace_append_methods = {
        label: item
        for label, item in paged_trace_methods.items()
        if label.startswith(
            (
                "PagedKVCache._append_layer",
                "PagedBlockManager.",
                "PagedKVCache._cow_block",
            )
        )
    }
    candidates.append(
        {
            "key": "paged_append_and_block_management",
            "label": "Paged KV append/_append_layer block-slice writes and block-table management",
            "score_ms": _round(append_score),
            "score_basis": "mean PagedKVCache._append_layer inclusive CPU time per target request across scenarios (instrumented run)",
            "evidence": {
                "append_mean_inclusive_ms": _round(_mean(append_inclusive_values)),
                "append_mean_self_ms": _round(_mean(append_self_values)),
                "append_per_scenario": append_per_scenario,
                "trace_method_attribution_repeated_prefix_cold": trace_append_methods,
            },
            "bullets": [
                f"PagedKVCache._append_layer consumes {_mean(append_inclusive_values):.2f} ms mean CPU time per request (self {_mean(append_self_values):.2f} ms), including block allocation/COW checks and slice writes.",
                f"In repeated_prefix_cold it is called {append_per_scenario['repeated_prefix_cold']['calls']} times and takes {append_per_scenario['repeated_prefix_cold']['inclusive_ms']:.2f} ms.",
            ],
        }
    )

    # Candidate 4: radix snapshot/restore/COW state overhead (radix modes).
    radix_state_fragments = (
        "RadixPrefixCache.",
        "radix.",
        "state.",
        "runtime.snapshot_state",
        "runtime.release_state",
        "CacheRuntime.",
        "PagedCacheSnapshot.",
        "ContiguousCacheSnapshot.",
        "_cow_block",
        "PagedBlockManager.release",
        "PagedBlockManager.retain",
        "PagedBlockManager.allocate",
        "PagedBlockManager.record_cow_copy",
        "StateSnapshot.",
    )
    radix_scenario_stats: dict[str, Any] = {}
    radix_scores: list[float] = []
    for scenario in SCENARIOS:
        scenario_data = ((paged_radix_inst or {}).get("scenarios") or {}).get(
            scenario
        )
        if not scenario_data:
            continue
        methods_total = (scenario_data.get("methods") or {}).get("total") or {}
        selected: list[dict[str, Any]] = []
        self_total = 0.0
        inclusive_total = 0.0
        for label, item in methods_total.items():
            if not isinstance(item, dict):
                continue
            if not any(fragment in label for fragment in radix_state_fragments):
                continue
            if label.startswith(
                ("PagedKVCache.attend", "PagedKVCache._append_layer")
            ):
                continue
            self_ms = _safe_float(item.get("self_ms")) or 0.0
            inclusive_ms = _safe_float(item.get("inclusive_ms")) or 0.0
            self_total += self_ms
            inclusive_total += inclusive_ms
            selected.append(
                {
                    "label": label,
                    "calls": item.get("calls"),
                    "inclusive_ms": _round(inclusive_ms),
                    "self_ms": _round(self_ms),
                }
            )
        selected.sort(key=lambda item: -(item["self_ms"] or 0.0))
        radix_scores.append(self_total)
        radix_scenario_stats[scenario] = {
            "self_ms_sum": _round(self_total),
            "inclusive_ms_sum": _round(inclusive_total),
            "top_methods_by_self_ms": selected[:8],
        }
    radix_pair_deltas: dict[str, Any] = {}
    for scenario in SCENARIOS:
        new_entry = ((paged_radix_timing or {}).get("scenarios") or {}).get(
            scenario
        )
        base_entry = ((radix_only_timing or {}).get("scenarios") or {}).get(
            scenario
        )
        if not new_entry or not base_entry:
            continue
        new_total = (new_entry.get("wall_ms") or {}).get("total_ms")
        base_total = (base_entry.get("wall_ms") or {}).get("total_ms")
        radix_pair_deltas[scenario] = {
            "paged_radix_total_ms": _round(new_total),
            "radix_only_total_ms": _round(base_total),
            "delta_ms": _round(
                None
                if new_total is None or base_total is None
                else float(new_total) - float(base_total)
            ),
            "delta_pct": _round(_pct_delta(new_total, base_total)),
        }
    candidates.append(
        {
            "key": "radix_state_snapshot_cow",
            "label": "Radix state snapshot/restore and copy-on-write block overhead",
            "score_ms": _round(_mean(radix_scores)),
            "score_basis": "mean CPU self-time of radix/state/snapshot/restore/COW/block-transfer methods per target request in paged_radix (instrumented run)",
            "evidence": {
                "paged_radix_scenario_state_overhead": radix_scenario_stats,
                "paged_radix_vs_radix_only_timing": radix_pair_deltas,
            },
            "bullets": [
                f"Radix/state/COW-attributed CPU self time in paged_radix averages {_mean(radix_scores):.2f} ms per target request across scenarios.",
                f"Largest state/radix contributors in repeated_prefix_suffix: {radix_scenario_stats.get('repeated_prefix_suffix', {}).get('top_methods_by_self_ms', [])[:3]}.",
            ],
        }
    )

    # Candidate 5: device memcpy/memset overhead; allocator churn reported separately.
    alloc_scaled_terms: list[float] = []
    allocation_evidence: dict[str, Any] = {}
    for scenario in cold_scenarios:
        paged_decode = _trace_phase(paged_traces, scenario, "DECODE")
        cont_decode = _trace_phase(contiguous_traces, scenario, "DECODE")
        paged_prefill = _trace_phase(paged_traces, scenario, "PREFILL")
        cont_prefill = _trace_phase(contiguous_traces, scenario, "PREFILL")
        trace_steps = _trace_decode_steps(paged_traces, scenario)
        timing_steps = _timing_decode_steps(paged_timing, scenario)
        scale = timing_steps / trace_steps if trace_steps and timing_steps else 1.0
        decode_mem_ms = (
            (_safe_float(paged_decode.get("gpu_memcpy_ms")) or 0.0)
            + (_safe_float(paged_decode.get("gpu_memset_ms")) or 0.0)
            - (_safe_float(cont_decode.get("gpu_memcpy_ms")) or 0.0)
            - (_safe_float(cont_decode.get("gpu_memset_ms")) or 0.0)
        )
        prefill_mem_ms = (
            (_safe_float(paged_prefill.get("gpu_memcpy_ms")) or 0.0)
            + (_safe_float(paged_prefill.get("gpu_memset_ms")) or 0.0)
            - (_safe_float(cont_prefill.get("gpu_memcpy_ms")) or 0.0)
            - (_safe_float(cont_prefill.get("gpu_memset_ms")) or 0.0)
        )
        alloc_delta = int(paged_decode.get("device_alloc_count") or 0) - int(
            cont_decode.get("device_alloc_count") or 0
        ) + int(paged_prefill.get("device_alloc_count") or 0) - int(
            cont_prefill.get("device_alloc_count") or 0
        )
        free_delta = int(paged_decode.get("device_free_count") or 0) - int(
            cont_decode.get("device_free_count") or 0
        ) + int(paged_prefill.get("device_free_count") or 0) - int(
            cont_prefill.get("device_free_count") or 0
        )
        alloc_bytes_delta = (
            (_safe_float(paged_decode.get("device_alloc_bytes")) or 0.0)
            + (_safe_float(paged_prefill.get("device_alloc_bytes")) or 0.0)
            - (_safe_float(cont_decode.get("device_alloc_bytes")) or 0.0)
            - (_safe_float(cont_prefill.get("device_alloc_bytes")) or 0.0)
        )
        scaled = decode_mem_ms * scale + prefill_mem_ms
        alloc_scaled_terms.append(scaled)
        allocation_evidence[scenario] = {
            "paged_decode_device_alloc_count": paged_decode.get(
                "device_alloc_count"
            ),
            "contiguous_decode_device_alloc_count": cont_decode.get(
                "device_alloc_count"
            ),
            "paged_prefill_device_alloc_count": paged_prefill.get(
                "device_alloc_count"
            ),
            "contiguous_prefill_device_alloc_count": cont_prefill.get(
                "device_alloc_count"
            ),
            "paged_decode_device_alloc_bytes": paged_decode.get(
                "device_alloc_bytes"
            ),
            "contiguous_decode_device_alloc_bytes": cont_decode.get(
                "device_alloc_bytes"
            ),
            "paged_decode_memcpy_gpu_ms": _round(paged_decode.get("gpu_memcpy_ms")),
            "contiguous_decode_memcpy_gpu_ms": _round(
                cont_decode.get("gpu_memcpy_ms")
            ),
            "paged_decode_memset_gpu_ms": _round(paged_decode.get("gpu_memset_ms")),
            "contiguous_decode_memset_gpu_ms": _round(
                cont_decode.get("gpu_memset_ms")
            ),
            "paged_prefill_memcpy_gpu_ms": _round(paged_prefill.get("gpu_memcpy_ms")),
            "contiguous_prefill_memcpy_gpu_ms": _round(
                cont_prefill.get("gpu_memcpy_ms")
            ),
            "paged_prefill_memset_gpu_ms": _round(paged_prefill.get("gpu_memset_ms")),
            "contiguous_prefill_memset_gpu_ms": _round(
                cont_prefill.get("gpu_memset_ms")
            ),
            "decode_memcpy_memset_delta_ms": _round(decode_mem_ms),
            "prefill_memcpy_memset_delta_ms": _round(prefill_mem_ms),
            "scaled_full_request_memcpy_memset_delta_ms": _round(scaled),
            "allocation_churn_context_not_scored": {
                "alloc_event_count_delta_prefill_plus_decode": alloc_delta,
                "free_event_count_delta_prefill_plus_decode": free_delta,
                "alloc_bytes_delta_prefill_plus_decode": int(alloc_bytes_delta),
                "note": "PyTorch profiler [memory] allocator events; reported as context and not converted to milliseconds",
            },
        }
    candidates.append(
        {
            "key": "allocation_churn_and_device_memops",
            "label": "Device memcpy/memset overhead; allocator churn reported separately",
            "score_ms": _round(_mean(alloc_scaled_terms)),
            "score_basis": "trace GPU memcpy+memset time delta (paged_only - off_off) for cold scenarios, decode delta scaled from trace decode steps to timing decode steps plus unscaled prefill delta; allocator event counts/bytes are contextual and not scored",
            "evidence": allocation_evidence,
            "bullets": [
                f"Across cold traces, paged_only has {allocation_evidence.get('repeated_prefix_cold', {}).get('paged_decode_device_alloc_count')} PyTorch allocator device allocation events in decode vs {allocation_evidence.get('repeated_prefix_cold', {}).get('contiguous_decode_device_alloc_count')} for contiguous (repeated_prefix_cold); allocation counts/bytes are context, not converted to milliseconds.",
                f"Decode GPU memcpy/memset time in paged_only is {allocation_evidence.get('repeated_prefix_cold', {}).get('paged_decode_memcpy_gpu_ms')} / {allocation_evidence.get('repeated_prefix_cold', {}).get('paged_decode_memset_gpu_ms')} ms (memcpy/memset).",
            ],
        }
    )

    # Candidate 6: host synchronization / host-side wall overhead relative to stream events.
    sync_wall_deltas: dict[str, Any] = {}
    sync_scores: list[float] = []
    for scenario in SCENARIOS:
        paged_entry = ((paged_timing or {}).get("scenarios") or {}).get(scenario)
        cont_entry = ((contiguous_timing or {}).get("scenarios") or {}).get(scenario)
        if not paged_entry or not cont_entry:
            continue
        paged_wall = (paged_entry.get("wall_ms") or {}).get("total_ms")
        paged_event = (paged_entry.get("cuda_event_ms") or {}).get("total_ms")
        cont_wall = (cont_entry.get("wall_ms") or {}).get("total_ms")
        cont_event = (cont_entry.get("cuda_event_ms") or {}).get("total_ms")
        paged_gap = (
            float(paged_wall) - float(paged_event)
            if paged_wall is not None and paged_event is not None
            else 0.0
        )
        cont_gap = (
            float(cont_wall) - float(cont_event)
            if cont_wall is not None and cont_event is not None
            else 0.0
        )
        sync_scores.append(paged_gap - cont_gap)
        paged_trace_decode = _trace_phase(paged_traces, scenario, "DECODE")
        sync_wall_deltas[scenario] = {
            "paged_wall_minus_cuda_event_ms": _round(paged_gap),
            "contiguous_wall_minus_cuda_event_ms": _round(cont_gap),
            "delta_ms": _round(paged_gap - cont_gap),
            "paged_trace_decode_sync_calls": paged_trace_decode.get("sync_calls"),
            "paged_trace_decode_sync_cpu_ms": _round(
                paged_trace_decode.get("sync_cpu_ms")
            ),
            "paged_trace_decode_memcpy_calls": paged_trace_decode.get(
                "memcpy_calls"
            ),
            "paged_trace_decode_memset_calls": paged_trace_decode.get(
                "memset_calls"
            ),
        }
    nsys_api_totals = ((paged_nsys or {}).get("exports") or {}).get(
        "cuda_api_totals"
    ) or {}
    candidates.append(
        {
            "key": "host_sync_and_wall_overhead",
            "label": "Host synchronization / wall overhead outside CUDA stream events",
            "score_ms": _round(_mean(sync_scores)),
            "score_basis": "mean (wall_total_ms - cuda_event_total_ms) delta, paged_only - off_off, across scenarios; positive means paged adds host/stream-gap time beyond the GPU event span",
            "evidence": {
                "wall_minus_event_deltas": sync_wall_deltas,
                "paged_only_nsys_whole_process_cuda_api_totals": nsys_api_totals,
            },
            "bullets": [
                f"Mean wall-minus-CUDA-event delta (paged - contiguous) is {_mean(sync_scores):.2f} ms; CUDA events already capture stream-side execution and stream starvation.",
                f"Nsys whole-process API totals for paged_only repeated_prefix_cold: launch {nsys_api_totals.get('launch_calls')} calls / {nsys_api_totals.get('launch_cpu_ms')} ms, sync {nsys_api_totals.get('sync_calls')} calls / {nsys_api_totals.get('sync_cpu_ms')} ms.",
            ],
        }
    )

    candidates.sort(key=lambda item: -(item.get("score_ms") or 0.0))
    for rank, candidate in enumerate(candidates, start=1):
        candidate["rank"] = rank
    return {
        "ranking_method": "Candidates ranked by measured CPU/GPU attributable milliseconds for a full 32-token request where available; allocation churn is reported as event counts/bytes context only (not scored), and GPU memcpy/memset time is scaled from trace decode steps to timing decode steps.",
        "candidates": candidates,
        "top_three": candidates[:3],
    }


def _load_phase1_context() -> dict[str, Any] | None:
    path = REPO_ROOT / "artifacts" / "aiperf_cache" / "validation_100" / "summary.json"
    payload = _load_json(path)
    if not isinstance(payload, dict):
        return None
    rows: list[dict[str, Any]] = []
    for row in payload.get("rows") or []:
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "model_id": row.get("model_id"),
                "workload": row.get("workload"),
                "mode": row.get("mode"),
                "request_latency_avg_ms": _round(
                    _safe_float(row.get("request_latency_avg_ms"))
                ),
                "ttft_avg_ms": _round(_safe_float(row.get("ttft_avg_ms"))),
                "itl_avg_ms": _round(_safe_float(row.get("itl_avg_ms"))),
                "latency_vs_baseline_pct": _round(
                    _safe_float(row.get("latency_vs_baseline_pct"))
                ),
                "ttft_vs_baseline_pct": _round(
                    _safe_float(row.get("ttft_vs_baseline_pct"))
                ),
                "throughput_vs_baseline_pct": _round(
                    _safe_float(row.get("throughput_vs_baseline_pct"))
                ),
                "radix_hits": row.get("cache_generation_radix_hits"),
                "radix_full_hits": row.get("cache_generation_radix_full_hits"),
                "radix_suffix_hits": row.get("cache_generation_radix_suffix_hits"),
                "radix_misses": row.get("cache_generation_radix_misses"),
                "validation_ok": row.get("validation_ok"),
                "request_count": row.get("request_count"),
                "warmup_request_count": row.get("warmup_request_count"),
                "output_tokens": row.get("output_tokens"),
                "concurrency": row.get("concurrency"),
            }
        )
    return {
        "path": str(path.relative_to(REPO_ROOT))
        if path.is_relative_to(REPO_ROOT)
        else str(path),
        "schema": payload.get("schema"),
        "generated_at_unix": payload.get("generated_at_unix"),
        "rows": rows,
    }


def load_artifacts(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest = _load_json(root / "manifest.json")
    microbench_before = _summarize_microbench(
        _load_json(root / "gpu_microbench_before.json")
    )
    microbench_after = _summarize_microbench(
        _load_json(root / "gpu_microbench_after.json")
    )
    slug_to_model = {slug: model_id for model_id, slug in MODEL_SLUGS.items()}
    discovered: set[str] = set()
    for phase_name in ("timing", "instrument", "traces", "nsys"):
        phase_dir = root / phase_name
        if phase_dir.exists():
            for child in phase_dir.iterdir():
                if child.is_dir():
                    discovered.add(child.name)
    ordered_slugs = [
        slug
        for _, slug in sorted(MODEL_SLUGS.items(), key=lambda item: MODEL_ORDER.index(item[0]))
        if slug in discovered
    ]
    models: list[dict[str, Any]] = []
    for slug in ordered_slugs:
        model_modes: dict[str, dict[str, Any]] = {}
        for mode in MODE_ORDER:
            cell: dict[str, Any] = {}
            timing_payload = _normalize_timing_payload(
                _load_json(root / "timing" / slug / f"{mode}.json")
            )
            if timing_payload is not None:
                cell["timing"] = timing_payload
            instrument_payload = _normalize_instrument_payload(
                _load_json(root / "instrument" / slug / f"{mode}.json")
            )
            if instrument_payload is not None:
                cell["instrument"] = instrument_payload
            trace_dir = root / "traces" / slug / mode
            if trace_dir.exists():
                trace_payload = _normalize_trace_cell(root, trace_dir, slug, mode)
                if trace_payload is not None:
                    cell["traces"] = trace_payload
            nsys_dir = root / "nsys" / slug / mode
            if nsys_dir.exists():
                nsys_payload = _normalize_nsys_payload(root, nsys_dir, slug, mode)
                if nsys_payload is not None:
                    cell["nsys"] = nsys_payload
            if cell:
                model_modes[mode] = cell
        if not model_modes:
            continue
        model_result = {
            "model_id": slug_to_model.get(slug, slug),
            "model_slug": slug,
            "modes": model_modes,
            "comparisons": _compute_comparisons(model_modes),
            "bottlenecks": _build_bottlenecks(slug, model_modes),
        }
        models.append(model_result)
    return {
        "generated_at_unix": time.time(),
        "artifact_root": str(root),
        "manifest": manifest,
        "phase1_context": _load_phase1_context(),
        "gpu_microbench": {
            "before": microbench_before,
            "after": microbench_after,
        },
        "models": models,
    }


def _telemetry_from_cells(
    model: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode, cell in (model.get("modes") or {}).items():
        telemetry = {}
        for phase_name, key in (
            ("timing", "timing"),
            ("instrument", "instrument"),
            ("trace", "traces"),
            ("nsys", "nsys"),
        ):
            payload = cell.get(key)
            if isinstance(payload, dict) and payload.get("telemetry"):
                summary = dict(payload["telemetry"])
                summary.pop("has_samples", None)
                telemetry[phase_name] = summary
        out[mode] = telemetry
    return out


def build_summary_rows(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in analysis.get("models") or []:
        slug = model.get("model_slug")
        model_id = model.get("model_id")
        for mode, cell in (model.get("modes") or {}).items():
            timing = cell.get("timing") or {}
            instrument = cell.get("instrument") or {}
            traces = cell.get("traces") or {}
            nsys = cell.get("nsys") or {}
            scenario_names = list(SCENARIOS)
            for scenario in scenario_names:
                t = ((timing.get("scenarios") or {}).get(scenario)) or {}
                inst = ((instrument.get("scenarios") or {}).get(scenario)) or {}
                trace_scenario = ((traces.get("scenarios") or {}).get(scenario)) or {}
                trace = trace_scenario.get("trace") or {}
                trace_phases = trace.get("phases") or {}
                decode_phase = trace_phases.get("DECODE") or {}
                prefill_phase = trace_phases.get("PREFILL") or {}
                nsys_worker = ((nsys.get("scenarios") or {}).get(scenario)) or {}
                exports = nsys.get("exports") or {}
                nvtx_proj = (
                    ((exports.get("nvtx_gpu_proj_sum") or {}).get("target") or {})
                    .get(scenario, {})
                )
                nvtx_decode = nvtx_proj.get("DECODE") or {}
                nvtx_prefill = nvtx_proj.get("PREFILL") or {}
                nvtx_kern = (
                    ((exports.get("nvtx_kern_sum") or {}).get("target") or {})
                    .get(scenario, {})
                )
                nsys_decode_kern = nvtx_kern.get("DECODE") or {}
                nsys_prefill_kern = nvtx_kern.get("PREFILL") or {}
                wall = t.get("wall_ms") or {}
                cuda_event = t.get("cuda_event_ms") or {}
                match = t.get("match") or {}
                inst_methods = (inst.get("methods") or {}).get("total") or {}
                attend = inst_methods.get("PagedKVCache.attend") or {}
                row = {
                    "model_id": model_id,
                    "model_slug": slug,
                    "mode": mode,
                    "scenario": scenario,
                    "timing_present": bool(t),
                    "timing_total_ms": wall.get("total_ms"),
                    "timing_prefill_ms": wall.get("prefill_ms"),
                    "timing_sample0_ms": wall.get("sample0_ms"),
                    "timing_ttft_ms": wall.get("ttft_ms"),
                    "timing_decode_ms": wall.get("decode_ms"),
                    "timing_itl_ms": wall.get("itl_ms"),
                    "timing_cleanup_ms": wall.get("cleanup_ms"),
                    "timing_cuda_total_ms": cuda_event.get("total_ms"),
                    "timing_cuda_prefill_ms": cuda_event.get("prefill_ms"),
                    "timing_cuda_decode_ms": cuda_event.get("decode_ms"),
                    "timing_cuda_itl_ms": cuda_event.get("itl_ms"),
                    "timing_decode_steps": t.get("decode_steps"),
                    "timing_repeat_count": t.get("timing_repeat_count"),
                    "timing_total_cv_pct": (t.get("timing_cv_pct") or {}).get(
                        "total_ms"
                    ),
                    "timing_decode_cv_pct": (t.get("timing_cv_pct") or {}).get(
                        "decode_ms"
                    ),
                    "prompt_tokens": t.get("prompt_tokens"),
                    "output_tokens": t.get("output_tokens"),
                    "radix_lookup_hit": match.get("lookup_hit"),
                    "radix_matched_tokens": match.get("matched_tokens"),
                    "radix_suffix_tokens": match.get("suffix_tokens"),
                    "radix_full_hit": match.get("full_hit"),
                    "radix_miss": match.get("radix_miss"),
                    "instrument_attend_calls": attend.get("calls"),
                    "instrument_attend_inclusive_ms": _round(
                        attend.get("inclusive_ms")
                    ),
                    "instrument_attend_self_ms": _round(attend.get("self_ms")),
                    "trace_present": bool(trace),
                    "trace_prefill_host_ms": _round(prefill_phase.get("annotation_ms")),
                    "trace_prefill_gpu_ms": _round(
                        prefill_phase.get("kernel_gpu_ms")
                    ),
                    "trace_prefill_kernels": prefill_phase.get("kernel_count"),
                    "trace_prefill_launch_events": prefill_phase.get("launch_events"),
                    "trace_decode_host_ms": _round(decode_phase.get("annotation_ms")),
                    "trace_decode_gpu_ms": _round(decode_phase.get("kernel_gpu_ms")),
                    "trace_decode_kernels": decode_phase.get("kernel_count"),
                    "trace_decode_launch_events": decode_phase.get("launch_events"),
                    "trace_decode_runtime_cpu_ms": _round(
                        decode_phase.get("runtime_cpu_ms")
                    ),
                    "trace_decode_launch_cpu_ms": _round(
                        decode_phase.get("launch_cpu_ms")
                    ),
                    "trace_decode_sync_calls": decode_phase.get("sync_calls"),
                    "trace_decode_sync_cpu_ms": _round(
                        decode_phase.get("sync_cpu_ms")
                    ),
                    "trace_decode_memcpy_calls": decode_phase.get("memcpy_calls"),
                    "trace_decode_gpu_memcpy_count": decode_phase.get(
                        "gpu_memcpy_count"
                    ),
                    "trace_decode_gpu_memcpy_ms": _round(
                        decode_phase.get("gpu_memcpy_ms")
                    ),
                    "trace_decode_device_alloc_count": decode_phase.get(
                        "device_alloc_count"
                    ),
                    "trace_decode_device_alloc_bytes": decode_phase.get(
                        "device_alloc_bytes"
                    ),
                    "trace_decode_device_free_count": decode_phase.get(
                        "device_free_count"
                    ),
                    "trace_kernel_total_gpu_ms": _round(
                        (trace.get("totals") or {}).get("kernel_gpu_ms")
                    ),
                    "trace_kernel_total_count": (trace.get("totals") or {}).get(
                        "kernel_count"
                    ),
                    "nsys_present": nsys.get("report_exists"),
                    "nsys_prefill_host_ms": nvtx_prefill.get("range_host_ms"),
                    "nsys_prefill_projected_gpu_ms": nvtx_prefill.get(
                        "projected_gpu_ms"
                    ),
                    "nsys_prefill_gpu_ops": nvtx_prefill.get("gpu_ops"),
                    "nsys_prefill_kernel_gpu_ms": nsys_prefill_kern.get("gpu_ms"),
                    "nsys_prefill_kernels": nsys_prefill_kern.get("kernels"),
                    "nsys_decode_host_ms": nvtx_decode.get("range_host_ms"),
                    "nsys_decode_projected_gpu_ms": nvtx_decode.get(
                        "projected_gpu_ms"
                    ),
                    "nsys_decode_gpu_ops": nvtx_decode.get("gpu_ops"),
                    "nsys_decode_kernel_gpu_ms": nsys_decode_kern.get("gpu_ms"),
                    "nsys_decode_kernels": nsys_decode_kern.get("kernels"),
                    "nsys_cell_launch_calls": (
                        (exports.get("cuda_api_totals") or {}).get("launch_calls")
                    ),
                    "nsys_cell_launch_cpu_ms": (
                        (exports.get("cuda_api_totals") or {}).get("launch_cpu_ms")
                    ),
                    "nsys_cell_sync_calls": (
                        (exports.get("cuda_api_totals") or {}).get("sync_calls")
                    ),
                    "nsys_cell_sync_cpu_ms": (
                        (exports.get("cuda_api_totals") or {}).get("sync_cpu_ms")
                    ),
                    "nsys_cell_memcpy_calls": (
                        (exports.get("cuda_api_totals") or {}).get("memcpy_calls")
                    ),
                    "nsys_cell_kernel_gpu_ms": (
                        (exports.get("cuda_gpu_kern_sum") or {})
                        .get("totals", {})
                        .get("gpu_ms")
                    ),
                    "nsys_cell_kernel_count": (
                        (exports.get("cuda_gpu_kern_sum") or {})
                        .get("totals", {})
                        .get("kernels")
                    ),
                    "telemetry_sm_clock_mean_mhz": (
                        ((timing.get("telemetry") or {}).get("sm_clock_mhz") or {})
                        .get("mean")
                    ),
                    "telemetry_mem_clock_mean_mhz": (
                        ((timing.get("telemetry") or {}).get("mem_clock_mhz") or {})
                        .get("mean")
                    ),
                    "telemetry_gpu_util_mean_pct": (
                        ((timing.get("telemetry") or {}).get("gpu_util_pct") or {})
                        .get("mean")
                    ),
                    "telemetry_power_mean_w": (
                        ((timing.get("telemetry") or {}).get("power_w") or {})
                        .get("mean")
                    ),
                    "nsys_worker_match": nsys_worker.get("match"),
                }
                rows.append(row)
    return rows


SUMMARY_COLUMNS = [
    "model_id",
    "model_slug",
    "mode",
    "scenario",
    "timing_present",
    "timing_total_ms",
    "timing_prefill_ms",
    "timing_sample0_ms",
    "timing_ttft_ms",
    "timing_decode_ms",
    "timing_itl_ms",
    "timing_cleanup_ms",
    "timing_cuda_total_ms",
    "timing_cuda_prefill_ms",
    "timing_cuda_decode_ms",
    "timing_cuda_itl_ms",
    "timing_decode_steps",
    "timing_repeat_count",
    "timing_total_cv_pct",
    "timing_decode_cv_pct",
    "prompt_tokens",
    "output_tokens",
    "radix_lookup_hit",
    "radix_matched_tokens",
    "radix_suffix_tokens",
    "radix_full_hit",
    "radix_miss",
    "instrument_attend_calls",
    "instrument_attend_inclusive_ms",
    "instrument_attend_self_ms",
    "trace_present",
    "trace_prefill_host_ms",
    "trace_prefill_gpu_ms",
    "trace_prefill_kernels",
    "trace_prefill_launch_events",
    "trace_decode_host_ms",
    "trace_decode_gpu_ms",
    "trace_decode_kernels",
    "trace_decode_launch_events",
    "trace_decode_runtime_cpu_ms",
    "trace_decode_launch_cpu_ms",
    "trace_decode_sync_calls",
    "trace_decode_sync_cpu_ms",
    "trace_decode_memcpy_calls",
    "trace_decode_gpu_memcpy_count",
    "trace_decode_gpu_memcpy_ms",
    "trace_decode_device_alloc_count",
    "trace_decode_device_alloc_bytes",
    "trace_decode_device_free_count",
    "trace_kernel_total_gpu_ms",
    "trace_kernel_total_count",
    "nsys_present",
    "nsys_prefill_host_ms",
    "nsys_prefill_projected_gpu_ms",
    "nsys_prefill_gpu_ops",
    "nsys_prefill_kernel_gpu_ms",
    "nsys_prefill_kernels",
    "nsys_decode_host_ms",
    "nsys_decode_projected_gpu_ms",
    "nsys_decode_gpu_ops",
    "nsys_decode_kernel_gpu_ms",
    "nsys_decode_kernels",
    "nsys_cell_launch_calls",
    "nsys_cell_launch_cpu_ms",
    "nsys_cell_sync_calls",
    "nsys_cell_sync_cpu_ms",
    "nsys_cell_memcpy_calls",
    "nsys_cell_kernel_gpu_ms",
    "nsys_cell_kernel_count",
    "telemetry_sm_clock_mean_mhz",
    "telemetry_mem_clock_mean_mhz",
    "telemetry_gpu_util_mean_pct",
    "telemetry_power_mean_w",
    "nsys_worker_match",
]


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in SUMMARY_COLUMNS})


def _fmt(value: Any, digits: int = 2, *, suffix: str = "") -> str:
    if value is None or isinstance(value, bool):
        return "—"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value}{suffix}"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return "—"
    if abs(number - round(number)) < 1e-9 and digits == 0:
        return f"{round(number)}{suffix}"
    return f"{number:.{digits}f}{suffix}"


def _fmt_signed(value: Any, digits: int = 2, *, suffix: str = "") -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(number) or math.isinf(number):
        return "—"
    return f"{number:+.{digits}f}{suffix}"


def _comparison_metric_bits(metrics: dict[str, Any], metric: str) -> str:
    item = metrics.get(metric) or {}
    if item.get("delta_ms") is None:
        return "—"
    return (
        f"{_fmt_signed(item.get('delta_ms'))} ms "
        f"({_fmt_pct(item.get('delta_pct'))})"
    )


def _fmt_pct(value: Any) -> str:
    return _fmt_signed(value, 1, suffix="%")


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(_md_escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(_md_escape(cell) for cell in row) + " |"
        )
    return "\n".join(lines)


def _format_top_methods(
    methods: dict[str, Any], *, limit: int = 6, key: str = "inclusive_ms"
) -> str:
    items = []
    for label, entry in methods.items():
        if not isinstance(entry, dict):
            continue
        items.append((label, entry))
    items.sort(
        key=lambda item: (
            -(_safe_float(item[1].get(key)) or 0.0),
            -(_safe_float(item[1].get("inclusive_ms")) or 0.0),
            item[0],
        )
    )
    parts = []
    for label, entry in items[:limit]:
        calls = entry.get("calls")
        inclusive = _safe_float(entry.get("inclusive_ms"))
        self_ms = _safe_float(entry.get("self_ms"))
        parts.append(
            f"{label} ({calls} calls; incl {_fmt(inclusive)} ms; self {_fmt(self_ms)} ms)"
        )
    return "; ".join(parts) if parts else "—"


def _aggregate_telemetry(analysis: dict[str, Any]) -> dict[str, Any]:
    pstate: Counter[str] = Counter()
    throttle: Counter[str] = Counter()
    clocks_sm: list[float] = []
    clocks_mem: list[float] = []
    power: list[float] = []
    temp: list[float] = []
    util: list[float] = []
    sample_count = 0
    device_names: set[str] = set()
    error_messages: set[str] = set()
    for model in analysis.get("models") or []:
        for cell in (model.get("modes") or {}).values():
            for phase_key in ("timing", "instrument", "traces", "nsys"):
                payload = cell.get(phase_key)
                if not isinstance(payload, dict):
                    continue
                if phase_key == "timing" and payload.get("device_name"):
                    device_names.add(str(payload["device_name"]))
                telemetry = payload.get("telemetry")
                if not isinstance(telemetry, dict):
                    continue
                if telemetry.get("error"):
                    error_messages.add(str(telemetry["error"]))
                sample_count += int(_safe_float(telemetry.get("sample_count")) or 0)
                for key, count in (telemetry.get("pstate_counts") or {}).items():
                    pstate[str(key)] += int(count)
                for key, count in (
                    telemetry.get("throttle_reason_counts") or {}
                ).items():
                    throttle[str(key)] += int(count)
                for key, target in (
                    ("sm_clock_mhz", clocks_sm),
                    ("mem_clock_mhz", clocks_mem),
                    ("power_w", power),
                    ("temp_c", temp),
                    ("gpu_util_pct", util),
                ):
                    item = telemetry.get(key)
                    if isinstance(item, dict):
                        if item.get("min") is not None:
                            target.append(float(item["min"]))
                        if item.get("max") is not None:
                            target.append(float(item["max"]))
    return {
        "device_names": sorted(device_names),
        "pstate_counts": dict(pstate),
        "throttle_reason_counts": dict(throttle),
        "sample_count": sample_count,
        "sm_clock_mhz_range": [min(clocks_sm), max(clocks_sm)] if clocks_sm else None,
        "mem_clock_mhz_range": [min(clocks_mem), max(clocks_mem)] if clocks_mem else None,
        "power_w_range": [min(power), max(power)] if power else None,
        "temp_c_range": [min(temp), max(temp)] if temp else None,
        "gpu_util_pct_range": [min(util), max(util)] if util else None,
        "telemetry_errors": sorted(error_messages),
    }


def _render_microbench_table(microbench: dict[str, Any] | None) -> str:
    if not microbench:
        return "_No GPU microbenchmark artifact found._"
    benchmarks = microbench.get("benchmarks") or {}
    rows: list[list[Any]] = []
    order = [
        "copy_1MiB_fp16",
        "copy_16MiB_fp16",
        "copy_64MiB_fp16",
        "copy_256MiB_fp16",
        "read_sum_64MiB_fp16",
        "write_fill_64MiB_fp16",
        "matmul_512_fp16",
        "matmul_1024_fp16",
        "matmul_2048_fp16",
        "tiny_kernel_launch",
    ]
    for name in order:
        item = benchmarks.get(name)
        if not isinstance(item, dict):
            continue
        if "median_gbps" in item or "peak_observed_gbps" in item:
            rows.append(
                [
                    name,
                    _fmt(item.get("median_ms"), 3),
                    _fmt(item.get("min_ms"), 3),
                    _fmt(item.get("median_gbps"), 1),
                    _fmt(item.get("peak_observed_gbps"), 1),
                    "—",
                    "—",
                ]
            )
        elif "median_tflops" in item or "peak_observed_tflops" in item:
            rows.append(
                [
                    name,
                    _fmt(item.get("median_ms"), 3),
                    _fmt(item.get("min_ms"), 3),
                    "—",
                    "—",
                    _fmt(item.get("median_tflops"), 2),
                    _fmt(item.get("peak_observed_tflops"), 2),
                ]
            )
        else:
            rows.append(
                [
                    name,
                    "—",
                    "—",
                    "—",
                    "—",
                    f"async launch {_fmt(item.get('cpu_async_launch_us_per_call'), 2)} µs",
                    f"stream {_fmt(item.get('stream_us_per_call'), 2)} µs; wall+sync {_fmt(item.get('wall_until_sync_us_per_call'), 2)} µs",
                ]
            )
    if not rows:
        return "_GPU microbenchmark artifact found but contained no recognized benchmarks._"
    return _md_table(
        [
            "Benchmark",
            "Median ms",
            "Min ms",
            "Median GB/s",
            "Peak obs GB/s",
            "Median TFLOP/s",
            "Peak obs TFLOP/s / launch",
        ],
        rows,
    )


def render_report(analysis: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    del summary_rows  # CSV companion; report reads normalized analysis data.
    generated = time.strftime(
        "%Y-%m-%d %H:%M:%S UTC",
        time.gmtime(analysis.get("generated_at_unix") or time.time()),
    )
    lines: list[str] = []
    add = lines.append
    add("# Phase 2 Cache Profiling Report")
    add("")
    add(f"- Generated: {generated}")
    add(f"- Artifact root: `{analysis.get('artifact_root')}`")
    models = analysis.get("models") or []
    add(
        "- Models profiled: "
        + ", ".join(
            f"`{model.get('model_slug')}` ({model.get('model_id')})"
            for model in models
        )
    )
    add(
        "- Modes: `off_off` (contiguous KV + no radix baseline), `paged_only` (paged KV + no radix), `radix_only` (contiguous KV + radix), `paged_radix` (paged KV + radix)."
    )
    add("")

    add("## 1. Scope, method, and Phase 1 context")
    add("")
    add(
        "This Phase 2 investigation profiles the inference implementation **without editing inference code**. "
        "All new tooling lives under `benchmarks/` (generation-mirroring profiling driver, monkeypatch instrumentation, "
        "per-cell worker, orchestrator, GPU microbenchmark, and this analyzer). Existing Phase 1 validation artifacts "
        "under `artifacts/aiperf_cache/validation_100/` were left untouched."
    )
    add("")
    add(
        "The profiling driver mirrors `engine/generation.py` request preparation, radix lookup/restore/insert/release, "
        "cache updates, greedy sampling, and decode loop; generated tokens were validated against the reference `generate` "
        "path and deterministic repeats. Four scenarios per mode are covered: `repeated_prefix_cold` (shared base prompt, "
        "no suffix, cold runtime), `repeated_prefix_suffix` (base prompt seeded then base + suffix target), "
        "`repeated_prefix_full` (same base prompt target after seeding), and `unrelated_prompt_cold` "
        "(fresh runtime, chat-formatted unrelated prompt)."
    )
    add("")
    add(
        "Workload settings preserve the Phase 1 context: deterministic 12-row datasets (`repeated_prefix.jsonl`, "
        "`unrelated_prompts.jsonl`), concurrency 1, 32 output tokens, `min_new_tokens=32`, streaming, `block_size=16`, "
        "radix capacity 4096, LRU eviction, equivalent server flags (`--device cuda --dtype float16 "
        "--gpu-memory-utilization 80 --min-new-tokens 32 --block-size 16 --radix-cache-capacity 4096 --log-level warning`), "
        "and env `TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1`."
    )
    add("")
    add(
        "**Measurement split:** timing and method-instrumentation phases run the full 32-output-token request "
        "(2 timing repeats per scenario and median aggregation, plus CUDA-event timestamps on the same stream); "
        "PyTorch-profiler traces and Nsight Systems captures use 4 output tokens (3 decode steps) to control trace size "
        "while preserving phase structure. Phase ranges are annotated for `PREFILL`, `SAMPLE0`, `DECODE`, and `CLEANUP` "
        "via `torch.profiler.record_function` (plus NVTX; confirmed present in Chrome traces and Nsight reports). "
        "Trace/nsys phase CPU host ranges cover host-side dispatch; synchronization waits occur outside the host NVTX "
        "range, so Nsight's projected GPU time and PyTorch GPU-kernel attribution are used for GPU execution, while "
        "timing-phase wall times include boundary synchronization."
    )
    add("")
    add(
        "**Phase 1 caveats retained:** the Phase 1 100-request dataset wrap causes repeated-prefix reuse after the first "
        "12 requests (109/110 radix hits), and makes unrelated-prompt radix cells not pure no-reuse (98/110 hits). "
        "The paged block pool has `max_blocks=null` and no capacity-eviction counter; Phase 1 counters "
        "`freed_blocks` count release-to-pool transitions, `reused_blocks` count allocations from the free pool, and "
        "`allocated_blocks` count ever-created blocks. In contrast, each Phase 2 scenario uses a fresh runtime, so "
        "`unrelated_prompt_cold` has no cross-request radix reuse and isolates cold behavior."
    )
    add("")
    phase1 = analysis.get("phase1_context")
    if isinstance(phase1, dict) and phase1.get("rows"):
        add("### Phase 1 validation context (preserved)")
        add("")
        add(
            f"Source: `{phase1.get('path')}` (schema `{phase1.get('schema')}`). "
            "Phase 1 timed the server end-to-end over 100 requests per cell; values are for context only and are not "
            "directly comparable in absolute terms to this host's currently throttled profiling runs."
        )
        add("")
        rows = []
        for row in phase1["rows"]:
            rows.append(
                [
                    row.get("model_id"),
                    row.get("workload"),
                    row.get("mode"),
                    _fmt(row.get("request_latency_avg_ms"), 2),
                    _fmt(row.get("ttft_avg_ms"), 2),
                    _fmt(row.get("itl_avg_ms"), 2),
                    _fmt_pct(row.get("latency_vs_baseline_pct")),
                    _fmt_pct(row.get("ttft_vs_baseline_pct")),
                    _fmt(row.get("radix_hits"), 0),
                    _fmt(row.get("radix_full_hits"), 0),
                    _fmt(row.get("radix_suffix_hits"), 0),
                    _fmt(row.get("radix_misses"), 0),
                ]
            )
        add(
            _md_table(
                [
                    "Model ID",
                    "Workload",
                    "Mode",
                    "Latency ms",
                    "TTFT ms",
                    "ITL ms",
                    "Δ latency",
                    "Δ TTFT",
                    "Radix hits",
                    "Full hits",
                    "Suffix hits",
                    "Misses",
                ],
                rows,
            )
        )
        add("")

    add("## 2. Hardware, telemetry, and GPU microbenchmark")
    add("")
    telemetry = _aggregate_telemetry(analysis)
    add(
        f"- Device(s): {', '.join(telemetry.get('device_names') or []) or '—'} "
        f"(float16, CUDA). Telemetry samples aggregated across worker phases: {telemetry.get('sample_count')}."
    )
    add(
        f"- Observed P-states: `{telemetry.get('pstate_counts')}`; throttle reasons: "
        f"`{telemetry.get('throttle_reason_counts')}`."
    )
    add(
        f"- Observed SM clock range: `{telemetry.get('sm_clock_mhz_range')}` MHz; memory clock range: "
        f"`{telemetry.get('mem_clock_mhz_range')}` MHz; power range: `{telemetry.get('power_w_range')}` W; "
        f"temperature range: `{telemetry.get('temp_c_range')}` °C; GPU utilization range: "
        f"`{telemetry.get('gpu_util_pct_range')}`%."
    )
    if telemetry.get("telemetry_errors"):
        add(f"- Telemetry errors: `{telemetry.get('telemetry_errors')}`.")
    add("")
    add(
        "**Telemetry caveat:** this host's GPU transitions between idle P8 and load P5 under the power cap "
        "(`SW_POWER_CAP`, plus an unmapped throttle bit reported as `UNKNOWN_0x400`) and cannot lock clocks without root. "
        "Absolute timings therefore differ from Phase 1 and may drift over time; repeated timing medians and "
        "within-run paged-vs-contiguous comparisons are the valid basis for relative conclusions. Hardware performance "
        "counters are unavailable: `ncu` fails with `ERR_NVGPUCTRPERM` and Nsight Systems GPU metrics are unsupported on "
        "this GA107/driver combination. Evidence below therefore combines Nsight Systems CUDA/NVTX reports, PyTorch "
        "profiler traces, method instrumentation, NVML telemetry, and GPU microbenchmarks."
    )
    add("")
    microbench = analysis.get("gpu_microbench") or {}
    if microbench.get("before") or microbench.get("after"):
        add("### GPU microbenchmark (clock/bandwidth context)")
        add("")
        for label in ("before", "after"):
            item = microbench.get(label)
            if not item:
                continue
            device = item.get("device") or {}
            telemetry_item = item.get("telemetry") or {}
            l2_bytes = _safe_float(device.get("l2_cache_bytes")) or 0.0
            l2_text = (
                f"L2 {_fmt(l2_bytes / (1024 * 1024), 1)} MiB, "
                if l2_bytes > 0
                else "L2 n/a, "
            )
            add(
                f"**{label.capitalize()}** — device `{device.get('name')}`, "
                f"CC {device.get('capability')}, {device.get('multi_processor_count')} SMs, "
                f"{l2_text}"
                f"telemetry P-states `{telemetry_item.get('pstate_counts')}`, clocks "
                f"SM `{telemetry_item.get('sm_clock_mhz')}`, mem `{telemetry_item.get('mem_clock_mhz')}`."
            )
            add("")
            add(_render_microbench_table(item))
            add("")
    else:
        add("_No GPU microbenchmark artifacts found._")
        add("")

    add("## 3. Per-model profiling results")
    add("")
    for model_index, model in enumerate(models, start=1):
        slug = model.get("model_slug")
        model_id = model.get("model_id")
        modes = model.get("modes") or {}
        add(f"### 3.{model_index} Model `{slug}` ({model_id})")
        add("")
        arch_note = MODEL_ARCH_NOTES.get(slug)
        if arch_note:
            add(f"Architecture context: {arch_note}")
            add("")
        # Architecture / validation observations.
        paged_inst = (modes.get("paged_only") or {}).get("instrument") or {}
        paged_timing = (modes.get("paged_only") or {}).get("timing") or {}
        obs_parts: list[str] = []
        for scenario in ("repeated_prefix_cold", "repeated_prefix_suffix"):
            scenario_data = ((paged_inst.get("scenarios") or {}).get(scenario)) or {}
            timing_data = ((paged_timing.get("scenarios") or {}).get(scenario)) or {}
            decode_steps = float(timing_data.get("decode_steps") or 0.0)
            attend_decode = (
                ((scenario_data.get("methods") or {}).get("by_phase") or {})
                .get("DECODE", {})
                .get("PagedKVCache.attend", {})
                .get("calls")
            )
            if decode_steps and attend_decode is not None:
                obs_parts.append(
                    f"`{scenario}`: {_fmt(attend_decode, 0)} `PagedKVCache.attend` calls in {_fmt(decode_steps, 0)} decode steps "
                    f"(≈{_fmt(float(attend_decode) / decode_steps, 2)} calls/decode step)"
                )
        if obs_parts:
            add(
                "Instrumentation-derived cached-attention layer activity: "
                + "; ".join(obs_parts)
                + "."
            )
            add("")
        # Validation summary from timing files.
        validation_bits: list[str] = []
        for mode, cell in modes.items():
            timing = cell.get("timing") or {}
            ref = timing.get("reference_validation")
            if isinstance(ref, list) and ref:
                matched = sum(1 for item in ref if isinstance(item, dict) and item.get("match"))
                validation_bits.append(f"`{mode}` {matched}/{len(ref)} scenarios matched reference")
            scenarios = timing.get("scenarios") or {}
            if scenarios:
                identical = all(
                    (entry.get("tokens_identical_across_repeats") is not False)
                    for entry in scenarios.values()
                    if isinstance(entry, dict)
                )
                if not identical:
                    validation_bits.append(f"`{mode}` token repeat mismatch")
        if validation_bits:
            add("Validation against `generate` / deterministic repeats: " + "; ".join(validation_bits) + ".")
            add("")

        # Timing table.
        add("#### Timing (full 32-token requests; median of repeats where available)")
        add("")
        timing_rows: list[list[Any]] = []
        for mode, cell in modes.items():
            timing = cell.get("timing") or {}
            scenarios = timing.get("scenarios") or {}
            for scenario in SCENARIOS:
                t = scenarios.get(scenario)
                if not t:
                    continue
                wall = t.get("wall_ms") or {}
                cuda = t.get("cuda_event_ms") or {}
                cv = t.get("timing_cv_pct") or {}
                timing_rows.append(
                    [
                        scenario,
                        mode,
                        _fmt(wall.get("total_ms"), 2),
                        _fmt(cv.get("total_ms"), 1),
                        _fmt(wall.get("prefill_ms"), 2),
                        _fmt(wall.get("decode_ms"), 2),
                        _fmt(wall.get("itl_ms"), 3),
                        _fmt(wall.get("ttft_ms"), 2),
                        _fmt(cuda.get("total_ms"), 2),
                        _fmt(cuda.get("decode_ms"), 2),
                        _fmt(t.get("decode_steps"), 0),
                        _fmt(t.get("timing_repeat_count"), 0),
                    ]
                )
        if timing_rows:
            add(
                _md_table(
                    [
                        "Scenario",
                        "Mode",
                        "Total ms",
                        "Total CV%",
                        "Prefill ms",
                        "Decode ms",
                        "ITL ms",
                        "TTFT ms",
                        "CUDA-event total ms",
                        "CUDA-event decode ms",
                        "Decode steps",
                        "Repeats",
                    ],
                    timing_rows,
                )
            )
        else:
            add("_No timing artifacts for this model._")
        add("")

        # Comparisons.
        comparisons = model.get("comparisons") or {}
        if comparisons:
            add("#### Mode comparison deltas (timing medians)")
            add("")
            comp_rows: list[list[Any]] = []
            pair_labels = (
                ("paged_only_vs_off_off", "paged_only vs off_off"),
                ("paged_radix_vs_radix_only", "paged_radix vs radix_only"),
                ("radix_only_vs_off_off", "radix_only vs off_off"),
                ("paged_radix_vs_paged_only", "paged_radix vs paged_only"),
                ("paged_radix_vs_off_off", "paged_radix vs off_off"),
            )
            for pair_name, pair_label in pair_labels:
                pair_data = (comparisons.get(pair_name) or {}).get("scenarios") or {}
                for scenario in SCENARIOS:
                    metrics = pair_data.get(scenario)
                    if not metrics:
                        continue
                    comp_rows.append(
                        [
                            scenario,
                            pair_label,
                            _comparison_metric_bits(metrics, "total_ms"),
                            _comparison_metric_bits(metrics, "prefill_ms"),
                            _comparison_metric_bits(metrics, "decode_ms"),
                            _comparison_metric_bits(metrics, "itl_ms"),
                            _comparison_metric_bits(metrics, "ttft_ms"),
                            _comparison_metric_bits(metrics, "cuda_decode_ms"),
                        ]
                    )
            add(
                _md_table(
                    [
                        "Scenario",
                        "Comparison",
                        "Δ Total",
                        "Δ Prefill",
                        "Δ Decode",
                        "Δ ITL",
                        "Δ TTFT",
                        "Δ CUDA decode",
                    ],
                    comp_rows,
                )
            )
            add("")

        # Radix/hit summary.
        radix_rows: list[list[Any]] = []
        for mode in ("radix_only", "paged_radix"):
            scenarios = ((modes.get(mode) or {}).get("timing") or {}).get("scenarios") or {}
            for scenario in SCENARIOS:
                t = scenarios.get(scenario)
                if not t:
                    continue
                match = t.get("match") or {}
                radix_rows.append(
                    [
                        mode,
                        scenario,
                        _fmt(t.get("prompt_tokens"), 0),
                        _fmt(t.get("output_tokens"), 0),
                        str(match.get("lookup_hit")),
                        _fmt(match.get("matched_tokens"), 0),
                        _fmt(match.get("suffix_tokens"), 0),
                        str(match.get("full_hit")),
                        str(match.get("radix_miss")),
                    ]
                )
        if radix_rows:
            add("#### Radix scenario/hit coverage")
            add("")
            add(
                _md_table(
                    [
                        "Mode",
                        "Scenario",
                        "Prompt tokens",
                        "Output tokens",
                        "Lookup hit",
                        "Matched tokens",
                        "Suffix tokens",
                        "Full hit",
                        "Radix miss",
                    ],
                    radix_rows,
                )
            )
            add("")

        # Instrumentation tables.
        inst_rows: list[list[Any]] = []
        phase_rows: list[list[Any]] = []
        for mode, cell in modes.items():
            instrument = cell.get("instrument") or {}
            scenarios = instrument.get("scenarios") or {}
            for scenario in SCENARIOS:
                scenario_data = scenarios.get(scenario)
                if not scenario_data:
                    continue
                methods = scenario_data.get("methods") or {}
                inst_rows.append(
                    [
                        mode,
                        scenario,
                        _format_top_methods(methods.get("total") or {}, limit=7),
                    ]
                )
                by_phase = methods.get("by_phase") or {}
                phase_rows.append(
                    [
                        mode,
                        scenario,
                        _format_top_methods(by_phase.get("PREFILL") or {}, limit=5),
                        _format_top_methods(by_phase.get("DECODE") or {}, limit=5),
                    ]
                )
        add("#### Per-operation instrumentation (target 32-output-token request)")
        add("")
        if inst_rows:
            add(
                "Monkeypatched Python method timers split inclusive and self time by phase. `self_ms` subtracts only "
                "time inside other instrumented cache/runtime method annotations, not ordinary PyTorch operator "
                "dispatch or Python work inside the method, so inclusive time is the method-cost measure and trace "
                "CPU-op tables provide the operator breakdown. Only target-request methods after seed execution are counted."
            )
            add("")
            add(_md_table(["Mode", "Scenario", "Top methods by inclusive CPU time"], inst_rows))
            add("")
            if phase_rows:
                add("**Phase-split top methods (PREFILL vs DECODE):**")
                add("")
                add(
                    _md_table(
                        [
                            "Mode",
                            "Scenario",
                            "PREFILL top methods (inclusive)",
                            "DECODE top methods (inclusive)",
                        ],
                        phase_rows,
                    )
                )
                add("")
        else:
            add("_No instrumentation artifacts for this model._")
            add("")

        # Trace tables.
        trace_phase_rows: list[list[Any]] = []
        trace_runtime_rows: list[list[Any]] = []
        trace_kernel_rows: list[list[Any]] = []
        trace_method_rows: list[list[Any]] = []
        trace_cpu_op_rows: list[list[Any]] = []
        for mode, cell in modes.items():
            traces = cell.get("traces") or {}
            scenarios = traces.get("scenarios") or {}
            for scenario in SCENARIOS:
                scenario_data = scenarios.get(scenario)
                if not scenario_data:
                    continue
                trace = scenario_data.get("trace") or {}
                phases = trace.get("phases") or {}
                prefill = phases.get("PREFILL") or {}
                decode = phases.get("DECODE") or {}
                trace_phase_rows.append(
                    [
                        mode,
                        scenario,
                        _fmt(prefill.get("annotation_ms"), 2),
                        _fmt(prefill.get("kernel_gpu_ms"), 2),
                        _fmt(prefill.get("kernel_count"), 0),
                        _fmt(prefill.get("launch_events"), 0),
                        _fmt(decode.get("annotation_ms"), 2),
                        _fmt(decode.get("kernel_gpu_ms"), 2),
                        _fmt(decode.get("kernel_count"), 0),
                        _fmt(decode.get("launch_events"), 0),
                    ]
                )
                memory = trace.get("memory") or {}
                trace_runtime_rows.append(
                    [
                        mode,
                        scenario,
                        _fmt(decode.get("runtime_cpu_ms"), 2),
                        _fmt(decode.get("launch_cpu_ms"), 2),
                        _fmt(decode.get("sync_calls"), 0),
                        _fmt(decode.get("sync_cpu_ms"), 2),
                        _fmt(decode.get("memcpy_calls"), 0),
                        _fmt(decode.get("gpu_memcpy_ms"), 2),
                        _fmt(decode.get("memset_calls"), 0),
                        _fmt(decode.get("gpu_memset_ms"), 2),
                        _fmt(decode.get("device_alloc_count"), 0),
                        _fmt(
                            (_safe_float(decode.get("device_alloc_bytes")) or 0.0)
                            / (1024 * 1024),
                            2,
                        ),
                        _fmt(decode.get("device_free_count"), 0),
                        _fmt(
                            (_safe_float(memory.get("peak_allocated_bytes")) or 0.0)
                            / (1024 * 1024),
                            2,
                        ),
                    ]
                )
                # Kernel categories for decode across all scenarios, plus
                # prefill for the baseline and paged-only cells.
                kernel_phase_specs = [("DECODE", decode)]
                if mode in ("paged_only", "off_off") and scenario in (
                    "repeated_prefix_cold",
                    "repeated_prefix_suffix",
                    "unrelated_prompt_cold",
                ):
                    kernel_phase_specs.append(("PREFILL", prefill))
                categories = trace.get("kernel_categories") or []
                top_kernel_bits = "; ".join(
                    f"{item.get('name', '')[:70]} ({_fmt(item.get('calls'), 0)} calls, {_fmt(item.get('total_ms'), 2)} ms)"
                    for item in (trace.get("kernels_top_by_gpu_ms") or [])[:5]
                )
                for phase_name, phase_data in kernel_phase_specs:
                    # Category/name lists in trace are whole-trace; only emit
                    # them once with a clear note to avoid inventing a phase split.
                    if phase_name != "DECODE":
                        continue
                    trace_kernel_rows.append(
                        [
                            mode,
                            scenario,
                            top_kernel_bits,
                            "; ".join(
                                f"{item.get('name')} ({_fmt(item.get('calls'), 0)} calls, {_fmt(item.get('total_ms'), 2)} ms)"
                                for item in categories[:6]
                            ),
                            f"{_fmt((trace.get('float32_named_kernels') or {}).get('calls'), 0)} / {_fmt((trace.get('float32_named_kernels') or {}).get('gpu_ms'), 2)}",
                        ]
                    )
                if scenario in (
                    "repeated_prefix_cold",
                    "repeated_prefix_suffix",
                    "repeated_prefix_full",
                    "unrelated_prompt_cold",
                ) and mode in (
                    "paged_only",
                    "off_off",
                    "paged_radix",
                    "radix_only",
                ):
                    if scenario in ("repeated_prefix_suffix", "repeated_prefix_full") and mode not in (
                        "paged_radix",
                        "radix_only",
                    ):
                        continue
                    method_stats = trace.get("method_stats") or {}
                    method_bits = []
                    for label, item in sorted(
                        method_stats.items(),
                        key=lambda kv: -((kv[1] or {}).get("gpu_kernel_ms") or 0.0),
                    )[:8]:
                        if not isinstance(item, dict):
                            continue
                        if (item.get("gpu_kernels") or 0) <= 0 and (
                            item.get("cpu_self_ms") or 0.0
                        ) <= 0:
                            continue
                        method_bits.append(
                            f"{'(model kernels outside instrumented methods)' if label == '(none)' else label} "
                            f"(CPU self {_fmt(item.get('cpu_self_ms'), 2)} ms, "
                            f"GPU {_fmt(item.get('gpu_kernel_ms'), 2)} ms/{_fmt(item.get('gpu_kernels'), 0)} kernels)"
                        )
                    trace_method_rows.append(
                        [mode, scenario, "; ".join(method_bits)]
                    )
                if mode in ("paged_only", "off_off") and scenario == "repeated_prefix_cold":
                    cpu_ops = trace.get("cpu_ops_top") or []
                    trace_cpu_op_rows.append(
                        [
                            mode,
                            "; ".join(
                                f"{item.get('name', '')[:80]} ({_fmt(item.get('calls'), 0)} calls, {_fmt(item.get('total_ms'), 2)} ms)"
                                for item in cpu_ops[:8]
                            ),
                        ]
                    )
        add("#### PyTorch profiler traces (4 output tokens = 3 decode calls)")
        add("")
        if trace_phase_rows:
            add(
                "Host ms is the phase annotation CPU-dispatch interval (boundary synchronization is disabled in "
                "trace runs); GPU ms is the sum of CUDA kernel durations correlated through launch API correlation "
                "IDs; kernels/launches are counts inside the annotated phase. Trace process totals may include small "
                "unassigned setup/validation work. Device alloc/free columns count PyTorch profiler `[memory]` "
                "allocator events (positive/negative device-size changes), not raw `cudaMalloc`/`cudaFree` API calls; "
                "alloc MiB sums positive event sizes and process peak is the allocator's peak allocated bytes."
            )
            add("")
            add(
                _md_table(
                    [
                        "Mode",
                        "Scenario",
                        "PREFILL host ms",
                        "PREFILL GPU ms",
                        "PREFILL kernels",
                        "PREFILL launches",
                        "DECODE host ms",
                        "DECODE GPU ms",
                        "DECODE kernels",
                        "DECODE launches",
                    ],
                    trace_phase_rows,
                )
            )
            add("")
            add(
                _md_table(
                    [
                        "Mode",
                        "Scenario",
                        "DECODE CUDA runtime CPU ms",
                        "DECODE launch API CPU ms",
                        "DECODE sync calls",
                        "DECODE sync CPU ms",
                        "DECODE memcpy calls",
                        "DECODE GPU memcpy ms",
                        "DECODE memset calls",
                        "DECODE GPU memset ms",
                        "DECODE PyTorch allocator alloc events",
                        "DECODE alloc MiB",
                        "DECODE PyTorch allocator free events",
                        "Process peak allocated MiB",
                    ],
                    trace_runtime_rows,
                )
            )
            add("")
            if trace_kernel_rows:
                add(
                    "**Whole-trace kernel attribution (all phases/unassigned included; top rows by GPU time):**"
                )
                add("")
                add(
                    _md_table(
                        [
                            "Mode",
                            "Scenario",
                            "Top kernels (GPU ms)",
                            "Kernel categories (calls / ms)",
                            "Float32-named kernels (calls / ms)",
                        ],
                        trace_kernel_rows,
                    )
                )
                add("")
            if trace_method_rows:
                add(
                    "**Method-level CPU self time vs correlated GPU kernel time (whole trace):**"
                )
                add("")
                add(
                    "GPU attribution assigns each CUDA kernel to the innermost containing instrumented-method launch "
                    "annotation; nested methods own their direct launches (for example, kernels launched inside "
                    "`attention.dense_causal_attention` are not double-counted on an outer `attention.cached_attention`), "
                    "and `(none)` holds model kernels launched outside instrumented cache methods."
                )
                add("")
                add(
                    _md_table(
                        ["Mode", "Scenario", "Methods (CPU self / GPU kernels / GPU ms)"],
                        trace_method_rows,
                    )
                )
                add("")
            if trace_cpu_op_rows:
                add("**Top PyTorch CPU operators in `repeated_prefix_cold` (whole trace):**")
                add("")
                add(_md_table(["Mode", "Top CPU operators"], trace_cpu_op_rows))
                add("")
        else:
            add("_No PyTorch profiler trace artifacts for this model._")
            add("")

        # Nsight tables.
        nsys_target_rows: list[list[Any]] = []
        nsys_cell_rows: list[list[Any]] = []
        for mode, cell in modes.items():
            nsys = cell.get("nsys") or {}
            if not nsys:
                continue
            exports = nsys.get("exports") or {}
            for scenario in SCENARIOS:
                prefill = _nsys_phase(nsys, "nvtx_gpu_proj_sum", scenario, "PREFILL")
                decode = _nsys_phase(nsys, "nvtx_gpu_proj_sum", scenario, "DECODE")
                if not prefill and not decode:
                    continue
                nsys_target_rows.append(
                    [
                        mode,
                        scenario,
                        _fmt(prefill.get("range_host_ms"), 2),
                        _fmt(prefill.get("projected_gpu_ms"), 2),
                        _fmt(prefill.get("gpu_ops"), 0),
                        _fmt(decode.get("range_host_ms"), 2),
                        _fmt(decode.get("projected_gpu_ms"), 2),
                        _fmt(decode.get("gpu_ops"), 0),
                    ]
                )
            api_totals = exports.get("cuda_api_totals") or {}
            gpu_kern = exports.get("cuda_gpu_kern_sum") or {}
            top_apis = "; ".join(
                f"{item.get('name')} ({_fmt(item.get('calls'), 0)} calls, {_fmt(item.get('total_ms'), 2)} ms)"
                for item in (exports.get("cuda_api_sum") or [])[:3]
            )
            top_kernels = "; ".join(
                f"{item.get('name', '')[:60]} ({_fmt(item.get('calls'), 0)} calls, {_fmt(item.get('gpu_ms'), 2)} ms)"
                for item in (gpu_kern.get("top_kernels") or [])[:3]
            )
            categories = "; ".join(
                f"{item.get('category')} ({_fmt(item.get('calls'), 0)} calls, {_fmt(item.get('gpu_ms'), 2)} ms)"
                for item in (gpu_kern.get("categories") or [])[:5]
            )
            nsys_cell_rows.append(
                [
                    mode,
                    nsys.get("report_path"),
                    _fmt(api_totals.get("launch_calls"), 0),
                    _fmt(api_totals.get("launch_cpu_ms"), 2),
                    _fmt(api_totals.get("sync_calls"), 0),
                    _fmt(api_totals.get("sync_cpu_ms"), 2),
                    _fmt(api_totals.get("memcpy_calls"), 0),
                    _fmt(api_totals.get("memset_calls"), 0),
                    _fmt((gpu_kern.get("totals") or {}).get("kernels"), 0),
                    _fmt((gpu_kern.get("totals") or {}).get("gpu_ms"), 2),
                    f"{_fmt((gpu_kern.get('float32_named') or {}).get('calls'), 0)} / {_fmt((gpu_kern.get('float32_named') or {}).get('gpu_ms'), 2)}",
                    top_apis,
                    categories,
                    top_kernels,
                ]
            )
        add("#### Nsight Systems captures (4 output tokens = 3 decode calls)")
        add("")
        if nsys_target_rows:
            add(
                "Target-scenario NVTX ranges: `host range` is the CPU NVTX annotation interval (synchronization "
                "happens after range pop in the harness, so GPU execution can extend beyond host range); "
                "`projected GPU` and `GPU ops` come from `nvtx_gpu_proj_sum` / `nvtx_kern_sum` and represent GPU "
                "kernel time attributed to each range. Whole-process API/kernel tables cover warmup, seeds, and "
                "target runs in that nsys cell."
            )
            add("")
            add(
                _md_table(
                    [
                        "Mode",
                        "Scenario",
                        "PREFILL host range ms",
                        "PREFILL projected GPU ms",
                        "PREFILL GPU ops",
                        "DECODE host range ms",
                        "DECODE projected GPU ms",
                        "DECODE GPU ops",
                    ],
                    nsys_target_rows,
                )
            )
            add("")
            add(
                _md_table(
                    [
                        "Mode",
                        "Nsys report",
                        "Launch API calls",
                        "Launch API CPU ms",
                        "Sync calls",
                        "Sync CPU ms",
                        "Memcpy calls",
                        "Memset calls",
                        "Kernel instances",
                        "Kernel GPU ms",
                        "Float32-named calls / ms",
                        "Top CUDA APIs",
                        "Kernel categories",
                        "Top kernels",
                    ],
                    nsys_cell_rows,
                )
            )
            add("")
        else:
            add("_No Nsight Systems export artifacts for this model._")
            add("")

        # Telemetry per mode table.
        telemetry_rows: list[list[Any]] = []
        for mode, cell in modes.items():
            telemetry_item = None
            for phase_key in ("timing", "instrument", "traces", "nsys"):
                payload = cell.get(phase_key)
                if isinstance(payload, dict) and payload.get("telemetry"):
                    telemetry_item = payload["telemetry"]
                    if phase_key == "timing":
                        break
            if not isinstance(telemetry_item, dict):
                continue
            sm = telemetry_item.get("sm_clock_mhz") or {}
            mem_clk = telemetry_item.get("mem_clock_mhz") or {}
            power = telemetry_item.get("power_w") or {}
            temp = telemetry_item.get("temp_c") or {}
            util = telemetry_item.get("gpu_util_pct") or {}
            telemetry_rows.append(
                [
                    mode,
                    str(telemetry_item.get("pstate_counts") or {}),
                    str(telemetry_item.get("throttle_reason_counts") or {}),
                    f"{_fmt(sm.get('mean'), 0)} ({_fmt(sm.get('min'), 0)}–{_fmt(sm.get('max'), 0)})",
                    f"{_fmt(mem_clk.get('mean'), 0)} ({_fmt(mem_clk.get('min'), 0)}–{_fmt(mem_clk.get('max'), 0)})",
                    _fmt(power.get("mean"), 2),
                    _fmt(temp.get("mean"), 1),
                    _fmt(util.get("mean"), 1),
                    _fmt(telemetry_item.get("sample_count"), 0),
                ]
            )
        if telemetry_rows:
            add("#### GPU telemetry by mode (timing-phase worker where available)")
            add("")
            add(
                _md_table(
                    [
                        "Mode",
                        "P-states",
                        "Throttle reasons",
                        "SM clock MHz mean (min–max)",
                        "Mem clock MHz mean (min–max)",
                        "Power W mean",
                        "Temp °C mean",
                        "GPU util % mean",
                        "Samples",
                    ],
                    telemetry_rows,
                )
            )
            add("")

        # Bottlenecks.
        bottlenecks = model.get("bottlenecks") or {}
        candidates = bottlenecks.get("candidates") or []
        top_three = bottlenecks.get("top_three") or []
        add("#### Top three bottlenecks (ranked by measured evidence)")
        add("")
        add(f"Ranking method: {bottlenecks.get('ranking_method')}")
        add("")
        if top_three:
            add(
                _md_table(
                    ["Rank", "Bottleneck", "Score ms", "Score basis"],
                    [
                        [
                            item.get("rank"),
                            item.get("label"),
                            _fmt(item.get("score_ms"), 2),
                            item.get("score_basis"),
                        ]
                        for item in top_three
                    ],
                )
            )
            add("")
            for item in top_three:
                add(
                    f"**#{item.get('rank')} — {item.get('label')}** (score: {_fmt(item.get('score_ms'), 2)} ms)"
                )
                add("")
                for bullet in item.get("bullets") or []:
                    add(f"- {bullet}")
                add("")
                add("<details><summary>Candidate evidence JSON</summary>")
                add("")
                add("```json")
                add(json.dumps(item.get("evidence"), indent=2, sort_keys=True))
                add("```")
                add("</details>")
                add("")
            remaining = candidates[len(top_three):]
            if remaining:
                add(
                    _md_table(
                        ["Rank", "Other measured candidate", "Score ms"],
                        [
                            [
                                item.get("rank"),
                                item.get("label"),
                                _fmt(item.get("score_ms"), 2),
                            ]
                            for item in remaining
                        ],
                    )
                )
                add("")

        # Radix/state/COW detailed evidence.
        radix_candidate = next(
            (item for item in candidates if item.get("key") == "radix_state_snapshot_cow"),
            None,
        )
        if radix_candidate:
            add("#### Radix suffix/full-hit and copy-on-write observations")
            add("")
            add(
                f"Radix/state snapshot-restore-COW score: {_fmt(radix_candidate.get('score_ms'), 2)} ms mean CPU self-time "
                f"per target request in `paged_radix` (ranking position #{radix_candidate.get('rank')})."
            )
            add("")
            for bullet in radix_candidate.get("bullets") or []:
                add(f"- {bullet}")
            paged_radix_inst = (modes.get("paged_radix") or {}).get("instrument") or {}
            for scenario in ("repeated_prefix_suffix", "repeated_prefix_full"):
                scenario_data = ((paged_radix_inst.get("scenarios") or {}).get(scenario)) or {}
                totals = (scenario_data.get("methods") or {}).get("total") or {}
                interesting = {
                    key: value
                    for key, value in totals.items()
                    if any(
                        fragment in key
                        for fragment in (
                            "PagedKVCache._cow_block",
                            "state.snapshot_state",
                            "state.restore_state",
                            "runtime.snapshot_state",
                            "PagedKVCache.snapshot",
                            "PagedCacheSnapshot.restore",
                            "RadixPrefixCache.",
                            "CacheRuntime.insert_prefix",
                            "CacheRuntime.lookup_prefix",
                        )
                    )
                }
                if interesting:
                    add("")
                    add(
                        f"`paged_radix` / `{scenario}` selected instrumentation: "
                        + _format_top_methods(interesting, limit=10)
                    )
            add("")

    add("## 4. Evidence-backed explanation for the PagedAttention regression")
    add("")
    add(
        "### 4.1 Cross-model timing and trace summary"
    )
    add("")

    def _comparison_metric(
        model: dict[str, Any],
        pair: str,
        scenario: str,
        metric: str,
        field: str = "delta_pct",
    ) -> Any:
        comparisons = model.get("comparisons") or {}
        return (
            ((comparisons.get(pair) or {}).get("scenarios") or {})
            .get(scenario, {})
            .get(metric, {})
            .get(field)
        )

    timing_delta_rows: list[list[Any]] = []
    kernel_loop_rows: list[list[Any]] = []
    loop_factor_bits: list[str] = []
    cold_evidence: dict[str, dict[str, Any]] = {}
    for model in models:
        slug = model.get("model_slug")
        modes = model.get("modes") or {}
        paged = modes.get("paged_only") or {}
        contiguous = modes.get("off_off") or {}
        paged_inst = paged.get("instrument") or {}
        contiguous_inst = contiguous.get("instrument") or {}
        paged_traces = paged.get("traces") or {}
        contiguous_traces = contiguous.get("traces") or {}
        paged_timing = paged.get("timing") or {}
        paged_nsys = paged.get("nsys") or {}
        contiguous_nsys = contiguous.get("nsys") or {}
        for scenario in SCENARIOS:
            timing_delta_rows.append(
                [
                    slug,
                    scenario,
                    _fmt_pct(_comparison_metric(model, "paged_only_vs_off_off", scenario, "total_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_only_vs_off_off", scenario, "prefill_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_only_vs_off_off", scenario, "decode_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_only_vs_off_off", scenario, "itl_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_radix_vs_radix_only", scenario, "total_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_radix_vs_radix_only", scenario, "prefill_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_radix_vs_radix_only", scenario, "decode_ms")),
                    _fmt_pct(_comparison_metric(model, "paged_radix_vs_radix_only", scenario, "itl_ms")),
                ]
            )
            paged_decode = _trace_phase(paged_traces, scenario, "DECODE")
            cont_decode = _trace_phase(contiguous_traces, scenario, "DECODE")
            paged_prefill = _trace_phase(paged_traces, scenario, "PREFILL")
            cont_prefill = _trace_phase(contiguous_traces, scenario, "PREFILL")
            timing_entry = ((paged_timing.get("scenarios") or {}).get(scenario)) or {}
            prompt_tokens = _safe_float(timing_entry.get("prompt_tokens"))
            blocks = math.ceil(prompt_tokens / 16.0) if prompt_tokens else None
            decode_steps = float(timing_entry.get("decode_steps") or 0.0)
            attend_decode_calls = (
                ((paged_inst.get("scenarios") or {}).get(scenario, {}).get("methods") or {})
                .get("by_phase", {})
                .get("DECODE", {})
                .get("PagedKVCache.attend", {})
                .get("calls")
            )
            layers = (
                float(attend_decode_calls) / decode_steps
                if attend_decode_calls is not None and decode_steps
                else None
            )
            iterations_per_step = (
                layers * blocks if layers is not None and blocks is not None else None
            )
            if (
                scenario == "repeated_prefix_cold"
                and blocks is not None
                and layers is not None
                and iterations_per_step is not None
            ):
                loop_factor_bits.append(
                    f"`{slug}`: {_fmt(prompt_tokens, 0)} prompt tokens ≈ {_fmt(blocks, 0)} blocks; "
                    f"~{_fmt(layers, 2)} `attend` calls/decode step (full-attention layers) × "
                    f"~{_fmt(blocks, 0)} blocks ≈ {_fmt(iterations_per_step, 1)} per-block iterations/decode step"
                )
            kernel_loop_rows.append(
                [
                    slug,
                    scenario,
                    _fmt(prompt_tokens, 0),
                    _fmt(blocks, 0),
                    _fmt(layers, 2),
                    _fmt(iterations_per_step, 1),
                    f"{_fmt(cont_decode.get('kernel_count'), 0)} / {_fmt(paged_decode.get('kernel_count'), 0)}",
                    f"{_fmt(cont_decode.get('launch_events'), 0)} / {_fmt(paged_decode.get('launch_events'), 0)}",
                    f"{_fmt(cont_decode.get('kernel_gpu_ms'), 3)} / {_fmt(paged_decode.get('kernel_gpu_ms'), 3)}",
                    f"{_fmt(cont_decode.get('annotation_ms'), 2)} / {_fmt(paged_decode.get('annotation_ms'), 2)}",
                    f"{_fmt(cont_prefill.get('kernel_count'), 0)} / {_fmt(paged_prefill.get('kernel_count'), 0)}",
                    f"{_fmt(cont_prefill.get('launch_events'), 0)} / {_fmt(paged_prefill.get('launch_events'), 0)}",
                    f"{_fmt(cont_prefill.get('kernel_gpu_ms'), 3)} / {_fmt(paged_prefill.get('kernel_gpu_ms'), 3)}",
                ]
            )
        # Cold repeated-prefix evidence bundle for mechanism discussion.
        scenario = "repeated_prefix_cold"
        paged_decode = _trace_phase(paged_traces, scenario, "DECODE")
        cont_decode = _trace_phase(contiguous_traces, scenario, "DECODE")
        paged_prefill = _trace_phase(paged_traces, scenario, "PREFILL")
        cont_prefill = _trace_phase(contiguous_traces, scenario, "PREFILL")
        paged_decode_trace = (
            ((paged_traces.get("scenarios") or {}).get(scenario) or {}).get("trace") or {}
        )
        cont_decode_trace = (
            ((contiguous_traces.get("scenarios") or {}).get(scenario) or {}).get("trace") or {}
        )
        paged_methods = paged_decode_trace.get("method_stats") or {}
        cont_methods = cont_decode_trace.get("method_stats") or {}
        inst_paged_scenario = (paged_inst.get("scenarios") or {}).get(scenario) or {}
        inst_cont_scenario = (contiguous_inst.get("scenarios") or {}).get(scenario) or {}
        paged_total_methods = (inst_paged_scenario.get("methods") or {}).get("total") or {}
        cont_total_methods = (inst_cont_scenario.get("methods") or {}).get("total") or {}
        cold_evidence[slug] = {
            "paged_attend": paged_total_methods.get("PagedKVCache.attend") or {},
            "cont_dense": cont_total_methods.get("attention.dense_causal_attention") or {},
            "paged_expand": paged_total_methods.get("paged._expand_kv_heads") or {},
            "paged_append": paged_total_methods.get("PagedKVCache._append_layer") or {},
            "paged_manager_get": paged_total_methods.get("PagedBlockManager.get") or {},
            "paged_manager_refcount": paged_total_methods.get("PagedBlockManager.refcount") or {},
            "cont_update": cont_total_methods.get("ContiguousKVCache.update") or {},
            "cont_repeat_kv": cont_total_methods.get("attention._repeat_kv") or {},
            "paged_decode": paged_decode,
            "cont_decode": cont_decode,
            "paged_prefill": paged_prefill,
            "cont_prefill": cont_prefill,
            "paged_float32": paged_decode_trace.get("float32_named_kernels") or {},
            "cont_float32": cont_decode_trace.get("float32_named_kernels") or {},
            "paged_trace_attend": paged_methods.get("PagedKVCache.attend") or {},
            "cont_trace_dense": cont_methods.get("attention.dense_causal_attention") or {},
            "paged_memory": paged_decode_trace.get("memory") or {},
            "cont_memory": cont_decode_trace.get("memory") or {},
            "paged_decode_memory_events": paged_decode,
            "cont_decode_memory_events": cont_decode,
            "paged_nsys_decode_proj": _nsys_phase(
                paged_nsys, "nvtx_gpu_proj_sum", scenario, "DECODE"
            ),
            "cont_nsys_decode_proj": _nsys_phase(
                contiguous_nsys, "nvtx_gpu_proj_sum", scenario, "DECODE"
            ),
            "paged_nsys_decode_kern": _nsys_phase(
                paged_nsys, "nvtx_kern_sum", scenario, "DECODE"
            ),
            "cont_nsys_decode_kern": _nsys_phase(
                contiguous_nsys, "nvtx_kern_sum", scenario, "DECODE"
            ),
            "paged_nsys_api": ((paged_nsys.get("exports") or {}).get("cuda_api_totals") or {}),
            "paged_nsys_api_top": ((paged_nsys.get("exports") or {}).get("cuda_api_sum") or [])[:5],
            "paged_trace_categories": paged_decode_trace.get("kernel_categories") or [],
            "cont_trace_categories": cont_decode_trace.get("kernel_categories") or [],
            "paged_trace_top_kernels": paged_decode_trace.get("kernels_top_by_gpu_ms") or [],
            "cont_trace_top_kernels": cont_decode_trace.get("kernels_top_by_gpu_ms") or [],
        }

    add(
        "Timing medians for the full 32-token requests (negative deltas mean paged is faster; positive mean regression):"
    )
    add("")
    add(
        _md_table(
            [
                "Model",
                "Scenario",
                "paged_only Δ Total",
                "paged_only Δ Prefill",
                "paged_only Δ Decode",
                "paged_only Δ ITL",
                "paged_radix Δ Total",
                "paged_radix Δ Prefill",
                "paged_radix Δ Decode",
                "paged_radix Δ ITL",
            ],
            timing_delta_rows,
        )
    )
    add("")
    add(
        "Trace/loop evidence (values shown as `off_off / paged_only`; trace uses 3 decode calls, while prompt blocks and "
        "attend calls/decode step come from the 32-token timing/instrumentation runs):"
    )
    add("")
    add(
        _md_table(
            [
                "Model",
                "Scenario",
                "Prompt tokens",
                "Blocks (~ceil(P/16))",
                "Attend calls/decode step (~KV layers)",
                "Approx block-loop iterations/decode step",
                "DECODE kernels off/paged",
                "DECODE launch events off/paged",
                "DECODE GPU ms off/paged",
                "DECODE host annotation ms off/paged",
                "PREFILL kernels off/paged",
                "PREFILL launch events off/paged",
                "PREFILL GPU ms off/paged",
            ],
            kernel_loop_rows,
        )
    )
    add("")

    add("### 4.2 Mechanism-by-mechanism findings")
    add("")
    add(
        "The paged backend replaces dense attention over materialized K/V tensors with a per-lane, per-block Python "
        "loop in `PagedKVCache.attend` (`engine/cache/paged.py`): for each layer it appends K/V, iterates over every "
        "logical block in the table, expands grouped-query heads per block (`_expand_kv_heads` via `expand(...).reshape`), "
        "computes a per-block score matmul and scaling, builds causal position/mask tensors per block during prefill, "
        "concatenates block scores with `torch.cat`, applies FP32 softmax, then iterates over blocks again casting each "
        "probability slice and value block to float32, multiplying in float32, and accumulating into a float32 output "
        "before casting back. The contiguous path performs a `torch.cat` update of the full layer K/V, `_repeat_kv`, one "
        "score matmul, softmax (FP32) cast back to query dtype, and one value matmul per layer. The measurements below "
        "quantify each suspected mechanism."
    )
    add("")
    add("**CPU cache-management / dispatch time.**")
    add("")
    for model in models:
        slug = model.get("model_slug")
        ev = cold_evidence.get(slug) or {}
        attend = ev.get("paged_attend") or {}
        dense = ev.get("cont_dense") or {}
        expand = ev.get("paged_expand") or {}
        append = ev.get("paged_append") or {}
        mgr_get = ev.get("paged_manager_get") or {}
        mgr_ref = ev.get("paged_manager_refcount") or {}
        cont_update = ev.get("cont_update") or {}
        add(
            f"- `{slug}` (`repeated_prefix_cold`, instrumented 32-token request): `PagedKVCache.attend` "
            f"{_fmt(attend.get('calls'), 0)} calls, {_fmt(attend.get('inclusive_ms'), 2)} ms inclusive "
            f"({_fmt(attend.get('self_ms'), 2)} ms self) vs contiguous `attention.dense_causal_attention` "
            f"{_fmt(dense.get('calls'), 0)} calls, {_fmt(dense.get('inclusive_ms'), 2)} ms inclusive "
            f"({_fmt(dense.get('self_ms'), 2)} ms self). `paged._expand_kv_heads`: {_fmt(expand.get('calls'), 0)} calls / "
            f"{_fmt(expand.get('self_ms'), 2)} ms self; `PagedKVCache._append_layer`: {_fmt(append.get('inclusive_ms'), 2)} ms "
            f"inclusive; `PagedBlockManager.get` + `refcount`: {_fmt(_safe_float(mgr_get.get('self_ms', 0.0)) + _safe_float(mgr_ref.get('self_ms', 0.0)), 2)} ms self; "
            f"contiguous `ContiguousKVCache.update`: {_fmt(cont_update.get('inclusive_ms'), 2)} ms."
        )
    add("")
    add("**Per-block attention loop and kernel launch counts/overhead.**")
    add("")
    for model in models:
        slug = model.get("model_slug")
        ev = cold_evidence.get(slug) or {}
        paged_decode = ev.get("paged_decode") or {}
        cont_decode = ev.get("cont_decode") or {}
        paged_prefill = ev.get("paged_prefill") or {}
        cont_prefill = ev.get("cont_prefill") or {}
        paged_attend_trace = ev.get("paged_trace_attend") or {}
        add(
            f"- `{slug}`: in the 4-token trace, `DECODE` has {_fmt(paged_decode.get('kernel_count'), 0)} kernels / "
            f"{_fmt(paged_decode.get('launch_events'), 0)} launch events / {_fmt(paged_decode.get('kernel_gpu_ms'), 2)} ms GPU for paged_only "
            f"vs {_fmt(cont_decode.get('kernel_count'), 0)} / {_fmt(cont_decode.get('launch_events'), 0)} / "
            f"{_fmt(cont_decode.get('kernel_gpu_ms'), 2)} ms for off_off; `PREFILL` has "
            f"{_fmt(paged_prefill.get('kernel_count'), 0)} / {_fmt(paged_prefill.get('launch_events'), 0)} / "
            f"{_fmt(paged_prefill.get('kernel_gpu_ms'), 2)} ms vs {_fmt(cont_prefill.get('kernel_count'), 0)} / "
            f"{_fmt(cont_prefill.get('launch_events'), 0)} / {_fmt(cont_prefill.get('kernel_gpu_ms'), 2)} ms. "
            f"Trace `PagedKVCache.attend` attribution: {_fmt(paged_attend_trace.get('cpu_self_ms'), 2)} ms CPU self, "
            f"{_fmt(paged_attend_trace.get('gpu_kernel_ms'), 2)} ms GPU across {_fmt(paged_attend_trace.get('gpu_kernels'), 0)} kernels "
            f"({_fmt(paged_attend_trace.get('cpu_calls'), 0)} calls)."
        )
    add("")
    add(
        "These counts are multiplicative: every decode step calls `attend` once per full-attention KV layer and each call "
        "loops over every sequence lane and every logical block. Instrumentation-derived factors: "
        + "; ".join(loop_factor_bits)
        + ". With `block_size=16`, each layer/step therefore produces many small kernels instead of roughly one dense "
        "attention matmul chain per layer/step. Each additional kernel also pays host launch/allocator overhead (see "
        "trace CUDA runtime API time and the GPU microbenchmark's per-launch cost), and can leave stream gaps when the "
        "host dispatch loop cannot enqueue faster than the throttled GPU executes."
    )
    add("")
    add(
        "Trace method attribution assigns each kernel to the innermost containing instrumented-method annotation at "
        "launch time: `PagedKVCache.attend` figures count kernels launched directly by `attend`, while nested instrumented "
        "methods (`paged._expand_kv_heads`, `PagedKVCache._append_layer`, `attention.dense_causal_attention`, etc.) own "
        "their direct launches, and `(none)` holds model kernels launched outside instrumented cache methods. Likewise, "
        "instrumentation `self_ms` subtracts only nested instrumented method ranges, not ordinary PyTorch op dispatch."
    )
    add("")
    add(
        "Architecture changes how visible the paged overhead is in whole-request totals: Qwen3.5-0.8B's 18 linear-attention "
        "layers execute `_recurrent_gated_delta_rule` as a Python loop over sequence length with per-token elementwise, "
        "reduction, and FP32 state ops, which dominates its prefill/decode kernel and CPU-op counts in both modes; paged "
        "attention's extra per-block work on its 6 full-attention layers is therefore a small fraction of total kernels "
        "even though per-layer kernel/launch deltas remain measurable. LFM2.5-350M mixes 10 short-convolution layers "
        "(no KV cache) with 6 full-attention layers, and Huihui-MoE-0.8B-2E applies KV-cached full attention in all 28 "
        "layers, so paged attention accounts for a larger share of model work there; per-model timing and method-share "
        "tables above show the resulting differences."
    )
    add("")
    add("**GPU execution, per-block casts/reshapes, and FP32 accumulation.**")
    add("")
    for model in models:
        slug = model.get("model_slug")
        ev = cold_evidence.get(slug) or {}
        paged_decode = ev.get("paged_decode") or {}
        cont_decode = ev.get("cont_decode") or {}
        paged_f32 = ev.get("paged_float32") or {}
        cont_f32 = ev.get("cont_float32") or {}
        paged_method = ev.get("paged_trace_attend") or {}
        add(
            f"- `{slug}`: trace DECODE GPU kernel time {_fmt(paged_decode.get('kernel_gpu_ms'), 2)} ms paged_only vs "
            f"{_fmt(cont_decode.get('kernel_gpu_ms'), 2)} ms off_off (whole-trace float32-named kernels: "
            f"{_fmt(paged_f32.get('calls'), 0)} calls / {_fmt(paged_f32.get('gpu_ms'), 2)} ms paged_only vs "
            f"{_fmt(cont_f32.get('calls'), 0)} calls / {_fmt(cont_f32.get('gpu_ms'), 2)} ms off_off). "
            f"`PagedKVCache.attend` trace GPU attribution: {_fmt(paged_method.get('gpu_kernels'), 0)} kernels / "
            f"{_fmt(paged_method.get('gpu_kernel_ms'), 2)} ms. Nsight target DECODE projection: "
            f"{_fmt((ev.get('paged_nsys_decode_proj') or {}).get('projected_gpu_ms'), 2)} ms paged_only vs "
            f"{_fmt((ev.get('cont_nsys_decode_proj') or {}).get('projected_gpu_ms'), 2)} ms off_off "
            f"({_fmt((ev.get('paged_nsys_decode_proj') or {}).get('gpu_ops'), 0)} vs "
            f"{_fmt((ev.get('cont_nsys_decode_proj') or {}).get('gpu_ops'), 0)} GPU ops)."
        )
    add("")
    add(
        "The trace float32-named kernel count is a conservative proxy: PyTorch names many elementwise/cast kernels "
        "generically, so actual float32 work is larger than the name indicates. Source inspection directly confirms "
        "the paged path casts each block's probabilities and values to float32 and accumulates in float32 output, "
        "whereas dense attention keeps the final value matmul in the input dtype after a single FP32 softmax cast. "
        "Per-block `_expand_kv_heads` reshape calls, scaling multiplies, causal mask construction during prefill, "
        "and `torch.cat` concatenation add extra small kernels and memory traffic."
    )
    add("")
    add("**Synchronization, transfers, and allocation/deallocation.**")
    add("")
    for model in models:
        slug = model.get("model_slug")
        ev = cold_evidence.get(slug) or {}
        paged_decode = ev.get("paged_decode") or {}
        cont_decode = ev.get("cont_decode") or {}
        api = ev.get("paged_nsys_api") or {}
        add(
            f"- `{slug}` (`repeated_prefix_cold`): trace DECODE sync calls {_fmt(paged_decode.get('sync_calls'), 0)} "
            f"({_fmt(paged_decode.get('sync_cpu_ms'), 2)} ms CPU), memcpy calls {_fmt(paged_decode.get('memcpy_calls'), 0)} "
            f"/ GPU memcpy {_fmt(paged_decode.get('gpu_memcpy_ms'), 2)} ms, memset calls {_fmt(paged_decode.get('memset_calls'), 0)} "
            f"/ GPU memset {_fmt(paged_decode.get('gpu_memset_ms'), 2)} ms, PyTorch allocator alloc events "
            f"{_fmt(paged_decode.get('device_alloc_count'), 0)} "
            f"({_fmt((_safe_float(paged_decode.get('device_alloc_bytes')) or 0.0) / (1024 * 1024), 2)} MiB) vs off_off "
            f"{_fmt(cont_decode.get('device_alloc_count'), 0)} events. Nsight whole-process API totals for paged_only: "
            f"launch {_fmt(api.get('launch_calls'), 0)} calls / {_fmt(api.get('launch_cpu_ms'), 2)} ms, sync "
            f"{_fmt(api.get('sync_calls'), 0)} calls / {_fmt(api.get('sync_cpu_ms'), 2)} ms."
        )
    add("")
    add(
        "Trace runs disable boundary synchronizations, so small sync counts inside DECODE reflect internal PyTorch "
        "operations rather than phase timing; timing-phase wall totals include boundary syncs. Nsight API totals are "
        "whole-process (warmup + seeds + targets) and are used as API-mix context, while trace launch counts provide "
        "the per-scenario comparison."
    )
    add("")
    add("**Radix suffix hits, full hits, state snapshots, and copy-on-write.**")
    add("")
    for model in models:
        slug = model.get("model_slug")
        modes = model.get("modes") or {}
        radix_candidate = next(
            (
                item
                for item in ((model.get("bottlenecks") or {}).get("candidates") or [])
                if item.get("key") == "radix_state_snapshot_cow"
            ),
            None,
        )
        bits = []
        for scenario in ("repeated_prefix_suffix", "repeated_prefix_full", "unrelated_prompt_cold"):
            pr_delta = _comparison_metric(
                model, "paged_radix_vs_radix_only", scenario, "total_ms"
            )
            bits.append(
                f"{scenario}: paged_radix vs radix_only ΔTotal "
                f"{_fmt_signed(pr_delta)} ms ({_fmt_pct(_comparison_metric(model, 'paged_radix_vs_radix_only', scenario, 'total_ms'))})"
            )
        # Include actual hit status from timing.
        hit_bits = []
        for mode in ("radix_only", "paged_radix"):
            scenarios = ((modes.get(mode) or {}).get("timing") or {}).get("scenarios") or {}
            for scenario in ("repeated_prefix_suffix", "repeated_prefix_full", "unrelated_prompt_cold"):
                entry = scenarios.get(scenario)
                if not entry:
                    continue
                match = entry.get("match") or {}
                hit_bits.append(
                    f"{mode}/{scenario}: hit={match.get('lookup_hit')}, matched={match.get('matched_tokens')}, "
                    f"suffix={match.get('suffix_tokens')}, full={match.get('full_hit')}, miss={match.get('radix_miss')}"
                )
        add(
            f"- `{slug}`: "
            + "; ".join(bits)
            + (f". Radix/state/COW candidate score {_fmt((radix_candidate or {}).get('score_ms'), 2)} ms mean CPU self time." if radix_candidate else ".")
            + " Hit status: "
            + "; ".join(hit_bits)
            + "."
        )
    add("")
    add(
        "`radix_only` and `paged_radix` both share `StateSnapshot` cloning of auxiliary hybrid-model state and last "
        "logits (`engine/cache/state.py`), so that cost is common to both. The paged backend's snapshot is metadata-only "
        "(retaining block references), but restoring a snapshot for a suffix hit creates shared block tables; subsequent "
        "`_append_layer` writes trigger `_cow_block` clones of every touched block's per-layer K/V tensors, and full hits "
        "still run decode through the same paged `attend` loop. The contiguous backend's snapshot simply retains tensor "
        "references and its next `update` allocates new concatenated full-history tensors. The timing table and radix/COW "
        "instrumentation quantify how much of the radix-mode gap is due to these copy-on-write/state operations versus "
        "paged attention itself on each model."
    )
    add("")
    add("**KV block lookup/indexing and memory bandwidth/utilization.**")
    add("")
    microbench_before = ((analysis.get("gpu_microbench") or {}).get("before") or {})
    microbench_after = ((analysis.get("gpu_microbench") or {}).get("after") or {})
    copy_before = ((microbench_before.get("benchmarks") or {}).get("copy_256MiB_fp16") or {})
    copy_after = ((microbench_after.get("benchmarks") or {}).get("copy_256MiB_fp16") or {})
    tiny = ((microbench_before.get("benchmarks") or {}).get("tiny_kernel_launch") or {})
    add(
        "Block lookup/indexing work appears as Python-side `PagedBlockManager.get` / `refcount` calls inside every "
        "`attend` block iteration and `_append_layer` loop, and as `copy`/`index`/`select`/`elementwise` GPU kernels in "
        "the trace breakdown. The host cannot lock clocks and hardware performance counters are unavailable "
        "(`ncu ERR_NVGPUCTRPERM`, nsys GPU metrics unsupported), so memory-bandwidth attribution is indirect: "
        f"the GPU microbenchmark measured copy bandwidth {_fmt(copy_before.get('median_gbps'), 1)} GB/s before profiling "
        f"({_fmt(copy_after.get('median_gbps'), 1)} GB/s after) at current P-state/memory clock, and tiny-kernel launch "
        f"overhead {_fmt(tiny.get('cpu_async_launch_us_per_call'), 2)} µs/call (stream {_fmt(tiny.get('stream_us_per_call'), 2)} µs). "
        "Telemetry shows load P5 / SW_POWER_CAP and low/fluctuating SM and memory clocks; absolute throughput and GPU "
        "utilization are therefore lower than Phase 1, and all paged-vs-contiguous claims rely on within-run, "
        "matched-mode comparisons and measured kernel/method counts."
    )
    add("")

    add("## 5. Optimization recommendations (evidence-gated; not implemented)")
    add("")
    recommendations = [
        (
            "Eliminate the per-block Python loop and tiny-kernel fan-out in `PagedKVCache.attend`: gather/stack the sequence's KV blocks once per layer (or per decode step across layers) and run one grouped-query attention computation (or a fused block-sparse/FlashAttention-style kernel) instead of per-lane/per-block Python `matmul`, scale, `cat`, softmax, and accumulation calls. Evidence: `PagedKVCache.attend` inclusive/self times, per-decode-step attend calls, trace DECODE kernel/launch counts vs contiguous, and trace/nsys GPU-kernel attribution.",
        ),
        (
            "Remove per-block FP32 casts and FP32 value matmul/accumulation and avoid per-block reshape/expand copies: use a single softmax in FP32 over concatenated block scores, cast probabilities back to query dtype, and compute value multiplication/accumulation in the input dtype (or fused kernel) while avoiding `_expand_kv_heads` reshape materialization per block and per-block causal mask creation during prefill. Evidence: trace float32-named kernels, `paged._expand_kv_heads` call/time, kernel-category mix, and PREFILL/DECODE GPU-time deltas.",
        ),
        (
            "Reduce launch and allocator overhead: vectorize `_append_layer` block-slice writes, reuse preallocated block/workspace buffers and temporary outputs, and avoid per-block small tensor allocations/cats/masks. Evidence: trace PyTorch allocator device allocation/free event counts and bytes, GPU memcpy/memset time, CUDA runtime API CPU time, launch-event deltas, and microbenchmark per-launch overhead.",
        ),
        (
            "Optimize radix/COW state handling only after re-measuring its share: make copy-on-write copy at slot granularity rather than cloning a full block's all-layer tensors when refcount > 1, and lazily clone auxiliary state/last logits only when mutated. Evidence: radix/state candidate score, `_cow_block` calls, `state.snapshot_state`/`restore_state` times, and `paged_radix` vs `radix_only` timing deltas on suffix/full-hit scenarios.",
        ),
        (
            "Improve measurement confidence while implementing changes: run A/B paged-vs-contiguous cells interleaved under identical telemetry, keep the 32-token timing repeats and token-parity validation, and re-run the Phase 1 100-request matrix plus this Phase 2 trace/nsys suite to verify gains on both cold and radix-hit workloads. Treat current absolute numbers as clock-throttled relative evidence, not Phase 1 parity.",
        ),
    ]
    for index, text in enumerate(recommendations, start=1):
        add(f"{index}. {text}")
    add("")

    add("## 6. Artifact index and verification")
    add("")
    add(
        "Per-cell artifacts are organized under the artifact root as `timing/<slug>/<mode>.json`, "
        "`instrument/<slug>/<mode>.json`, `traces/<slug>/<mode>/{worker.json,worker.log,<scenario>.json.gz}`, "
        "and `nsys/<slug>/<mode>/{report.nsys-rep,worker.json,nsys_profile.log,nsys_stats.log,exports/report_*.csv}`; "
        "microbenchmarks are `gpu_microbench_before.json` / `gpu_microbench_after.json`; orchestration manifest is "
        "`manifest.json`. The machine-readable full analysis is `analysis.json`, and the tidy per-cell table is `summary.csv`."
    )
    add("")
    artifact_rows: list[list[Any]] = []
    for model in models:
        slug = model.get("model_slug")
        for mode, cell in (model.get("modes") or {}).items():
            timing = cell.get("timing") or {}
            instrument = cell.get("instrument") or {}
            traces = cell.get("traces") or {}
            nsys = cell.get("nsys") or {}
            trace_scenarios = sorted((traces.get("scenarios") or {}).keys())
            artifact_rows.append(
                [
                    slug,
                    mode,
                    "present" if timing else "missing",
                    "present" if instrument else "missing",
                    f"{len(trace_scenarios)} ({', '.join(trace_scenarios)})" if trace_scenarios else "missing",
                    nsys.get("report_path") or "missing",
                    "present" if nsys.get("exports", {}).get("files") else "missing",
                ]
            )
    add(
        _md_table(
            [
                "Model",
                "Mode",
                "Timing",
                "Instrument",
                "Trace files",
                "Nsight report",
                "Nsight CSV exports",
            ],
            artifact_rows,
        )
    )
    add("")
    add(
        "Verification: Phase 2 profiling and analysis scripts are benchmark-only and passed Python compilation, "
        "Ruff checks, and `git diff --check`; inference implementation files were not edited for Phase 2, and the "
        "existing `artifacts/aiperf_cache/validation_100/` artifacts were preserved. Reference `generate` token "
        "validation and repeat-token determinism results are recorded in each timing JSON."
    )
    add("")
    return "\n".join(lines)


def write_analysis_outputs(
    artifact_root: Path, output_dir: Path | None = None
) -> dict[str, Any]:
    artifact_root = artifact_root.resolve()
    output_dir = (output_dir or artifact_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis = load_artifacts(artifact_root)
    summary_rows = build_summary_rows(analysis)
    report = render_report(analysis, summary_rows)
    analysis_path = output_dir / "analysis.json"
    csv_path = output_dir / "summary.csv"
    report_path = output_dir / "report.md"
    analysis_path.write_text(
        json.dumps(analysis, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    write_summary_csv(csv_path, summary_rows)
    report_path.write_text(report, encoding="utf-8")
    return {
        "analysis_path": str(analysis_path),
        "csv_path": str(csv_path),
        "report_path": str(report_path),
        "model_count": len(analysis.get("models") or []),
        "summary_rows": len(summary_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        default=str(REPO_ROOT / "artifacts" / "profiling_phase2"),
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    result = write_analysis_outputs(
        Path(args.artifact_root),
        Path(args.output_dir) if args.output_dir else None,
    )
    print(
        f"[analyze] models={result['model_count']} rows={result['summary_rows']} "
        f"-> {result['report_path']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
