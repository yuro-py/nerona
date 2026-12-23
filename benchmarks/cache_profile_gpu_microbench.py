#!/usr/bin/env python3
"""GPU memory-bandwidth, matmul, and kernel-launch microbenchmark for Phase 2.

Captures the GPU's current power/clock state with NVML so bandwidth and launch
measurements can be interpreted alongside the cache profiling runs.  This is
benchmark-only tooling and does not import or modify inference code.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cache_profile_common import GpuTelemetrySampler  # noqa: E402


def _event_bench(
    fn: Callable[[], Any],
    *,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    ordered = sorted(times_ms)
    return {
        "iters": iters,
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.fmean(times_ms),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "p90_ms": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
    }


def _bandwidth_bench(
    *,
    label: str,
    bytes_moved_per_iter: float,
    fn: Callable[[], Any],
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    timing = _event_bench(fn, warmup=warmup, iters=iters)
    median_s = timing["median_ms"] / 1000.0
    mean_s = timing["mean_ms"] / 1000.0
    timing.update(
        {
            "label": label,
            "bytes_per_iter": int(bytes_moved_per_iter),
            "median_gbps": bytes_moved_per_iter / median_s / 1e9 if median_s else None,
            "mean_gbps": bytes_moved_per_iter / mean_s / 1e9 if mean_s else None,
            "peak_observed_gbps": bytes_moved_per_iter / (timing["min_ms"] / 1000.0) / 1e9
            if timing["min_ms"]
            else None,
        }
    )
    return timing


def _matmul_bench(size: int) -> dict[str, Any]:
    a = torch.randn((size, size), device="cuda", dtype=torch.float16)
    b = torch.randn((size, size), device="cuda", dtype=torch.float16)
    timing = _event_bench(lambda: torch.matmul(a, b), warmup=4, iters=10)
    flops = 2.0 * size * size * size
    median_s = timing["median_ms"] / 1000.0
    timing.update(
        {
            "size": size,
            "dtype": "float16",
            "flops_per_iter": flops,
            "median_tflops": flops / median_s / 1e12 if median_s else None,
            "peak_observed_tflops": flops / (timing["min_ms"] / 1000.0) / 1e12
            if timing["min_ms"]
            else None,
        }
    )
    return timing


def _launch_overhead_bench(*, launches: int = 2000) -> dict[str, Any]:
    x = torch.zeros((1,), device="cuda", dtype=torch.float32)
    for _ in range(20):
        x.add_(1.0)
    torch.cuda.synchronize()

    cpu_start = time.perf_counter()
    for _ in range(launches):
        x.add_(1.0)
    cpu_launch_s = time.perf_counter() - cpu_start
    torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - cpu_start

    # Isolate the queued GPU stream time for the same launch batch.
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(launches):
        x.add_(1.0)
    end_event.record()
    torch.cuda.synchronize()
    stream_ms = float(start_event.elapsed_time(end_event))
    return {
        "launches": launches,
        "cpu_async_launch_us_per_call": cpu_launch_s / launches * 1e6,
        "cpu_async_launch_total_ms": cpu_launch_s * 1000.0,
        "wall_until_sync_ms": total_wall_s * 1000.0,
        "wall_until_sync_us_per_call": total_wall_s / launches * 1e6,
        "torch_loop_stream_ms": stream_ms,
        "stream_us_per_call": stream_ms / launches * 1000.0,
        "stream_plus_sync_wall_ms": total_wall_s * 1000.0,
    }


def run_microbenchmark(*, label: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for cache_profile_gpu_microbench")
    props = torch.cuda.get_device_properties(0)
    telemetry = GpuTelemetrySampler().start()
    benchmarks: dict[str, Any] = {}
    try:
        # Copy bandwidth: read source + write destination.
        for mib in (1, 16, 64, 256):
            numel = mib * 1024 * 1024 // 2
            src = torch.empty((numel,), device="cuda", dtype=torch.float16)
            dst = torch.empty_like(src)
            src.fill_(1.0)
            bench = _bandwidth_bench(
                label=f"copy_{mib}MiB_fp16",
                bytes_moved_per_iter=numel * 2 * 2,
                fn=lambda s=src, d=dst: d.copy_(s),
                warmup=3,
                iters=15 if mib <= 64 else 10,
            )
            benchmarks[f"copy_{mib}MiB_fp16"] = bench
            del src, dst
            torch.cuda.empty_cache()

        # Read/write bandwidth at 64 MiB.
        numel = 64 * 1024 * 1024 // 2
        src = torch.empty((numel,), device="cuda", dtype=torch.float16)
        src.fill_(1.0)
        benchmarks["read_sum_64MiB_fp16"] = _bandwidth_bench(
            label="read_sum_64MiB_fp16",
            bytes_moved_per_iter=numel * 2,
            fn=lambda: torch.sum(src),
            warmup=3,
            iters=15,
        )
        dst = torch.empty_like(src)
        benchmarks["write_fill_64MiB_fp16"] = _bandwidth_bench(
            label="write_fill_64MiB_fp16",
            bytes_moved_per_iter=numel * 2,
            fn=lambda: dst.fill_(2.0),
            warmup=3,
            iters=15,
        )
        del src, dst
        torch.cuda.empty_cache()

        for size in (512, 1024, 2048):
            benchmarks[f"matmul_{size}_fp16"] = _matmul_bench(size)
            torch.cuda.empty_cache()

        benchmarks["tiny_kernel_launch"] = _launch_overhead_bench()
    finally:
        telemetry_summary = telemetry.summary()

    return {
        "phase": "gpu_microbench",
        "label": label,
        "completed_at": time.time(),
        "platform": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "device": {
            "name": props.name,
            "capability": [int(props.major), int(props.minor)],
            "multi_processor_count": int(props.multi_processor_count),
            "total_memory_bytes": int(props.total_memory),
            "total_memory_mib": round(props.total_memory / (1024 * 1024), 2),
            "l2_cache_bytes": int(getattr(props, "l2_cache_size", 0)),
        },
        "telemetry": telemetry_summary,
        "benchmarks": benchmarks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="before")
    args = parser.parse_args(argv)
    payload = run_microbenchmark(label=args.label)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[gpu-microbench] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
