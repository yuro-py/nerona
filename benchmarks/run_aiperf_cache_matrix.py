#!/usr/bin/env python3
"""Run the AIPerf cache matrix for all models, workloads, and four cache modes.

For each (model, workload, mode) cell this script:

1. launches a fresh Nerona OpenAI-compatible server with the mode's cache flags,
2. runs AIPerf with identical prompts, output length, concurrency, warmup, and
   request count,
3. collects the AIPerf summary metrics and the server's ``/diagnostics`` cache,
   paged-block, and CUDA peak-memory telemetry,
4. writes per-cell artifacts plus aggregated JSON/CSV/Markdown summaries.

The four modes are the orthogonal combinations of PagedAttention and
RadixAttention: off/off, paged-only, radix-only, and paged+radix.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "benchmarks" / "configs" / "cache_modes.json"


def _slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower().replace(".", "-").replace("_", "-")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise TypeError("benchmark config must be a JSON object")
    return config


def _normalize_workloads(raw: Any) -> dict[str, dict[str, str]]:
    if not isinstance(raw, dict):
        raise TypeError("config workloads must be an object")
    normalized: dict[str, dict[str, str]] = {}
    for name, entry in raw.items():
        if isinstance(entry, str):
            entry = {"path": entry, "endpoint_type": "chat"}
        if not isinstance(entry, dict):
            raise TypeError(f"workload {name!r} must be a path string or object")
        path = entry.get("path")
        endpoint_type = entry.get("endpoint_type", "chat")
        if not isinstance(path, str) or not path:
            raise ValueError(f"workload {name!r} requires a non-empty path")
        if endpoint_type not in ("chat", "completions"):
            raise ValueError(
                f"workload {name!r} endpoint_type must be chat or completions"
            )
        normalized[name] = {"path": path, "endpoint_type": endpoint_type}
    return normalized


def _split_filter(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {part.strip() for part in value.split(",") if part.strip()}


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", preferred))
            return int(probe.getsockname()[1])
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8")
    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise TypeError(f"GET {url} did not return a JSON object")
    return parsed


def _wait_for_server(
    base_url: str,
    process: subprocess.Popen[bytes],
    timeout: float,
    log_path: Path,
) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = _tail(log_path)
            raise RuntimeError(
                f"server exited with code {process.returncode} before becoming "
                f"ready\n{tail}"
            )
        try:
            health = _http_get_json(f"{base_url}/health", timeout=2.0)
            if health.get("status") == "ok":
                return
        except (OSError, ValueError) as exc:  # server may still be starting
            last_error = exc
        time.sleep(0.25)
    tail = _tail(log_path)
    raise RuntimeError(
        f"server did not become ready at {base_url} within {timeout}s "
        f"({last_error})\n{tail}"
    )


def _tail(path: Path, max_lines: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def _terminate(process: subprocess.Popen[bytes], timeout: float = 15.0) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout)


def _metric_value(export: dict[str, Any], key: str, stat: str = "avg") -> float | None:
    value = export.get(key)
    if isinstance(value, dict):
        candidate = value.get(stat)
        if candidate is None:
            candidate = value.get("avg")
        if isinstance(candidate, (int, float)):
            return float(candidate)
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _bytes_to_mib(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return round(float(value) / (1024.0 * 1024.0), 2)
    return None


def _pct(numerator: Any, denominator: Any) -> float | None:
    if (
        isinstance(numerator, (int, float))
        and not isinstance(numerator, bool)
        and isinstance(denominator, (int, float))
        and not isinstance(denominator, bool)
        and denominator
    ):
        return round(100.0 * float(numerator) / float(denominator), 2)
    return None


def _gpu_telemetry_complete(gpu: dict[str, Any]) -> bool:
    required = (
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    for key in required:
        value = gpu.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
    return (
        float(gpu["peak_allocated_bytes"]) > 0
        and float(gpu["peak_reserved_bytes"]) > 0
    )


def _expected_cache_mode(mode: dict[str, Any]) -> str:
    paged = "paged" if mode["enable_paged_attention"] else "contiguous"
    radix = "radix" if mode["enable_radix_attention"] else "no-radix"
    return f"{paged}+{radix}"


def _diagnostics_config_matches(
    diagnostics: dict[str, Any] | None,
    *,
    expected_config: dict[str, Any],
    expected_mode: str,
    model_id: str | None = None,
    require_runtime: bool = False,
) -> bool:
    if not isinstance(diagnostics, dict):
        return False
    if diagnostics.get("cache_config") != expected_config:
        return False
    if diagnostics.get("cache_mode") != expected_mode:
        return False
    if require_runtime:
        runtime = diagnostics.get("runtime")
        if not isinstance(runtime, dict):
            return False
        if runtime.get("config") != expected_config:
            return False
        if runtime.get("mode") != expected_mode:
            return False
        if model_id is not None and diagnostics.get("loaded_model") != model_id:
            return False
    return True


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _extract_row(
    *,
    model_id: str,
    workload: str,
    endpoint_type: str,
    mode: dict[str, Any],
    cfg: dict[str, Any],
    benchmark: dict[str, Any],
    export: dict[str, Any],
    diagnostics_before: dict[str, Any] | None = None,
    diagnostics: dict[str, Any],
    warmup_export: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runtime = diagnostics.get("runtime") or {}
    generation = runtime.get("generation") or {}
    radix = runtime.get("radix") or {}
    paged = runtime.get("paged") or {}
    gpu = diagnostics.get("gpu_memory") or {}
    expected_config = {
        "enable_paged_attention": bool(mode["enable_paged_attention"]),
        "enable_radix_attention": bool(mode["enable_radix_attention"]),
        "block_size": cfg["block_size"],
        "radix_cache_capacity": cfg["radix_cache_capacity"],
        "radix_eviction_policy": cfg["radix_eviction_policy"],
    }
    expected_mode = _expected_cache_mode(mode)
    cache_cold_at_start = (
        isinstance(diagnostics_before, dict)
        and diagnostics_before.get("runtime") is None
        and diagnostics_before.get("loaded_model") is None
    )
    gpu_telemetry_available = _gpu_telemetry_complete(gpu)
    profiling_completed = _metric_value(export, "completed_request_count")
    warmup_completed = _metric_value(warmup_export or {}, "completed_request_count")
    warmup_error_rate = _metric_value(warmup_export or {}, "request_error_rate")
    prompt_tokens_total = generation.get("prompt_tokens")
    reused_prefix_tokens = generation.get("reused_prefix_tokens")
    radix_lookups = radix.get("lookups")
    paged_allocated = paged.get("allocated_blocks")
    paged_reused = paged.get("reused_blocks")
    paged_peak_active = paged.get("peak_active_blocks")
    paged_active = paged.get("active_blocks")
    paged_stats_available = bool(
        isinstance(paged, dict)
        and isinstance(paged_allocated, int)
        and isinstance(paged.get("peak_active_blocks"), int)
        and isinstance(paged_reused, int)
        and isinstance(paged.get("freed_blocks"), int)
    )
    radix_stats_available = bool(
        isinstance(radix, dict)
        and isinstance(radix_lookups, int)
        and isinstance(radix.get("cached_tokens"), int)
    )
    paged_allocation_calls = (
        int(paged_allocated) + int(paged_reused)
        if isinstance(paged_allocated, int)
        and not isinstance(paged_allocated, bool)
        and isinstance(paged_reused, int)
        and not isinstance(paged_reused, bool)
        else None
    )

    validation_errors: list[str] = []
    if not cache_cold_at_start:
        validation_errors.append("cache/server was not cold at cell start")
    if not _diagnostics_config_matches(
        diagnostics_before,
        expected_config=expected_config,
        expected_mode=expected_mode,
    ):
        validation_errors.append("pre-run diagnostics config/mode mismatch")
    if not _diagnostics_config_matches(
        diagnostics,
        expected_config=expected_config,
        expected_mode=expected_mode,
        model_id=model_id,
        require_runtime=True,
    ):
        validation_errors.append("post-run diagnostics config/mode/model mismatch")
    if str(benchmark.get("device", "")).startswith("cuda") and not gpu_telemetry_available:
        raise RuntimeError(
            "CUDA GPU telemetry missing or incomplete in /diagnostics.gpu_memory"
        )
    if profiling_completed != float(benchmark["request_count"]):
        validation_errors.append(
            f"profiling completed {profiling_completed} != requested {benchmark['request_count']}"
        )
    profiling_error_rate = _metric_value(export, "request_error_rate")
    if profiling_error_rate != 0.0:
        validation_errors.append(
            f"profiling request error rate {profiling_error_rate} != 0"
        )
    if benchmark["warmup_request_count"] > 0:
        if warmup_completed != float(benchmark["warmup_request_count"]):
            validation_errors.append(
                f"warmup completed {warmup_completed} != requested {benchmark['warmup_request_count']}"
            )
        if warmup_error_rate != 0.0:
            validation_errors.append(
                f"warmup request error rate {warmup_error_rate} != 0"
            )
    expected_sequences = int(benchmark["request_count"]) + int(
        benchmark["warmup_request_count"]
    )
    sequences = generation.get("sequences")
    if sequences != expected_sequences:
        validation_errors.append(
            f"server generation sequences {sequences} != expected {expected_sequences}"
        )
    if mode["enable_paged_attention"] and not paged_stats_available:
        validation_errors.append("paged statistics missing despite paged mode")
    if mode["enable_radix_attention"] and not radix_stats_available:
        validation_errors.append("radix statistics missing despite radix mode")

    row: dict[str, Any] = {
        "model_id": model_id,
        "model_slug": _slug(model_id),
        "workload": workload,
        "endpoint_type": endpoint_type,
        "mode": mode["name"],
        "enable_paged_attention": bool(mode["enable_paged_attention"]),
        "enable_radix_attention": bool(mode["enable_radix_attention"]),
        "block_size": cfg["block_size"],
        "radix_cache_capacity": cfg["radix_cache_capacity"],
        "concurrency": benchmark["concurrency"],
        "request_count": benchmark["request_count"],
        "warmup_request_count": benchmark["warmup_request_count"],
        "output_tokens": benchmark["output_tokens"],
        "min_new_tokens": benchmark["min_new_tokens"],
        "aiperf_version": export.get("aiperf_version"),
        "cache_state_scope": (
            "fresh server per cell; diagnostics counters cumulative over "
            "warmup+profiling; AIPerf latency/throughput metrics profiling-only"
        ),
        "cache_cold_at_start": cache_cold_at_start,
        "start_loaded_model": (
            diagnostics_before.get("loaded_model")
            if isinstance(diagnostics_before, dict)
            else None
        ),
        "start_cache_mode": (
            diagnostics_before.get("cache_mode")
            if isinstance(diagnostics_before, dict)
            else None
        ),
        "ttft_avg_ms": _metric_value(export, "time_to_first_token", "avg"),
        "ttft_p50_ms": _metric_value(export, "time_to_first_token", "p50"),
        "ttft_p90_ms": _metric_value(export, "time_to_first_token", "p90"),
        "ttft_p95_ms": _metric_value(export, "time_to_first_token", "p95"),
        "ttft_p99_ms": _metric_value(export, "time_to_first_token", "p99"),
        "ttft_std_ms": _metric_value(export, "time_to_first_token", "std"),
        "ttft_min_ms": _metric_value(export, "time_to_first_token", "min"),
        "ttft_max_ms": _metric_value(export, "time_to_first_token", "max"),
        "itl_avg_ms": _metric_value(export, "inter_token_latency", "avg"),
        "itl_p50_ms": _metric_value(export, "inter_token_latency", "p50"),
        "itl_p90_ms": _metric_value(export, "inter_token_latency", "p90"),
        "itl_p95_ms": _metric_value(export, "inter_token_latency", "p95"),
        "itl_p99_ms": _metric_value(export, "inter_token_latency", "p99"),
        "itl_std_ms": _metric_value(export, "inter_token_latency", "std"),
        "itl_min_ms": _metric_value(export, "inter_token_latency", "min"),
        "itl_max_ms": _metric_value(export, "inter_token_latency", "max"),
        "request_latency_avg_ms": _metric_value(export, "request_latency", "avg"),
        "request_latency_p50_ms": _metric_value(export, "request_latency", "p50"),
        "request_latency_p90_ms": _metric_value(export, "request_latency", "p90"),
        "request_latency_p95_ms": _metric_value(export, "request_latency", "p95"),
        "request_latency_p99_ms": _metric_value(export, "request_latency", "p99"),
        "request_latency_std_ms": _metric_value(export, "request_latency", "std"),
        "request_latency_min_ms": _metric_value(export, "request_latency", "min"),
        "request_latency_max_ms": _metric_value(export, "request_latency", "max"),
        "output_token_throughput_tps": _metric_value(
            export, "output_token_throughput", "avg"
        ),
        "request_throughput_rps": _metric_value(
            export, "request_throughput", "avg"
        ),
        "request_error_rate": profiling_error_rate,
        "completed_request_count": profiling_completed,
        "request_count_observed": _metric_value(export, "request_count"),
        "warmup_completed_request_count": warmup_completed,
        "warmup_request_error_rate": warmup_error_rate,
        "warmup_request_count_observed": _metric_value(
            warmup_export or {}, "request_count"
        ),
        "prompt_tokens": _metric_value(export, "usage_prompt_tokens", "avg"),
        "completion_tokens": _metric_value(export, "usage_completion_tokens", "avg"),
        "ttft_vs_baseline_pct": None,
        "latency_vs_baseline_pct": None,
        "throughput_vs_baseline_pct": None,
        "cache_generation_sequences": sequences,
        "cache_generation_prompt_tokens": prompt_tokens_total,
        "cache_generation_radix_hits": generation.get("radix_hits"),
        "cache_generation_radix_full_hits": generation.get("radix_full_hits"),
        "cache_generation_radix_suffix_hits": generation.get("radix_suffix_hits"),
        "cache_generation_radix_misses": generation.get("radix_misses"),
        "cache_generation_reused_prefix_tokens": reused_prefix_tokens,
        "radix_prefix_token_reuse_pct": _pct(
            reused_prefix_tokens, prompt_tokens_total
        ),
        "cache_generation_prefill_tokens_computed": generation.get(
            "prefill_tokens_computed"
        ),
        "cache_generation_prefill_calls": generation.get("prefill_calls"),
        "cache_generation_decode_steps": generation.get("decode_steps"),
        "radix_cached_tokens": radix.get("cached_tokens"),
        "radix_cached_entries": radix.get("cached_entries"),
        "radix_cache_fill_pct": _pct(
            radix.get("cached_tokens"), cfg["radix_cache_capacity"]
        ),
        "radix_lookups": radix_lookups,
        "radix_hits": radix.get("hits"),
        "radix_misses": radix.get("misses"),
        "radix_hit_rate_pct": _pct(radix.get("hits"), radix_lookups),
        "radix_inserts": radix.get("inserts"),
        "radix_inserts_rejected": radix.get("inserts_rejected"),
        "radix_evictions": radix.get("evictions"),
        "radix_evicted_tokens": radix.get("evicted_tokens"),
        "radix_tokens_reused": radix.get("tokens_reused"),
        "radix_active_leases": radix.get("active_leases"),
        "paged_block_size": paged.get("block_size"),
        "paged_max_blocks": paged.get("max_blocks"),
        "paged_allocated_blocks": paged_allocated,
        "paged_active_blocks": paged_active,
        "paged_free_blocks": paged.get("free_blocks"),
        "paged_peak_active_blocks": paged_peak_active,
        "paged_reused_blocks": paged_reused,
        "paged_freed_blocks": paged.get("freed_blocks"),
        "paged_cow_copies": paged.get("cow_copies"),
        "paged_retains": paged.get("retains"),
        "paged_append_writes": paged.get("append_writes"),
        "paged_tokens_written": paged.get("tokens_written"),
        "paged_peak_utilization_pct": _pct(paged_peak_active, paged_allocated),
        "paged_final_utilization_pct": _pct(paged_active, paged_allocated),
        "paged_reuse_rate_pct": _pct(paged_reused, paged_allocation_calls),
        "gpu_telemetry_available": gpu_telemetry_available,
        "gpu_telemetry_source": "server /diagnostics gpu_memory (torch.cuda)",
        "gpu_allocated_mib": _bytes_to_mib(gpu.get("allocated_bytes")),
        "gpu_reserved_mib": _bytes_to_mib(gpu.get("reserved_bytes")),
        "gpu_peak_allocated_mib": _bytes_to_mib(gpu.get("peak_allocated_bytes")),
        "gpu_peak_reserved_mib": _bytes_to_mib(gpu.get("peak_reserved_bytes")),
        "validation_ok": not validation_errors,
        "validation_errors": "; ".join(validation_errors),
    }
    return row


def _attach_baseline_deltas(rows: list[dict[str, Any]]) -> None:
    baselines = {
        (row["model_id"], row["workload"]): row
        for row in rows
        if row["mode"] == "off_off"
    }
    for row in rows:
        baseline = baselines.get((row["model_id"], row["workload"]))
        if baseline is None:
            continue
        for field, baseline_field in (
            ("ttft_vs_baseline_pct", "ttft_avg_ms"),
            ("latency_vs_baseline_pct", "request_latency_avg_ms"),
            ("throughput_vs_baseline_pct", "output_token_throughput_tps"),
        ):
            current = row.get(baseline_field)
            base = baseline.get(baseline_field)
            if isinstance(current, (int, float)) and isinstance(base, (int, float)) and base != 0:
                row[field] = round((current - base) / base * 100.0, 2)


def _write_summaries(artifact_root: Path, rows: list[dict[str, Any]]) -> None:
    rows.sort(key=lambda row: (row["model_id"], row["workload"], row["mode"]))
    (artifact_root / "summary.json").write_text(
        json.dumps(
            {
                "schema": "nerona.aiperf.cache_matrix.v1",
                "generated_at_unix": time.time(),
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fieldnames = list(rows[0].keys()) if rows else []
    with (artifact_root / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [
        "# Nerona AIPerf cache matrix",
        "",
        "Metrics collected from AIPerf `profile_export_aiperf.json` plus server",
        "`/diagnostics` after each benchmark cell. GPU memory values are MiB and",
        "come from `/diagnostics.gpu_memory` (torch.cuda). Deltas are relative to",
        "the `off_off` baseline for the same model/workload. Diagnostics/cache",
        "counters include warmup requests; AIPerf latency/throughput metrics are",
        "profiling-only. Latency columns show avg/p50/p95.",
        "",
        "| Model | Workload | Mode | TTFT avg/p50/p95 ms | TTFT Δ% | ITL avg/p50/p95 ms | Out tok/s | Latency avg/p50/p95 ms | Lat Δ% | Err % | Radix hit % (lookups) | Reused tok | Paged peak/alloc/reused/freed/free/COW | Peak util % | Peak GPU alloc/res MiB | Valid |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|---|",
    ]
    for row in rows:
        paged_text = "-"
        if row["enable_paged_attention"]:
            paged_text = (
                f"{row['paged_peak_active_blocks']}/"
                f"{row['paged_allocated_blocks']}/"
                f"{row['paged_reused_blocks']}/"
                f"{row['paged_freed_blocks']}/"
                f"{row['paged_free_blocks']}/"
                f"{row['paged_cow_copies']}"
            )
        radix_hit = "-"
        if row["enable_radix_attention"]:
            radix_hit = (
                f"{_fmt(row.get('radix_hit_rate_pct'), 1)} "
                f"({_fmt(row.get('radix_lookups'), 0)})"
            )
        reused = (
            row["cache_generation_reused_prefix_tokens"]
            if row["enable_radix_attention"]
            and row["cache_generation_reused_prefix_tokens"] is not None
            else "-"
        )
        valid = "yes" if row.get("validation_ok") else "no"
        lines.append(
            f"| {row['model_slug']} | {row['workload']} | {row['mode']} | "
            f"{_fmt(row.get('ttft_avg_ms'), 2)}/"
            f"{_fmt(row.get('ttft_p50_ms'), 2)}/"
            f"{_fmt(row.get('ttft_p95_ms'), 2)} | "
            f"{_fmt(row['ttft_vs_baseline_pct'], 2)} | "
            f"{_fmt(row.get('itl_avg_ms'), 2)}/"
            f"{_fmt(row.get('itl_p50_ms'), 2)}/"
            f"{_fmt(row.get('itl_p95_ms'), 2)} | "
            f"{_fmt(row['output_token_throughput_tps'], 2)} | "
            f"{_fmt(row.get('request_latency_avg_ms'), 2)}/"
            f"{_fmt(row.get('request_latency_p50_ms'), 2)}/"
            f"{_fmt(row.get('request_latency_p95_ms'), 2)} | "
            f"{_fmt(row['latency_vs_baseline_pct'], 2)} | "
            f"{_fmt(row.get('request_error_rate'), 2)} | "
            f"{radix_hit} | {reused} | {paged_text} | "
            f"{_fmt(row.get('paged_peak_utilization_pct'), 1)} | "
            f"{_fmt(row['gpu_peak_allocated_mib'], 1)}/"
            f"{_fmt(row['gpu_peak_reserved_mib'], 1)} | {valid} |"
        )
    lines.append("")
    (artifact_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: Any, digits: int) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "-"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--models",
        help="comma-separated model IDs or slugs (default: all configured models)",
    )
    parser.add_argument(
        "--workloads",
        help="comma-separated workload names (default: all configured workloads)",
    )
    parser.add_argument(
        "--modes",
        help="comma-separated mode names (default: all four cache modes)",
    )
    parser.add_argument("--artifact-root", type=Path, default=REPO_ROOT / "artifacts" / "aiperf_cache")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--aiperf", default=None)
    parser.add_argument("--request-count", type=int)
    parser.add_argument("--warmup-request-count", type=int)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--base-port", type=int)
    parser.add_argument("--resume", action="store_true", help="skip cells already present in summary rows")
    return parser


def _aiperf_executable(explicit: str | None, python_executable: str) -> str:
    if explicit:
        return explicit
    candidate = Path(python_executable).resolve().parent / "aiperf"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("aiperf")
    if found:
        return found
    raise FileNotFoundError("aiperf executable not found; pass --aiperf")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = _load_config(args.config)
    models: dict[str, str] = dict(config["models"])
    workloads = _normalize_workloads(config["workloads"])
    modes: list[dict[str, Any]] = list(config["modes"])
    cache_cfg: dict[str, Any] = dict(config["cache"])
    benchmark: dict[str, Any] = dict(config["benchmark"])
    for key in (
        "request_count",
        "warmup_request_count",
        "concurrency",
        "base_port",
    ):
        override = getattr(args, key)
        if override is not None:
            benchmark[key] = override
    benchmark["min_new_tokens"] = min(
        int(benchmark.get("min_new_tokens", benchmark["output_tokens"])),
        int(benchmark["output_tokens"]),
    )

    selected_models = _split_filter(args.models)
    if selected_models:
        models = {
            model_id: slug
            for model_id, slug in models.items()
            if model_id in selected_models or slug in selected_models
        }
    selected_workloads = _split_filter(args.workloads)
    if selected_workloads:
        workloads = {
            name: path for name, path in workloads.items() if name in selected_workloads
        }
    selected_modes = _split_filter(args.modes)
    if selected_modes:
        modes = [mode for mode in modes if mode["name"] in selected_modes]
    if not models or not workloads or not modes:
        raise SystemExit("no models/workloads/modes selected by filters")

    artifact_root = args.artifact_root.resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    rows_path = artifact_root / "summary_rows.json"
    rows: list[dict[str, Any]] = []
    if args.resume and rows_path.is_file():
        try:
            loaded = json.loads(rows_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rows = loaded
        except (OSError, ValueError):
            rows = []
    existing_keys = {
        (row["model_id"], row["workload"], row["mode"])
        for row in rows
        if isinstance(row, dict) and {"model_id", "workload", "mode"} <= set(row)
    }
    aiperf = _aiperf_executable(args.aiperf, args.python)
    port = int(benchmark["base_port"])
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

    for model_id, model_slug in models.items():
        for workload_name, workload_cfg in workloads.items():
            workload_file = (REPO_ROOT / workload_cfg["path"]).resolve()
            endpoint_type = workload_cfg["endpoint_type"]
            for mode in modes:
                key = (model_id, workload_name, mode["name"])
                if args.resume and key in existing_keys:
                    print(f"[skip] {model_id} {workload_name} {mode['name']}")
                    continue
                cell_dir = artifact_root / model_slug / workload_name / mode["name"]
                if cell_dir.exists():
                    shutil.rmtree(cell_dir)
                cell_dir.mkdir(parents=True, exist_ok=True)
                server_log = cell_dir / "server.log"
                aiperf_log = cell_dir / "aiperf.log"
                cell_port = _free_port(port)
                port = cell_port + 1

                server_cmd = [
                    args.python,
                    "-m",
                    "server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(cell_port),
                    "--model",
                    model_id,
                    "--device",
                    str(benchmark["device"]),
                    "--dtype",
                    str(benchmark["dtype"]),
                    "--gpu-memory-utilization",
                    str(benchmark["gpu_memory_utilization"]),
                    "--min-new-tokens",
                    str(benchmark["min_new_tokens"]),
                    "--block-size",
                    str(cache_cfg["block_size"]),
                    "--radix-cache-capacity",
                    str(cache_cfg["radix_cache_capacity"]),
                    "--log-level",
                    "warning",
                ]
                if mode["enable_paged_attention"]:
                    server_cmd.append("--enable-paged-attention")
                if mode["enable_radix_attention"]:
                    server_cmd.append("--enable-radix-attention")

                base_url = f"http://127.0.0.1:{cell_port}"
                print(
                    f"[run] model={model_id} workload={workload_name} "
                    f"mode={mode['name']} port={cell_port}",
                    flush=True,
                )
                started = time.monotonic()
                with server_log.open("wb") as log_handle:
                    server = subprocess.Popen(
                        server_cmd,
                        cwd=str(REPO_ROOT),
                        env=env,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                    )
                try:
                    _wait_for_server(
                        base_url,
                        server,
                        float(benchmark["server_start_timeout_seconds"]),
                        server_log,
                    )
                    diagnostics_before = _http_get_json(
                        f"{base_url}/diagnostics", timeout=10.0
                    )
                    aiperf_cmd = [
                        aiperf,
                        "profile",
                        "--model",
                        model_id,
                        "--url",
                        base_url,
                        "--endpoint-type",
                        endpoint_type,
                        "--streaming",
                        "--use-server-token-count",
                        "--concurrency",
                        str(benchmark["concurrency"]),
                        "--request-count",
                        str(benchmark["request_count"]),
                        "--warmup-request-count",
                        str(benchmark["warmup_request_count"]),
                        "--input-file",
                        str(workload_file),
                        "--custom-dataset-type",
                        "single_turn",
                        "--dataset-sampling-strategy",
                        "sequential",
                        "--tokenizer",
                        "builtin",
                        "--ui",
                        "none",
                        "--no-auto-plot",
                        "--output-artifact-dir",
                        str(cell_dir / "aiperf"),
                    ]
                    completed = subprocess.run(
                        aiperf_cmd,
                        cwd=str(REPO_ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    aiperf_log.write_text(completed.stdout or "", encoding="utf-8")
                    if completed.returncode != 0:
                        raise RuntimeError(
                            f"aiperf failed with code {completed.returncode}\n"
                            f"{_tail(aiperf_log)}"
                        )
                    export_path = (
                        cell_dir
                        / "aiperf"
                        / "profile_export_aiperf.json"
                    )
                    if not export_path.is_file():
                        raise RuntimeError(
                            f"aiperf did not produce {export_path}\n{_tail(aiperf_log)}"
                        )
                    export = json.loads(export_path.read_text(encoding="utf-8"))
                    diagnostics = _http_get_json(
                        f"{base_url}/diagnostics", timeout=10.0
                    )
                    warmup_export = _load_optional_json(
                        cell_dir
                        / "aiperf"
                        / "phases"
                        / "warmup"
                        / "profile_export_aiperf.json"
                    )
                    (cell_dir / "diagnostics_before.json").write_text(
                        json.dumps(diagnostics_before, indent=2), encoding="utf-8"
                    )
                    (cell_dir / "diagnostics.json").write_text(
                        json.dumps(diagnostics, indent=2), encoding="utf-8"
                    )
                    row = _extract_row(
                        model_id=model_id,
                        workload=workload_name,
                        endpoint_type=endpoint_type,
                        mode=mode,
                        cfg=cache_cfg,
                        benchmark=benchmark,
                        export=export,
                        diagnostics_before=diagnostics_before,
                        diagnostics=diagnostics,
                        warmup_export=warmup_export,
                    )
                    row["duration_seconds"] = round(time.monotonic() - started, 2)
                    try:
                        row["artifact_dir"] = str(cell_dir.relative_to(REPO_ROOT))
                    except ValueError:
                        row["artifact_dir"] = str(cell_dir)
                    rows = [
                        existing
                        for existing in rows
                        if not (
                            isinstance(existing, dict)
                            and (
                                existing.get("model_id"),
                                existing.get("workload"),
                                existing.get("mode"),
                            )
                            == key
                        )
                    ]
                    rows.append(row)
                    _attach_baseline_deltas(rows)
                    rows_path.write_text(
                        json.dumps(rows, indent=2), encoding="utf-8"
                    )
                    _write_summaries(artifact_root, rows)
                    print(
                        f"[done] ttft={_fmt(row['ttft_avg_ms'], 2)}ms "
                        f"ttft_p95={_fmt(row.get('ttft_p95_ms'), 2)}ms "
                        f"lat={_fmt(row['request_latency_avg_ms'], 2)}ms "
                        f"lat_p95={_fmt(row.get('request_latency_p95_ms'), 2)}ms "
                        f"tput={_fmt(row['output_token_throughput_tps'], 2)} "
                        f"reused={row['cache_generation_reused_prefix_tokens']}"
                        f" errors={row['request_error_rate']}"
                        f" valid={row.get('validation_ok')}",
                        flush=True,
                    )
                    if not row.get("validation_ok"):
                        print(
                            f"[warn] {row.get('validation_errors')}", flush=True
                        )
                finally:
                    _terminate(server)
    _write_summaries(artifact_root, rows)
    invalid = [row for row in rows if row.get("validation_ok") is False]
    if invalid:
        print(
            f"[warn] {len(invalid)} cell(s) failed validation; see summary.json",
            flush=True,
        )
        return 1
    print(f"wrote {artifact_root / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
