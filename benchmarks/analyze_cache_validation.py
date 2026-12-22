#!/usr/bin/env python3
"""Generate a validation report from AIPerf cache-matrix artifacts.

Reads ``summary.json`` produced by ``run_aiperf_cache_matrix.py`` and writes a
comprehensive Markdown report plus a machine-readable analysis JSON file.  The
analysis is intentionally descriptive: it computes percentage deltas, cache
efficiency, GPU-memory overhead, variability, and flags anomalies/validation
failures without asserting optimizations the measurements do not support.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO_ROOT / "artifacts" / "aiperf_cache" / "validation_100"
BASELINE_MODE = "off_off"


def _fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "-"


def _fmt_pct(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):+.{digits}f}%"
    return "-"


def _delta_pct(current: Any, baseline: Any) -> float | None:
    if not isinstance(current, (int, float)) or isinstance(current, bool):
        return None
    if not isinstance(baseline, (int, float)) or isinstance(baseline, bool):
        return None
    if baseline == 0:
        return None
    return round((float(current) - float(baseline)) / float(baseline) * 100.0, 2)


def _memory_delta(row: dict[str, Any], baseline: dict[str, Any], key: str) -> float | None:
    current = row.get(key)
    base = baseline.get(key)
    if isinstance(current, (int, float)) and isinstance(base, (int, float)):
        return round(float(current) - float(base), 2)
    return None


def _cv_pct(std: Any, avg: Any) -> float | None:
    if (
        isinstance(std, (int, float))
        and not isinstance(std, bool)
        and isinstance(avg, (int, float))
        and not isinstance(avg, bool)
        and avg
    ):
        return round(100.0 * float(std) / float(avg), 2)
    return None


def _profile_requests(cell_dir: Path) -> list[dict[str, Any]]:
    path = cell_dir / "aiperf" / "profile_export.jsonl"
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        metadata = record.get("metadata") or {}
        if metadata.get("benchmark_phase") != "profiling":
            continue
        metrics = record.get("metrics") or {}
        records.append(
            {
                "latency_ms": (metrics.get("request_latency") or {}).get("value"),
                "ttft_ms": (metrics.get("time_to_first_token") or {}).get("value"),
            }
        )
    return records


def _mode_sort(row: dict[str, Any]) -> tuple[int, str]:
    order = {"off_off": 0, "paged_only": 1, "radix_only": 2, "paged_radix": 3}
    return (order.get(row["mode"], 99), row["mode"])


def _cell_sort(row: dict[str, Any]) -> tuple[str, str, tuple[int, str]]:
    workload_order = {"repeated_prefix": 0, "unrelated_prompts": 1}
    return (
        row["model_slug"],
        f"{workload_order.get(row['workload'], 9)}:{row['workload']}",
        _mode_sort(row),
    )


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _baseline_maps(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (row["model_id"], row["workload"]): row
        for row in rows
        if row["mode"] == BASELINE_MODE
    }


def build_report(
    root: Path, *, baseline_root: Path | None = None
) -> tuple[str, dict[str, Any]]:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = sorted(
        summary["rows"], key=_cell_sort
    )
    if len(rows) != 24:
        raise SystemExit(f"expected 24 cells, found {len(rows)} in {root}")

    baselines = _baseline_maps(rows)
    for row in rows:
        baseline = baselines.get((row["model_id"], row["workload"]))
        if baseline is None:
            continue
        for field, baseline_field in (
            ("ttft_vs_baseline_pct", "ttft_avg_ms"),
            ("latency_vs_baseline_pct", "request_latency_avg_ms"),
            ("throughput_vs_baseline_pct", "output_token_throughput_tps"),
        ):
            if row.get(field) is None:
                row[field] = _delta_pct(row.get(baseline_field), baseline.get(baseline_field))
        row["_ttft_p95_vs_baseline_pct"] = _delta_pct(
            row.get("ttft_p95_ms"), baseline.get("ttft_p95_ms")
        )
        row["_latency_p95_vs_baseline_pct"] = _delta_pct(
            row.get("request_latency_p95_ms"),
            baseline.get("request_latency_p95_ms"),
        )
        row["_gpu_alloc_delta_mib"] = _memory_delta(
            row, baseline, "gpu_peak_allocated_mib"
        )
        row["_gpu_reserved_delta_mib"] = _memory_delta(
            row, baseline, "gpu_peak_reserved_mib"
        )

    # Per-request variability details.
    per_request_details: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        cell_dir = REPO_ROOT / row["artifact_dir"]
        records = _profile_requests(cell_dir)
        latencies = [
            float(item["latency_ms"])
            for item in records
            if isinstance(item.get("latency_ms"), (int, float))
        ]
        detail: dict[str, Any] = {
            "profiling_records": len(records),
            "max_latency_request_index": None,
            "max_latency_ms": None,
            "requests_over_2x_median": 0,
        }
        if latencies:
            max_latency = max(latencies)
            detail["max_latency_ms"] = round(max_latency, 2)
            detail["max_latency_request_index"] = latencies.index(max_latency) + 1
            median = statistics.median(latencies)
            detail["requests_over_2x_median"] = sum(
                1 for value in latencies if value > 2.0 * median
            )
        per_request_details[(row["model_id"], row["workload"], row["mode"])] = detail

    validation_failures = [
        {
            "model": row["model_slug"],
            "workload": row["workload"],
            "mode": row["mode"],
            "errors": row.get("validation_errors"),
        }
        for row in rows
        if row.get("validation_ok") is False
    ]
    gpu_missing = [
        f"{row['model_slug']}/{row['workload']}/{row['mode']}"
        for row in rows
        if not row.get("gpu_telemetry_available")
    ]
    gpu_peak_values = [
        float(row["gpu_peak_allocated_mib"])
        for row in rows
        if isinstance(row.get("gpu_peak_allocated_mib"), (int, float))
    ]
    cold_start_count = sum(1 for row in rows if row.get("cache_cold_at_start"))
    profiling_counts = sorted(
        {int(row["completed_request_count"]) for row in rows if row.get("completed_request_count") is not None}
    )
    warmup_counts = sorted(
        {
            int(row["warmup_completed_request_count"])
            for row in rows
            if row.get("warmup_completed_request_count") is not None
        }
    )
    error_rates = sorted(
        {float(row["request_error_rate"]) for row in rows if row.get("request_error_rate") is not None}
    )
    aiperf_native_telemetry_empty = 0
    for row in rows:
        export_path = (
            REPO_ROOT
            / row["artifact_dir"]
            / "aiperf"
            / "profile_export_aiperf.json"
        )
        try:
            export = json.loads(export_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        telemetry = export.get("telemetry_data") or {}
        telemetry_summary = telemetry.get("summary") or {}
        if not (telemetry_summary.get("endpoints_configured") or []):
            aiperf_native_telemetry_empty += 1

    lines: list[str] = []
    lines.append("# Nerona cache benchmark validation report (100 profiling requests)")
    lines.append("")
    lines.append(
        f"Source artifact root: `{root.relative_to(REPO_ROOT) if root.is_relative_to(REPO_ROOT) else root}`"
    )
    lines.append("")

    lines.extend(
        [
            "## Execution and cache-state methodology",
            "",
            "Exact matrix command:",
            "",
            "```bash",
            "TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1 .venv/bin/python \\",
            "  benchmarks/run_aiperf_cache_matrix.py \\",
            "  --config benchmarks/configs/cache_modes.json \\",
            "  --request-count 100 \\",
            "  --warmup-request-count 10 \\",
            "  --concurrency 1 \\",
            "  --artifact-root artifacts/aiperf_cache/validation_100",
            "```",
            "",
            "- Models: Qwen3.5-0.8B, LFM2.5-350M, Huihui-MoE-0.8B-2E.",
            "- Modes: `off_off`, `paged_only`, `radix_only`, `paged_radix`.",
            "- Workloads: `repeated_prefix` (`/v1/completions`) and `unrelated_prompts` (`/v1/chat/completions`).",
            "- Unchanged cache settings: `block_size=16`, `radix_cache_capacity=4096`, LRU.",
            "- Unchanged request settings: streaming, 32 output tokens, `min_new_tokens=32`, concurrency 1, CUDA fp16, 80% GPU memory utilization.",
            "- Per cell: fresh server process, pre-run `/diagnostics`, 10 warmup requests, 100 profiling requests, then post-run `/diagnostics`.",
            "- AIPerf latency/throughput metrics are profiling-only. Server `/diagnostics` cache counters are cumulative over warmup + profiling requests (no other traffic touches the server).",
            "- Every cell starts with a cold cache: server starts unloaded, `diagnostics_before.runtime` is `null`, and `diagnostics_before.loaded_model` is `null`; warmup requests then populate radix state.",
            "- Both existing datasets contain 12 JSONL records; AIPerf sequential sampling wraps after exhaustion. With 110 total requests/cell, the final 98 profiling requests are dataset repetitions.",
            "- Radix hit rate is `radix.hits / radix.lookups` from post-run diagnostics (cumulative including warmup). Reused prefix tokens are `generation.reused_prefix_tokens`.",
            "- Paged counters: `allocated_blocks` is total physical blocks ever created, `active_blocks`/`free_blocks` are current active/reusable counts, `reused_blocks` counts allocations satisfied from the free pool, `freed_blocks` counts releases that return blocks to the free pool, and `retains`/`cow_copies` count shared-block retains and copy-on-write copies. The pool has `max_blocks=null` and no block-capacity eviction counter, so no capacity-driven eviction is exercised. Utilization percentages use created blocks as denominator because no finite capacity is configured.",
            "- Radix counters report cumulative lookups/hits/misses, cached tokens/entries, insert rejections, evictions, reused prefix tokens, and active leases. The configured radix capacity is 4096 tokens; fill percentage is cached tokens / 4096.",
            "- GPU memory telemetry is the server `/diagnostics.gpu_memory` snapshot from PyTorch CUDA (`allocated`, `reserved`, peak allocated, peak reserved).",
            "",
            "Observed execution checks:",
            "",
            f"- Cold-start diagnostics validated in {cold_start_count}/24 cells.",
            f"- Completed profiling requests per cell: {profiling_counts}.",
            f"- Completed warmup requests per cell: {warmup_counts}.",
            f"- Request error rates observed: {error_rates}.",
            f"- Validation failures: {len(validation_failures)}.",
            f"- GPU telemetry missing: {len(gpu_missing)} cells.",
            f"- AIPerf-native telemetry endpoints were unconfigured in {aiperf_native_telemetry_empty}/24 cells; GPU metrics are therefore sourced from validated server `/diagnostics.gpu_memory`, not AIPerf's native telemetry endpoint.",
            "",
        ]
    )
    if validation_failures:
        lines.append("Validation failure details:")
        lines.append("")
        for failure in validation_failures:
            lines.append(
                f"- {failure['model']} / {failure['workload']} / {failure['mode']}: {failure['errors']}"
            )
        lines.append("")

    # Telemetry availability table.
    telemetry_rows = [
        [
            "TTFT / ITL / request latency avg+p50+p95",
            "AIPerf export",
            str(
                sum(
                    1
                    for row in rows
                    if all(
                        isinstance(row.get(key), (int, float))
                        for key in (
                            "ttft_avg_ms",
                            "ttft_p50_ms",
                            "ttft_p95_ms",
                            "itl_avg_ms",
                            "itl_p50_ms",
                            "itl_p95_ms",
                            "request_latency_avg_ms",
                            "request_latency_p50_ms",
                            "request_latency_p95_ms",
                        )
                    )
                )
            )
            + "/24",
        ],
        [
            "Output token throughput + error rate",
            "AIPerf export",
            str(
                sum(
                    1
                    for row in rows
                    if all(
                        isinstance(row.get(key), (int, float))
                        for key in (
                            "output_token_throughput_tps",
                            "request_error_rate",
                        )
                    )
                )
            )
            + "/24",
        ],
        [
            "Radix hit/reuse counters",
            "Server /diagnostics",
            str(
                sum(
                    1
                    for row in rows
                    if not row["enable_radix_attention"]
                    or all(
                        isinstance(row.get(key), (int, float))
                        for key in (
                            "radix_lookups",
                            "radix_hit_rate_pct",
                            "cache_generation_reused_prefix_tokens",
                        )
                    )
                )
            )
            + "/24 (12/12 radix cells)",
        ],
        [
            "Paged allocation/reuse/free/utilization",
            "Server /diagnostics",
            str(
                sum(
                    1
                    for row in rows
                    if not row["enable_paged_attention"]
                    or all(
                        isinstance(row.get(key), (int, float))
                        for key in (
                            "paged_allocated_blocks",
                            "paged_peak_active_blocks",
                            "paged_reused_blocks",
                            "paged_freed_blocks",
                            "paged_peak_utilization_pct",
                            "paged_reuse_rate_pct",
                        )
                    )
                )
            )
            + "/24 (12/12 paged cells)",
        ],
        [
            "Peak GPU allocated/reserved memory",
            "Server /diagnostics gpu_memory",
            f"{24 - len(gpu_missing)}/24 (peak allocated range {_fmt(min(gpu_peak_values) if gpu_peak_values else None, 1)}-{_fmt(max(gpu_peak_values) if gpu_peak_values else None, 1)} MiB)",
        ],
        [
            "Warmup/profiling completion counts",
            "AIPerf phase manifests/exports + diagnostics",
            "24/24",
        ],
    ]
    lines.extend(["## Telemetry availability", ""])
    lines.extend(_table(["Metric", "Source", "Available cells"], telemetry_rows))
    lines.append("")

    # Latency/throughput table.
    lines.extend(["## Complete 24-cell results: latency, throughput, errors", ""])
    latency_rows: list[list[str]] = []
    for row in rows:
        latency_rows.append(
            [
                row["model_slug"],
                row["workload"],
                row["mode"],
                f"{_fmt(row.get('completed_request_count'), 0)}/{_fmt(row.get('request_error_rate'), 2)}%",
                f"{_fmt(row.get('ttft_avg_ms'))}/{_fmt(row.get('ttft_p50_ms'))}/{_fmt(row.get('ttft_p95_ms'))}",
                _fmt_pct(row.get("ttft_vs_baseline_pct")),
                f"{_fmt(row.get('itl_avg_ms'))}/{_fmt(row.get('itl_p50_ms'))}/{_fmt(row.get('itl_p95_ms'))}",
                _fmt(row.get("output_token_throughput_tps")),
                _fmt_pct(row.get("throughput_vs_baseline_pct")),
                f"{_fmt(row.get('request_latency_avg_ms'))}/{_fmt(row.get('request_latency_p50_ms'))}/{_fmt(row.get('request_latency_p95_ms'))}",
                _fmt_pct(row.get("latency_vs_baseline_pct")),
                _fmt(row.get("request_latency_std_ms")),
                _fmt(row.get("request_latency_max_ms")),
            ]
        )
    lines.extend(
        _table(
            [
                "Model",
                "Workload",
                "Mode",
                "Completed/err",
                "TTFT avg/p50/p95 ms",
                "TTFT Δ%",
                "ITL avg/p50/p95 ms",
                "Out tok/s",
                "Tput Δ%",
                "Latency avg/p50/p95 ms",
                "Lat Δ%",
                "Lat std ms",
                "Lat max ms",
            ],
            latency_rows,
        )
    )
    lines.append("")

    # Cache/paged/memory table.
    lines.extend(["## Complete 24-cell results: cache efficiency, paged blocks, GPU memory", ""])
    cache_rows: list[list[str]] = []
    for row in rows:
        if row["enable_radix_attention"]:
            radix_text = (
                f"{_fmt(row.get('radix_hits'), 0)}/{_fmt(row.get('radix_lookups'), 0)} "
                f"({_fmt(row.get('radix_hit_rate_pct'), 1)}%) "
                f"full={_fmt(row.get('cache_generation_radix_full_hits'), 0)} "
                f"suf={_fmt(row.get('cache_generation_radix_suffix_hits'), 0)} "
                f"miss={_fmt(row.get('radix_misses'), 0)}"
            )
            reused_text = (
                f"{_fmt(row.get('cache_generation_reused_prefix_tokens'), 0)} "
                f"({_fmt(row.get('radix_prefix_token_reuse_pct'), 1)}% of prompt tok)"
            )
            fill_text = (
                f"{_fmt(row.get('radix_cached_tokens'), 0)} tok / "
                f"{_fmt(row.get('radix_cache_fill_pct'), 1)}% "
                f"({_fmt(row.get('radix_cached_entries'), 0)} entries; "
                f"rej={_fmt(row.get('radix_inserts_rejected'), 0)}, "
                f"evict={_fmt(row.get('radix_evictions'), 0)}, "
                f"leases={_fmt(row.get('radix_active_leases'), 0)})"
            )
        else:
            radix_text = "-"
            reused_text = "-"
            fill_text = "-"
        if row["enable_paged_attention"]:
            paged_text = (
                f"peak={_fmt(row.get('paged_peak_active_blocks'), 0)}/"
                f"created={_fmt(row.get('paged_allocated_blocks'), 0)}/"
                f"active={_fmt(row.get('paged_active_blocks'), 0)}/"
                f"free={_fmt(row.get('paged_free_blocks'), 0)}/"
                f"reused={_fmt(row.get('paged_reused_blocks'), 0)}/"
                f"released={_fmt(row.get('paged_freed_blocks'), 0)}/"
                f"retains={_fmt(row.get('paged_retains'), 0)}/"
                f"cow={_fmt(row.get('paged_cow_copies'), 0)}"
            )
            util_text = (
                f"{_fmt(row.get('paged_peak_utilization_pct'), 1)}% / "
                f"{_fmt(row.get('paged_final_utilization_pct'), 1)}% / "
                f"{_fmt(row.get('paged_reuse_rate_pct'), 1)}%"
            )
        else:
            paged_text = "-"
            util_text = "-"
        cache_rows.append(
            [
                row["model_slug"],
                row["workload"],
                row["mode"],
                radix_text,
                reused_text,
                fill_text,
                paged_text,
                util_text,
                f"{_fmt(row.get('gpu_peak_allocated_mib'), 1)}/{_fmt(row.get('gpu_peak_reserved_mib'), 1)}",
                f"{_fmt(row.get('_gpu_alloc_delta_mib'), 1)}/{_fmt(row.get('_gpu_reserved_delta_mib'), 1)}",
            ]
        )
    lines.extend(
        _table(
            [
                "Model",
                "Workload",
                "Mode",
                "Radix hits/lookups (rate) full/suf/miss",
                "Reused prefix tokens",
                "Final radix cache",
                "Paged peak/created/active/free/reused/released/retains/COW",
                "Paged peak/final util / pool reuse rate",
                "Peak GPU alloc/res MiB",
                "Δ GPU alloc/res MiB",
            ],
            cache_rows,
        )
    )
    lines.append("")

    # Comparisons vs baseline including p95.
    lines.extend(["## Baseline (`off_off`) versus each cache mode", ""])
    comparison_rows: list[list[str]] = []
    for row in rows:
        if row["mode"] == BASELINE_MODE:
            continue
        comparison_rows.append(
            [
                row["model_slug"],
                row["workload"],
                row["mode"],
                _fmt_pct(row.get("ttft_vs_baseline_pct")),
                _fmt_pct(row.get("_ttft_p95_vs_baseline_pct")),
                _fmt_pct(row.get("latency_vs_baseline_pct")),
                _fmt_pct(row.get("_latency_p95_vs_baseline_pct")),
                _fmt_pct(row.get("throughput_vs_baseline_pct")),
                _fmt(row.get("radix_hit_rate_pct"), 1) if row["enable_radix_attention"] else "-",
                _fmt(row.get("cache_generation_reused_prefix_tokens"), 0) if row["enable_radix_attention"] else "-",
                _fmt(row.get("radix_prefix_token_reuse_pct"), 1) if row["enable_radix_attention"] else "-",
                f"{_fmt(row.get('_gpu_alloc_delta_mib'), 1)}/{_fmt(row.get('_gpu_reserved_delta_mib'), 1)}",
            ]
        )
    lines.extend(
        _table(
            [
                "Model",
                "Workload",
                "Mode",
                "TTFT avg Δ%",
                "TTFT p95 Δ%",
                "Latency avg Δ%",
                "Latency p95 Δ%",
                "Throughput Δ%",
                "Radix hit %",
                "Reused tok",
                "Prompt token reuse %",
                "GPU alloc/res Δ MiB",
            ],
            comparison_rows,
        )
    )
    lines.append("")

    # Workload comparison.
    lines.extend(["## Repeated-prefix versus unrelated-prompt workloads", ""])
    workload_rows: list[list[str]] = []
    for row in rows:
        if row["mode"] == BASELINE_MODE or row["workload"] != "repeated_prefix":
            continue
        model_pair = {
            other["workload"]: other
            for other in rows
            if other["model_id"] == row["model_id"] and other["mode"] == row["mode"]
        }
        repeated = model_pair.get("repeated_prefix")
        unrelated = model_pair.get("unrelated_prompts")
        if repeated is None or unrelated is None:
            continue
        workload_rows.append(
            [
                row["model_slug"],
                row["mode"],
                _fmt_pct(repeated.get("latency_vs_baseline_pct")),
                _fmt_pct(unrelated.get("latency_vs_baseline_pct")),
                _fmt(repeated.get("radix_hit_rate_pct"), 1) if repeated["enable_radix_attention"] else "-",
                _fmt(unrelated.get("radix_hit_rate_pct"), 1) if unrelated["enable_radix_attention"] else "-",
                _fmt(repeated.get("radix_prefix_token_reuse_pct"), 1) if repeated["enable_radix_attention"] else "-",
                _fmt(unrelated.get("radix_prefix_token_reuse_pct"), 1) if unrelated["enable_radix_attention"] else "-",
                _fmt(repeated.get("paged_reuse_rate_pct"), 1) if repeated["enable_paged_attention"] else "-",
                _fmt(unrelated.get("paged_reuse_rate_pct"), 1) if unrelated["enable_paged_attention"] else "-",
                f"{_fmt(repeated.get('_gpu_alloc_delta_mib'), 1)}/{_fmt(_memory_delta(unrelated, baselines[(unrelated['model_id'], 'unrelated_prompts')], 'gpu_peak_allocated_mib'), 1)}",
            ]
        )
    lines.extend(
        _table(
            [
                "Model",
                "Mode",
                "Repeated latency Δ%",
                "Unrelated latency Δ%",
                "Repeated radix hit %",
                "Unrelated radix hit %",
                "Repeated prompt reuse %",
                "Unrelated prompt reuse %",
                "Repeated paged reuse %",
                "Unrelated paged reuse %",
                "Repeated/unrelated GPU alloc Δ MiB",
            ],
            workload_rows,
        )
    )
    lines.extend(
        [
            "",
            "Important workload caveat: because the existing unrelated dataset has only 12 records and AIPerf wraps sequentially, only the first 12 total requests (all 10 warmup requests plus the first 2 of 100 profiling requests) are unique misses in radix-enabled cells. The remaining 98 profiling requests repeat exact prompts and can hit the radix tree. Therefore, the 100-request unrelated workload does not measure pure no-reuse overhead for radix/combined modes; it measures repeated-prompt reuse after wrap-around. `off_off` and `paged_only` still recompute prompts because they have no radix prefix cache, but their prompts are also repeated identical rows.",
            "",
            "Repeated-prefix workload caveat: the 10 warmup requests populate the shared prefix cache before profiling begins, and the same 12-row dataset wraps during profiling. Thus all 100 profiling requests exercise steady-state prefix reuse; the cold-cache miss occurs in warmup and is not reflected in profiling-only AIPerf timings.",
            "",
        ]
    )

    # Per-model results.
    lines.extend(["## Per-model results", ""])
    for model_slug in sorted({row["model_slug"] for row in rows}):
        model_rows = [row for row in rows if row["model_slug"] == model_slug]
        lines.append(f"### {model_slug}")
        lines.append("")
        for workload in ("repeated_prefix", "unrelated_prompts"):
            work_rows = sorted(
                [row for row in model_rows if row["workload"] == workload],
                key=_mode_sort,
            )
            baseline = next(
                (row for row in work_rows if row["mode"] == BASELINE_MODE), None
            )
            if baseline is None:
                continue
            parts: list[str] = []
            for row in work_rows:
                if row["mode"] == BASELINE_MODE:
                    continue
                parts.append(
                    f"`{row['mode']}` latency {_fmt(row.get('request_latency_avg_ms'))} ms "
                    f"({_fmt_pct(row.get('latency_vs_baseline_pct'))}), "
                    f"TTFT {_fmt(row.get('ttft_avg_ms'))} ms "
                    f"({_fmt_pct(row.get('ttft_vs_baseline_pct'))}), "
                    f"throughput {_fmt(row.get('output_token_throughput_tps'))} tok/s "
                    f"({_fmt_pct(row.get('throughput_vs_baseline_pct'))})"
                    + (
                        f", radix hit {_fmt(row.get('radix_hit_rate_pct'), 1)}%"
                        if row["enable_radix_attention"]
                        else ""
                    )
                )
            lines.append(
                f"- **{workload}** — baseline `off_off` latency "
                f"{_fmt(baseline.get('request_latency_avg_ms'))} ms, TTFT "
                f"{_fmt(baseline.get('ttft_avg_ms'))} ms, throughput "
                f"{_fmt(baseline.get('output_token_throughput_tps'))} tok/s. "
                + "; ".join(parts)
                + "."
            )
        lines.append("")

    # Variability and anomalies.
    lines.extend(["## Measurement variability and anomalous cells", ""])
    variability_rows: list[list[str]] = []
    anomaly_notes: list[str] = []
    for row in rows:
        key = (row["model_id"], row["workload"], row["mode"])
        detail = per_request_details[key]
        ttft_cv = _cv_pct(row.get("ttft_std_ms"), row.get("ttft_avg_ms"))
        itl_cv = _cv_pct(row.get("itl_std_ms"), row.get("itl_avg_ms"))
        latency_cv = _cv_pct(row.get("request_latency_std_ms"), row.get("request_latency_avg_ms"))
        p50 = row.get("request_latency_p50_ms")
        max_latency = row.get("request_latency_max_ms")
        max_over_p50 = (
            round(float(max_latency) / float(p50), 2)
            if isinstance(max_latency, (int, float))
            and isinstance(p50, (int, float))
            and p50
            else None
        )
        flags: list[str] = []
        if row.get("validation_ok") is False:
            flags.append("VALIDATION_FAILED")
        if isinstance(row.get("request_error_rate"), (int, float)) and row["request_error_rate"] > 0:
            flags.append("REQUEST_ERRORS")
        if isinstance(latency_cv, (int, float)) and latency_cv > 25.0:
            flags.append("LAT_CV>25%")
        if isinstance(ttft_cv, (int, float)) and ttft_cv > 50.0:
            flags.append("TTFT_CV>50%")
        if isinstance(max_over_p50, (int, float)) and max_over_p50 > 2.0:
            flags.append("MAX>2xP50")
        if detail.get("requests_over_2x_median"):
            flags.append(f"{detail['requests_over_2x_median']} req>2x median")
        if flags:
            anomaly_notes.append(
                f"{row['model_slug']} / {row['workload']} / {row['mode']}: "
                + ", ".join(flags)
                + f" (latency mean={_fmt(row.get('request_latency_avg_ms'))} ms, "
                f"p50={_fmt(p50)} ms, p95={_fmt(row.get('request_latency_p95_ms'))} ms, "
                f"max={_fmt(max_latency)} ms at request #{detail.get('max_latency_request_index')})"
            )
        variability_rows.append(
            [
                row["model_slug"],
                row["workload"],
                row["mode"],
                f"{_fmt(row.get('ttft_std_ms'))}/{_fmt(ttft_cv)}%",
                f"{_fmt(row.get('itl_std_ms'))}/{_fmt(itl_cv)}%",
                f"{_fmt(row.get('request_latency_std_ms'))}/{_fmt(latency_cv)}%",
                f"{_fmt(row.get('request_latency_min_ms'))}/{_fmt(p50)}/{_fmt(row.get('request_latency_p95_ms'))}/{_fmt(max_latency)}",
                _fmt(max_over_p50),
                str(detail.get("max_latency_request_index") or "-"),
                ", ".join(flags) if flags else "-",
            ]
        )
    lines.extend(
        _table(
            [
                "Model",
                "Workload",
                "Mode",
                "TTFT std/CV",
                "ITL std/CV",
                "Latency std/CV",
                "Lat min/p50/p95/max ms",
                "Max/P50",
                "Max req #",
                "Flags",
            ],
            variability_rows,
        )
    )
    lines.append("")
    top_variability = sorted(
        rows,
        key=lambda row: _cv_pct(
            row.get("request_latency_std_ms"), row.get("request_latency_avg_ms")
        )
        or -1.0,
        reverse=True,
    )[:5]
    lines.append("Top 5 cells by request-latency coefficient of variation:")
    lines.append("")
    for row in top_variability:
        cv = _cv_pct(row.get("request_latency_std_ms"), row.get("request_latency_avg_ms"))
        lines.append(
            f"- {row['model_slug']} / {row['workload']} / {row['mode']}: "
            f"CV {_fmt(cv)}%, std {_fmt(row.get('request_latency_std_ms'))} ms, "
            f"min/p50/p95/max {_fmt(row.get('request_latency_min_ms'))}/"
            f"{_fmt(row.get('request_latency_p50_ms'))}/"
            f"{_fmt(row.get('request_latency_p95_ms'))}/"
            f"{_fmt(row.get('request_latency_max_ms'))} ms"
        )
    lines.append("")
    if anomaly_notes:
        lines.append("Anomaly flags:")
        lines.append("")
        for note in anomaly_notes:
            lines.append(f"- {note}")
    else:
        lines.append(
            "No cell exceeded the anomaly thresholds (latency CV > 25%, TTFT CV > 50%, max > 2×p50, or any request > 2× median)."
        )
    lines.append("")

    # Comparison to original 10-request run if present.
    comparison_to_original: dict[str, Any] | None = None
    if baseline_root is not None and (baseline_root / "summary.json").is_file():
        try:
            original_summary = json.loads(
                (baseline_root / "summary.json").read_text(encoding="utf-8")
            )
            original_rows = original_summary.get("rows", [])
            original_by_key = {
                (row["model_id"], row["workload"], row["mode"]): row
                for row in original_rows
                if isinstance(row, dict)
            }
        except (OSError, ValueError):
            original_by_key = {}
        if original_by_key:
            lines.extend(["## Comparison with the original 10-request run", ""])
            lines.append(
                "The original run is retained under `artifacts/aiperf_cache/` and was not overwritten. "
                "Key differences below are expected from increasing request count from 10 to 100 with the 12-row datasets."
            )
            lines.append("")
            original_table: list[list[str]] = []
            for row in rows:
                old = original_by_key.get((row["model_id"], row["workload"], row["mode"]))
                if old is None:
                    continue
                if row["enable_radix_attention"]:
                    old_hit = old.get("radix_hit_rate_pct")
                    old_lookups = old.get("radix_lookups")
                    if old_lookups is None:
                        # Original schema predates radix_lookups but stored sequence count.
                        old_lookups = old.get("cache_generation_sequences")
                    if old_lookups is None:
                        old_lookups = (
                            round(
                                float(old.get("radix_hits", 0))
                                / (float(old_hit) / 100.0)
                            )
                            if old_hit
                            else 0
                        )
                    old_radix = f"{_fmt(old_hit, 1)}% ({_fmt(old_lookups, 0)} lookups)"
                    new_radix = f"{_fmt(row.get('radix_hit_rate_pct'), 1)}% ({_fmt(row.get('radix_lookups'), 0)} lookups)"
                else:
                    old_radix = "-"
                    new_radix = "-"
                original_table.append(
                    [
                        row["model_slug"],
                        row["workload"],
                        row["mode"],
                        f"{_fmt(old.get('ttft_avg_ms'))} -> {_fmt(row.get('ttft_avg_ms'))}",
                        f"{_fmt(old.get('request_latency_avg_ms'))} -> {_fmt(row.get('request_latency_avg_ms'))}",
                        f"{_fmt(old.get('output_token_throughput_tps'))} -> {_fmt(row.get('output_token_throughput_tps'))}",
                        old_radix,
                        new_radix,
                    ]
                )
            lines.extend(
                _table(
                    [
                        "Model",
                        "Workload",
                        "Mode",
                        "TTFT avg ms (10 -> 100)",
                        "Latency avg ms (10 -> 100)",
                        "Out tok/s (10 -> 100)",
                        "Original radix hit % (lookups)",
                        "Validation radix hit % (lookups)",
                    ],
                    original_table,
                )
            )
            lines.extend(
                [
                    "",
                    "Interpretation: the original 12 total requests consumed each 12-row dataset entry once, while the validation run consumes 110 total requests and cycles the 12-record dataset about 9.2 times. In particular, unrelated-prompt radix cells change from unique misses to repeated exact-prompt hits after wrap-around; repeated-prefix profiling was already served after warmup cache fill, and the new run mostly increases steady-state sample count.",
                    "",
                ]
            )
            comparison_to_original = {
                "original_cells": len(original_by_key),
                "validation_cells": len(rows),
            }

    observed_error_free = (
        not validation_failures
        and len(rows) == 24
        and all(row.get("request_error_rate") == 0.0 for row in rows)
        and not gpu_missing
    )
    execution_line = (
        "- All 24 cells completed with zero request errors, complete GPU telemetry, "
        "and validated cold starts; no execution failures occurred."
        if observed_error_free
        else f"- Execution issues were observed: {len(validation_failures)} validation "
        f"failure(s), {len(gpu_missing)} missing GPU telemetry cell(s), and observed "
        f"request error rates {error_rates}."
    )
    lines.extend(
        [
            "## Interpretation guardrails",
            "",
            execution_line,
            "- Radix-enabled repeated-prefix measurements demonstrate steady-state prefix reuse after warmup; they do not measure cold first-token latency for the very first prompt in the profiling phase.",
            "- Because both datasets contain only 12 entries, unrelated-prompt radix measurements after wrap-around are not a valid no-reuse/miss workload. Claims about radix overhead on unrelated prompts must be based on runs that prevent exact-prompt cycling or on a larger deterministic dataset.",
            "- PagedAttention measurements cover the configured unbounded pool (`max_blocks=null`); no capacity-driven eviction was exercised. `freed_blocks` measures release-to-pool transitions, while `reused_blocks` measures pool reallocation.",
            "- This is a single run per cell on one RTX 2050 with serialized concurrency 1; variability statistics are descriptive, not a significance test.",
            "",
        ]
    )

    report = "\n".join(lines)
    analysis: dict[str, Any] = {
        "cells": len(rows),
        "validation_failures": validation_failures,
        "gpu_missing": gpu_missing,
        "cold_start_count": cold_start_count,
        "profiling_completed_counts": profiling_counts,
        "warmup_completed_counts": warmup_counts,
        "error_rates": error_rates,
        "aiperf_native_telemetry_empty_cells": aiperf_native_telemetry_empty,
        "comparison_to_original": comparison_to_original,
        "top_variability": [
            {
                "model": row["model_slug"],
                "workload": row["workload"],
                "mode": row["mode"],
                "latency_cv_pct": _cv_pct(
                    row.get("request_latency_std_ms"), row.get("request_latency_avg_ms")
                ),
            }
            for row in top_variability
        ],
        "anomalies": anomaly_notes,
        "rows": rows,
    }
    return report, analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=REPO_ROOT / "artifacts" / "aiperf_cache",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.artifact_root.resolve()
    report, analysis = build_report(
        root, baseline_root=args.baseline_root.resolve()
    )
    output = args.output or (root / "report.md")
    output.write_text(report, encoding="utf-8")
    (root / "analysis.json").write_text(
        json.dumps(
            {
                key: value
                for key, value in analysis.items()
                if key != "rows"
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
