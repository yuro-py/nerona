#!/usr/bin/env python3
"""Orchestrate Phase 2 cache profiling across models, modes, and tool phases.

Execution order is intentionally sequential (one GPU process at a time):
Qwen3.5-0.8B, then LFM2.5-350M, then Huihui-MoE-0.8B-2E.  Each model runs
the four cache modes and the timing, instrumented, PyTorch-profiler, and
Nsight Systems phases.  All outputs are written under ``--artifact-root``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cache_profile_common import (  # noqa: E402
    MODE_ORDER,
    MODEL_ORDER,
    MODEL_SLUGS,
    model_slug,
)

PYTHON = sys.executable
WORKER = REPO_ROOT / "benchmarks" / "cache_profile_worker.py"
MICROBENCH = REPO_ROOT / "benchmarks" / "cache_profile_gpu_microbench.py"
DEFAULT_PHASES = ["microbench", "timing", "instrument", "trace", "nsys"]
NSYS_REPORTS = (
    "nvtx_sum",
    "nvtx_kern_sum",
    "nvtx_gpu_proj_sum",
    "cuda_api_sum",
    "cuda_gpu_kern_sum",
    "cuda_gpu_mem_time_sum",
    "cuda_gpu_mem_size_sum",
)

SLUG_TO_MODEL = {slug: model_id for model_id, slug in MODEL_SLUGS.items()}


def _resolve_model(value: str) -> str:
    if value in MODEL_ORDER:
        return value
    if value in SLUG_TO_MODEL:
        return SLUG_TO_MODEL[value]
    matches = [model_id for model_id in MODEL_ORDER if model_id.lower() == value.lower()]
    if matches:
        return matches[0]
    raise argparse.ArgumentTypeError(f"unknown model {value!r}")


class RunLogger:
    def __init__(self, path: Path, *, echo: bool = True) -> None:
        self.path = path
        self.echo = echo
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        self._handle.write(line + "\n")
        self._handle.flush()
        if self.echo:
            print(line, flush=True)

    def close(self) -> None:
        self._handle.close()


def _run_command(
    argv: list[str],
    *,
    logger: RunLogger,
    log_file: Path | None = None,
    env: dict[str, str] | None = None,
    cwd: Path = REPO_ROOT,
) -> dict[str, Any]:
    start = time.perf_counter()
    logger.log(f"RUN {' '.join(argv)}")
    proc = subprocess.run(
        argv,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - start
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-30:])
        logger.log(
            f"FAIL rc={proc.returncode} elapsed={elapsed:.2f}s argv={argv}\n{tail}"
        )
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(argv)}\n{tail}"
        )
    logger.log(f"DONE elapsed={elapsed:.2f}s argv={argv[0]} ...")
    return {
        "argv": argv,
        "elapsed_s": elapsed,
        "returncode": proc.returncode,
        "log_file": str(log_file) if log_file else None,
    }


def _worker_base_args(args: argparse.Namespace, *, model_id: str, mode: str) -> list[str]:
    return [
        PYTHON,
        str(WORKER),
        "--model-id",
        model_id,
        "--mode",
        mode,
        "--config",
        str((REPO_ROOT / "benchmarks/configs/cache_modes.json").resolve()),
        "--output-tokens",
        str(args.output_tokens),
        "--trace-output-tokens",
        str(args.trace_output_tokens),
        "--nsys-output-tokens",
        str(args.nsys_output_tokens),
        "--seed-output-tokens",
        str(args.seed_output_tokens),
        "--timing-repeats",
        str(args.timing_repeats),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
    ]


def _run_microbench(
    root: Path,
    label: str,
    *,
    logger: RunLogger,
    env: dict[str, str],
    skip_existing: bool,
) -> dict[str, Any] | None:
    output = root / f"gpu_microbench_{label}.json"
    if skip_existing and output.exists():
        logger.log(f"SKIP microbench {label}: exists {output}")
        return None
    argv = [PYTHON, str(MICROBENCH), "--output", str(output), "--label", label]
    return _run_command(
        argv,
        logger=logger,
        log_file=root / f"gpu_microbench_{label}.log",
        env=env,
    )


def _run_timing(
    root: Path,
    model_id: str,
    mode: str,
    args: argparse.Namespace,
    *,
    logger: RunLogger,
    env: dict[str, str],
) -> dict[str, Any] | None:
    slug = model_slug(model_id)
    out_path = root / "timing" / slug / f"{mode}.json"
    if args.skip_existing and out_path.exists():
        logger.log(f"SKIP timing {slug}/{mode}: exists {out_path}")
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    argv = _worker_base_args(args, model_id=model_id, mode=mode) + [
        "--phase",
        "timing",
        "--output",
        str(out_path),
    ]
    return _run_command(
        argv,
        logger=logger,
        log_file=out_path.with_suffix(".log"),
        env=env,
    )


def _run_instrument(
    root: Path,
    model_id: str,
    mode: str,
    args: argparse.Namespace,
    *,
    logger: RunLogger,
    env: dict[str, str],
) -> dict[str, Any] | None:
    slug = model_slug(model_id)
    out_path = root / "instrument" / slug / f"{mode}.json"
    if args.skip_existing and out_path.exists():
        logger.log(f"SKIP instrument {slug}/{mode}: exists {out_path}")
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    argv = _worker_base_args(args, model_id=model_id, mode=mode) + [
        "--phase",
        "instrument",
        "--output",
        str(out_path),
    ]
    return _run_command(
        argv,
        logger=logger,
        log_file=out_path.with_suffix(".log"),
        env=env,
    )


def _run_trace(
    root: Path,
    model_id: str,
    mode: str,
    args: argparse.Namespace,
    *,
    logger: RunLogger,
    env: dict[str, str],
) -> dict[str, Any] | None:
    slug = model_slug(model_id)
    trace_dir = root / "traces" / slug / mode
    out_path = trace_dir / "worker.json"
    if args.skip_existing and out_path.exists() and len(list(trace_dir.glob("*.json.gz"))) >= 4:
        logger.log(f"SKIP trace {slug}/{mode}: exists {trace_dir}")
        return None
    trace_dir.mkdir(parents=True, exist_ok=True)
    argv = _worker_base_args(args, model_id=model_id, mode=mode) + [
        "--phase",
        "trace",
        "--trace-dir",
        str(trace_dir),
        "--output",
        str(out_path),
    ]
    return _run_command(
        argv,
        logger=logger,
        log_file=trace_dir / "worker.log",
        env=env,
    )


def _run_nsys(
    root: Path,
    model_id: str,
    mode: str,
    args: argparse.Namespace,
    *,
    logger: RunLogger,
    env: dict[str, str],
) -> dict[str, Any] | None:
    slug = model_slug(model_id)
    nsys_dir = root / "nsys" / slug / mode
    report_base = nsys_dir / "report"
    report_path = nsys_dir / "report.nsys-rep"
    worker_out = nsys_dir / "worker.json"
    exports_prefix = nsys_dir / "exports" / "report"
    expected_csv = nsys_dir / "exports" / "report_cuda_api_sum.csv"
    if (
        args.skip_existing
        and worker_out.exists()
        and report_path.exists()
        and expected_csv.exists()
    ):
        logger.log(f"SKIP nsys {slug}/{mode}: exists {nsys_dir}")
        return None
    nsys_dir.mkdir(parents=True, exist_ok=True)
    (nsys_dir / "exports").mkdir(parents=True, exist_ok=True)
    # Remove stale artifacts before regenerating this cell.
    for stale in nsys_dir.glob("report*.nsys-rep"):
        stale.unlink()
    for stale in nsys_dir.glob("report*.sqlite"):
        stale.unlink()
    for stale in (nsys_dir / "exports").glob("report_*.csv"):
        stale.unlink()

    worker_argv = _worker_base_args(args, model_id=model_id, mode=mode) + [
        "--phase",
        "nsys",
        "--output",
        str(worker_out),
    ]
    profile_argv = [
        args.nsys_bin,
        "profile",
        "--force-overwrite=true",
        "--trace=cuda,nvtx",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--output",
        str(report_base),
        *worker_argv,
    ]
    result = _run_command(
        profile_argv,
        logger=logger,
        log_file=nsys_dir / "nsys_profile.log",
        env=env,
    )
    if not report_path.exists():
        raise RuntimeError(f"nsys report not created: {report_path}")
    stats_argv = [
        args.nsys_bin,
        "stats",
        "--force-export=true",
        "--report",
        ",".join(NSYS_REPORTS),
        "--format",
        "csv",
        "--output",
        str(exports_prefix),
        str(report_path),
    ]
    stats_result = _run_command(
        stats_argv,
        logger=logger,
        log_file=nsys_dir / "nsys_stats.log",
        env=env,
    )
    # nsys stats leaves a large .sqlite cache beside the report; CSV exports
    # and the .nsys-rep are the retained deliverables.
    for sqlite_path in nsys_dir.glob("report*.sqlite"):
        try:
            sqlite_path.unlink()
        except OSError:
            pass
    result["stats"] = stats_result
    result["report_path"] = str(report_path)
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        default=str(REPO_ROOT / "artifacts" / "profiling_phase2"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=_resolve_model,
        default=list(MODEL_ORDER),
        help="model IDs or slugs (qwen35, lfm25, huihui-moe)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODE_ORDER,
        default=list(MODE_ORDER),
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=DEFAULT_PHASES,
        default=list(DEFAULT_PHASES),
    )
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--timing-repeats", type=int, default=2)
    parser.add_argument("--trace-output-tokens", type=int, default=4)
    parser.add_argument("--nsys-output-tokens", type=int, default=4)
    parser.add_argument("--seed-output-tokens", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--gpu-memory-utilization", type=int, default=80)
    parser.add_argument("--nsys-bin", default="/usr/bin/nsys")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = Path(args.artifact_root)
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(root / "run.log")
    env = dict(os.environ)
    env["TRITON_DEFAULT_FP_FUSION"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    manifest: dict[str, Any] = {
        "started_at": time.time(),
        "argv": sys.argv,
        "artifact_root": str(root),
        "python": PYTHON,
        "env": {
            "TRITON_DEFAULT_FP_FUSION": env.get("TRITON_DEFAULT_FP_FUSION"),
            "PYTHONUNBUFFERED": env.get("PYTHONUNBUFFERED"),
            "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES"),
        },
        "models": args.models,
        "modes": args.modes,
        "phases": args.phases,
        "settings": {
            "output_tokens": args.output_tokens,
            "timing_repeats": args.timing_repeats,
            "trace_output_tokens": args.trace_output_tokens,
            "nsys_output_tokens": args.nsys_output_tokens,
            "seed_output_tokens": args.seed_output_tokens,
            "device": args.device,
            "dtype": args.dtype,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        },
        "commands": [],
    }
    logger.log(
        f"Phase 2 profiling start root={root} models={args.models} "
        f"modes={args.modes} phases={args.phases}"
    )
    try:
        if "microbench" in args.phases:
            result = _run_microbench(
                root, "before", logger=logger, env=env, skip_existing=args.skip_existing
            )
            if result:
                manifest["commands"].append({"phase": "microbench_before", **result})
        for model_id in args.models:
            slug = model_slug(model_id)
            for mode in args.modes:
                logger.log(f"=== START model={slug} mode={mode} ===")
                if "timing" in args.phases:
                    result = _run_timing(
                        root, model_id, mode, args, logger=logger, env=env
                    )
                    if result:
                        manifest["commands"].append(
                            {
                                "phase": "timing",
                                "model": slug,
                                "mode": mode,
                                **result,
                            }
                        )
                if "instrument" in args.phases:
                    result = _run_instrument(
                        root, model_id, mode, args, logger=logger, env=env
                    )
                    if result:
                        manifest["commands"].append(
                            {
                                "phase": "instrument",
                                "model": slug,
                                "mode": mode,
                                **result,
                            }
                        )
                if "trace" in args.phases:
                    result = _run_trace(
                        root, model_id, mode, args, logger=logger, env=env
                    )
                    if result:
                        manifest["commands"].append(
                            {
                                "phase": "trace",
                                "model": slug,
                                "mode": mode,
                                **result,
                            }
                        )
                if "nsys" in args.phases:
                    result = _run_nsys(
                        root, model_id, mode, args, logger=logger, env=env
                    )
                    if result:
                        manifest["commands"].append(
                            {
                                "phase": "nsys",
                                "model": slug,
                                "mode": mode,
                                **result,
                            }
                        )
        if "microbench" in args.phases:
            result = _run_microbench(
                root, "after", logger=logger, env=env, skip_existing=args.skip_existing
            )
            if result:
                manifest["commands"].append({"phase": "microbench_after", **result})
        manifest["completed_at"] = time.time()
        manifest["status"] = "complete"
        logger.log("Phase 2 profiling complete")
    except BaseException as exc:
        manifest["completed_at"] = time.time()
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        logger.log(f"Phase 2 profiling failed: {type(exc).__name__}: {exc}")
        raise
    finally:
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        logger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
