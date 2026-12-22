#!/usr/bin/env python3
"""Real-GPU verification of PagedAttention/RadixAttention for all models/modes.

Loads the three configured checkpoints on CUDA (float16), then verifies for
every cache mode (off/off, paged-only, radix-only, paged+radix):

* logits and greedy token parity against the runtime-free baseline,
* full-prefix radix reuse that forwards no prompt tokens on a repeat request,
* longest-prefix suffix reuse that forwards only the uncached suffix,
* paged block allocation/reuse and copy-on-write behavior when applicable,
* leak-free runtime close (empty paged pool, cleared radix tree, no leases).

Results are written as JSON so benchmark reports can cite the exact run.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.cache.runtime import CacheConfig, CacheRuntime
from engine.cache.state import release_state
from engine.generation import generate
from engine.loader import resolve_snapshot
from engine.memory import get_gpu_memory_budget
from engine.tokenizer import NeronaTokenizer
from main import discover_plugins

DEFAULT_MODELS = [
    "Qwen/Qwen3.5-0.8B",
    "LiquidAI/LFM2.5-350M",
    "huihui-ai/Huihui-MoE-0.8B-2E",
]
MODES = [
    ("off_off", False, False),
    ("paged_only", True, False),
    ("radix_only", False, True),
    ("paged_radix", True, True),
]

CHAT_CONTENT = (
    "Explain in one concise paragraph why reusable prefix caches matter for "
    "an inference server that receives many requests starting with the same "
    "long instructions."
)
RAW_PREFIX = (
    "Reference passage: A small observatory records atmospheric clarity, wind "
    "speed, and instrument temperature every evening on a granite ridge above "
    "a quiet valley. The archive beneath the dome stores decades of handwritten "
    "measurements gathered by patient engineers.\nQuestion: What three values "
    "are recorded each evening?\nAnswer:"
)
RAW_EXTENSION = (
    RAW_PREFIX + " The values are clarity, wind speed, and temperature."
)


def _formatted_chat(model: Any, content: str) -> str:
    formatter = getattr(model, "format_prompt", None)
    if callable(formatter):
        return formatter(content)
    return content


def _generate_tokens(
    model: Any,
    tokenizer: NeronaTokenizer,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int,
) -> list[int]:
    result = generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        device=device,
        temperature=0.0,
        top_k=None,
        top_p=1.0,
        eos_token_id=None,
        prompt_formatter=None,
        use_cache=True,
    )
    return list(result.token_ids)


def _count_forward_tokens(model: Any):
    original = model.model.forward
    counts: list[int] = []

    def wrapped(input_ids, state=None, last_only=False):
        counts.append(int(input_ids.shape[1]))
        return original(input_ids, state=state, last_only=last_only)

    model.model.forward = wrapped
    return counts, original


def _restore_forward(model: Any, original: Any) -> None:
    model.model.forward = original


def _token_prefix_check(tokenizer: NeronaTokenizer, prefix: str, extension: str) -> tuple[int, int]:
    prefix_ids = [int(item) for item in tokenizer.encode(prefix).tolist()]
    extension_ids = [int(item) for item in tokenizer.encode(extension).tolist()]
    if extension_ids[: len(prefix_ids)] != prefix_ids:
        raise AssertionError(
            "RAW_EXTENSION tokens do not start with RAW_PREFIX tokens; adjust "
            "the verification prompts"
        )
    return len(prefix_ids), len(extension_ids)


def verify_model(
    model_id: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int,
    block_size: int,
    gpu_memory_utilization: int,
    logits_atol: float = 0.125,
    logits_rtol: float = 0.005,
) -> dict[str, Any]:
    plugins = discover_plugins()
    if model_id not in plugins:
        raise RuntimeError(f"model plugin {model_id!r} not discovered")
    snapshot = resolve_snapshot(model_id)
    tokenizer = NeronaTokenizer.from_snapshot(snapshot)
    budget = get_gpu_memory_budget(device, gpu_memory_utilization)
    plugin = plugins[model_id]
    started = time.monotonic()
    model = plugin.model_class.from_pretrained(
        snapshot,
        device=device,
        dtype=dtype,
        max_memory_bytes=budget.available_bytes,
    )
    load_seconds = round(time.monotonic() - started, 3)

    chat_prompt = _formatted_chat(model, CHAT_CONTENT)
    chat_ids = [int(item) for item in tokenizer.encode(chat_prompt).tolist()]
    raw_prefix_len, raw_extension_len = _token_prefix_check(
        tokenizer, RAW_PREFIX, RAW_EXTENSION
    )
    raw_suffix_len = raw_extension_len - raw_prefix_len

    prompts = {
        "chat": chat_prompt,
        "repeat": chat_prompt,
        "raw_prefix": RAW_PREFIX,
        "raw_extension": RAW_EXTENSION,
    }
    prompt_token_counts = {
        name: len(tokenizer.encode(text)) for name, text in prompts.items()
    }

    with torch.inference_mode():
        seed = torch.get_rng_state()
        reference_tokens = {
            name: _generate_tokens(
                model,
                tokenizer,
                text,
                device=device,
                max_new_tokens=max_new_tokens,
            )
            for name, text in prompts.items()
        }
        reference_logits, reference_state = model.nerona_step(
            torch.tensor([chat_ids], dtype=torch.long, device=device), state=None
        )
        try:
            reference_logits_cpu = reference_logits.float().cpu()
            logits_max_abs_ref = float(reference_logits_cpu.abs().max())
        finally:
            release_state(reference_state)
        assert torch.get_rng_state().equal(seed)
        torch.cuda.synchronize()
        baseline_peak_allocated = int(torch.cuda.max_memory_allocated())

        mode_results: list[dict[str, Any]] = []
        for mode_name, paged, radix in MODES:
            runtime = CacheRuntime(
                CacheConfig(
                    enable_paged_attention=paged,
                    enable_radix_attention=radix,
                    block_size=block_size,
                    radix_cache_capacity=4096,
                )
            )
            runtime.attach(model)
            counts, original_forward = _count_forward_tokens(model)
            try:
                # Single-prefill logits parity against the runtime-free baseline.
                counts.clear()
                mode_logits, mode_state = model.nerona_step(
                    torch.tensor([chat_ids], dtype=torch.long, device=device),
                    state=None,
                )
                try:
                    diff = (
                        mode_logits.float().cpu() - reference_logits_cpu
                    ).abs()
                    max_abs_diff = float(diff.max())
                    logits_max_abs = float(reference_logits_cpu.abs().max())
                    max_rel_diff = max_abs_diff / max(logits_max_abs, 1e-12)
                    argmax_equal = bool(
                        torch.equal(
                            mode_logits.float().cpu().argmax(dim=-1),
                            reference_logits_cpu.argmax(dim=-1),
                        )
                    )
                finally:
                    release_state(mode_state)
                assert argmax_equal, f"{model_id} {mode_name} logits argmax changed"
                assert max_abs_diff <= logits_atol and max_rel_diff <= logits_rtol, (
                    f"{model_id} {mode_name} logits exceeded tolerance: "
                    f"abs={max_abs_diff} (atol={logits_atol}), "
                    f"rel={max_rel_diff} (rtol={logits_rtol})"
                )

                tokens: dict[str, list[int]] = {}
                forwarded: dict[str, int] = {}
                for name in ("chat", "repeat", "raw_prefix", "raw_extension"):
                    counts.clear()
                    tokens[name] = _generate_tokens(
                        model,
                        tokenizer,
                        prompts[name],
                        device=device,
                        max_new_tokens=max_new_tokens,
                    )
                    forwarded[name] = int(sum(counts))
                    assert tokens[name] == reference_tokens[name], (
                        f"{model_id} {mode_name} {name} tokens differ from baseline"
                    )

                stats_before_close = runtime.stats()
                runtime.close()
                stats_after_close = runtime.stats()
            finally:
                _restore_forward(model, original_forward)
                if not runtime.closed:
                    runtime.close()

            generation = stats_before_close["generation"]
            radix_stats = stats_before_close["radix"]
            paged_stats = stats_before_close["paged"]
            paged_after = stats_after_close["paged"]
            radix_after = stats_after_close["radix"]

            if radix:
                assert generation["radix_full_hits"] >= 1, (
                    f"{model_id} {mode_name} repeat request was not a full radix hit"
                )
                assert generation["radix_suffix_hits"] >= 1, (
                    f"{model_id} {mode_name} raw extension was not a suffix hit"
                )
                assert forwarded["repeat"] == max_new_tokens - 1, (
                    f"{model_id} {mode_name} full hit forwarded prompt tokens: "
                    f"{forwarded['repeat']}"
                )
                assert forwarded["raw_extension"] == raw_suffix_len + max_new_tokens - 1, (
                    f"{model_id} {mode_name} suffix hit forwarded "
                    f"{forwarded['raw_extension']} tokens, expected "
                    f"{raw_suffix_len + max_new_tokens - 1}"
                )
                assert radix_stats["active_leases"] == 0
                assert radix_after["cached_tokens"] == 0
                assert radix_after["active_leases"] == 0
            else:
                assert radix_stats is None and radix_after is None
                assert forwarded["repeat"] == (
                    prompt_token_counts["repeat"] + max_new_tokens - 1
                )
                assert forwarded["raw_extension"] == (
                    prompt_token_counts["raw_extension"] + max_new_tokens - 1
                )

            if paged:
                assert paged_stats is not None and paged_after is not None
                assert paged_stats["allocated_blocks"] > 0
                assert paged_stats["tokens_written"] > 0
                assert paged_after["active_blocks"] == 0
                assert paged_after["free_blocks"] == paged_after["allocated_blocks"]
                assert paged_after["freed_blocks"] >= paged_after["allocated_blocks"]
                if not radix:
                    assert paged_stats["reused_blocks"] > 0, (
                        f"{model_id} paged_only did not reuse freed blocks"
                    )
            else:
                assert paged_stats is None and paged_after is None

            mode_results.append(
                {
                    "mode": mode_name,
                    "enable_paged_attention": paged,
                    "enable_radix_attention": radix,
                    "tokens_match_baseline": True,
                    "logits_max_abs_diff_fp16": max_abs_diff,
                    "logits_max_rel_diff_fp16": max_rel_diff,
                    "logits_abs_max": logits_max_abs,
                    "logits_argmax_equal": argmax_equal,
                    "forwarded_tokens": forwarded,
                    "generation_stats": generation,
                    "radix_stats": radix_stats,
                    "paged_stats": paged_stats,
                    "radix_stats_after_close": radix_after,
                    "paged_stats_after_close": paged_after,
                }
            )
            print(
                f"[ok] {model_id} {mode_name}: "
                f"max_logit_diff={max_abs_diff:.5f} "
                f"(rel={max_rel_diff:.5f}, max_abs={logits_max_abs:.2f}) "
                f"full_hits={generation['radix_full_hits']} "
                f"suffix_hits={generation['radix_suffix_hits']} "
                f"paged_reused={paged_stats['reused_blocks'] if paged_stats else '-'} "
                f"cow={paged_stats['cow_copies'] if paged_stats else '-'}",
                flush=True,
            )

    result = {
        "model_id": model_id,
        "snapshot": str(snapshot),
        "load_seconds": load_seconds,
        "dtype": str(dtype),
        "device": str(device),
        "max_new_tokens": max_new_tokens,
        "block_size": block_size,
        "chat_prompt_tokens": len(chat_ids),
        "raw_prefix_tokens": raw_prefix_len,
        "raw_extension_tokens": raw_extension_len,
        "raw_suffix_tokens": raw_suffix_len,
        "baseline_peak_allocated_bytes": baseline_peak_allocated,
        "logits_abs_max_reference": logits_max_abs_ref,
        "modes": mode_results,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "artifacts" / "cache_gpu_verification.json")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=int, default=80)
    parser.add_argument(
        "--logits-atol",
        type=float,
        default=0.125,
        help="maximum absolute fp16 logits difference vs runtime-free baseline",
    )
    parser.add_argument(
        "--logits-rtol",
        type=float,
        default=0.005,
        help="maximum relative fp16 logits difference vs baseline abs-max",
    )
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU cache verification")

    device = torch.device("cuda")
    dtype = torch.float16
    results = []
    for model_id in args.models:
        print(f"[load] {model_id}", flush=True)
        results.append(
            verify_model(
                model_id,
                device=device,
                dtype=dtype,
                max_new_tokens=args.max_new_tokens,
                block_size=args.block_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                logits_atol=args.logits_atol,
                logits_rtol=args.logits_rtol,
            )
        )
    payload = {
        "schema": "nerona.cache_gpu_verification.v1",
        "generated_at_unix": time.time(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "logits_tolerance": {
            "atol": args.logits_atol,
            "rtol": args.logits_rtol,
        },
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
