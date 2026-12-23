"""Monkeypatch instrumentation for Phase 2 cache profiling (no source edits).

Supports two modes:

* ``timing``: measures Python wall time per cache method, split by request
  phase (PREFILL/SAMPLE0/DECODE/CLEANUP), including nested-call self time.
* ``trace``: wraps methods in ``torch.profiler.record_function`` ranges so
  PyTorch profiler Chrome traces contain per-method CPU annotations.
"""
from __future__ import annotations

import functools
import sys
import time
from collections import defaultdict
from typing import Any, Callable

import torch

from engine.cache import attention as attention_module
from engine.cache import paged as paged_module
from engine.cache import radix as radix_module
from engine.cache import runtime as runtime_module
from engine.cache import state as state_module
from engine.cache.block_manager import PagedBlockManager
from engine.cache.contiguous import ContiguousCacheSnapshot, ContiguousKVCache
from engine.cache.paged import (
    PagedCacheSnapshot,
    PagedKVCache,
)
from engine.cache.radix import RadixPrefixCache
from engine.cache.runtime import CacheRuntime
from engine.cache.state import StateSnapshot


CLASS_METHOD_TARGETS: list[tuple[type, str, str]] = [
    (PagedKVCache, "attend", "PagedKVCache.attend"),
    (PagedKVCache, "_append_layer", "PagedKVCache._append_layer"),
    (PagedKVCache, "_cow_block", "PagedKVCache._cow_block"),
    (PagedKVCache, "update", "PagedKVCache.update"),
    (PagedKVCache, "_materialize_layer", "PagedKVCache._materialize_layer"),
    (PagedKVCache, "snapshot", "PagedKVCache.snapshot"),
    (PagedKVCache, "restore", "PagedKVCache.restore"),
    (PagedKVCache, "release", "PagedKVCache.release"),
    (PagedKVCache, "reset", "PagedKVCache.reset"),
    (PagedCacheSnapshot, "restore", "PagedCacheSnapshot.restore"),
    (PagedCacheSnapshot, "release", "PagedCacheSnapshot.release"),
    (ContiguousKVCache, "update", "ContiguousKVCache.update"),
    (ContiguousKVCache, "snapshot", "ContiguousKVCache.snapshot"),
    (ContiguousKVCache, "restore", "ContiguousKVCache.restore"),
    (ContiguousKVCache, "release", "ContiguousKVCache.release"),
    (ContiguousKVCache, "reset", "ContiguousKVCache.reset"),
    (ContiguousKVCache, "clone", "ContiguousKVCache.clone"),
    (ContiguousCacheSnapshot, "restore", "ContiguousCacheSnapshot.restore"),
    (ContiguousCacheSnapshot, "release", "ContiguousCacheSnapshot.release"),
    (PagedBlockManager, "allocate", "PagedBlockManager.allocate"),
    (PagedBlockManager, "release", "PagedBlockManager.release"),
    (PagedBlockManager, "retain", "PagedBlockManager.retain"),
    (PagedBlockManager, "get", "PagedBlockManager.get"),
    (PagedBlockManager, "refcount", "PagedBlockManager.refcount"),
    (PagedBlockManager, "record_append", "PagedBlockManager.record_append"),
    (PagedBlockManager, "record_cow_copy", "PagedBlockManager.record_cow_copy"),
    (RadixPrefixCache, "lookup", "RadixPrefixCache.lookup"),
    (RadixPrefixCache, "insert", "RadixPrefixCache.insert"),
    (RadixPrefixCache, "release", "RadixPrefixCache.release"),
    (RadixPrefixCache, "clear", "RadixPrefixCache.clear"),
    (RadixPrefixCache, "invalidate", "RadixPrefixCache.invalidate"),
    (RadixPrefixCache, "_evict_until", "RadixPrefixCache._evict_until"),
    (RadixPrefixCache, "_touch_path", "RadixPrefixCache._touch_path"),
    (CacheRuntime, "lookup_prefix", "CacheRuntime.lookup_prefix"),
    (CacheRuntime, "release_match", "CacheRuntime.release_match"),
    (CacheRuntime, "insert_prefix", "CacheRuntime.insert_prefix"),
    (CacheRuntime, "new_kv_cache", "CacheRuntime.new_kv_cache"),
    (StateSnapshot, "release", "StateSnapshot.release"),
]

MODULE_FUNC_TARGETS: list[tuple[Any, str, str]] = [
    (state_module, "snapshot_state", "state.snapshot_state"),
    (state_module, "restore_state", "state.restore_state"),
    (state_module, "release_state", "state.release_state"),
    (runtime_module, "snapshot_state", "runtime.snapshot_state"),
    (runtime_module, "release_state", "runtime.release_state"),
    (paged_module, "_expand_kv_heads", "paged._expand_kv_heads"),
    (radix_module, "_release_state", "radix._release_state"),
    (attention_module, "cached_attention", "attention.cached_attention"),
    (
        attention_module,
        "dense_causal_attention",
        "attention.dense_causal_attention",
    ),
    (attention_module, "_repeat_kv", "attention._repeat_kv"),
]

# Model modules import attention functions into their own namespace during
# import; patch those references too so instrumentation covers both backends.
IMPORTED_ATTENTION_FUNCS = (
    "cached_attention",
    "dense_causal_attention",
    "_repeat_kv",
)


class CacheMethodInstrumentation:
    """Install/remove method wrappers around cache/runtime/state internals."""

    def __init__(
        self,
        *,
        mode: str = "timing",
        record_prefix: str = "P2M:",
    ) -> None:
        if mode not in ("timing", "trace"):
            raise ValueError("mode must be 'timing' or 'trace'")
        self.mode = mode
        self.record_prefix = record_prefix
        self.phase: str | None = None
        self._stack: list[tuple[str, str, int, int]] = []
        self._stats: dict[tuple[str, str], list[float]] = defaultdict(
            lambda: [0.0, 0.0, 0.0, 0.0]
        )
        # value = [calls, inclusive_ns, self_ns, max_inclusive_ns]
        self.counts: dict[str, int] = defaultdict(int)
        self._patches: list[tuple[Any, str, Any]] = []
        self._installed = False

    def set_phase(self, phase: str | None) -> None:
        self.phase = phase

    def reset_stats(self) -> None:
        self.phase = None
        self._stack.clear()
        self._stats.clear()
        self.counts.clear()

    def install(self) -> "CacheMethodInstrumentation":
        if self._installed:
            return self
        for cls, name, label in CLASS_METHOD_TARGETS:
            original = getattr(cls, name)
            self._patches.append((cls, name, original))
            setattr(cls, name, self._wrap(original, label))
        for module, name, label in MODULE_FUNC_TARGETS:
            if not hasattr(module, name):
                continue
            original = getattr(module, name)
            wrapped = self._wrap(original, label)
            self._patches.append((module, name, original))
            setattr(module, name, wrapped)
            if module is attention_module and name in IMPORTED_ATTENTION_FUNCS:
                for other_name, other_module in list(sys.modules.items()):
                    if other_module is None or other_module is attention_module:
                        continue
                    if getattr(other_module, name, None) is original:
                        self._patches.append((other_module, name, original))
                        setattr(other_module, name, wrapped)
        self._installed = True
        return self

    def uninstall(self) -> None:
        while self._patches:
            obj, name, original = self._patches.pop()
            setattr(obj, name, original)
        self._installed = False

    def __enter__(self) -> "CacheMethodInstrumentation":
        return self.install()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()

    def _wrap(self, original: Callable[..., Any], label: str) -> Callable[..., Any]:
        if self.mode == "trace":
            @functools.wraps(original)
            def trace_wrapper(*args: Any, **kwargs: Any) -> Any:
                self.counts[label] += 1
                with torch.profiler.record_function(self.record_prefix + label):
                    return original(*args, **kwargs)

            return trace_wrapper

        @functools.wraps(original)
        def timing_wrapper(*args: Any, **kwargs: Any) -> Any:
            phase = self.phase
            if phase is None:
                return original(*args, **kwargs)
            start = time.perf_counter_ns()
            frame = (phase, label, start, 0)
            self._stack.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                end = time.perf_counter_ns()
                popped = self._stack.pop()
                elapsed = end - popped[2]
                child_ns = popped[3]
                self_ns = max(0, elapsed - child_ns)
                if self._stack:
                    parent = self._stack[-1]
                    if parent[0] == phase:
                        # tuples are immutable; replace parent child accumulator
                        self._stack[-1] = (
                            parent[0],
                            parent[1],
                            parent[2],
                            parent[3] + elapsed,
                        )
                stat = self._stats[(phase, label)]
                stat[0] += 1
                stat[1] += elapsed
                stat[2] += self_ns
                if elapsed > stat[3]:
                    stat[3] = elapsed
                self.counts[label] += 1

        return timing_wrapper

    def snapshot(self) -> dict[str, Any]:
        by_phase: dict[str, dict[str, dict[str, float | int]]] = {}
        totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        for (phase, label), (calls, incl, self_ns, max_ns) in sorted(
            self._stats.items()
        ):
            entry = {
                "calls": int(calls),
                "inclusive_ms": incl / 1_000_000.0,
                "self_ms": self_ns / 1_000_000.0,
                "max_ms": max_ns / 1_000_000.0,
            }
            by_phase.setdefault(phase, {})[label] = entry
            tot = totals[label]
            tot[0] += calls
            tot[1] += incl
            tot[2] += self_ns
            tot[3] = max(tot[3], max_ns)
        total_out: dict[str, dict[str, float | int]] = {}
        for label, (calls, incl, self_ns, max_ns) in sorted(totals.items()):
            total_out[label] = {
                "calls": int(calls),
                "inclusive_ms": incl / 1_000_000.0,
                "self_ms": self_ns / 1_000_000.0,
                "max_ms": max_ns / 1_000_000.0,
            }
        return {
            "mode": self.mode,
            "by_phase": by_phase,
            "total": total_out,
            "counts": dict(sorted(self.counts.items())),
        }
