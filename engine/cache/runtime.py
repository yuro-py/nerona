"""Validated cache configuration and per-model cache runtime orchestration.

``CacheConfig`` selects the two orthogonal cache features:

* ``enable_paged_attention`` stores full-attention KV in fixed-size paged
  blocks managed by a shared :class:`PagedBlockManager`.
* ``enable_radix_attention`` caches token-ID prefixes and their opaque model
  state snapshots in a :class:`RadixPrefixCache`.

Both features are disabled by default.  :class:`CacheRuntime` is the single
owner shared by a loaded model (server) or CLI process: it creates per-sequence
KV caches, attaches/replaces ``model.kv_cache_factory``, and exposes combined
telemetry for diagnostics.
"""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from engine.cache.block_manager import PagedBlockManager
from engine.cache.contiguous import ContiguousKVCache
from engine.cache.paged import PagedKVCache
from engine.cache.radix import RadixPrefixCache
from engine.cache.state import release_state, snapshot_state

DEFAULT_BLOCK_SIZE = 16
DEFAULT_RADIX_CACHE_CAPACITY = 4096
DEFAULT_RADIX_EVICTION_POLICY = "lru"


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


@dataclass(frozen=True)
class CacheConfig:
    """Validated configuration for PagedAttention and RadixAttention."""

    enable_paged_attention: bool = False
    enable_radix_attention: bool = False
    block_size: int = DEFAULT_BLOCK_SIZE
    radix_cache_capacity: int = DEFAULT_RADIX_CACHE_CAPACITY
    radix_eviction_policy: str = DEFAULT_RADIX_EVICTION_POLICY

    def __post_init__(self) -> None:
        _require_bool(self.enable_paged_attention, "enable_paged_attention")
        _require_bool(self.enable_radix_attention, "enable_radix_attention")
        _require_positive_int(self.block_size, "block_size")
        _require_positive_int(
            self.radix_cache_capacity, "radix_cache_capacity"
        )
        if self.radix_eviction_policy != "lru":
            raise ValueError(
                "radix_eviction_policy must be 'lru' (the only supported policy)"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enable_paged_attention": self.enable_paged_attention,
            "enable_radix_attention": self.enable_radix_attention,
            "block_size": self.block_size,
            "radix_cache_capacity": self.radix_cache_capacity,
            "radix_eviction_policy": self.radix_eviction_policy,
        }

    @property
    def mode(self) -> str:
        paged = "paged" if self.enable_paged_attention else "contiguous"
        radix = "radix" if self.enable_radix_attention else "no-radix"
        return f"{paged}+{radix}"

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> CacheConfig:
        if not isinstance(values, Mapping):
            raise TypeError(
                f"cache config mapping must be a mapping, got {type(values).__name__}"
            )
        config = cls(
            enable_paged_attention=values.get("enable_paged_attention", False),
            enable_radix_attention=values.get("enable_radix_attention", False),
            block_size=values.get("block_size", DEFAULT_BLOCK_SIZE),
            radix_cache_capacity=values.get(
                "radix_cache_capacity", DEFAULT_RADIX_CACHE_CAPACITY
            ),
            radix_eviction_policy=values.get(
                "radix_eviction_policy", DEFAULT_RADIX_EVICTION_POLICY
            ),
        )
        return config


class CacheRuntime:
    """Owns cache backends and lifecycle for one loaded model instance."""

    def __init__(self, config: CacheConfig | None = None) -> None:
        if config is None:
            config = CacheConfig()
        if not isinstance(config, CacheConfig):
            raise TypeError(
                f"config must be a CacheConfig or None, got {type(config).__name__}"
            )
        self.config = config
        self._lock = threading.RLock()
        self._block_manager = (
            PagedBlockManager(config.block_size)
            if config.enable_paged_attention
            else None
        )
        self._radix = (
            RadixPrefixCache(
                config.radix_cache_capacity,
                policy=config.radix_eviction_policy,
            )
            if config.enable_radix_attention
            else None
        )
        self._attached_model: Any = None
        self._previous_factory: Any = None
        self._had_factory = False
        self._closed = False
        self._generation_stats: dict[str, int] = {
            "sequences": 0,
            "radix_hits": 0,
            "radix_full_hits": 0,
            "radix_suffix_hits": 0,
            "radix_misses": 0,
            "prompt_tokens": 0,
            "reused_prefix_tokens": 0,
            "prefill_tokens_computed": 0,
            "prefill_calls": 0,
            "decode_steps": 0,
        }

    @property
    def paged_enabled(self) -> bool:
        return self._block_manager is not None

    @property
    def radix_enabled(self) -> bool:
        return self._radix is not None

    @property
    def block_manager(self) -> PagedBlockManager | None:
        return self._block_manager

    @property
    def radix_cache(self) -> RadixPrefixCache | None:
        return self._radix

    @property
    def attached_model(self) -> Any:
        return self._attached_model

    @property
    def closed(self) -> bool:
        return self._closed

    # -- model integration -------------------------------------------------

    def attach(self, model: Any) -> CacheRuntime:
        """Install this runtime's KV-cache factory on ``model``."""
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot attach a closed CacheRuntime")
            existing = getattr(model, "_nerona_cache_runtime", None)
            if existing is self:
                return self
            if existing is not None and existing is not self:
                raise RuntimeError(
                    f"model {type(model).__name__} already has a cache runtime attached"
                )
            self._attached_model = model
            self._had_factory = hasattr(model, "kv_cache_factory")
            self._previous_factory = getattr(model, "kv_cache_factory", None)
            try:
                model.kv_cache_factory = self.new_kv_cache
                model._nerona_cache_runtime = self
            except BaseException:
                if self._had_factory:
                    model.kv_cache_factory = self._previous_factory
                else:
                    with contextlib.suppress(Exception):
                        delattr(model, "kv_cache_factory")
                self._attached_model = None
                raise
            return self

    def detach(self, model: Any | None = None) -> None:
        """Restore the model's previous KV-cache factory."""
        with self._lock:
            attached = self._attached_model
            if attached is None:
                return
            if model is not None and model is not attached:
                raise ValueError("model is not attached to this CacheRuntime")
            if getattr(attached, "_nerona_cache_runtime", None) is self:
                with contextlib.suppress(Exception):
                    delattr(attached, "_nerona_cache_runtime")
                if getattr(attached, "_nerona_cache_runtime", None) is self:
                    attached._nerona_cache_runtime = None
            if getattr(attached, "kv_cache_factory", None) == self.new_kv_cache:
                if self._had_factory:
                    attached.kv_cache_factory = self._previous_factory
                else:
                    with contextlib.suppress(Exception):
                        delattr(attached, "kv_cache_factory")
            self._attached_model = None
            self._previous_factory = None

    def new_kv_cache(self) -> Any:
        """Create a fresh per-sequence KV cache for the active backend."""
        if self._closed:
            raise RuntimeError("cannot create KV caches from a closed CacheRuntime")
        if self._block_manager is not None:
            return PagedKVCache(self._block_manager)
        return ContiguousKVCache()

    # -- radix helpers used by generation ---------------------------------

    def lookup_prefix(self, token_ids: list[int] | tuple[int, ...]) -> Any:
        with self._lock:
            if self._radix is None:
                return None
            return self._radix.lookup(token_ids)

    def release_match(self, match: Any) -> None:
        with self._lock:
            if self._radix is not None and match is not None:
                self._radix.release(match)

    def insert_prefix(
        self,
        token_ids: list[int] | tuple[int, ...],
        state: Any,
        *,
        last_logits: torch.Tensor | None = None,
        model: Any | None = None,
    ) -> bool:
        """Snapshot ``state`` and cache it; returns False when not retained."""
        with self._lock:
            if self._radix is None:
                return False
            self._require_open()
            snapshot_model = model if model is not None else self._attached_model
            if snapshot_model is None:
                snapshot_model = state
            snapshot = snapshot_state(
                snapshot_model, state, last_logits=last_logits
            )
            try:
                inserted = self._radix.insert(token_ids, snapshot)
            except BaseException:
                snapshot.release()
                raise
            if not inserted:
                snapshot.release()
            return bool(inserted)

    def invalidate(self, token_ids: list[int] | tuple[int, ...] | None = None) -> Any:
        with self._lock:
            if self._radix is None:
                return 0
            return self._radix.invalidate(token_ids)

    # -- generation statistics --------------------------------------------

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("CacheRuntime is closed")

    def record_sequence_start(self, *, prompt_tokens: int) -> None:
        with self._lock:
            stats = self._generation_stats
            stats["sequences"] += 1
            stats["prompt_tokens"] += int(prompt_tokens)

    def record_radix_hit(
        self,
        *,
        matched_tokens: int,
        prompt_tokens: int,
        suffix_tokens: int,
    ) -> None:
        with self._lock:
            stats = self._generation_stats
            stats["radix_hits"] += 1
            stats["reused_prefix_tokens"] += int(matched_tokens)
            if suffix_tokens == 0:
                stats["radix_full_hits"] += 1
            else:
                stats["radix_suffix_hits"] += 1
            stats["prefill_calls"] += 1 if suffix_tokens > 0 else 0
            stats["prefill_tokens_computed"] += int(suffix_tokens)

    def record_radix_miss(self, *, prompt_tokens: int) -> None:
        with self._lock:
            stats = self._generation_stats
            stats["radix_misses"] += 1
            stats["prefill_calls"] += 1
            stats["prefill_tokens_computed"] += int(prompt_tokens)

    def record_decode_step(self) -> None:
        with self._lock:
            self._generation_stats["decode_steps"] += 1

    # -- diagnostics / lifecycle ------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            radix_stats = self._radix.stats() if self._radix is not None else None
            paged_stats = (
                self._block_manager.stats()
                if self._block_manager is not None
                else None
            )
            return {
                "config": self.config.to_dict(),
                "mode": self.config.mode,
                "paged_enabled": self.paged_enabled,
                "radix_enabled": self.radix_enabled,
                "attached_model": (
                    type(self._attached_model).__name__
                    if self._attached_model is not None
                    else None
                ),
                "paged": paged_stats,
                "radix": radix_stats,
                "generation": dict(self._generation_stats),
            }

    def clear(self) -> None:
        with self._lock:
            if self._radix is not None:
                self._radix.clear()

    def close(self) -> None:
        """Detach, clear cached prefixes, and verify paged blocks are freed.

        Callers must ensure no generation sequence is active.  Repeated closes
        are safe; a non-empty block pool after radix cleanup indicates a leak
        and raises ``RuntimeError``.
        """
        with self._lock:
            if self._closed:
                return
            self.detach()
            if self._radix is not None:
                self._radix.clear()
                radix_stats = self._radix.stats()
                if radix_stats.get("active_leases", 0):
                    raise RuntimeError(
                        "CacheRuntime.close called with active radix leases: "
                        f"{radix_stats['active_leases']}"
                    )
            if self._block_manager is not None:
                try:
                    self._block_manager.assert_empty()
                except AssertionError as exc:
                    raise RuntimeError(f"paged cache leak on close: {exc}") from exc
            self._closed = True


__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_RADIX_CACHE_CAPACITY",
    "DEFAULT_RADIX_EVICTION_POLICY",
    "CacheConfig",
    "CacheRuntime",
    "release_state",
]
