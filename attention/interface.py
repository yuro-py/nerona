"""Backward-compatible import surface for cache interfaces.

New cache functionality lives under :mod:`engine.cache`.  Existing models and
callers importing from ``attention.interface`` continue to work unchanged.
"""
from __future__ import annotations

from engine.cache.base import KVCache, PrefixCache, PrefixCacheMatch
from engine.cache.contiguous import ContiguousCacheSnapshot, ContiguousKVCache

__all__ = [
    "ContiguousCacheSnapshot",
    "ContiguousKVCache",
    "KVCache",
    "PrefixCache",
    "PrefixCacheMatch",
]
