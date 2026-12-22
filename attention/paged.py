"""Compatibility exports for the PagedAttention cache backend."""
from __future__ import annotations

from engine.cache.block_manager import PagedBlockManager
from engine.cache.paged import PagedCacheSnapshot, PagedKVCache

__all__ = ["PagedBlockManager", "PagedCacheSnapshot", "PagedKVCache"]
