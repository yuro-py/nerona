"""Architecture-independent interfaces for Nerona attention cache backends.

PagedAttention and RadixAttention are different concerns:

* PagedAttention manages KV-cache block allocation and access through a
  :class:`KVCache` backend.
* RadixAttention manages token-prefix caching and opaque model state snapshots
  through a :class:`PrefixCache` backend.

The concrete reusable implementations live in this package.  ``attention``
modules retain compatibility re-exports for existing imports.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch


class KVCache(ABC):
    """Per-sequence full-attention KV storage."""

    @abstractmethod
    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``[batch, kv_heads, seq, head_dim]`` K/V and return all K/V."""

    @abstractmethod
    def reset(self) -> None:
        """Drop all cached layers."""

    @property
    @abstractmethod
    def seq_len(self) -> int:
        """Number of tokens currently cached (0 for an empty cache)."""

    def snapshot(self) -> Any:
        """Return an immutable snapshot of this cache's current KV state."""
        raise NotImplementedError(f"{type(self).__name__} does not support snapshots")

    def restore(self, snapshot: Any) -> KVCache:
        """Create an independent live cache from ``snapshot``."""
        raise NotImplementedError(f"{type(self).__name__} does not support restore")

    def release(self) -> None:
        """Release any owned resources.  Must be idempotent."""
        self.reset()

    def materialize(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all cached K/V for a layer without appending new tokens."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support materialize"
        )


@dataclass(frozen=True)
class PrefixCacheMatch:
    """A cached token prefix and an opaque model state snapshot at its end."""

    matched_tokens: int
    state: Any
    lease: Any = field(default=None, compare=False, repr=False)


class PrefixCache(ABC):
    """Prefix-tree cache interface implemented by RadixAttention."""

    @abstractmethod
    def lookup(self, token_ids: Sequence[int]) -> PrefixCacheMatch | None:
        """Return the longest cached prefix state for ``token_ids``, if any."""

    @abstractmethod
    def insert(self, token_ids: Sequence[int], state: Any) -> None:
        """Store an opaque state snapshot associated with ``token_ids``."""

    @abstractmethod
    def clear(self) -> None:
        """Drop all cached prefixes."""

    def release(self, match: PrefixCacheMatch) -> None:
        """Release a lookup lease.  Stateless caches may treat this as a no-op."""
        lease = getattr(match, "lease", None)
        if lease is not None and callable(getattr(lease, "release", None)):
            lease.release()

    def invalidate(self, token_ids: Sequence[int] | None = None) -> None:
        """Invalidate cached entries starting with ``token_ids`` (or all)."""
        if token_ids is None:
            self.clear()
        else:
            raise NotImplementedError(
                f"{type(self).__name__} does not support prefix invalidation"
            )

    @property
    def capacity(self) -> int | None:
        return None

    def stats(self) -> dict[str, Any]:
        return {}
