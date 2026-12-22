"""Fixed-size physical KV block pool with reference counting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


@dataclass
class PhysicalBlock:
    """One physical block holding per-layer K/V slots for ``block_size`` tokens."""

    block_id: int
    refcount: int = 0
    layers: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )


class PagedBlockManager:
    """Shared physical block pool used by all PagedAttention sequence caches.

    Blocks store ``[num_kv_heads, block_size, head_dim]`` K/V tensors for each
    full-attention layer.  Reference counting allows immutable radix snapshots
    and active sequences to share blocks; writes to a shared block trigger a
    block-level copy-on-write in :class:`engine.cache.paged.PagedKVCache`.
    """

    def __init__(
        self,
        block_size: int = 16,
        *,
        max_blocks: int | None = None,
    ) -> None:
        self.block_size = _validate_positive_int(block_size, "block_size")
        if max_blocks is not None:
            max_blocks = _validate_positive_int(max_blocks, "max_blocks")
        self.max_blocks = max_blocks
        self._blocks: dict[int, PhysicalBlock] = {}
        self._free_ids: list[int] = []
        self._next_id = 0
        self._active_blocks = 0
        self._blocks_created = 0
        self._reuses = 0
        self._frees = 0
        self._peak_active_blocks = 0
        self._cow_copies = 0
        self._retains = 0
        self._append_writes = 0
        self._tokens_written = 0

    @property
    def active_blocks(self) -> int:
        return self._active_blocks

    @property
    def free_blocks(self) -> int:
        return len(self._free_ids)

    def retain(self, block_id: int) -> None:
        block = self._blocks.get(block_id)
        if block is None or block.refcount <= 0:
            raise ValueError(f"cannot retain unknown/inactive block {block_id}")
        block.refcount += 1
        self._retains += 1

    def release(self, block_id: int) -> None:
        block = self._blocks.get(block_id)
        if block is None or block.refcount <= 0:
            raise ValueError(f"cannot release unknown/inactive block {block_id}")
        block.refcount -= 1
        if block.refcount:
            return
        block.layers.clear()
        self._free_ids.append(block_id)
        self._frees += 1
        self._active_blocks -= 1

    def allocate(self) -> int:
        if self._free_ids:
            block_id = self._free_ids.pop()
            block = self._blocks[block_id]
            if block.layers or block.refcount != 0:
                raise RuntimeError(f"free block {block_id} is not clean")
            block.refcount = 1
            self._reuses += 1
        else:
            if self.max_blocks is not None and self._next_id >= self.max_blocks:
                raise RuntimeError(
                    f"PagedAttention block pool exhausted ({self.max_blocks} blocks "
                    f"of {self.block_size} tokens)"
                )
            block_id = self._next_id
            self._next_id += 1
            block = PhysicalBlock(block_id=block_id, refcount=1)
            self._blocks[block_id] = block
            self._blocks_created += 1
        self._active_blocks += 1
        self._peak_active_blocks = max(self._peak_active_blocks, self._active_blocks)
        return block_id

    def get(self, block_id: int) -> PhysicalBlock:
        block = self._blocks.get(block_id)
        if block is None or block.refcount <= 0:
            raise ValueError(f"invalid or inactive block reference {block_id}")
        return block

    def refcount(self, block_id: int) -> int:
        return self.get(block_id).refcount

    def block_size_for(self, block_id: int) -> int:
        self.get(block_id)
        return self.block_size

    def record_cow_copy(self) -> None:
        self._cow_copies += 1

    def record_append(self, tokens: int) -> None:
        self._append_writes += 1
        self._tokens_written += int(tokens)

    def stats(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "max_blocks": self.max_blocks,
            "allocated_blocks": self._blocks_created,
            "active_blocks": self._active_blocks,
            "free_blocks": len(self._free_ids),
            "peak_active_blocks": self._peak_active_blocks,
            "reused_blocks": self._reuses,
            "freed_blocks": self._frees,
            "cow_copies": self._cow_copies,
            "retains": self._retains,
            "append_writes": self._append_writes,
            "tokens_written": self._tokens_written,
        }

    def assert_empty(self) -> None:
        healthy_free_list = (
            len(self._free_ids) == len(self._blocks)
            and sorted(self._free_ids) == sorted(self._blocks)
        )
        if self._active_blocks != 0 or not healthy_free_list:
            leaked = [
                block_id
                for block_id, block in self._blocks.items()
                if block.refcount > 0
            ]
            raise AssertionError(
                f"paged block pool leak: active={self._active_blocks}, "
                f"referenced blocks={leaked}"
            )
