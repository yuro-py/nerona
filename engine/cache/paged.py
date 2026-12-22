"""Pure-PyTorch PagedAttention KV cache implementation.

Fixed-size physical KV blocks are mapped through per-sequence logical block
tables.  Appending writes only into the target block(s) and allocates/reuses
blocks instead of reallocating the whole KV tensor.  ``attend`` computes
grouped-query causal attention directly from the block tables in PyTorch.
``update``/``materialize`` retain the legacy full-tensor ``KVCache`` contract
for compatibility and tests.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from engine.cache.base import KVCache
from engine.cache.block_manager import PagedBlockManager


class PagedCacheSnapshot:
    """Immutable reference-counted snapshot of paged block tables."""

    def __init__(
        self,
        manager: PagedBlockManager,
        tables: tuple[tuple[int, ...], ...],
        layer_lengths: dict[int, int],
        seq_len: int,
    ) -> None:
        self.manager = manager
        self.block_size = manager.block_size
        self.tables = tables
        self.layer_lengths = dict(layer_lengths)
        self.seq_len = seq_len
        self._released = False

    def restore(self) -> PagedKVCache:
        if self._released:
            raise RuntimeError("cannot restore a released paged cache snapshot")
        cache = PagedKVCache(self.manager)
        cache._batch_size = len(self.tables)
        cache._tables = [list(table) for table in self.tables]
        cache._layer_lengths = dict(self.layer_lengths)
        for table in cache._tables:
            for block_id in table:
                self.manager.retain(block_id)
        return cache

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for table in self.tables:
            for block_id in table:
                self.manager.release(block_id)

    def __del__(self) -> None:  # pragma: no cover - safety net for leaks
        with contextlib.suppress(Exception):
            self.release()


def _expand_kv_heads(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand [batch, kv_heads, seq, dim] to grouped query heads as a view."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    ).reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class PagedKVCache(KVCache):
    """Block-table KV cache implementing fixed-size paged storage."""

    def __init__(
        self,
        manager: PagedBlockManager | None = None,
        *,
        block_size: int | None = None,
    ) -> None:
        if manager is None:
            manager = PagedBlockManager(
                16 if block_size is None else block_size
            )
        elif block_size is not None and block_size != manager.block_size:
            raise ValueError(
                f"block_size {block_size} does not match manager block size "
                f"{manager.block_size}"
            )
        self.manager = manager
        self.block_size = manager.block_size
        self._batch_size = 0
        self._tables: list[list[int]] = []
        self._layer_lengths: dict[int, int] = {}
        self._released = False

    @property
    def seq_len(self) -> int:
        if not self._layer_lengths:
            return 0
        return max(self._layer_lengths.values())

    @property
    def block_tables(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(table) for table in self._tables)

    def _validate_update(
        self, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[int, int, int, int]:
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise TypeError("PagedKVCache.update expects torch.Tensor key/value")
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
            raise ValueError(
                "KVCache.update expects matching 4-D key/value tensors "
                "[batch, kv_heads, seq, head_dim]"
            )
        batch, heads, seq_len, head_dim = key.shape
        if batch <= 0 or heads <= 0 or seq_len <= 0 or head_dim <= 0:
            raise ValueError("K/V tensors must have positive dimensions")
        if self._batch_size == 0:
            self._batch_size = batch
            self._tables = [[] for _ in range(batch)]
        elif batch != self._batch_size:
            raise ValueError(
                f"batch size changed from {self._batch_size} to {batch}"
            )
        return batch, heads, seq_len, head_dim

    def _cow_block(self, lane: int, block_index: int) -> int:
        old_id = self._tables[lane][block_index]
        old_block = self.manager.get(old_id)
        new_id = self.manager.allocate()
        new_block = self.manager.get(new_id)
        new_block.layers = {
            layer_idx: (key.clone(), value.clone())
            for layer_idx, (key, value) in old_block.layers.items()
        }
        self._tables[lane][block_index] = new_id
        self.manager.release(old_id)
        self.manager.record_cow_copy()
        return new_id

    def _append_layer(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> int:
        batch, heads, seq_len, head_dim = self._validate_update(key, value)
        start = self._layer_lengths.get(layer_idx, 0)
        total = start + seq_len
        self._layer_lengths[layer_idx] = total

        for lane in range(batch):
            table = self._tables[lane]
            pos = start
            offset = 0
            while offset < seq_len:
                block_index = pos // self.block_size
                slot = pos % self.block_size
                if block_index < len(table):
                    block_id = table[block_index]
                    if self.manager.refcount(block_id) > 1:
                        block_id = self._cow_block(lane, block_index)
                else:
                    if block_index != len(table):
                        raise RuntimeError(
                            "non-contiguous paged block table allocation"
                        )
                    block_id = self.manager.allocate()
                    table.append(block_id)
                take = min(seq_len - offset, self.block_size - slot)
                block = self.manager.get(block_id)
                cached = block.layers.get(layer_idx)
                if cached is None:
                    key_buf = key.new_empty((heads, self.block_size, head_dim))
                    value_buf = value.new_empty((heads, self.block_size, head_dim))
                    block.layers[layer_idx] = (key_buf, value_buf)
                else:
                    key_buf, value_buf = cached
                    if tuple(key_buf.shape) != (heads, self.block_size, head_dim):
                        raise ValueError(
                            "paged block layer shape mismatch: expected "
                            f"{(heads, self.block_size, head_dim)}, "
                            f"got {tuple(key_buf.shape)}"
                        )
                    if key_buf.dtype != key.dtype or key_buf.device != key.device:
                        raise ValueError("paged block dtype/device mismatch")
                key_buf[:, slot : slot + take, :] = key[
                    lane, :, offset : offset + take, :
                ]
                value_buf[:, slot : slot + take, :] = value[
                    lane, :, offset : offset + take, :
                ]
                pos += take
                offset += take
        self.manager.record_append(seq_len * batch)
        return start

    def _materialize_layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        length = self._layer_lengths.get(layer_idx, 0)
        if length == 0:
            raise KeyError(f"layer {layer_idx} has not been cached")
        if self._batch_size == 0:
            raise RuntimeError("empty paged cache")
        keys_per_lane: list[torch.Tensor] = []
        values_per_lane: list[torch.Tensor] = []
        for lane, table in enumerate(self._tables):
            key_parts: list[torch.Tensor] = []
            value_parts: list[torch.Tensor] = []
            remaining = length
            for block_id in table:
                if remaining <= 0:
                    break
                block = self.manager.get(block_id)
                cached = block.layers.get(layer_idx)
                if cached is None:
                    raise KeyError(
                        f"block {block_id} has no cached data for layer {layer_idx}"
                    )
                take = min(self.block_size, remaining)
                key_parts.append(cached[0][:, :take, :])
                value_parts.append(cached[1][:, :take, :])
                remaining -= take
            if remaining != 0:
                raise RuntimeError(
                    f"paged block table lane {lane} does not cover layer "
                    f"{layer_idx} length {length}"
                )
            keys_per_lane.append(torch.cat(key_parts, dim=1))
            values_per_lane.append(torch.cat(value_parts, dim=1))
        return (
            torch.stack(keys_per_lane, dim=0),
            torch.stack(values_per_lane, dim=0),
        )

    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._released = False
        self._append_layer(layer_idx, key, value)
        return self._materialize_layer(layer_idx)

    def materialize(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._materialize_layer(layer_idx)

    def attend(
        self,
        layer_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        scaling: float,
        dropout: float = 0.0,
        training: bool = False,
    ) -> torch.Tensor:
        """Append new K/V and compute causal GQA attention from block tables.

        Query has shape ``[batch, num_q_heads, seq, head_dim]`` and new key/value
        have shape ``[batch, num_kv_heads, seq, head_dim]``.  Only the blocks of
        each layer are read; the full KV history is never materialized as one
        contiguous tensor.
        """
        if not isinstance(query, torch.Tensor) or query.ndim != 4:
            raise ValueError("query must be a 4-D tensor [batch, heads, seq, dim]")
        if query.is_floating_point() is False:
            raise TypeError("query must be floating point")
        if query.shape[0] != self._batch_size and self._batch_size != 0:
            raise ValueError(
                f"query batch {query.shape[0]} does not match cache batch "
                f"{self._batch_size}"
            )
        if key.shape[0] != query.shape[0]:
            raise ValueError("query and key batch sizes must match")
        # Append first so the new suffix tokens are included in attention.
        self._released = False
        start = self._append_layer(layer_idx, key, value)
        total = self._layer_lengths[layer_idx]
        batch, num_q_heads, q_len, head_dim = query.shape
        num_kv_heads = key.shape[1]
        if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
            raise ValueError(
                "num query heads must be divisible by num key/value heads"
            )
        n_rep = num_q_heads // num_kv_heads
        if start + q_len != total:
            # Query must represent the currently appended suffix (or full prefix).
            raise ValueError(
                f"query length {q_len} does not match appended suffix; "
                f"cache length {total}, previous length {start}"
            )
        past_len = total - q_len
        q_device = query.device

        outputs: list[torch.Tensor] = []
        for lane in range(batch):
            table = self._tables[lane]
            score_blocks: list[torch.Tensor] = []
            block_slices: list[tuple[int, int, torch.Tensor]] = []
            remaining = total
            block_start = 0
            for block_id in table:
                if remaining <= 0:
                    break
                block = self.manager.get(block_id)
                cached = block.layers.get(layer_idx)
                if cached is None:
                    raise KeyError(
                        f"block {block_id} has no cached data for layer {layer_idx}"
                    )
                valid = min(self.block_size, remaining)
                key_block = cached[0][:, :valid, :].unsqueeze(0)
                value_block = cached[1][:, :valid, :].unsqueeze(0)
                # Materialize per-block views expanded to query head count.
                key_exp = _expand_kv_heads(key_block, n_rep)
                value_exp = _expand_kv_heads(value_block, n_rep)
                query_lane = query[lane : lane + 1]
                scores = (
                    torch.matmul(query_lane, key_exp.transpose(2, 3)) * scaling
                )
                if q_len > 1:
                    query_positions = torch.arange(
                        past_len,
                        total,
                        dtype=torch.long,
                        device=q_device,
                    ).unsqueeze(1)
                    key_positions = torch.arange(
                        block_start,
                        block_start + valid,
                        dtype=torch.long,
                        device=q_device,
                    ).unsqueeze(0)
                    causal_mask = key_positions > query_positions
                    scores = scores.masked_fill(causal_mask, float("-inf"))
                score_blocks.append(scores)
                block_slices.append((block_start, valid, value_exp))
                block_start += valid
                remaining -= valid
            if remaining != 0:
                raise RuntimeError(
                    f"paged block table lane {lane} does not cover layer "
                    f"{layer_idx} length {total}"
                )
            all_scores = torch.cat(score_blocks, dim=-1)
            probs = F.softmax(all_scores, dim=-1, dtype=torch.float32).to(
                query.dtype
            )
            if training and dropout > 0:
                probs = F.dropout(probs, p=dropout, training=True)
            output = torch.zeros(
                (1, num_q_heads, q_len, head_dim),
                dtype=torch.float32,
                device=q_device,
            )
            for start_pos, valid, value_exp in block_slices:
                end_pos = start_pos + valid
                block_probs = probs[..., start_pos:end_pos].to(torch.float32)
                block_values = value_exp.to(torch.float32)
                output = output + torch.matmul(block_probs, block_values)
            outputs.append(output.to(query.dtype))
        return torch.cat(outputs, dim=0)

    def reset(self) -> None:
        if self._tables:
            for table in self._tables:
                for block_id in table:
                    self.manager.release(block_id)
        self._tables = []
        self._layer_lengths = {}
        self._batch_size = 0

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._tables:
            for table in self._tables:
                for block_id in table:
                    self.manager.release(block_id)
        self._tables = []
        self._layer_lengths = {}
        self._batch_size = 0

    def snapshot(self) -> PagedCacheSnapshot:
        if self._released:
            raise RuntimeError("cannot snapshot a released paged cache")
        lengths = set(self._layer_lengths.values())
        if len(lengths) > 1:
            raise RuntimeError(
                "cannot snapshot paged cache with inconsistent layer lengths"
            )
        tables = tuple(tuple(table) for table in self._tables)
        for table in tables:
            for block_id in table:
                self.manager.retain(block_id)
        return PagedCacheSnapshot(
            manager=self.manager,
            tables=tables,
            layer_lengths=self._layer_lengths,
            seq_len=next(iter(lengths), 0),
        )

    def restore(self, snapshot: PagedCacheSnapshot) -> PagedKVCache:
        if not isinstance(snapshot, PagedCacheSnapshot):
            raise TypeError(
                f"expected PagedCacheSnapshot, got {type(snapshot).__name__}"
            )
        if snapshot.manager is not self.manager:
            raise ValueError(
                "cannot restore paged snapshot from a different block manager"
            )
        return snapshot.restore()

    def __del__(self) -> None:  # pragma: no cover - safety net for leaks
        with contextlib.suppress(Exception):
            self.release()


__all__ = ["PagedBlockManager", "PagedCacheSnapshot", "PagedKVCache"]
