"""Token-ID radix tree prefix cache with LRU eviction and lease refcounts.

The tree is keyed exclusively by integer token IDs, never raw prompt strings.
Each cached entry owns an opaque immutable state snapshot (for Nerona models a
:class:`engine.cache.state.StateSnapshot`).  Lookups acquire a lease; entry
eviction never releases a snapshot while an active lease still holds it.
"""
from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.cache.base import PrefixCache, PrefixCacheMatch


def _normalize_tokens(token_ids: Sequence[int], *, allow_empty: bool) -> tuple[int, ...]:
    if isinstance(token_ids, (str, bytes, bytearray)):
        raise TypeError("radix cache keys must be token ID sequences, not strings")
    if not isinstance(token_ids, Sequence):
        # Accept one-shot iterables such as generators while still rejecting str.
        if hasattr(token_ids, "__iter__"):
            token_ids = list(token_ids)
        else:
            raise TypeError("token_ids must be a sequence of integers")
    tokens: list[int] = []
    for token in token_ids:
        if isinstance(token, bool):
            raise TypeError("token IDs must be integers, not bool")
        try:
            value = operator.index(token)
        except TypeError as exc:
            raise TypeError(
                f"token IDs must be integers, got {type(token).__name__}"
            ) from exc
        if value < 0:
            raise ValueError(f"token IDs must be >= 0, got {value}")
        tokens.append(int(value))
    if not tokens and not allow_empty:
        raise ValueError("token_ids must not be empty")
    return tuple(tokens)


def _release_state(state: Any) -> None:
    if state is None:
        return
    release = getattr(state, "release", None)
    if callable(release):
        release()


class _SnapshotEntry:
    """Ownership record around one cached opaque state snapshot."""

    __slots__ = ("cached", "holders", "last_access", "path_len", "released", "state")

    def __init__(self, state: Any, path_len: int, last_access: int) -> None:
        self.state = state
        self.path_len = path_len
        self.holders = 0
        self.cached = True
        self.released = False
        self.last_access = last_access

    def acquire(self) -> None:
        if self.released:
            raise RuntimeError("cannot acquire a released radix snapshot")
        self.holders += 1

    def release_holder(self) -> None:
        if self.holders <= 0:
            raise RuntimeError("radix snapshot lease released too many times")
        self.holders -= 1
        self._release_if_needed()

    def detach(self) -> None:
        self.cached = False
        self._release_if_needed()

    def _release_if_needed(self) -> None:
        if not self.cached and self.holders == 0 and not self.released:
            self.released = True
            state = self.state
            self.state = None
            _release_state(state)


@dataclass
class _RadixNode:
    tokens: tuple[int, ...]
    path_len: int
    parent: _RadixNode | None = None
    parent_key: int | None = None
    children: dict[int, _RadixNode] = field(default_factory=dict)
    entry: _SnapshotEntry | None = None
    last_access: int = 0


class _RadixLease:
    __slots__ = ("_released", "cache", "entry")

    def __init__(self, cache: RadixPrefixCache, entry: _SnapshotEntry) -> None:
        self.cache = cache
        self.entry = entry
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self.entry.release_holder()
        self.cache._active_leases -= 1


class RadixPrefixCache(PrefixCache):
    """Compressed token-ID radix tree with LRU eviction."""

    def __init__(
        self,
        capacity: int,
        *,
        policy: str = "lru",
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("radix cache capacity must be an integer")
        if capacity <= 0:
            raise ValueError("radix cache capacity must be > 0")
        if policy != "lru":
            raise ValueError(f"unsupported radix cache eviction policy: {policy!r}")
        self._capacity = capacity
        self.policy = policy
        self._root = _RadixNode(tokens=(), path_len=0)
        self._access_counter = 0
        self._cached_tokens = 0
        self._cached_entries = 0
        self._node_count = 1
        self._active_leases = 0
        self._lookups = 0
        self._hits = 0
        self._misses = 0
        self._tokens_reused = 0
        self._inserts = 0
        self._inserts_replaced = 0
        self._inserts_rejected = 0
        self._evictions = 0
        self._evicted_tokens = 0
        self._invalidations = 0
        self._invalidated_tokens = 0
        self._clears = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def _tick(self) -> int:
        self._access_counter += 1
        return self._access_counter

    @staticmethod
    def _common_prefix_len(a: tuple[int, ...], b: tuple[int, ...]) -> int:
        limit = min(len(a), len(b))
        index = 0
        while index < limit and a[index] == b[index]:
            index += 1
        return index

    def _new_node(
        self,
        tokens: tuple[int, ...],
        path_len: int,
        parent: _RadixNode,
        parent_key: int,
    ) -> _RadixNode:
        node = _RadixNode(
            tokens=tokens,
            path_len=path_len,
            parent=parent,
            parent_key=parent_key,
            last_access=self._tick(),
        )
        parent.children[parent_key] = node
        self._node_count += 1
        return node

    def _split_child(
        self,
        parent: _RadixNode,
        child: _RadixNode,
        split_at: int,
    ) -> _RadixNode:
        """Split ``child`` at ``split_at`` tokens into an intermediate node."""
        first, rest = child.tokens[:split_at], child.tokens[split_at:]
        mid_tokens = first
        mid_path_len = parent.path_len + len(mid_tokens)
        mid = _RadixNode(
            tokens=mid_tokens,
            path_len=mid_path_len,
            parent=parent,
            parent_key=child.parent_key,
            last_access=self._tick(),
        )
        parent.children[child.parent_key] = mid
        self._node_count += 1
        # Re-parent child below the split node; total path length is unchanged.
        child.tokens = rest
        child.parent = mid
        child.parent_key = rest[0]
        mid.children[rest[0]] = child
        return mid

    def _find_node_exact(
        self, tokens: tuple[int, ...]
    ) -> tuple[_RadixNode | None, list[_RadixNode]]:
        node = self._root
        path = [node]
        pos = 0
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                return None, path
            match = self._common_prefix_len(child.tokens, tokens[pos:])
            if match != len(child.tokens):
                return None, path
            pos += match
            node = child
            path.append(node)
        return node, path

    def lookup(self, token_ids: Sequence[int]) -> PrefixCacheMatch | None:
        tokens = _normalize_tokens(token_ids, allow_empty=True)
        self._lookups += 1
        if not tokens:
            self._misses += 1
            return None
        node = self._root
        pos = 0
        best: _RadixNode | None = None
        best_access: list[_RadixNode] = []
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                break
            remaining = tokens[pos:]
            match = self._common_prefix_len(child.tokens, remaining)
            if match == 0:
                break
            if match == len(child.tokens):
                pos += match
                node = child
                if child.entry is not None and child.entry.cached:
                    best = child
                    best_access.append(child)
                    child.last_access = self._tick()
                    child.entry.last_access = child.last_access
                if pos == len(tokens):
                    break
                continue
            # Query ends inside an edge or diverges: no snapshot exists inside
            # an uncompressed edge, so traversal stops.
            break
        if best is None or best.entry is None:
            self._misses += 1
            return None
        entry = best.entry
        entry.acquire()
        self._active_leases += 1
        self._hits += 1
        self._tokens_reused += best.path_len
        self._touch_path(tokens[: best.path_len])
        return PrefixCacheMatch(
            matched_tokens=best.path_len,
            state=entry.state,
            lease=_RadixLease(self, entry),
        )

    def _touch_path(self, tokens: tuple[int, ...]) -> None:
        node = self._root
        pos = 0
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                return
            match = self._common_prefix_len(child.tokens, tokens[pos:])
            if match != len(child.tokens):
                return
            pos += match
            node = child
            if node.entry is not None and node.entry.cached:
                node.last_access = self._tick()
                node.entry.last_access = node.last_access

    def _prune_if_empty(
        self,
        node: _RadixNode,
        *,
        protected: _RadixNode | None = None,
    ) -> None:
        while node is not self._root:
            if node is protected:
                return
            if node.entry is not None or node.children:
                return
            parent = node.parent
            if parent is None or node.parent_key is None:
                return
            existing = parent.children.get(node.parent_key)
            if existing is node:
                del parent.children[node.parent_key]
                self._node_count -= 1
            node = parent

    def _detach_entry(
        self,
        node: _RadixNode,
        *,
        count_as: str,
    ) -> bool:
        entry = node.entry
        if entry is None:
            return False
        node.entry = None
        if entry.cached:
            self._cached_tokens -= entry.path_len
            self._cached_entries -= 1
        if count_as == "evict":
            self._evictions += 1
            self._evicted_tokens += entry.path_len
        elif count_as == "invalidate":
            self._invalidations += 1
            self._invalidated_tokens += entry.path_len
        entry.detach()
        return True

    def _iter_entries(self):
        stack = [self._root]
        while stack:
            node = stack.pop()
            if node.entry is not None and node.entry.cached:
                yield node
            stack.extend(node.children.values())

    def _evict_until(
        self,
        needed: int,
        *,
        protected: _RadixNode | None = None,
    ) -> None:
        if self._cached_tokens + needed <= self._capacity:
            return
        candidates = [
            node
            for node in self._iter_entries()
            if node.entry is not None and node.entry.holders == 0
        ]
        candidates.sort(key=lambda item: (item.last_access, item.path_len))
        for node in candidates:
            if self._cached_tokens + needed <= self._capacity:
                break
            if node.entry is None:
                continue
            self._detach_entry(node, count_as="evict")
            self._prune_if_empty(node, protected=protected)

    def insert(self, token_ids: Sequence[int], state: Any) -> bool:
        tokens = _normalize_tokens(token_ids, allow_empty=False)
        if state is None:
            raise ValueError("radix cache state snapshot must not be None")
        length = len(tokens)
        if length > self._capacity:
            self._inserts_rejected += 1
            return False

        # Locate or create the exact token path before deciding capacity, since
        # replacing an existing entry frees its old weight.
        node = self._root
        pos = 0
        target: _RadixNode | None = None
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            remaining = tokens[pos:]
            if child is None:
                target = self._new_node(
                    remaining,
                    node.path_len + len(remaining),
                    node,
                    remaining[0],
                )
                pos = len(tokens)
                break
            match = self._common_prefix_len(child.tokens, remaining)
            if match == len(child.tokens) and match <= len(remaining):
                pos += match
                node = child
                if pos == len(tokens):
                    target = node
                    break
                continue
            # Divergence or query ending inside the edge requires a split.
            if match == 0:
                self._inserts_rejected += 1
                return False
            mid = self._split_child(node, child, match)
            pos += match
            if pos == len(tokens):
                target = mid
                break
            rem = tokens[pos:]
            target = self._new_node(rem, mid.path_len + len(rem), mid, rem[0])
            pos = len(tokens)
            break
        if target is None:
            self._inserts_rejected += 1
            return False

        if target.entry is not None:
            self._detach_entry(target, count_as="replace")
            self._inserts_replaced += 1

        self._evict_until(length, protected=target)
        if self._cached_tokens + length > self._capacity:
            self._inserts_rejected += 1
            self._prune_if_empty(target)
            return False

        access = self._tick()
        target.entry = _SnapshotEntry(state=state, path_len=target.path_len, last_access=access)
        target.last_access = access
        self._cached_tokens += target.path_len
        self._cached_entries += 1
        self._inserts += 1
        path = self._find_node_exact(tokens)[1]
        for path_node in path:
            if path_node.entry is not None and path_node.entry.cached:
                path_node.last_access = access
                path_node.entry.last_access = access
        return True

    def release(self, match: PrefixCacheMatch) -> None:
        lease = getattr(match, "lease", None)
        if lease is None:
            return
        release_fn = getattr(lease, "release", None)
        if not callable(release_fn):
            raise TypeError("radix cache match lease is invalid")
        release_fn()

    def clear(self) -> None:
        self._clears += 1
        nodes = list(self._iter_all_nodes())
        for node in nodes:
            if node.entry is not None:
                self._detach_entry(node, count_as="none")
        root = self._root
        root.children.clear()
        root.entry = None
        self._cached_tokens = 0
        self._cached_entries = 0
        self._node_count = 1

    def _iter_all_nodes(self):
        stack = [self._root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    def invalidate(self, token_ids: Sequence[int] | None = None) -> int:
        if token_ids is None:
            before_entries = self._cached_entries
            before_tokens = self._cached_tokens
            self.clear()
            self._invalidations += before_entries
            self._invalidated_tokens += before_tokens
            return before_entries
        tokens = _normalize_tokens(token_ids, allow_empty=True)
        if not tokens:
            before_entries = self._cached_entries
            before_tokens = self._cached_tokens
            self.clear()
            self._invalidations += before_entries
            self._invalidated_tokens += before_tokens
            return before_entries
        node = self._root
        pos = 0
        subtree_root: _RadixNode | None = None
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                return 0
            match = self._common_prefix_len(child.tokens, tokens[pos:])
            if match == len(child.tokens):
                pos += match
                node = child
                if pos == len(tokens):
                    subtree_root = node
                    break
                continue
            if match == len(tokens) - pos:
                # Invalidation prefix ends inside this edge; child subtree
                # entries all start with the prefix.
                subtree_root = child
                break
            return 0
        if subtree_root is None:
            return 0
        removed = 0
        stack = [subtree_root]
        nodes: list[_RadixNode] = []
        while stack:
            item = stack.pop()
            nodes.append(item)
            stack.extend(item.children.values())
        for item in nodes:
            if item.entry is not None:
                self._detach_entry(item, count_as="invalidate")
                removed += 1
        parent = subtree_root.parent
        if parent is None:
            return removed
        parent.children.pop(subtree_root.parent_key, None)
        self._node_count -= len(nodes)
        self._prune_if_empty(parent)
        return removed

    def stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "capacity": self._capacity,
            "cached_tokens": self._cached_tokens,
            "cached_entries": self._cached_entries,
            "tree_nodes": self._node_count,
            "active_leases": self._active_leases,
            "lookups": self._lookups,
            "hits": self._hits,
            "misses": self._misses,
            "tokens_reused": self._tokens_reused,
            "inserts": self._inserts,
            "inserts_replaced": self._inserts_replaced,
            "inserts_rejected": self._inserts_rejected,
            "evictions": self._evictions,
            "evicted_tokens": self._evicted_tokens,
            "invalidations": self._invalidations,
            "invalidated_tokens": self._invalidated_tokens,
            "clears": self._clears,
        }


__all__ = ["RadixPrefixCache"]
