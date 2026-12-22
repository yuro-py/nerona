from __future__ import annotations

import pytest
import torch

from engine.cache.attention import dense_causal_attention
from engine.cache.block_manager import PagedBlockManager
from engine.cache.contiguous import ContiguousKVCache
from engine.cache.paged import PagedKVCache
from engine.cache.radix import RadixPrefixCache
from engine.cache.runtime import CacheConfig


class _FakeState:
    def __init__(self, name: str, log: list[str] | None = None) -> None:
        self.name = name
        self.log = log if log is not None else []
        self.released = False

    def release(self) -> None:
        assert not self.released, f"{self.name} released twice"
        self.released = True
        self.log.append(self.name)


def test_cache_config_defaults_and_validation():
    cfg = CacheConfig()
    assert cfg.enable_paged_attention is False
    assert cfg.enable_radix_attention is False
    assert cfg.block_size == 16
    assert cfg.radix_cache_capacity > 0
    assert cfg.radix_eviction_policy == "lru"
    assert cfg.mode == "contiguous+no-radix"
    assert cfg.to_dict() == {
        "enable_paged_attention": False,
        "enable_radix_attention": False,
        "block_size": 16,
        "radix_cache_capacity": cfg.radix_cache_capacity,
        "radix_eviction_policy": "lru",
    }

    both = CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=True,
        block_size=4,
        radix_cache_capacity=128,
    )
    assert both.mode == "paged+radix"
    assert CacheConfig.from_mapping(both.to_dict()) == both
    with pytest.raises(TypeError):
        CacheConfig.from_mapping([])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        CacheConfig(enable_paged_attention=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CacheConfig(block_size=True)
    with pytest.raises(ValueError):
        CacheConfig(block_size=0)
    with pytest.raises(ValueError):
        CacheConfig(radix_cache_capacity=-1)
    with pytest.raises(ValueError):
        CacheConfig(radix_eviction_policy="fifo")


def test_block_manager_allocate_release_reuse_and_exhaustion():
    manager = PagedBlockManager(block_size=4, max_blocks=2)
    b0 = manager.allocate()
    b1 = manager.allocate()
    assert (b0, b1) == (0, 1)
    assert manager.active_blocks == 2
    with pytest.raises(RuntimeError, match="exhausted"):
        manager.allocate()

    manager.retain(b0)
    assert manager.refcount(b0) == 2
    manager.release(b0)
    assert manager.refcount(b0) == 1
    manager.release(b0)
    manager.release(b1)
    assert manager.active_blocks == 0
    assert manager.free_blocks == 2

    reused = manager.allocate()
    assert reused in (b0, b1)
    assert manager.refcount(reused) == 1
    stats = manager.stats()
    assert stats["reused_blocks"] == 1
    assert stats["freed_blocks"] == 2
    assert stats["peak_active_blocks"] == 2

    manager.release(reused)
    manager.assert_empty()
    with pytest.raises(ValueError):
        manager.retain(99)
    with pytest.raises(ValueError):
        manager.release(99)
    with pytest.raises(TypeError):
        PagedBlockManager(block_size=True)
    with pytest.raises(ValueError):
        PagedBlockManager(block_size=0)


def _dense_expected(query, key, value, *, scaling, past_len):
    return dense_causal_attention(
        query, key, value, scaling=scaling, past_len=past_len
    )


@pytest.mark.parametrize("num_kv_heads,num_q_heads", [(2, 4), (1, 4)])
@pytest.mark.parametrize("block_size", [1, 2, 3, 5])
def test_paged_attention_matches_dense_with_gqa_mqa_and_partial_blocks(
    num_kv_heads, num_q_heads, block_size
):
    torch.manual_seed(0)
    manager = PagedBlockManager(block_size=block_size)
    cache = PagedKVCache(manager)
    batch, seq1, seq2, head_dim = 2, 5, 3, 4
    scaling = head_dim**-0.5
    q1 = torch.randn(batch, num_q_heads, seq1, head_dim)
    k1 = torch.randn(batch, num_kv_heads, seq1, head_dim)
    v1 = torch.randn(batch, num_kv_heads, seq1, head_dim)
    expected1 = _dense_expected(q1, k1, v1, scaling=scaling, past_len=0)
    out1 = cache.attend(0, q1, k1, v1, scaling=scaling)
    torch.testing.assert_close(out1, expected1, atol=1e-6, rtol=1e-6)
    assert cache.seq_len == seq1
    assert len(cache.block_tables[0]) == (seq1 + block_size - 1) // block_size

    q2 = torch.randn(batch, num_q_heads, seq2, head_dim)
    k2 = torch.randn(batch, num_kv_heads, seq2, head_dim)
    v2 = torch.randn(batch, num_kv_heads, seq2, head_dim)
    expected2 = _dense_expected(
        q2,
        torch.cat([k1, k2], dim=2),
        torch.cat([v1, v2], dim=2),
        scaling=scaling,
        past_len=seq1,
    )
    out2 = cache.attend(0, q2, k2, v2, scaling=scaling)
    torch.testing.assert_close(out2, expected2, atol=1e-6, rtol=1e-6)
    materialized_k, materialized_v = cache.materialize(0)
    torch.testing.assert_close(materialized_k, torch.cat([k1, k2], dim=2))
    torch.testing.assert_close(materialized_v, torch.cat([v1, v2], dim=2))

    # Single-token decode uses all cached positions without a causal mask.
    q3 = torch.randn(batch, num_q_heads, 1, head_dim)
    k3 = torch.randn(batch, num_kv_heads, 1, head_dim)
    v3 = torch.randn(batch, num_kv_heads, 1, head_dim)
    expected3 = _dense_expected(
        q3,
        torch.cat([k1, k2, k3], dim=2),
        torch.cat([v1, v2, v3], dim=2),
        scaling=scaling,
        past_len=seq1 + seq2,
    )
    out3 = cache.attend(0, q3, k3, v3, scaling=scaling)
    torch.testing.assert_close(out3, expected3, atol=1e-6, rtol=1e-6)
    cache.release()
    manager.assert_empty()


def test_paged_snapshot_restore_shared_blocks_and_copy_on_write():
    torch.manual_seed(1)
    manager = PagedBlockManager(block_size=3)
    live = PagedKVCache(manager)
    scaling = 0.5
    q = torch.randn(1, 2, 4, 4)
    k = torch.randn(1, 1, 4, 4)
    v = torch.randn(1, 1, 4, 4)
    live.attend(0, q, k, v, scaling=scaling)
    before_tables = live.block_tables
    before_kv = live.materialize(0)
    assert manager.active_blocks == 2  # 4 tokens across blocks of 3

    snapshot = live.snapshot()
    restored = snapshot.restore()
    assert restored.block_tables == before_tables
    assert manager.refcount(before_tables[0][0]) == 3  # live + snapshot + restored
    restored_kv = restored.materialize(0)
    torch.testing.assert_close(restored_kv[0], before_kv[0])
    torch.testing.assert_close(restored_kv[1], before_kv[1])

    q2 = torch.randn(1, 2, 1, 4)
    k2 = torch.randn(1, 1, 1, 4)
    v2 = torch.randn(1, 1, 1, 4)
    restored.attend(0, q2, k2, v2, scaling=scaling)
    assert manager.stats()["cow_copies"] >= 1
    # The restored cache replaced the shared partial block instead of mutating it.
    assert restored.block_tables != before_tables
    live_kv = live.materialize(0)
    torch.testing.assert_close(live_kv[0], before_kv[0])
    torch.testing.assert_close(live_kv[1], before_kv[1])
    restored_full = restored.materialize(0)
    torch.testing.assert_close(restored_full[0], torch.cat([k, k2], dim=2))
    torch.testing.assert_close(restored_full[1], torch.cat([v, v2], dim=2))

    # A second restore still sees the original immutable snapshot.
    restored2 = snapshot.restore()
    torch.testing.assert_close(restored2.materialize(0)[0], k)
    restored2.release()
    restored.release()
    live.release()
    # Snapshot still owns its references until released explicitly.
    assert manager.active_blocks > 0
    snapshot.release()
    snapshot.release()  # idempotent
    manager.assert_empty()


def test_contiguous_cache_snapshot_shares_immutable_tensors():
    torch.manual_seed(2)
    cache = ContiguousKVCache()
    k = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 4)
    cache.update(0, k, v)
    snapshot = cache.snapshot()
    restored = snapshot.restore()
    torch.testing.assert_close(restored.materialize(0)[0], k)
    k2 = torch.randn(1, 2, 2, 4)
    v2 = torch.randn(1, 2, 2, 4)
    restored.update(0, k2, v2)
    torch.testing.assert_close(cache.materialize(0)[0], k)
    torch.testing.assert_close(
        restored.materialize(0)[0], torch.cat([k, k2], dim=2)
    )
    cache.release()
    restored.release()
    snapshot.release()


def test_radix_lookup_branching_longest_prefix_and_validation():
    cache = RadixPrefixCache(32)
    s_short = _FakeState("short")
    s_long = _FakeState("long")
    s_branch_a = _FakeState("branch-a")
    s_branch_b = _FakeState("branch-b")

    assert cache.insert([1, 2], s_short) is True
    assert cache.insert([1, 2, 3, 4], s_long) is True
    assert cache.insert([1, 2, 3, 4, 7], s_branch_a) is True
    assert cache.insert([1, 2, 3, 4, 8], s_branch_b) is True
    # Insert first token only branch to exercise splits at the root edge.
    match_exact_short = cache.lookup([1, 2])
    assert match_exact_short is not None
    assert match_exact_short.matched_tokens == 2
    cache.release(match_exact_short)

    match_short = cache.lookup([1, 2, 9])
    assert match_short is not None
    assert match_short.matched_tokens == 2
    assert match_short.state is s_short
    cache.release(match_short)

    match_long = cache.lookup([1, 2, 3, 4])
    assert match_long is not None and match_long.matched_tokens == 4
    assert match_long.state is s_long
    cache.release(match_long)

    match_a = cache.lookup([1, 2, 3, 4, 7, 99])
    assert match_a is not None and match_a.matched_tokens == 5
    assert match_a.state is s_branch_a
    cache.release(match_a)
    match_b = cache.lookup([1, 2, 3, 4, 8, 99])
    assert match_b is not None and match_b.state is s_branch_b
    cache.release(match_b)
    assert cache.lookup([1, 9]) is None

    stats = cache.stats()
    assert stats["cached_entries"] == 4
    assert stats["hits"] == 5
    assert stats["active_leases"] == 0

    with pytest.raises(TypeError):
        cache.lookup("not-token-ids")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cache.lookup(b"\x01\x02")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cache.insert([True, 1], _FakeState("bad"))
    with pytest.raises(TypeError):
        cache.insert([1, 2.5], _FakeState("bad"))  # type: ignore[list-item]
    with pytest.raises(ValueError):
        cache.insert([-1], _FakeState("bad"))
    with pytest.raises(ValueError):
        cache.insert([], _FakeState("bad"))
    with pytest.raises(ValueError):
        cache.insert([1], None)
    with pytest.raises(TypeError):
        RadixPrefixCache(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RadixPrefixCache(0)
    with pytest.raises(ValueError):
        RadixPrefixCache(4, policy="random")
    cache.clear()
    for state in (s_short, s_long, s_branch_a, s_branch_b):
        assert state.released


def test_radix_eviction_invalidation_and_active_lease_safety():
    log: list[str] = []
    cache = RadixPrefixCache(4, policy="lru")
    s_a = _FakeState("a", log)
    assert cache.insert([1, 2, 3, 4], s_a)

    lease = cache.lookup([1, 2, 3, 4])
    assert lease is not None
    assert cache.stats()["active_leases"] == 1

    # Capacity is full and the only entry is actively leased: insertion must
    # fail without releasing the active snapshot or evicting it.
    s_rejected = _FakeState("rejected", log)
    assert cache.insert([5, 6, 7, 8], s_rejected) is False
    assert s_rejected.released is False
    assert s_a.released is False
    assert cache.stats()["inserts_rejected"] == 1

    # Eviction detaches the cached entry immediately but defers releasing state
    # until the active lease is returned.
    s_b2 = _FakeState("b2", log)
    # Free capacity by invalidating nothing; first release the lease, then
    # insert B so it evicts LRU A.
    cache.release(lease)
    assert cache.insert([5, 6, 7, 8], s_b2)
    assert s_a.released is True
    assert s_b2.released is False
    assert cache.stats()["evictions"] == 1
    assert cache.lookup([1, 2, 3, 4]) is None

    # Now lease B, evict it via clearing while active, and verify deferred
    # release happens exactly on lease return.
    lease_b = cache.lookup([5, 6, 7, 8])
    assert lease_b is not None
    cache.clear()
    assert s_b2.released is False
    assert cache.stats()["active_leases"] == 1
    cache.release(lease_b)
    assert s_b2.released is True
    assert cache.stats()["active_leases"] == 0
    assert cache.stats()["cached_entries"] == 0

    # Invalidation removes matching subtree entries.
    cache = RadixPrefixCache(8)
    s_c = _FakeState("c", log)
    s_d = _FakeState("d", log)
    assert cache.insert([10, 11], s_c)
    assert cache.insert([10, 11, 12], s_d)
    removed = cache.invalidate([10, 11])
    assert removed == 2
    assert s_c.released and s_d.released
    assert cache.lookup([10, 11]) is None
    assert cache.invalidate([99]) == 0
    assert cache.stats()["tree_nodes"] == 1

    # Invalidating both branches prunes the now-empty shared branch node and
    # reports total invalidated tokens.
    cache = RadixPrefixCache(16)
    s_e = _FakeState("e", log)
    s_f = _FakeState("f", log)
    assert cache.insert([1, 2, 3, 4], s_e)
    assert cache.insert([1, 2, 5, 6], s_f)
    assert cache.stats()["tree_nodes"] == 4
    assert cache.invalidate([1, 2, 3]) == 1
    assert cache.stats()["tree_nodes"] == 3
    assert cache.invalidate([1, 2, 5]) == 1
    assert cache.stats()["tree_nodes"] == 1
    assert cache.stats()["invalidated_tokens"] == 8
    cache.clear()
    assert cache.stats()["active_leases"] == 0


def test_radix_eviction_preserves_target_path_when_inserting_shorter_prefix():
    log: list[str] = []
    cache = RadixPrefixCache(4)
    s_long = _FakeState("long", log)
    s_short = _FakeState("short", log)
    assert cache.insert([1, 2, 3], s_long)
    lease = cache.lookup([1, 2, 3])
    assert lease is not None
    cache.release(lease)

    # Inserting [1, 2] targets the intermediate node on [1, 2, 3]'s path.
    # Evicting the longer entry must not prune that node out of the tree.
    assert cache.insert([1, 2], s_short)
    assert s_long.released
    assert cache.stats()["evictions"] == 1
    assert cache.stats()["cached_entries"] == 1
    match = cache.lookup([1, 2, 9])
    assert match is not None
    assert match.matched_tokens == 2
    assert match.state is s_short
    cache.release(match)
    cache.clear()
    assert s_short.released
