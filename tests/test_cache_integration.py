from __future__ import annotations

import pytest
import torch

from engine.cache.runtime import CacheConfig, CacheRuntime
from engine.cache.state import release_state
from engine.generation import generate, generate_stream
from tests._support import (
    TinyTokenizer,
    make_lfm,
    make_moe,
    make_qwen,
)

MODEL_FACTORIES = [
    pytest.param(make_lfm, id="lfm25"),
    pytest.param(make_moe, id="huihui-moe"),
    pytest.param(make_qwen, id="qwen35"),
]

ALL_MODES = [
    pytest.param(False, False, id="off-off"),
    pytest.param(True, False, id="paged-only"),
    pytest.param(False, True, id="radix-only"),
    pytest.param(True, True, id="paged-radix"),
]


def _config(paged: bool, radix: bool, *, block_size: int = 4) -> CacheConfig:
    return CacheConfig(
        enable_paged_attention=paged,
        enable_radix_attention=radix,
        block_size=block_size,
        radix_cache_capacity=64,
    )


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
@pytest.mark.parametrize(("paged", "radix"), ALL_MODES)
def test_all_four_cache_modes_match_baseline_logits_and_tokens(
    model_factory, paged, radix
):
    prompt_ids = (1, 2, 3, 4, 5)
    tokenizer = TinyTokenizer(prompt_ids=prompt_ids)
    baseline_model = model_factory(seed=12)
    mode_model = model_factory(seed=12)
    runtime = CacheRuntime(_config(paged, radix, block_size=3))
    runtime.attach(mode_model)

    try:
        with torch.inference_mode():
            base_logits, base_state = baseline_model.nerona_step(
                torch.tensor([list(prompt_ids)]), state=None
            )
            mode_logits, mode_state = mode_model.nerona_step(
                torch.tensor([list(prompt_ids)]), state=None
            )
            try:
                # Float32 attention accumulation order across blocks can differ
                # in the last bits; tolerances are tight but non-zero.
                torch.testing.assert_close(
                    mode_logits, base_logits, atol=1e-4, rtol=1e-4
                )
            finally:
                release_state(base_state)
                release_state(mode_state)

        expected = generate(
            baseline_model,
            tokenizer,
            "ignored",
            max_new_tokens=4,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
        )
        actual = generate(
            mode_model,
            tokenizer,
            "ignored",
            max_new_tokens=4,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        assert actual.token_ids == expected.token_ids
        assert actual.text == expected.text
        assert actual.finish_reason == expected.finish_reason

        stream = generate_stream(
            mode_model,
            tokenizer,
            "ignored",
            max_new_tokens=4,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        chunks = list(stream)
        assert stream.result is not None
        assert stream.result.token_ids == expected.token_ids
        assert "".join(chunks) == expected.text

        if radix:
            # The second identical request is a full prefix hit.
            again = generate(
                mode_model,
                tokenizer,
                "ignored",
                max_new_tokens=4,
                temperature=0.0,
                eos_token_id=None,
                device="cpu",
                cache_runtime=runtime,
            )
            assert again.token_ids == expected.token_ids
            stats = runtime.stats()
            assert stats["radix"]["hits"] >= 1
            assert stats["generation"]["radix_full_hits"] >= 1
            assert stats["generation"]["reused_prefix_tokens"] >= len(
                prompt_ids
            )
    finally:
        runtime.close()
    assert runtime.block_manager is None or runtime.block_manager.active_blocks == 0


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
@pytest.mark.parametrize("paged", [False, True], ids=["contiguous", "paged"])
def test_radix_prefix_reuse_skips_cached_prefill_without_recompute(
    model_factory, paged
):
    model = model_factory(seed=17)
    runtime = CacheRuntime(
        CacheConfig(
            enable_paged_attention=paged,
            enable_radix_attention=True,
            block_size=3,
            radix_cache_capacity=128,
        )
    )
    runtime.attach(model)

    forwarded: list[list[int]] = []
    original_forward = model.model.forward

    def counting_forward(input_ids, state=None, last_only=False):
        forwarded.append([int(item) for item in input_ids[0].tolist()])
        return original_forward(input_ids, state=state, last_only=last_only)

    model.model.forward = counting_forward
    try:
        prompt = (1, 2, 3, 4, 5)
        tokenizer = TinyTokenizer(prompt_ids=prompt)
        first = generate(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=2,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        # First prefill forwards all prompt tokens plus one decode token.
        assert forwarded[0] == list(prompt)
        assert sum(len(ids) for ids in forwarded) == len(prompt) + 1
        stats_first = runtime.stats()["generation"]
        assert stats_first["radix_misses"] == 1
        assert stats_first["reused_prefix_tokens"] == 0
        assert stats_first["prefill_tokens_computed"] == len(prompt)

        # Full prompt repeat must not forward any prompt tokens at all.
        forwarded.clear()
        second = generate(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=2,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        assert second.token_ids == first.token_ids
        assert forwarded == [[first.token_ids[0]]]
        stats_second = runtime.stats()["generation"]
        assert stats_second["radix_full_hits"] == 1
        assert stats_second["reused_prefix_tokens"] == len(prompt)
        assert stats_second["prefill_tokens_computed"] == len(prompt)

        # A longer prompt reuses the cached prefix and forwards only its suffix.
        forwarded.clear()
        extended_prompt = (1, 2, 3, 4, 5, 6, 7)
        extended = generate(
            model,
            TinyTokenizer(prompt_ids=extended_prompt),
            "ignored",
            max_new_tokens=2,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        assert forwarded[0] == [6, 7]
        assert sum(len(ids) for ids in forwarded) == 2 + 1

        baseline = model_factory(seed=17)
        expected = generate(
            baseline,
            TinyTokenizer(prompt_ids=extended_prompt),
            "ignored",
            max_new_tokens=2,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
        )
        assert extended.token_ids == expected.token_ids
        stats_third = runtime.stats()
        assert stats_third["generation"]["radix_suffix_hits"] == 1
        assert stats_third["generation"]["reused_prefix_tokens"] == (
            2 * len(prompt)
        )
        assert stats_third["generation"]["prefill_tokens_computed"] == (
            len(prompt) + 2
        )
        assert stats_third["radix"]["inserts"] == 2
        assert stats_third["radix"]["tokens_reused"] == 2 * len(prompt)
    finally:
        runtime.close()


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
@pytest.mark.parametrize(("paged", "radix"), ALL_MODES)
def test_cache_lifecycle_cleanup_stream_close_and_generation_errors(
    model_factory, paged, radix
):
    model = model_factory(seed=19)
    runtime = CacheRuntime(_config(paged, radix, block_size=2))
    runtime.attach(model)
    tokenizer = TinyTokenizer(prompt_ids=(2, 4, 6, 8))
    try:
        generate(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=3,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        if paged and not radix:
            assert runtime.block_manager.active_blocks == 0

        stream = generate_stream(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=5,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        next(stream)
        stream.close()
        stream.close()
        if paged and not radix:
            assert runtime.block_manager.active_blocks == 0
        assert runtime.radix_cache is None or (
            runtime.radix_cache.stats()["active_leases"] == 0
        )

        original_step = model.nerona_step
        calls = {"count": 0}

        def failing_step(input_ids, state=None):
            calls["count"] += 1
            if calls["count"] > 1:
                raise RuntimeError("injected decode failure")
            return original_step(input_ids, state=state)

        model.nerona_step = failing_step
        with pytest.raises(RuntimeError, match="injected decode failure"):
            generate(
                model,
                tokenizer,
                "ignored",
                max_new_tokens=4,
                temperature=0.0,
                eos_token_id=None,
                device="cpu",
                cache_runtime=runtime,
            )
        model.nerona_step = original_step
        if paged and not radix:
            assert runtime.block_manager.active_blocks == 0
        assert runtime.radix_cache is None or (
            runtime.radix_cache.stats()["active_leases"] == 0
        )
    finally:
        runtime.close()
    assert runtime.closed
    if runtime.block_manager is not None:
        runtime.block_manager.assert_empty()


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
def test_no_cache_mode_with_paged_runtime_releases_temporary_states(
    model_factory,
):
    model = model_factory(seed=23)
    runtime = CacheRuntime(
        CacheConfig(enable_paged_attention=True, block_size=2)
    )
    runtime.attach(model)
    tokenizer = TinyTokenizer(prompt_ids=(1, 3, 5))
    try:
        result = generate(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=3,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            use_cache=False,
            cache_runtime=runtime,
        )
        assert result.generated_tokens == 3
        assert runtime.block_manager.active_blocks == 0
    finally:
        runtime.close()
    runtime.block_manager.assert_empty()


def test_runtime_requires_compatible_model_and_rejects_attach_conflicts():
    model = make_lfm(seed=1)
    runtime = CacheRuntime(CacheConfig())
    other = CacheRuntime(CacheConfig(enable_paged_attention=True))
    runtime.attach(model)
    runtime.attach(model)  # idempotent
    with pytest.raises(RuntimeError):
        other.attach(model)
    runtime.detach()
    other.attach(model)
    other.detach()
    runtime.close()
    with pytest.raises(RuntimeError):
        runtime.attach(model)
    with pytest.raises(TypeError):
        CacheRuntime("bad")  # type: ignore[arg-type]


def test_combined_paged_radix_eviction_respects_active_lease_and_cow():
    model = make_lfm(seed=31)
    runtime = CacheRuntime(
        CacheConfig(
            enable_paged_attention=True,
            enable_radix_attention=True,
            block_size=3,
            radix_cache_capacity=5,
        )
    )
    runtime.attach(model)
    tokenizer_a = TinyTokenizer(prompt_ids=(1, 2, 3, 4, 5))
    tokenizer_b = TinyTokenizer(prompt_ids=(6, 7, 8, 9, 10))
    generated: list[list[int]] = []

    def run(tokenizer):
        result = generate(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=2,
            temperature=0.0,
            eos_token_id=None,
            device="cpu",
            cache_runtime=runtime,
        )
        generated.append(list(result.token_ids))
        return result

    try:
        run(tokenizer_a)
        manager = runtime.block_manager
        assert manager is not None
        assert runtime.radix_cache is not None
        assert manager.active_blocks > 0  # blocks retained by radix snapshot
        assert runtime.stats()["radix"]["cached_tokens"] == 5

        lease = runtime.lookup_prefix((1, 2, 3, 4, 5))
        assert lease is not None
        assert runtime.stats()["radix"]["active_leases"] == 1

        # Capacity is full and entry A is leased: B must still generate but its
        # snapshot cannot evict A or release A's paged blocks.
        run(tokenizer_b)
        mid = runtime.stats()
        assert mid["radix"]["cached_tokens"] == 5
        assert mid["radix"]["inserts_rejected"] == 1
        assert mid["radix"]["evictions"] == 0
        assert manager.active_blocks > 0

        runtime.release_match(lease)
        assert runtime.stats()["radix"]["active_leases"] == 0

        # Once the lease is returned, B evicts A and B's repeat is a full hit.
        run(tokenizer_b)
        after_insert = runtime.stats()
        assert after_insert["radix"]["evictions"] >= 1
        assert after_insert["radix"]["cached_tokens"] == 5
        assert after_insert["radix"]["cached_entries"] == 1
        assert after_insert["generation"]["radix_full_hits"] == 0

        run(tokenizer_b)
        after_repeat = runtime.stats()
        assert after_repeat["generation"]["radix_full_hits"] == 1
        assert after_repeat["generation"]["reused_prefix_tokens"] >= 5
        assert after_repeat["paged"]["cow_copies"] > 0
        assert after_repeat["paged"]["reused_blocks"] > 0
        assert generated[1] == generated[2] == generated[3]
        # A and B have different prompt token IDs, so they need not generate
        # the same tokens; each sequence must match its own baseline output.
        assert generated[0] != generated[1]
    finally:
        runtime.close()
    assert runtime.closed
    final = runtime.stats()
    assert final["paged"]["active_blocks"] == 0
    assert final["radix"]["cached_tokens"] == 0
    assert final["radix"]["active_leases"] == 0
    runtime.block_manager.assert_empty()
