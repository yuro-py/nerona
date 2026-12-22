from __future__ import annotations

import pytest
import torch

from engine.generation import generate, generate_stream
from tests._support import (
    TinyTokenizer,
    greedy_rollout,
    make_lfm,
    make_moe,
    make_qwen,
)

MODEL_FACTORIES = [
    pytest.param(make_lfm, id="lfm25"),
    pytest.param(make_moe, id="huihui-moe"),
    pytest.param(make_qwen, id="qwen35"),
]


class _ForcedTokenModel:
    """Force a deterministic token sequence while keeping the real model cache."""

    def __init__(self, model, tokens: list[int]):
        self.model = model
        self.tokens = tokens
        self.calls = 0

    def parameters(self):
        return self.model.parameters()

    def nerona_step(self, input_ids, state=None):
        logits, state = self.model.nerona_step(input_ids, state=state)
        token = self.tokens[min(self.calls, len(self.tokens) - 1)]
        self.calls += 1
        forced = torch.full_like(logits, -1000.0)
        forced[..., token] = 1000.0
        return forced, state


class _RankedTokenModel:
    """Give chosen tokens fixed logits scores to test sampling suppression."""

    def __init__(self, model, rankings: list[list[tuple[int, float]]]):
        self.model = model
        self.rankings = rankings
        self.calls = 0

    def parameters(self):
        return self.model.parameters()

    def nerona_step(self, input_ids, state=None):
        logits, state = self.model.nerona_step(input_ids, state=state)
        ranking = self.rankings[min(self.calls, len(self.rankings) - 1)]
        self.calls += 1
        forced = torch.full_like(logits, -1000.0)
        for token_id, score in ranking:
            forced[..., token_id] = score
        return forced, state


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
def test_generate_and_stream_match_manual_greedy(model_factory):
    model = model_factory(seed=3)
    tokenizer = TinyTokenizer(prompt_ids=(1, 2, 3))
    expected_tokens = greedy_rollout(model, torch.tensor([[1, 2, 3]]), steps=4)

    result = generate(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=4,
        temperature=0.0,
        eos_token_id=None,
        device="cpu",
    )
    assert result.token_ids == expected_tokens
    assert result.generated_tokens == 4
    assert result.prompt_tokens == 3
    assert result.finish_reason == "length"
    assert result.text == "".join(f"[{token_id}]" for token_id in expected_tokens)

    stream = generate_stream(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=4,
        temperature=0.0,
        eos_token_id=None,
        device="cpu",
    )
    chunks = list(stream)
    assert stream.result == result
    assert "".join(chunks) == result.text


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
def test_generate_eos_and_streaming_eos(model_factory):
    model = model_factory(seed=4)
    tokenizer = TinyTokenizer(prompt_ids=(1, 2, 3))
    (first_token,) = greedy_rollout(model, torch.tensor([[1, 2, 3]]), steps=1)

    immediate_eos = generate(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=5,
        temperature=0.0,
        eos_token_id={first_token},
        device="cpu",
    )
    assert immediate_eos.finish_reason == "eos"
    assert immediate_eos.token_ids == []
    assert immediate_eos.generated_tokens == 0
    assert immediate_eos.text == ""

    forced_model = _ForcedTokenModel(model, tokens=[5, 7, 9])
    stream = generate_stream(
        forced_model,
        tokenizer,
        "ignored",
        max_new_tokens=5,
        temperature=0.0,
        eos_token_id={7},
        device="cpu",
    )
    chunks = list(stream)
    result = stream.result
    assert result is not None
    assert result.finish_reason == "eos"
    assert result.token_ids == [5]
    assert result.generated_tokens == 1
    assert result.text == "[5]"
    assert "".join(chunks) == result.text


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
def test_generate_callback_and_no_cache_fallback(model_factory):
    model = model_factory(seed=5)
    tokenizer = TinyTokenizer(prompt_ids=(4, 5))

    pieces: list[str] = []
    cached = generate(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=3,
        temperature=0.0,
        eos_token_id=None,
        device="cpu",
        on_text=pieces.append,
    )
    assert "".join(pieces) == cached.text

    uncached = generate(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=3,
        temperature=0.0,
        eos_token_id=None,
        device="cpu",
        use_cache=False,
    )
    assert uncached.token_ids == cached.token_ids
    assert uncached.text == cached.text
    assert uncached.finish_reason == cached.finish_reason == "length"


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
@pytest.mark.parametrize("use_cache", [True, False])
def test_min_new_tokens_suppresses_eos_until_minimum_then_allows_eos(
    model_factory, use_cache
):
    eos_id = 7
    rankings = [[(eos_id, 1000.0), (5, 900.0), (9, 800.0)]]
    # Prompt is longer than min_new_tokens to prove prompt tokens are not counted.
    tokenizer = TinyTokenizer(prompt_ids=(1, 2, 3, 4, 5))

    forced = _RankedTokenModel(model_factory(seed=6), rankings)
    result = generate(
        forced,
        tokenizer,
        "ignored",
        max_new_tokens=5,
        min_new_tokens=2,
        temperature=0.0,
        eos_token_id={eos_id},
        device="cpu",
        use_cache=use_cache,
    )
    assert result.token_ids == [5, 5]
    assert result.generated_tokens == 2
    assert result.finish_reason == "eos"
    assert result.prompt_tokens == 5
    assert result.text == "[5][5]"

    stream = generate_stream(
        _RankedTokenModel(model_factory(seed=6), rankings),
        tokenizer,
        "ignored",
        max_new_tokens=5,
        min_new_tokens=2,
        temperature=0.0,
        eos_token_id={eos_id},
        device="cpu",
        use_cache=use_cache,
    )
    chunks = list(stream)
    assert stream.result == result
    assert "".join(chunks) == result.text

    immediate_eos = generate(
        _RankedTokenModel(model_factory(seed=6), rankings),
        tokenizer,
        "ignored",
        max_new_tokens=5,
        temperature=0.0,
        eos_token_id={eos_id},
        device="cpu",
    )
    assert immediate_eos.finish_reason == "eos"
    assert immediate_eos.token_ids == []
    assert immediate_eos.generated_tokens == 0


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
def test_min_new_tokens_suppresses_stop_ids_and_enforces_max_new_tokens(
    model_factory,
):
    stop_id = 8
    rankings = [[(stop_id, 1000.0), (5, 900.0)]]
    tokenizer = TinyTokenizer(prompt_ids=(1, 2, 3, 4))

    stopped = generate(
        _RankedTokenModel(model_factory(seed=7), rankings),
        tokenizer,
        "ignored",
        max_new_tokens=5,
        min_new_tokens=2,
        temperature=0.0,
        stop_token_ids={stop_id},
        device="cpu",
    )
    assert stopped.token_ids == [5, 5]
    assert stopped.finish_reason == "stop"
    assert stopped.generated_tokens == 2

    capped = generate(
        _RankedTokenModel(model_factory(seed=7), rankings),
        tokenizer,
        "ignored",
        max_new_tokens=5,
        min_new_tokens=5,
        temperature=0.0,
        stop_token_ids={stop_id},
        device="cpu",
    )
    assert capped.token_ids == [5, 5, 5, 5, 5]
    assert capped.finish_reason == "length"
    assert capped.generated_tokens == 5


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
def test_min_new_tokens_zero_preserves_normal_generation(model_factory):
    model = model_factory(seed=8)
    tokenizer = TinyTokenizer(prompt_ids=(1, 2, 3))
    expected = generate(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=3,
        temperature=0.0,
        eos_token_id=None,
        device="cpu",
    )
    with_zero = generate(
        model,
        tokenizer,
        "ignored",
        max_new_tokens=3,
        min_new_tokens=0,
        temperature=0.0,
        eos_token_id=None,
        device="cpu",
    )
    assert with_zero == expected


@pytest.mark.parametrize("model_factory", MODEL_FACTORIES)
@pytest.mark.parametrize(
    ("min_new_tokens", "max_new_tokens", "error"),
    [
        (-1, 4, ValueError),
        (5, 4, ValueError),
        (1.5, 4, ValueError),
        (True, 4, ValueError),
    ],
)
def test_min_new_tokens_validation(
    model_factory, min_new_tokens, max_new_tokens, error
):
    model = model_factory(seed=9)
    tokenizer = TinyTokenizer(prompt_ids=(1, 2, 3))
    with pytest.raises(error):
        generate(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=0.0,
            device="cpu",
        )
    with pytest.raises(error):
        generate_stream(
            model,
            tokenizer,
            "ignored",
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=0.0,
            device="cpu",
        )
