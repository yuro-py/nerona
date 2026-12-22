from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any, ClassVar

import anyio
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import server.app as server_app
from engine.cache.runtime import CacheConfig
from engine.loader import read_config
from models.huihui_moe import Qwen3MoeForCausalLM
from models.lfm25 import Lfm2ForCausalLM
from models.qwen35 import Qwen35ForCausalLM, Qwen35TextConfig
from server.app import create_app
from server.openai_api import NeronaModelManager
from tests._support import (
    lfm_config_dict,
    make_lfm,
    make_moe,
    moe_config_dict,
    write_snapshot,
)

LFM_ID = "LiquidAI/LFM2.5-350M"
MOE_ID = "huihui-ai/Huihui-MoE-0.8B-2E"
QWEN_ID = "Qwen/Qwen3.5-0.8B"
ALL_MODEL_IDS = (LFM_ID, MOE_ID, QWEN_ID)


class RecordingTokenizer:
    """Deterministic tokenizer for fast server tests."""

    def __init__(
        self,
        prompt_ids: tuple[int, ...] = (1, 3, 4),
        *,
        eos_token_id: int = 2,
        pieces: dict[int, str] | None = None,
    ) -> None:
        self.prompt_ids = tuple(int(token_id) for token_id in prompt_ids)
        self.eos_token_id = eos_token_id
        self.pieces = dict(pieces or {})
        self.encoded_prompts: list[str] = []
        self.encoded_tensors: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool = True):
        if not isinstance(text, str):
            raise TypeError("text must be str")
        self.encoded_prompts.append(text)
        return np.asarray(self.prompt_ids, dtype=np.int64)

    def encode_tensor(
        self, text: str, *, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        self.encoded_tensors.append(text)
        return torch.tensor([list(self.prompt_ids)], dtype=torch.long, device=device)

    def _piece(self, token_id: int) -> str:
        return self.pieces.get(token_id, f"<{token_id}>")

    def decode(
        self, token_ids, *, skip_special_tokens: bool = False
    ) -> str:
        return "".join(self._piece(int(token_id)) for token_id in token_ids)

    def incremental_decoder(self, *, skip_special_tokens: bool = False):
        return _RecordingIncrementalDecoder(self)


class _RecordingIncrementalDecoder:
    def __init__(self, tokenizer: RecordingTokenizer) -> None:
        self.tokenizer = tokenizer
        self._ids: list[int] = []
        self._emitted = ""

    def add(self, token_id: int) -> str:
        self._ids.append(int(token_id))
        text = self.tokenizer.decode(self._ids)
        delta = text[len(self._emitted) :]
        self._emitted = text
        return delta

    def flush(self) -> str:
        return ""


def _tiny_qwen_config_dict() -> dict[str, Any]:
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 2,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "max_position_embeddings": 64,
        "eos_token_id": 2,
    }


@pytest.fixture(scope="module")
def tiny_model_snapshots(tmp_path_factory):
    root = tmp_path_factory.mktemp("server_models")

    lfm_source = make_lfm(seed=21)
    lfm_state = {
        key: value.detach().clone() for key, value in lfm_source.state_dict().items()
    }
    lfm_snapshot = write_snapshot(root / "lfm", lfm_config_dict(), lfm_state)

    moe_source = make_moe(seed=22)
    moe_state = {
        key: value.detach().clone() for key, value in moe_source.state_dict().items()
    }
    moe_snapshot = write_snapshot(root / "moe", moe_config_dict(), moe_state)

    qwen_config = _tiny_qwen_config_dict()
    torch.manual_seed(23)
    qwen_source = Qwen35ForCausalLM(Qwen35TextConfig.from_mapping(qwen_config)).eval()
    qwen_state = {}
    for key, tensor in qwen_source.state_dict().items():
        mapped = (
            "model.language_model." + key[len("model.") :]
            if key.startswith("model.")
            else key
        )
        qwen_state[mapped] = tensor.detach().clone()
    qwen_snapshot = write_snapshot(root / "qwen", qwen_config, qwen_state)

    return {
        LFM_ID: lfm_snapshot,
        MOE_ID: moe_snapshot,
        QWEN_ID: qwen_snapshot,
    }


def _real_plugins() -> dict[str, Any]:
    return {
        LFM_ID: SimpleNamespace(
            model_id=LFM_ID,
            model_class=Lfm2ForCausalLM,
            supports_thinking=False,
            module=None,
        ),
        MOE_ID: SimpleNamespace(
            model_id=MOE_ID,
            model_class=Qwen3MoeForCausalLM,
            supports_thinking=True,
            module=None,
        ),
        QWEN_ID: SimpleNamespace(
            model_id=QWEN_ID,
            model_class=Qwen35ForCausalLM,
            supports_thinking=True,
            module=None,
        ),
    }


def _real_manager(
    snapshots, *, min_new_tokens: int = 0, cache_config: CacheConfig | None = None
):
    tokenizer = RecordingTokenizer(eos_token_id=2)
    manager = NeronaModelManager(
        _real_plugins(),
        device="cpu",
        dtype=torch.float32,
        min_new_tokens=min_new_tokens,
        cache_config=cache_config,
        snapshot_resolver=lambda model_id: snapshots[model_id],
        tokenizer_factory=lambda _snapshot: tokenizer,
        config_reader=read_config,
    )
    return manager, tokenizer


def _expected_formatter(model_id: str, text: str, *, thinking: bool = False) -> str:
    if model_id == LFM_ID:
        return Lfm2ForCausalLM.format_prompt(text)
    if model_id == MOE_ID:
        return Qwen3MoeForCausalLM.format_prompt(text, enable_thinking=thinking)
    return Qwen35ForCausalLM.format_prompt(text, enable_thinking=thinking)


def _scripted_model_class(
    tokens: tuple[int, ...] = (),
    *,
    eos_token_id: int = 999,
    vocab_size: int = 64,
    sleep: float = 0.0,
    uniform: bool = False,
    fail_after: int | None = None,
    fallback_token_id: int | None = None,
    format_prompt=None,
):
    instances: list[torch.nn.Module] = []

    class ScriptedModel(torch.nn.Module):
        config: ClassVar[dict[str, int]] = {"eos_token_id": eos_token_id}

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        @classmethod
        def from_pretrained(
            cls,
            snapshot_dir,
            device: str | torch.device = "cpu",
            dtype: torch.dtype | None = None,
            max_memory_bytes: int | None = None,
        ):
            instance = cls()
            instances.append(instance)
            return instance

        def nerona_step(self, input_ids, state=None):
            self.calls += 1
            if fail_after is not None and self.calls > fail_after:
                raise RuntimeError("scripted failure")
            if sleep:
                time.sleep(sleep)
            step = 0 if state is None else int(state)
            if uniform:
                logits = torch.zeros(
                    (1, 1, vocab_size), device=input_ids.device
                )
            else:
                if step < len(tokens):
                    token = tokens[step]
                else:
                    token = eos_token_id
                logits = torch.full(
                    (1, 1, vocab_size), -1000.0, device=input_ids.device
                )
                if 0 <= token < vocab_size:
                    logits[0, 0, token] = 1000.0
                if (
                    fallback_token_id is not None
                    and 0 <= fallback_token_id < vocab_size
                    and fallback_token_id != token
                ):
                    logits[0, 0, fallback_token_id] = 500.0
            return logits, step + 1

    if format_prompt is not None:
        ScriptedModel.format_prompt = staticmethod(format_prompt)
    return ScriptedModel, instances


def _make_scripted_app(
    tmp_path,
    *,
    tokens: tuple[int, ...] = (),
    pieces: dict[int, str] | None = None,
    eos_token_id: int = 999,
    sleep: float = 0.0,
    uniform: bool = False,
    fail_after: int | None = None,
    fallback_token_id: int | None = None,
    model_id: str = "test/scripted",
    supports_thinking: bool = False,
    min_new_tokens: int = 0,
):
    model_class, instances = _scripted_model_class(
        tokens,
        eos_token_id=eos_token_id,
        sleep=sleep,
        uniform=uniform,
        fail_after=fail_after,
        fallback_token_id=fallback_token_id,
    )
    tokenizer = RecordingTokenizer(
        prompt_ids=(5, 6, 7),
        eos_token_id=eos_token_id,
        pieces=pieces,
    )
    plugins = {
        model_id: SimpleNamespace(
            model_id=model_id,
            model_class=model_class,
            supports_thinking=supports_thinking,
            module=None,
        )
    }
    manager = NeronaModelManager(
        plugins,
        device="cpu",
        dtype=torch.float32,
        min_new_tokens=min_new_tokens,
        snapshot_resolver=lambda _model_id: tmp_path / "snapshot",
        tokenizer_factory=lambda _snapshot: tokenizer,
        config_reader=lambda _snapshot: {"eos_token_id": eos_token_id},
    )
    return create_app(manager=manager), manager, tokenizer, instances


def _parse_sse(text: str) -> list[dict[str, Any]]:
    assert text.endswith("\n\n")
    blocks = [block for block in text.split("\n\n") if block]
    assert blocks
    assert blocks[-1] == "data: [DONE]"
    events: list[dict[str, Any]] = []
    for block in blocks[:-1]:
        assert block.startswith("data: ")
        events.append(json.loads(block[len("data: ") :]))
    return events


@pytest.mark.parametrize("model_id", ALL_MODEL_IDS)
def test_chat_and_completion_endpoints_for_all_models(
    tiny_model_snapshots, model_id
):
    manager, tokenizer = _real_manager(tiny_model_snapshots)
    app = create_app(manager=manager)

    with TestClient(app) as client:
        single = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1,
                "temperature": 0,
            },
        )
        assert single.status_code == 200, single.text
        single_body = single.json()
        assert single_body["id"].startswith("chatcmpl-")
        assert single_body["object"] == "chat.completion"
        assert isinstance(single_body["created"], int)
        assert single_body["model"] == model_id
        assert single_body["choices"][0]["index"] == 0
        assert single_body["choices"][0]["message"]["role"] == "assistant"
        assert isinstance(single_body["choices"][0]["message"]["content"], str)
        assert single_body["choices"][0]["finish_reason"] in {"stop", "length"}
        usage = single_body["usage"]
        assert usage["prompt_tokens"] == 3
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        assert tokenizer.encoded_prompts[-1] == _expected_formatter(model_id, "Hi")
        assert client.get("/health").json() == {
            "status": "ok",
            "model": model_id,
        }

        multi = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "How are you?"},
                ],
                "max_tokens": 0,
                "temperature": 0,
            },
        )
        assert multi.status_code == 200, multi.text
        expected_multi = (
            "<|im_start|>system\nBe brief.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\nHello!<|im_end|>\n"
            + _expected_formatter(model_id, "How are you?")
        )
        assert tokenizer.encoded_prompts[-1] == expected_multi
        assert multi.json()["choices"][0]["finish_reason"] == "length"

        thinking = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Think"}],
                "max_tokens": 0,
                "enable_thinking": True,
            },
        )
        assert thinking.status_code == 200, thinking.text
        expected_thinking = _expected_formatter(
            model_id,
            "Think",
            thinking=model_id != LFM_ID,
        )
        assert tokenizer.encoded_prompts[-1] == expected_thinking
        if model_id == LFM_ID:
            assert "<think>" not in tokenizer.encoded_prompts[-1]
        elif model_id == MOE_ID:
            # Huihui-MoE enables thinking by default and only adds the
            # thinking-disabled suffix when thinking is turned off.
            assert tokenizer.encoded_prompts[-1].endswith(
                "<|im_start|>assistant\n"
            )
        else:
            assert "<think>" in tokenizer.encoded_prompts[-1]

        completion = client.post(
            "/v1/completions",
            json={
                "model": model_id,
                "prompt": "Raw prompt",
                "max_tokens": 1,
                "temperature": 0,
            },
        )
        assert completion.status_code == 200, completion.text
        completion_body = completion.json()
        assert completion_body["id"].startswith("cmpl-")
        assert completion_body["object"] == "text_completion"
        assert completion_body["model"] == model_id
        assert completion_body["choices"][0]["index"] == 0
        assert completion_body["choices"][0]["finish_reason"] in {"stop", "length"}
        assert tokenizer.encoded_prompts[-1] == "Raw prompt"
        assert completion_body["usage"]["prompt_tokens"] == 3


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        (
            QWEN_ID,
            (
                "<|im_start|>system\nBe brief.<|im_end|>\n"
                "<|im_start|>user\nHi<|im_end|>\n"
                "<|im_start|>assistant\nHello!<|im_end|>\n"
                "<|im_start|>user\nAgain<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
        ),
        (
            LFM_ID,
            (
                "<|im_start|>system\n  Be brief.  <|im_end|>\n"
                "<|im_start|>user\n  Hi  <|im_end|>\n"
                "<|im_start|>assistant\n<think>plan</think>\n\n"
                "Hello!<|im_end|>\n"
                "<|im_start|>user\n  Again  <|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
        ),
        (
            MOE_ID,
            (
                "<|im_start|>system\n  Be brief.  <|im_end|>\n"
                "<|im_start|>user\n  Hi  <|im_end|>\n"
                "<|im_start|>assistant\nHello!<|im_end|>\n"
                "<|im_start|>user\n  Again  <|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
        ),
    ],
)
def test_chat_prompt_history_matches_model_templates(
    tiny_model_snapshots, model_id, expected
):
    manager, tokenizer = _real_manager(tiny_model_snapshots)
    app = create_app(manager=manager)
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "  Be brief.  "},
                    {"role": "user", "content": "  Hi  "},
                    {
                        "role": "assistant",
                        "content": "<think>plan</think>\n\nHello!",
                    },
                    {"role": "user", "content": "  Again  "},
                ],
                "max_tokens": 0,
                "temperature": 0,
            },
        )
    assert response.status_code == 200, response.text
    assert tokenizer.encoded_prompts[-1] == expected


def test_trailing_assistant_reasoning_matches_model_templates(
    tiny_model_snapshots,
):
    manager, tokenizer = _real_manager(tiny_model_snapshots)
    app = create_app(manager=manager)
    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": "Answer",
            "reasoning_content": "Because",
        },
    ]
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": QWEN_ID,
                "messages": messages,
                "max_tokens": 0,
                "enable_thinking": True,
            },
        )
    assert response.status_code == 200, response.text
    assert tokenizer.encoded_prompts[-1] == (
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nBecause\n</think>\n\n"
        "Answer<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )


def test_models_health_and_model_switching(tiny_model_snapshots):
    manager, _ = _real_manager(tiny_model_snapshots)
    app = create_app(manager=manager)

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/health").json()["model"] is None
        models = client.get("/v1/models")
        assert models.status_code == 200
        body = models.json()
        assert body["object"] == "list"
        assert [entry["id"] for entry in body["data"]] == sorted(ALL_MODEL_IDS)
        assert all(entry["object"] == "model" for entry in body["data"])
        assert all(entry["owned_by"] == "nerona" for entry in body["data"])

        for model_id in ALL_MODEL_IDS:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 0,
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["model"] == model_id
            assert client.get("/health").json()["model"] == model_id


def test_chat_content_parts_and_usage_with_zero_tokens(tmp_path):
    app, _, tokenizer, _ = _make_scripted_app(tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Hi"},
                            {"type": "text", "text": " there"},
                        ],
                    }
                ],
                "max_tokens": 0,
                "temperature": 0,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["choices"][0]["message"]["content"] == ""
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 0,
            "total_tokens": 3,
        }
        assert tokenizer.encoded_prompts[-1] == "Hi there"


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
def test_stop_strings_spanning_streamed_decoder_pieces(tmp_path, endpoint):
    pieces = {
        10: "hel",
        11: "lo ",
        12: "STO",
        13: "P!",
        14: "after",
    }
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11, 12, 13, 14),
        pieces=pieces,
        eos_token_id=63,
    )
    if endpoint == "chat":
        path = "/v1/chat/completions"
        base = {
            "model": "test/scripted",
            "messages": [{"role": "user", "content": "Hi"}],
        }
    else:
        path = "/v1/completions"
        base = {"model": "test/scripted", "prompt": "Hi"}

    with TestClient(app) as client:
        stopped = client.post(
            path,
            json={
                **base,
                "max_tokens": 10,
                "temperature": 0,
                "stop": ["NOPE", "STOP"],
            },
        )
        assert stopped.status_code == 200, stopped.text
        body = stopped.json()
        choice = body["choices"][0]
        stopped_text = (
            choice["text"] if endpoint == "completion" else choice["message"]["content"]
        )
        assert stopped_text == "hello "
        assert choice["finish_reason"] == "stop"
        assert body["usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        }

        not_stopped = client.post(
            path,
            json={
                **base,
                "max_tokens": 10,
                "temperature": 0,
                "stop": "ZZZ",
            },
        )
        assert not_stopped.status_code == 200, not_stopped.text
        body = not_stopped.json()
        choice = body["choices"][0]
        text = choice["message"]["content"] if endpoint == "chat" else choice["text"]
        assert text == "hello STOP!after"
        assert choice["finish_reason"] == "stop"
        assert body["usage"]["completion_tokens"] == 5


def test_streaming_chat_stop_string_emits_filtered_text_and_stop_finish(
    tmp_path,
):
    pieces = {
        10: "hel",
        11: "lo ",
        12: "STO",
        13: "P!",
        14: "after",
    }
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11, 12, 13, 14),
        pieces=pieces,
        eos_token_id=63,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 10,
                "temperature": 0,
                "stop": ["STOP"],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
    assert response.status_code == 200, response.text
    events = _parse_sse(response.text)
    content = "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices") and "delta" in event["choices"][0]
    )
    assert content == "hello "
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
    }


def test_streaming_generation_error_is_reported_and_releases_lock(tmp_path):
    app, manager, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11, 12),
        pieces={10: "a", 11: "b", 12: "c"},
        eos_token_id=63,
        fail_after=1,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 10,
                "temperature": 0,
                "stream": True,
            },
        )
        assert response.status_code == 200, response.text
        events = _parse_sse(response.text)
        assert events[-1]["error"]["type"] == "server_error"
        assert events[-1]["error"]["code"] == "generation_failed"
        assert "scripted failure" in events[-1]["error"]["message"]
        assert manager.lock.acquire(blocking=False)
        manager.lock.release()


def test_streaming_disconnect_before_first_body_releases_lock(tmp_path):
    tokens = tuple(10 + index for index in range(20))
    app, manager, _, _ = _make_scripted_app(
        tmp_path,
        tokens=tokens,
        pieces={token: "x" for token in tokens},
        eos_token_id=63,
        sleep=0.01,
    )
    body = json.dumps(
        {
            "model": "test/scripted",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 20,
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")

    async def scenario():
        request_done = False

        async def receive():
            nonlocal request_done
            if not request_done:
                request_done = True
                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": False,
                }
            return {"type": "http.disconnect"}

        async def send(message):
            return None

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
            "client": ("testclient", 1234),
            "server": ("testserver", 80),
        }
        with anyio.fail_after(5):
            await app(scope, receive, send)
        assert manager.lock.acquire(blocking=False)
        manager.lock.release()

    anyio.run(scenario)
    manager.close()


def test_streaming_chat_chunks_usage_and_done(tmp_path):
    pieces = {10: "Hel", 11: "lo", 12: "!"}
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11, 12),
        pieces=pieces,
        eos_token_id=63,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 10,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(response.text)
        ids = {event["id"] for event in events}
        created = {event["created"] for event in events}
        assert len(ids) == 1 and next(iter(ids)).startswith("chatcmpl-")
        assert len(created) == 1
        assert all(event["object"] == "chat.completion.chunk" for event in events)
        assert all(event["model"] == "test/scripted" for event in events)
        assert all(event["usage"] is None for event in events[:-1])
        assert events[0]["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "",
        }
        content_chunks = [
            event["choices"][0]["delta"]["content"]
            for event in events[1:-2]
        ]
        assert content_chunks == ["Hel", "lo", "!"]
        finish_chunk = events[-2]
        assert finish_chunk["choices"][0]["delta"] == {}
        assert finish_chunk["choices"][0]["finish_reason"] == "stop"
        usage_chunk = events[-1]
        assert usage_chunk["choices"] == []
        assert usage_chunk["usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 3,
            "total_tokens": 6,
        }

        without_usage = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 2,
                "temperature": 0,
                "stream": True,
            },
        )
        events = _parse_sse(without_usage.text)
        assert all("usage" not in event for event in events)
        contents = [
            event["choices"][0]["delta"]["content"]
            for event in events[1:-1]
        ]
        assert contents == ["Hel", "lo"]
        assert events[-1]["choices"][0]["finish_reason"] == "length"


def test_streaming_completion_chunks_usage_and_done(tmp_path):
    pieces = {10: "Hel", 11: "lo", 12: "!"}
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11, 12),
        pieces=pieces,
        eos_token_id=63,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={
                "model": "test/scripted",
                "prompt": "Hi",
                "max_tokens": 10,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert response.status_code == 200, response.text
        events = _parse_sse(response.text)
        assert len({event["id"] for event in events}) == 1
        assert all(event["id"].startswith("cmpl-") for event in events)
        assert all(event["object"] == "text_completion" for event in events)
        assert all(event["usage"] is None for event in events[:-1])
        texts = [event["choices"][0]["text"] for event in events[:-2]]
        assert texts == ["Hel", "lo", "!"]
        assert events[-2]["choices"][0]["finish_reason"] == "stop"
        assert events[-1]["choices"] == []
        assert events[-1]["usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 3,
            "total_tokens": 6,
        }

        without_usage = client.post(
            "/v1/completions",
            json={
                "model": "test/scripted",
                "prompt": "Hi",
                "max_tokens": 10,
                "temperature": 0,
                "stream": True,
            },
        )
        events = _parse_sse(without_usage.text)
        assert all("usage" not in event for event in events)
        assert events[-1]["choices"][0]["finish_reason"] == "stop"


def test_seed_is_repeatable_and_restores_rng(tmp_path):
    app, _, _, _ = _make_scripted_app(tmp_path, uniform=True)
    before = torch.get_rng_state().clone()
    body = {
        "model": "test/scripted",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 5,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
    }
    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json={**body, "seed": 42})
        second = client.post("/v1/chat/completions", json={**body, "seed": 42})
        other = client.post("/v1/chat/completions", json={**body, "seed": 43})
    assert first.status_code == second.status_code == other.status_code == 200
    first_text = first.json()["choices"][0]["message"]["content"]
    second_text = second.json()["choices"][0]["message"]["content"]
    other_text = other.json()["choices"][0]["message"]["content"]
    assert first_text == second_text
    assert first_text != other_text
    assert first.json()["choices"][0]["finish_reason"] == "length"
    assert torch.equal(before, torch.get_rng_state())


def test_list_prompt_completions_returns_multiple_choices(tmp_path):
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11),
        pieces={10: "x", 11: "y"},
        eos_token_id=63,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={
                "model": "test/scripted",
                "prompt": ["one", "two"],
                "max_tokens": 10,
                "temperature": 0,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert [choice["index"] for choice in body["choices"]] == [0, 1]
        assert [choice["text"] for choice in body["choices"]] == ["xy", "xy"]
        assert body["usage"]["prompt_tokens"] == 6
        assert body["usage"]["completion_tokens"] == 4
        assert body["usage"]["total_tokens"] == 10

        streaming_multi = client.post(
            "/v1/completions",
            json={
                "model": "test/scripted",
                "prompt": ["one", "two"],
                "stream": True,
            },
        )
        assert streaming_multi.status_code == 400
        assert streaming_multi.json()["error"]["code"] == "unsupported_prompt_batch"


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
def test_server_min_new_tokens_suppresses_eos_before_minimum(
    tmp_path, endpoint
):
    pieces = {10: "a", 11: "b", 12: "c", 20: "x"}
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 63, 11, 63, 12),
        pieces=pieces,
        eos_token_id=63,
        fallback_token_id=20,
        min_new_tokens=2,
    )
    if endpoint == "chat":
        path = "/v1/chat/completions"
        base = {
            "model": "test/scripted",
            "messages": [{"role": "user", "content": "Hi"}],
        }
    else:
        path = "/v1/completions"
        base = {"model": "test/scripted", "prompt": "Hi"}

    with TestClient(app) as client:
        limited = client.post(
            path,
            json={**base, "max_tokens": 2, "temperature": 0},
        )
        assert limited.status_code == 200, limited.text
        limited_body = limited.json()
        choice = limited_body["choices"][0]
        limited_text = (
            choice["text"]
            if endpoint == "completion"
            else choice["message"]["content"]
        )
        assert limited_text == "ax"
        assert choice["finish_reason"] == "length"
        assert limited_body["usage"]["completion_tokens"] == 2

        body = client.post(
            path,
            json={**base, "max_tokens": 10, "temperature": 0},
        )
        assert body.status_code == 200, body.text
        body_json = body.json()
        choice = body_json["choices"][0]
        text = (
            choice["text"]
            if endpoint == "completion"
            else choice["message"]["content"]
        )
        assert text == "axb"
        assert choice["finish_reason"] == "stop"
        assert body_json["usage"]["completion_tokens"] == 3

        streamed = client.post(
            path,
            json={
                **base,
                "max_tokens": 10,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert streamed.status_code == 200, streamed.text
        events = _parse_sse(streamed.text)
        if endpoint == "chat":
            stream_text = "".join(
                event["choices"][0]["delta"].get("content", "")
                for event in events
                if event.get("choices") and "delta" in event["choices"][0]
            )
        else:
            stream_text = "".join(
                event["choices"][0]["text"]
                for event in events
                if event.get("choices")
            )
        assert stream_text == "axb"
        assert events[-2]["choices"][0]["finish_reason"] == "stop"
        assert events[-1]["usage"]["completion_tokens"] == 3


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
def test_server_min_new_tokens_rejects_limit_exceeded(
    tmp_path, endpoint, stream
):
    app, manager, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10, 11, 12),
        pieces={10: "a", 11: "b", 12: "c"},
        eos_token_id=63,
        min_new_tokens=3,
    )
    if endpoint == "chat":
        path = "/v1/chat/completions"
        base = {
            "model": "test/scripted",
            "messages": [{"role": "user", "content": "Hi"}],
        }
    else:
        path = "/v1/completions"
        base = {"model": "test/scripted", "prompt": "Hi"}

    with TestClient(app) as client:
        rejected = client.post(
            path,
            json={
                **base,
                "max_tokens": 2,
                "temperature": 0,
                "stream": stream,
            },
        )
        assert rejected.status_code == 400, rejected.text
        error = rejected.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == "invalid_min_new_tokens"
        assert error["param"] == "min_new_tokens"
        assert "min_new_tokens" in error["message"]

        exact = client.post(
            path,
            json={
                **base,
                "max_tokens": 3,
                "temperature": 0,
                "stream": False,
            },
        )
        assert exact.status_code == 200, exact.text
        assert exact.json()["usage"]["completion_tokens"] == 3
    assert manager.lock.acquire(blocking=False)
    manager.lock.release()


@pytest.mark.parametrize("model_id", ALL_MODEL_IDS)
def test_all_models_support_server_min_new_tokens(
    tiny_model_snapshots, model_id
):
    manager, _ = _real_manager(tiny_model_snapshots, min_new_tokens=2)
    app = create_app(manager=manager)
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 2,
                "temperature": 0,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 2


def test_manager_validates_min_new_tokens():
    plugins = {
        "test/model": SimpleNamespace(
            model_id="test/model",
            model_class=torch.nn.Module,
            supports_thinking=False,
            module=None,
        )
    }
    with pytest.raises(ValueError):
        NeronaModelManager(plugins, device="cpu", min_new_tokens=-1)
    with pytest.raises(TypeError):
        NeronaModelManager(
            plugins, device="cpu", min_new_tokens=True  # type: ignore[arg-type]
        )
    manager = NeronaModelManager(plugins, device="cpu", min_new_tokens=4)
    assert manager.min_new_tokens == 4
    app = create_app(manager=manager, min_new_tokens=2)
    assert app.state.service.min_new_tokens == 2


def test_structured_request_and_model_errors(tmp_path):
    app, _, _, _ = _make_scripted_app(
        tmp_path,
        tokens=(10,),
        pieces={10: "x"},
        eos_token_id=63,
    )
    with TestClient(app) as client:
        unknown = client.post(
            "/v1/chat/completions",
            json={
                "model": "missing/model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "model_not_found"
        assert unknown.json()["error"]["param"] == "model"

        validation = client.post("/v1/chat/completions", json={})
        assert validation.status_code == 400
        assert validation.json()["error"]["type"] == "invalid_request_error"
        assert "body.model" in validation.json()["error"]["message"]

        invalid_role = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "tool", "content": "x"}],
            },
        )
        assert invalid_role.status_code == 400
        assert invalid_role.json()["error"]["code"] == "invalid_request_error"

        invalid_n = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "n": 2,
            },
        )
        assert invalid_n.status_code == 400

        invalid_top_p = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "top_p": 1.5,
            },
        )
        assert invalid_top_p.status_code == 400

        image_part = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "x"}}
                        ],
                    }
                ],
            },
        )
        assert image_part.status_code == 400
        assert image_part.json()["error"]["code"] == "unsupported_content_type"
        assert image_part.json()["error"]["param"] == "messages"

        bad_stop = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/scripted",
                "messages": [{"role": "user", "content": "Hi"}],
                "stop": "",
            },
        )
        assert bad_stop.status_code == 400
        assert bad_stop.json()["error"]["code"] == "invalid_stop"

        too_many_stops = client.post(
            "/v1/completions",
            json={
                "model": "test/scripted",
                "prompt": "Hi",
                "stop": ["a", "b", "c", "d", "e"],
            },
        )
        assert too_many_stops.status_code == 400
        assert too_many_stops.json()["error"]["code"] == "invalid_stop"

        empty_prompt = client.post(
            "/v1/completions",
            json={"model": "test/scripted", "prompt": ""},
        )
        assert empty_prompt.status_code == 400
        assert empty_prompt.json()["error"]["code"] == "invalid_prompt"

        empty_prompts = client.post(
            "/v1/completions",
            json={"model": "test/scripted", "prompt": []},
        )
        assert empty_prompts.status_code == 400
        assert empty_prompts.json()["error"]["code"] == "invalid_prompt"

        stream_unknown = client.post(
            "/v1/chat/completions",
            json={
                "model": "missing/model",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        assert stream_unknown.status_code == 404
        assert stream_unknown.json()["error"]["code"] == "model_not_found"

        not_found = client.get("/not-a-route")
        assert not_found.status_code == 404
        assert not_found.json()["error"]["code"] == "not_found"


def test_model_load_failure_is_structured(tmp_path):
    class FailingModel(torch.nn.Module):
        config: ClassVar[dict[str, int]] = {"eos_token_id": 2}

        @classmethod
        def from_pretrained(cls, snapshot_dir, **kwargs):
            raise RuntimeError("boom")

    tokenizer = RecordingTokenizer(eos_token_id=2)
    manager = NeronaModelManager(
        {
            "test/failing": SimpleNamespace(
                model_id="test/failing",
                model_class=FailingModel,
                supports_thinking=False,
                module=None,
            )
        },
        device="cpu",
        dtype=torch.float32,
        snapshot_resolver=lambda _model_id: tmp_path / "snapshot",
        tokenizer_factory=lambda _snapshot: tokenizer,
        config_reader=lambda _snapshot: {"eos_token_id": 2},
    )
    with TestClient(create_app(manager=manager)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/failing",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["type"] == "server_error"
    assert error["code"] == "model_load_failed"
    assert "boom" in error["message"]


def test_streaming_client_disconnect_cancels_generation_and_releases_lock(tmp_path):
    tokens = tuple(10 + index for index in range(20))
    pieces = {token: f"t{index}" for index, token in enumerate(tokens)}
    app, manager, _, instances = _make_scripted_app(
        tmp_path,
        tokens=tokens,
        pieces=pieces,
        eos_token_id=63,
        sleep=0.02,
    )
    body = json.dumps(
        {
            "model": "test/scripted",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 20,
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")

    async def scenario():
        request_done = False
        disconnect = anyio.Event()
        sent_bodies: list[bytes] = []
        response_started = False

        async def receive():
            nonlocal request_done
            if not request_done:
                request_done = True
                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": False,
                }
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            elif message["type"] == "http.response.body":
                payload = message.get("body", b"")
                if payload:
                    sent_bodies.append(payload)
                    if len(sent_bodies) >= 2:
                        disconnect.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
            "client": ("testclient", 1234),
            "server": ("testserver", 80),
        }

        with anyio.fail_after(5):
            await app(scope, receive, send)
        assert response_started
        assert len(sent_bodies) >= 2
        assert instances
        assert 0 < instances[0].calls < len(tokens)
        assert manager.lock.acquire(blocking=False)
        manager.lock.release()

    anyio.run(scenario)
    manager.close()


def test_discovery_models_endpoint_on_default_app():
    app = create_app(device="cpu")
    with TestClient(app) as client:
        body = client.get("/v1/models").json()
    assert {entry["id"] for entry in body["data"]} == set(ALL_MODEL_IDS)


def test_manager_validates_gpu_memory_utilization():
    plugins = {
        "test/model": SimpleNamespace(
            model_id="test/model",
            model_class=torch.nn.Module,
            supports_thinking=False,
            module=None,
        )
    }
    with pytest.raises(ValueError):
        NeronaModelManager(plugins, device="cpu", gpu_memory_utilization=19)
    with pytest.raises(ValueError):
        NeronaModelManager(plugins, device="cpu", gpu_memory_utilization=96)
    with pytest.raises(TypeError):
        NeronaModelManager(
            plugins, device="cpu", gpu_memory_utilization=True  # type: ignore[arg-type]
        )
    manager = NeronaModelManager(
        plugins, device="cpu", gpu_memory_utilization=42
    )
    assert manager.gpu_memory_utilization == 42


def test_launcher_configures_host_port_model_and_utilization(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_create_app(**kwargs):
        captured["create_app"] = kwargs
        return object()

    def fake_run(application, **kwargs):
        captured["application"] = application
        captured["run"] = kwargs

    monkeypatch.setattr(server_app, "create_app", fake_create_app)
    monkeypatch.setattr(server_app.uvicorn, "run", fake_run)

    code = server_app.main(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "9010",
            "--model",
            LFM_ID,
            "--gpu-memory-utilization",
            "42",
            "--min-new-tokens",
            "5",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--log-level",
            "debug",
        ]
    )
    assert code == 0
    assert captured["create_app"] == {
        "model": LFM_ID,
        "gpu_memory_utilization": 42,
        "min_new_tokens": 5,
        "device": "cpu",
        "dtype": "float32",
    }
    assert captured["run"] == {
        "host": "0.0.0.0",
        "port": 9010,
        "log_level": "debug",
    }

    code = server_app.main(["--device", "cpu"])
    assert code == 0
    assert captured["create_app"]["min_new_tokens"] == 0

    with pytest.raises(SystemExit):
        server_app.main(["--gpu-memory-utilization", "19"])
    with pytest.raises(SystemExit):
        server_app.main(["--port", "70000"])
    with pytest.raises(SystemExit):
        server_app.main(["--min-new-tokens", "-1"])


@pytest.mark.parametrize("model_id", ALL_MODEL_IDS)
@pytest.mark.parametrize("paged", [False, True], ids=["contiguous", "paged"])
def test_radix_cache_reuse_across_api_requests_with_diagnostics(
    tiny_model_snapshots, model_id, paged
):
    cache_config = CacheConfig(
        enable_paged_attention=paged,
        enable_radix_attention=True,
        block_size=2,
        radix_cache_capacity=64,
    )
    manager, _ = _real_manager(
        tiny_model_snapshots, cache_config=cache_config
    )
    app = create_app(manager=manager)

    with TestClient(app) as client:
        before = client.get("/diagnostics").json()
        assert before["cache_config"]["enable_radix_attention"] is True
        assert before["cache_config"]["enable_paged_attention"] is paged
        assert before["loaded_model"] is None
        assert before["runtime"] is None

        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Repeat me"}],
            "max_tokens": 3,
            "temperature": 0,
        }
        first = client.post("/v1/chat/completions", json=payload)
        assert first.status_code == 200, first.text
        first_choice = first.json()["choices"][0]["message"]["content"]

        after_first = client.get("/diagnostics").json()
        assert after_first["loaded_model"] == model_id
        runtime_first = after_first["runtime"]
        assert runtime_first["config"]["enable_radix_attention"] is True
        assert runtime_first["radix"]["cached_tokens"] == 3
        assert runtime_first["generation"]["sequences"] == 1
        assert runtime_first["generation"]["radix_misses"] == 1
        assert runtime_first["generation"]["reused_prefix_tokens"] == 0
        if paged:
            assert runtime_first["paged"]["active_blocks"] >= 1
            assert runtime_first["paged"]["block_size"] == 2
        else:
            assert runtime_first["paged"] is None

        second = client.post("/v1/chat/completions", json=payload)
        assert second.status_code == 200, second.text
        assert second.json()["choices"][0]["message"]["content"] == first_choice

        stream = client.post(
            "/v1/chat/completions",
            json={**payload, "stream": True},
        )
        assert stream.status_code == 200, stream.text
        events = _parse_sse(stream.text)
        streamed = "".join(
            event["choices"][0].get("delta", {}).get("content", "")
            for event in events
        )
        assert streamed == first_choice

        after = client.get("/diagnostics").json()
        runtime = after["runtime"]
        assert runtime["generation"]["sequences"] == 3
        assert runtime["generation"]["radix_hits"] >= 2
        assert runtime["generation"]["reused_prefix_tokens"] >= 6
        assert runtime["radix"]["hits"] >= 2
        assert runtime["radix"]["active_leases"] == 0
        if paged:
            assert runtime["paged"]["active_blocks"] >= 1
            assert runtime["paged"]["cow_copies"] >= 0

        loaded = manager._loaded
        assert loaded is not None and loaded.runtime is not None
        old_runtime = loaded.runtime
        old_manager = old_runtime.block_manager if paged else None
        manager.unload()
        assert old_runtime.closed
        assert old_runtime.radix_cache is not None
        assert old_runtime.radix_cache.stats()["active_leases"] == 0
        if old_manager is not None:
            old_manager.assert_empty()
        unloaded = client.get("/diagnostics").json()
        assert unloaded["loaded_model"] is None
        assert unloaded["runtime"] is None

        # Reloading uses a fresh runtime and starts from a cold cache.
        third = client.post("/v1/chat/completions", json=payload)
        assert third.status_code == 200, third.text
        reloaded = client.get("/diagnostics").json()["runtime"]
        assert reloaded["generation"]["sequences"] == 1
        assert reloaded["generation"]["radix_hits"] == 0
        assert reloaded["generation"]["radix_misses"] == 1
    manager.close()


@pytest.mark.parametrize("model_id", ALL_MODEL_IDS)
def test_streaming_requests_release_paged_blocks_without_radix(
    tiny_model_snapshots, model_id
):
    cache_config = CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=False,
        block_size=2,
        radix_cache_capacity=32,
    )
    manager, _ = _real_manager(
        tiny_model_snapshots, cache_config=cache_config
    )
    app = create_app(manager=manager)
    with TestClient(app) as client:
        stream = client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 4,
                "temperature": 0,
                "stream": True,
            },
        )
        assert stream.status_code == 200, stream.text
        assert stream.text.endswith("\n\n")
        diagnostics = client.get("/diagnostics").json()["runtime"]
        assert diagnostics["paged"] is not None
        assert diagnostics["paged"]["active_blocks"] == 0
        assert diagnostics["paged"]["allocated_blocks"] >= 1
        assert diagnostics["radix"] is None
    manager.close()


def test_cache_config_is_independent_of_openai_response_schema(
    tiny_model_snapshots,
):
    cache_config = CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=True,
        block_size=4,
        radix_cache_capacity=16,
    )
    manager, _ = _real_manager(
        tiny_model_snapshots, cache_config=cache_config
    )
    app = create_app(manager=manager)
    with TestClient(app) as client:
        models = client.get("/v1/models").json()
        assert set(models) == {"object", "data"}
        assert set(models["data"][0]) == {"id", "object", "created", "owned_by"}
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": LFM_ID,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1,
                "temperature": 0,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert "diagnostics" not in body
        assert set(body) == {
            "id",
            "object",
            "created",
            "model",
            "choices",
            "usage",
        }
        diagnostics = client.get("/diagnostics").json()
        assert diagnostics["cache_config"] == cache_config.to_dict()
        assert diagnostics["cache_mode"] == "paged+radix"
        assert diagnostics["runtime"]["attached_model"] == "Lfm2ForCausalLM"
    manager.close()


def test_server_cli_cache_flags_and_validation(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_create_app(**kwargs):
        captured.setdefault("calls", []).append(kwargs)
        return object()

    monkeypatch.setattr(server_app, "create_app", fake_create_app)
    monkeypatch.setattr(server_app.uvicorn, "run", lambda *args, **kwargs: None)

    code = server_app.main(
        [
            "--enable-paged-attention",
            "--enable-radix-attention",
            "--block-size",
            "8",
            "--radix-cache-capacity",
            "64",
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    config = captured["calls"][-1]["cache_config"]
    assert config == CacheConfig(
        enable_paged_attention=True,
        enable_radix_attention=True,
        block_size=8,
        radix_cache_capacity=64,
    )

    # Default invocation keeps all cache features disabled and omits the
    # cache_config kwarg to preserve existing launcher callers/tests.
    code = server_app.main(["--device", "cpu"])
    assert code == 0
    assert "cache_config" not in captured["calls"][-1]

    code = server_app.main(
        ["--enable-paged-attention", "--block-size", "16", "--device", "cpu"]
    )
    assert code == 0
    assert captured["calls"][-1]["cache_config"] == CacheConfig(
        enable_paged_attention=True, block_size=16
    )

    for bad_args in (
        ["--block-size", "0"],
        ["--block-size", "-4"],
        ["--radix-cache-capacity", "0"],
        ["--radix-cache-capacity", "abc"],
    ):
        with pytest.raises(SystemExit):
            server_app.main(bad_args)


def test_create_app_cache_config_validation(tiny_model_snapshots):
    manager, _ = _real_manager(tiny_model_snapshots)
    with pytest.raises(TypeError):
        create_app(manager=manager, cache_config="not-a-config")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        create_app(
            manager=manager,
            cache_config=CacheConfig(enable_paged_attention=True),
            block_size=4,
        )
    with pytest.raises(ValueError):
        create_app(
            manager=manager,
            enable_paged_attention=True,
            cache_config=CacheConfig(),
        )
