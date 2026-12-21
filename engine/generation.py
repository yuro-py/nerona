"""Model-independent autoregressive generation over a small Nerona model contract.

A model should implement forward(input_ids, ...) and return logits as a Tensor,
an object with `.logits`, or a dict containing `logits`. Optional KV/state caching
is supported through the conventional `past_key_values` argument/result. Models
with nonstandard recurrent state can implement `nerona_step(input_ids, state=...)`
and return (logits, new_state). Without either cache API, generation safely
recomputes the full context each step (slower, but useful as a correctness baseline).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    logits = getattr(output, "logits", None)
    if logits is None:
        raise TypeError("Model output must be logits Tensor, .logits, or {'logits': ...}")
    return logits


def _sample(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None,
    top_p: float,
) -> torch.Tensor:
    logits = logits.float()
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature

    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if 0 < top_p < 1:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(probs, dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(logits, float("-inf"))
        logits = filtered.scatter(-1, sorted_indices, sorted_logits)

    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1).squeeze(-1)


@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    device: str | torch.device | None = None,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float = 0.9,
    eos_token_id: int | None = None,
    stop_token_ids: set[int] | None = None,
    prompt_formatter: Callable[[str], str] | None = None,
    use_cache: bool = True,
) -> GenerationResult:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if not 0 <= top_p <= 1:
        raise ValueError("top_p must be in [0, 1]")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")

    formatted = prompt_formatter(prompt) if prompt_formatter else prompt
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device(device or "cpu")
    target_device = torch.device(device) if device is not None else model_device
    input_ids = tokenizer.encode_tensor(formatted, device=target_device)
