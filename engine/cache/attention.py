"""Pure-PyTorch attention math shared by baseline and paged cache backends."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.cache.base import KVCache


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return expanded.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


def dense_causal_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    *,
    scaling: float,
    past_len: int = 0,
    dropout: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Standard grouped-query causal attention over dense K/V tensors."""
    seq_len = query_states.shape[-2]
    total_len = key_states.shape[-2]
    num_q_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    if num_q_heads % num_kv_heads:
        raise ValueError(
            "query head count must be divisible by key/value head count"
        )
    n_rep = num_q_heads // num_kv_heads
    key_states = _repeat_kv(key_states, n_rep)
    value_states = _repeat_kv(value_states, n_rep)

    attn_weights = torch.matmul(
        query_states, key_states.transpose(2, 3)
    ) * scaling
    if seq_len > 1:
        query_pos = torch.arange(
            past_len,
            past_len + seq_len,
            dtype=torch.long,
            device=query_states.device,
        ).unsqueeze(1)
        key_pos = torch.arange(
            0,
            total_len,
            dtype=torch.long,
            device=query_states.device,
        ).unsqueeze(0)
        causal_mask = key_pos > query_pos
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))

    attn_weights = F.softmax(
        attn_weights, dim=-1, dtype=torch.float32
    ).to(query_states.dtype)
    if training and dropout > 0:
        attn_weights = F.dropout(attn_weights, p=dropout, training=True)
    return torch.matmul(attn_weights, value_states)


def cached_attention(
    kv_cache: KVCache,
    layer_idx: int,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    *,
    scaling: float,
    dropout: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Append K/V to ``kv_cache`` and compute attention output.

    Paged caches expose ``attend`` and compute directly from block tables
    without materializing full KV history.  Other ``KVCache`` implementations
    follow the original ``update`` + dense attention contract.
    """
    attend = getattr(kv_cache, "attend", None)
    if callable(attend):
        return attend(
            layer_idx,
            query_states,
            key_states,
            value_states,
            scaling=scaling,
            dropout=dropout,
            training=training,
        )
    cached_key, cached_value = kv_cache.update(
        layer_idx, key_states, value_states
    )
    if not isinstance(cached_key, torch.Tensor) or not isinstance(
        cached_value, torch.Tensor
    ):
        raise TypeError("KVCache.update must return torch.Tensor key/value")
    if cached_key.ndim != 4 or cached_value.ndim != 4:
        raise ValueError("KVCache.update must return 4-D key/value tensors")
    total_len = cached_key.shape[-2]
    query_len = query_states.shape[-2]
    if total_len < query_len:
        raise ValueError(
            f"cache returned only {total_len} tokens for a {query_len}-token query"
        )
    past_len = total_len - query_len
    return dense_causal_attention(
        query_states,
        cached_key,
        cached_value,
        scaling=scaling,
        past_len=past_len,
        dropout=dropout,
        training=training,
    )


__all__ = ["cached_attention", "dense_causal_attention"]
