"""Model-agnostic per-sequence state snapshots for radix reuse.

A snapshot captures the KV cache backend snapshot plus any auxiliary hybrid
state fields (short-convolution tails, GatedDeltaNet recurrent matrices) cloned
so later in-place sequence updates cannot corrupt cached state.  Restoration
reuses each model's existing ``_new_state()`` constructor and fills the saved
fields without requiring architecture-specific cache code.
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Any

import torch

from engine.cache.base import KVCache


class _ClonedCacheSnapshot:
    """Fallback snapshot wrapper for KVCache implementations exposing clone()."""

    def __init__(self, cloned: Any) -> None:
        self._cloned = cloned

    def restore(self) -> Any:
        clone = getattr(self._cloned, "clone", None)
        if callable(clone):
            return clone()
        return self._cloned

    def release(self) -> None:
        return None


def _clone_aux(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, list):
        return [_clone_aux(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_aux(item) for item in value)
    if isinstance(value, dict):
        return {key: _clone_aux(item) for key, item in value.items()}
    return value


class StateSnapshot:
    """Immutable cache snapshot plus cloned opaque model auxiliary state."""

    __slots__ = (
        "_released",
        "aux",
        "batch_size",
        "kv_snapshot",
        "last_logits",
        "seq_len",
    )

    def __init__(
        self,
        *,
        kv_snapshot: Any,
        aux: dict[str, Any],
        seq_len: int,
        batch_size: int,
        last_logits: torch.Tensor | None = None,
    ) -> None:
        self.kv_snapshot = kv_snapshot
        self.aux = aux
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.last_logits = (
            last_logits.detach().clone()
            if isinstance(last_logits, torch.Tensor)
            else None
        )
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        kv_snapshot = self.kv_snapshot
        self.kv_snapshot = None
        release = getattr(kv_snapshot, "release", None)
        if callable(release):
            release()
        self.aux = {}
        self.last_logits = None

    def __del__(self) -> None:  # pragma: no cover - safety net for leaks
        with contextlib.suppress(Exception):
            self.release()


def _state_fields(state: Any) -> list[tuple[str, Any]]:
    if dataclasses.is_dataclass(state):
        return [
            (field.name, getattr(state, field.name))
            for field in dataclasses.fields(state)
            if field.name not in ("kv_cache", "seq_len", "batch_size")
        ]
    fields = getattr(state, "__dict__", None)
    if isinstance(fields, dict):
        return [
            (name, value)
            for name, value in fields.items()
            if name not in ("kv_cache", "seq_len", "batch_size")
            and not name.startswith("_")
        ]
    raise TypeError(
        f"cannot snapshot unsupported model state type {type(state).__name__}"
    )


def snapshot_state(
    model: Any,
    state: Any,
    *,
    last_logits: torch.Tensor | None = None,
) -> StateSnapshot:
    """Create an immutable snapshot of an active per-sequence model state."""
    if state is None:
        raise ValueError("cannot snapshot an empty model state")
    kv_cache = getattr(state, "kv_cache", None)
    if not isinstance(kv_cache, KVCache) and not hasattr(kv_cache, "snapshot"):
        raise TypeError(
            f"model state {type(state).__name__} has no snapshot-capable kv_cache"
        )
    snapshot_fn = getattr(kv_cache, "snapshot", None)
    if callable(snapshot_fn):
        try:
            kv_snapshot = snapshot_fn()
        except NotImplementedError as exc:
            raise RuntimeError(
                f"{type(kv_cache).__name__} does not support radix snapshots"
            ) from exc
    else:
        clone_fn = getattr(kv_cache, "clone", None)
        if not callable(clone_fn):
            raise RuntimeError(  # noqa: TRY004 - capability error, not a bad argument
                f"{type(kv_cache).__name__} cannot be snapshotted for radix reuse"
            )
        kv_snapshot = _ClonedCacheSnapshot(clone_fn())
    if kv_snapshot is None:
        raise RuntimeError(
            f"{type(kv_cache).__name__}.snapshot() returned None"
        )
    aux = {name: _clone_aux(value) for name, value in _state_fields(state)}
    return StateSnapshot(
        kv_snapshot=kv_snapshot,
        aux=aux,
        seq_len=int(getattr(state, "seq_len", 0)),
        batch_size=int(getattr(state, "batch_size", 0)),
        last_logits=last_logits,
    )


def _restore_kv_cache(snapshot: StateSnapshot) -> Any:
    if snapshot._released:
        raise RuntimeError("cannot restore a released state snapshot")
    kv_snapshot = snapshot.kv_snapshot
    restore = getattr(kv_snapshot, "restore", None)
    if not callable(restore):
        raise RuntimeError(  # noqa: TRY004 - capability error, not a bad argument
            f"cache snapshot type {type(kv_snapshot).__name__} cannot restore"
        )
    return restore()


def restore_state(model: Any, snapshot: StateSnapshot) -> Any:
    """Create a new live sequence state from a cached state snapshot."""
    if not isinstance(snapshot, StateSnapshot):
        raise TypeError(
            f"restore_state expects StateSnapshot, got {type(snapshot).__name__}"
        )
    if snapshot._released:
        raise RuntimeError("cannot restore a released state snapshot")
    new_state_fn = getattr(model, "_new_state", None)
    if not callable(new_state_fn):
        raise RuntimeError(  # noqa: TRY004 - capability error, not a bad argument
            f"model {type(model).__name__} does not implement _new_state() for "
            "radix state restoration"
        )
    fresh = new_state_fn()
    try:
        old_kv = getattr(fresh, "kv_cache", None)
        old_release = getattr(old_kv, "release", None)
        if callable(old_release):
            old_release()
        restored_kv = _restore_kv_cache(snapshot)
        fresh.kv_cache = restored_kv
        for name, value in snapshot.aux.items():
            setattr(fresh, name, _clone_aux(value))
        if hasattr(fresh, "seq_len"):
            fresh.seq_len = snapshot.seq_len
        if hasattr(fresh, "batch_size"):
            fresh.batch_size = snapshot.batch_size
        return fresh
    except BaseException:
        kv_cache = getattr(fresh, "kv_cache", None)
        release = getattr(kv_cache, "release", None)
        if callable(release):
            with contextlib.suppress(Exception):
                release()
        raise


def release_state(state: Any) -> None:
    """Release an active sequence KV cache; safe to call repeatedly."""
    if state is None:
        return
    kv_cache = getattr(state, "kv_cache", None)
    if kv_cache is None:
        return
    release = getattr(kv_cache, "release", None)
    if callable(release):
        release()
    else:
        reset = getattr(kv_cache, "reset", None)
        if callable(reset):
            reset()


__all__ = [
    "StateSnapshot",
    "release_state",
    "restore_state",
    "snapshot_state",
]
