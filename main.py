
"""Nerona interactive entry point.

Model plugins live in nerona/models/*.py. Each plugin should expose:
    MODEL_ID = "org/repository"
    MODEL_CLASS = SomeTorchModule

MODEL_CLASS must implement:
    @classmethod
    from_pretrained(snapshot_dir, device=..., dtype=...)
and either:
    forward(input_ids) -> logits / {"logits": ...} / object.logits
or:
    nerona_step(input_ids, state=None) -> (logits, new_state)

Optional plugin hooks:
    supports_thinking = True
    model.format_prompt(prompt, enable_thinking=bool) -> str
    model.nerona_memory_spec() -> dict

No Transformers dependency. Checkpoint/tokenizer discovery uses the local HF
Hub cache; the actual model implementation remains in its architecture module.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from engine.generation import generate
from engine.loader import CachedCheckpoint, find_cached_checkpoints, read_config, resolve_snapshot
from engine.memory import estimate_memory, print_estimate
from engine.tokenizer import NeronaTokenizer


MODEL_PACKAGE = "models"
DEFAULT_DTYPE = torch.float16


@dataclass
class ModelPlugin:
    model_id: str
    module: ModuleType
    model_class: type[torch.nn.Module]
    supports_thinking: bool


def _discover_model_class(module: ModuleType) -> type[torch.nn.Module] | None:
    declared = getattr(module, "MODEL_CLASS", None)
    if declared is not None:
        if not inspect.isclass(declared) or not issubclass(declared, torch.nn.Module):
            raise TypeError(f"{module.__name__}.MODEL_CLASS must be a torch.nn.Module class")
        return declared

    candidates = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if (
            obj.__module__ == module.__name__
            and issubclass(obj, torch.nn.Module)
            and callable(getattr(obj, "from_pretrained", None))
        ):
            candidates.append(obj)

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f"{module.__name__} has multiple candidate model classes; "
            "export MODEL_CLASS explicitly."
        )
    return None


def discover_plugins() -> dict[str, ModelPlugin]:
    package = importlib.import_module(MODEL_PACKAGE)
    plugins: dict[str, ModelPlugin] = {}

    for item in pkgutil.iter_modules(package.__path__):
        if item.name.startswith("_"):
            continue
        module = importlib.import_module(f"{MODEL_PACKAGE}.{item.name}")
        model_class = _discover_model_class(module)
        if model_class is None:
            continue

        model_id = getattr(module, "MODEL_ID", None)
        if not model_id:
            # Keep plugin registration independent of the selected checkpoint.
            # Model files should declare MODEL_ID to avoid ambiguous matching.
            continue
