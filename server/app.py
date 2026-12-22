"""FastAPI application and launcher for the Nerona OpenAI-compatible server."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

if __package__ in (None, ""):
    # Allow ``python server/app.py`` from the repository root as well as
    # ``python -m server`` and ``uvicorn server.app:app``.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from engine.cache.runtime import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RADIX_CACHE_CAPACITY,
    CacheConfig,
)
from engine.memory import (
    GPU_MEMORY_UTILIZATION_DEFAULT,
    GPU_MEMORY_UTILIZATION_MAX,
    GPU_MEMORY_UTILIZATION_MIN,
)
from main import discover_plugins
from server.openai_api import (
    DEFAULT_MIN_NEW_TOKENS,
    NeronaModelManager,
    OpenAIAPIError,
    OpenAIService,
    create_router,
)

logger = logging.getLogger("nerona.server")

_DTYPE_NAMES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _error_response(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


def _parse_dtype(value: str | torch.dtype | None) -> torch.dtype | None:
    if value is None or isinstance(value, torch.dtype):
        return value
    if not isinstance(value, str):
        raise TypeError("dtype must be one of float16, bfloat16, float32")
    dtype = _DTYPE_NAMES.get(value.lower())
    if dtype is None:
        raise ValueError("dtype must be one of float16, bfloat16, float32")
    return dtype


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def create_app(
    service: OpenAIService | None = None,
    *,
    manager: NeronaModelManager | None = None,
    model: str | None = None,
    gpu_memory_utilization: int | None = None,
    min_new_tokens: int | None = None,
    cache_config: CacheConfig | None = None,
    enable_paged_attention: bool | None = None,
    enable_radix_attention: bool | None = None,
    block_size: int | None = None,
    radix_cache_capacity: int | None = None,
    radix_eviction_policy: str | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
    plugins: dict | None = None,
) -> FastAPI:
    """Create the API app; service/manager injection is useful for tests."""
    if cache_config is not None and not isinstance(cache_config, CacheConfig):
        raise TypeError("cache_config must be a CacheConfig or None")
    overrides = {
        "enable_paged_attention": enable_paged_attention,
        "enable_radix_attention": enable_radix_attention,
        "block_size": block_size,
        "radix_cache_capacity": radix_cache_capacity,
        "radix_eviction_policy": radix_eviction_policy,
    }
    any_overrides = any(value is not None for value in overrides.values())
    if cache_config is not None and any_overrides:
        raise ValueError(
            "pass either cache_config or individual cache options, not both"
        )
    if cache_config is None:
        injected_manager = (
            manager
            if manager is not None
            else (
                getattr(service, "manager", None)
                if service is not None
                else None
            )
        )
        injected_config = getattr(injected_manager, "cache_config", None)
        if (
            not any_overrides
            and isinstance(injected_config, CacheConfig)
        ):
            cache_config = injected_config
        else:
            defaults = CacheConfig()
            cache_config = CacheConfig(
                enable_paged_attention=(
                    defaults.enable_paged_attention
                    if enable_paged_attention is None
                    else enable_paged_attention
                ),
                enable_radix_attention=(
                    defaults.enable_radix_attention
                    if enable_radix_attention is None
                    else enable_radix_attention
                ),
                block_size=defaults.block_size if block_size is None else block_size,
                radix_cache_capacity=(
                    defaults.radix_cache_capacity
                    if radix_cache_capacity is None
                    else radix_cache_capacity
                ),
                radix_eviction_policy=(
                    defaults.radix_eviction_policy
                    if radix_eviction_policy is None
                    else radix_eviction_policy
                ),
            )
    if service is None:
        if manager is None:
            discovered = plugins if plugins is not None else discover_plugins()
            if not discovered:
                raise RuntimeError(
                    "No Nerona models were discovered. Add plugin modules under "
                    "models/ with MODEL_ID and MODEL_CLASS."
                )
            selected_model = model if model is not None else (
                os.getenv("NERONA_MODEL") or None
            )
            if selected_model is not None and selected_model not in discovered:
                raise ValueError(
                    f"model {selected_model!r} was not discovered; available: "
                    f"{', '.join(sorted(discovered))}"
                )
            model_ids = [selected_model] if selected_model is not None else None
            utilization = (
                gpu_memory_utilization
                if gpu_memory_utilization is not None
                else _env_int(
                    "NERONA_GPU_MEMORY_UTILIZATION",
                    GPU_MEMORY_UTILIZATION_DEFAULT,
                )
            )
            selected_min_new_tokens = (
                min_new_tokens
                if min_new_tokens is not None
                else _env_int(
                    "NERONA_MIN_NEW_TOKENS",
                    DEFAULT_MIN_NEW_TOKENS,
                )
            )
            selected_device = device
            if selected_device is None:
                selected_device = os.getenv("NERONA_DEVICE") or None
            selected_dtype = dtype
            if selected_dtype is None:
                selected_dtype = os.getenv("NERONA_DTYPE") or None
            manager = NeronaModelManager(
                discovered,
                model_ids=model_ids,
                default_model=selected_model,
                device=selected_device,
                dtype=_parse_dtype(selected_dtype),
                gpu_memory_utilization=utilization,
                min_new_tokens=selected_min_new_tokens,
                cache_config=cache_config,
            )
            service = OpenAIService(manager)
        else:
            manager_config = getattr(manager, "cache_config", None)
            if (
                cache_config is not None
                and manager_config is not None
                and cache_config != manager_config
            ):
                raise ValueError(
                    "cache_config does not match the injected manager configuration"
                )
            service = OpenAIService(manager, min_new_tokens=min_new_tokens)
    else:
        active_manager = manager if manager is not None else service.manager
        manager_config = getattr(active_manager, "cache_config", None)
        if (
            manager_config is not None
            and cache_config is not None
            and cache_config != manager_config
        ):
            raise ValueError(
                "cache_config does not match the injected manager configuration"
            )

    active_manager = service.manager

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            close = getattr(active_manager, "close", None)
            if callable(close):
                close()

    app = FastAPI(
        title="Nerona OpenAI-compatible API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = service

    @app.exception_handler(OpenAIAPIError)
    async def openai_error_handler(_: Request, exc: OpenAIAPIError) -> JSONResponse:
        return _error_response(
            exc.status_code,
            exc.message,
            error_type=exc.error_type,
            param=exc.param,
            code=exc.code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first.get("loc", ()))
            message = f"{location}: {first.get('msg', 'invalid request')}"
            param = location or None
        else:
            message = "invalid request"
            param = None
        return _error_response(
            400,
            message,
            param=param,
            code="invalid_request_error",
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        error_type = "server_error" if exc.status_code >= 500 else "invalid_request_error"
        code = "not_found" if exc.status_code == 404 else None
        return _error_response(
            exc.status_code,
            detail,
            error_type=error_type,
            code=code,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled server error")
        return _error_response(
            500,
            f"internal server error: {exc}",
            error_type="server_error",
            code="internal_error",
        )

    app.include_router(create_router(service))
    return app


app = create_app()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Nerona OpenAI-compatible API server."
    )
    parser.add_argument(
        "--host",
        default=os.getenv("NERONA_HOST", "127.0.0.1"),
        help="bind address (default: 127.0.0.1 or NERONA_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_env_int("NERONA_PORT", 8000),
        help="bind port (default: 8000 or NERONA_PORT)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("NERONA_MODEL") or None,
        help="serve only this discovered model ID (default: all discovered models)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=int,
        default=_env_int(
            "NERONA_GPU_MEMORY_UTILIZATION", GPU_MEMORY_UTILIZATION_DEFAULT
        ),
        help=(
            f"GPU memory budget percentage "
            f"({GPU_MEMORY_UTILIZATION_MIN}-{GPU_MEMORY_UTILIZATION_MAX}, "
            f"default: {GPU_MEMORY_UTILIZATION_DEFAULT})"
        ),
    )
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=_env_int("NERONA_MIN_NEW_TOKENS", DEFAULT_MIN_NEW_TOKENS),
        help=(
            "minimum completion tokens to generate before EOS/stop tokens may "
            f"end generation (default: {DEFAULT_MIN_NEW_TOKENS} or "
            "NERONA_MIN_NEW_TOKENS)"
        ),
    )
    parser.add_argument(
        "--device",
        default=os.getenv("NERONA_DEVICE") or None,
        help="torch device such as cuda, cuda:0, or cpu (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default=os.getenv("NERONA_DTYPE") or None,
        help="model compute/load dtype (default: float16 on CUDA, float32 on CPU)",
    )
    parser.add_argument(
        "--enable-paged-attention",
        action="store_true",
        help=(
            "store full-attention KV in fixed-size paged blocks "
            "(default: disabled)"
        ),
    )
    parser.add_argument(
        "--enable-radix-attention",
        action="store_true",
        help=(
            "cache token-ID prefixes and model states for cross-request reuse "
            "(default: disabled)"
        ),
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help=(
            "tokens per physical block when PagedAttention is enabled "
            f"(default: {DEFAULT_BLOCK_SIZE})"
        ),
    )
    parser.add_argument(
        "--radix-cache-capacity",
        type=int,
        default=DEFAULT_RADIX_CACHE_CAPACITY,
        help=(
            "maximum cached prefix tokens when RadixAttention is enabled "
            f"(default: {DEFAULT_RADIX_CACHE_CAPACITY})"
        ),
    )
    parser.add_argument(
        "--log-level",
        default=os.getenv("NERONA_LOG_LEVEL", "info").lower(),
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="uvicorn log level",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if not (
        GPU_MEMORY_UTILIZATION_MIN
        <= args.gpu_memory_utilization
        <= GPU_MEMORY_UTILIZATION_MAX
    ):
        parser.error(
            f"--gpu-memory-utilization must be between "
            f"{GPU_MEMORY_UTILIZATION_MIN} and {GPU_MEMORY_UTILIZATION_MAX}"
        )
    if args.min_new_tokens < 0:
        parser.error("--min-new-tokens must be >= 0")
    if args.block_size <= 0:
        parser.error("--block-size must be > 0")
    if args.radix_cache_capacity <= 0:
        parser.error("--radix-cache-capacity must be > 0")
    try:
        cache_config = CacheConfig(
            enable_paged_attention=args.enable_paged_attention,
            enable_radix_attention=args.enable_radix_attention,
            block_size=args.block_size,
            radix_cache_capacity=args.radix_cache_capacity,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    create_kwargs = {
        "model": args.model,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "min_new_tokens": args.min_new_tokens,
        "device": args.device,
        "dtype": args.dtype,
    }
    if cache_config != CacheConfig():
        create_kwargs["cache_config"] = cache_config
    try:
        application = create_app(**create_kwargs)
    except (ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
