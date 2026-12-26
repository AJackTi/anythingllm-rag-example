"""Configuration loading and validation for anythingllm-rag-example."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values

DEFAULT_BASE_URL = "http://127.0.0.1:3001"


class ConfigError(ValueError):
    """Raised when AnythingLLM client configuration is invalid."""


def _validate_base_url(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(
            f"Invalid ANYTHINGLLM_BASE_URL={raw!r}. Must be an http:// or https:// URL with host."
        )
    try:
        parsed.port  # raises ValueError when not a number or out of range
        httpx.URL(cleaned)
    except (ValueError, httpx.InvalidURL) as exc:
        raise ConfigError(f"Invalid ANYTHINGLLM_BASE_URL={raw!r}: {exc}") from None
    return cleaned


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the AnythingLLM REST/SSE client."""

    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = field(default=None, repr=False)
    workspace_slug: str | None = None
    docs_dir: Path = Path("data/docs")
    timeout_seconds: float = 60.0
    max_upload_bytes: int = 10 * 1024 * 1024

    def __post_init__(self) -> None:
        normalized = _validate_base_url(self.base_url)
        object.__setattr__(self, "base_url", normalized)
        if self.api_key and not (self.api_key.isascii() and self.api_key.isprintable() and " " not in self.api_key):
            # Never echo the value: it would otherwise reach an HTTP error message.
            raise ConfigError(
                "Invalid ANYTHINGLLM_API_KEY. It must not contain spaces, line breaks or non-ASCII characters."
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ConfigError(
                f"Invalid ANYTHINGLLM_TIMEOUT_SECONDS={self.timeout_seconds!r}. Must be finite and > 0."
            )
        if self.max_upload_bytes <= 0:
            raise ConfigError(
                f"Invalid ANYTHINGLLM_MAX_UPLOAD_MB / max_upload_bytes={self.max_upload_bytes}. Must be > 0."
            )


def _get_env(env_map: dict[str, str], name: str, default: str = "") -> str:
    return env_map.get(name, default).strip()


def _parse_float(env_map: dict[str, str], name: str, default: float) -> float:
    raw = _get_env(env_map, name)
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {name}={raw!r}.") from exc
    if not math.isfinite(val) or val <= 0:
        raise ConfigError(f"Invalid {name}={raw!r}. Must be a finite number > 0.")
    return val


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from optional `.env` and process env without mutating `os.environ`."""
    if env_file is not None:
        target_env = env_file
    else:
        env_override = os.getenv("RAG_ENV_FILE", "").strip()
        target_env = Path(env_override) if env_override else Path(".env")

    merged: dict[str, str] = {}
    if target_env.is_file():
        for k, v in dotenv_values(target_env).items():
            if v is not None:
                merged[k] = v
    merged.update(os.environ)

    base_url = _get_env(merged, "ANYTHINGLLM_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    timeout_seconds = _parse_float(merged, "ANYTHINGLLM_TIMEOUT_SECONDS", 60.0)
    max_upload_mb = _parse_float(merged, "ANYTHINGLLM_MAX_UPLOAD_MB", 10.0)

    return Settings(
        base_url=base_url,
        api_key=_get_env(merged, "ANYTHINGLLM_API_KEY") or None,
        workspace_slug=_get_env(merged, "ANYTHINGLLM_WORKSPACE_SLUG") or None,
        docs_dir=Path(_get_env(merged, "ANYTHINGLLM_DOCS_DIR") or "data/docs"),
        timeout_seconds=timeout_seconds,
        max_upload_bytes=int(max_upload_mb * 1024 * 1024),
    )
