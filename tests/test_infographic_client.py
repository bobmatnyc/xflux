"""Unit tests for xgen.infographic.client (OpenRouter transport).

All OFFLINE — httpx.Client is monkeypatched with a fake so no real request is
made and no OpenRouter key is required. Covers: missing-key error (actionable
message, key never leaked), a happy-path completion, a non-2xx error, and an
empty-completion guard.
"""

from __future__ import annotations

from typing import Any

import pytest

from xgen.config import AppConfig
from xgen.infographic.client import (
    MissingApiKeyError,
    OpenRouterError,
    OpenRouterHTTPError,
    chat_completion,
)


class _FakeResponse:
    """Minimal httpx.Response stand-in for the client under test."""

    def __init__(self, status_code: int, payload: dict[str, Any] | None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeClient:
    """Context-manager httpx.Client stand-in returning a canned response."""

    def __init__(self, response: _FakeResponse) -> None:
        self._response = response
        self.last_headers: dict[str, str] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> _FakeClient:
        return self

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResponse:
        self.last_headers = headers
        return self._response


def _patch_httpx(monkeypatch: pytest.MonkeyPatch, response: _FakeResponse) -> _FakeClient:
    """Patch httpx.Client so chat_completion's lazy `import httpx` sees the fake."""
    import httpx

    fake = _FakeClient(response)
    monkeypatch.setattr(httpx, "Client", fake)
    return fake


def test_missing_key_raises_actionable_error() -> None:
    """No configured key -> MissingApiKeyError naming OPENROUTER_API_KEY and .env.local."""
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = None
    with pytest.raises(MissingApiKeyError) as exc:
        chat_completion("sys", "user", cfg)
    msg = str(exc.value)
    assert "OPENROUTER_API_KEY" in msg
    assert ".env.local" in msg
    assert isinstance(exc.value, OpenRouterError)


def test_happy_path_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 200 with a normal envelope returns the stripped assistant content."""
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = "test-key-transport"  # pragma: allowlist secret
    resp = _FakeResponse(200, {"choices": [{"message": {"content": "  hello  "}}]})
    fake = _patch_httpx(monkeypatch, resp)
    out = chat_completion("sys", "user", cfg, model="test/model")
    assert out == "hello"
    # The key is sent as a Bearer header but never surfaced in return values.
    assert fake.last_headers is not None
    assert fake.last_headers["Authorization"] == "Bearer test-key-transport"


def test_http_error_surfaces_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-2xx response raises OpenRouterHTTPError carrying the status code."""
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = "test-key-transport"  # pragma: allowlist secret
    resp = _FakeResponse(429, {"error": {"message": "rate limited"}})
    _patch_httpx(monkeypatch, resp)
    with pytest.raises(OpenRouterHTTPError) as exc:
        chat_completion("sys", "user", cfg)
    assert exc.value.status_code == 429
    assert "rate limited" in str(exc.value)
    # Key must never appear in an error message.
    assert "test-key-transport" not in str(exc.value)


def test_empty_completion_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty completion raises rather than returning '' silently."""
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = "test-key-transport"  # pragma: allowlist secret
    resp = _FakeResponse(200, {"choices": [{"message": {"content": "   "}}]})
    _patch_httpx(monkeypatch, resp)
    with pytest.raises(OpenRouterHTTPError):
        chat_completion("sys", "user", cfg)
