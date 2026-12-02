"""Unit tests for describe_image (OpenRouter vision) in xgen.infographic.client.

All OFFLINE — httpx.Client is monkeypatched so no real request is made and no
OpenRouter key is required. Covers: the vision payload shape (an image_url
content block carrying a base64 data URL), the default vision model, key-check,
and the happy-path text extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from xgen.config import AppConfig
from xgen.infographic.client import (
    DEFAULT_VISION_MODEL,
    MissingApiKeyError,
    describe_image,
)


class _FakeResponse:
    """Minimal httpx.Response stand-in."""

    def __init__(self, status_code: int, payload: dict[str, Any] | None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeClient:
    """Context-manager httpx.Client stand-in that captures the posted json."""

    def __init__(self, response: _FakeResponse) -> None:
        self._response = response
        self.last_json: dict[str, Any] | None = None
        self.last_headers: dict[str, str] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> _FakeClient:
        return self

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResponse:
        self.last_headers = headers
        self.last_json = json
        return self._response


def _patch_httpx(monkeypatch: pytest.MonkeyPatch, response: _FakeResponse) -> _FakeClient:
    import httpx

    fake = _FakeClient(response)
    monkeypatch.setattr(httpx, "Client", fake)
    return fake


def _write_png(path: Path) -> None:
    # A minimal but real PNG signature — describe_image only base64-encodes bytes.
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake-image-bytes")


def test_missing_key_raises(tmp_path: Path) -> None:
    """No key -> MissingApiKeyError (never reaches the network)."""
    img = tmp_path / "frame.png"
    _write_png(img)
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = None
    with pytest.raises(MissingApiKeyError):
        describe_image(img, "describe this", cfg)


def test_vision_payload_shape_and_default_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The user message carries a text block + an image_url data-URL block; default model used."""
    img = tmp_path / "frame.png"
    _write_png(img)
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = "vision-key"  # pragma: allowlist secret
    resp = _FakeResponse(200, {"choices": [{"message": {"content": "  a fox in snow  "}}]})
    fake = _patch_httpx(monkeypatch, resp)

    out = describe_image(img, "Describe the scene", cfg)
    assert out == "a fox in snow"  # stripped

    assert fake.last_json is not None
    assert fake.last_json["model"] == DEFAULT_VISION_MODEL  # NOT a text-only default
    messages = fake.last_json["messages"]
    assert len(messages) == 1
    content = messages[0]["content"]
    assert isinstance(content, list)
    kinds = {part["type"] for part in content}
    assert kinds == {"text", "image_url"}
    text_part = next(p for p in content if p["type"] == "text")
    assert text_part["text"] == "Describe the scene"
    image_part = next(p for p in content if p["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
    # The key is sent as a Bearer header but never surfaced in the return value.
    assert fake.last_headers is not None
    assert fake.last_headers["Authorization"] == "Bearer vision-key"


def test_model_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An explicit model overrides DEFAULT_VISION_MODEL."""
    img = tmp_path / "frame.png"
    _write_png(img)
    cfg = AppConfig(_env_file=None)
    cfg.openrouter_api_key = "k"  # pragma: allowlist secret
    resp = _FakeResponse(200, {"choices": [{"message": {"content": "x"}}]})
    fake = _patch_httpx(monkeypatch, resp)

    describe_image(img, "cap", cfg, model="openai/gpt-4o")
    assert fake.last_json is not None
    assert fake.last_json["model"] == "openai/gpt-4o"
