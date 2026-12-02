"""Tests for the render_infographic MCP tool (mcp extra).

All OFFLINE — xgen.infographic.pipeline.run_infographic is monkeypatched so no
network is touched. Mirrors tests/test_mcp.py's in-process call_tool style
(asyncio.run, no MCP client needed). Covers: the tool is registered; a valid
call returns the shaped dict; validation errors and domain errors surface as
ToolError.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from xgen.config import AppConfig
from xgen.infographic.pipeline import InfographicResult


@pytest.fixture(autouse=True, scope="session")
def _preload_mcp_sdk_at_session_start() -> None:
    """Pre-load the mcp SDK once (see tests/test_mcp.py for the rationale)."""
    from mcp.server.fastmcp import FastMCP  # noqa: F401, PLC0415
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: F401, PLC0415


@pytest.fixture
def cfg() -> AppConfig:
    return AppConfig(_env_file=None)


def _fake_run(tmp_path: Path):
    def _run(spec: object, config: AppConfig) -> InfographicResult:
        out = tmp_path / "ig.md"
        out.write_text("content")
        return InfographicResult(
            path=out, format="markdown", model="anthropic/claude-sonnet-4.5", prompt="topic"
        )

    return _run


def test_tool_registered(cfg: AppConfig) -> None:
    """render_infographic is registered alongside generate_image/list_models."""
    from xgen.mcp import create_mcp_server

    server = create_mcp_server(cfg)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert "render_infographic" in names


def test_valid_call_returns_shaped_dict(
    cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid call returns {path, format, model, prompt}."""
    import xgen.infographic.pipeline as pipeline_mod
    from xgen.mcp import create_mcp_server

    monkeypatch.setattr(pipeline_mod, "run_infographic", _fake_run(tmp_path))
    server = create_mcp_server(cfg)
    _, structured = asyncio.run(
        server.call_tool("render_infographic", {"prompt": "the water cycle", "format": "markdown"})
    )
    assert {"path", "format", "model", "prompt"}.issubset(structured.keys())
    assert structured["format"] == "markdown"


def test_short_prompt_raises_tool_error(cfg: AppConfig) -> None:
    """A too-short prompt surfaces as ToolError."""
    from mcp.server.fastmcp.exceptions import ToolError

    from xgen.mcp import create_mcp_server

    server = create_mcp_server(cfg)
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("render_infographic", {"prompt": "ab"}))


def test_bad_format_raises_tool_error(cfg: AppConfig) -> None:
    """An unsupported format surfaces as ToolError."""
    from mcp.server.fastmcp.exceptions import ToolError

    from xgen.mcp import create_mcp_server

    server = create_mcp_server(cfg)
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("render_infographic", {"prompt": "a topic", "format": "gif"}))


def test_domain_error_surfaces_as_tool_error(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OpenRouterError from the pipeline surfaces as ToolError (no traceback)."""
    from mcp.server.fastmcp.exceptions import ToolError

    import xgen.infographic.pipeline as pipeline_mod
    from xgen.infographic.client import MissingApiKeyError
    from xgen.mcp import create_mcp_server

    def boom(spec: object, config: AppConfig) -> InfographicResult:
        raise MissingApiKeyError()

    monkeypatch.setattr(pipeline_mod, "run_infographic", boom)
    server = create_mcp_server(cfg)
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("render_infographic", {"prompt": "a topic"}))
