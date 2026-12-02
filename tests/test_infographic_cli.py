"""Unit tests for `xflux infographic` (xgen.infographic.cli).

All OFFLINE — run_infographic / the OpenRouter client are patched so no network
is touched. Covers: --help works offline (no httpx/resvg/pipeline import), the
success path (Rich + --json), and the missing-key error path surfacing the
actionable OPENROUTER_API_KEY message.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from typer.testing import CliRunner

from xgen.cli import app
from xgen.infographic.pipeline import InfographicResult, InfographicSpec

runner = CliRunner()


def _fake_result(tmp_path: Path, fmt: str = "markdown") -> InfographicResult:
    out = tmp_path / f"out.{'md' if fmt == 'markdown' else fmt}"
    out.write_text("content")
    return InfographicResult(path=out, format=fmt, model="anthropic/claude-sonnet-4.5", prompt="x")


class TestHelpOffline:
    """`xflux infographic --help` works without heavy imports or a key."""

    def test_help_exit_zero(self) -> None:
        result = runner.invoke(app, ["infographic", "--help"])
        assert result.exit_code == 0
        assert "infographic" in result.stdout.lower()

    def test_generate_help(self) -> None:
        result = runner.invoke(app, ["infographic", "generate", "--help"])
        assert result.exit_code == 0
        assert "--format" in result.stdout


class TestGenerateSuccess:
    """The success path builds a spec and renders the result."""

    def test_rich_output(self, tmp_path: Path) -> None:
        def fake_run(spec: InfographicSpec, config: Any) -> InfographicResult:
            assert spec.prompt == "the water cycle"
            assert spec.format == "svg"
            return _fake_result(tmp_path, "svg")

        with patch("xgen.infographic.pipeline.run_infographic", side_effect=fake_run):
            result = runner.invoke(
                app, ["infographic", "generate", "the water cycle", "--format", "svg"]
            )
        assert result.exit_code == 0
        assert "Infographic generated" in result.stdout

    def test_json_output(self, tmp_path: Path) -> None:
        def fake_run(spec: InfographicSpec, config: Any) -> InfographicResult:
            return _fake_result(tmp_path, "markdown")

        with patch("xgen.infographic.pipeline.run_infographic", side_effect=fake_run):
            result = runner.invoke(app, ["infographic", "generate", "some topic", "--json"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["format"] == "markdown"
        assert payload["model"] == "anthropic/claude-sonnet-4.5"


class TestMissingKey:
    """The missing-key path surfaces the actionable message, exit code 1."""

    def test_missing_key_message(self, tmp_path: Path) -> None:
        from xgen.infographic import generate as gen_mod
        from xgen.infographic.client import MissingApiKeyError

        def raise_missing(*args: Any, **kwargs: Any) -> str:
            raise MissingApiKeyError()

        # -o keeps this test off the default output dir, which lives on an
        # external volume. run_infographic validates that directory before it
        # calls the client (#111), so without -o an unmounted volume — not the
        # missing key — is what this test would be asserting about.
        with patch.object(gen_mod, "chat_completion", side_effect=raise_missing):
            result = runner.invoke(
                app,
                [
                    "infographic",
                    "generate",
                    "a topic",
                    "--format",
                    "markdown",
                    "-o",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 1
        assert "OPENROUTER_API_KEY" in result.stdout
        assert ".env.local" in result.stdout


class TestValidationErrors:
    """Invalid flag combinations exit 1 with a clean message (no traceback)."""

    def test_dimensions_on_non_png(self) -> None:
        result = runner.invoke(
            app, ["infographic", "generate", "a topic", "--format", "markdown", "--width", "800"]
        )
        assert result.exit_code == 1
        assert "png" in result.stdout.lower()
