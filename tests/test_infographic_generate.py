"""Unit tests for xgen.infographic.generate (fence-stripping + SVG validation).

All OFFLINE — chat_completion is monkeypatched so no network is touched and no
OpenRouter key is required. Covers strip_code_fences, validate_svg (accepts
valid SVG, rejects non-XML and non-svg roots, strips <script>), and
generate_content dispatch per format.
"""

from __future__ import annotations

import pytest

from xgen.config import AppConfig
from xgen.infographic import generate as gen_mod
from xgen.infographic.generate import (
    ContentGenerationError,
    generate_content,
    strip_code_fences,
    validate_svg,
)


@pytest.fixture
def cfg() -> AppConfig:
    """AppConfig with dotenv suppressed (no real key, no output side effects)."""
    return AppConfig(_env_file=None)


class TestStripCodeFences:
    """strip_code_fences removes a single wrapping Markdown code fence."""

    def test_strips_language_fence(self) -> None:
        """A ```mermaid … ``` fence is removed, leaving the inner source."""
        assert strip_code_fences("```mermaid\ngraph TD\nA-->B\n```") == "graph TD\nA-->B"

    def test_strips_bare_fence(self) -> None:
        """A bare ``` … ``` fence is removed."""
        assert strip_code_fences("```\nx\n```") == "x"

    def test_plain_text_unchanged(self) -> None:
        """Text without fences is returned trimmed and otherwise unchanged."""
        assert strip_code_fences("  plain text  ") == "plain text"


class TestValidateSvg:
    """validate_svg enforces XML + <svg> root and strips <script>."""

    def test_accepts_valid_svg(self) -> None:
        """A well-formed <svg> document returns a string containing <svg."""
        svg = "<svg xmlns='http://www.w3.org/2000/svg'><rect width='5' height='5'/></svg>"
        out = validate_svg(svg)
        assert "<svg" in out
        assert "rect" in out

    def test_strips_script_elements(self) -> None:
        """A <script> inside the SVG is removed defensively."""
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg'>"
            "<script>alert(1)</script><rect width='5' height='5'/></svg>"
        )
        out = validate_svg(svg)
        assert "<script" not in out
        assert "rect" in out

    def test_rejects_non_xml(self) -> None:
        """Non-XML input raises ContentGenerationError."""
        with pytest.raises(ContentGenerationError):
            validate_svg("this is not xml <<<")

    def test_rejects_non_svg_root(self) -> None:
        """A valid-XML doc whose root is not <svg> raises ContentGenerationError."""
        with pytest.raises(ContentGenerationError):
            validate_svg("<html><body/></html>")


class TestGenerateContent:
    """generate_content dispatches per format and cleans the model reply."""

    def test_markdown_passthrough(self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
        """markdown returns the fence-stripped Markdown as-is."""
        monkeypatch.setattr(gen_mod, "chat_completion", lambda *a, **k: "# Title\n\nbody")
        assert generate_content("topic", "markdown", cfg) == "# Title\n\nbody"

    def test_mermaid_unfenced(self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
        """mermaid strips the code fence the model wrapped around the source."""
        monkeypatch.setattr(
            gen_mod, "chat_completion", lambda *a, **k: "```mermaid\nflowchart TD\nA-->B\n```"
        )
        assert generate_content("topic", "mermaid", cfg) == "flowchart TD\nA-->B"

    def test_svg_validated_and_script_stripped(
        self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """svg validates and strips a <script> from the model reply."""
        reply = (
            "```xml\n<svg xmlns='http://www.w3.org/2000/svg'>"
            "<script>x</script><rect width='1' height='1'/></svg>\n```"
        )
        monkeypatch.setattr(gen_mod, "chat_completion", lambda *a, **k: reply)
        out = generate_content("topic", "svg", cfg)
        assert "<svg" in out and "<script" not in out

    def test_empty_mermaid_raises(self, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty mermaid reply raises ContentGenerationError (no silent empty file)."""
        monkeypatch.setattr(gen_mod, "chat_completion", lambda *a, **k: "```\n\n```")
        with pytest.raises(ContentGenerationError):
            generate_content("topic", "mermaid", cfg)
