"""Unit tests for xgen.infographic.render (Markdown->HTML, SVG->PNG).

render_markdown is the extracted shared helper the Lightbox README renderer now
imports; its sanitisation behaviour is asserted here (the same guarantees the
lightbox tests rely on). rasterize_svg is exercised against a tiny inline SVG
(resvg-py is a hard dependency with a self-contained wheel, so this runs
offline; guarded so the suite still passes if the wheel is somehow absent).
"""

from __future__ import annotations

import importlib.util

import pytest

from xgen.infographic.render import RasterizeError, rasterize_svg, render_markdown

_RESVG_AVAILABLE = importlib.util.find_spec("resvg_py") is not None


class TestRenderMarkdown:
    """render_markdown renders and sanitises Markdown (shared with lightbox)."""

    def test_renders_heading_and_table(self) -> None:
        """Headings and tables render to their HTML elements."""
        html = render_markdown("# Title\n\n| a | b |\n|---|---|\n| 1 | 2 |")
        assert "<h1" in html
        assert "<table" in html

    def test_strips_script(self) -> None:
        """A <script> in the source never survives into the output HTML."""
        assert "<script" not in render_markdown("<script>alert(1)</script>")

    def test_strips_onerror(self) -> None:
        """Event-handler attributes are stripped by the nh3 sanitiser."""
        assert "onerror" not in render_markdown("<img src=x onerror=alert(1)>").lower()

    def test_strips_javascript_url(self) -> None:
        """javascript: URLs are stripped from links."""
        assert "javascript:" not in render_markdown("[x](javascript:alert(1))").lower()


class TestRasterizeSvg:
    """rasterize_svg turns an SVG document into PNG bytes via resvg-py."""

    @pytest.mark.skipif(not _RESVG_AVAILABLE, reason="resvg-py not installed")
    def test_tiny_svg_to_png(self) -> None:
        """A minimal inline SVG rasterises to bytes with a PNG signature."""
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20'>"
            "<rect width='20' height='20' fill='red'/></svg>"
        )
        png = rasterize_svg(svg, width=20, height=20)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

    @pytest.mark.skipif(not _RESVG_AVAILABLE, reason="resvg-py not installed")
    def test_malformed_svg_raises(self) -> None:
        """A non-SVG string surfaces as a RasterizeError, not a native panic."""
        with pytest.raises(RasterizeError):
            rasterize_svg("definitely not svg")
