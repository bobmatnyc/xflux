"""Tests for build_interpolate_filtergraph in xgen.project.tween (offline).

Why: The interpolate motion tier builds an ffmpeg minterpolate filtergraph; it must
     be deterministic and carry the requested fps so the orchestrator can mock and
     dispatch it without a GPU.
What: Exercises build_interpolate_filtergraph for content and determinism.
Test: See individual test docstrings.
"""

from __future__ import annotations

from xgen.project.tween import build_interpolate_filtergraph


class TestBuildInterpolateFiltergraph:
    def test_contains_minterpolate(self) -> None:
        """Filtergraph uses ffmpeg minterpolate (mci mode)."""
        fg = build_interpolate_filtergraph(12)
        assert "minterpolate" in fg
        assert "mi_mode=mci" in fg

    def test_contains_fps(self) -> None:
        """The requested fps is embedded in the filtergraph."""
        fg = build_interpolate_filtergraph(12)
        assert "fps=12" in fg

    def test_deterministic(self) -> None:
        """Same inputs → identical filtergraph string."""
        assert build_interpolate_filtergraph(12) == build_interpolate_filtergraph(12)
