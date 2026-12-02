"""Unit tests for xgen.infographic.pipeline.run_infographic.

All OFFLINE — generate_content is monkeypatched so no network is touched. Covers:
the four formats each write the right file + JSON sidecar, the model override
flows through, and the InfographicSpec dimension validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xgen.config import AppConfig
from xgen.infographic import pipeline as pipeline_mod
from xgen.infographic.pipeline import InfographicSpec, run_infographic

_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20'>"
    "<rect width='20' height='20' fill='blue'/></svg>"
)


def _fake_generate(prompt: str, fmt: str, config: AppConfig, model: str | None = None) -> str:
    """Return canned content per format (records nothing; no network)."""
    if fmt in ("svg", "png"):
        return _SVG
    if fmt == "mermaid":
        return "flowchart TD\nA-->B"
    return "# Title\n\nbody"


@pytest.fixture
def cfg() -> AppConfig:
    return AppConfig(_env_file=None)


class TestSpecValidation:
    """InfographicSpec enforces prompt length and png-only dimensions."""

    def test_short_prompt_rejected(self) -> None:
        with pytest.raises(ValueError):
            InfographicSpec(prompt="ab", format="markdown")

    def test_dimensions_only_for_png(self) -> None:
        with pytest.raises(ValueError):
            InfographicSpec(prompt="a topic", format="markdown", width=800)

    def test_png_accepts_dimensions(self) -> None:
        spec = InfographicSpec(prompt="a topic", format="png", width=800, height=600)
        assert spec.width == 800 and spec.height == 600


class TestRunInfographic:
    """run_infographic writes the right output + sidecar per format."""

    @pytest.mark.parametrize(
        ("fmt", "suffix"),
        [("markdown", ".md"), ("mermaid", ".mmd"), ("svg", ".svg"), ("png", ".png")],
    )
    def test_each_format(
        self,
        cfg: AppConfig,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fmt: str,
        suffix: str,
    ) -> None:
        """Each format writes an output file with the right extension + a JSON sidecar."""
        monkeypatch.setattr(pipeline_mod, "generate_content", _fake_generate)
        spec = InfographicSpec(
            prompt="the water cycle",
            format=fmt,  # type: ignore[arg-type]
            output_dir=tmp_path,
            width=200 if fmt == "png" else None,
        )
        result = run_infographic(spec, cfg)
        assert result.path.exists()
        assert result.path.suffix == suffix
        assert result.format == fmt
        sidecar = result.path.with_suffix(".json")
        assert sidecar.exists()
        data = json.loads(sidecar.read_text())
        assert data["prompt"] == "the water cycle"
        assert data["format"] == fmt
        assert data["source"] == "openrouter"

    def test_png_is_real_raster(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The png format writes actual PNG bytes (rasterised from the SVG)."""
        monkeypatch.setattr(pipeline_mod, "generate_content", _fake_generate)
        spec = InfographicSpec(prompt="a topic", format="png", output_dir=tmp_path, width=64)
        result = run_infographic(spec, cfg)
        assert result.path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_model_override_recorded(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A per-run model override is used and recorded in the result + sidecar."""
        monkeypatch.setattr(pipeline_mod, "generate_content", _fake_generate)
        spec = InfographicSpec(
            prompt="a topic", format="markdown", output_dir=tmp_path, model="openai/gpt-4o"
        )
        result = run_infographic(spec, cfg)
        assert result.model == "openai/gpt-4o"
        data = json.loads(result.path.with_suffix(".json").read_text())
        assert data["model"] == "openai/gpt-4o"

    def test_default_model_from_config(
        self, cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no override, the configured infographic_model is used."""
        monkeypatch.setattr(pipeline_mod, "generate_content", _fake_generate)
        spec = InfographicSpec(prompt="a topic", format="markdown", output_dir=tmp_path)
        result = run_infographic(spec, cfg)
        assert result.model == cfg.infographic_model
