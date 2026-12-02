"""Unit tests for `xflux video-extend` (the top-level video-extend command).

All tests are OFFLINE — run_video_extend() is monkeypatched so no ffmpeg,
OpenRouter, or Wan/mlx work ever executes. Covers: --help offline import, flag
parsing into VideoExtendSpec, --json output shape, and the missing-source
error path.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.video_extend import pipeline as vep
from xgen.video_extend.pipeline import VideoExtendResult, VideoExtendSpec

runner = CliRunner()


def _make_source(tmp_path: Path) -> Path:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"FAKE-VIDEO")
    return src


def _make_result(source: Path, tmp_path: Path, **overrides: Any) -> VideoExtendResult:
    out_path = tmp_path / "clip_extended.mp4"
    out_path.write_bytes(b"OUT")
    defaults: dict[str, Any] = {
        "path": out_path,
        "source": source,
        "description": "the camera drifts forward",
        "prompt_provided": False,
        "vision_model": "anthropic/claude-sonnet-4.5",
        "seed": None,
        "num_frames": 81,
        "fps": 16,
        "width": None,
        "height": None,
        "generated_at": datetime.now(UTC),
    }
    defaults.update(overrides)
    return VideoExtendResult(**defaults)


class TestHelpOffline:
    """`xflux video-extend --help` works without importing ffmpeg/Wan/httpx."""

    def test_help_exits_zero(self) -> None:
        result = runner.invoke(app, ["video-extend", "--help"])
        assert result.exit_code == 0, result.output
        for flag in ("--prompt", "--frames", "--seed", "--vision-model", "--json"):
            assert flag in result.output


class TestFlagParsing:
    """Flags map onto the VideoExtendSpec passed to run_video_extend."""

    def test_flags_build_spec(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        src = _make_source(tmp_path)
        captured: dict[str, VideoExtendSpec] = {}

        def fake_run(spec: VideoExtendSpec, config: object) -> VideoExtendResult:
            captured["spec"] = spec
            return _make_result(src, tmp_path)

        monkeypatch.setattr(vep, "run_video_extend", fake_run)
        result = runner.invoke(
            app,
            [
                "video-extend",
                str(src),
                "--prompt",
                "dolly in",
                "--frames",
                "41",
                "--seed",
                "7",
                "--width",
                "832",
                "--height",
                "480",
                "--vision-model",
                "openai/gpt-4o",
            ],
        )
        assert result.exit_code == 0, result.output
        spec = captured["spec"]
        assert spec.source == src
        assert spec.prompt == "dolly in"
        assert spec.frames == 41
        assert spec.seed == 7
        assert spec.width == 832
        assert spec.height == 480
        assert spec.vision_model == "openai/gpt-4o"


class TestJsonOutput:
    """--json emits the VideoExtendResult's stable JSON shape."""

    def test_json_shape(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        src = _make_source(tmp_path)
        monkeypatch.setattr(
            vep, "run_video_extend", lambda spec, config: _make_result(src, tmp_path)
        )
        result = runner.invoke(app, ["video-extend", str(src), "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["source"] == str(src)
        assert data["description"] == "the camera drifts forward"
        assert data["num_frames"] == 81
        assert data["fps"] == 16
        assert data["prompt_provided"] is False


class TestErrors:
    """Error paths exit 1 with a red message, never a traceback."""

    def test_missing_source_exits_one(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["video-extend", str(tmp_path / "nope.mp4")])
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_runtime_error_exits_one(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        src = _make_source(tmp_path)

        def boom(spec: VideoExtendSpec, config: object) -> VideoExtendResult:
            raise RuntimeError("wan venv missing")

        monkeypatch.setattr(vep, "run_video_extend", boom)
        result = runner.invoke(app, ["video-extend", str(src)])
        assert result.exit_code == 1
        assert "wan venv missing" in result.output
