"""Tests for --seed option on xgen video (keyframe backend).

Why: --seed parity with xgen image ensures reproducible keyframe sequences.
What: Verifies --seed appears in --help, the value reaches the generator,
      seed=0 is preserved (not treated as falsy), and seed is omittable
      (defaults to None / random).
Test: All tests are OFFLINE — no model downloads, no real ffmpeg, no network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.models import GenerationRequest, VideoResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_video_result(tmp_path: Path) -> VideoResult:
    """Return a stub VideoResult for mock generator responses."""
    return VideoResult(
        path=tmp_path / "out.mp4",
        frame_paths=[],
        prompt="stub",
        fps=12,
        num_frames=4,
    )


@pytest.fixture
def runner() -> CliRunner:
    """Provide a Typer CliRunner for each test.

    Why: CliRunner isolates CLI invocations from the real filesystem.
    What: Returns a fresh CliRunner instance.
    Test: This fixture IS the setup for all CLI tests.
    """
    return CliRunner()


# ---------------------------------------------------------------------------
# VS1. --seed appears in xgen video --help
# ---------------------------------------------------------------------------


def test_video_seed_appears_in_help(runner: CliRunner) -> None:
    """--seed flag appears in xgen video --help output.

    Why: Users need to know --seed is available on the video command to
         produce reproducible keyframe sequences.
    What: Invoke 'xgen video --help'; assert '--seed' in stdout.
    Test: exit_code == 0 and '--seed' in result.output.
    """
    result = runner.invoke(app, ["video", "--help"])
    assert result.exit_code == 0, f"--help failed:\n{result.output}"
    assert "--seed" in result.output, (
        f"'--seed' should appear in 'xgen video --help'; got:\n{result.output}"
    )


# ---------------------------------------------------------------------------
# VS2. Seed value reaches the generator via GenerationRequest
# ---------------------------------------------------------------------------


def test_video_seed_value_reaches_generator(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI --seed value is threaded into the GenerationRequest passed to the generator.

    Why: If the seed is dropped between CLI parsing and the generator, the user
         cannot produce reproducible keyframe videos.
    What: Monkeypatch SimpleFrameVideoGenerator; invoke CLI with --seed 99999;
          assert the captured GenerationRequest has seed==99999.
    Test: captured_req.seed == 99999.
    """
    captured_reqs: list[GenerationRequest] = []

    def mock_generate(req: GenerationRequest) -> VideoResult:
        captured_reqs.append(req)
        return _make_video_result(tmp_path)

    mock_gen_instance = MagicMock()
    mock_gen_instance.generate.side_effect = mock_generate
    mock_sfvg_cls: Any = MagicMock(return_value=mock_gen_instance)

    monkeypatch.setattr("xgen.cli.SimpleFrameVideoGenerator", mock_sfvg_cls)

    result = runner.invoke(
        app,
        ["video", "a cinematic test scene", "--seed", "99999", "--output", str(tmp_path)],
    )

    assert result.exit_code == 0, f"CLI failed:\n{result.output}\nException: {result.exception}"
    assert len(captured_reqs) == 1, f"Expected 1 generate call; got {len(captured_reqs)}"
    req = captured_reqs[0]
    assert req.seed == 99999, f"Expected seed=99999; got seed={req.seed}"


# ---------------------------------------------------------------------------
# VS3. Seed=0 is preserved (not treated as falsy)
# ---------------------------------------------------------------------------


def test_video_seed_zero_is_preserved(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--seed 0 is preserved in the GenerationRequest and not treated as 'no seed'.

    Why: Python's falsy-zero trap: `req.seed or random.randint(...)` would
         silently replace seed=0 with a random value, making deterministic
         generation impossible for seed=0.
    What: Invoke CLI with --seed 0; assert captured req.seed == 0.
    Test: captured_req.seed == 0 (not None).
    """
    captured_reqs: list[GenerationRequest] = []

    def mock_generate(req: GenerationRequest) -> VideoResult:
        captured_reqs.append(req)
        return _make_video_result(tmp_path)

    mock_gen_instance = MagicMock()
    mock_gen_instance.generate.side_effect = mock_generate
    mock_sfvg_cls: Any = MagicMock(return_value=mock_gen_instance)

    monkeypatch.setattr("xgen.cli.SimpleFrameVideoGenerator", mock_sfvg_cls)

    result = runner.invoke(
        app,
        ["video", "a cinematic test scene", "--seed", "0", "--output", str(tmp_path)],
    )

    assert result.exit_code == 0, f"CLI failed:\n{result.output}\nException: {result.exception}"
    assert len(captured_reqs) == 1
    req = captured_reqs[0]
    assert req.seed == 0, (
        f"seed=0 should be preserved as 0, not replaced; got req.seed={req.seed!r}"
    )


# ---------------------------------------------------------------------------
# VS4. Omitting --seed leaves seed as None (random)
# ---------------------------------------------------------------------------


def test_video_omitted_seed_is_none(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting --seed leaves GenerationRequest.seed as None (random per run).

    Why: When no seed is provided, the video should use a fresh random seed
         on each run. GenerationRequest.seed must be None, not 0.
    What: Invoke CLI without --seed; assert captured req.seed is None.
    Test: captured_req.seed is None.
    """
    captured_reqs: list[GenerationRequest] = []

    def mock_generate(req: GenerationRequest) -> VideoResult:
        captured_reqs.append(req)
        return _make_video_result(tmp_path)

    mock_gen_instance = MagicMock()
    mock_gen_instance.generate.side_effect = mock_generate
    mock_sfvg_cls: Any = MagicMock(return_value=mock_gen_instance)

    monkeypatch.setattr("xgen.cli.SimpleFrameVideoGenerator", mock_sfvg_cls)

    result = runner.invoke(
        app,
        ["video", "a cinematic test scene", "--output", str(tmp_path)],
    )

    assert result.exit_code == 0, f"CLI failed:\n{result.output}\nException: {result.exception}"
    assert len(captured_reqs) == 1
    req = captured_reqs[0]
    assert req.seed is None, f"Omitting --seed should leave seed=None; got req.seed={req.seed!r}"
