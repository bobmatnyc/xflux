"""Tests for --json machine-readable output on video, batch, and personas commands.

Why: Agents depend on --json surfaces emitting valid JSON with documented keys
     and no human-readable text that would break downstream JSON parsing. Each
     surface must be independently verified offline (no model downloads).
What: Monkeypatches the generate seam so no real generation ever runs. Tests
     assert: (a) stdout is parseable JSON, (b) required keys are present,
     (c) stdout has no human-readable Rich-panel text mixed in.
Test: All tests run via `make check` with no network and no model downloads.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.generators.image import MFluxImageGenerator
from xgen.generators.video import SimpleFrameVideoGenerator
from xgen.models import ImageResult, VideoResult
from xgen.personas.cli import personas_app

runner = CliRunner()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VIDEO_REQUIRED_KEYS = {
    "video_path",
    "prompt",
    "seed",
    "model",
    "backend",
    "frames",
    "fps",
    "width",
    "height",
    "frame_paths",
}

_BATCH_ENTRY_REQUIRED_KEYS = {"prompt", "path", "seed", "model"}

_PERSONAS_LIST_ENTRY_KEYS = {"name", "description", "skill_count", "installed"}

_PERSONAS_INSTALL_KEYS = {"installed", "skipped", "location"}


def _fake_image_result(tmp_path: Path) -> ImageResult:
    """Return a stub ImageResult with deterministic values.

    Why: Provides a valid ImageResult without real generation.
    What: Creates a PNG placeholder file at tmp_path/out.png and returns
         an ImageResult pointing at it.
    Test: Use as the return_value for patched MFluxImageGenerator.generate().
    """
    out = tmp_path / "out.png"
    out.touch()
    return ImageResult(
        path=out,
        prompt="a red fox in snow",
        seed=42,
        model="zimage-turbo",
        steps=4,
        guidance=0.0,
        width=512,
        height=512,
    )


def _fake_video_result(tmp_path: Path) -> VideoResult:
    """Return a stub VideoResult for the mflux keyframe backend.

    Why: Provides a valid VideoResult without real generation or ffmpeg.
    What: Creates a placeholder MP4 file and returns a VideoResult with
         three fake frame paths.
    Test: Use as return_value for patched SimpleFrameVideoGenerator.generate().
    """
    vid = tmp_path / "out.mp4"
    vid.touch()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(exist_ok=True)
    frame_paths = [frames_dir / f"frame_{i:04d}.png" for i in range(3)]
    for fp in frame_paths:
        fp.touch()
    return VideoResult(
        path=vid,
        prompt="aurora borealis time-lapse",
        num_frames=3,
        fps=12,
        frame_paths=frame_paths,
    )


def _fake_wan_video_result(tmp_path: Path) -> VideoResult:
    """Return a stub VideoResult for the Wan subprocess backend.

    Why: Wan produces a single MP4 with no materialised frames.
    What: Creates a placeholder MP4; returns VideoResult with empty frame_paths.
    Test: Use as return_value for patched WanVideoGenerator.generate().
    """
    vid = tmp_path / "wan_out.mp4"
    vid.touch()
    return VideoResult(
        path=vid,
        prompt="ocean waves at sunset",
        num_frames=81,
        fps=16,
        frame_paths=[],
    )


# ---------------------------------------------------------------------------
# --help flags: verify --json appears in each command's help text
# ---------------------------------------------------------------------------


class TestHelpFlags:
    """--json flag must appear in the help text for every new surface."""

    def test_video_help_shows_json(self) -> None:
        """xgen video --help documents --json.

        Why: Agents must be able to discover the flag from --help.
        What: Invokes 'xgen video --help'; asserts "--json" in output.
        Test: "--json" in result.output.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, result.output
        assert "--json" in result.output

    def test_batch_help_shows_json(self) -> None:
        """xgen batch --help documents --json.

        Why: Agents must be able to discover the flag from --help.
        What: Invokes 'xgen batch --help'; asserts "--json" in output.
        Test: "--json" in result.output.
        """
        result = runner.invoke(app, ["batch", "--help"])
        assert result.exit_code == 0, result.output
        assert "--json" in result.output

    def test_personas_list_help_shows_json(self) -> None:
        """xgen personas list --help documents --json.

        Why: Agents must be able to discover the flag from --help.
        What: Invokes 'xgen personas list --help'; asserts "--json" in output.
        Test: "--json" in result.output.
        """
        result = runner.invoke(personas_app, ["list", "--help"])
        assert result.exit_code == 0, result.output
        assert "--json" in result.output

    def test_personas_install_help_shows_json(self) -> None:
        """xgen personas install --help documents --json.

        Why: Agents must be able to discover the flag from --help.
        What: Invokes 'xgen personas install --help'; asserts "--json" in output.
        Test: "--json" in result.output.
        """
        result = runner.invoke(personas_app, ["install", "--help"])
        assert result.exit_code == 0, result.output
        assert "--json" in result.output


# ---------------------------------------------------------------------------
# video --json (mflux backend)
# ---------------------------------------------------------------------------


class TestVideoJsonOutput:
    """xgen video --json emits valid JSON with documented keys."""

    def test_video_mflux_json_is_valid(self, tmp_path: Path) -> None:
        """video --json emits parseable JSON.

        Why: Any non-JSON bytes in stdout break downstream tools.
        What: Invoke 'xgen video ... --json' with mocked generator; parse stdout
             as JSON; assert no exception.
        Test: json.loads(result.output) succeeds.
        """
        fake_result = _fake_video_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(SimpleFrameVideoGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                [
                    "video",
                    "aurora borealis time-lapse",
                    "--model",
                    "zimage-turbo",
                    "--frames",
                    "3",
                    "--json",
                    "--output",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data, dict)

    def test_video_mflux_json_has_required_keys(self, tmp_path: Path) -> None:
        """video --json output includes all documented keys.

        Why: Downstream agents rely on a stable schema; missing keys break integrations.
        What: Invoke with --json; parse JSON; assert every required key is present.
        Test: _VIDEO_REQUIRED_KEYS.issubset(data.keys()).
        """
        fake_result = _fake_video_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(SimpleFrameVideoGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                [
                    "video",
                    "aurora borealis time-lapse",
                    "--model",
                    "zimage-turbo",
                    "--frames",
                    "3",
                    "--json",
                    "--output",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        missing = _VIDEO_REQUIRED_KEYS - data.keys()
        assert not missing, f"video --json missing keys: {missing}"

    def test_video_mflux_json_values(self, tmp_path: Path) -> None:
        """video --json values match CLI params and VideoResult fields.

        Why: Verifies the data flows correctly from CLI args + VideoResult
             into the JSON output dict.
        What: Invoke with explicit seed/model/backend; assert JSON values match.
        Test: data["model"] == "zimage-turbo"; data["backend"] == "mflux";
             data["seed"] == 7; data["frames"] == 3.
        """
        fake_result = _fake_video_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(SimpleFrameVideoGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                [
                    "video",
                    "aurora borealis time-lapse",
                    "--model",
                    "zimage-turbo",
                    "--frames",
                    "3",
                    "--seed",
                    "7",
                    "--json",
                    "--output",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert data["model"] == "zimage-turbo"
        assert data["backend"] == "mflux"
        assert data["seed"] == 7
        assert data["frames"] == 3
        assert isinstance(data["frame_paths"], list)
        assert len(data["frame_paths"]) == 3

    def test_video_mflux_json_no_human_text(self, tmp_path: Path) -> None:
        """video --json stdout contains only valid JSON — no Rich panel text.

        Why: Human text ('Video generated', panel borders) would break JSON parsing.
        What: Invoke with --json; assert stdout starts with '{' and 'Video generated'
             not in stdout.
        Test: result.output.strip().startswith("{") and "Video generated" not in output.
        """
        fake_result = _fake_video_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(SimpleFrameVideoGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                [
                    "video",
                    "aurora borealis time-lapse",
                    "--model",
                    "zimage-turbo",
                    "--frames",
                    "3",
                    "--json",
                    "--output",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        assert result.output.strip().startswith("{"), (
            f"stdout should start with '{{', got: {result.output[:80]!r}"
        )
        assert "Video generated" not in result.output
        assert "xgen video" not in result.output  # no panel title

    def test_video_json_epilog_in_help(self) -> None:
        """video --help includes example invocations in the epilog.

        Why: Agents use the epilog to learn the correct calling conventions.
        What: Invokes 'xgen video --help'; asserts at least one example line
             containing '--json' appears after 'Examples:'.
        Test: 'Examples:' and '--json' both appear in output.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, result.output
        assert "Examples:" in result.output
        assert "--json" in result.output


# ---------------------------------------------------------------------------
# batch --json
# ---------------------------------------------------------------------------


class TestBatchJsonOutput:
    """xgen batch --json emits a valid JSON array of per-prompt results."""

    def test_batch_json_is_valid_array(self, tmp_path: Path) -> None:
        """batch --json emits a parseable JSON array.

        Why: Downstream tools iterate the array; invalid JSON breaks everything.
        What: Write 2-prompt file; invoke 'xgen batch --json'; parse as JSON array.
        Test: json.loads(result.output) is a list.
        """
        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("a red fox in snow\na snowy mountain peak\n", encoding="utf-8")

        fake_result = _fake_image_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(MFluxImageGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                ["batch", str(prompts_file), "--json", "--output", str(tmp_path)],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data, list), f"Expected list, got {type(data)}"

    def test_batch_json_one_entry_per_prompt(self, tmp_path: Path) -> None:
        """batch --json array has one entry per successfully generated image.

        Why: The array length must match the prompt count for reliable scripting.
        What: Write 3-prompt file; invoke with --json; assert array length == 3.
        Test: len(data) == 3.
        """
        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("prompt one\nprompt two\nprompt three\n", encoding="utf-8")

        fake_result = _fake_image_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(MFluxImageGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                ["batch", str(prompts_file), "--json", "--output", str(tmp_path)],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert len(data) == 3, f"Expected 3 entries, got {len(data)}"

    def test_batch_json_entry_has_required_keys(self, tmp_path: Path) -> None:
        """Each batch --json entry has the documented keys.

        Why: Downstream agents rely on stable per-prompt schema.
        What: Write 1-prompt file; invoke with --json; assert keys in first entry.
        Test: _BATCH_ENTRY_REQUIRED_KEYS.issubset(data[0].keys()).
        """
        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("a red fox in snow\n", encoding="utf-8")

        fake_result = _fake_image_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(MFluxImageGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                ["batch", str(prompts_file), "--json", "--output", str(tmp_path)],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert len(data) == 1
        missing = _BATCH_ENTRY_REQUIRED_KEYS - data[0].keys()
        assert not missing, f"batch --json entry missing keys: {missing}"

    def test_batch_json_no_human_text(self, tmp_path: Path) -> None:
        """batch --json stdout contains only the JSON array — no progress text.

        Why: Progress counters like '1/2 …' would break JSON parsing.
        What: Invoke with --json; assert stdout starts with '['; assert no
             '1/' or 'Batch complete' in stdout.
        Test: output.strip().startswith("[") and "Batch complete" not in output.
        """
        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("a red fox in snow\na snowy mountain\n", encoding="utf-8")

        fake_result = _fake_image_result(tmp_path)
        with (
            patch("xgen.cli.render_lock", return_value=nullcontext()),
            patch.object(MFluxImageGenerator, "generate", return_value=fake_result),
        ):
            result = runner.invoke(
                app,
                ["batch", str(prompts_file), "--json", "--output", str(tmp_path)],
            )
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        assert result.output.strip().startswith("["), (
            f"stdout should start with '[', got: {result.output[:80]!r}"
        )
        assert "Batch complete" not in result.output
        assert "1/2" not in result.output  # no progress counter

    def test_batch_json_epilog_in_help(self) -> None:
        """batch --help includes example with --json in the epilog.

        Why: Agents use the epilog to learn the correct calling conventions.
        What: Invokes 'xgen batch --help'; asserts 'Examples:' and '--json' appear.
        Test: 'Examples:' and '--json' both in output.
        """
        result = runner.invoke(app, ["batch", "--help"])
        assert result.exit_code == 0, result.output
        assert "Examples:" in result.output
        assert "--json" in result.output


# ---------------------------------------------------------------------------
# personas list --json
# ---------------------------------------------------------------------------


class TestPersonasListJson:
    """xgen personas list --json emits a valid JSON array of persona objects."""

    def test_personas_list_json_is_valid_array(self) -> None:
        """personas list --json emits a parseable JSON array.

        Why: Downstream agents parse the array to discover available personas.
        What: Invoke 'personas list --json'; parse stdout as JSON.
        Test: isinstance(data, list) and len(data) >= 3.
        """
        result = runner.invoke(personas_app, ["list", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data, list), f"Expected list, got {type(data)}"
        assert len(data) >= 3, f"Expected at least 3 persona entries, got {len(data)}"

    def test_personas_list_json_has_required_keys(self) -> None:
        """Each personas list --json entry has the documented keys.

        Why: Stable schema allows agents to programmatically select personas.
        What: Parse first entry; assert all required keys present.
        Test: _PERSONAS_LIST_ENTRY_KEYS.issubset(data[0].keys()).
        """
        result = runner.invoke(personas_app, ["list", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert data, "Expected at least one entry"
        missing = _PERSONAS_LIST_ENTRY_KEYS - data[0].keys()
        assert not missing, f"personas list --json entry missing keys: {missing}"

    def test_personas_list_json_contains_all_three_names(self) -> None:
        """personas list --json includes all three bundled persona names.

        Why: Agents discover available personas from the JSON; missing entries
             would cause silent installation failures.
        What: Parse JSON; collect 'name' values; assert all three names present.
        Test: {"xflux-photographer", "xflux-illustrator", "xflux-storyboarder"}
             is a subset of {e["name"] for e in data}.
        """
        result = runner.invoke(personas_app, ["list", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        names = {e["name"] for e in data}
        expected = {"xflux-photographer", "xflux-illustrator", "xflux-storyboarder"}
        missing = expected - names
        assert not missing, f"personas list --json missing names: {missing}"

    def test_personas_list_json_description_is_string(self) -> None:
        """Each entry's 'description' field is a non-empty string.

        Why: Agents use the description to select the right persona.
        What: Assert description is str and not empty for all entries.
        Test: all(isinstance(e["description"], str) and e["description"] for e in data).
        """
        result = runner.invoke(personas_app, ["list", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        for entry in data:
            assert isinstance(entry["description"], str), (
                f"description should be str, got {type(entry['description'])!r}"
            )
            assert entry["description"], f"description is empty for {entry['name']!r}"

    def test_personas_list_json_installed_is_bool(self) -> None:
        """Each entry's 'installed' field is a JSON boolean.

        Why: Agents check installed status programmatically; must be bool not string.
        What: Assert installed field is bool for all entries.
        Test: all(isinstance(e["installed"], bool) for e in data).
        """
        result = runner.invoke(personas_app, ["list", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        for entry in data:
            assert isinstance(entry["installed"], bool), (
                f"installed should be bool, got {type(entry['installed'])!r} for {entry['name']!r}"
            )

    def test_personas_list_json_no_human_text(self) -> None:
        """personas list --json stdout contains only the JSON array.

        Why: Rich table output would break JSON parsing.
        What: Assert stdout starts with '[' and 'Available Persona Agents' not in output.
        Test: output.strip().startswith("[") and "Available" not in output.
        """
        result = runner.invoke(personas_app, ["list", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        assert result.output.strip().startswith("["), (
            f"stdout should start with '[', got: {result.output[:80]!r}"
        )
        assert "Available Persona Agents" not in result.output


# ---------------------------------------------------------------------------
# personas install --json
# ---------------------------------------------------------------------------


class TestPersonasInstallJson:
    """xgen personas install --json emits a valid JSON object."""

    def test_personas_install_json_is_valid_object(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --json emits a parseable JSON object.

        Why: Downstream agents parse the result to verify installation.
        What: Run install --local --json in a temp dir; parse stdout as JSON.
        Test: isinstance(data, dict).
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data, dict), f"Expected dict, got {type(data)}"

    def test_personas_install_json_has_required_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --json output includes all documented keys.

        Why: Stable schema lets agents confirm exactly what was installed.
        What: Parse JSON; assert installed, skipped, location keys present.
        Test: _PERSONAS_INSTALL_KEYS.issubset(data.keys()).
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        missing = _PERSONAS_INSTALL_KEYS - data.keys()
        assert not missing, f"personas install --json missing keys: {missing}"

    def test_personas_install_json_installed_is_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --json 'installed' field is a list of path strings.

        Why: Agents iterate the list to confirm file existence.
        What: Assert data["installed"] is a list with at least one entry.
        Test: isinstance(data["installed"], list) and len(data["installed"]) >= 3.
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data["installed"], list), (
            f"'installed' should be list, got {type(data['installed'])!r}"
        )
        # At minimum the three agent .md files should be installed.
        assert len(data["installed"]) >= 3, (
            f"Expected at least 3 installed paths, got {len(data['installed'])}"
        )

    def test_personas_install_json_location_is_string(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --json 'location' field is a string path.

        Why: Agents use 'location' to locate where files were written.
        What: Assert data["location"] is a non-empty str.
        Test: isinstance(data["location"], str) and data["location"].
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data["location"], str), (
            f"'location' should be str, got {type(data['location'])!r}"
        )
        assert data["location"], "'location' must not be empty"

    def test_personas_install_json_location_contains_tmp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --local --json location points to the expected .claude dir.

        Why: Verifies that --local installs to cwd/.claude/, not somewhere unexpected.
        What: Run in tmp_path; assert data["location"] ends with ".claude".
        Test: data["location"].endswith(".claude") or ".claude" in data["location"].
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert ".claude" in data["location"], (
            f"Expected '.claude' in location path, got: {data['location']!r}"
        )

    def test_personas_install_json_second_run_skips_existing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Second --json install (no --force) reports files in 'skipped'.

        Why: Confirms the skip logic correctly populates the skipped array.
        What: Install once, install again without --force; assert second run's
             'skipped' list is non-empty and 'installed' is shorter.
        Test: len(data2["skipped"]) >= 3 and len(data2["installed"]) == 0.
        """
        monkeypatch.chdir(tmp_path)
        # First install
        r1 = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert r1.exit_code == 0, f"First install failed: {r1.output}"
        d1 = json.loads(r1.output)
        assert len(d1["installed"]) >= 3

        # Second install (no --force)
        r2 = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert r2.exit_code == 0, f"Second install failed: {r2.output}"
        d2 = json.loads(r2.output)
        assert d2["installed"] == [], f"Expected nothing newly installed, got: {d2['installed']}"
        assert len(d2["skipped"]) >= 3, f"Expected at least 3 skipped, got: {d2['skipped']}"

    def test_personas_install_json_no_human_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --json stdout contains only the JSON object.

        Why: Progress lines like 'installed /path/...' would break JSON parsing.
        What: Assert stdout starts with '{' and 'Installing' not in stdout.
        Test: output.strip().startswith("{") and "Installing" not in output.
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        assert result.output.strip().startswith("{"), (
            f"stdout should start with '{{', got: {result.output[:80]!r}"
        )
        assert "Installing persona content" not in result.output
        assert "installed" in result.output  # key name is fine


# ---------------------------------------------------------------------------
# personas install --dry-run --json
# ---------------------------------------------------------------------------

_PERSONAS_INSTALL_DRY_RUN_KEYS = {"dry_run", "installed", "skipped", "would_install", "location"}


class TestPersonasInstallDryRunJson:
    """xgen personas install --dry-run --json emits a valid JSON preview object.

    Why: Agents use --dry-run --json to preview what would be installed in a
         machine-readable way, which was previously broken (emitted nothing).
    What: Verifies the preview object shape, purity of stdout, and that no
         files are written to disk.
    """

    def test_dry_run_json_is_valid_object(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json emits a parseable JSON object.

        Why: Silent stdout is indistinguishable from failure; agents need parseable output.
        What: Run install --local --dry-run --json in a temp dir; parse stdout as JSON.
        Test: isinstance(data, dict).
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data, dict), f"Expected dict, got {type(data)}"

    def test_dry_run_json_has_dry_run_true(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json includes dry_run: true.

        Why: Agents must be able to distinguish a preview response from a real install.
        What: Parse JSON; assert data["dry_run"] is True (JSON boolean).
        Test: data["dry_run"] is True.
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert data.get("dry_run") is True, (
            f"'dry_run' must be JSON true; got {data.get('dry_run')!r}"
        )

    def test_dry_run_json_has_required_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json includes all documented preview keys.

        Why: Stable schema lets agents parse both dry-run and real install outputs uniformly.
        What: Parse JSON; assert dry_run, installed, skipped, would_install, location present.
        Test: _PERSONAS_INSTALL_DRY_RUN_KEYS.issubset(data.keys()).
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        missing = _PERSONAS_INSTALL_DRY_RUN_KEYS - data.keys()
        assert not missing, f"personas install --dry-run --json missing keys: {missing}"

    def test_dry_run_json_would_install_has_three_agents(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json 'would_install' lists the three agents.

        Why: Agents parse 'would_install' to preview which files would be created.
        What: Run in empty tmp dir; assert would_install has at least 3 entries.
        Test: len(data["would_install"]) >= 3.
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert isinstance(data["would_install"], list), (
            f"'would_install' should be list, got {type(data['would_install'])!r}"
        )
        assert len(data["would_install"]) >= 3, (
            f"Expected at least 3 entries in 'would_install', got {len(data['would_install'])}"
        )

    def test_dry_run_json_installed_and_skipped_are_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json 'installed' and 'skipped' are empty lists.

        Why: No real installation happens in dry-run; actual paths go in would_install.
        What: Parse JSON; assert installed == [] and skipped == [].
        Test: data["installed"] == [] and data["skipped"] == [].
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert data["installed"] == [], (
            f"'installed' must be empty in dry-run, got: {data['installed']}"
        )
        assert data["skipped"] == [], f"'skipped' must be empty in dry-run, got: {data['skipped']}"

    def test_dry_run_json_no_files_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json writes no files to disk.

        Why: Core guarantee of --dry-run: preview only, no side effects.
        What: Run in tmp dir; assert .claude/ directory does not exist afterward.
        Test: assert not (tmp_path / ".claude").exists().
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        claude_dir = tmp_path / ".claude"
        assert not claude_dir.exists(), (
            f"--dry-run --json must not create .claude/; found: "
            f"{list(claude_dir.iterdir()) if claude_dir.exists() else 'N/A'}"
        )

    def test_dry_run_json_stdout_is_pure_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --dry-run --json stdout contains only JSON — no human text.

        Why: Any non-JSON bytes in stdout break downstream JSON parsing.
        What: Assert stdout starts with '{' and 'Dry run' / 'install' prose not in output.
        Test: output.strip().startswith("{") and "Dry run complete" not in output.
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        assert result.output.strip().startswith("{"), (
            f"stdout should start with '{{', got: {result.output[:80]!r}"
        )
        assert "Dry run complete" not in result.output
        assert "Installing persona content" not in result.output

    def test_dry_run_json_location_points_to_claude_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """personas install --local --dry-run --json 'location' ends with .claude.

        Why: Agents use 'location' to know where files WOULD be written.
        What: Assert data["location"] contains '.claude'.
        Test: ".claude" in data["location"].
        """
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert result.exit_code == 0, f"Exit {result.exit_code}: {result.output}"
        data = json.loads(result.output)
        assert ".claude" in data["location"], (
            f"Expected '.claude' in location path, got: {data['location']!r}"
        )

    def test_dry_run_json_already_installed_goes_to_would_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--dry-run --json after real install shows existing files in 'would_skip'.

        Why: Agents need to know which files already exist to decide whether to
             re-install with --force.
        What: Install once (writes files), then run --dry-run --json; assert
             'would_install' is empty and 'would_skip' is non-empty.
        Test: data["would_install"] == [] and len(data["would_skip"]) >= 3.
        """
        monkeypatch.chdir(tmp_path)
        # Real install first
        r1 = runner.invoke(personas_app, ["install", "--local", "--json"])
        assert r1.exit_code == 0, f"First install failed: {r1.output}"

        # Dry-run preview after install
        r2 = runner.invoke(personas_app, ["install", "--local", "--dry-run", "--json"])
        assert r2.exit_code == 0, f"Dry-run failed: {r2.output}"
        data = json.loads(r2.output)
        assert data["would_install"] == [], (
            f"Expected nothing to install (already installed), got: {data['would_install']}"
        )
        assert len(data.get("would_skip", [])) >= 3, (
            f"Expected at least 3 in 'would_skip', got: {data.get('would_skip', [])}"
        )


# ---------------------------------------------------------------------------
# Epilog presence in --help output
# ---------------------------------------------------------------------------


class TestEpilogs:
    """Worked-example epilogs must appear in --help for agent-facing commands."""

    def test_image_help_has_examples(self) -> None:
        """image --help includes an 'Examples:' section.

        Why: Agents use examples to learn the correct calling conventions.
        What: Invoke 'xgen image --help'; assert 'Examples:' in output.
        Test: 'Examples:' in result.output.
        """
        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0, result.output
        assert "Examples:" in result.output

    def test_run_help_has_examples(self) -> None:
        """run --help includes an 'Examples:' section.

        Why: The run command executes files of commands; agents need examples.
        What: Invoke 'xgen run --help'; assert 'Examples:' in output.
        Test: 'Examples:' in result.output.
        """
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0, result.output
        assert "Examples:" in result.output

    def test_personas_list_help_has_examples(self) -> None:
        """personas list --help includes an 'Examples:' section.

        Why: Agents need examples to discover --json usage.
        What: Invoke 'xgen personas list --help'; assert 'Examples:' in output.
        Test: 'Examples:' in result.output.
        """
        result = runner.invoke(personas_app, ["list", "--help"])
        assert result.exit_code == 0, result.output
        assert "Examples:" in result.output

    def test_personas_install_help_has_examples(self) -> None:
        """personas install --help includes an 'Examples:' section.

        Why: Agents need examples to learn install syntax.
        What: Invoke 'xgen personas install --help'; assert 'Examples:' in output.
        Test: 'Examples:' in result.output.
        """
        result = runner.invoke(personas_app, ["install", "--help"])
        assert result.exit_code == 0, result.output
        assert "Examples:" in result.output


# ---------------------------------------------------------------------------
# build_video_json_output helper unit tests
# ---------------------------------------------------------------------------


class TestBuildVideoJsonOutput:
    """Unit tests for the _build_video_json_output CLI helper."""

    def test_output_contains_all_required_keys(self, tmp_path: Path) -> None:
        """_build_video_json_output returns a dict with all documented keys.

        Why: Centralised helper must produce the same schema as documented
             in the video command --help.
        What: Call _build_video_json_output with a fake VideoResult; assert keys.
        Test: _VIDEO_REQUIRED_KEYS.issubset(result.keys()).
        """
        from xgen.cli import _build_video_json_output

        fake_result = _fake_video_result(tmp_path)
        out = _build_video_json_output(
            fake_result,
            seed=42,
            model="zimage-turbo",
            backend="mflux",
            width=480,
            height=272,
        )
        missing = _VIDEO_REQUIRED_KEYS - out.keys()
        assert not missing, f"_build_video_json_output missing keys: {missing}"

    def test_frame_paths_serialised_as_strings(self, tmp_path: Path) -> None:
        """_build_video_json_output converts frame Path objects to strings.

        Why: json.dumps cannot serialise Path objects; they must be str.
        What: Call helper with VideoResult containing frame_paths; assert each
             element in frame_paths is a str.
        Test: all(isinstance(p, str) for p in out["frame_paths"]).
        """
        from xgen.cli import _build_video_json_output

        fake_result = _fake_video_result(tmp_path)
        out = _build_video_json_output(
            fake_result,
            seed=None,
            model="zimage-turbo",
            backend="mflux",
            width=1152,
            height=1536,
        )
        frame_paths = out["frame_paths"]
        assert isinstance(frame_paths, list)
        for p in frame_paths:
            assert isinstance(p, str), f"frame_paths entry should be str, got {type(p)!r}"

    def test_result_is_json_serialisable(self, tmp_path: Path) -> None:
        """_build_video_json_output result can be round-tripped through json.dumps/loads.

        Why: CLI uses json.dumps(out, indent=2); a non-serialisable value would
             crash after generation — silent failure.
        What: json.dumps then json.loads the output; assert no exception.
        Test: json.loads(json.dumps(out)) succeeds.
        """
        from xgen.cli import _build_video_json_output

        fake_result = _fake_video_result(tmp_path)
        out = _build_video_json_output(
            fake_result,
            seed=None,
            model="zimage-turbo",
            backend="mflux",
            width=1152,
            height=1536,
        )
        # seed=None → JSON null; should not raise
        serialised = json.dumps(out)
        deserialised = json.loads(serialised)
        assert deserialised["seed"] is None
        assert deserialised["backend"] == "mflux"
