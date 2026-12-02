"""Offline tests for Wan tiling, no-compile, and I2V flags.

All tests are OFFLINE — no model downloads, no real generation, no network.
All external calls are monkeypatched or mocked.

Coverage:
  W1. --tiling forwards --tiling spatial to the mlx_video subprocess command.
  W2. --no-tiling (default) does NOT forward any --tiling flag.
  W3. --no-compile forwards --no-compile to the mlx_video subprocess command.
  W4. --compile (default) does NOT forward --no-compile.
  W5. --image with --backend wan puts --image <path> in the subprocess command.
  W6. Without --image, the subprocess command has no --image arg.
  W7. --image with --backend mflux raises a clear typer Exit(code=1) error.
  W8. --tiling, --no-compile, and --image/-i all appear in xgen video --help.
  W9. WanVideoGenerator constructor stores tiling and no_compile correctly.
  W10. tiling=True + no_compile=True both appear together in subprocess command.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.models import GenerationRequest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a snowy mountain at dawn",
        "output_dir": Path("/tmp/xgen-wan-test"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _capture_popen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    """Patch subprocess.Popen to capture commands and create the output file.

    Why: Avoids real Wan generation while still exercising the full generate() path.
         WanVideoGenerator now uses Popen + poll loop instead of check_call.
    What: Records every command passed to Popen; creates the expected output MP4
          (read from --output-path) so the post-subprocess file-existence guard
          passes; returns a mock process that exits cleanly (poll() → 0).
    Test: Returns the list of captured command lists for assertion.
    """
    captured: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
        captured.append(list(cmd))
        # Create the expected output file so the file-existence check passes.
        idx = cmd.index("--output-path")
        Path(cmd[idx + 1]).touch()
        # Return a mock process that exits immediately (poll() → 0).
        mock_proc = MagicMock()
        mock_proc.pid = 99999
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0
        return mock_proc

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    return captured


# ---------------------------------------------------------------------------
# W1. --tiling forwards --tiling spatial
# ---------------------------------------------------------------------------


class TestTilingForwarded:
    """WanVideoGenerator with tiling=True passes --tiling spatial to mlx_video."""

    def test_tiling_flag_adds_tiling_spatial_to_cmd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """tiling=True produces --tiling spatial in the subprocess command.

        Why: Spatial VAE tiling reduces peak memory for high-resolution Wan
             generation; the exact mlx_video flag must be passed verbatim.
        What: Instantiate WanVideoGenerator with tiling=True; call generate();
              assert "--tiling" and "spatial" appear as adjacent tokens in the
              captured subprocess command.
        Test: cmd[tiling_idx + 1] == "spatial".
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            tiling=True,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert len(captured) == 1
        cmd = captured[0]
        assert "--tiling" in cmd, f"--tiling should be in subprocess cmd; got:\n{cmd}"
        tiling_idx = cmd.index("--tiling")
        assert cmd[tiling_idx + 1] == "spatial", (
            f"Expected '--tiling spatial'; got '--tiling {cmd[tiling_idx + 1]}'"
        )


# ---------------------------------------------------------------------------
# W2. --no-tiling (default) omits --tiling
# ---------------------------------------------------------------------------


class TestNoTilingOmitted:
    """WanVideoGenerator with tiling=False (default) does not pass --tiling."""

    def test_default_tiling_false_omits_tiling_arg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """tiling=False (default) does not add --tiling to the subprocess command.

        Why: Not passing --tiling lets mlx_video use its default auto-tiling
             heuristic; we must not alter current behaviour when the flag is absent.
        What: Instantiate WanVideoGenerator without tiling arg; call generate();
              assert "--tiling" is absent from the captured command.
        Test: "--tiling" not in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert len(captured) == 1
        cmd = captured[0]
        assert "--tiling" not in cmd, (
            f"--tiling should NOT be in subprocess cmd when tiling=False; got:\n{cmd}"
        )

    def test_explicit_tiling_false_omits_tiling_arg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """tiling=False (explicit) does not add --tiling to the subprocess command.

        Why: Counterpart to the default test; explicitly passing False must also
             omit the flag.
        What: Instantiate with tiling=False; assert "--tiling" absent from cmd.
        Test: "--tiling" not in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            tiling=False,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "--tiling" not in captured[0], "--tiling must not appear with tiling=False"


# ---------------------------------------------------------------------------
# W3. --no-compile forwards --no-compile
# ---------------------------------------------------------------------------


class TestNoCompileForwarded:
    """WanVideoGenerator with no_compile=True passes --no-compile to mlx_video."""

    def test_no_compile_adds_flag_to_cmd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """no_compile=True produces --no-compile in the subprocess command.

        Why: Disabling mx.compile avoids the Metal GPU command-buffer timeout
             at ≥832×480; the exact mlx_video flag (--no-compile, no value)
             must be forwarded verbatim.
        What: Instantiate WanVideoGenerator with no_compile=True; call generate();
              assert "--no-compile" appears in the captured subprocess command.
        Test: "--no-compile" in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            no_compile=True,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert len(captured) == 1
        cmd = captured[0]
        assert "--no-compile" in cmd, (
            f"--no-compile should be in subprocess cmd when no_compile=True; got:\n{cmd}"
        )


# ---------------------------------------------------------------------------
# W4. --compile (default) omits --no-compile
# ---------------------------------------------------------------------------


class TestCompileDefaultOmitsFlag:
    """WanVideoGenerator with no_compile=False (default) does not pass --no-compile."""

    def test_default_no_compile_false_omits_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """no_compile=False (default) does not add --no-compile to subprocess command.

        Why: Compile is ON by default for full speed; not passing --no-compile
             lets mlx_video compile models as usual.
        What: Instantiate without no_compile arg; assert "--no-compile" absent.
        Test: "--no-compile" not in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "--no-compile" not in captured[0], (
            "--no-compile must not appear in cmd when no_compile=False (default)"
        )

    def test_explicit_no_compile_false_omits_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """no_compile=False (explicit) does not add --no-compile.

        Why: Symmetry with the default test; explicit False must also suppress flag.
        What: Instantiate with no_compile=False; assert "--no-compile" absent.
        Test: "--no-compile" not in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            no_compile=False,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert "--no-compile" not in captured[0], (
            "--no-compile must not appear with no_compile=False"
        )


# ---------------------------------------------------------------------------
# W5. --image with --backend wan puts --image in subprocess command
# ---------------------------------------------------------------------------


class TestImageI2V:
    """WanVideoGenerator forwards --image when req.image_path is set."""

    def test_image_path_in_req_adds_image_arg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """req.image_path is forwarded as --image <path> in the subprocess command.

        Why: I2V requires the --image argument; the generator must pass it through
             to mlx_video with the exact path the user specified.
        What: Instantiate WanVideoGenerator with i2v_model_dir=tmp_path (exists,
              no config.json, so preflight tolerates it); set req.image_path;
              assert "--image" and the path appear as adjacent tokens in cmd.
        Test: cmd[image_idx + 1] == "/path/to/x.png".
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)
        fake_image = "/path/to/x.png"

        gen = WanVideoGenerator(
            model_dir="/fake/t2v-model",
            i2v_model_dir=str(tmp_path),  # real dir, no config.json → preflight tolerates
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path, image_path=fake_image)
        gen.generate(req)

        cmd = captured[0]
        assert "--image" in cmd, f"--image should be in cmd when image_path is set; got:\n{cmd}"
        image_idx = cmd.index("--image")
        assert cmd[image_idx + 1] == fake_image, (
            f"Expected '--image {fake_image}'; got '--image {cmd[image_idx + 1]}'"
        )


# ---------------------------------------------------------------------------
# W6. Without --image, subprocess command has no --image arg
# ---------------------------------------------------------------------------


class TestNoImageOmitted:
    """WanVideoGenerator omits --image from subprocess when req.image_path is None."""

    def test_no_image_path_omits_image_arg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--image is absent from subprocess command when image_path is not set.

        Why: T2V mode must not receive an --image arg; passing an empty or None
             image would confuse the mlx_video argument parser.
        What: Instantiate WanVideoGenerator; generate with no image_path;
              assert "--image" absent from captured cmd.
        Test: "--image" not in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)  # image_path defaults to None
        gen.generate(req)

        assert "--image" not in captured[0], (
            "--image must not appear in cmd when image_path is None"
        )


# ---------------------------------------------------------------------------
# W7. --image with --backend mflux raises clear error
# ---------------------------------------------------------------------------


class TestMfluxImageError:
    """xgen video --image with --backend mflux exits with code 1 and a clear message."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_mflux_backend_with_image_raises_exit_1(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--image with --backend mflux (default) exits with code 1.

        Why: The keyframe backend has no I2V path; silently ignoring --image or
             letting it propagate to mflux would produce confusing errors.
        What: Invoke 'xgen video prompt --image /path.png' (default mflux backend);
              assert exit_code == 1.
        Test: result.exit_code == 1.
        """
        result = runner.invoke(
            app,
            ["video", "a test prompt", "--image", "/path/to/img.png"],
        )
        assert result.exit_code == 1, (
            f"Expected exit_code=1 for --image with mflux backend; "
            f"got {result.exit_code}.\nOutput: {result.output}"
        )

    def test_mflux_backend_with_image_error_message_is_clear(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Error message for --image with mflux backend mentions wan and I2V.

        Why: Users need actionable guidance on how to do I2V correctly (use --backend wan).
        What: Invoke --image with default mflux backend; assert output contains
              "wan" and "image" (case-insensitive).
        Test: "wan" in output.lower() and "image" in output.lower().
        """
        result = runner.invoke(
            app,
            ["video", "a test prompt", "--image", "/path/to/img.png"],
        )
        out = result.output.lower()
        assert "wan" in out, f"Error output should mention 'wan'; got:\n{result.output}"
        assert "image" in out, f"Error output should mention 'image'; got:\n{result.output}"

    def test_mflux_explicit_backend_with_image_exits_1(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--image with explicit --backend mflux also exits with code 1.

        Why: Symmetric with the implicit-default test; explicit --backend mflux
             must also reject --image.
        What: Invoke with explicit --backend mflux --image ...; assert exit_code == 1.
        Test: exit_code == 1.
        """
        result = runner.invoke(
            app,
            ["video", "a test prompt", "--backend", "mflux", "--image", "/path.png"],
        )
        assert result.exit_code == 1, (
            f"Expected exit_code=1 for --backend mflux --image; got {result.exit_code}"
        )


# ---------------------------------------------------------------------------
# W8. New flags appear in --help
# ---------------------------------------------------------------------------


class TestHelpFlags:
    """New flags --tiling, --no-tiling, --no-compile, --compile, --image/-i
    all appear in xgen video --help."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_tiling_in_help(self, runner: CliRunner) -> None:
        """--tiling appears in xgen video --help.

        Why: Users must be able to discover tiling from --help.
        What: Invoke 'xgen video --help'; assert '--tiling' in output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, f"--help failed: {result.output}"
        assert "--tiling" in result.output, "--tiling should appear in 'xgen video --help'"

    def test_no_tiling_in_help(self, runner: CliRunner) -> None:
        """--no-tiling appears in xgen video --help.

        Why: Typer renders both sides of a boolean flag pair.
        What: Assert '--no-tiling' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--no-tiling" in result.output, "--no-tiling should appear in 'xgen video --help'"

    def test_no_compile_in_help(self, runner: CliRunner) -> None:
        """--no-compile appears in xgen video --help.

        Why: Users must be able to discover no-compile from --help.
        What: Assert '--no-compile' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--no-compile" in result.output, "--no-compile should appear in 'xgen video --help'"

    def test_compile_in_help(self, runner: CliRunner) -> None:
        """--compile appears in xgen video --help.

        Why: Typer renders both sides of a boolean flag pair.
        What: Assert '--compile' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--compile" in result.output, "--compile should appear in 'xgen video --help'"

    def test_image_flag_in_help(self, runner: CliRunner) -> None:
        """--image appears in xgen video --help.

        Why: Users must be able to discover I2V from --help.
        What: Assert '--image' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--image" in result.output, "--image should appear in 'xgen video --help'"

    def test_image_short_alias_in_help(self, runner: CliRunner) -> None:
        """-i alias appears in xgen video --help.

        Why: The -i shorthand for --image must be discoverable from --help.
        What: Assert '-i' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "-i" in result.output, "-i should appear in 'xgen video --help'"


# ---------------------------------------------------------------------------
# W9. WanVideoGenerator stores tiling and no_compile
# ---------------------------------------------------------------------------


class TestConstructorStorage:
    """WanVideoGenerator constructor stores tiling and no_compile correctly."""

    def test_tiling_stored(self) -> None:
        """tiling=True is stored as self.tiling.

        Why: Verifies the constructor assignment; prevents regressions from
             accidental shadowing or typos.
        What: Instantiate with tiling=True; assert self.tiling is True.
        Test: gen.tiling is True.
        """
        from xgen.generators.video import WanVideoGenerator

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            tiling=True,
        )
        assert gen.tiling is True, f"Expected tiling=True; got {gen.tiling!r}"

    def test_tiling_default_false(self) -> None:
        """Default tiling=False is stored as self.tiling.

        Why: Ensures the default is False so existing callers are unaffected.
        What: Instantiate without tiling arg; assert self.tiling is False.
        Test: gen.tiling is False.
        """
        from xgen.generators.video import WanVideoGenerator

        gen = WanVideoGenerator(model_dir="/fake/model", wan_python="/nonexistent")
        assert gen.tiling is False, f"Expected tiling=False (default); got {gen.tiling!r}"

    def test_no_compile_stored(self) -> None:
        """no_compile=True is stored as self.no_compile.

        Why: Verifies the constructor assignment.
        What: Instantiate with no_compile=True; assert self.no_compile is True.
        Test: gen.no_compile is True.
        """
        from xgen.generators.video import WanVideoGenerator

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            no_compile=True,
        )
        assert gen.no_compile is True, f"Expected no_compile=True; got {gen.no_compile!r}"

    def test_no_compile_default_false(self) -> None:
        """Default no_compile=False is stored as self.no_compile.

        Why: Ensures the default is False so existing callers are unaffected.
        What: Instantiate without no_compile arg; assert self.no_compile is False.
        Test: gen.no_compile is False.
        """
        from xgen.generators.video import WanVideoGenerator

        gen = WanVideoGenerator(model_dir="/fake/model", wan_python="/nonexistent")
        assert gen.no_compile is False, (
            f"Expected no_compile=False (default); got {gen.no_compile!r}"
        )


# ---------------------------------------------------------------------------
# W10. tiling=True + no_compile=True both appear in subprocess command
# ---------------------------------------------------------------------------


class TestTilingAndNoCompileCombined:
    """Both --tiling spatial and --no-compile appear together in the subprocess
    command when tiling=True and no_compile=True are both set."""

    def test_tiling_and_no_compile_both_in_cmd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """High-res recipe: tiling=True + no_compile=True produces both flags.

        Why: The recommended recipe for ≥832×480 is --tiling --no-compile together;
             both flags must appear in the same subprocess command.
        What: Instantiate with tiling=True, no_compile=True; call generate();
              assert both "--tiling spatial" and "--no-compile" in cmd.
        Test: "--tiling" with adjacent "spatial" AND "--no-compile" in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            tiling=True,
            no_compile=True,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        cmd = captured[0]

        # Verify --tiling spatial
        assert "--tiling" in cmd, f"--tiling missing from cmd:\n{cmd}"
        tiling_idx = cmd.index("--tiling")
        assert cmd[tiling_idx + 1] == "spatial", (
            f"Expected '--tiling spatial'; got '--tiling {cmd[tiling_idx + 1]}'"
        )

        # Verify --no-compile
        assert "--no-compile" in cmd, f"--no-compile missing from cmd:\n{cmd}"

    def test_high_res_recipe_subprocess_cmd_structure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify the full subprocess command structure for the high-res tiling recipe.

        Why: The recommended 832×480 recipe (--tiling --no-compile --frames 9)
             must produce a well-formed command with all required base args PLUS
             the two new flags.
        What: Instantiate with tiling=True, no_compile=True, num_frames=9;
              width=832, height=480 via req; assert base args and new flags present.
        Test: All expected substrings present in cmd.
        """
        from xgen.generators.video import WanVideoGenerator

        captured = _capture_popen(monkeypatch, tmp_path)

        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            num_frames=9,
            tiling=True,
            no_compile=True,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path, width=832, height=480)
        gen.generate(req)

        cmd = captured[0]
        cmd_str = " ".join(cmd)

        required_fragments = [
            "--model-dir",
            "--prompt",
            "--output-path",
            "--width",
            "832",
            "--height",
            "480",
            "--num-frames",
            "9",
            "--tiling",
            "spatial",
            "--no-compile",
        ]
        for fragment in required_fragments:
            assert fragment in cmd_str, (
                f"Expected {fragment!r} in high-res recipe cmd; got:\n{cmd_str}"
            )
