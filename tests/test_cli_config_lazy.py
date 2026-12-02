"""Characterization + behavior tests for lazy (invocation-time) AppConfig resolution.

Context: Issue #105 (D6). cli.py used to bake ``AppConfig()`` into Typer
parameter defaults at MODULE-IMPORT time, so ``XGEN_*`` env vars set AFTER
import never affected CLI defaults. The fix resolves config inside each command
body (xgen.cli_config.resolve_config / use_config_default), keeping the
``--help``-displayed defaults from the import-time module ``_config``.

Two kinds of tests, matching the issue's Step 1:

(a) LOCK tests — with the environment UNCHANGED from import time, every command's
    effective defaults (model, sizes, output dir, low_ram, anatomy guard/retries,
    fps, develop format) equal the current/baked behavior. These prove nothing
    changed except the TIMING of resolution.

(b) NEW-behavior tests — an ``XGEN_*`` env var set AFTER this module was imported
    now affects the relevant CLI default (previously it did not). This is the
    single intended delta. Explicit flags still win over both env and baked
    defaults.

All tests are OFFLINE: build_image_request / the generators / run_develop are
patched so no model ever loads and no network is touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import typer
from typer.testing import CliRunner

# Import the CLI app at module load — this is exactly the moment the OLD code
# baked its defaults. Env vars set later (via monkeypatch) must still take
# effect under the new lazy resolution.
from xgen.cli import app
from xgen.config import AppConfig

runner = CliRunner()


# ---------------------------------------------------------------------------
# Capture helpers — each patches the command's downstream boundary, records the
# resolved inputs, then raises typer.Exit(0) so no real work runs.
# ---------------------------------------------------------------------------


def _run_image(args: list[str]) -> dict[str, Any]:
    """Invoke `image` and capture the kwargs passed to build_image_request."""
    captured: dict[str, Any] = {}

    def _capture(**kwargs: Any) -> None:
        captured.update(kwargs)
        raise typer.Exit(0)

    with (
        patch("xgen.cli.build_image_request", side_effect=_capture),
        patch("xgen.cli.render_lock"),
    ):
        runner.invoke(app, ["image", *args])
    return captured


def _run_video(args: list[str]) -> dict[str, Any]:
    """Invoke `video` (mflux backend) and capture generator ctor kwargs + request."""
    captured: dict[str, Any] = {}

    def _ctor(**kwargs: Any) -> MagicMock:
        captured["ctor"] = kwargs
        gen = MagicMock()

        def _generate(req: Any) -> None:
            captured["req"] = req
            raise typer.Exit(0)

        gen.generate.side_effect = _generate
        return gen

    with (
        patch("xgen.cli.SimpleFrameVideoGenerator", side_effect=_ctor),
        patch("xgen.cli.render_lock"),
    ):
        runner.invoke(app, ["video", *args])
    return captured


def _run_batch(prompts_file: Path, args: list[str]) -> dict[str, Any]:
    """Invoke `batch` and capture the generator config + first GenerationRequest."""
    captured: dict[str, Any] = {}

    def _ctor(*, config: AppConfig) -> MagicMock:
        captured["config"] = config
        gen = MagicMock()

        def _generate(req: Any) -> None:
            captured["req"] = req
            raise typer.Exit(0)

        gen.generate.side_effect = _generate
        return gen

    with (
        patch("xgen.cli.MFluxImageGenerator", side_effect=_ctor),
        patch("xgen.cli.render_lock"),
    ):
        runner.invoke(app, ["batch", str(prompts_file), *args])
    return captured


def _run_develop(source: Path, args: list[str]) -> dict[str, Any]:
    """Invoke `photo develop` and capture the DevelopSpec + config."""
    captured: dict[str, Any] = {}

    def _capture(spec: Any, config: Any) -> None:
        captured["spec"] = spec
        captured["config"] = config
        raise typer.Exit(0)

    with patch("xgen.develop.cli.run_develop", side_effect=_capture):
        runner.invoke(app, ["photo", "develop", str(source), *args])
    return captured


# ===========================================================================
# (a) LOCK TESTS — env unchanged: effective defaults identical to baked behavior
# ===========================================================================


class TestLockImageDefaults:
    """`image` effective defaults equal the baked/class defaults when no env set."""

    def test_model_width_height_output_dir(self) -> None:
        cap = _run_image(["a fox in snow"])
        assert cap["model"] == "dev"
        assert cap["width"] == 1152
        assert cap["height"] == 1536
        assert cap["output_dir"] == AppConfig().get_output_dir("images")

    def test_effective_config_flags(self) -> None:
        cap = _run_image(["a fox in snow"])
        cfg: AppConfig = cap["config"]
        assert cfg.low_ram is False
        assert cfg.anatomy_guard is True
        assert cfg.anatomy_retries == 3
        assert cfg.default_guidance == 3.5


class TestLockVideoDefaults:
    """`video` (mflux) effective defaults equal the baked/class defaults."""

    def test_fps_frames_size(self) -> None:
        cap = _run_video(["aurora"])
        assert cap["ctor"]["fps"] == 12
        assert cap["ctor"]["num_frames"] == 16
        assert cap["req"].width == 1152
        assert cap["req"].height == 1536


class TestLockBatchDefaults:
    """`batch` effective defaults equal the baked/class defaults."""

    def test_model_and_output_dir(self, tmp_path: Path) -> None:
        pf = tmp_path / "prompts.txt"
        pf.write_text("a fox\n")
        cap = _run_batch(pf, [])
        assert cap["req"].model == "dev"
        assert cap["req"].output_dir == AppConfig().get_output_dir("batch")


class TestLockDevelopDefaults:
    """`photo develop` --format default equals the baked/class default (png)."""

    def test_output_format(self, tmp_path: Path) -> None:
        src = tmp_path / "photo.png"
        src.write_bytes(b"PNGDATA")
        cap = _run_develop(src, [])
        assert cap["spec"].output_format == "png"


# ===========================================================================
# (b) NEW BEHAVIOR — XGEN_* set AFTER import now affects CLI defaults
# ===========================================================================


class TestNewBehaviorEnvAfterImport:
    """Env vars set after module import now flow into effective CLI defaults."""

    def test_image_model_from_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("XGEN_DEFAULT_MODEL", "zimage-turbo")
        cap = _run_image(["a fox"])
        assert cap["model"] == "zimage-turbo"

    def test_image_width_height_from_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("XGEN_DEFAULT_WIDTH", "768")
        monkeypatch.setenv("XGEN_DEFAULT_HEIGHT", "512")
        cap = _run_image(["a fox"])
        assert cap["width"] == 768
        assert cap["height"] == 512

    def test_image_output_dir_from_env(self, monkeypatch: Any, tmp_path: Path) -> None:
        monkeypatch.setenv("XGEN_OUTPUT_DIR", str(tmp_path))
        monkeypatch.setenv("XGEN_ORGANIZE_BY_DATE", "false")
        cap = _run_image(["a fox"])
        assert cap["output_dir"] == tmp_path / "images"

    def test_image_low_ram_and_anatomy_from_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("XGEN_LOW_RAM", "true")
        monkeypatch.setenv("XGEN_ANATOMY_GUARD", "false")
        monkeypatch.setenv("XGEN_ANATOMY_RETRIES", "7")
        cfg: AppConfig = _run_image(["a fox"])["config"]
        assert cfg.low_ram is True
        assert cfg.anatomy_guard is False
        assert cfg.anatomy_retries == 7

    def test_video_fps_and_frames_from_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("XGEN_VIDEO_FPS", "8")
        monkeypatch.setenv("XGEN_VIDEO_NUM_FRAMES", "24")
        cap = _run_video(["aurora"])
        assert cap["ctor"]["fps"] == 8
        assert cap["ctor"]["num_frames"] == 24

    def test_batch_model_from_env(self, monkeypatch: Any, tmp_path: Path) -> None:
        monkeypatch.setenv("XGEN_DEFAULT_MODEL", "zimage-turbo")
        pf = tmp_path / "prompts.txt"
        pf.write_text("a fox\n")
        cap = _run_batch(pf, [])
        assert cap["req"].model == "zimage-turbo"

    def test_develop_format_from_env(self, monkeypatch: Any, tmp_path: Path) -> None:
        monkeypatch.setenv("XGEN_DEVELOP_DEFAULT_FORMAT", "jpeg")
        src = tmp_path / "photo.png"
        src.write_bytes(b"PNGDATA")
        cap = _run_develop(src, [])
        assert cap["spec"].output_format == "jpeg"


class TestExplicitFlagStillWins:
    """An explicit flag overrides both the env var and the baked default."""

    def test_image_explicit_model_beats_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("XGEN_DEFAULT_MODEL", "zimage-turbo")
        cap = _run_image(["a fox", "--model", "dev", "--width", "1024"])
        assert cap["model"] == "dev"
        assert cap["width"] == 1024

    def test_develop_explicit_format_beats_env(self, monkeypatch: Any, tmp_path: Path) -> None:
        monkeypatch.setenv("XGEN_DEVELOP_DEFAULT_FORMAT", "jpeg")
        src = tmp_path / "photo.png"
        src.write_bytes(b"PNGDATA")
        cap = _run_develop(src, ["--format", "tiff16"])
        assert cap["spec"].output_format == "tiff16"


# ===========================================================================
# Unit tests for the helpers themselves
# ===========================================================================


class TestResolveConfig:
    """resolve_config() reads the environment at call time."""

    def test_reflects_env_set_after_import(self, monkeypatch: Any) -> None:
        from xgen.cli_config import resolve_config

        monkeypatch.setenv("XGEN_DEFAULT_MODEL", "qwen")
        assert resolve_config().default_model == "qwen"


class TestUseConfigDefault:
    """use_config_default substitutes config only when the flag was not passed."""

    def test_default_source_uses_config_value(self) -> None:
        from xgen.cli_config import use_config_default

        mini = typer.Typer()
        captured: dict[str, str] = {}

        @mini.command()
        def cmd(
            ctx: typer.Context,
            model: str = "baked",
        ) -> None:
            captured["model"] = use_config_default(ctx, "model", model, "from-config")

        # No --model passed → source is DEFAULT → config value substituted.
        CliRunner().invoke(mini, [])
        assert captured["model"] == "from-config"

    def test_explicit_source_keeps_user_value(self) -> None:
        from xgen.cli_config import use_config_default

        mini = typer.Typer()
        captured: dict[str, str] = {}

        @mini.command()
        def cmd(
            ctx: typer.Context,
            model: str = "baked",
        ) -> None:
            captured["model"] = use_config_default(ctx, "model", model, "from-config")

        # --model passed → source is COMMANDLINE → user value kept.
        CliRunner().invoke(mini, ["--model", "user"])
        assert captured["model"] == "user"
