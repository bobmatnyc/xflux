"""Tests for MLX memory management: shim, config, generators, and CLI flags.

All tests are offline — no model downloads, no real generation.
MLX is mocked via sys.modules patching or unittest.mock.patch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.models import GenerationRequest, ImageResult

# ---------------------------------------------------------------------------
# Helpers shared across test classes
# ---------------------------------------------------------------------------

_GB = 1024**3


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest, overridable via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a red fox in a snowy forest",
        "output_dir": Path("/tmp/xgen-mem-test"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _fake_image_result(path: Path) -> ImageResult:
    """Stub ImageResult for injection into video generator mocks."""
    return ImageResult(
        path=path,
        prompt="stub",
        seed=42,
        model="dev",
        steps=1,
        guidance=3.5,
        width=64,
        height=64,
    )


# ---------------------------------------------------------------------------
# Shim: absent MLX function → no-op, no exception
# ---------------------------------------------------------------------------


class TestMlxShim:
    """MlxShim degrades gracefully when MLX functions are absent or MLX missing."""

    def test_shim_noop_when_mlx_absent(self) -> None:
        """Shim returns a no-op when mlx.core cannot be imported.

        Why: Guards against ImportError on non-Apple-Silicon machines or CI
             environments without mlx installed.
        What: Removes mlx.core from sys.modules; calls shim.set_memory_limit();
              asserts no exception and return value is None.
        Test: No exception; result is None.
        """
        from xgen._mlx_shim import _resolve

        with patch.dict("sys.modules", {"mlx": None, "mlx.core": None}):
            fn = _resolve("set_memory_limit")
            result = fn(42)
        assert result is None

    def test_shim_noop_for_unknown_attr(self) -> None:
        """Shim returns _noop for a name that does not exist on mlx.core.

        Why: Older MLX versions may lack newer memory functions; shim must not
             raise AttributeError.
        What: Uses a guaranteed-absent name (no real mlx.core function has this
              name); asserts _resolve returns _noop and calling it returns None.
        Test: fn is _noop and fn() is None.
        """
        from xgen._mlx_shim import _noop, _resolve

        # Use a name that will never exist on any mlx.core version.
        fn = _resolve("xgen_shim_test_absent_fn_99999")
        assert fn is _noop
        assert fn() is None

    # requires_mlx: asserts _resolve() returns the real mlx.core.set_memory_limit,
    # which only exists when mlx.core imports (not on Linux CI).
    @pytest.mark.requires_mlx
    def test_shim_resolves_real_function_when_present(self) -> None:
        """Shim returns the installed mlx.core function when it exists.

        Why: Verifies that the shim does NOT no-op when the real function is
             present — set_memory_limit exists on the installed MLX.
        What: Calls _resolve("set_memory_limit"); asserts the returned function
              is not _noop and is callable (it's the real mx.set_memory_limit).
        Test: fn is not _noop and callable(fn).
        """
        from xgen._mlx_shim import _noop, _resolve

        fn = _resolve("set_memory_limit")
        assert fn is not _noop
        assert callable(fn)

    def test_shim_singleton_callable(self) -> None:
        """shim module-level singleton exposes callable properties.

        Why: All production code calls shim.<fn>(...); verify the properties
             are callable without importing mlx for real.
        What: Checks each shim property via callable(); asserts True.
        Test: callable(shim.set_memory_limit) is True.
        """
        from xgen._mlx_shim import shim

        assert callable(shim.set_memory_limit)
        assert callable(shim.set_cache_limit)
        assert callable(shim.clear_cache)
        assert callable(shim.get_active_memory)
        assert callable(shim.get_peak_memory)


# ---------------------------------------------------------------------------
# apply_memory_limits: correct byte values and conditional invocation
# ---------------------------------------------------------------------------


class TestApplyMemoryLimits:
    """apply_memory_limits calls setters with correct byte values."""

    def _patched_shim(self) -> MagicMock:
        """Return a fully-mocked MlxShim instance."""
        mock = MagicMock()
        mock.set_memory_limit = MagicMock()
        mock.set_cache_limit = MagicMock()
        mock.set_wired_limit = MagicMock()
        return mock

    def test_max_memory_calls_set_memory_limit_with_bytes(self) -> None:
        """max_memory_gb=8 → set_memory_limit(8 * 1024**3).

        Why: The hard cap is meaningless if it's passed in the wrong unit.
        What: Sets max_memory_gb=8; asserts set_memory_limit receives 8*1024**3.
        Test: mock.set_memory_limit.assert_called_once_with(8 * _GB).
        """
        from xgen.config import AppConfig, apply_memory_limits

        cfg = AppConfig(max_memory_gb=8.0)
        mock_shim = self._patched_shim()

        with patch("xgen.config._mlx_shim", mock_shim):
            apply_memory_limits(cfg)

        mock_shim.set_memory_limit.assert_called_once_with(8 * _GB)

    def test_max_memory_none_does_not_call_set_memory_limit(self) -> None:
        """max_memory_gb=None → set_memory_limit is NOT called.

        Why: Users without a cap configured must not have MLX set to 0 bytes.
        What: Leaves max_memory_gb at default (None); asserts setter not called.
        Test: mock.set_memory_limit.call_count == 0.
        """
        from xgen.config import AppConfig, apply_memory_limits

        cfg = AppConfig(max_memory_gb=None)
        mock_shim = self._patched_shim()

        with patch("xgen.config._mlx_shim", mock_shim):
            apply_memory_limits(cfg)

        mock_shim.set_memory_limit.assert_not_called()

    def test_mlx_cache_limit_calls_set_cache_limit_with_bytes(self) -> None:
        """mlx_cache_limit_gb=4 → set_cache_limit(4 * 1024**3).

        Why: Cache-limit byte conversion must match the same formula as memory.
        What: Sets mlx_cache_limit_gb=4; asserts set_cache_limit(4*1024**3).
        Test: mock.set_cache_limit.assert_called_once_with(4 * _GB).
        """
        from xgen.config import AppConfig, apply_memory_limits

        cfg = AppConfig(mlx_cache_limit_gb=4.0)
        mock_shim = self._patched_shim()

        with patch("xgen.config._mlx_shim", mock_shim):
            apply_memory_limits(cfg)

        mock_shim.set_cache_limit.assert_called_once_with(4 * _GB)

    def test_low_ram_applies_conservative_cache_when_limit_unset(self) -> None:
        """low_ram=True, mlx_cache_limit_gb=None → set_cache_limit(2 * 1024**3).

        Why: Low-RAM mode must automatically apply the conservative 2 GB cache
             limit so users don't have to set it explicitly.
        What: Sets low_ram=True, leaves mlx_cache_limit_gb=None;
              asserts set_cache_limit(2 * 1024**3).
        Test: mock.set_cache_limit.assert_called_once_with(2 * _GB).
        """
        from xgen.config import _LOW_RAM_CACHE_GB, AppConfig, apply_memory_limits

        cfg = AppConfig(low_ram=True, mlx_cache_limit_gb=None)
        mock_shim = self._patched_shim()

        with patch("xgen.config._mlx_shim", mock_shim):
            apply_memory_limits(cfg)

        mock_shim.set_cache_limit.assert_called_once_with(int(_LOW_RAM_CACHE_GB * _GB))

    def test_explicit_cache_limit_takes_precedence_over_low_ram_default(self) -> None:
        """mlx_cache_limit_gb=6 with low_ram=True → set_cache_limit(6 * 1024**3).

        Why: Explicit user config must always win over the low-RAM auto-default.
        What: Sets both low_ram=True and mlx_cache_limit_gb=6.0; asserts the
              explicit value (6 GB) is used, not the 2 GB low-RAM default.
        Test: mock.set_cache_limit.assert_called_once_with(6 * _GB).
        """
        from xgen.config import AppConfig, apply_memory_limits

        cfg = AppConfig(low_ram=True, mlx_cache_limit_gb=6.0)
        mock_shim = self._patched_shim()

        with patch("xgen.config._mlx_shim", mock_shim):
            apply_memory_limits(cfg)

        mock_shim.set_cache_limit.assert_called_once_with(6 * _GB)

    def test_fractional_gb_rounds_to_bytes(self) -> None:
        """max_memory_gb=1.5 → set_memory_limit(1.5 * 1024**3) as int.

        Why: float GB must be converted to int bytes; verify truncation not rounding.
        What: Uses 1.5 GB; asserts the integer byte value is passed.
        Test: mock.set_memory_limit.assert_called_once_with(int(1.5 * _GB)).
        """
        from xgen.config import AppConfig, apply_memory_limits

        cfg = AppConfig(max_memory_gb=1.5)
        mock_shim = self._patched_shim()

        with patch("xgen.config._mlx_shim", mock_shim):
            apply_memory_limits(cfg)

        mock_shim.set_memory_limit.assert_called_once_with(int(1.5 * _GB))


# ---------------------------------------------------------------------------
# _ensure_mlx_configured: idempotency
# ---------------------------------------------------------------------------


class TestEnsureMlxConfigured:
    """_ensure_mlx_configured applies limits exactly once per reset cycle."""

    def test_apply_memory_limits_called_once_on_repeated_invocations(self) -> None:
        """_ensure_mlx_configured calls apply_memory_limits exactly once.

        Why: Process-level idempotency prevents double-configuration across
             multiple generate() calls within the same run.
        What: Resets the flag; patches apply_memory_limits; calls the helper
              three times; asserts call_count == 1.
        Test: mock_apply.call_count == 1.
        """
        from xgen.config import AppConfig, _ensure_mlx_configured, _reset_mlx_configured_for_testing

        _reset_mlx_configured_for_testing()
        cfg = AppConfig()
        mock_apply = MagicMock()

        with patch("xgen.config.apply_memory_limits", mock_apply):
            _ensure_mlx_configured(cfg)
            _ensure_mlx_configured(cfg)
            _ensure_mlx_configured(cfg)

        assert mock_apply.call_count == 1

    def test_reset_allows_re_application(self) -> None:
        """After _reset_mlx_configured_for_testing, limits can be applied again.

        Why: Tests need to exercise first-call behaviour in isolation without
             being contaminated by previous test runs.
        What: Calls _ensure_mlx_configured; resets; calls again; asserts total
              call_count == 2.
        Test: mock_apply.call_count == 2.
        """
        from xgen.config import AppConfig, _ensure_mlx_configured, _reset_mlx_configured_for_testing

        _reset_mlx_configured_for_testing()
        cfg = AppConfig()
        mock_apply = MagicMock()

        with patch("xgen.config.apply_memory_limits", mock_apply):
            _ensure_mlx_configured(cfg)
            _reset_mlx_configured_for_testing()
            _ensure_mlx_configured(cfg)

        assert mock_apply.call_count == 2


# ---------------------------------------------------------------------------
# MFluxImageGenerator.unload()
# ---------------------------------------------------------------------------


class TestImageGeneratorUnload:
    """unload() clears the model cache and calls clear_cache()."""

    def test_unload_clears_model_cache(self) -> None:
        """unload() empties _model_cache.

        Why: Holding model references prevents GC from collecting weight tensors.
        What: Seeds _model_cache with a fake entry; calls unload(); asserts empty.
        Test: gen._model_cache == {}.
        """
        from xgen.generators.image import MFluxImageGenerator

        gen = MFluxImageGenerator()
        gen._model_cache[("dev", 8, frozenset())] = MagicMock()

        mock_shim = MagicMock()
        with patch("xgen.generators.image._mlx_shim", mock_shim):
            gen.unload()

        assert gen._model_cache == {}

    def test_unload_calls_clear_cache(self) -> None:
        """unload() calls shim.clear_cache() to evict MLX buffers.

        Why: Clearing the model dict is not enough — MLX holds freed buffers in
             its own cache; clear_cache() releases them immediately.
        What: Calls unload(); asserts clear_cache was called once.
        Test: mock_shim.clear_cache.call_count == 1.
        """
        from xgen.generators.image import MFluxImageGenerator

        gen = MFluxImageGenerator()
        mock_shim = MagicMock()

        with patch("xgen.generators.image._mlx_shim", mock_shim):
            gen.unload()

        mock_shim.clear_cache.assert_called_once()


# ---------------------------------------------------------------------------
# low_ram mode: generator calls unload() after generate(); normal does not
# ---------------------------------------------------------------------------

# Shared mflux module patches used in both test classes.
_MFLUX_PATCHES: dict[str, Any] = {}  # populated lazily per test


def _make_mflux_mocks() -> tuple[MagicMock, MagicMock]:
    """Build a fake mflux module hierarchy and return (flux1_cls, flux1_instance)."""
    fake_image = MagicMock()
    fake_image.image = MagicMock(spec=["save"])

    flux1_instance = MagicMock()
    flux1_instance.generate_image.return_value = fake_image

    flux1_cls = MagicMock(return_value=flux1_instance)

    model_config = MagicMock()
    model_config.from_name.return_value = MagicMock()

    mflux_patches = {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=model_config),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.txt2img": MagicMock(),
        "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=flux1_cls),
    }
    return flux1_cls, flux1_instance, mflux_patches  # type: ignore[return-value]


class TestLowRamModeUnloads:
    """In low_ram mode, generate() calls unload() after each generation."""

    def test_low_ram_true_calls_unload_after_generate(self, tmp_path: Path) -> None:
        """With low_ram=True, model cache is empty after generate() returns.

        Why: low_ram mode must release weights after generation to free GPU RAM.
        What: Creates generator with low_ram=True; patches mflux; calls generate();
              asserts _model_cache is empty.
        Test: gen._model_cache == {} after generate().
        """
        from xgen.config import AppConfig, _reset_mlx_configured_for_testing
        from xgen.generators.image import MFluxImageGenerator

        _reset_mlx_configured_for_testing()
        cfg = AppConfig(low_ram=True)
        gen = MFluxImageGenerator(config=cfg)

        _, _, mflux_patches = _make_mflux_mocks()
        req = _make_req(output_dir=tmp_path, metadata=False)

        mock_shim = MagicMock()
        with (
            patch.dict("sys.modules", mflux_patches),
            patch("xgen.generators.image._mlx_shim", mock_shim),
            patch("xgen.config.apply_memory_limits"),  # skip real MLX call
        ):
            gen.generate(req)

        assert gen._model_cache == {}, "low_ram=True: model cache should be empty after generate()"
        mock_shim.clear_cache.assert_called()

    def test_normal_mode_retains_model_cache_after_generate(self, tmp_path: Path) -> None:
        """With low_ram=False (default), cache is populated after generate().

        Why: Normal mode must NOT unload the model — the cache is what gives
             speed on multi-frame video generation.
        What: Creates generator with low_ram=False (default); calls generate();
              asserts _model_cache is non-empty.
        Test: len(gen._model_cache) == 1 after generate().
        """
        from xgen.config import AppConfig, _reset_mlx_configured_for_testing
        from xgen.generators.image import MFluxImageGenerator

        _reset_mlx_configured_for_testing()
        cfg = AppConfig(low_ram=False)
        gen = MFluxImageGenerator(config=cfg)

        _, _, mflux_patches = _make_mflux_mocks()
        req = _make_req(output_dir=tmp_path, metadata=False)

        with (
            patch.dict("sys.modules", mflux_patches),
            patch("xgen.generators.image._mlx_shim", MagicMock()),
            patch("xgen.config.apply_memory_limits"),
        ):
            gen.generate(req)

        assert len(gen._model_cache) == 1, (
            "low_ram=False: model cache should be retained after generate()"
        )


class TestLowRamVideoGenerator:
    """SimpleFrameVideoGenerator calls image_gen.unload() in low_ram mode."""

    def test_low_ram_true_calls_unload_on_image_gen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With low_ram=True, image_gen.unload() is called after video assembly.

        Why: SimpleFrameVideoGenerator reuses its image_gen across frames; low-RAM
             mode must evict after the full video to free the model weights.
        What: Injects a mock image_gen with an unload method; calls generate();
              asserts unload() was called once.
        Test: mock_image_gen.unload.call_count == 1.
        """
        from xgen.config import AppConfig
        from xgen.generators.video import SimpleFrameVideoGenerator

        cfg = AppConfig(low_ram=True)

        def fake_img_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate", "unload"])
        mock_image_gen.generate.side_effect = fake_img_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", lambda *a, **kw: MagicMock(returncode=0, stderr=b""))

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12, config=cfg)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        mock_image_gen.unload.assert_called_once()

    def test_normal_mode_does_not_call_unload(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With low_ram=False, image_gen.unload() is NOT called.

        Why: Normal mode keeps the cache for the next generate() call.
        What: Same setup as above with low_ram=False; asserts unload not called.
        Test: mock_image_gen.unload.call_count == 0.
        """
        from xgen.config import AppConfig
        from xgen.generators.video import SimpleFrameVideoGenerator

        cfg = AppConfig(low_ram=False)

        def fake_img_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"frame_{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate", "unload"])
        mock_image_gen.generate.side_effect = fake_img_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", lambda *a, **kw: MagicMock(returncode=0, stderr=b""))

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12, config=cfg)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        mock_image_gen.unload.assert_not_called()


# ---------------------------------------------------------------------------
# CLI: memory flags wire into config correctly
# ---------------------------------------------------------------------------


class TestCliMemoryFlags:
    """CLI --max-memory, --mlx-cache-limit, and --low-ram override config."""

    def test_max_memory_flag_sets_config_field(self) -> None:
        """--max-memory 12 results in effective_config.max_memory_gb == 12.0.

        Why: CLI flag must actually reach the config that generators receive.
        What: Calls _build_effective_config(max_memory=12, ...); asserts
              returned config has max_memory_gb == 12.0.
        Test: effective.max_memory_gb == 12.0.
        """
        from xgen.cli import _build_effective_config
        from xgen.config import AppConfig

        effective = _build_effective_config(
            AppConfig(), max_memory=12.0, mlx_cache_limit=None, low_ram=False
        )
        assert effective.max_memory_gb == 12.0

    def test_mlx_cache_limit_flag_sets_config_field(self) -> None:
        """--mlx-cache-limit 4 results in effective_config.mlx_cache_limit_gb == 4.0.

        Why: Verifies the cache-limit flag propagates correctly.
        What: Calls _build_effective_config(mlx_cache_limit=4.0, ...);
              asserts mlx_cache_limit_gb == 4.0.
        Test: effective.mlx_cache_limit_gb == 4.0.
        """
        from xgen.cli import _build_effective_config
        from xgen.config import AppConfig

        effective = _build_effective_config(
            AppConfig(), max_memory=None, mlx_cache_limit=4.0, low_ram=False
        )
        assert effective.mlx_cache_limit_gb == 4.0

    def test_low_ram_flag_sets_config_field(self) -> None:
        """--low-ram results in effective_config.low_ram == True.

        Why: Verifies the low-RAM flag propagates correctly.
        What: Calls _build_effective_config(low_ram=True, ...);
              asserts low_ram == True.
        Test: effective.low_ram is True.
        """
        from xgen.cli import _build_effective_config
        from xgen.config import AppConfig

        effective = _build_effective_config(
            AppConfig(), max_memory=None, mlx_cache_limit=None, low_ram=True
        )
        assert effective.low_ram is True

    def test_no_overrides_preserves_module_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No CLI flags → effective config inherits the base config unchanged.

        Why: Ensures _build_effective_config with all-None overrides does not
             corrupt or alter the base config's max_memory_gb value. The test
             patches xgen.cli._config to have max_memory_gb=None to isolate
             from any XGEN_MAX_MEMORY_GB value set in a local .env file
             (e.g. a developer may have XGEN_MAX_MEMORY_GB=30 in .env during
             active batch renders).
        What: Replaces the module-level _config with a copy that has
              max_memory_gb=None, then calls _build_effective_config(None, None,
              False); asserts max_memory_gb is still None and low_ram is False.
        Test: effective.max_memory_gb is None, effective.low_ram is False.
        """
        import xgen.cli as cli_mod
        from xgen.cli import _build_effective_config

        # Isolate from any .env that sets XGEN_MAX_MEMORY_GB: pass an explicit
        # base config so this test does not depend on the ambient environment.
        # (_build_effective_config now takes the invocation-time base explicitly
        # instead of reading the module-level _config — see issue #105.)
        base_isolated = cli_mod._config.model_copy(update={"max_memory_gb": None})

        effective = _build_effective_config(
            base_isolated, max_memory=None, mlx_cache_limit=None, low_ram=False
        )
        assert effective.max_memory_gb is None
        assert effective.low_ram is False

    def test_cli_image_help_exit_code_zero(self) -> None:
        """xgen image --help exits 0 and mentions --max-memory.

        Why: Help must always work without triggering model loads; the new flags
             must appear in the help text.
        What: CliRunner invokes "image --help"; asserts exit_code==0 and
              "--max-memory" appears in output.
        Test: result.exit_code == 0 and "--max-memory" in result.output.
        """
        from typer.testing import CliRunner

        from xgen.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0, f"Non-zero exit: {result.output}"
        assert "--max-memory" in result.output
        assert "--low-ram" in result.output

    def test_cli_video_help_mentions_memory_flags(self) -> None:
        """xgen video --help exits 0 and mentions memory flags.

        Why: Memory flags must be available on the video sub-command too.
        What: CliRunner invokes "video --help"; asserts flags present.
        Test: "--max-memory" and "--low-ram" in result.output.
        """
        from typer.testing import CliRunner

        from xgen.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0
        assert "--max-memory" in result.output
        assert "--low-ram" in result.output

    def test_max_rss_flag_sets_config_field(self) -> None:
        """--max-rss 20 results in effective_config.max_rss_gb == 20.0.

        Why: CLI flag must propagate the RSS cap to config so the watchdog
             uses the user-provided value instead of the derived default.
        What: Calls _build_effective_config(max_rss=20.0, ...); asserts
              returned config has max_rss_gb == 20.0.
        Test: effective.max_rss_gb == 20.0.
        """
        from xgen.cli import _build_effective_config
        from xgen.config import AppConfig

        effective = _build_effective_config(
            AppConfig(), max_memory=None, mlx_cache_limit=None, low_ram=False, max_rss=20.0
        )
        assert effective.max_rss_gb == 20.0

    def test_max_rss_none_does_not_set_field(self) -> None:
        """--max-rss absent (None) leaves max_rss_gb at config default (None).

        Why: Not supplying the flag must not accidentally cap RSS at 0 bytes.
        What: Calls _build_effective_config(max_rss=None, ...); asserts
              max_rss_gb is None.
        Test: effective.max_rss_gb is None.
        """
        from xgen.cli import _build_effective_config
        from xgen.config import AppConfig

        # Force max_rss_gb=None on the base so the assertion is independent of any
        # ambient XGEN_MAX_RSS_GB (init kwargs outrank env in pydantic-settings).
        effective = _build_effective_config(
            AppConfig(max_rss_gb=None),
            max_memory=None,
            mlx_cache_limit=None,
            low_ram=False,
            max_rss=None,
        )
        assert effective.max_rss_gb is None

    def test_cli_image_help_mentions_max_rss(self) -> None:
        """xgen image --help output includes --max-rss flag.

        Why: The new flag must be discoverable via --help on all commands.
        What: CliRunner invokes "image --help"; asserts "--max-rss" in output.
        Test: "--max-rss" in result.output and result.exit_code == 0.
        """
        from typer.testing import CliRunner

        from xgen.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0
        assert "--max-rss" in result.output

    def test_cli_video_help_mentions_max_rss(self) -> None:
        """xgen video --help output includes --max-rss flag.

        Why: RSS cap must be settable per-invocation on the video command.
        What: CliRunner invokes "video --help"; asserts "--max-rss" in output.
        Test: "--max-rss" in result.output and result.exit_code == 0.
        """
        from typer.testing import CliRunner

        from xgen.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0
        assert "--max-rss" in result.output

    def test_cli_batch_help_mentions_max_rss(self) -> None:
        """xgen batch --help output includes --max-rss flag.

        Why: Long-running batch jobs benefit most from the RSS backstop.
        What: CliRunner invokes "batch --help"; asserts "--max-rss" in output.
        Test: "--max-rss" in result.output and result.exit_code == 0.
        """
        from typer.testing import CliRunner

        from xgen.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["batch", "--help"])
        assert result.exit_code == 0
        assert "--max-rss" in result.output


# ---------------------------------------------------------------------------
# RSS watchdog: config-level wiring (_maybe_start_rss_watchdog)
# ---------------------------------------------------------------------------


class TestRssWatchdogConfigWiring:
    """_maybe_start_rss_watchdog starts the right guard or skips correctly."""

    def setup_method(self) -> None:
        """Reset both mlx-configured and rss-watchdog state before each test."""
        from xgen.config import _reset_mlx_configured_for_testing, _reset_rss_watchdog_for_testing

        _reset_mlx_configured_for_testing()
        _reset_rss_watchdog_for_testing()

    def teardown_method(self) -> None:
        """Ensure watchdog is always cleaned up after each test."""
        from xgen.config import _reset_rss_watchdog_for_testing

        _reset_rss_watchdog_for_testing()

    def test_no_watchdog_when_both_limits_none(self) -> None:
        """No watchdog started when max_rss_gb=None AND max_memory_gb=None.

        Why: Users without any memory cap must not have a watchdog thread spun up
             — that would waste resources and pollute the test process.
        What: Calls _maybe_start_rss_watchdog with both limits None; asserts
              _rss_watchdog module var is still None.
        Test: import xgen.config; assert xgen.config._rss_watchdog is None.
        """
        import xgen.config as cfg_mod
        from xgen.config import AppConfig, _maybe_start_rss_watchdog

        cfg = AppConfig(max_memory_gb=None, max_rss_gb=None)
        _maybe_start_rss_watchdog(cfg)
        assert cfg_mod._rss_watchdog is None

    def test_watchdog_started_when_max_rss_gb_set(self) -> None:
        """Watchdog starts when max_rss_gb is explicitly set.

        Why: Explicit RSS cap must always activate the backstop.
        What: Calls _maybe_start_rss_watchdog with max_rss_gb=8.0; asserts
              _rss_watchdog is not None and has a live thread.
        Test: _rss_watchdog is not None and _rss_watchdog._thread.is_alive().
        """
        import xgen.config as cfg_mod
        from xgen.config import AppConfig, _maybe_start_rss_watchdog

        cfg = AppConfig(max_rss_gb=8.0, max_memory_gb=None)
        _maybe_start_rss_watchdog(cfg)
        assert cfg_mod._rss_watchdog is not None
        assert cfg_mod._rss_watchdog._thread is not None
        assert cfg_mod._rss_watchdog._thread.is_alive()

    def test_rss_headroom_derived_from_max_memory_gb(self) -> None:
        """When max_rss_gb=None and max_memory_gb=16, limit = int(16 * 1.1 * GB).

        Why: The auto-derived backstop must use the documented headroom formula
             so the soft cap (MLX) fires first and the hard cap (RSS) acts as
             the true backstop.
        What: Patches MemoryGuard; calls _maybe_start_rss_watchdog with
              max_memory_gb=16.0, max_rss_gb=None; asserts MemoryGuard was
              constructed with the exact derived byte count.
        Test: MockGuard.assert_called_once_with(limit_bytes=int(16*1.1*1024**3)).
        """
        from unittest.mock import MagicMock, patch

        from xgen.config import _GB, _RSS_HEADROOM_FACTOR, AppConfig, _maybe_start_rss_watchdog

        cfg = AppConfig(max_memory_gb=16.0, max_rss_gb=None)
        expected_bytes = int(16.0 * _RSS_HEADROOM_FACTOR * _GB)

        with patch("xgen.memory_guard.MemoryGuard") as MockGuard:
            mock_instance = MockGuard.return_value
            mock_instance._thread = MagicMock()
            _maybe_start_rss_watchdog(cfg)

        MockGuard.assert_called_once_with(limit_bytes=expected_bytes)
        mock_instance.start.assert_called_once()

    def test_explicit_max_rss_gb_takes_precedence_over_headroom(self) -> None:
        """Explicit max_rss_gb is used as-is, not multiplied by headroom.

        Why: User-supplied value must win over the auto-derived default — same
             precedence rule as explicit vs. auto cache limits.
        What: Sets both max_memory_gb=16 and max_rss_gb=20; asserts
              MemoryGuard gets limit_bytes from max_rss_gb, not the headroom.
        Test: MockGuard.assert_called_once_with(limit_bytes=int(20 * GB)).
        """
        from unittest.mock import MagicMock, patch

        from xgen.config import _GB, AppConfig, _maybe_start_rss_watchdog

        cfg = AppConfig(max_memory_gb=16.0, max_rss_gb=20.0)
        expected_bytes = int(20.0 * _GB)

        with patch("xgen.memory_guard.MemoryGuard") as MockGuard:
            mock_instance = MockGuard.return_value
            mock_instance._thread = MagicMock()
            _maybe_start_rss_watchdog(cfg)

        MockGuard.assert_called_once_with(limit_bytes=expected_bytes)

    def test_watchdog_idempotent_through_maybe_start(self) -> None:
        """_maybe_start_rss_watchdog is idempotent: second call is a no-op.

        Why: _ensure_mlx_configured gates via _mlx_configured but tests may call
             _maybe_start_rss_watchdog directly multiple times.
        What: Calls _maybe_start_rss_watchdog twice; asserts MemoryGuard was
              constructed only once (second call returns early).
        Test: MockGuard.call_count == 1.
        """
        from unittest.mock import MagicMock, patch

        from xgen.config import AppConfig, _maybe_start_rss_watchdog

        cfg = AppConfig(max_rss_gb=8.0)

        with patch("xgen.memory_guard.MemoryGuard") as MockGuard:
            mock_instance = MockGuard.return_value
            mock_instance._thread = MagicMock()
            _maybe_start_rss_watchdog(cfg)
            _maybe_start_rss_watchdog(cfg)  # second call — must be no-op

        assert MockGuard.call_count == 1, "MemoryGuard must only be constructed once"
