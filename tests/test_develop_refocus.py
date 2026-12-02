"""Unit tests for xgen.develop.refocus — the Apple Depth Pro bridge.

All tests in this file are OFFLINE — the lazy `mflux` imports inside
compute_depth_map are intercepted via `sys.modules` patching (mirroring
tests/test_develop_upscale.py's established pattern), so no real Depth Pro
weights are ever loaded or downloaded. render_lock is monkeypatched to a
no-op context manager stub in every offline test, since AppConfig's default
render_lock_path lives under the real home directory and this suite must
never touch the filesystem outside tmp_path.

Coverage:
  1. A missing `mflux` install (the lazy import itself failing) raises
     ImportError with an actionable message.
  2. DepthPro construction/create_depth_map raising ANY exception (weights
     unavailable, interrupted download, corrupt cache, etc.) is caught and
     re-raised as a single actionable RuntimeError — never a raw traceback —
     and the render lock is released (the context manager exits) even on
     failure.
  3. A successful DepthPro call: depth_array is normalized via
     (depth_array - min_depth) / (max_depth - min_depth), resized to the
     source image's actual (width, height) when it doesn't already match,
     and returned as float32 in [0, 1] with no NaN.
  4. A degenerate (min_depth == max_depth) result returns an all-0.5 plane
     rather than dividing by ~0.
  5. A real Depth Pro run (no mocking) is @pytest.mark.integration and
     SKIPPED by default (no model download in the offline test run).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from xgen.config import AppConfig
from xgen.develop import refocus
from xgen.develop.refocus import compute_depth_map

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DEPTH_PRO_MODULE_PATH = "mflux.models.depth_pro.model.depth_pro"


def _make_png(path: Path, size: tuple[int, int] = (16, 12)) -> Path:
    """Write a tiny synthetic RGB PNG of the given (width, height) to path."""
    width, height = size
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


class _NullContext:
    """Minimal no-op context manager stand-in for render_lock(config)."""

    entered = 0
    exited = 0

    def __enter__(self) -> None:
        _NullContext.entered += 1
        return None

    def __exit__(self, *exc: object) -> bool:
        _NullContext.exited += 1
        return False


def _make_config(tmp_path: Path) -> AppConfig:
    """AppConfig with the render lock disabled and scratch dir under tmp_path."""
    return AppConfig(
        _env_file=None,
        render_lock_enabled=False,
        develop_scratch_dir=tmp_path / "scratch",
    )


def _patch_depth_pro_module(monkeypatch: pytest.MonkeyPatch, fake_module: ModuleType) -> None:
    """Patch sys.modules so compute_depth_map's lazy mflux import resolves to fake_module.

    Why: compute_depth_map imports DepthPro lazily, inside the function body
         — the only way to intercept that without real Depth Pro weights is
         to pre-populate sys.modules for the exact dotted path
         (mflux.models.depth_pro.model.depth_pro), same technique
         tests/test_develop_upscale.py uses for SeedVR2.
    """
    fake_modules: dict[str, Any] = {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.depth_pro": MagicMock(),
        "mflux.models.depth_pro.model": MagicMock(),
        _DEPTH_PRO_MODULE_PATH: fake_module,
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(refocus, "_ensure_mlx_configured", MagicMock())


def _make_fake_depth_result(
    depth_array: np.ndarray, min_depth: float, max_depth: float
) -> MagicMock:
    result = MagicMock()
    result.depth_array = depth_array
    result.min_depth = min_depth
    result.max_depth = max_depth
    return result


# ---------------------------------------------------------------------------
# 1. Missing mflux install
# ---------------------------------------------------------------------------


class TestComputeDepthMapImportError:
    """A missing `mflux` install raises ImportError, not RuntimeError."""

    def test_missing_mflux_raises_import_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Setting sys.modules[...] = None simulates an absent mflux install.

        Why: Python's import machinery raises ImportError immediately when a
             dotted module name is present in sys.modules with value None —
             this is the standard technique for simulating "package not
             installed" without actually uninstalling anything.
        Test: pytest.raises(ImportError) with a message mentioning mflux and
              "uv sync".
        """
        monkeypatch.setitem(sys.modules, _DEPTH_PRO_MODULE_PATH, None)
        source = _make_png(tmp_path / "source.png")

        with pytest.raises(ImportError, match="mflux"):
            compute_depth_map(source, _make_config(tmp_path))


# ---------------------------------------------------------------------------
# 2. Graceful RuntimeError wrapping
# ---------------------------------------------------------------------------


class TestComputeDepthMapGracefulFailure:
    """Any exception from DepthPro construction/create_depth_map becomes a
    single actionable RuntimeError, and the render lock is always released.
    """

    def test_construction_failure_wrapped_as_runtime_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DepthPro(...) raising (e.g. weight download failure) is wrapped.

        Test: pytest.raises(RuntimeError) whose message names the image
              path, the ~1.9 GB download, and the Apple non-commercial
              license; the original OSError message is preserved via
              exception chaining (__cause__).
        """
        fake_module = ModuleType(_DEPTH_PRO_MODULE_PATH)
        fake_module.DepthPro = MagicMock(  # type: ignore[attr-defined]
            side_effect=OSError("weight download interrupted")
        )
        _patch_depth_pro_module(monkeypatch, fake_module)
        monkeypatch.setattr(refocus, "render_lock", lambda config: _NullContext())

        source = _make_png(tmp_path / "source.png")

        with pytest.raises(RuntimeError, match="1.9 GB") as exc_info:
            compute_depth_map(source, _make_config(tmp_path))

        assert "non-commercial" in str(exc_info.value)
        assert str(source) in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, OSError)

    def test_create_depth_map_failure_wrapped_as_runtime_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """model.create_depth_map(...) raising is likewise wrapped, and the
        render lock's __exit__ still runs (lock released on failure).
        """
        mock_model = MagicMock()
        mock_model.create_depth_map.side_effect = RuntimeError("mlx eval error")
        fake_module = ModuleType(_DEPTH_PRO_MODULE_PATH)
        fake_module.DepthPro = MagicMock(return_value=mock_model)  # type: ignore[attr-defined]
        _patch_depth_pro_module(monkeypatch, fake_module)
        monkeypatch.setattr(refocus, "render_lock", lambda config: _NullContext())
        _NullContext.entered = 0
        _NullContext.exited = 0

        source = _make_png(tmp_path / "source.png")

        with pytest.raises(RuntimeError, match="Depth Pro failed"):
            compute_depth_map(source, _make_config(tmp_path))

        assert _NullContext.entered == 1
        assert _NullContext.exited == 1


# ---------------------------------------------------------------------------
# 3. Successful normalization / resize
# ---------------------------------------------------------------------------


class TestComputeDepthMapSuccess:
    """A successful DepthPro call normalizes depth_array and resizes it to
    the source image's actual (width, height).
    """

    def test_normalizes_and_resizes_to_source_dimensions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A small raw depth_array (different resolution than the source) is
        normalized to [0, 1] and resized to match the source's (H, W).

        Test: result.shape == (source_height, source_width); dtype float32;
              values in [0, 1]; no NaN; the nearest raw-depth region ends up
              close to 0.0 and the farthest close to 1.0 after resize
              (bilinear resampling keeps monotonic ordering on a simple
              two-level synthetic input).
        """
        source_size = (16, 12)  # (width, height)
        source = _make_png(tmp_path / "source.png", source_size)

        # Raw depth_array at a DIFFERENT resolution than the source, as the
        # real mflux DepthPro does (see refocus.py's module docstring).
        raw_depth = np.zeros((8, 8), dtype=np.float32)
        raw_depth[:, 4:] = 10.0  # "far" half has a larger raw metric value
        result = _make_fake_depth_result(raw_depth, min_depth=0.0, max_depth=10.0)

        mock_model = MagicMock()
        mock_model.create_depth_map.return_value = result
        fake_module = ModuleType(_DEPTH_PRO_MODULE_PATH)
        fake_module.DepthPro = MagicMock(return_value=mock_model)  # type: ignore[attr-defined]
        _patch_depth_pro_module(monkeypatch, fake_module)
        monkeypatch.setattr(refocus, "render_lock", lambda config: _NullContext())

        depth = compute_depth_map(source, _make_config(tmp_path))

        assert depth.dtype == np.float32
        assert depth.shape == (source_size[1], source_size[0])  # (height, width)
        assert not np.isnan(depth).any()
        assert float(depth.min()) >= 0.0
        assert float(depth.max()) <= 1.0
        # Left (near, raw=0.0) side stays close to 0.0; right (far, raw=10.0)
        # side stays close to 1.0, despite the resize.
        assert float(depth[:, :4].mean()) < 0.2
        assert float(depth[:, -4:].mean()) > 0.8

    def test_degenerate_flat_depth_returns_mid_gray(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """min_depth == max_depth (a perfectly flat depth result) returns an
        all-0.5 plane instead of dividing by ~0.

        Test: result is entirely 0.5 (within float tolerance); no NaN.
        """
        source = _make_png(tmp_path / "source.png", (8, 8))
        raw_depth = np.full((8, 8), 3.0, dtype=np.float32)
        result = _make_fake_depth_result(raw_depth, min_depth=3.0, max_depth=3.0)

        mock_model = MagicMock()
        mock_model.create_depth_map.return_value = result
        fake_module = ModuleType(_DEPTH_PRO_MODULE_PATH)
        fake_module.DepthPro = MagicMock(return_value=mock_model)  # type: ignore[attr-defined]
        _patch_depth_pro_module(monkeypatch, fake_module)
        monkeypatch.setattr(refocus, "render_lock", lambda config: _NullContext())

        depth = compute_depth_map(source, _make_config(tmp_path))

        assert not np.isnan(depth).any()
        assert np.allclose(depth, 0.5)


# ---------------------------------------------------------------------------
# 4. Real Depth Pro (integration only — skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_real_depth_pro_run(tmp_path: Path) -> None:
    """A real, unmocked Depth Pro run against a tiny synthetic photo.

    Why: The offline tests above never exercise the real mflux DepthPro
         model — this integration test is the one place that does, guarded
         behind @pytest.mark.integration (excluded by the default
         `-m 'not integration'` addopts) so it never triggers a ~1.9 GB
         weight download in CI or a routine offline test run.
    What: Downloads/loads real Depth Pro weights (first run only) and
          computes a real depth map for a tiny synthetic RGB image; asserts
          the returned array's shape, dtype, and [0, 1] range.
    Test: Run explicitly via `pytest -m integration` on a machine with
          network access and Apple Silicon / MLX.
    """
    source = _make_png(tmp_path / "source.png", (32, 24))
    config = AppConfig(_env_file=None, render_lock_enabled=False)

    depth = compute_depth_map(source, config)

    assert depth.shape == (24, 32)
    assert depth.dtype == np.float32
    assert float(depth.min()) >= 0.0
    assert float(depth.max()) <= 1.0
