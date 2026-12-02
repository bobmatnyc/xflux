"""Unit tests for xgen.develop.upscale — the SeedVR2 faithful-upscale bridge.

All tests are OFFLINE — the lazy `mflux` imports inside apply_seedvr2_upscale
are intercepted via `sys.modules` patching (mirroring tests/test_generators.py's
established pattern for MFluxImageGenerator), so no real SeedVR2 weights are
ever loaded or downloaded. render_lock is monkeypatched to a no-op context
manager stub in every test, since AppConfig's default render_lock_path lives
under the real home directory and this suite must never touch the filesystem
outside tmp_path.

Coverage:
  1. seed/image_path/resolution/softness are forwarded verbatim to
     SeedVR2.generate_image; a bare-int resolution string parses to a plain
     int, an "Nx" string parses via mflux's ScaleFactor.parse.
  2. seed=0 is preserved (not treated as falsy / re-randomised); seed=None
     dispatches a random non-negative int.
  3. The render lock is acquired around the model construction + generate call.
  4. progress_cb, when provided, is registered on the model via the same
     _register_progress_callback machinery MFluxImageGenerator uses.
  5. The returned ImageResult's path/width/height reflect the (upscaled)
     stub result, not the source image; the scratch output lands under
     config.get_develop_scratch_dir().
  6. A real SeedVR2 run (no mocking) is @pytest.mark.integration.
  7. blend_preserve_detail (the text/detail-preservation guard): synthetic
     arrays prove the mask favours the faithful layer in a divergent
     high-contrast ("text") region and SeedVR2 in a smooth-detail region;
     strength=0.0 is an exact no-op; shape/dtype/range and the shape-mismatch
     ValueError are asserted directly.
  8. apply_seedvr2_upscale's text_guard wiring: text_guard=True (the default)
     blends against a real stub PIL image; text_guard=False (used by every
     test in section 2 above, whose stub `.image` is a bare SimpleNamespace
     exposing only `.size` — NOT array-convertible) skips the blend entirely
     and saves the raw SeedVR2 result via result.save(), exactly matching
     this module's pre-guard behaviour.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from xgen.config import AppConfig
from xgen.develop import upscale
from xgen.develop.upscale import (
    SEEDVR2_MODEL_NAME,
    _box_blur,
    _box_blur_1d,
    _capped_dispatch_plan,
    _parse_resolution,
    _predicted_output_long_edge,
    apply_seedvr2_upscale,
)
from xgen.models import ImageResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png(path: Path, size: tuple[int, int] = (32, 32)) -> Path:
    """Write a tiny synthetic RGB PNG of the given (width, height) to path."""
    width, height = size
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


class _FakeGeneratedImage:
    """Stand-in for mflux's GeneratedImage — the real SeedVR2.generate_image()
    return type. Only the two members apply_seedvr2_upscale actually uses
    (`.image.size` and `.save(path)`) are implemented.
    """

    def __init__(self, size: tuple[int, int]) -> None:
        self.image = SimpleNamespace(size=size)
        self.saved_to: Path | None = None

    def save(self, path: str) -> None:
        self.saved_to = Path(path)
        Path(path).write_bytes(b"FAKE-PNG-BYTES")


class _NullContext:
    """Minimal no-op context manager stand-in for render_lock(config)."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _make_config(tmp_path: Path) -> AppConfig:
    """AppConfig with the render lock disabled and scratch dir under tmp_path.

    Why: The real render_lock_path default lives under the home directory;
         disabling it keeps this suite hermetic even in tests that don't
         additionally monkeypatch upscale.render_lock. settings_path is
         likewise pinned under tmp_path (rather than left at its default,
         which resolves under the real Application Support directory) since
         apply_seedvr2_upscale now reads Settings.ai_enhance_max_long_edge
         via SettingsStore on every call — a settings.json is created here
         with the library default (4096), which every test in this module
         relies on being far larger than its tiny synthetic images.
    """
    return AppConfig(
        _env_file=None,
        render_lock_enabled=False,
        develop_scratch_dir=tmp_path / "scratch",
        settings_path=tmp_path / "settings.json",
    )


def _patch_mflux_seedvr2(
    monkeypatch: pytest.MonkeyPatch, *, generate_image_return: Any
) -> MagicMock:
    """Patch sys.modules so apply_seedvr2_upscale's lazy mflux imports resolve
    to mocks; return the mocked SeedVR2 model INSTANCE (SeedVR2(...)'s
    return value) so callers can assert against its .generate_image call.

    Why: apply_seedvr2_upscale imports ModelConfig and SeedVR2 lazily, inside
         the function body — the only way to intercept that without a real
         mflux install is to pre-populate sys.modules (see
         tests/test_generators.py for the established pattern). Also
         monkeypatches upscale._ensure_mlx_configured to a no-op so this
         suite never touches real MLX/RSS-watchdog global state.
    """
    mock_instance = MagicMock()
    mock_instance.generate_image.return_value = generate_image_return
    mock_seedvr2_cls = MagicMock(return_value=mock_instance)

    mock_model_config = MagicMock()
    mock_model_config.seedvr2_3b.return_value = "seedvr2-3b-config"

    fake_modules: dict[str, Any] = {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
        "mflux.models.seedvr2": MagicMock(),
        "mflux.models.seedvr2.variants": MagicMock(),
        "mflux.models.seedvr2.variants.upscale": MagicMock(),
        "mflux.models.seedvr2.variants.upscale.seedvr2": MagicMock(SeedVR2=mock_seedvr2_cls),
        # _parse_resolution's "Nx" branch (used by every "2x"-default test
        # below) also lazily imports mflux.utils.scale_factor — stub it to a
        # real-ish "Nx" -> object-with-.value parse (mirroring mflux's own
        # ScaleFactor dataclass shape) rather than a bare passthrough, since
        # apply_seedvr2_upscale's resolution cap (_predicted_output_long_edge)
        # reads `.value` off a non-int resolution exactly like the real
        # SeedVR2Util.preprocess_image does.
        "mflux.utils": MagicMock(),
        "mflux.utils.scale_factor": MagicMock(
            ScaleFactor=MagicMock(
                parse=lambda text: SimpleNamespace(value=float(text.rstrip("xX")))
            )
        ),
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(upscale, "_ensure_mlx_configured", MagicMock())
    return mock_instance


# ---------------------------------------------------------------------------
# 1. _parse_resolution
# ---------------------------------------------------------------------------


class TestParseResolution:
    """_parse_resolution distinguishes a bare pixel int from a scale factor."""

    def test_bare_int_string_parses_to_int(self) -> None:
        """ "768" parses to the plain int 768, not a ScaleFactor."""
        assert _parse_resolution("768") == 768
        assert isinstance(_parse_resolution("768"), int)

    def test_scale_factor_string_delegates_to_mflux(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ "2x" delegates to mflux.utils.scale_factor.ScaleFactor.parse.

        Why: apply_seedvr2_upscale must hand SeedVR2.generate_image an
             mflux-native int | ScaleFactor value — re-implementing
             ScaleFactor's own parsing here would risk drifting from mflux's
             actual accepted formats.
        What: Patches sys.modules so mflux.utils.scale_factor.ScaleFactor.parse
              is a MagicMock returning a sentinel; asserts _parse_resolution
              returns that sentinel and that parse was called with "2x".
        """
        sentinel = object()
        mock_parse = MagicMock(return_value=sentinel)
        monkeypatch.setitem(sys.modules, "mflux", MagicMock())
        monkeypatch.setitem(sys.modules, "mflux.utils", MagicMock())
        monkeypatch.setitem(
            sys.modules,
            "mflux.utils.scale_factor",
            MagicMock(ScaleFactor=MagicMock(parse=mock_parse)),
        )

        result = _parse_resolution("2x")

        assert result is sentinel
        mock_parse.assert_called_once_with("2x")


# ---------------------------------------------------------------------------
# 2. apply_seedvr2_upscale dispatch
# ---------------------------------------------------------------------------


class TestApplySeedvr2Upscale:
    """apply_seedvr2_upscale forwards seed/resolution/softness and returns
    an ImageResult reflecting the (upscaled) stub output.

    Every call below passes text_guard=False: _FakeGeneratedImage.image is a
    bare SimpleNamespace exposing only `.size` (not a real, array-convertible
    PIL Image), which is exactly what the text_guard=False path is for — see
    TestApplySeedvr2UpscaleTextGuard (section 4 below) for the guard's own
    dedicated coverage against a real stub image.
    """

    def test_forwards_seed_image_path_resolution_softness(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """generate_image receives seed, str(image_path), resolution, softness verbatim."""
        source = _make_png(tmp_path / "source.png", (32, 32))
        stub_result = _FakeGeneratedImage(size=(64, 64))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        result = apply_seedvr2_upscale(
            source,
            resolution="768",
            softness=0.3,
            config=_make_config(tmp_path),
            seed=12345,
            text_guard=False,
        )

        mock_instance.generate_image.assert_called_once()
        call_kwargs = mock_instance.generate_image.call_args.kwargs
        assert call_kwargs["seed"] == 12345
        assert call_kwargs["image_path"] == str(source)
        assert call_kwargs["resolution"] == 768
        assert call_kwargs["softness"] == 0.3

        assert isinstance(result, ImageResult)
        assert result.model == SEEDVR2_MODEL_NAME
        assert result.seed == 12345
        assert result.width == 64
        assert result.height == 64
        assert result.path.exists()
        assert result.path.read_bytes() == b"FAKE-PNG-BYTES"

    def test_seed_zero_is_preserved(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """seed=0 is used as-is, never re-randomised (falsy-zero trap)."""
        source = _make_png(tmp_path / "source.png")
        stub_result = _FakeGeneratedImage(size=(32, 32))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        result = apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=_make_config(tmp_path),
            seed=0,
            text_guard=False,
        )

        assert mock_instance.generate_image.call_args.kwargs["seed"] == 0
        assert result.seed == 0

    def test_seed_none_generates_a_random_seed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """seed=None (the default) dispatches SOME non-negative int seed."""
        source = _make_png(tmp_path / "source.png")
        stub_result = _FakeGeneratedImage(size=(32, 32))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        result = apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=_make_config(tmp_path), text_guard=False
        )

        dispatched_seed = mock_instance.generate_image.call_args.kwargs["seed"]
        assert isinstance(dispatched_seed, int)
        assert dispatched_seed >= 0
        assert result.seed == dispatched_seed

    def test_render_lock_is_entered_around_the_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """render_lock(config) is entered before generate_image and exited after.

        Why: SeedVR2 loads multi-GB MLX weights exactly like every other
             generator — it must never run concurrently with another render.
        What: Replaces upscale.render_lock with a recording stub; asserts
              __enter__ was called before generate_image and __exit__ after.
        """
        source = _make_png(tmp_path / "source.png")
        stub_result = _FakeGeneratedImage(size=(32, 32))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)

        events: list[str] = []

        def _record_generate(**kwargs: Any) -> _FakeGeneratedImage:
            events.append("generate_image")
            return stub_result

        mock_instance.generate_image.side_effect = _record_generate

        class _RecordingLock:
            def __enter__(self) -> None:
                events.append("enter")

            def __exit__(self, *exc: object) -> None:
                events.append("exit")

        monkeypatch.setattr(upscale, "render_lock", lambda config: _RecordingLock())

        apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=_make_config(tmp_path),
            text_guard=False,
        )

        assert events == ["enter", "generate_image", "exit"]

    def test_progress_cb_registered_on_the_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """progress_cb is registered on the model via _register_progress_callback.

        Why: SeedVR2 (an mflux nn.Module) exposes the same
             `.callbacks.register(...)` in-loop callback protocol as every
             other mflux generator — reusing _register_progress_callback
             keeps this bridge consistent with MFluxImageGenerator instead
             of re-implementing the wrapping logic.
        """
        source = _make_png(tmp_path / "source.png")
        stub_result = _FakeGeneratedImage(size=(32, 32))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        mock_register = MagicMock()
        monkeypatch.setattr(upscale, "_register_progress_callback", mock_register)

        def _progress_cb(fraction: float, step: int | None, total: int | None) -> None:
            pass

        apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=_make_config(tmp_path),
            progress_cb=_progress_cb,
            text_guard=False,
        )

        mock_register.assert_called_once_with(mock_instance, _progress_cb)

    def test_scratch_output_written_under_develop_scratch_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The returned ImageResult.path lives under config.get_develop_scratch_dir()."""
        source = _make_png(tmp_path / "source.png")
        stub_result = _FakeGeneratedImage(size=(48, 48))
        _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        config = _make_config(tmp_path)
        result = apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        assert result.path.parent == config.get_develop_scratch_dir()
        assert result.path.suffix == ".png"


# ---------------------------------------------------------------------------
# 3. blend_preserve_detail — the text/detail-preservation guard's pure-numpy core
# ---------------------------------------------------------------------------


def _make_text_guard_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic (faithful, seedvr2) pair with a divergent "text"
    block and a low-divergence smooth-detail region, at fixed pixel
    locations tests sample directly.

    Why: blend_preserve_detail's mask depends on a 70th/99.3rd-percentile
         normalisation of the WHOLE image, so a realistic test needs most of
         the image to be low-divergence/low-edge "boring" content, with only
         a small, genuinely divergent+high-contrast region standing out —
         exactly the shape a real mangled-text region has against an
         otherwise-faithful SeedVR2 upscale.
    What: A 160x160 RGB pair. faithful is a smooth horizontal gradient
          background with two carved-out regions: rows 30:60/cols 30:130 get
          a thin high-contrast stripe pattern (mimicking small text), and
          rows 100:140/cols 30:130 get a smooth low-amplitude sine texture
          (mimicking genuine fine detail, not text). seedvr2 starts as a
          copy of faithful, then: the stripe region is replaced with
          unrelated random noise (SeedVR2 "mangled" it — high divergence at
          a real edge), and the smooth region gets a small extra sine
          perturbation (SeedVR2 added genuine fine detail — low divergence).
    Test: See TestBlendPreserveDetail below — samples (45, 80) (inside the
          text block) and (120, 80) (inside the smooth region).
    """
    height, width = 160, 160
    rng = np.random.default_rng(0)

    xx = np.arange(width, dtype=np.float32)
    base = (0.3 + 0.1 * (xx / width)).astype(np.float32)
    faithful = np.stack([base, base, base], axis=-1)
    faithful = np.tile(faithful[None, :, :], (height, 1, 1)).astype(np.float32)

    text_rows, text_cols = slice(30, 60), slice(30, 130)
    stripe = (np.arange(30, 130) % 4 < 2).astype(np.float32)
    stripe_img = np.tile(stripe, (30, 1))
    for c in range(3):
        faithful[text_rows, text_cols, c] = stripe_img

    smooth_rows, smooth_cols = slice(100, 140), slice(30, 130)
    smooth_pattern = (0.5 + 0.05 * np.sin(np.linspace(0, 6.28, 100))).astype(np.float32)
    smooth_pattern = np.tile(smooth_pattern[None, :], (40, 1))
    for c in range(3):
        faithful[smooth_rows, smooth_cols, c] = smooth_pattern

    seedvr2 = faithful.copy()
    noise = rng.uniform(0.3, 0.7, size=(30, 100)).astype(np.float32)
    for c in range(3):
        seedvr2[text_rows, text_cols, c] = noise

    fine_detail = (0.02 * np.sin(np.linspace(0, 40, 100))).astype(np.float32)
    fine_detail = np.tile(fine_detail[None, :], (40, 1))
    for c in range(3):
        seedvr2[smooth_rows, smooth_cols, c] = smooth_pattern + fine_detail

    return faithful, seedvr2


class TestBlendPreserveDetail:
    """blend_preserve_detail composites the faithful layer back only where
    SeedVR2 structurally diverged at a real high-contrast edge (text/fine
    lines), keeping SeedVR2 everywhere else.
    """

    def test_divergent_text_region_favours_faithful(self) -> None:
        """A divergent, high-contrast ("text") region ends up close to the
        faithful layer, not SeedVR2 — the mask goes to ~1 there.

        Why: This is the guard's entire purpose — a region where SeedVR2's
             own output structurally disagrees with a trustworthy classic
             upscale AT a real edge is exactly the signature of mangled
             text, and must be pulled back toward the faithful layer.
        What: Samples pixel (45, 80) (inside the synthetic "text" block from
              _make_text_guard_arrays) in the blended output; asserts it is
              close to faithful and far from seedvr2 at that pixel.
        Test: np.allclose(out[45, 80], faithful[45, 80], atol=0.05) and
              NOT close to seedvr2[45, 80].
        """
        faithful, seedvr2 = _make_text_guard_arrays()
        out = upscale.blend_preserve_detail(seedvr2, faithful, strength=1.0)

        assert np.allclose(out[45, 80], faithful[45, 80], atol=0.05)
        assert not np.allclose(out[45, 80], seedvr2[45, 80], atol=0.05)

    def test_smooth_detail_region_favours_seedvr2(self) -> None:
        """A low-divergence smooth-detail region stays close to SeedVR2, not
        the faithful layer — the mask goes to ~0 there.

        Why: The guard must NOT touch regions where SeedVR2 genuinely added
             fine detail without diverging from real structure — that is
             the entire point of preferring SeedVR2 by default.
        What: Samples pixel (120, 80) (inside the synthetic smooth-detail
              region) in the blended output; asserts it is close to seedvr2
              and (measurably) different from the un-detailed faithful pixel.
        Test: np.allclose(out[120, 80], seedvr2[120, 80], atol=0.01).
        """
        faithful, seedvr2 = _make_text_guard_arrays()
        out = upscale.blend_preserve_detail(seedvr2, faithful, strength=1.0)

        assert np.allclose(out[120, 80], seedvr2[120, 80], atol=0.01)

    def test_strength_zero_is_an_exact_noop(self) -> None:
        """strength=0.0 returns seedvr2_rgb exactly, unchanged.

        Why: A caller dialling the guard fully off must get byte-for-byte
             the raw SeedVR2 array back, not an approximately-equal result —
             this is also the fast path that skips all mask computation.
        Test: np.array_equal(out, seedvr2) — exact, not np.allclose.
        """
        faithful, seedvr2 = _make_text_guard_arrays()
        out = upscale.blend_preserve_detail(seedvr2, faithful, strength=0.0)

        assert np.array_equal(out, seedvr2)

    def test_output_shape_dtype_and_range(self) -> None:
        """Output matches the inputs' (H, W, 3) shape, is float32, and stays in [0, 1]."""
        faithful, seedvr2 = _make_text_guard_arrays()
        out = upscale.blend_preserve_detail(seedvr2, faithful, strength=0.6)

        assert out.shape == seedvr2.shape
        assert out.dtype == np.float32
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_mismatched_shapes_raise_value_error(self) -> None:
        """A seedvr2/faithful shape mismatch raises ValueError, not a numpy crash."""
        faithful, seedvr2 = _make_text_guard_arrays()
        with pytest.raises(ValueError, match="same"):
            upscale.blend_preserve_detail(seedvr2, faithful[:80], strength=1.0)


# ---------------------------------------------------------------------------
# 4. apply_seedvr2_upscale's text_guard wiring
# ---------------------------------------------------------------------------


class TestApplySeedvr2UpscaleTextGuard:
    """text_guard=True (the default) blends against a real stub image;
    text_guard=False skips the blend and saves the raw SeedVR2 result.
    """

    def test_text_guard_default_blends_and_saves_a_real_png(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With a real stub `.image` (not a bare SimpleNamespace), the
        default text_guard=True path blends and writes a real, re-openable
        PNG at the SeedVR2 output size.

        Why: apply_seedvr2_upscale's text_guard branch calls
             result.image.convert("RGB") and re-opens image_path — both
             require real, array-convertible PIL Images, unlike the
             SimpleNamespace stub used everywhere in section 2 (which is
             exactly why those tests pass text_guard=False).
        What: Builds a real 16x16 source PNG and a real 32x32 stub "SeedVR2
              output" PIL Image (a different flat colour, so a successful
              blend/save is externally observable); patches mflux so
              generate_image returns a _FakeGeneratedImage wrapping that
              real image; asserts the saved output file is a valid,
              re-openable PNG at the stub's (32, 32) size.
        Test: Image.open(result.path).size == (32, 32).
        """
        source = _make_png(tmp_path / "source.png", (16, 16))
        stub_pil_image = Image.new("RGB", (32, 32), color=(10, 200, 30))
        stub_result = _FakeGeneratedImage(size=(32, 32))
        stub_result.image = stub_pil_image
        _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        result = apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=_make_config(tmp_path)
        )

        assert result.width == 32
        assert result.height == 32
        with Image.open(result.path) as saved:
            assert saved.size == (32, 32)

    def test_text_guard_strength_zero_matches_raw_seedvr2_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """text_guard=True with text_guard_strength=0.0 saves pixels
        identical (within PNG round-trip rounding) to the raw SeedVR2 stub.

        Why: blend_preserve_detail's strength=0.0 fast path is an exact
             no-op — routed through apply_seedvr2_upscale's own PNG
             encode/decode, the saved output must still match the stub
             image's pixels (up to 8-bit rounding, since both round-trip
             through the same uint8 PNG representation).
        What: Same stub setup as the previous test, but with
              text_guard_strength=0.0; asserts the saved PNG's pixel values
              equal the stub image's own pixel array exactly (both are
              already 8-bit, so no rounding drift).
        Test: np.array_equal(saved_array, stub_array).
        """
        source = _make_png(tmp_path / "source.png", (16, 16))
        stub_pil_image = Image.new("RGB", (32, 32), color=(50, 90, 150))
        stub_result = _FakeGeneratedImage(size=(32, 32))
        stub_result.image = stub_pil_image
        _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        result = apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=_make_config(tmp_path),
            text_guard_strength=0.0,
        )

        with Image.open(result.path) as saved:
            saved_array = np.asarray(saved.convert("RGB"))
        stub_array = np.asarray(stub_pil_image)
        assert np.array_equal(saved_array, stub_array)

    def test_text_guard_false_skips_blend_and_uses_result_save(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """text_guard=False calls result.save() directly, never touching
        result.image for pixel data — safe even with a non-array stub.

        Why: Confirms the opt-out path never attempts the blend (which would
             crash against a SimpleNamespace stub), preserving this
             module's pre-guard behaviour exactly.
        What: Reuses the SimpleNamespace-based _FakeGeneratedImage stub (its
              .save() writes a fixed byte sentinel); asserts the saved file
              contains that exact sentinel, proving result.save() was called
              instead of a from-scratch PIL encode.
        Test: result.path.read_bytes() == b"FAKE-PNG-BYTES".
        """
        source = _make_png(tmp_path / "source.png", (16, 16))
        stub_result = _FakeGeneratedImage(size=(32, 32))
        _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())

        result = apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=_make_config(tmp_path),
            text_guard=False,
        )

        assert result.path.read_bytes() == b"FAKE-PNG-BYTES"


# ---------------------------------------------------------------------------
# 5. Default output-resolution cap (_predicted_output_long_edge / _capped_source_dims
#    / apply_seedvr2_upscale's pre-dispatch downscale)
# ---------------------------------------------------------------------------


def _make_config_with_max_long_edge(tmp_path: Path, *, max_long_edge: int) -> AppConfig:
    """AppConfig whose settings.json pins ai_enhance_max_long_edge explicitly.

    Why: Mirrors tests/test_develop_pipeline.py's
         _make_config_with_debug_logs pattern — pre-seeding settings.json
         directly is simpler than round-tripping through SettingsStore.update
         for a value this suite only ever needs to READ.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"ai_enhance_max_long_edge": max_long_edge}))
    return AppConfig(
        _env_file=None,
        render_lock_enabled=False,
        develop_scratch_dir=tmp_path / "scratch",
        settings_path=settings_path,
    )


class TestPredictedOutputLongEdge:
    """_predicted_output_long_edge mirrors SeedVR2Util.preprocess_image's own
    short-edge-target sizing math closely enough to predict its output."""

    def test_scale_factor_like_resolution(self) -> None:
        """A "2x"-like resolution (an object with .value) doubles both dims."""
        resolution = SimpleNamespace(value=2.0)
        assert _predicted_output_long_edge(1000, 1000, resolution) == 2000.0
        assert _predicted_output_long_edge(1000, 2000, resolution) == 4000.0

    def test_bare_int_resolution_depends_only_on_aspect_ratio(self) -> None:
        """A bare-int (absolute short-edge) target predicts the same output
        long edge regardless of the source's absolute pixel count — only its
        aspect ratio matters, exactly like the real model."""
        assert _predicted_output_long_edge(1000, 2000, 500) == 1000.0
        assert _predicted_output_long_edge(2000, 4000, 500) == 1000.0

    def test_degenerate_dims_return_zero(self) -> None:
        assert _predicted_output_long_edge(0, 100, 2) == 0.0
        assert _predicted_output_long_edge(100, 0, 2) == 0.0


class TestCappedDispatchPlan:
    """_capped_dispatch_plan meets max_long_edge by LOWERING THE RESOLUTION,
    downscaling the source only when the source itself exceeds the cap (#119).

    SeedVR2's cost is set by its OUTPUT size alone (mflux's preprocess_image
    resizes the input to the output dims before diffusion), so shrinking the
    source bought nothing and cost real detail.
    """

    def test_uncapped_setting_is_a_no_op(self) -> None:
        """CONTROL — max_long_edge=0 leaves both source and resolution alone."""
        resolution = SimpleNamespace(value=2.0)
        assert _capped_dispatch_plan(6000, 4000, resolution, 0) == (None, resolution)

    def test_small_source_under_cap_is_a_no_op(self) -> None:
        """CONTROL — a predicted output already within budget changes nothing."""
        resolution = SimpleNamespace(value=2.0)
        assert _capped_dispatch_plan(1000, 1000, resolution, 4096) == (None, resolution)

    def test_bare_int_resolution_already_under_cap_is_a_no_op(self) -> None:
        """CONTROL — the "fast" quality preset's own "1024" short-edge cap
        already bounds the output independent of source size, so it composes
        as a no-op against the larger default max_long_edge."""
        assert _capped_dispatch_plan(9000, 6000, 1024, 4096) == (None, 1024)

    def test_source_under_the_cap_is_never_downscaled(self) -> None:
        """A 3000x2000 source at "2x" under a 4096 cap keeps every source
        pixel — only the scale factor drops (to ~1.365x, expressed as a 2730px
        short-edge target). The old plan Lanczos-downscaled it to 2048x1365
        first and then diffusion-upscaled back past its own size.
        """
        capped, resolution = _capped_dispatch_plan(3000, 2000, SimpleNamespace(value=2.0), 4096)

        assert capped is None
        assert _predicted_output_long_edge(3000, 2000, resolution) <= 4096
        # The model must still see the full 3000px source, not a 2048px copy.
        assert isinstance(resolution, int)
        assert resolution == 2730

    def test_oversized_source_is_downscaled_only_to_the_capped_output(self) -> None:
        """A 6000x4000 source under a 4096 cap is downscaled to a 4096px long
        edge — NOT to the 2048px the old plan produced by dividing by the
        requested 2x on top of the cap."""
        capped, resolution = _capped_dispatch_plan(6000, 4000, SimpleNamespace(value=2.0), 4096)

        assert capped is not None
        assert max(capped) == 4096
        assert _predicted_output_long_edge(capped[0], capped[1], resolution) <= 4096

    def test_bare_int_resolution_over_the_cap_is_actually_bounded(self) -> None:
        """An absolute short-edge target ignores the source's size, so the old
        source-shrinking plan left the output completely unbounded while still
        destroying source detail. The output must now honour the cap."""
        capped, resolution = _capped_dispatch_plan(3000, 2000, 4000, 4096)

        effective = (3000, 2000) if capped is None else capped
        assert _predicted_output_long_edge(effective[0], effective[1], resolution) <= 4096


class TestApplySeedvr2UpscaleResolutionCap:
    """apply_seedvr2_upscale downscales a large source (Lanczos) before
    dispatch so SeedVR2's predicted output stays within
    Settings.ai_enhance_max_long_edge — the mechanism that keeps a large
    photo from producing an unbounded, multi-minute/multi-GB render."""

    def test_large_source_is_downscaled_before_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (6000, 4000))
        stub_result = _FakeGeneratedImage(size=(4096, 2731))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        call_kwargs = mock_instance.generate_image.call_args.kwargs
        dispatched_path = Path(call_kwargs["image_path"])
        assert dispatched_path != source
        assert dispatched_path.exists()
        with Image.open(dispatched_path) as dispatched:
            dispatched_w, dispatched_h = dispatched.size
        assert (
            _predicted_output_long_edge(dispatched_w, dispatched_h, call_kwargs["resolution"])
            <= 4096
        )
        assert dispatched_w < 6000
        assert dispatched_h < 4000

    def test_oversized_source_keeps_every_pixel_the_cap_allows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#119: a 6000x4000 source under a 4096 cap is fed to the model at a
        4096px long edge. The old plan divided by the requested 2x on top of
        the cap and fed it 2048px — a third of the source's linear resolution,
        for an output the model then had to invent."""
        source = _make_png(tmp_path / "source.png", (6000, 4000))
        stub_result = _FakeGeneratedImage(size=(4096, 2731))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        dispatched_path = Path(mock_instance.generate_image.call_args.kwargs["image_path"])
        with Image.open(dispatched_path) as dispatched:
            assert max(dispatched.size) == 4096

    def test_source_within_the_cap_is_dispatched_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#119: a 3000x2000 source at "2x" predicts a 6000px output, over the
        4096 cap — but the SOURCE is within the cap, so it is dispatched
        verbatim and only the target resolution drops. The old plan
        Lanczos-downscaled it to 2048x1365 first."""
        source = _make_png(tmp_path / "source.png", (3000, 2000))
        stub_result = _FakeGeneratedImage(size=(4094, 2730))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        call_kwargs = mock_instance.generate_image.call_args.kwargs
        assert call_kwargs["image_path"] == str(source)
        assert _predicted_output_long_edge(3000, 2000, call_kwargs["resolution"]) <= 4096

    def test_bare_int_resolution_over_cap_is_bounded_at_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#119: an absolute short-edge target is independent of source size,
        so shrinking the source never bounded it — the cap was a no-op that
        still cost detail. The dispatched (source, resolution) pair must now
        predict an output within the cap."""
        source = _make_png(tmp_path / "source.png", (3000, 2000))
        stub_result = _FakeGeneratedImage(size=(4094, 2730))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="4000", softness=0.0, config=config, text_guard=False
        )

        call_kwargs = mock_instance.generate_image.call_args.kwargs
        with Image.open(Path(call_kwargs["image_path"])) as dispatched:
            width, height = dispatched.size
        assert _predicted_output_long_edge(width, height, call_kwargs["resolution"]) <= 4096

    def test_small_source_under_cap_is_not_downscaled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (100, 80))
        stub_result = _FakeGeneratedImage(size=(200, 160))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        call_kwargs = mock_instance.generate_image.call_args.kwargs
        assert call_kwargs["image_path"] == str(source)

    def test_max_long_edge_zero_is_uncapped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (6000, 4000))
        stub_result = _FakeGeneratedImage(size=(12000, 8000))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=0)

        apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        call_kwargs = mock_instance.generate_image.call_args.kwargs
        assert call_kwargs["image_path"] == str(source)

    def test_fast_quality_1024_cap_still_wins_when_smaller(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bare pixel-int resolution (mirroring QUALITY_PRESETS["fast"]'s
        own "1024" cap) already bounds the output independent of source size
        — it composes as a no-op against the larger default max_long_edge,
        the source is left untouched."""
        source = _make_png(tmp_path / "source.png", (6000, 4000))
        stub_result = _FakeGeneratedImage(size=(1536, 1024))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="1024", softness=0.0, config=config, text_guard=False
        )

        call_kwargs = mock_instance.generate_image.call_args.kwargs
        assert call_kwargs["image_path"] == str(source)


class TestApplySeedvr2UpscaleCapEvent:
    """apply_seedvr2_upscale's on_cap_event hook — surfaces the resolution-cap
    trigger to a caller (xgen.develop.pipeline's _DevelopDebugLog.note) since
    the stdlib logger.debug line is silent by default."""

    def test_on_cap_event_called_when_cap_triggers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (6000, 4000))
        stub_result = _FakeGeneratedImage(size=(4096, 2731))
        _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)
        events: list[str] = []

        apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=config,
            text_guard=False,
            on_cap_event=events.append,
        )

        assert len(events) == 1
        assert "ai_enhance_cap:" in events[0]
        assert "6000x4000" in events[0]
        assert "max_long_edge=4096" in events[0]
        assert "predicted_output=" in events[0]

    def test_on_cap_event_not_called_when_cap_does_not_trigger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png", (100, 80))
        stub_result = _FakeGeneratedImage(size=(200, 160))
        _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)
        events: list[str] = []

        apply_seedvr2_upscale(
            source,
            resolution="2x",
            softness=0.0,
            config=config,
            text_guard=False,
            on_cap_event=events.append,
        )

        assert events == []

    def test_on_cap_event_default_none_does_not_raise(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Callers that don't pass on_cap_event (the default) still get the
        capped-source behaviour unchanged — the hook is purely additive."""
        source = _make_png(tmp_path / "source.png", (6000, 4000))
        stub_result = _FakeGeneratedImage(size=(4096, 2731))
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=stub_result)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        dispatched_path = Path(mock_instance.generate_image.call_args.kwargs["image_path"])
        assert dispatched_path != source


# ---------------------------------------------------------------------------
# 5b. Detail survival at realistic resolution, with a PERFECT model
# ---------------------------------------------------------------------------


def _grainy_photo(path: Path, width: int, height: int, seed: int = 11) -> Path:
    """Write a realistic-resolution PNG: a smooth gradient carrying film-like
    luma grain (sigma ~ 2.2/255) — the "flat sky" the maintainer reported as
    smoothed. Deliberately multi-megapixel: a small fixture cannot see a loss
    that only a resampling ratio produces.
    """
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0.35, 0.72, height, dtype=np.float32)[:, None]
    plane = np.repeat(ramp, width, axis=1)
    plane = plane + rng.normal(0.0, 2.2 / 255.0, (height, width)).astype(np.float32)
    rgb = np.clip(np.stack([plane, plane * 0.98, plane * 1.03], axis=2), 0.0, 1.0)
    Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB").save(path)
    return path


def _grain_energy(rgb: np.ndarray, radius: int = 2) -> float:
    """Std of the luma high-pass residual — the grain/fine-detail energy."""
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    return float(np.std(luma - _box_blur(luma, radius)))


def _read_rgb(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Decode a PNG to float32 [0, 1] RGB, optionally Lanczos-resampled to `size`."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if size is not None and rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        return (np.asarray(rgb, dtype=np.float32) / 255.0).astype(np.float32)


class _PerfectSeedVR2:
    """A LOSSLESS SeedVR2: reproduces mflux SeedVR2Util.preprocess_image's own
    resampling and returns it verbatim.

    Why: mflux resizes the input to the output dimensions BEFORE diffusion, so
         a perfect model returns exactly its preprocessed input. Driving the
         bridge with that makes every remaining loss attributable to the
         bridge's own resampling plan rather than to the weights — measurable
         offline, with no model download (see this module's docstring: no test
         here ever loads real weights).
    """

    def __init__(self) -> None:
        self.callbacks = SimpleNamespace(register=lambda cb: None)

    def generate_image(
        self, *, seed: int, image_path: str, resolution: Any, softness: float
    ) -> _RealPilResult:
        with Image.open(image_path) as src:
            img = src.convert("RGB")
            width, height = img.size
            target = (
                resolution
                if isinstance(resolution, int)
                else int(resolution.value * min(width, height))
            )
            scale = target / min(width, height)
            true_w = (int(width * scale) // 2) * 2
            true_h = (int(height * scale) // 2) * 2
            factor = 1.0 + max(0.0, min(1.0, softness)) * 7.0
            if factor > 1.0:
                img = img.resize(
                    (max(2, int(true_w / factor)), max(2, int(true_h / factor))),
                    Image.Resampling.BICUBIC,
                )
            return _RealPilResult(img.resize((true_w, true_h), Image.Resampling.BICUBIC))


class _RealPilResult:
    """mflux GeneratedImage stand-in carrying a REAL PIL image (so text_guard's
    array conversion and result.save() both work)."""

    def __init__(self, image: Image.Image) -> None:
        self.image = image

    def save(self, path: str) -> None:
        self.image.save(path)


class TestDetailSurvivesTheResolutionCap:
    """#119: with a perfect model, the bridge's own resampling must not throw
    away most of a realistic source's grain and fine detail.

    The pre-#119 plan Lanczos-downscaled a 3000x2000 source to 2048x1365
    before dispatch (dividing by the requested 2x on top of the 4096 cap) and
    then upscaled back past it — measured at 50% grain retention, which is the
    "aggressive noise reduction in the sky" the maintainer reported.
    """

    def test_grain_survives_the_cap_at_realistic_resolution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _grainy_photo(tmp_path / "source.png", 3000, 2000)
        mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=None)
        perfect = _PerfectSeedVR2()
        mock_instance.generate_image.side_effect = perfect.generate_image
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        result = apply_seedvr2_upscale(
            source, resolution="2x", softness=0.0, config=config, text_guard=False
        )

        source_rgb = _read_rgb(source)
        # Compare at the source's own scale: how much grain would a viewer
        # still see at the same displayed size?
        out_rgb = _read_rgb(result.path, size=(3000, 2000))
        retention = _grain_energy(out_rgb) / _grain_energy(source_rgb)
        assert retention >= 0.70, f"grain retention {retention:.1%} of source (pre-#119: 50.1%)"

    def test_source_blend_restores_flat_region_grain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#119: source_blend measurably restores grain an enhance pass removed.

        Driven by a DENOISING stub — a model that box-blurs away the grain,
        which is what the real SeedVR2 does (measured: 12.6% of the source's
        flat-sky grain survives it). source_blend must claw a documented
        fraction of that back.
        """
        source = _grainy_photo(tmp_path / "source.png", 3000, 2000)
        source_rgb = _read_rgb(source)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        def _denoising_model(
            *, seed: int, image_path: str, resolution: Any, softness: float
        ) -> _RealPilResult:
            perfect = _PerfectSeedVR2().generate_image(
                seed=seed, image_path=image_path, resolution=resolution, softness=softness
            )
            rgb = (np.asarray(perfect.image, dtype=np.float32) / 255.0).astype(np.float32)
            smoothed = np.stack([_box_blur(rgb[..., c], 2) for c in range(3)], axis=2)
            return _RealPilResult(
                Image.fromarray((np.clip(smoothed, 0, 1) * 255).astype(np.uint8), mode="RGB")
            )

        retentions: dict[float, float] = {}
        for blend in (0.0, 0.35):
            mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=None)
            mock_instance.generate_image.side_effect = _denoising_model
            result = apply_seedvr2_upscale(
                source,
                resolution="2x",
                softness=0.0,
                config=config,
                text_guard=False,
                source_blend=blend,
            )
            out_rgb = _read_rgb(result.path, size=(3000, 2000))
            retentions[blend] = _grain_energy(out_rgb) / _grain_energy(source_rgb)

        assert retentions[0.35] > 2.0 * retentions[0.0], (
            f"source_blend=0.35 retained {retentions[0.35]:.1%} vs "
            f"{retentions[0.0]:.1%} at 0.0 (no blend)"
        )

    def test_default_softness_does_not_pre_downsample_the_input(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DevelopSpec.softness is mflux's INPUT PRE-DOWNSAMPLE (1x-8x), not an
        output-softening knob: at the old 0.18 default the model saw a 2.26x
        bicubic round-trip of the photo. Pinned here at the bridge level —
        softness=0.18 must measurably destroy grain that softness=0.0 keeps,
        which is why the default moved to 0.0."""
        source = _grainy_photo(tmp_path / "source.png", 3000, 2000)
        source_rgb = _read_rgb(source)
        monkeypatch.setattr(upscale, "render_lock", lambda config: _NullContext())
        config = _make_config_with_max_long_edge(tmp_path, max_long_edge=4096)

        retentions: dict[float, float] = {}
        for softness in (0.0, 0.18):
            mock_instance = _patch_mflux_seedvr2(monkeypatch, generate_image_return=None)
            mock_instance.generate_image.side_effect = _PerfectSeedVR2().generate_image
            result = apply_seedvr2_upscale(
                source, resolution="2x", softness=softness, config=config, text_guard=False
            )
            out_rgb = _read_rgb(result.path, size=(3000, 2000))
            retentions[softness] = _grain_energy(out_rgb) / _grain_energy(source_rgb)

        assert retentions[0.18] < 0.6 * retentions[0.0], (
            f"softness=0.18 retained {retentions[0.18]:.1%} vs "
            f"{retentions[0.0]:.1%} at softness=0.0"
        )


class TestBlendSourceDetail:
    """blend_source_detail — the uniform pull back toward the plain upscale."""

    @staticmethod
    def _pair() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(3)
        enhanced = rng.random((16, 24, 3)).astype(np.float32)
        plain = rng.random((16, 24, 3)).astype(np.float32)
        return enhanced, plain

    def test_amount_zero_is_an_exact_no_op(self) -> None:
        """CONTROL — amount=0.0 returns the enhanced array untouched."""
        enhanced, plain = self._pair()
        assert np.array_equal(upscale.blend_source_detail(enhanced, plain, amount=0.0), enhanced)

    def test_amount_one_returns_the_plain_layer(self) -> None:
        enhanced, plain = self._pair()
        result = upscale.blend_source_detail(enhanced, plain, amount=1.0)
        assert np.allclose(result, plain, atol=1e-6)

    def test_amount_half_is_the_midpoint(self) -> None:
        enhanced, plain = self._pair()
        result = upscale.blend_source_detail(enhanced, plain, amount=0.5)
        assert np.allclose(result, 0.5 * enhanced + 0.5 * plain, atol=1e-6)

    def test_shape_mismatch_raises(self) -> None:
        enhanced, _ = self._pair()
        with pytest.raises(ValueError):
            upscale.blend_source_detail(enhanced, np.zeros((8, 8, 3), dtype=np.float32), amount=0.5)

    def test_plain_upscale_adds_no_sharpening(self) -> None:
        """_plain_upscale must NOT sharpen — that is the whole reason it exists
        separately from _build_faithful_layer, whose UnsharpMask measures 11.8x
        the source's own edge overshoot and so cannot serve as a blend target."""
        # A mid-contrast step, so neither layer's ringing clips at 0.0/1.0.
        step = np.full((64, 64, 3), 0.3, dtype=np.float32)
        step[:, 32:, :] = 0.7

        plain = upscale._plain_upscale(step, 128, 128)
        faithful = upscale._build_faithful_layer(step, 128, 128)

        # Overshoot on the bright side of the edge, above the plateau value.
        plain_overshoot = float(plain[:, 64:96].max()) - 0.7
        faithful_overshoot = float(faithful[:, 64:96].max()) - 0.7
        assert faithful_overshoot > 2.0 * plain_overshoot, (
            f"plain overshoot {plain_overshoot:.4f} vs faithful {faithful_overshoot:.4f}"
        )


# ---------------------------------------------------------------------------
# 6. _box_blur / _box_blur_1d — float32 cumsum (perf fix)
# ---------------------------------------------------------------------------


def _reference_box_blur_1d_float64(a: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Pre-fix float64 reference implementation of _box_blur_1d, for
    numerical-equivalence comparison against the float32 version now in
    upscale.py. Deliberately duplicated (not imported) — this IS the old
    behaviour being pinned as a regression baseline.
    """
    window = 2 * radius + 1
    pad_width: list[tuple[int, int]] = [(0, 0)] * a.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(a, pad_width, mode="edge")

    csum = np.cumsum(padded, axis=axis, dtype=np.float64)
    zero_shape = list(csum.shape)
    zero_shape[axis] = 1
    csum = np.concatenate([np.zeros(zero_shape, dtype=np.float64), csum], axis=axis)

    n = a.shape[axis]
    hi: list[slice] = [slice(None)] * a.ndim
    hi[axis] = slice(window, window + n)
    lo: list[slice] = [slice(None)] * a.ndim
    lo[axis] = slice(0, n)

    return (csum[tuple(hi)] - csum[tuple(lo)]) / window


class TestBoxBlurFloat32:
    """_box_blur/_box_blur_1d use a float32 cumsum buffer (not float64) —
    halves memory and speeds every text-guard blur pass — while staying
    numerically equivalent for image-range data."""

    def test_box_blur_1d_float32_matches_float64_reference(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.uniform(0.0, 1.0, size=(200, 300)).astype(np.float32)

        actual = _box_blur_1d(a, radius=5, axis=0)
        expected = _reference_box_blur_1d_float64(a, radius=5, axis=0)

        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_box_blur_2d_float32_matches_float64_reference_on_255_range_data(self) -> None:
        """0..255-range data (not just 0..1) is also well within float32
        precision for a single-image box blur."""
        rng = np.random.default_rng(7)
        a = rng.uniform(0.0, 255.0, size=(150, 220)).astype(np.float32)

        actual = _box_blur(a, radius=6)
        expected = _reference_box_blur_1d_float64(
            _reference_box_blur_1d_float64(a, radius=6, axis=0), radius=6, axis=1
        )

        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)

    def test_zero_radius_is_unchanged_copy(self) -> None:
        a = np.ones((10, 10), dtype=np.float32) * 0.5
        blurred = _box_blur(a, radius=0)
        assert np.array_equal(blurred, a)
        assert blurred is not a


# ---------------------------------------------------------------------------
# 7. Real end-to-end SeedVR2 (integration, skipped by default — needs weights)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_apply_seedvr2_upscale_real(tmp_path: Path) -> None:
    """Real apply_seedvr2_upscale() against the actual SeedVR2-3B weights.

    Why: The rest of this module mocks the mflux import entirely; this test
         exercises the real dispatch (downloading numz/SeedVR2_comfyUI on
         first use if not already cached) to confirm the wrapper's kwargs
         actually match SeedVR2.generate_image's real signature. Marked
         @pytest.mark.integration so it is collected-but-deselected under
         the default `make check` (addopts = "-m 'not integration'").
    What: Writes a small synthetic PNG source, calls apply_seedvr2_upscale
          with resolution="2x", and asserts a real output file whose
          dimensions are larger than the source (a genuine upscale).
    Test: pytest -m integration tests/test_develop_upscale.py \
              -k test_apply_seedvr2_upscale_real
          (requires SeedVR2 weights) -> result.width > 32.
    """
    source = _make_png(tmp_path / "source.png", (32, 32))
    config = _make_config(tmp_path)

    result = apply_seedvr2_upscale(source, resolution="2x", softness=0.0, config=config)

    assert result.path.exists()
    assert result.width > 32
    assert result.height > 32
