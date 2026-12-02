"""Unit tests for xgen.develop.pipeline — the RAW-develop orchestrator.

All tests are OFFLINE and operate on small synthetic PNGs (bypassing rawpy
entirely) — no RAW files, no rawpy, no mflux, no network. Generative removal
is exercised via a monkeypatched `apply_removal` stub, never the real
Fill/Kontext dispatch.

Coverage:
  1. End-to-end deterministic pipeline (crop + dehaze + sharpen, no removal):
     output file + JSON sidecar written, ops_applied ordered correctly.
  2. Per-format encoding: png, jpeg, tiff16 (tiff16 verified via a raw
     struct-based reader, since Pillow itself cannot represent 16-bit RGB).
  3. Validation guards: tiff16 + removal raises; crop + crop_aspect exclusivity
     raises; remove_mask + remove_instruction exclusivity raises.
  4. Removal-in-pipeline: a monkeypatched apply_removal is invoked between
     dehaze and sharpen, and its output feeds the final encode.
  5. Stage-aware progress_cb: run_develop emits an ordered sequence of
     DevelopProgress stage markers (load/white_balance/dehaze/enhance_load/
     enhance/sharpen/encode), with "enhance_load" ("Loading model") always
     preceding the first "enhance" diffusion-step marker.
  6. Anatomy guard opt-out: every generative dispatch (apply_removal,
     apply_img2img_enhance, apply_seedvr2_upscale) always receives a config
     with anatomy_guard=False, regardless of the caller's config.anatomy_guard,
     and the caller's config object is never mutated.
  7. ai_enhance mode routing: "faithful" (default) dispatches
     apply_seedvr2_upscale and does NOT resize its output back to the
     pre-step size (SeedVR2 is deliberately resolution-changing); "creative"
     dispatches apply_img2img_enhance and DOES resize back, like removal.
  8. aperture (synthetic depth-of-field): a monkeypatched compute_depth_map
     is dispatched only when spec.aperture > 0.0, receives the
     anatomy-guard-disabled gen_config, runs strictly AFTER sharpen and
     strictly BEFORE encode (both in ops_applied and in the progress_cb
     stage sequence), and its pre-aperture scratch PNG is cleaned up.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from xgen.config import AppConfig
from xgen.develop import pipeline
from xgen.develop import removal as removal_module
from xgen.develop.pipeline import DevelopSpec, run_develop
from xgen.models import GenerationRequest, ImageResult
from xgen.settings_store import (
    DEFAULT_AI_ENHANCE_MAX_LONG_EDGE,
    Settings,
    SettingsStore,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png(path: Path, size: tuple[int, int] = (32, 32), fill: int = 100) -> Path:
    """Write a small synthetic RGB PNG (uniform fill colour) to path."""
    width, height = size
    arr = np.full((height, width, 3), fill, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _read_raw_tiff16_pixels(path: Path, height: int, width: int) -> np.ndarray:
    """Read back the raw 16-bit RGB pixel data written by _write_tiff16_rgb.

    Why: Pillow cannot represent true 16-bit-per-channel RGB (it downconverts
         to 8-bit on open), so verifying exact 16-bit round-trip requires
         reading the file's own fixed layout directly.
    What: Reads the 8-byte header, then the next height*width*3*2 bytes
          (matching _write_tiff16_rgb's layout: pixel data starts at offset 8),
          and reshapes to (height, width, 3) uint16.
    """
    data = path.read_bytes()
    assert data[:2] == b"II"
    pixel_bytes = data[8 : 8 + height * width * 3 * 2]
    return np.frombuffer(pixel_bytes, dtype="<u2").reshape(height, width, 3)


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        _env_file=None,
        develop_scratch_dir=tmp_path / "scratch",
        # Isolated from the real ~/.xgen/render.lock: run_develop's single
        # outer render_lock (see the "One render_lock acquire per run"
        # section below) now acquires the REAL lock for every spec with a
        # generative stage, even when the generative bridge itself is
        # monkeypatched out — this must never depend on / contend with a
        # real machine-global render running concurrently with the test suite.
        render_lock_path=tmp_path / "render.lock",
    )


def _fake_image_result(path: Path) -> ImageResult:
    return ImageResult(
        path=path,
        prompt="stub",
        seed=0,
        model="dev-kontext",
        steps=1,
        guidance=1.0,
        width=32,
        height=32,
    )


# ---------------------------------------------------------------------------
# 1. End-to-end deterministic pipeline
# ---------------------------------------------------------------------------


class TestRunDevelopDeterministic:
    """run_develop applies deterministic ops in order and writes output + sidecar."""

    def test_crop_dehaze_sharpen_ops_applied_in_order(self, tmp_path: Path) -> None:
        """crop, dehaze, and sharpen run in pipeline order; white_balance is skipped.

        Why: ops_applied is the caller-facing record of what actually ran —
             it must reflect both the fixed pipeline order and skip no-op steps.
        What: Builds a DevelopSpec with crop, dehaze, and sharpen set (default
              white balance knobs, which should be skipped as a no-op); asserts
              ops_applied == ["crop", "dehaze", "sharpen"].
        Test: assert result.ops_applied == ["crop", "dehaze", "sharpen"].
        """
        source = _make_png(tmp_path / "source.png", size=(40, 40), fill=120)
        spec = DevelopSpec(
            source=source,
            crop=(0, 0, 32, 32),
            dehaze=0.5,
            sharpen=0.5,
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["crop", "dehaze", "sharpen"]
        assert result.path.exists()
        assert result.source == source

    def test_output_file_and_sidecar_written(self, tmp_path: Path) -> None:
        """run_develop writes the output image and a matching JSON sidecar.

        Why: Downstream tooling (and the future CLI) relies on the sidecar to
             recover exactly which ops/params produced a given output file.
        What: Runs a minimal (no-op) pipeline; asserts both files exist and the
              sidecar JSON contains the expected top-level keys.
        Test: assert sidecar["source"] == str(source); "ops_applied" in sidecar.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        sidecar_path = result.path.with_suffix(".json")
        assert result.path.exists()
        assert sidecar_path.exists()

        sidecar = json.loads(sidecar_path.read_text())
        assert sidecar["source"] == str(source)
        assert sidecar["ops_applied"] == []
        assert sidecar["output_format"] == "png"
        assert sidecar["removal"] is None

    def test_wb_auto_is_tracked_when_set(self, tmp_path: Path) -> None:
        """wb_auto=True triggers the white_balance op even with temp/tint at 0.

        Why: wb_auto is a meaningful non-default even though wb_temp/wb_tint
             remain 0.0 — the skip condition must OR all three knobs.
        What: Sets wb_auto=True only; asserts "white_balance" appears in
              ops_applied.
        Test: assert "white_balance" in result.ops_applied.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, wb_auto=True, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["white_balance"]


# ---------------------------------------------------------------------------
# 1c. _write_sidecar helper (extracted plumbing)
# ---------------------------------------------------------------------------


class TestWriteSidecar:
    """_write_sidecar builds and writes the identical dict run_develop used to inline."""

    def test_returns_and_writes_identical_dict(self, tmp_path: Path) -> None:
        """_write_sidecar's returned dict matches the file it wrote, keys and all.

        Why: run_develop delegates its final JSON-sidecar write to this
             helper — asserting the returned dict's shape/values match both
             each other AND what the end-to-end test already checks (see
             test_output_file_and_sidecar_written) is the safety net for
             that extraction: same dict, same file content, byte for byte.
        What: Calls _write_sidecar with a minimal spec, one populated
              removal ImageResult, and ai_enhance=None; asserts the returned
              dict's keys/values, and that the written
              out_path.with_suffix(".json") file round-trips to the exact
              same dict.
        Test: returned["source"] == str(source); returned["removal"] is the
             ImageResult's model_dump(mode="json"); returned["ai_enhance"] is
             None; json.loads(sidecar_path.read_text()) == returned.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, output_dir=tmp_path / "out")
        removal_stub = _make_png(tmp_path / "removed.png")
        removal_result = _fake_image_result(removal_stub)
        out_path = tmp_path / "out" / "result.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"")

        returned = pipeline._write_sidecar(
            out_path, spec, ["crop", "removal"], removal_result, None
        )

        assert returned["source"] == str(source)
        assert returned["ops_applied"] == ["crop", "removal"]
        assert returned["output_format"] == "png"
        assert returned["removal"] == removal_result.model_dump(mode="json")
        assert returned["ai_enhance"] is None

        sidecar_path = out_path.with_suffix(".json")
        assert sidecar_path.exists()
        assert json.loads(sidecar_path.read_text()) == returned


# ---------------------------------------------------------------------------
# 1b. Lens-upgrade ops (defringe, clarity, tone, vibrance, acutance)
# ---------------------------------------------------------------------------


class TestRunDevelopLensOps:
    """The five lens-upgrade ops run in fixed order and change the image."""

    @staticmethod
    def _make_varied_png(path: Path, size: tuple[int, int] = (48, 48)) -> Path:
        """Write a small synthetic RGB PNG with real colour/tone variation.

        Why: A uniform-fill PNG (see _make_png) is a no-op fixed point for
             several lens ops (local_contrast's detail is zero on a constant
             plane; vibrance's boost is zero everywhere alike) — these tests
             need genuine spatial and hue variation to observe an effect.
        What: A seeded random RGB array (reproducible across test runs).
        """
        width, height = size
        rng = np.random.default_rng(1)
        arr = (rng.random((height, width, 3)).astype(np.float32) * 200 + 30).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)
        return path

    def test_five_lens_fields_run_in_order_and_change_image(self, tmp_path: Path) -> None:
        """All five lens fields apply, in fixed order, and alter the output.

        Why: DevelopSpec.defringe/clarity/tone/vibrance/acutance must all be
             wired into run_develop in the documented order
             (defringe -> clarity -> tone -> vibrance -> acutance), and must
             actually change pixel values end-to-end (not just be accepted
             and ignored).
        What: Builds a DevelopSpec with all five fields set (no crop/wb/
              dehaze/sharpen/removal); runs run_develop on a varied synthetic
              source; asserts ops_applied is exactly the five names in
              pipeline order, and that the output pixels differ from the
              source pixels.
        Test: assert result.ops_applied == ["defringe", "clarity", "tone",
              "vibrance", "acutance"]. assert not np.array_equal(before, after).
        """
        source = self._make_varied_png(tmp_path / "source.png")
        spec = DevelopSpec(
            source=source,
            defringe=0.2,
            clarity=0.5,
            tone=0.4,
            vibrance=0.3,
            acutance=0.5,
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["defringe", "clarity", "tone", "vibrance", "acutance"]

        with Image.open(source) as before_img:
            before = np.asarray(before_img.convert("RGB"))
        with Image.open(result.path) as after_img:
            after = np.asarray(after_img.convert("RGB"))

        assert before.shape == after.shape
        assert not np.array_equal(before, after)

    def test_lens_fields_default_to_none_and_are_skipped(self, tmp_path: Path) -> None:
        """Existing no-lens behaviour is unchanged when all five fields are None.

        Why: The five new fields must be fully opt-in — a caller that never
             sets them must see identical ops_applied to before this feature
             existed.
        What: Runs a no-op pipeline (only source + output_dir set); asserts
              ops_applied is empty.
        Test: assert result.ops_applied == [].
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == []


# ---------------------------------------------------------------------------
# 2. Per-format encoding
# ---------------------------------------------------------------------------


class TestRunDevelopEncoding:
    """run_develop encodes to the requested container format."""

    def test_png_format(self, tmp_path: Path) -> None:
        """output_format='png' (the default) writes a re-openable 8-bit PNG."""
        source = _make_png(tmp_path / "source.png", fill=200)
        spec = DevelopSpec(source=source, output_format="png", output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert result.path.suffix == ".png"
        with Image.open(result.path) as img:
            assert img.mode == "RGB"
            arr = np.asarray(img)
        assert arr[0, 0, 0] == 200

    def test_jpeg_format(self, tmp_path: Path) -> None:
        """output_format='jpeg' writes a re-openable JPEG at the configured quality."""
        source = _make_png(tmp_path / "source.png", fill=150)
        spec = DevelopSpec(
            source=source,
            output_format="jpeg",
            jpeg_quality=80,
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.path.suffix == ".jpg"
        with Image.open(result.path) as img:
            assert img.format == "JPEG"

    def test_tiff16_format_preserves_16bit_values(self, tmp_path: Path) -> None:
        """output_format='tiff16' writes a genuine 16-bit-per-channel TIFF.

        Why: The whole point of tiff16 is to preserve more than 8 bits of
             precision — Pillow's own decoder truncates to 8-bit on open, so
             this test reads the file's raw bytes directly.
        What: Runs a no-op pipeline (source fill=128) with output_format=
              "tiff16"; reads back the raw pixel bytes and asserts they encode
              128/255 scaled into the full 16-bit range (not merely 128<<8,
              since white_balance/crop are skipped and the source round-trips
              through float32 exactly for a uniform image).
        Test: assert abs(pixel[0] - round(128/255*65535)) small.
        """
        source = _make_png(tmp_path / "source.png", size=(16, 16), fill=128)
        spec = DevelopSpec(source=source, output_format="tiff16", output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert result.path.suffix == ".tiff"
        pixels = _read_raw_tiff16_pixels(result.path, height=16, width=16)
        expected = round(128 / 255 * 65535)
        assert abs(int(pixels[0, 0, 0]) - expected) <= 1


# ---------------------------------------------------------------------------
# 3. Validation guards
# ---------------------------------------------------------------------------


class TestDevelopSpecGuards:
    """DevelopSpec rejects invalid knob combinations up front."""

    def test_tiff16_with_remove_mask_raises(self, tmp_path: Path) -> None:
        """output_format='tiff16' combined with remove_mask raises ValueError.

        Why: FLUX Fill/Kontext are 8-bit; silently downgrading tiff16 to 8-bit
             would surprise the caller — the approved policy is reject.
        What: Builds a DevelopSpec with both set; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        source = _make_png(tmp_path / "source.png")
        mask = _make_png(tmp_path / "mask.png")
        with pytest.raises(ValueError, match="tiff16"):
            DevelopSpec(source=source, output_format="tiff16", remove_mask=mask)

    def test_tiff16_with_remove_instruction_raises(self, tmp_path: Path) -> None:
        """output_format='tiff16' combined with remove_instruction raises ValueError."""
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError, match="tiff16"):
            DevelopSpec(source=source, output_format="tiff16", remove_instruction="remove the sign")

    def test_crop_and_crop_aspect_exclusive(self, tmp_path: Path) -> None:
        """Setting both crop and crop_aspect raises ValueError.

        Why: The two crop modes are alternative ways of specifying the same
             pipeline step — allowing both would be ambiguous.
        What: Builds a DevelopSpec with both set; expects ValueError.
        Test: pytest.raises(ValueError, match="mutually exclusive").
        """
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError, match="mutually exclusive"):
            DevelopSpec(source=source, crop=(0, 0, 10, 10), crop_aspect=(1, 1))

    def test_remove_mask_and_remove_instruction_exclusive(self, tmp_path: Path) -> None:
        """Setting both remove_mask and remove_instruction raises ValueError.

        Why: Fill (mask) and Kontext (instruction) are mutually exclusive
             removal modes — mirrors apply_removal's own guard.
        What: Builds a DevelopSpec with both set; expects ValueError.
        Test: pytest.raises(ValueError, match="mutually exclusive").
        """
        source = _make_png(tmp_path / "source.png")
        mask = _make_png(tmp_path / "mask.png")
        with pytest.raises(ValueError, match="mutually exclusive"):
            DevelopSpec(source=source, remove_mask=mask, remove_instruction="remove the sign")

    def test_tiff16_with_ai_enhance_raises(self, tmp_path: Path) -> None:
        """output_format='tiff16' combined with ai_enhance=True raises ValueError.

        Why: ai_enhance dispatches either SeedVR2 or an img2img re-render —
             both 8-bit generative models, same as removal — so the same
             tiff16-incompatibility policy applies regardless of mode.
        What: Builds a DevelopSpec with both set (default "faithful" mode);
              expects ValueError.
        Test: pytest.raises(ValueError, match="tiff16").
        """
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError, match="tiff16"):
            DevelopSpec(source=source, output_format="tiff16", ai_enhance=True)

    def test_ai_enhance_with_remove_instruction_is_accepted(self, tmp_path: Path) -> None:
        """ai_enhance=True combined with remove_instruction does NOT raise.

        Why: Unlike remove_mask/remove_instruction (alternative removal
             modes), ai_enhance is an independent generative pass — the
             approved behaviour is to allow both and run them as two
             sequential generative passes (removal, then ai_enhance).
        What: Builds a DevelopSpec with both set; expects no exception.
        Test: DevelopSpec(...) does not raise.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, remove_instruction="remove the sign", ai_enhance=True)
        assert spec.ai_enhance is True
        assert spec.remove_instruction == "remove the sign"

    def test_ai_enhance_mode_defaults_to_faithful(self, tmp_path: Path) -> None:
        """DevelopSpec.ai_enhance_mode defaults to "faithful" (SeedVR2).

        Why: SeedVR2 adds real resolution while genuinely preserving fine
             detail — a caller that never specifies ai_enhance_mode must get
             that (faithful) behaviour automatically, not the hallucinating
             "creative" re-render.
        What: Builds a bare DevelopSpec; asserts ai_enhance_mode == "faithful".
        Test: spec.ai_enhance_mode == "faithful".
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source)
        assert spec.ai_enhance_mode == "faithful"

    def test_upscale_resolution_accepts_scale_factor_and_pixel_count(self, tmp_path: Path) -> None:
        """ "2x", "1.5x", and "768" are all accepted upscale_resolution values."""
        source = _make_png(tmp_path / "source.png")
        assert DevelopSpec(source=source, upscale_resolution="2x").upscale_resolution == "2x"
        assert DevelopSpec(source=source, upscale_resolution="1.5x").upscale_resolution == "1.5x"
        assert DevelopSpec(source=source, upscale_resolution="768").upscale_resolution == "768"

    def test_upscale_resolution_rejects_malformed_string(self, tmp_path: Path) -> None:
        """An upscale_resolution that isn't a pixel int or "Nx" scale factor raises.

        Why: apply_seedvr2_upscale._parse_resolution only understands these
             two shapes — catching a malformed string at DevelopSpec
             construction time gives a clear error instead of a confusing
             failure deep inside the SeedVR2 dispatch.
        What: Builds a DevelopSpec with upscale_resolution="bogus"; expects
              ValueError.
        Test: pytest.raises(ValueError).
        """
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError):
            DevelopSpec(source=source, upscale_resolution="bogus")

    def test_softness_out_of_range_raises(self, tmp_path: Path) -> None:
        """softness outside [0.0, 1.0] raises ValueError."""
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError):
            DevelopSpec(source=source, softness=1.5)
        with pytest.raises(ValueError):
            DevelopSpec(source=source, softness=-0.1)

    def test_softness_defaults_to_zero(self, tmp_path: Path) -> None:
        """DevelopSpec.softness defaults to 0.0 — no input pre-downsample.

        Why: #119 — softness is mflux's INPUT pre-downsample factor, mapped
             0.0..1.0 onto a 1x..8x bicubic down/up round-trip applied BEFORE
             diffusion, not an output-softening knob. The old 0.18 default
             therefore threw away 2.26x of the source's linear resolution
             before SeedVR2 ever saw the photo, which is what smoothed flat
             sky and smeared fine detail. mflux's own default is 0.0.
        What: Builds a bare DevelopSpec; asserts softness is 0.0.
        Test: spec.softness == 0.0.
        """
        source = _make_png(tmp_path / "source.png")
        assert DevelopSpec(source=source).softness == 0.0

    def test_text_guard_defaults_to_true(self, tmp_path: Path) -> None:
        """DevelopSpec.text_guard defaults to True (the guard is ON by default).

        Why: SeedVR2 has no concept of glyphs and can mangle small text/fine
             lines even while faithfully reconstructing everything else — a
             caller that never mentions text_guard must get the guard
             automatically, not raw unguarded SeedVR2 output.
        What: Builds a bare DevelopSpec; asserts text_guard is True and
              text_guard_strength is 1.0.
        Test: spec.text_guard is True; spec.text_guard_strength == 1.0.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source)
        assert spec.text_guard is True
        assert spec.text_guard_strength == 1.0

    def test_text_guard_can_be_disabled(self, tmp_path: Path) -> None:
        """text_guard=False is accepted (opts out of the guard entirely)."""
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, text_guard=False)
        assert spec.text_guard is False

    def test_text_guard_strength_out_of_range_raises(self, tmp_path: Path) -> None:
        """text_guard_strength outside [0.0, 1.0] raises ValueError."""
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError):
            DevelopSpec(source=source, text_guard_strength=1.5)
        with pytest.raises(ValueError):
            DevelopSpec(source=source, text_guard_strength=-0.1)

    def test_text_guard_strength_bounds_accepted(self, tmp_path: Path) -> None:
        """text_guard_strength accepts the full [0.0, 1.0] inclusive range."""
        source = _make_png(tmp_path / "source.png")
        assert DevelopSpec(source=source, text_guard_strength=0.0).text_guard_strength == 0.0
        assert DevelopSpec(source=source, text_guard_strength=1.0).text_guard_strength == 1.0

    def test_aperture_defaults_to_zero(self, tmp_path: Path) -> None:
        """DevelopSpec.aperture defaults to 0.0 (off)."""
        source = _make_png(tmp_path / "source.png")
        assert DevelopSpec(source=source).aperture == 0.0

    def test_aperture_bounds_accepted(self, tmp_path: Path) -> None:
        """aperture accepts the full [0.0, 1.0] inclusive range."""
        source = _make_png(tmp_path / "source.png")
        assert DevelopSpec(source=source, aperture=0.0).aperture == 0.0
        assert DevelopSpec(source=source, aperture=0.5).aperture == 0.5
        assert DevelopSpec(source=source, aperture=1.0).aperture == 1.0

    def test_aperture_out_of_range_raises(self, tmp_path: Path) -> None:
        """aperture outside [0.0, 1.0] raises ValueError.

        Why: apply_depth_of_field's CoC math assumes aperture in [0, 1] (see
             DevelopSpec._validate_aperture's docstring) — catching an
             out-of-range value at construction time gives a clear error
             instead of a confusing result deep inside run_develop().
        Test: pytest.raises(ValueError).
        """
        source = _make_png(tmp_path / "source.png")
        with pytest.raises(ValueError):
            DevelopSpec(source=source, aperture=-0.1)
        with pytest.raises(ValueError):
            DevelopSpec(source=source, aperture=1.1)


# ---------------------------------------------------------------------------
# 4. Removal-in-pipeline
# ---------------------------------------------------------------------------


class TestRunDevelopRemovalIntegration:
    """run_develop invokes apply_removal between dehaze and sharpen."""

    def test_removal_invoked_between_dehaze_and_sharpen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A monkeypatched apply_removal runs between dehaze and sharpen.

        Why: The pipeline order is a hard contract — removal must see the
             dehazed array (via an on-disk scratch PNG) and its own output
             must feed the final sharpen + encode step, not the pre-removal
             array.
        What: Stubs apply_removal to return a distinct uniform-grey PNG (value
              210) instead of dispatching to a real generator; asserts
              ops_applied == ["dehaze", "removal", "sharpen"] and the final
              output reflects the stub's pixel value (not the original
              source's fill=50), proving the removal output fed the rest of
              the pipeline.
        Test: assert final pixel ~= 210 (uniform image, sharpen ~= no-op).
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_output = _make_png(tmp_path / "removed.png", size=(32, 32), fill=210)
        mock_apply_removal = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_removal", mock_apply_removal)

        spec = DevelopSpec(
            source=source,
            dehaze=0.3,
            sharpen=0.1,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )
        config = _make_config(tmp_path)
        result = run_develop(spec, config)

        assert result.ops_applied == ["dehaze", "removal", "sharpen"]
        assert mock_apply_removal.call_count == 1

        # apply_removal received the (dehazed) scratch raster, not the raw source.
        call_kwargs = mock_apply_removal.call_args
        assert call_kwargs.kwargs["instruction"] == "remove the watermark"
        assert call_kwargs.kwargs["mask_path"] is None

        with Image.open(result.path) as img:
            arr = np.asarray(img)
        # Uniform image: unsharp_mask at a low amount is close to a no-op, so
        # the final pixel value should track the stub's fill (210), not the
        # source's original fill (50).
        assert abs(int(arr[0, 0, 0]) - 210) <= 5

        assert result.removal is not None
        assert result.removal.path == stub_output


# ---------------------------------------------------------------------------
# 4b. Removal size round-trip + scratch cleanup
# ---------------------------------------------------------------------------


class TestRunDevelopRemovalResizeBackAndCleanup:
    """run_develop restores the exact pre-removal size and cleans up scratch files."""

    def test_removal_output_resized_back_to_pre_removal_size(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A removal result at a different size is resized back before encode.

        Why: apply_removal dispatches at a resolution rounded to a multiple of
             16, which can differ from the pre-removal working buffer's exact
             size (e.g. a 1001x777 --crop). Without resizing back, the final
             output would silently differ from what the caller asked for.
        What: Stubs apply_removal to return a 32x32 image while the source
              (and thus the pre-removal working buffer) is 40x40; asserts the
              final encoded output is exactly 40x40, not 32x32.
        Test: assert final image size == (40, 40).
        """
        source = _make_png(tmp_path / "source.png", size=(40, 40), fill=80)
        stub_output = _make_png(tmp_path / "removed.png", size=(32, 32), fill=200)
        monkeypatch.setattr(
            pipeline, "apply_removal", MagicMock(return_value=_fake_image_result(stub_output))
        )

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["removal"]
        with Image.open(result.path) as img:
            assert img.size == (40, 40)

    def test_pre_removal_scratch_file_deleted_on_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pre-removal scratch PNG does not exist after a successful run.

        Why: Intermediates must not accumulate forever in
             config.get_develop_scratch_dir() — the pre-removal raster is
             fully re-ingested via apply_removal's dispatch and is never
             needed again once run_develop returns.
        What: Runs a successful removal pipeline; globs the scratch dir for
              "*develop-pre-removal*" files and asserts none remain.
        Test: assert no matching files remain in the scratch dir.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=60)
        stub_output = _make_png(tmp_path / "removed.png", size=(32, 32), fill=180)
        monkeypatch.setattr(
            pipeline, "apply_removal", MagicMock(return_value=_fake_image_result(stub_output))
        )

        config = _make_config(tmp_path)
        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, config)

        remaining = list(config.get_develop_scratch_dir().glob("*develop-pre-removal*"))
        assert remaining == []

    def test_removal_generator_output_deleted_after_reingest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The removal generator's own output file is deleted once re-ingested.

        Why: apply_removal's ImageResult.path is an intermediate raster for
             the develop pipeline (per its own docstring), not the user's
             final requested output — it must not accumulate either.
        What: Runs a successful removal pipeline; asserts the stub's output
              path (standing in for apply_removal's generator output) no
              longer exists once run_develop returns, while the final
              result.path (a distinct file) does.
        Test: assert not stub_output.exists(); assert result.path.exists().
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=60)
        stub_output = _make_png(tmp_path / "removed.png", size=(32, 32), fill=180)
        monkeypatch.setattr(
            pipeline, "apply_removal", MagicMock(return_value=_fake_image_result(stub_output))
        )

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert not stub_output.exists()
        assert result.path.exists()

    def test_pre_removal_scratch_file_deleted_on_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pre-removal scratch PNG is deleted even when apply_removal raises.

        Why: A failing removal call must not leak the pre-removal scratch
             raster — cleanup must happen on both success and failure.
        What: Stubs apply_removal to raise RuntimeError; asserts the error
              propagates AND no "*develop-pre-removal*" file remains in the
              scratch dir afterward.
        Test: pytest.raises(RuntimeError); scratch dir glob is empty.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=60)
        monkeypatch.setattr(
            pipeline, "apply_removal", MagicMock(side_effect=RuntimeError("model failed"))
        )

        config = _make_config(tmp_path)
        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )

        with pytest.raises(RuntimeError, match="model failed"):
            run_develop(spec, config)

        remaining = list(config.get_develop_scratch_dir().glob("*develop-pre-removal*"))
        assert remaining == []

    def test_non_multiple_of_16_source_warns_and_restores_original_size(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """FIX1 regression: a non-multiple-of-16 source warns AND keeps its size.

        Why: Exercises the REAL apply_removal dimension-resolution + warning
             logic (only removal._dispatch_image is mocked, not apply_removal
             itself), proving the two halves of the fix compose: the warning
             fires for a rounding-only change (no MAX_REMOVAL_EDGE cap hit),
             and run_develop resizes the re-ingested result back to the exact
             original size.
        What: Builds a 1001x777 source (below MAX_REMOVAL_EDGE, not a
              multiple of 16); patches removal._dispatch_image to write a
              stub image at whatever (rounded) width/height the real
              apply_removal resolved (no real model runs); asserts a warning
              naming both the original and rounded size was logged AND the
              final run_develop output is exactly 1001x777.
        Test: caplog contains "1001x777" and "992x768"; final image size ==
              (1001, 777).
        """
        source = _make_png(tmp_path / "source.png", size=(1001, 777), fill=90)

        def _fake_dispatch_image(
            req: GenerationRequest,
            mode: str,
            config: AppConfig,
            progress_cb: Callable[[float], None] | None = None,
        ) -> ImageResult:
            out_path = tmp_path / "removal_dispatch_output.png"
            _make_png(out_path, size=(req.width, req.height), fill=210)
            return _fake_image_result(out_path)

        monkeypatch.setattr(removal_module, "_dispatch_image", _fake_dispatch_image)

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the sign",
            output_dir=tmp_path / "out",
        )
        with caplog.at_level(logging.WARNING, logger="xgen.develop.removal"):
            result = run_develop(spec, _make_config(tmp_path))

        assert any("1001x777" in r.message and "992x768" in r.message for r in caplog.records), [
            r.message for r in caplog.records
        ]

        with Image.open(result.path) as img:
            assert img.size == (1001, 777)


# ---------------------------------------------------------------------------
# 4c. Generative ai_enhance-in-pipeline
# ---------------------------------------------------------------------------


class TestRunDevelopAiEnhance:
    """run_develop routes spec.ai_enhance through the mode-selected bridge.

    "faithful" (default) -> apply_seedvr2_upscale (mflux's SeedVR2-3B
    diffusion upscaler) — genuinely preserves fine detail while adding real
    resolution; its output is NOT resized back to the pre-step size (unlike
    every other generative bridge in this pipeline).
    "creative" -> apply_img2img_enhance (plain t2i img2img partial
    re-render) — an honest re-interpretation that WILL alter fine detail;
    resizes back to the pre-step size like generative removal.
    """

    def test_ai_enhance_faithful_invoked_between_vibrance_and_acutance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ai_enhance (default "faithful") runs after vibrance and before
        acutance/sharpen, dispatching apply_seedvr2_upscale.

        Why: The documented pipeline order places the generative ai_enhance
             pass after the deterministic tonal/lens ops (defringe/clarity/
             tone/vibrance) and before the final acutance/sharpen, so a
             monkeypatched apply_seedvr2_upscale must be invoked exactly
             once with the spec's upscale_resolution/softness, and its
             output must feed the rest of the pipeline.
        What: Stubs apply_seedvr2_upscale to return a distinct uniform-grey
              PNG (value 220); builds a DevelopSpec with vibrance, ai_enhance
              (mode omitted -> defaults to "faithful"), upscale_resolution,
              softness, acutance, and sharpen all set; asserts ops_applied ==
              ["vibrance", "ai_enhance:seedvr2", "text_guard", "acutance",
              "sharpen"] (text_guard defaults to True) and the dispatched
              resolution/softness match the spec.
        Test: assert call_kwargs.kwargs["resolution"] == "2x";
              assert call_kwargs.kwargs["softness"] == 0.25.
        """
        source = TestRunDevelopLensOps._make_varied_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "enhanced.png", size=(48, 48), fill=220)
        mock_apply_seedvr2 = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", mock_apply_seedvr2)

        spec = DevelopSpec(
            source=source,
            vibrance=0.3,
            ai_enhance=True,
            upscale_resolution="2x",
            softness=0.25,
            acutance=0.4,
            sharpen=0.2,
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == [
            "vibrance",
            "ai_enhance:seedvr2",
            "text_guard",
            "acutance",
            "sharpen",
        ]
        assert mock_apply_seedvr2.call_count == 1

        call_kwargs = mock_apply_seedvr2.call_args
        assert call_kwargs.kwargs["resolution"] == "2x"
        assert call_kwargs.kwargs["softness"] == 0.25
        assert call_kwargs.kwargs["text_guard"] is True
        assert call_kwargs.kwargs["text_guard_strength"] == 1.0

        assert result.ai_enhance is not None
        assert result.ai_enhance.path == stub_output
        assert result.removal is None

    def test_ai_enhance_faithful_does_not_resize_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The "faithful" (SeedVR2) output keeps its own dimensions — the
        pipeline must NOT resize it back to the pre-step size.

        Why: SeedVR2 is deliberately RESOLUTION-CHANGING (that is the whole
             point of an upscale) — resizing its output back would silently
             discard the upscale, unlike every other generative bridge
             (removal, "creative") which the pipeline DOES resize back.
        What: Source is 32x32; the stubbed apply_seedvr2_upscale returns a
              64x64 image. Asserts the final encoded output is exactly
              64x64, not 32x32.
        Test: assert final image size == (64, 64).
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_output = _make_png(tmp_path / "enhanced.png", size=(64, 64), fill=200)
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            MagicMock(return_value=_fake_image_result(stub_output)),
        )

        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["ai_enhance:seedvr2", "text_guard"]
        with Image.open(result.path) as img:
            assert img.size == (64, 64)

    def test_ai_enhance_creative_mode_uses_img2img_bridge_not_seedvr2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ai_enhance_mode="creative" dispatches apply_img2img_enhance,
        never apply_seedvr2_upscale.

        Why: "creative" is the honest re-render path — a genuine img2img
             partial re-render on a plain t2i model ("dev"), with the
             creative prompt and the default image_strength.
        What: Builds a DevelopSpec with ai_enhance=True and
              ai_enhance_mode="creative"; mocks BOTH
              pipeline.apply_img2img_enhance and pipeline.apply_seedvr2_upscale;
              asserts only apply_img2img_enhance was called, with
              model="dev", prompt==_AI_ENHANCE_CREATIVE_PROMPT, and
              image_strength==_AI_ENHANCE_CREATIVE_AMOUNT; asserts
              ops_applied records "ai_enhance:creative".
        Test: assert mock_apply_img2img.call_count == 1;
              assert mock_apply_seedvr2.call_count == 0.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)
        mock_apply_img2img = MagicMock(return_value=_fake_image_result(stub_output))
        mock_apply_seedvr2 = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_img2img_enhance", mock_apply_img2img)
        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", mock_apply_seedvr2)

        spec = DevelopSpec(
            source=source,
            ai_enhance=True,
            ai_enhance_mode="creative",
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert mock_apply_img2img.call_count == 1
        assert mock_apply_seedvr2.call_count == 0

        call_kwargs = mock_apply_img2img.call_args
        assert call_kwargs.kwargs["model"] == "dev"
        assert call_kwargs.kwargs["prompt"] == pipeline._AI_ENHANCE_CREATIVE_PROMPT
        assert call_kwargs.kwargs["image_strength"] == pipeline._AI_ENHANCE_CREATIVE_AMOUNT

        assert result.ops_applied == ["ai_enhance:creative"]
        assert result.ai_enhance is not None
        assert result.removal is None

    def test_ai_enhance_creative_resizes_back_to_pre_step_size(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unlike "faithful", the "creative" output IS resized back to the
        pre-step size.

        Why: Only SeedVR2 ("faithful") is deliberately resolution-changing —
             "creative" (img2img) shares the same dimension-rounding
             behaviour as generative removal and must be resized back so the
             final output matches what the caller asked for.
        What: Source is 40x40; the stubbed apply_img2img_enhance returns a
              32x32 image. Asserts the final encoded output is exactly
              40x40, not 32x32.
        Test: assert final image size == (40, 40).
        """
        source = _make_png(tmp_path / "source.png", size=(40, 40), fill=50)
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)
        monkeypatch.setattr(
            pipeline,
            "apply_img2img_enhance",
            MagicMock(return_value=_fake_image_result(stub_output)),
        )

        spec = DevelopSpec(
            source=source,
            ai_enhance=True,
            ai_enhance_mode="creative",
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["ai_enhance:creative"]
        with Image.open(result.path) as img:
            assert img.size == (40, 40)

    def test_ai_enhance_omitted_mode_defaults_to_faithful_seedvr2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ai_enhance=True with NO ai_enhance_mode set dispatches
        apply_seedvr2_upscale (the "faithful" bridge), never apply_img2img_enhance.

        Why: SeedVR2 adds real resolution while genuinely preserving fine
             detail — a caller that never specifies ai_enhance_mode must get
             that behaviour automatically.
        What: Builds a DevelopSpec with only ai_enhance=True (mode omitted);
              mocks both bridges; asserts only apply_seedvr2_upscale was
              called, at the module default upscale_resolution/softness.
        Test: assert mock_apply_seedvr2.call_count == 1;
              assert mock_apply_img2img.call_count == 0;
              assert DevelopSpec().ai_enhance_mode == "faithful".
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)
        mock_apply_seedvr2 = MagicMock(return_value=_fake_image_result(stub_output))
        mock_apply_img2img = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", mock_apply_seedvr2)
        monkeypatch.setattr(pipeline, "apply_img2img_enhance", mock_apply_img2img)

        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")
        assert spec.ai_enhance_mode == "faithful"
        result = run_develop(spec, _make_config(tmp_path))

        assert mock_apply_seedvr2.call_count == 1
        assert mock_apply_img2img.call_count == 0

        call_kwargs = mock_apply_seedvr2.call_args
        assert call_kwargs.kwargs["resolution"] == pipeline._AI_ENHANCE_DEFAULT_UPSCALE_RESOLUTION
        assert call_kwargs.kwargs["softness"] == 0.0
        assert result.ops_applied == ["ai_enhance:seedvr2", "text_guard"]

    def test_ai_enhance_creative_amount_overrides_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """spec.ai_enhance_amount overrides the default img2img denoise strength.

        Why: Callers must be able to tune how creative the re-render is, not
             just always get the module default.
        What: Sets ai_enhance_mode="creative" and ai_enhance_amount=0.7;
              asserts the dispatched image_strength equals 0.7, not
              _AI_ENHANCE_CREATIVE_AMOUNT.
        Test: assert call_kwargs.kwargs["image_strength"] == 0.7.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)
        mock_apply_img2img = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_img2img_enhance", mock_apply_img2img)

        spec = DevelopSpec(
            source=source,
            ai_enhance=True,
            ai_enhance_mode="creative",
            ai_enhance_amount=0.7,
            output_dir=tmp_path / "out",
        )
        run_develop(spec, _make_config(tmp_path))

        call_kwargs = mock_apply_img2img.call_args
        assert call_kwargs.kwargs["image_strength"] == 0.7

    def test_ai_enhance_instruction_override_replaces_creative_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A custom ai_enhance_instruction overrides the creative PROMPT.

        Why: ai_enhance_instruction always wins over
             _AI_ENHANCE_CREATIVE_PROMPT for "creative" mode; it has no
             effect at all for "faithful" (SeedVR2 takes no prompt).
        What: Sets ai_enhance_mode="creative" AND a custom
              ai_enhance_instruction; asserts the dispatched prompt equals
              the override, not _AI_ENHANCE_CREATIVE_PROMPT.
        Test: assert call_kwargs.kwargs["prompt"] == "custom prompt text".
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)
        mock_apply_img2img = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_img2img_enhance", mock_apply_img2img)

        spec = DevelopSpec(
            source=source,
            ai_enhance=True,
            ai_enhance_mode="creative",
            ai_enhance_instruction="custom prompt text",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, _make_config(tmp_path))

        call_kwargs = mock_apply_img2img.call_args
        assert call_kwargs.kwargs["prompt"] == "custom prompt text"

    def test_ai_enhance_upscale_resolution_and_softness_forwarded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """spec.upscale_resolution/softness override the SeedVR2 defaults
        for "faithful" mode.

        Why: Callers must be able to tune the target resolution and
             over-sharpen guard, not just always get the module defaults.
        What: Sets upscale_resolution="768" and softness=0.6 (mode omitted,
              so "faithful" is used); asserts both are dispatched verbatim.
        Test: assert call_kwargs.kwargs["resolution"] == "768";
              assert call_kwargs.kwargs["softness"] == 0.6.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)
        mock_apply_seedvr2 = MagicMock(return_value=_fake_image_result(stub_output))
        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", mock_apply_seedvr2)

        spec = DevelopSpec(
            source=source,
            ai_enhance=True,
            upscale_resolution="768",
            softness=0.6,
            output_dir=tmp_path / "out",
        )
        run_develop(spec, _make_config(tmp_path))

        call_kwargs = mock_apply_seedvr2.call_args
        assert call_kwargs.kwargs["resolution"] == "768"
        assert call_kwargs.kwargs["softness"] == 0.6

    def test_ai_enhance_blend_forwarded_as_source_blend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#119: spec.ai_enhance_blend reaches apply_seedvr2_upscale's
        source_blend kwarg — both the default and a caller override.

        Why: source_blend is the only dial against SeedVR2's measured
             grain-stripping and edge over-sharpening (see
             _AI_ENHANCE_DEFAULT_BLEND). A dispatch that dropped the kwarg,
             or pinned it to a constant, would silently restore the raw
             SeedVR2 look with every other assertion still green.
        What: Dispatches twice against one mocked apply_seedvr2_upscale — a
              bare ai_enhance=True spec, then one with ai_enhance_blend=0.25.
              Asserting BOTH is what separates real threading from a
              hardcoded source_blend=_AI_ENHANCE_DEFAULT_BLEND.
        Test: first call's source_blend == _AI_ENHANCE_DEFAULT_BLEND;
              second call's source_blend == 0.25.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        # One stub file per dispatch: the generative step deletes the
        # generator's output after re-ingesting it, so the two runs cannot
        # share one.
        mock_apply_seedvr2 = MagicMock(
            side_effect=[
                _fake_image_result(_make_png(tmp_path / "enhanced1.png", size=(32, 32), fill=200)),
                _fake_image_result(_make_png(tmp_path / "enhanced2.png", size=(32, 32), fill=200)),
            ]
        )
        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", mock_apply_seedvr2)

        run_develop(
            DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out"),
            _make_config(tmp_path),
        )
        run_develop(
            DevelopSpec(
                source=source,
                ai_enhance=True,
                ai_enhance_blend=0.25,
                output_dir=tmp_path / "out",
            ),
            _make_config(tmp_path),
        )

        assert mock_apply_seedvr2.call_count == 2
        default_call, override_call = mock_apply_seedvr2.call_args_list
        assert default_call.kwargs["source_blend"] == pipeline._AI_ENHANCE_DEFAULT_BLEND
        assert override_call.kwargs["source_blend"] == 0.25

    def test_ai_enhance_default_off(self, tmp_path: Path) -> None:
        """ai_enhance defaults to False and is skipped, matching prior behaviour.

        Why: The field must be fully opt-in — a caller that never sets it
             must see identical ops_applied to before this feature existed.
        What: Runs a no-op pipeline (only source + output_dir set); asserts
              ops_applied is empty and result.ai_enhance is None.
        Test: assert result.ops_applied == []; assert result.ai_enhance is None.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == []
        assert result.ai_enhance is None

    def test_ai_enhance_combined_with_removal_runs_both_in_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ai_enhance combined with remove_instruction runs as two sequential passes.

        Why: DevelopSpec deliberately allows ai_enhance + remove_mask/
             remove_instruction together (see DevelopSpec's docstring) —
             removal keeps its earlier pipeline position, ai_enhance runs
             later (after the lens-upgrade ops), so both a "removal" and an
             "ai_enhance:seedvr2" entry must appear in ops_applied in that
             order.
        What: Stubs apply_removal to return a 32x32 grey output (190) and
              apply_seedvr2_upscale to return a distinct, LARGER (64x64)
              grey output (230); asserts ops_applied == ["removal",
              "ai_enhance:seedvr2", "text_guard"] (text_guard defaults to
              True), the final output reflects the second (ai_enhance)
              stub's pixel value AND its larger dimensions (no resize-back),
              and both DevelopResult sub-results are set.
        Test: assert result.ops_applied == ["removal", "ai_enhance:seedvr2",
              "text_guard"]; assert result.removal is not None and
              result.ai_enhance is not None; assert final image size ==
              (64, 64).
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        removal_stub = _make_png(tmp_path / "removed.png", size=(32, 32), fill=190)
        enhance_stub = _make_png(tmp_path / "enhanced.png", size=(64, 64), fill=230)
        monkeypatch.setattr(
            pipeline, "apply_removal", MagicMock(return_value=_fake_image_result(removal_stub))
        )
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            MagicMock(return_value=_fake_image_result(enhance_stub)),
        )

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            ai_enhance=True,
            output_dir=tmp_path / "out",
        )
        result = run_develop(spec, _make_config(tmp_path))

        assert result.ops_applied == ["removal", "ai_enhance:seedvr2", "text_guard"]
        assert result.removal is not None and result.removal.path == removal_stub
        assert result.ai_enhance is not None and result.ai_enhance.path == enhance_stub

        with Image.open(result.path) as img:
            assert img.size == (64, 64)
            arr = np.asarray(img)
        # The final output should reflect the LAST generative pass (ai_enhance),
        # not the intermediate removal output.
        assert abs(int(arr[0, 0, 0]) - 230) <= 5


# ---------------------------------------------------------------------------
# 4d. Anatomy guard disabled for develop generative passes
# ---------------------------------------------------------------------------


class TestRunDevelopAnatomyGuardDisabled:
    """run_develop always disables the anatomy guard for its generative
    sub-calls (removal + ai_enhance), regardless of the caller's
    config.anatomy_guard, and never mutates the caller's config object.

    Why: The anatomy guard (image.py's generate(), gated on
         self._config.anatomy_guard) is tuned for people-generation prompts;
         its moondream detector has produced false positives (e.g. flagging
         "extra/fused fingers" on a photo with no hands at all) on faithful,
         subject-agnostic develop photos, triggering spurious re-roll passes
         that degrade an otherwise-faithful edit. run_develop must build a
         guard-disabled config copy (config.model_copy(update={"anatomy_guard":
         False})) and pass it — not the caller's config — to apply_removal,
         apply_img2img_enhance, AND apply_seedvr2_upscale.
    """

    def test_removal_dispatch_receives_guard_disabled_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_removal's config kwarg has anatomy_guard=False even though
        the caller's config has anatomy_guard=True (the AppConfig default).

        What: Captures the `config` kwarg passed to a monkeypatched
              apply_removal via a remove_instruction-only spec; asserts the
              captured config has anatomy_guard=False while the caller's
              original config object is left unchanged (still True).
        Test: assert captured.anatomy_guard is False;
              assert config.anatomy_guard is True (unmutated).
        """
        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "removed.png", fill=200)
        captured: list[AppConfig] = []

        def _fake_apply_removal(
            image_path: Path,
            *,
            mask_path: Path | None,
            instruction: str | None,
            fill_prompt: str | None,
            config: AppConfig,
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured.append(config)
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_removal", _fake_apply_removal)

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )
        config = _make_config(tmp_path)
        assert config.anatomy_guard is True
        run_develop(spec, config)

        assert len(captured) == 1
        assert captured[0].anatomy_guard is False
        assert config.anatomy_guard is True

    def test_ai_enhance_creative_dispatch_receives_guard_disabled_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_img2img_enhance's config kwarg has anatomy_guard=False for
        the "creative" ai_enhance_mode.

        What: Captures the `config` kwarg passed to a monkeypatched
              apply_img2img_enhance via an ai_enhance=True,
              ai_enhance_mode="creative" spec; asserts anatomy_guard is False.
        Test: assert captured.anatomy_guard is False.
        """
        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "enhanced.png", fill=200)
        captured: list[AppConfig] = []

        def _fake_apply_img2img_enhance(
            image_path: Path,
            *,
            prompt: str,
            image_strength: float,
            config: AppConfig,
            model: str = "dev",
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured.append(config)
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_img2img_enhance", _fake_apply_img2img_enhance)

        spec = DevelopSpec(
            source=source,
            ai_enhance=True,
            ai_enhance_mode="creative",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, _make_config(tmp_path))

        assert len(captured) == 1
        assert captured[0].anatomy_guard is False

    def test_ai_enhance_faithful_dispatch_receives_guard_disabled_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """apply_seedvr2_upscale's config kwarg has anatomy_guard=False for
        the default "faithful" ai_enhance_mode too.

        What: Captures the `config` kwarg passed to a monkeypatched
              apply_seedvr2_upscale via an ai_enhance=True spec (mode
              omitted -> "faithful"); asserts anatomy_guard is False.
        Test: assert captured.anatomy_guard is False.
        """
        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "enhanced.png", fill=200)
        captured: list[AppConfig] = []

        def _fake_apply_seedvr2_upscale(
            image_path: Path,
            *,
            resolution: str,
            softness: float,
            config: AppConfig,
            seed: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
            text_guard: bool = True,
            text_guard_strength: float = 1.0,
            source_blend: float = 0.0,
            on_cap_event: Callable[[str], None] | None = None,
            settings: Settings | None = None,
        ) -> ImageResult:
            captured.append(config)
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", _fake_apply_seedvr2_upscale)

        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")
        run_develop(spec, _make_config(tmp_path))

        assert len(captured) == 1
        assert captured[0].anatomy_guard is False


# ---------------------------------------------------------------------------
# 5b. Aperture (synthetic depth-of-field) in the pipeline
# ---------------------------------------------------------------------------


class TestRunDevelopAperture:
    """run_develop() dispatches aperture LAST (after sharpen), only when > 0.0."""

    @staticmethod
    def _fake_compute_depth_map(
        captured_configs: list[AppConfig] | None = None,
    ) -> Callable[[Path, AppConfig], np.ndarray]:
        def _fake(image_path: Path, config: AppConfig) -> np.ndarray:
            if captured_configs is not None:
                captured_configs.append(config)
            with Image.open(image_path) as img:
                width, height = img.size
            return np.full((height, width), 0.5, dtype=np.float32)

        return _fake

    def test_aperture_zero_never_calls_compute_depth_map(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """aperture=0.0 (the default) never dispatches Depth Pro at all.

        Why: compute_depth_map is a real model bridge (lazy mflux import,
             ~1.9 GB weight download on first use) — a caller who never asks
             for aperture must never pay any of that cost.
        Test: mock_compute_depth_map.assert_not_called(); "aperture" is
              absent from ops_applied.
        """
        source = _make_png(tmp_path / "source.png")
        mock_compute = MagicMock()
        monkeypatch.setattr(pipeline, "compute_depth_map", mock_compute)

        spec = DevelopSpec(source=source, sharpen=0.2, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        mock_compute.assert_not_called()
        assert "aperture" not in result.ops_applied

    def test_aperture_runs_after_sharpen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """aperture > 0.0 dispatches compute_depth_map + apply_depth_of_field,
        and "aperture" appears in ops_applied strictly after "sharpen".

        Why: aperture is a final creative/optical effect — see run_develop's
             Why note for the op-order rationale (it must not run before the
             detail/sharpen stack it would otherwise fight).
        Test: result.ops_applied.index("aperture") >
              result.ops_applied.index("sharpen"); the output file exists.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        monkeypatch.setattr(pipeline, "compute_depth_map", self._fake_compute_depth_map())

        spec = DevelopSpec(source=source, sharpen=0.2, aperture=0.5, output_dir=tmp_path / "out")
        result = run_develop(spec, _make_config(tmp_path))

        assert "aperture" in result.ops_applied
        assert "sharpen" in result.ops_applied
        assert result.ops_applied.index("aperture") > result.ops_applied.index("sharpen")
        assert result.path.exists()

    def test_aperture_dispatch_receives_anatomy_guard_disabled_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """compute_depth_map is called with gen_config (anatomy_guard=False),
        never the caller's own config, mirroring every other model-backed step.

        Test: captured[0].anatomy_guard is False, regardless of the caller's
              own config.anatomy_guard.
        """
        source = _make_png(tmp_path / "source.png")
        captured: list[AppConfig] = []
        monkeypatch.setattr(pipeline, "compute_depth_map", self._fake_compute_depth_map(captured))

        spec = DevelopSpec(source=source, aperture=0.5, output_dir=tmp_path / "out")
        run_develop(spec, _make_config(tmp_path))

        assert len(captured) == 1
        assert captured[0].anatomy_guard is False

    def test_aperture_scratch_file_cleaned_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pre-aperture scratch PNG is deleted once compute_depth_map returns."""
        source = _make_png(tmp_path / "source.png")
        monkeypatch.setattr(pipeline, "compute_depth_map", self._fake_compute_depth_map())

        config = _make_config(tmp_path)
        spec = DevelopSpec(source=source, aperture=0.5, output_dir=tmp_path / "out")
        run_develop(spec, config)

        leftovers = list(config.get_develop_scratch_dir().glob("*develop-pre-aperture*"))
        assert leftovers == []

    def test_aperture_stage_emitted_between_sharpen_and_encode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The "aperture" progress stage fires strictly after "sharpen" and
        strictly before "encode".
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32))
        monkeypatch.setattr(pipeline, "compute_depth_map", self._fake_compute_depth_map())

        spec = DevelopSpec(source=source, sharpen=0.2, aperture=0.5, output_dir=tmp_path / "out")
        events: list[pipeline.DevelopProgress] = []
        run_develop(spec, _make_config(tmp_path), progress_cb=events.append)

        stages = [e.stage for e in events]
        assert "aperture" in stages
        assert stages.index("sharpen") < stages.index("aperture") < stages.index("encode")
        aperture_event = events[stages.index("aperture")]
        assert aperture_event.label == "Depth of field"


# ---------------------------------------------------------------------------
# 5. Stage-aware progress_cb: ordered DevelopProgress markers
# ---------------------------------------------------------------------------


class TestRunDevelopProgressCallback:
    """run_develop emits ordered DevelopProgress stage markers to progress_cb."""

    def test_progress_cb_receives_ordered_stage_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """progress_cb sees load/white_balance/dehaze/interim/enhance_load/
        enhance/sharpen/encode, in that order, with enhance_load before the
        first enhance step.

        Why: The /improve progress ring needs a truthful, ordered sequence of
             stage markers — including a "Loading model" marker BEFORE the
             generative dispatch, so the long silent weight-load is no longer
             reported as blank, and an "interim" marker right after the
             deterministic ops so a fast preview can be shown while the AI
             stage runs. This is a hard contract on run_develop's internal
             emission order, not just its final ops_applied list.
        What: Monkeypatches pipeline.apply_seedvr2_upscale (the default
              "faithful" ai_enhance bridge) with a fake that itself calls its
              progress_cb once with (fraction=1.0, step=1, total=1) before
              returning a stub ImageResult — simulating SeedVR2's single
              diffusion step. Builds a DevelopSpec exercising wb_auto,
              dehaze, ai_enhance (mode omitted -> defaults to "faithful"),
              and sharpen; collects every DevelopProgress passed to
              progress_cb; asserts the stage-key sequence is exactly
              ["load", "white_balance", "dehaze", "interim", "enhance_load",
              "enhance", "sharpen", "encode"], that "enhance_load" precedes
              "enhance" in that list, and that the "enhance" marker's label
              is "Enhancing detail" (the "faithful"-specific label).
        Test: [e.stage for e in events] == ["load", "white_balance",
              "dehaze", "interim", "enhance_load", "enhance", "sharpen",
              "encode"]. The "enhance" marker carries step=1, total_steps=1
              (forwarded verbatim from the fake bridge's progress_cb call)
              and label=="Enhancing detail". The "interim" marker's
              interim_result_path is a real, existing file.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=200)

        def _fake_apply_seedvr2_upscale(
            image_path: Path,
            *,
            resolution: str,
            softness: float,
            config: AppConfig,
            seed: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
            text_guard: bool = True,
            text_guard_strength: float = 1.0,
            source_blend: float = 0.0,
            on_cap_event: Callable[[str], None] | None = None,
            settings: Settings | None = None,
        ) -> ImageResult:
            if progress_cb is not None:
                progress_cb(1.0, 1, 1)
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", _fake_apply_seedvr2_upscale)

        spec = DevelopSpec(
            source=source,
            wb_auto=True,
            dehaze=0.3,
            ai_enhance=True,
            sharpen=0.2,
            output_dir=tmp_path / "out",
        )
        config = _make_config(tmp_path)

        events: list[pipeline.DevelopProgress] = []
        run_develop(spec, config, progress_cb=events.append)

        stages = [e.stage for e in events]
        assert stages == [
            "load",
            "white_balance",
            "dehaze",
            "interim",
            "enhance_load",
            "enhance",
            "sharpen",
            "encode",
        ]
        assert stages.index("enhance_load") < stages.index("enhance")
        assert stages.index("dehaze") < stages.index("interim") < stages.index("enhance_load")

        enhance_event = events[stages.index("enhance")]
        assert enhance_event.label == "Enhancing detail"
        assert enhance_event.step == 1
        assert enhance_event.total_steps == 1
        assert enhance_event.fraction == pytest.approx(1.0)

        interim_event = events[stages.index("interim")]
        assert interim_event.interim_result_path is not None
        assert interim_event.interim_result_path.exists()

        # Deterministic/model-load markers always carry fraction=0.0 and no
        # step count.
        for event in events:
            if event.stage != "enhance":
                assert event.fraction == 0.0
                assert event.step is None
                assert event.total_steps is None

        # Every marker OTHER than "interim" carries interim_result_path=None.
        for event in events:
            if event.stage != "interim":
                assert event.interim_result_path is None

    def test_progress_cb_none_is_a_complete_noop(self, tmp_path: Path) -> None:
        """run_develop(progress_cb=None) behaves identically to before this
        feature existed — no exception, no observable difference.

        Why: The CLI (and any caller that never asks for progress reporting)
             must see zero behavioural change.
        What: Runs a simple deterministic-only spec with progress_cb omitted
              (defaults to None); asserts the pipeline still completes and
              writes a result.
        Test: result.path.exists().
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        spec = DevelopSpec(source=source, dehaze=0.3, output_dir=tmp_path / "out")
        config = _make_config(tmp_path)

        result = run_develop(spec, config)

        assert result.path.exists()


# ---------------------------------------------------------------------------
# One render_lock acquire per run_develop() call (Stage 1 warm-model work)
# ---------------------------------------------------------------------------


def _counting_render_lock(
    calls: list[int],
) -> Callable[[AppConfig, Callable[[], None] | None], Iterator[None]]:
    """Return a fake render_lock(config, on_wait=...) that records one entry per call.

    Why: Shared by both tests below — monkeypatches pipeline.render_lock (the
         module-level name run_develop calls) so the real fcntl lock is never
         touched, while still counting exactly how many times run_develop's
         single outer `with render_lock(config, on_wait=...):` was entered.
         Accepts (and ignores) on_wait since run_develop always passes it
         when it acquires the lock at all (see the debug-log wiring) — a
         fake missing that parameter would raise TypeError the moment any
         generative stage is requested.
    """

    @contextmanager
    def _fake(config: AppConfig, on_wait: Callable[[], None] | None = None) -> Iterator[None]:
        calls.append(1)
        yield

    return _fake


class TestRunDevelopSingleRenderLockAcquire:
    """run_develop acquires render_lock ONCE per run, not once per generative stage.

    Why: Before this change, apply_removal/apply_seedvr2_upscale/
         apply_img2img_enhance/compute_depth_map each independently opened and
         closed their OWN `with render_lock(config)`, so a spec combining
         removal + ai_enhance cleared MLX's cache between the two stages —
         wasting a reload even within a single run_develop() call. Wrapping
         the whole generative portion in ONE outer acquire (see run_develop's
         `_generative_requested` / `_lock_cm` block) means every stage's own
         nested `with render_lock(config)` re-enters that SAME outer lock
         (render_lock's process-wide re-entrancy) instead of opening a second
         one — this test only needs pipeline.render_lock's call count to
         confirm that, since the generative bridges themselves are fully
         mocked out (their own internal render_lock calls never happen).
    """

    def test_removal_and_ai_enhance_share_one_lock_acquire(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = _make_png(tmp_path / "source.png")
        removal_stub = _make_png(tmp_path / "removed.png", fill=60)
        enhance_stub = _make_png(tmp_path / "enhanced.png", fill=90)

        monkeypatch.setattr(
            pipeline, "apply_removal", MagicMock(return_value=_fake_image_result(removal_stub))
        )
        monkeypatch.setattr(
            pipeline,
            "apply_img2img_enhance",
            MagicMock(return_value=_fake_image_result(enhance_stub)),
        )

        lock_calls: list[int] = []
        monkeypatch.setattr(pipeline, "render_lock", _counting_render_lock(lock_calls))

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the widget",
            ai_enhance=True,
            ai_enhance_mode="creative",
            output_dir=tmp_path / "out",
        )
        config = _make_config(tmp_path)

        result = run_develop(spec, config)

        assert result.path.exists()
        assert lock_calls == [1], (
            f"expected exactly ONE render_lock acquire for the whole run, got {len(lock_calls)}"
        )

    def test_deterministic_only_spec_never_acquires_the_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A spec with no generative stage requested never touches render_lock.

        Why: run_develop must not force a model load (or even a lock probe)
             for a purely deterministic edit (crop/white balance/dehaze/
             sharpen) — see run_develop's `_generative_requested` guard.
        """
        source = _make_png(tmp_path / "source.png")
        lock_calls: list[int] = []
        monkeypatch.setattr(pipeline, "render_lock", _counting_render_lock(lock_calls))

        spec = DevelopSpec(source=source, dehaze=0.3, sharpen=0.5, output_dir=tmp_path / "out")
        config = _make_config(tmp_path)

        result = run_develop(spec, config)

        assert result.path.exists()
        assert lock_calls == []


# ---------------------------------------------------------------------------
# 9. Two-phase interim result (Stage 2)
# ---------------------------------------------------------------------------


class TestRunDevelopInterimResult:
    """A fast, deterministic-ops-only interim preview is surfaced via progress_cb."""

    def test_interim_emitted_for_spec_with_generative_stage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A spec with ai_enhance=True gets exactly one "interim" marker,
        emitted before "enhance_load", carrying a real on-disk file under
        the scratch dir.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=40)
        stub_output = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=210)
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            MagicMock(return_value=_fake_image_result(stub_output)),
        )

        spec = DevelopSpec(source=source, dehaze=0.3, ai_enhance=True, output_dir=tmp_path / "out")
        config = _make_config(tmp_path)
        events: list[pipeline.DevelopProgress] = []
        run_develop(spec, config, progress_cb=events.append)

        interim_events = [e for e in events if e.stage == "interim"]
        assert len(interim_events) == 1
        interim_path = interim_events[0].interim_result_path
        assert interim_path is not None
        assert interim_path.exists()
        assert interim_path.parent == config.get_develop_scratch_dir()

        stages = [e.stage for e in events]
        assert stages.index("interim") < stages.index("enhance_load")

    def test_no_interim_for_deterministic_only_spec(self, tmp_path: Path) -> None:
        """A deterministic-only spec (no removal/ai_enhance/aperture) never
        emits an "interim" marker — its normal final result is already fast.
        """
        source = _make_png(tmp_path / "source.png")
        spec = DevelopSpec(source=source, dehaze=0.3, sharpen=0.2, output_dir=tmp_path / "out")
        config = _make_config(tmp_path)
        events: list[pipeline.DevelopProgress] = []
        run_develop(spec, config, progress_cb=events.append)

        assert not any(e.stage == "interim" for e in events)

    def test_interim_reflects_pre_generative_state_not_final_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The interim file is encoded BEFORE the generative stage runs — it
        must differ from the final result once a (stubbed) ai_enhance pass
        has visibly altered the working array.
        """
        source = _make_png(tmp_path / "source.png", size=(16, 16), fill=10)
        stub_output = _make_png(tmp_path / "enhanced.png", size=(16, 16), fill=250)
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            MagicMock(return_value=_fake_image_result(stub_output)),
        )

        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")
        config = _make_config(tmp_path)
        events: list[pipeline.DevelopProgress] = []
        result = run_develop(spec, config, progress_cb=events.append)

        interim_path = next(e for e in events if e.stage == "interim").interim_result_path
        assert interim_path is not None
        with Image.open(interim_path) as interim_img, Image.open(result.path) as final_img:
            interim_arr = np.asarray(interim_img.convert("RGB"))
            final_arr = np.asarray(final_img.convert("RGB"))
        assert not np.array_equal(interim_arr, final_arr)


# ---------------------------------------------------------------------------
# 9b. Fast/Balanced/Best quality control (Stage 3)
# ---------------------------------------------------------------------------


class TestQualityPresets:
    """QUALITY_PRESETS' values — "best" must reproduce pre-quality-control defaults."""

    def test_best_matches_generation_request_defaults(self) -> None:
        """ "best" must be byte-for-byte the pre-quality-control behaviour.

        Why: apply_removal/apply_img2img_enhance never set `steps` before
             this feature existed, so GenerationRequest's own default (30)
             was what every removal/creative-enhance dispatch actually used
             — "best" must reproduce that exactly, or every existing develop
             run silently changes quality the moment this feature ships.
        Test: QUALITY_PRESETS["best"] == QualityPreset(removal_steps=30,
             creative_steps=30, upscale_resolution=None) — 30 matches
             GenerationRequest.model_fields["steps"].default, and None means
             the SeedVR2 dispatch is untouched (still driven by
             DevelopSpec.upscale_resolution, default "2x").
        """
        preset = pipeline.QUALITY_PRESETS["best"]
        assert preset.removal_steps == GenerationRequest.model_fields["steps"].default
        assert preset.creative_steps == GenerationRequest.model_fields["steps"].default
        assert preset.upscale_resolution is None

    def test_balanced_and_fast_are_reduced(self) -> None:
        """ "balanced" and "fast" both cut steps below "best"; "fast" also
        caps SeedVR2's working resolution.

        Test: balanced/fast removal_steps and creative_steps are each
             strictly less than "best"'s; fast.upscale_resolution is not
             None (balanced's is, matching its docstring: SeedVR2 has no
             step lever left to cut, so balanced leaves it alone).
        """
        best = pipeline.QUALITY_PRESETS["best"]
        balanced = pipeline.QUALITY_PRESETS["balanced"]
        fast = pipeline.QUALITY_PRESETS["fast"]

        assert 0 < balanced.removal_steps < best.removal_steps
        assert 0 < balanced.creative_steps < best.creative_steps
        assert balanced.upscale_resolution is None

        assert 0 < fast.removal_steps < balanced.removal_steps
        assert 0 < fast.creative_steps < balanced.creative_steps
        assert fast.upscale_resolution is not None


class TestRunDevelopQualityControl:
    """run_develop resolves quality (precedence) and applies it to generative dispatch."""

    def test_best_quality_dispatches_pre_quality_control_step_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """spec.quality="best" dispatches removal with steps==30 (unchanged
        behaviour) and leaves the SeedVR2 resolution at spec.upscale_resolution.

        Test: captured removal steps == 30; captured seedvr2 resolution ==
             "2x" (DevelopSpec's own default, untouched by "best").
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_removed = _make_png(tmp_path / "removed.png", size=(32, 32), fill=200)
        captured: dict[str, object] = {}

        def _fake_apply_removal(
            image_path: Path,
            *,
            mask_path: Path | None,
            instruction: str | None,
            fill_prompt: str | None,
            config: AppConfig,
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured["removal_steps"] = steps
            return _fake_image_result(stub_removed)

        monkeypatch.setattr(pipeline, "apply_removal", _fake_apply_removal)

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            quality="best",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, _make_config(tmp_path))

        assert captured["removal_steps"] == 30

    def test_fast_quality_dispatches_reduced_steps_and_capped_resolution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """spec.quality="fast" dispatches removal with the "fast" preset's
        removal_steps and SeedVR2 with the "fast" preset's capped resolution
        (NOT DevelopSpec.upscale_resolution's default "2x").

        Test: captured removal steps == QUALITY_PRESETS["fast"].removal_steps;
             captured seedvr2 resolution ==
             QUALITY_PRESETS["fast"].upscale_resolution.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_removed = _make_png(tmp_path / "removed.png", size=(32, 32), fill=200)
        stub_enhanced = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=210)
        captured: dict[str, object] = {}

        def _fake_apply_removal(
            image_path: Path,
            *,
            mask_path: Path | None,
            instruction: str | None,
            fill_prompt: str | None,
            config: AppConfig,
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured["removal_steps"] = steps
            return _fake_image_result(stub_removed)

        def _fake_apply_seedvr2_upscale(
            image_path: Path,
            *,
            resolution: str,
            softness: float,
            config: AppConfig,
            seed: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
            text_guard: bool = True,
            text_guard_strength: float = 1.0,
            source_blend: float = 0.0,
            on_cap_event: Callable[[str], None] | None = None,
            settings: Settings | None = None,
        ) -> ImageResult:
            captured["resolution"] = resolution
            return _fake_image_result(stub_enhanced)

        monkeypatch.setattr(pipeline, "apply_removal", _fake_apply_removal)
        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", _fake_apply_seedvr2_upscale)

        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            ai_enhance=True,
            quality="fast",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, _make_config(tmp_path))

        assert captured["removal_steps"] == pipeline.QUALITY_PRESETS["fast"].removal_steps
        assert captured["resolution"] == pipeline.QUALITY_PRESETS["fast"].upscale_resolution

    def test_precedence_request_quality_wins_over_settings_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """spec.quality="fast" wins even when the persisted settings default
        is "best".

        Test: captured removal steps == "fast" preset's, not "best"'s.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_removed = _make_png(tmp_path / "removed.png", size=(32, 32), fill=200)
        captured: dict[str, object] = {}

        def _fake_apply_removal(
            image_path: Path,
            *,
            mask_path: Path | None,
            instruction: str | None,
            fill_prompt: str | None,
            config: AppConfig,
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured["removal_steps"] = steps
            return _fake_image_result(stub_removed)

        monkeypatch.setattr(pipeline, "apply_removal", _fake_apply_removal)

        config = _make_config_with_debug_logs(tmp_path, debug_logs=False, default_quality="best")
        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            quality="fast",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, config)

        assert captured["removal_steps"] == pipeline.QUALITY_PRESETS["fast"].removal_steps

    def test_settings_default_used_when_spec_quality_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """spec.quality=None falls back to the persisted settings default.

        Test: settings default_quality="fast", spec.quality omitted -> the
             dispatched removal steps match the "fast" preset.
        """
        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_removed = _make_png(tmp_path / "removed.png", size=(32, 32), fill=200)
        captured: dict[str, object] = {}

        def _fake_apply_removal(
            image_path: Path,
            *,
            mask_path: Path | None,
            instruction: str | None,
            fill_prompt: str | None,
            config: AppConfig,
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            captured["removal_steps"] = steps
            return _fake_image_result(stub_removed)

        monkeypatch.setattr(pipeline, "apply_removal", _fake_apply_removal)

        config = _make_config_with_debug_logs(tmp_path, debug_logs=False, default_quality="fast")
        spec = DevelopSpec(
            source=source,
            remove_instruction="remove the watermark",
            output_dir=tmp_path / "out",
        )
        run_develop(spec, config)

        assert captured["removal_steps"] == pipeline.QUALITY_PRESETS["fast"].removal_steps


class TestRunDevelopSettingsStoreInjection:
    """run_develop reads settings from an INJECTED SettingsStore when given one,
    and falls back to a fresh on-disk store (the offline CLI behaviour) when not.
    """

    @staticmethod
    def _fake_faithful_seedvr2(
        captured: dict[str, object], stub_output: Path
    ) -> Callable[..., ImageResult]:
        """Build a stub apply_seedvr2_upscale that records resolution + settings.

        Why: The faithful ai_enhance path is where both settings-derived knobs
             surface — default_quality selects the dispatched resolution and
             the forwarded Settings carries ai_enhance_max_long_edge — so one
             capturing stub proves BOTH the injected default_quality and the
             forwarded Settings object reached the bridge.
        """

        def _fake(
            image_path: Path,
            *,
            resolution: str,
            softness: float,
            config: AppConfig,
            seed: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
            text_guard: bool = True,
            text_guard_strength: float = 1.0,
            source_blend: float = 0.0,
            on_cap_event: Callable[[str], None] | None = None,
            settings: Settings | None = None,
        ) -> ImageResult:
            captured["resolution"] = resolution
            captured["settings"] = settings
            return _fake_image_result(stub_output)

        return _fake

    def test_injected_store_honored_without_reading_disk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An injected SettingsStore supplies default_quality/ai_enhance_max_long_edge
        WITHOUT run_develop constructing its own (disk-reading) store.

        Why: On the server path the loaded app.state.settings_store is threaded
             in; run_develop must honour its in-memory values and never re-read
             settings.json — proving D2's injection actually bypasses disk.
        What: Builds an injected store carrying default_quality="fast" and a
             non-default ai_enhance_max_long_edge=1234 (its backing file is then
             deleted so any disk re-read would read stale/nothing), points the
             AppConfig at a DIFFERENT settings.json seeded default_quality="best",
             and monkeypatches pipeline.SettingsStore to raise if constructed.
             Runs a faithful ai_enhance spec.
        Test: pipeline.SettingsStore is never constructed (no disk read); the
             dispatched SeedVR2 resolution is the "fast" preset's "1024" (the
             INJECTED default_quality, not the config file's "best"); the
             forwarded Settings.ai_enhance_max_long_edge == 1234.
        """
        injected_path = tmp_path / "injected-settings.json"
        injected_path.write_text(
            json.dumps({"default_quality": "fast", "ai_enhance_max_long_edge": 1234})
        )
        injected_store = SettingsStore(path=injected_path)
        # Remove the backing file: the in-memory Settings must be the ONLY source
        # now, so any accidental disk re-read would be observably wrong.
        injected_path.unlink()

        # AppConfig points at a different file with a CONFLICTING default so a
        # fallback disk read (the bug we are guarding against) would pick "best".
        config = _make_config_with_debug_logs(tmp_path, debug_logs=False, default_quality="best")

        def _raising_settings_store(*args: object, **kwargs: object) -> SettingsStore:
            raise AssertionError("run_develop must not construct its own SettingsStore")

        monkeypatch.setattr(pipeline, "SettingsStore", _raising_settings_store)

        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_enhanced = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=210)
        captured: dict[str, object] = {}
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            self._fake_faithful_seedvr2(captured, stub_enhanced),
        )

        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")
        run_develop(spec, config, settings_store=injected_store)

        assert captured["resolution"] == pipeline.QUALITY_PRESETS["fast"].upscale_resolution
        forwarded = captured["settings"]
        assert isinstance(forwarded, Settings)
        assert forwarded.ai_enhance_max_long_edge == 1234

    def test_none_store_falls_back_to_config_disk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """settings_store=None (the offline CLI default) still reads the persisted
        settings.json at config.get_settings_path(), exactly as before D2.

        Why: `xflux photo develop` calls run_develop directly with no server /
             app.state, so the None fallback MUST construct a fresh store from
             the config's settings path — preserving offline behaviour.
        What: No injected store; the AppConfig's settings.json is seeded
             default_quality="fast"; runs a faithful ai_enhance spec.
        Test: the dispatched SeedVR2 resolution is the "fast" preset's "1024"
             (read from disk via the fallback store), and the forwarded Settings
             carries that same on-disk config (ai_enhance_max_long_edge default
             4096, since the seed file omits it).
        """
        config = _make_config_with_debug_logs(tmp_path, debug_logs=False, default_quality="fast")

        source = _make_png(tmp_path / "source.png", size=(32, 32), fill=50)
        stub_enhanced = _make_png(tmp_path / "enhanced.png", size=(32, 32), fill=210)
        captured: dict[str, object] = {}
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            self._fake_faithful_seedvr2(captured, stub_enhanced),
        )

        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")
        run_develop(spec, config)  # settings_store defaults to None -> disk fallback

        assert captured["resolution"] == pipeline.QUALITY_PRESETS["fast"].upscale_resolution
        forwarded = captured["settings"]
        assert isinstance(forwarded, Settings)
        assert forwarded.ai_enhance_max_long_edge == DEFAULT_AI_ENHANCE_MAX_LONG_EDGE


# ---------------------------------------------------------------------------
# 10. Debug logging (gated by settings_store.debug_logs) (Stage 2)
# ---------------------------------------------------------------------------


def _make_config_with_debug_logs(
    tmp_path: Path, *, debug_logs: bool, default_quality: str = "balanced"
) -> AppConfig:
    """Build an AppConfig whose settings_path resolves to an isolated,
    pre-seeded settings.json with the given debug_logs/default_quality values.
    """
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "keep_warm": True,
                "idle_ttl_seconds": 300,
                "debug_logs": debug_logs,
                "default_quality": default_quality,
            }
        )
    )
    return AppConfig(
        _env_file=None,
        develop_scratch_dir=tmp_path / "scratch",
        render_lock_path=tmp_path / "render.lock",
        settings_path=settings_path,
    )


class TestDevelopDebugLog:
    """run_develop writes a per-run debug log ONLY when settings.debug_logs is True."""

    def test_debug_log_written_when_enabled(self, tmp_path: Path) -> None:
        """Why: The debug log is the only way to diagnose a slow develop run
             without re-instrumenting the pipeline by hand — it must actually
             land on disk, under the expected xgen.paths._xflux_logs_dir()
             location, with the resolved spec and a duration line per stage.
        What: Runs a deterministic-only spec (dehaze + sharpen) with
             debug_logs=True; asserts exactly one log file is written under
             _xflux_logs_dir(), and its content includes the spec dump, a
             "stage=dehaze" and "stage=sharpen" duration line, and a trailing
             total_time line.
        """
        from xgen.paths import _xflux_logs_dir

        source = _make_png(tmp_path / "source.png")
        config = _make_config_with_debug_logs(tmp_path, debug_logs=True)
        spec = DevelopSpec(source=source, dehaze=0.3, sharpen=0.2, output_dir=tmp_path / "out")

        run_develop(spec, config)

        log_files = list(_xflux_logs_dir().glob("develop-*.log"))
        assert len(log_files) == 1
        content = log_files[0].read_text()
        assert "spec=" in content
        assert '"dehaze":0.3' in content.replace(" ", "") or "dehaze" in content
        assert "stage=dehaze" in content
        assert "stage=sharpen" in content
        assert "total_time=" in content

    def test_no_debug_log_file_written_when_disabled(self, tmp_path: Path) -> None:
        """Why: debug_logs=False (the default) must cost nothing — not even
             an empty log file.
        What: Runs the same spec as above with debug_logs=False; asserts no
             develop-*.log file exists anywhere under _xflux_logs_dir().
        """
        from xgen.paths import _xflux_logs_dir

        source = _make_png(tmp_path / "source.png")
        config = _make_config_with_debug_logs(tmp_path, debug_logs=False)
        spec = DevelopSpec(source=source, dehaze=0.3, output_dir=tmp_path / "out")

        run_develop(spec, config)

        logs_dir = _xflux_logs_dir()
        assert not logs_dir.exists() or list(logs_dir.glob("develop-*.log")) == []

    def test_debug_log_captures_memory_around_generative_stage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Diagnosing a memory-heavy develop run needs a before/after
             sample bracketing the actual generative dispatch, not just
             timings.
        What: Monkeypatches apply_seedvr2_upscale (a no-op stub) and runs a
             debug_logs=True spec with ai_enhance=True; asserts the log
             contains both "memory[before_ai_enhance]" and
             "memory[after_ai_enhance]" lines.
        """
        from xgen.paths import _xflux_logs_dir

        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "enhanced.png", fill=180)
        monkeypatch.setattr(
            pipeline,
            "apply_seedvr2_upscale",
            MagicMock(return_value=_fake_image_result(stub_output)),
        )

        config = _make_config_with_debug_logs(tmp_path, debug_logs=True)
        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")

        run_develop(spec, config)

        log_files = list(_xflux_logs_dir().glob("develop-*.log"))
        assert len(log_files) == 1
        content = log_files[0].read_text()
        assert "memory[before_ai_enhance]" in content
        assert "memory[after_ai_enhance]" in content

    def test_debug_log_contains_ai_enhance_cap_event_when_triggered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: apply_seedvr2_upscale's default resolution cap was previously
             silent — only a stdlib logger.debug line nobody enables. Once
             wired via on_cap_event=dbg.note, a run that triggers the cap
             must show up in the per-run debug log the user actually turns
             on (debug_logs=True).
        What: Stubs apply_seedvr2_upscale to simulate an oversized source
              triggering the cap: it invokes the on_cap_event callback it
              was passed (mirroring apply_seedvr2_upscale's own real
              behaviour) before returning. Asserts the resulting debug log
              contains the "ai_enhance_cap:" line.
        """
        from xgen.paths import _xflux_logs_dir

        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "enhanced.png", fill=180)

        def _fake_apply_seedvr2_upscale_capped(
            image_path: Path, *, on_cap_event: Callable[[str], None] | None = None, **kwargs: Any
        ) -> ImageResult:
            if on_cap_event is not None:
                on_cap_event(
                    "ai_enhance_cap: source 6000x4000 -> 2048x1365 "
                    "(max_long_edge=4096, predicted_output=4080)"
                )
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", _fake_apply_seedvr2_upscale_capped)

        config = _make_config_with_debug_logs(tmp_path, debug_logs=True)
        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")

        run_develop(spec, config)

        log_files = list(_xflux_logs_dir().glob("develop-*.log"))
        assert len(log_files) == 1
        content = log_files[0].read_text()
        assert "ai_enhance_cap: source 6000x4000 -> 2048x1365" in content

    def test_debug_log_has_no_cap_event_when_cap_not_triggered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The cap event must be additive, not always-on — a run whose
             source never triggers the cap should show no cap line at all.
        What: Stubs apply_seedvr2_upscale to behave like a small, un-capped
              source: it never calls on_cap_event. Asserts the debug log
              contains no "ai_enhance_cap:" line.
        """
        from xgen.paths import _xflux_logs_dir

        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "enhanced.png", fill=180)

        def _fake_apply_seedvr2_upscale_uncapped(
            image_path: Path, *, on_cap_event: Callable[[str], None] | None = None, **kwargs: Any
        ) -> ImageResult:
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_seedvr2_upscale", _fake_apply_seedvr2_upscale_uncapped)

        config = _make_config_with_debug_logs(tmp_path, debug_logs=True)
        spec = DevelopSpec(source=source, ai_enhance=True, output_dir=tmp_path / "out")

        run_develop(spec, config)

        log_files = list(_xflux_logs_dir().glob("develop-*.log"))
        assert len(log_files) == 1
        content = log_files[0].read_text()
        assert "ai_enhance_cap:" not in content

    def test_debug_log_splits_model_load_from_diffusion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The debug log reports "removing_load" and "removing" as TWO
        separate stage durations, not one conflated bucket.

        Why: A Kontext removal costs ~4 minutes almost entirely from
             diffusion, not model load — a debug log that only shows one
             "removing_load" duration spanning BOTH cannot tell an operator
             which one is actually slow. The fix marks the debug log's
             "removing" stage the moment the FIRST diffusion-step callback
             fires (see _make_generative_progress_cb's on_first_step and
             run_develop's removal_gen_cb wiring).
        What: Stubs apply_removal to call its progress_cb once (simulating
              one diffusion step) before returning; asserts the log contains
              BOTH "stage=removing_load" and "stage=removing" duration lines
              (two distinct marks, not one).
        Test: both "stage=removing_load duration=" and
             "stage=removing duration=" appear in the log content.
        """
        from xgen.paths import _xflux_logs_dir

        source = _make_png(tmp_path / "source.png")
        stub_output = _make_png(tmp_path / "removed.png", fill=180)

        def _fake_apply_removal(
            image_path: Path,
            *,
            mask_path: Path | None,
            instruction: str | None,
            fill_prompt: str | None,
            config: AppConfig,
            steps: int | None = None,
            progress_cb: Callable[[float, int | None, int | None], None] | None = None,
        ) -> ImageResult:
            if progress_cb is not None:
                progress_cb(1.0, 1, 1)
            return _fake_image_result(stub_output)

        monkeypatch.setattr(pipeline, "apply_removal", _fake_apply_removal)

        config = _make_config_with_debug_logs(tmp_path, debug_logs=True)
        spec = DevelopSpec(
            source=source, remove_instruction="remove it", output_dir=tmp_path / "out"
        )

        run_develop(spec, config)

        log_files = list(_xflux_logs_dir().glob("develop-*.log"))
        assert len(log_files) == 1
        content = log_files[0].read_text()
        assert "stage=removing_load label='Loading model' duration=" in content
        assert "stage=removing label='Removing object' duration=" in content

    def test_xflux_logs_dir_default_and_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_xflux_logs_dir() honours XGEN_LOGS_DIR and falls back to the
        macOS-standard ~/Library/Logs/xflux otherwise.
        """
        from xgen.paths import _xflux_logs_dir

        override = tmp_path / "custom-logs"
        monkeypatch.setenv("XGEN_LOGS_DIR", str(override))
        assert _xflux_logs_dir() == override

        fake_home = tmp_path / "home"
        monkeypatch.delenv("XGEN_LOGS_DIR", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        assert _xflux_logs_dir() == fake_home / "Library" / "Logs" / "xflux"


# ---------------------------------------------------------------------------
# 6. Real end-to-end removal (integration, skipped by default — needs weights)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_run_develop_real_kontext_removal(tmp_path: Path) -> None:
    """Real end-to-end run_develop() with --remove routed through dev-kontext.

    Why: The rest of this module stubs apply_removal entirely; this test
         exercises the full pipeline against the real FLUX Kontext weights
         (~34 GB) to confirm the crop -> removal -> sharpen -> encode chain
         works end-to-end, not just its individually-mocked pieces. Marked
         @pytest.mark.integration so it is collected-but-deselected under the
         default `make check` (addopts = "-m 'not integration'") — running it
         requires dev-kontext weights to be present locally.
    What: Writes a small synthetic PNG source, runs run_develop() with a
          remove_instruction (no mocking of apply_removal/_dispatch_image),
          and asserts a real output file + a non-None removal sub-result with
          model == "dev-kontext".
    Test: pytest -m integration tests/test_develop_pipeline.py \
              -k test_run_develop_real_kontext_removal
          (requires dev-kontext weights) -> result.removal.model == "dev-kontext".
    """
    source = _make_png(tmp_path / "source.png", size=(64, 64), fill=90)
    spec = DevelopSpec(
        source=source,
        remove_instruction="remove the small dark square in the corner",
        output_dir=tmp_path / "out",
    )
    config = _make_config(tmp_path)

    result = run_develop(spec, config)

    assert result.path.exists()
    assert result.removal is not None
    assert result.removal.model == "dev-kontext"
