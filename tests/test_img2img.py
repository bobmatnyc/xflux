"""Unit tests for img2img mode (--image + --strength on t2i models).

All tests are OFFLINE — no model downloads, no network, no real mflux.
External calls are monkeypatched or mocked.

Coverage:
  1. GenerationRequest validates image_strength bounds (0.0–1.0).
  2. CLI allows --image + --strength on a t2i model (exit_code 0).
  3. CLI rejects --image without --strength on a t2i model (exit_code 1).
  4. CLI rejects --strength without --image (exit_code 1).
  5. _build_generate_kwargs passes image_path + image_strength for t2i img2img.
  6. _build_generate_kwargs does NOT add img2img kwargs when strength is absent.
  7. JSON sidecar includes img2img provenance when strength is set.
  8. Integration smoke (skipped by default): real tiny generation via zimage-turbo.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from xgen.cli import app
from xgen.generators.image import _build_generate_kwargs
from xgen.model_registry import MODEL_REGISTRY
from xgen.models import GenerationRequest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

runner = CliRunner()


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a sunset over the mountains",
        "output_dir": Path("/tmp/xgen-img2img-test"),
        "metadata": False,
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _t2i_spec() -> Any:
    """Return the ModelSpec for the 'dev' t2i model."""
    return MODEL_REGISTRY["dev"]


def _zimage_spec() -> Any:
    """Return the ModelSpec for the zimage-turbo model (guidance-free t2i)."""
    return MODEL_REGISTRY["zimage-turbo"]


# ---------------------------------------------------------------------------
# 1. GenerationRequest validation
# ---------------------------------------------------------------------------


class TestImageStrengthValidation:
    """image_strength must be None or in [0.0, 1.0]."""

    def test_strength_none_accepted(self) -> None:
        """None (absent) strength is accepted — default t2i mode.

        Why: Most calls are pure t2i; strength=None must not raise.
        What: Creates req with image_strength=None; asserts field is None.
        Test: assert req.image_strength is None.
        """
        req = _make_req(image_strength=None)
        assert req.image_strength is None

    def test_strength_valid_midpoint(self) -> None:
        """Strength 0.5 is accepted (midpoint of valid range).

        Why: Boundary test confirming non-None valid values are accepted.
        What: Creates req with image_strength=0.5; asserts field == 0.5.
        Test: assert req.image_strength == 0.5.
        """
        req = _make_req(image_strength=0.5)
        assert req.image_strength == 0.5

    def test_strength_zero_accepted(self) -> None:
        """Strength 0.0 is accepted (lower bound, no denoising).

        Why: 0.0 is a valid sentinel meaning "no change from source".
        What: Creates req with image_strength=0.0; asserts field == 0.0.
        Test: assert req.image_strength == 0.0.
        """
        req = _make_req(image_strength=0.0)
        assert req.image_strength == 0.0

    def test_strength_one_accepted(self) -> None:
        """Strength 1.0 is accepted (upper bound, full re-render).

        Why: 1.0 is a valid sentinel meaning "start from pure noise".
        What: Creates req with image_strength=1.0; asserts field == 1.0.
        Test: assert req.image_strength == 1.0.
        """
        req = _make_req(image_strength=1.0)
        assert req.image_strength == 1.0

    def test_strength_negative_rejected(self) -> None:
        """Negative strength raises ValidationError.

        Why: Negative values are nonsensical for denoising strength.
        What: Attempts image_strength=-0.1; expects ValidationError.
        Test: pytest.raises(ValidationError).
        """
        with pytest.raises(ValidationError):
            _make_req(image_strength=-0.1)

    def test_strength_above_one_rejected(self) -> None:
        """Strength > 1.0 raises ValidationError.

        Why: Values above 1.0 exceed the valid denoising range.
        What: Attempts image_strength=1.1; expects ValidationError.
        Test: pytest.raises(ValidationError).
        """
        with pytest.raises(ValidationError):
            _make_req(image_strength=1.1)


# ---------------------------------------------------------------------------
# 2–4. CLI guard logic
# ---------------------------------------------------------------------------


class TestCliImg2ImgGuard:
    """CLI correctly allows img2img and rejects misuse."""

    def _mock_generate(self, tmp_path: Path) -> MagicMock:
        """Return a patched MFluxImageGenerator that writes a fake PNG."""
        from xgen.models import ImageResult

        fake_png = tmp_path / "out.png"
        fake_png.write_bytes(b"FAKEPNG")

        result = ImageResult(
            path=fake_png,
            prompt="stub",
            seed=1,
            model="dev",
            steps=1,
            guidance=3.5,
            width=64,
            height=64,
        )
        mock_gen = MagicMock()
        mock_gen.generate.return_value = result
        return mock_gen

    def test_t2i_image_with_strength_accepted(self, tmp_path: Path) -> None:
        """--image + --strength on a t2i model exits 0 (img2img mode).

        Why: This is the intended img2img workflow — should succeed.
        What: Invokes CLI with --model dev --image <path> --strength 0.8;
              asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")

        mock_gen = self._mock_generate(tmp_path)
        with (
            patch("xgen.dispatch.MFluxImageGenerator", return_value=mock_gen),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "a beautiful sunset",
                    "--model",
                    "dev",
                    "--image",
                    str(fake_src),
                    "--strength",
                    "0.8",
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"

    def test_t2i_image_without_strength_rejected(self, tmp_path: Path) -> None:
        """--image on a t2i model without --strength exits 1 (clear error).

        Why: An image without strength is ambiguous for a t2i model — prevent
             silent no-op by requiring explicit opt-in via --strength.
        What: Invokes CLI with --model dev --image <path> (no --strength);
              asserts exit_code == 1 and error message mentions --strength.
        Test: assert result.exit_code == 1; "--strength" in result.output.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a beautiful sunset",
                "--model",
                "dev",
                "--image",
                str(fake_src),
            ],
        )
        assert result.exit_code == 1
        assert "--strength" in result.output

    def test_strength_without_image_rejected(self) -> None:
        """--strength without --image exits 1 (clear error).

        Why: Strength alone is nonsensical — source image required.
        What: Invokes CLI with --strength 0.8 and no --image;
              asserts exit_code == 1 and error message mentions --image.
        Test: assert result.exit_code == 1; "--image" in result.output.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "a beautiful sunset",
                "--model",
                "dev",
                "--strength",
                "0.8",
            ],
        )
        assert result.exit_code == 1
        assert "--image" in result.output

    def test_cli_passes_strength_to_request(self, tmp_path: Path) -> None:
        """CLI passes image_path and image_strength to GenerationRequest.

        Why: Ensures the CLI-to-generator data pipeline is wired correctly
             and the mock generator receives the img2img parameters.
        What: Captures the GenerationRequest passed to mock_gen.generate();
              asserts image_path and image_strength match CLI args.
        Test: assert captured_req.image_strength == 0.75.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")

        mock_gen = self._mock_generate(tmp_path)
        captured: list[GenerationRequest] = []

        original_generate = mock_gen.generate

        def capture_generate(
            req: GenerationRequest, progress_cb: Callable[[float], None] | None = None
        ) -> Any:
            captured.append(req)
            return original_generate(req, progress_cb=progress_cb)

        mock_gen.generate = capture_generate

        with (
            patch("xgen.dispatch.MFluxImageGenerator", return_value=mock_gen),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "a beautiful sunset",
                    "--model",
                    "dev",
                    "--image",
                    str(fake_src),
                    "--strength",
                    "0.75",
                ],
            )

        assert len(captured) == 1
        assert captured[0].image_strength == 0.75
        assert captured[0].image_path == str(fake_src)


# ---------------------------------------------------------------------------
# 5–6. _build_generate_kwargs
# ---------------------------------------------------------------------------


class TestBuildGenerateKwargsImg2Img:
    """_build_generate_kwargs wires img2img kwargs correctly for t2i models."""

    def test_t2i_img2img_kwargs_present(self) -> None:
        """image_path + image_strength appear in kwargs for t2i img2img.

        Why: Confirms the generator passes the confirmed mflux kwarg names
             (image_path, image_strength) when img2img mode is active.
        What: Calls _build_generate_kwargs with a t2i spec and req with both
              image_path and image_strength set; asserts both keys are present
              with correct values.
        Test: assert kwargs["image_path"] == "/src/img.png";
              assert kwargs["image_strength"] == 0.8.
        """
        spec = _t2i_spec()
        req = _make_req(image_path="/src/img.png", image_strength=0.8)
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert kwargs.get("image_path") == "/src/img.png"
        assert kwargs.get("image_strength") == 0.8

    def test_t2i_no_img2img_kwargs_absent(self) -> None:
        """image_path + image_strength absent in pure t2i (no --image).

        Why: Passing None values for img2img kwargs to mflux when not in
             img2img mode could trigger unexpected model behaviour.
        What: Calls _build_generate_kwargs with a t2i spec and no image_path;
              asserts neither image_path nor image_strength is in kwargs.
        Test: assert "image_path" not in kwargs; "image_strength" not in kwargs.
        """
        spec = _t2i_spec()
        req = _make_req()  # no image_path, no image_strength
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert "image_path" not in kwargs
        assert "image_strength" not in kwargs

    def test_t2i_image_path_set_but_strength_absent_no_kwargs(self) -> None:
        """image_path alone (no image_strength) does NOT add img2img kwargs.

        Why: The CLI ensures strength is always provided for t2i img2img, but
             the generator layer must also be defensive — both fields required.
        What: Calls _build_generate_kwargs with image_path set but image_strength
              None; asserts image_path + image_strength not in kwargs.
        Test: assert "image_strength" not in kwargs.
        """
        spec = _t2i_spec()
        req = _make_req(image_path="/src/img.png", image_strength=None)
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert "image_strength" not in kwargs
        assert "image_path" not in kwargs

    def test_zimage_img2img_kwargs_present(self) -> None:
        """Guidance-free zimage-turbo also receives img2img kwargs.

        Why: ZImage.generate_image() supports image_path + image_strength
             too; confirms the kwarg builder works for guidance-free specs.
        What: Calls _build_generate_kwargs with zimage-turbo spec + img2img req.
        Test: assert kwargs["image_strength"] == 0.6.
        """
        spec = _zimage_spec()
        req = _make_req(model="zimage-turbo", image_path="/src/img.png", image_strength=0.6)
        kwargs = _build_generate_kwargs(spec, req, seed=7)
        assert kwargs.get("image_path") == "/src/img.png"
        assert kwargs.get("image_strength") == 0.6

    def test_edit_model_not_affected(self) -> None:
        """Edit model (qwen-edit) still uses image_paths list, not img2img kwargs.

        Why: qwen-edit uses a different API (image_paths list); must not be
             contaminated by the t2i img2img branch.
        What: Calls _build_generate_kwargs with edit spec + image_path + strength;
              asserts "image_paths" present, "image_strength" not present.
        Test: assert "image_paths" in kwargs; "image_strength" not in kwargs.
        """
        spec = MODEL_REGISTRY["qwen-edit"]
        req = _make_req(
            model="qwen-edit",
            image_path="/src/img.png",
            image_strength=0.8,
        )
        kwargs = _build_generate_kwargs(spec, req, seed=1)
        assert "image_paths" in kwargs
        # Edit models do not receive the t2i img2img kwargs
        assert "image_strength" not in kwargs


# ---------------------------------------------------------------------------
# 7. JSON sidecar provenance
# ---------------------------------------------------------------------------


class TestImg2ImgSidecar:
    """JSON sidecar records img2img provenance when strength is set."""

    def test_sidecar_includes_img2img_when_strength_set(self, tmp_path: Path) -> None:
        """JSON sidecar has img2img.source_image and img2img.strength when set.

        Why: Provenance tracking is essential for reproducibility — users need
             to know which source image and strength were used.
        What: Mocks the full generate() pipeline so the sidecar is written;
              reads the JSON sidecar and checks the img2img key.
        Test: assert sidecar["img2img"]["strength"] == 0.7.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_src = tmp_path / "source.png"
        fake_src.write_bytes(b"FAKEPNG")

        # Fake PIL image saved by the generator
        fake_pil = MagicMock()
        fake_pil.save = MagicMock()

        fake_generated_image = MagicMock()
        fake_generated_image.image = fake_pil

        mock_flux1_instance = MagicMock()
        mock_flux1_instance.generate_image.return_value = fake_generated_image
        mock_flux1_cls = MagicMock(return_value=mock_flux1_instance)
        mock_model_config = MagicMock()

        req = GenerationRequest(
            prompt="a stormy sea at night",
            output_dir=tmp_path,
            model="dev",
            image_path=str(fake_src),
            image_strength=0.7,
            metadata=True,
            seed=42,
        )

        gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_flux1_cls),
            },
        ):
            result = gen.generate(req)

        # Find and read the JSON sidecar
        sidecar = result.path.with_suffix(".json")
        assert sidecar.exists(), "JSON sidecar was not written"
        import json

        meta = json.loads(sidecar.read_text())
        assert meta.get("img2img") is not None, "img2img key missing from sidecar"
        assert meta["img2img"]["strength"] == 0.7
        assert meta["img2img"]["source_image"] == str(fake_src)

    def test_sidecar_img2img_null_when_pure_t2i(self, tmp_path: Path) -> None:
        """JSON sidecar has img2img: null for pure t2i (no source image).

        Why: Consistent schema — downstream tools can always check img2img key.
        What: Generates without image_path; reads sidecar; asserts img2img is null.
        Test: assert meta["img2img"] is None.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_pil = MagicMock()
        fake_pil.save = MagicMock()
        fake_generated_image = MagicMock()
        fake_generated_image.image = fake_pil

        mock_flux1_instance = MagicMock()
        mock_flux1_instance.generate_image.return_value = fake_generated_image
        mock_flux1_cls = MagicMock(return_value=mock_flux1_instance)
        mock_model_config = MagicMock()

        req = GenerationRequest(
            prompt="a calm forest at dawn",
            output_dir=tmp_path,
            model="dev",
            metadata=True,
            seed=99,
        )

        gen = MFluxImageGenerator(_now_tag_fn=lambda: "T1")

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_flux1_cls),
            },
        ):
            result = gen.generate(req)

        import json

        sidecar = result.path.with_suffix(".json")
        meta = json.loads(sidecar.read_text())
        assert meta.get("img2img") is None


# ---------------------------------------------------------------------------
# 8. Integration smoke (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_img2img_real_generation(tmp_path: Path) -> None:
    """Real img2img generation with zimage-turbo (requires model cached locally).

    Why: Confirms the end-to-end img2img pipeline produces a valid PNG when
         run against a real mflux model (not mocked).
    What: Creates a tiny solid-colour source image; invokes the image command
          with --model zimage-turbo --strength 0.9 --width 128 --height 128;
          asserts exit_code == 0 and a PNG was written.
    Test: result.exit_code == 0; out_png.exists().
    """
    from PIL import Image as PILImage

    src = tmp_path / "src.png"
    PILImage.new("RGB", (128, 128), color=(128, 64, 32)).save(src)

    result = runner.invoke(
        app,
        [
            "image",
            "a vibrant sunset over the ocean",
            "--model",
            "zimage-turbo",
            "--image",
            str(src),
            "--strength",
            "0.9",
            "--width",
            "128",
            "--height",
            "128",
            "--steps",
            "2",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, f"Integration test failed: {result.output}"
    png_files = list(tmp_path.glob("*.png"))
    # Exclude the source image
    generated = [p for p in png_files if p != src]
    assert generated, "No PNG was generated"


# ---------------------------------------------------------------------------
# Advisory 3 — --strength silently ignored on edit-kind models: warning test
# ---------------------------------------------------------------------------


class TestStrengthWarningForEditModels:
    """generate() emits a logger.warning when --strength is passed to an edit model.

    Why: Edit-kind models (e.g. qwen-edit) do not consume image_strength; passing
         --strength silently had no effect and confused users expecting img2img
         blending.  A clear warning lets users know the flag was ignored.
    What: Tests exercise MFluxImageGenerator.generate() with edit-kind and t2i
          models, asserting the warning is emitted only for edit kinds.
    """

    def _mflux_edit_patch(self) -> dict[str, Any]:
        """Return sys.modules patch for qwen-edit model mocking."""
        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        mock_instance = MagicMock()
        mock_instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=mock_instance)
        mock_model_config = MagicMock()
        return {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
            "mflux.models.qwen": MagicMock(),
            "mflux.models.qwen.variants": MagicMock(),
            "mflux.models.qwen.variants.edit": MagicMock(),
            "mflux.models.qwen.variants.edit.qwen_image_edit": MagicMock(QwenImageEdit=mock_cls),
        }

    def _mflux_t2i_patch(self) -> dict[str, Any]:
        """Return sys.modules patch for dev (t2i) model mocking."""
        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        mock_instance = MagicMock()
        mock_instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=mock_instance)
        mock_model_config = MagicMock()
        return {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
            "mflux.models.flux": MagicMock(),
            "mflux.models.flux.variants": MagicMock(),
            "mflux.models.flux.variants.txt2img": MagicMock(),
            "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
        }

    def test_strength_warning_emitted_for_edit_model(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Rendered WARNING log contains "ignored" when image_strength is set for an edit model.

        Why: Validates the warning path is triggered so users know --strength
             was silently ignored for edit-kind models.
        What: Uses caplog to capture the RENDERED log output (not the format
              string) from xgen.generators.image at WARNING level.  Asserts
              "ignored" appears in caplog.text so the test is robust against
              format-string template changes.
        Test: "ignored" in caplog.text after generate() with edit model +
              image_strength=0.8.
        """
        import logging

        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        fake_src = tmp_path / "source.png"
        fake_src.write_bytes(b"FAKEPNG")

        cfg = AppConfig(anatomy_guard=False)
        gen = MFluxImageGenerator(config=cfg, _now_tag_fn=lambda: "T0")
        req = GenerationRequest(
            prompt="a futuristic cityscape",
            output_dir=tmp_path,
            model="qwen-edit",
            image_path=str(fake_src),
            image_strength=0.8,
            metadata=False,
            seed=1,
        )

        with (
            patch.dict("sys.modules", self._mflux_edit_patch()),
            caplog.at_level(logging.WARNING, logger="xgen.generators.image"),
        ):
            gen.generate(req)

        assert "ignored" in caplog.text, (
            f"Expected 'ignored' in rendered warning; caplog.text: {caplog.text!r}"
        )

    def test_strength_warning_not_emitted_for_t2i_model(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No "ignored" warning is logged when image_strength is set for a t2i model.

        Why: t2i models consume image_strength in img2img mode; no warning needed.
        What: Uses caplog to capture rendered WARNING output from
              xgen.generators.image.  Asserts "ignored" does NOT appear in
              caplog.text after generate() with a t2i model + image_strength.
        Test: "ignored" not in caplog.text after generate() with dev + strength.
        """
        import logging

        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        fake_src = tmp_path / "source.png"
        fake_src.write_bytes(b"FAKEPNG")

        cfg = AppConfig(anatomy_guard=False)
        gen = MFluxImageGenerator(config=cfg, _now_tag_fn=lambda: "T1")
        req = GenerationRequest(
            prompt="a mountain sunrise",
            output_dir=tmp_path,
            model="dev",
            image_path=str(fake_src),
            image_strength=0.8,
            metadata=False,
            seed=2,
        )

        with (
            patch.dict("sys.modules", self._mflux_t2i_patch()),
            caplog.at_level(logging.WARNING, logger="xgen.generators.image"),
        ):
            gen.generate(req)

        assert "ignored" not in caplog.text, (
            f"Unexpected 'ignored' warning for t2i model; caplog.text: {caplog.text!r}"
        )
