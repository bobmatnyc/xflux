"""Unit tests for FLUX Fill inpainting mode.

All tests are OFFLINE — no model downloads, no network, no real mflux.
Flux1Fill and ModelConfig are monkeypatched via sys.modules.

Coverage:
  1. Registry: dev-fill registered with correct flags (guidance=30.0, steps=50).
  2. GenerationRequest.mask_path: None and string accepted.
  3. CLI guard (a): --mask on unsupported model → exit 1.
  4. CLI guard (b): dev-fill without --image → exit 1.
  5. CLI guard (c): dev-fill without --mask → exit 1.
  6. CLI guard (d): --mask + --style-ref mutual exclusion → exit 1.
  7. CLI guard (e): --mask + --control-image mutual exclusion → exit 1.
  8. CLI routing: dev-fill with --image + --mask exits 0.
  9. CLI routing: image_path and mask_path forwarded to GenerationRequest.
 10. FillImageGenerator.generate(): mocked Flux1Fill called with confirmed kwargs
     (image_path, masked_image_path, scheduler="linear", no negative_prompt).
 11. JSON sidecar records "fill" provenance block.
 12. FillImageGenerator raises ValueError when image_path or mask_path is None.
 13. FillImageGenerator low_ram eviction calls unload().
 14. FillImageGenerator model cache hit (second call reuses the same instance).
 15. DISPATCH ORDER: is_fill wins over MFluxImageGenerator when --strength given.
 16. Integration smoke: real dev-fill render (skipped by default).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.model_registry import MODEL_REGISTRY
from xgen.models import GenerationRequest

runner = CliRunner()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest with Fill fields; override via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a cosy living room with sunlight",
        "output_dir": Path("/tmp/xgen-fill-test"),
        "metadata": False,
        "model": "dev-fill",
        "image_path": "/tmp/source.png",
        "mask_path": "/tmp/mask.png",
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_fake_result(tmp_path: Path) -> Any:
    """Return a fake ImageResult for mocking FillImageGenerator."""
    from xgen.models import ImageResult

    fake_png = tmp_path / "out.png"
    fake_png.write_bytes(b"FAKEPNG")
    return ImageResult(
        path=fake_png,
        prompt="stub",
        seed=1,
        model="dev-fill",
        steps=50,
        guidance=30.0,
        width=64,
        height=64,
    )


def _make_mock_modules(tmp_path: Path) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build mock Flux1Fill class, instance, and ModelConfig.

    Why: Provides reusable mock infrastructure so individual tests focus on
         assertions rather than boilerplate.
    What: Creates a fake PIL image that saves to tmp_path, wires a mock
          Flux1Fill returning a GeneratedImage-like mock (has .image attr),
          and a mock ModelConfig with classmethod stubs.
    Test: Used internally by test methods.
    """
    fake_pil = MagicMock()

    def fake_save(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"FAKEPNG")

    fake_pil.save = fake_save

    fake_generated_image = MagicMock()
    fake_generated_image.image = fake_pil

    mock_fill_instance = MagicMock()
    mock_fill_instance.generate_image.return_value = fake_generated_image
    mock_fill_cls = MagicMock(return_value=mock_fill_instance)

    mock_model_config = MagicMock()
    mock_model_config.dev_fill.return_value = MagicMock()

    return mock_fill_cls, mock_fill_instance, mock_model_config


def _patch_modules(
    mock_fill_cls: MagicMock,
    mock_model_config: MagicMock,
) -> dict[str, Any]:
    """Return a sys.modules patch dict for mflux Fill imports.

    Why: Avoids real mflux import so tests run offline on any platform.
    What: Maps the confirmed import paths to mocks that intercept lazy imports
          inside FillImageGenerator.generate().
    Test: Used internally by test methods.
    """
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.fill": MagicMock(),
        "mflux.models.flux.variants.fill.flux_fill": MagicMock(Flux1Fill=mock_fill_cls),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
    }


# ---------------------------------------------------------------------------
# 1. Registry: dev-fill registered with correct flags
# ---------------------------------------------------------------------------


class TestRegistryFillEntry:
    """dev-fill is registered with correct flags, guidance, and steps."""

    def test_dev_fill_in_registry(self) -> None:
        """dev-fill is present in MODEL_REGISTRY.

        Why: Registry is the single source of truth; missing entry means CLI
             cannot route --model dev-fill.
        What: Asserts key "dev-fill" exists in MODEL_REGISTRY.
        Test: assert "dev-fill" in MODEL_REGISTRY.
        """
        assert "dev-fill" in MODEL_REGISTRY

    def test_dev_fill_supports_fill(self) -> None:
        """dev-fill has supports_fill=True.

        Why: The CLI dispatch and guard both key on this flag.
        What: Asserts spec.supports_fill is True.
        Test: assert MODEL_REGISTRY["dev-fill"].supports_fill is True.
        """
        assert MODEL_REGISTRY["dev-fill"].supports_fill is True

    def test_dev_fill_guidance_is_30(self) -> None:
        """dev-fill default_guidance == 30.0.

        Why: Fill models need high guidance to stay coherent at masked boundaries.
             This critical value must match the registry default used by the generator.
        What: Asserts spec.default_guidance == 30.0.
        Test: assert MODEL_REGISTRY["dev-fill"].default_guidance == 30.0.
        """
        assert MODEL_REGISTRY["dev-fill"].default_guidance == 30.0

    def test_dev_fill_steps_is_50(self) -> None:
        """dev-fill default_steps == 50.

        Why: Fill requires more steps than t2i for quality inpainting blending.
        What: Asserts spec.default_steps == 50.
        Test: assert MODEL_REGISTRY["dev-fill"].default_steps == 50.
        """
        assert MODEL_REGISTRY["dev-fill"].default_steps == 50

    def test_dev_fill_supports_negative_prompt_false(self) -> None:
        """dev-fill does not accept negative_prompt in generate_image.

        Why: Flux1Fill.generate_image has no negative_prompt parameter; passing
             one would cause a TypeError in mflux.
        What: Asserts spec.supports_negative_prompt is False.
        Test: assert MODEL_REGISTRY["dev-fill"].supports_negative_prompt is False.
        """
        assert MODEL_REGISTRY["dev-fill"].supports_negative_prompt is False

    def test_dev_fill_kind_is_edit(self) -> None:
        """dev-fill has kind='edit' (requires --image).

        Why: edit kind triggers the CLI guard requiring --image source.
        What: Asserts spec.kind == "edit".
        Test: assert MODEL_REGISTRY["dev-fill"].kind == "edit".
        """
        assert MODEL_REGISTRY["dev-fill"].kind == "edit"

    def test_dev_fill_config_method(self) -> None:
        """dev-fill config_method is 'dev_fill'.

        Why: Generator calls ModelConfig.<config_method>() to get the right config.
        What: Asserts spec.config_method == "dev_fill".
        Test: assert MODEL_REGISTRY["dev-fill"].config_method == "dev_fill".
        """
        assert MODEL_REGISTRY["dev-fill"].config_method == "dev_fill"

    def test_non_fill_models_have_false_flag(self) -> None:
        """Models without Fill support have supports_fill=False.

        Why: Default must be False so existing models are unaffected.
        What: Checks dev, schnell, qwen, ideogram, dev-controlnet-canny;
              asserts all have supports_fill=False.
        Test: for model_name in (...): assert not supports_fill.
        """
        for model_name in ("dev", "schnell", "qwen", "zimage-turbo", "dev-controlnet-canny"):
            assert not MODEL_REGISTRY[model_name].supports_fill, (
                f"Expected {model_name!r} to have supports_fill=False"
            )


# ---------------------------------------------------------------------------
# 2. GenerationRequest.mask_path field
# ---------------------------------------------------------------------------


class TestMaskPathField:
    """mask_path accepts None and path strings."""

    def test_none_accepted(self) -> None:
        """None mask_path is accepted (default — no Fill mode).

        Why: Most requests are t2i; mask_path=None must not raise.
        What: Creates req with mask_path=None; asserts field is None.
        Test: assert req.mask_path is None.
        """
        req = _make_req(mask_path=None)
        assert req.mask_path is None

    def test_path_string_accepted(self) -> None:
        """A path string is accepted as mask_path.

        Why: Users pass filesystem paths as strings from the CLI.
        What: Creates req with mask_path="/path/to/mask.png"; asserts stored.
        Test: assert req.mask_path == "/path/to/mask.png".
        """
        req = _make_req(mask_path="/path/to/mask.png")
        assert req.mask_path == "/path/to/mask.png"


# ---------------------------------------------------------------------------
# 3. CLI guard (a): --mask on unsupported model → exit 1
# ---------------------------------------------------------------------------


class TestCliMaskModelGuard:
    """CLI rejects --mask on non-Fill models."""

    def test_mask_on_dev_exits_one(self, tmp_path: Path) -> None:
        """--mask on plain 'dev' model exits 1 with clear error.

        Why: 'dev' uses Flux1 not Flux1Fill — passing a mask causes a cryptic error.
        What: Invokes CLI with --model dev --mask mask.png; asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table",
                "--model",
                "dev",
                "--image",
                str(fake_src),
                "--mask",
                str(fake_mask),
            ],
        )
        assert result.exit_code == 1
        assert "Fill" in result.output or "fill" in result.output.lower()

    def test_mask_on_qwen_exits_one(self, tmp_path: Path) -> None:
        """--mask on 'qwen' exits 1 (not Fill-capable).

        Why: qwen is a t2i model with no Fill adapter.
        What: Invokes CLI with --model qwen --mask mask.png; exit 1.
        Test: assert result.exit_code == 1.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table",
                "--model",
                "qwen",
                "--image",
                str(fake_src),
                "--mask",
                str(fake_mask),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 4. CLI guard (b): dev-fill without --image → exit 1
# ---------------------------------------------------------------------------


class TestCliFillRequiresImage:
    """CLI rejects dev-fill without --image."""

    def test_dev_fill_without_image_exits_one(self, tmp_path: Path) -> None:
        """dev-fill without --image exits 1 with clear error.

        Why: Fill requires a source image to know what regions to preserve.
        What: Invokes CLI with --model dev-fill and --mask but no --image;
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table with a plant",
                "--model",
                "dev-fill",
                "--mask",
                str(fake_mask),
            ],
        )
        assert result.exit_code == 1
        assert "image" in result.output.lower()

    def test_dev_fill_without_image_or_mask_exits_one(self) -> None:
        """dev-fill with no --image and no --mask exits 1.

        Why: Both are required; guard must fire on any missing required input.
        What: Invokes CLI with --model dev-fill only; asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table with a plant",
                "--model",
                "dev-fill",
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 5. CLI guard (c): dev-fill without --mask → exit 1
# ---------------------------------------------------------------------------


class TestCliFillRequiresMask:
    """CLI rejects dev-fill without --mask."""

    def test_dev_fill_without_mask_exits_one(self, tmp_path: Path) -> None:
        """dev-fill without --mask exits 1 with clear error.

        Why: Flux1Fill.generate_image requires masked_image_path; without a CLI
             guard, mflux would raise an opaque TypeError.
        What: Invokes CLI with --model dev-fill --image src but no --mask;
              asserts exit_code == 1 and "mask" appears in output.
        Test: assert result.exit_code == 1; "mask" in result.output.lower().
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table with a plant",
                "--model",
                "dev-fill",
                "--image",
                str(fake_src),
            ],
        )
        assert result.exit_code == 1
        assert "mask" in result.output.lower()


# ---------------------------------------------------------------------------
# 6. CLI guard (d): --mask + --style-ref mutual exclusion → exit 1
# ---------------------------------------------------------------------------


class TestCliMaskStyleRefMutualExclusion:
    """--mask and --style-ref cannot be used together."""

    def test_mask_and_style_ref_exits_one(self, tmp_path: Path) -> None:
        """Combining --mask and --style-ref exits 1.

        Why: Fill (--mask) and Redux (--style-ref) are separate modes.
        What: Invokes CLI with both --mask and --style-ref; asserts exit 1.
        Test: assert result.exit_code == 1.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table",
                "--model",
                "dev-fill",
                "--image",
                str(fake_src),
                "--mask",
                str(fake_mask),
                "--style-ref",
                str(fake_ref),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 7. CLI guard (e): --mask + --control-image mutual exclusion → exit 1
# ---------------------------------------------------------------------------


class TestCliMaskControlImageMutualExclusion:
    """--mask and --control-image cannot be used together."""

    def test_mask_and_control_image_exits_one(self, tmp_path: Path) -> None:
        """Combining --mask and --control-image exits 1.

        Why: Fill (--mask) and ControlNet (--control-image) are separate modes.
        What: Invokes CLI with both --mask and --control-image; asserts exit 1.
        Test: assert result.exit_code == 1.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "replace the table",
                "--model",
                "dev-fill",
                "--image",
                str(fake_src),
                "--mask",
                str(fake_mask),
                "--control-image",
                str(fake_edge),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 8. CLI routing: dev-fill with --image + --mask exits 0
# ---------------------------------------------------------------------------


class TestCliFillRouting:
    """CLI routes --model dev-fill to FillImageGenerator and exits 0."""

    def test_dev_fill_with_image_and_mask_exits_zero(self, tmp_path: Path) -> None:
        """dev-fill with --image and --mask exits 0 (happy path).

        Why: Confirms the CLI-to-Fill wiring is correct for the primary route.
        What: Patches FillImageGenerator; invokes CLI with --model dev-fill
              --image src.png --mask mask.png; asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_fill = MagicMock()
        mock_fill.generate.return_value = fake_result

        with (
            patch("xgen.dispatch.FillImageGenerator", return_value=mock_fill),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "replace the worn carpet with hardwood floor",
                    "--model",
                    "dev-fill",
                    "--image",
                    str(fake_src),
                    "--mask",
                    str(fake_mask),
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"


# ---------------------------------------------------------------------------
# 9. CLI routing: image_path and mask_path forwarded to GenerationRequest
# ---------------------------------------------------------------------------


class TestCliFillFieldForwarding:
    """CLI correctly forwards image_path and mask_path to the request."""

    def test_image_and_mask_forwarded_to_request(self, tmp_path: Path) -> None:
        """--image and --mask paths are forwarded to GenerationRequest.

        Why: Confirms the data pipeline from CLI flags to GenerationRequest is
             wired correctly — both image_path and mask_path must reach the generator.
        What: Captures the GenerationRequest passed to the mock generator;
              asserts req.image_path == str(fake_src) and req.mask_path == str(fake_mask).
        Test: assert captured_req.image_path == str(fake_src).
              assert captured_req.mask_path == str(fake_mask).
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_fill = MagicMock()
        captured_reqs: list[GenerationRequest] = []

        def capture_generate(
            req: GenerationRequest, progress_cb: Callable[[float], None] | None = None
        ) -> Any:
            captured_reqs.append(req)
            return fake_result

        mock_fill.generate.side_effect = capture_generate

        with (
            patch("xgen.dispatch.FillImageGenerator", return_value=mock_fill),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "replace the carpet",
                    "--model",
                    "dev-fill",
                    "--image",
                    str(fake_src),
                    "--mask",
                    str(fake_mask),
                ],
            )

        assert len(captured_reqs) == 1
        assert captured_reqs[0].image_path == str(fake_src)
        assert captured_reqs[0].mask_path == str(fake_mask)


# ---------------------------------------------------------------------------
# 10. FillImageGenerator.generate() — mocked Flux1Fill
# ---------------------------------------------------------------------------


class TestFillGeneratorGenerate:
    """FillImageGenerator calls mocked Flux1Fill with confirmed kwargs."""

    def test_generate_calls_fill_with_image_and_mask(self, tmp_path: Path) -> None:
        """generate() passes image_path and masked_image_path to Flux1Fill.generate_image.

        Why: Confirms the confirmed mflux kwarg names (image_path, masked_image_path)
             are used correctly — not control_image or similar.
        What: Calls FillImageGenerator.generate() with image_path and mask_path set;
              asserts mock was called with image_path=<src> and
              masked_image_path=<mask>.
        Test: assert call_kwargs["image_path"] == src_path.
              assert call_kwargs["masked_image_path"] == mask_path.
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, mock_fill_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="replace the worn carpet with hardwood floor",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=42,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T0")

        with patch.dict("sys.modules", _patch_modules(mock_fill_cls, mock_model_config)):
            result = gen.generate(req)

        assert result.path.exists()
        call_kwargs = mock_fill_instance.generate_image.call_args.kwargs
        assert call_kwargs["image_path"] == "/tmp/source.png"
        assert call_kwargs["masked_image_path"] == "/tmp/mask.png"
        assert call_kwargs["seed"] == 42

    def test_generate_passes_scheduler_linear(self, tmp_path: Path) -> None:
        """generate() always passes scheduler="linear" to Flux1Fill.

        Why: Flux1Fill in mflux 0.18.0 requires scheduler="linear".
        What: Calls generate(); asserts scheduler="linear" in call kwargs.
        Test: assert call_kwargs["scheduler"] == "linear".
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, mock_fill_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=1,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T1")

        with patch.dict("sys.modules", _patch_modules(mock_fill_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_fill_instance.generate_image.call_args.kwargs
        assert call_kwargs["scheduler"] == "linear"

    def test_generate_no_negative_prompt_passed(self, tmp_path: Path) -> None:
        """generate() does NOT pass negative_prompt to Flux1Fill.

        Why: Flux1Fill.generate_image has no negative_prompt parameter.
        What: Calls generate(); asserts "negative_prompt" not in call kwargs.
        Test: assert "negative_prompt" not in call_kwargs.
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, mock_fill_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=1,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T2")

        with patch.dict("sys.modules", _patch_modules(mock_fill_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_fill_instance.generate_image.call_args.kwargs
        assert "negative_prompt" not in call_kwargs

    def test_generate_passes_guidance_30(self, tmp_path: Path) -> None:
        """generate() passes the registry default guidance=30.0 to Flux1Fill.

        Why: dev-fill default_guidance=30.0; the CLI resolves this from the
             registry and passes it via GenerationRequest.guidance.  Confirms
             the critical guidance value flows through to generate_image.
        What: Calls generate() with guidance=30.0 (as resolved by CLI);
              asserts guidance=30.0 in call kwargs.
        Test: assert call_kwargs["guidance"] == 30.0.
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, mock_fill_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            guidance=30.0,
            seed=1,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T3")

        with patch.dict("sys.modules", _patch_modules(mock_fill_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_fill_instance.generate_image.call_args.kwargs
        assert call_kwargs["guidance"] == 30.0

    def test_generate_uses_correct_model_config(self, tmp_path: Path) -> None:
        """generate() passes ModelConfig.dev_fill() as model_config kwarg.

        Why: Flux1Fill requires the dedicated Fill ModelConfig which loads
             the Fill weights alongside the dev base.  Using ModelConfig.dev()
             would fail at model init.
        What: Calls generate() with model="dev-fill"; asserts the return value
              of mock_model_config.dev_fill() was passed as model_config=.
        Test: assert mock_fill_cls.call_args.kwargs["model_config"] is
              mock_model_config.dev_fill.return_value.
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, _, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=1,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T4")

        with patch.dict("sys.modules", _patch_modules(mock_fill_cls, mock_model_config)):
            gen.generate(req)

        assert (
            mock_fill_cls.call_args.kwargs["model_config"]
            is mock_model_config.dev_fill.return_value
        )


# ---------------------------------------------------------------------------
# 11. JSON sidecar — Fill provenance
# ---------------------------------------------------------------------------


class TestFillSidecar:
    """JSON sidecar records Fill provenance when metadata=True."""

    def test_sidecar_has_fill_provenance(self, tmp_path: Path) -> None:
        """JSON sidecar contains fill.image_path and fill.mask_path.

        Why: Provenance tracking lets users reproduce or audit Fill runs.
        What: Calls generate() with metadata=True; reads the sidecar; asserts
              sidecar["fill"]["image_path"] and sidecar["fill"]["mask_path"] are present.
        Test: assert sidecar["fill"]["image_path"] == "/tmp/source.png".
              assert sidecar["fill"]["mask_path"] == "/tmp/mask.png".
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_fill_cls, mock_model_config)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=42,
            metadata=True,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T5")

        with patch.dict("sys.modules", patch_mods):
            result = gen.generate(req)

        sidecar = result.path.with_suffix(".json")
        assert sidecar.exists(), "JSON sidecar was not written"
        meta = json.loads(sidecar.read_text())
        assert "fill" in meta, "fill key missing from sidecar"
        assert meta["fill"]["image_path"] == "/tmp/source.png"
        assert meta["fill"]["mask_path"] == "/tmp/mask.png"

    def test_sidecar_no_metadata_not_written(self, tmp_path: Path) -> None:
        """JSON sidecar is NOT written when metadata=False.

        Why: Users can suppress sidecars (--no-metadata); respecting this
             prevents unwanted file I/O.
        What: Calls generate() with metadata=False; asserts no .json sidecar.
        Test: assert not result.path.with_suffix(".json").exists().
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_fill_cls, mock_model_config)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=5,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "T6")

        with patch.dict("sys.modules", patch_mods):
            result = gen.generate(req)

        assert not result.path.with_suffix(".json").exists()


# ---------------------------------------------------------------------------
# 12. ValueError when image_path or mask_path is None/empty
# ---------------------------------------------------------------------------


class TestFillGeneratorValidation:
    """FillImageGenerator.generate() raises ValueError for missing required fields."""

    def test_none_image_path_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with image_path=None raises ValueError.

        Why: FillImageGenerator must not silently fall back when source is absent.
        What: Calls generate() with image_path=None; expects ValueError.
        Test: pytest.raises(ValueError, match="source image").
        """
        from xgen.generators.fill import FillImageGenerator

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path=None,
            mask_path="/tmp/mask.png",
            seed=1,
            metadata=False,
        )
        gen = FillImageGenerator()
        with pytest.raises(ValueError, match="source image"):
            gen.generate(req)

    def test_none_mask_path_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with mask_path=None raises ValueError.

        Why: FillImageGenerator must not call mflux without a mask — mflux would
             raise a cryptic error inside the fill forward pass.
        What: Calls generate() with mask_path=None; expects ValueError.
        Test: pytest.raises(ValueError, match="mask").
        """
        from xgen.generators.fill import FillImageGenerator

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path=None,
            seed=1,
            metadata=False,
        )
        gen = FillImageGenerator()
        with pytest.raises(ValueError, match="mask"):
            gen.generate(req)


# ---------------------------------------------------------------------------
# 13. Low-RAM eviction
# ---------------------------------------------------------------------------


class TestFillLowRam:
    """FillImageGenerator evicts the model after each generation in low-RAM mode."""

    def test_low_ram_calls_unload(self, tmp_path: Path) -> None:
        """generate() calls unload() after generation when low_ram=True.

        Why: low_ram mode must evict Flux1Fill weights (~34 GB) after each call
             so subsequent apps can reclaim GPU memory.
        What: Configures FillImageGenerator with low_ram config; calls generate();
              asserts _model_cache is empty afterwards.
        Test: assert gen._model_cache == {} after generate().
        """
        from xgen.config import AppConfig
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_fill_cls, mock_model_config)

        cfg = AppConfig()
        cfg_low = cfg.model_copy(update={"low_ram": True})

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=1,
            metadata=False,
        )

        gen = FillImageGenerator(config=cfg_low, _now_tag_fn=lambda: "TLR")

        with patch.dict("sys.modules", patch_mods):
            gen.generate(req)

        assert gen._model_cache == {}


# ---------------------------------------------------------------------------
# 14. Model cache hit
# ---------------------------------------------------------------------------


class TestFillCacheHit:
    """FillImageGenerator reuses cached model on repeated calls."""

    def test_second_call_does_not_reload_model(self, tmp_path: Path) -> None:
        """Second generate() call with same params reuses the cached Flux1Fill.

        Why: Reloading ~34 GB weights on each call would be prohibitively slow.
        What: Calls generate() twice; asserts Flux1Fill constructor called once.
        Test: assert mock_fill_cls.call_count == 1.
        """
        from xgen.generators.fill import FillImageGenerator

        mock_fill_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_fill_cls, mock_model_config)

        req = GenerationRequest(
            prompt="replace the carpet",
            output_dir=tmp_path,
            model="dev-fill",
            image_path="/tmp/source.png",
            mask_path="/tmp/mask.png",
            seed=1,
            metadata=False,
        )

        gen = FillImageGenerator(_now_tag_fn=lambda: "TC")

        with patch.dict("sys.modules", patch_mods):
            gen.generate(req)
            gen.generate(req)

        assert mock_fill_cls.call_count == 1


# ---------------------------------------------------------------------------
# 15. DISPATCH ORDER: is_fill wins over is_img2img (MFluxImageGenerator)
# ---------------------------------------------------------------------------


class TestDispatchOrderFillBeforeImgImg:
    """is_fill dispatch wins over MFluxImageGenerator even when --strength is given.

    Why: CRITICAL correctness requirement — Fill and img2img both key on --image.
         Wrong dispatch order silently routes Fill to MFluxImageGenerator, which
         lacks the mask/fill adapter and would produce an incoherent generation.
    What: Provides --image, --mask, and --strength together with --model dev-fill.
          Asserts FillImageGenerator is instantiated and MFluxImageGenerator is not.
    """

    def test_fill_wins_over_img2img_when_strength_given(self, tmp_path: Path) -> None:
        """is_fill takes priority over the MFluxImageGenerator path when --strength is given.

        Why: dev-fill sets is_fill=True (mask + supports_fill); the dispatch order
             must route to FillImageGenerator regardless of --strength being present.
             This test proves the dispatch order is correct — if it were reversed
             (MFluxImageGenerator first), --strength would accidentally bypass Fill.
        What: Patches FillImageGenerator AND MFluxImageGenerator; invokes the CLI
              with --model dev-fill --image src.png --mask mask.png --strength 0.5;
              asserts FillImageGenerator.generate was called and MFluxImageGenerator
              was not instantiated at all.
        Test: assert mock_fill_gen.generate.called.
              assert not mock_mflux_gen_cls.called.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_fill_gen = MagicMock()
        mock_fill_gen.generate.return_value = fake_result
        mock_fill_cls = MagicMock(return_value=mock_fill_gen)

        mock_mflux_gen_cls = MagicMock()

        with (
            patch("xgen.dispatch.FillImageGenerator", mock_fill_cls),
            patch("xgen.dispatch.MFluxImageGenerator", mock_mflux_gen_cls),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "replace the worn carpet with hardwood floor",
                    "--model",
                    "dev-fill",
                    "--image",
                    str(fake_src),
                    "--mask",
                    str(fake_mask),
                    "--strength",
                    "0.5",
                ],
            )

        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"
        assert mock_fill_gen.generate.called, "FillImageGenerator.generate was not called"
        assert not mock_mflux_gen_cls.called, "MFluxImageGenerator was incorrectly instantiated"


# ---------------------------------------------------------------------------
# 16. Integration smoke (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_dev_fill_real_generation(tmp_path: Path) -> None:
    """Real Fill inpainting generation with dev-fill model.

    Why: Confirms the end-to-end Fill pipeline produces a valid PNG when
         run against actual Flux1Fill weights.
    What: Creates a tiny solid-colour source image and a white mask; invokes
          xgen image with --model dev-fill --image src --mask mask --width 128
          --height 128 --steps 2; asserts exit_code == 0 and PNG exists.
         Requires FLUX.1-Fill-dev weights (~34 GB).
    Test: result.exit_code == 0; len(generated_pngs) >= 1.
    """
    from PIL import Image as PILImage

    src = tmp_path / "source.png"
    PILImage.new("RGB", (128, 128), color=(120, 80, 60)).save(src)
    mask = tmp_path / "mask.png"
    PILImage.new("L", (128, 128), color=255).save(mask)  # all white = full regenerate

    result = runner.invoke(
        app,
        [
            "image",
            "a modern hardwood floor replacing the worn carpet",
            "--model",
            "dev-fill",
            "--image",
            str(src),
            "--mask",
            str(mask),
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
    generated = [p for p in png_files if p not in (src, mask)]
    assert generated, "No PNG was generated"
