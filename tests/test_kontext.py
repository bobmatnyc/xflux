"""Unit tests for FLUX Kontext instruction-edit mode.

All tests are OFFLINE — no model downloads, no network, no real mflux.
Flux1Kontext and ModelConfig are monkeypatched via sys.modules.

Coverage:
  1. Registry: dev-kontext registered with correct flags (guidance=2.5, steps=28).
  2. CLI guard (a): dev-kontext without --image → exit 1.
  3. CLI guard (b): is_kontext + --mask → exit 1.
  4. CLI guard (c): is_kontext + --style-ref → exit 1.
  5. CLI guard (d): is_kontext + --control-image → exit 1.
  6. CLI routing: dev-kontext with --image exits 0.
  7. CLI routing: image_path forwarded to GenerationRequest.
  8. DISPATCH ORDER: is_kontext wins over is_img2img when image_strength also set.
  9. KontextImageGenerator.generate(): mocked Flux1Kontext called with confirmed
     kwargs (image_path, no negative_prompt, no mask, scheduler="linear").
 10. JSON sidecar records "kontext" provenance block.
 11. KontextImageGenerator raises ValueError when image_path is None.
 12. KontextImageGenerator low_ram eviction calls unload().
 13. KontextImageGenerator model cache hit (second call reuses same instance).
 14. Integration smoke: real dev-kontext render (skipped by default).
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
    """Return a minimal GenerationRequest with Kontext fields; override via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "make the sky purple and stormy",
        "output_dir": Path("/tmp/xgen-kontext-test"),
        "metadata": False,
        "model": "dev-kontext",
        "image_path": "/tmp/source.png",
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_fake_result(tmp_path: Path) -> Any:
    """Return a fake ImageResult for mocking KontextImageGenerator."""
    from xgen.models import ImageResult

    fake_png = tmp_path / "out.png"
    fake_png.write_bytes(b"FAKEPNG")
    return ImageResult(
        path=fake_png,
        prompt="stub",
        seed=1,
        model="dev-kontext",
        steps=28,
        guidance=2.5,
        width=64,
        height=64,
    )


def _make_mock_modules(tmp_path: Path) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build mock Flux1Kontext class, instance, and ModelConfig.

    Why: Provides reusable mock infrastructure so individual tests focus on
         assertions rather than boilerplate.
    What: Creates a fake PIL image that saves to tmp_path, wires a mock
          Flux1Kontext returning a GeneratedImage-like mock (has .image attr),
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

    mock_kontext_instance = MagicMock()
    mock_kontext_instance.generate_image.return_value = fake_generated_image
    mock_kontext_cls = MagicMock(return_value=mock_kontext_instance)

    mock_model_config = MagicMock()
    mock_model_config.dev_kontext.return_value = MagicMock()

    return mock_kontext_cls, mock_kontext_instance, mock_model_config


def _patch_modules(
    mock_kontext_cls: MagicMock,
    mock_model_config: MagicMock,
) -> dict[str, Any]:
    """Return a sys.modules patch dict for mflux Kontext imports.

    Why: Avoids real mflux import so tests run offline on any platform.
    What: Maps the confirmed import paths to mocks that intercept lazy imports
          inside KontextImageGenerator.generate().
    Test: Used internally by test methods.
    """
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.kontext": MagicMock(),
        "mflux.models.flux.variants.kontext.flux_kontext": MagicMock(Flux1Kontext=mock_kontext_cls),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
    }


# ---------------------------------------------------------------------------
# 1. Registry: dev-kontext registered with correct flags
# ---------------------------------------------------------------------------


class TestRegistryKontextEntry:
    """dev-kontext is registered with correct flags, guidance, and steps."""

    def test_dev_kontext_in_registry(self) -> None:
        """dev-kontext is present in MODEL_REGISTRY.

        Why: Registry is the single source of truth; missing entry means CLI
             cannot route --model dev-kontext.
        What: Asserts key "dev-kontext" exists in MODEL_REGISTRY.
        Test: assert "dev-kontext" in MODEL_REGISTRY.
        """
        assert "dev-kontext" in MODEL_REGISTRY

    def test_dev_kontext_supports_kontext(self) -> None:
        """dev-kontext has supports_kontext=True.

        Why: The CLI dispatch and guard both key on this flag.
        What: Asserts spec.supports_kontext is True.
        Test: assert MODEL_REGISTRY["dev-kontext"].supports_kontext is True.
        """
        assert MODEL_REGISTRY["dev-kontext"].supports_kontext is True

    def test_dev_kontext_guidance_is_2_5(self) -> None:
        """dev-kontext default_guidance == 2.5.

        Why: Lower guidance (2.5) suits instruction-following edits that should
             not deviate too far from the source image.  This critical value must
             match the registry default used by the generator.
        What: Asserts spec.default_guidance == 2.5.
        Test: assert MODEL_REGISTRY["dev-kontext"].default_guidance == 2.5.
        """
        assert MODEL_REGISTRY["dev-kontext"].default_guidance == 2.5

    def test_dev_kontext_steps_is_28(self) -> None:
        """dev-kontext default_steps == 28.

        Why: 28 steps is the recommended default for Kontext quality edits.
        What: Asserts spec.default_steps == 28.
        Test: assert MODEL_REGISTRY["dev-kontext"].default_steps == 28.
        """
        assert MODEL_REGISTRY["dev-kontext"].default_steps == 28

    def test_dev_kontext_supports_negative_prompt_false(self) -> None:
        """dev-kontext does not accept negative_prompt in generate_image.

        Why: Flux1Kontext.generate_image has no negative_prompt parameter.
        What: Asserts spec.supports_negative_prompt is False.
        Test: assert MODEL_REGISTRY["dev-kontext"].supports_negative_prompt is False.
        """
        assert MODEL_REGISTRY["dev-kontext"].supports_negative_prompt is False

    def test_dev_kontext_kind_is_edit(self) -> None:
        """dev-kontext has kind='edit' (requires --image).

        Why: edit kind triggers the CLI guard requiring --image source.
        What: Asserts spec.kind == "edit".
        Test: assert MODEL_REGISTRY["dev-kontext"].kind == "edit".
        """
        assert MODEL_REGISTRY["dev-kontext"].kind == "edit"

    def test_dev_kontext_config_method(self) -> None:
        """dev-kontext config_method is 'dev_kontext'.

        Why: Generator calls ModelConfig.<config_method>() to get the right config.
        What: Asserts spec.config_method == "dev_kontext".
        Test: assert MODEL_REGISTRY["dev-kontext"].config_method == "dev_kontext".
        """
        assert MODEL_REGISTRY["dev-kontext"].config_method == "dev_kontext"

    def test_dev_kontext_supports_fill_false(self) -> None:
        """dev-kontext has supports_fill=False.

        Why: Kontext is not a Fill model; the guard checks this flag.
        What: Asserts spec.supports_fill is False.
        Test: assert MODEL_REGISTRY["dev-kontext"].supports_fill is False.
        """
        assert MODEL_REGISTRY["dev-kontext"].supports_fill is False

    def test_non_kontext_models_have_false_flag(self) -> None:
        """Models without Kontext support have supports_kontext=False.

        Why: Default must be False so existing models are unaffected.
        What: Checks dev, schnell, qwen, ideogram, dev-fill;
              asserts all have supports_kontext=False.
        Test: for model_name in (...): assert not supports_kontext.
        """
        for model_name in ("dev", "schnell", "qwen", "zimage-turbo", "dev-fill"):
            assert not MODEL_REGISTRY[model_name].supports_kontext, (
                f"Expected {model_name!r} to have supports_kontext=False"
            )


# ---------------------------------------------------------------------------
# 2. CLI guard (a): dev-kontext without --image → exit 1
# ---------------------------------------------------------------------------


class TestCliKontextRequiresImage:
    """CLI rejects dev-kontext without --image."""

    def test_dev_kontext_without_image_exits_one(self) -> None:
        """dev-kontext without --image exits 1 with clear error.

        Why: Flux1Kontext cannot edit a source image that was not provided.
        What: Invokes CLI with --model dev-kontext (no --image);
              asserts exit_code == 1 and "image" appears in output.
        Test: assert result.exit_code == 1; "image" in result.output.lower().
        """
        result = runner.invoke(
            app,
            [
                "image",
                "make the sky purple",
                "--model",
                "dev-kontext",
            ],
        )
        assert result.exit_code == 1
        assert "image" in result.output.lower()


# ---------------------------------------------------------------------------
# 3. CLI guard (b): is_kontext + --mask → exit 1
# ---------------------------------------------------------------------------


class TestCliKontextMaskMutualExclusion:
    """CLI rejects dev-kontext with --mask (use dev-fill for inpainting)."""

    def test_kontext_with_mask_exits_one(self, tmp_path: Path) -> None:
        """dev-kontext with --mask exits 1 with clear error.

        Why: Kontext uses no mask; user may have confused Kontext with Fill.
        What: Invokes CLI with --model dev-kontext --image src --mask mask;
              asserts exit_code == 1 and message mentions dev-fill.
        Test: assert result.exit_code == 1; "dev-fill" in result.output.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_mask = tmp_path / "mask.png"
        fake_mask.write_bytes(b"MASKPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "make the sky purple",
                "--model",
                "dev-kontext",
                "--image",
                str(fake_src),
                "--mask",
                str(fake_mask),
            ],
        )
        assert result.exit_code == 1
        assert "dev-fill" in result.output


# ---------------------------------------------------------------------------
# 4. CLI guard (c): is_kontext + --style-ref → exit 1
# ---------------------------------------------------------------------------


class TestCliKontextStyleRefMutualExclusion:
    """CLI rejects dev-kontext with --style-ref."""

    def test_kontext_with_style_ref_exits_one(self, tmp_path: Path) -> None:
        """dev-kontext with --style-ref exits 1.

        Why: Kontext and Redux (--style-ref) are separate modes.
        What: Invokes CLI with --model dev-kontext --image src --style-ref ref;
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "make the sky purple",
                "--model",
                "dev-kontext",
                "--image",
                str(fake_src),
                "--style-ref",
                str(fake_ref),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 5. CLI guard (d): is_kontext + --control-image → exit 1
# ---------------------------------------------------------------------------


class TestCliKontextControlImageMutualExclusion:
    """CLI rejects dev-kontext with --control-image."""

    def test_kontext_with_control_image_exits_one(self, tmp_path: Path) -> None:
        """dev-kontext with --control-image exits 1.

        Why: Kontext and ControlNet (--control-image) are separate modes.
        What: Invokes CLI with --model dev-kontext --image src --control-image edge;
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "make the sky purple",
                "--model",
                "dev-kontext",
                "--image",
                str(fake_src),
                "--control-image",
                str(fake_edge),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 6. CLI routing: dev-kontext with --image exits 0
# ---------------------------------------------------------------------------


class TestCliKontextRouting:
    """CLI routes --model dev-kontext to KontextImageGenerator and exits 0."""

    def test_dev_kontext_with_image_exits_zero(self, tmp_path: Path) -> None:
        """dev-kontext with --image exits 0 (happy path).

        Why: Confirms the CLI-to-Kontext wiring is correct for the primary route.
        What: Patches KontextImageGenerator; invokes CLI with --model dev-kontext
              --image src.png; asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_kontext = MagicMock()
        mock_kontext.generate.return_value = fake_result

        with (
            patch("xgen.dispatch.KontextImageGenerator", return_value=mock_kontext),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "make the sky purple and stormy",
                    "--model",
                    "dev-kontext",
                    "--image",
                    str(fake_src),
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"


# ---------------------------------------------------------------------------
# 7. CLI routing: image_path forwarded to GenerationRequest
# ---------------------------------------------------------------------------


class TestCliKontextFieldForwarding:
    """CLI correctly forwards image_path to the request."""

    def test_image_path_forwarded_to_request(self, tmp_path: Path) -> None:
        """--image path is forwarded to GenerationRequest.image_path.

        Why: Confirms the data pipeline from CLI flag to GenerationRequest is
             wired correctly — the generator must receive the actual source path.
        What: Captures the GenerationRequest passed to the mock generator;
              asserts req.image_path == str(fake_src).
        Test: assert captured_req.image_path == str(fake_src).
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_kontext = MagicMock()
        captured_reqs: list[GenerationRequest] = []

        def capture_generate(
            req: GenerationRequest, progress_cb: Callable[[float], None] | None = None
        ) -> Any:
            captured_reqs.append(req)
            return fake_result

        mock_kontext.generate.side_effect = capture_generate

        with (
            patch("xgen.dispatch.KontextImageGenerator", return_value=mock_kontext),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "make the sky purple",
                    "--model",
                    "dev-kontext",
                    "--image",
                    str(fake_src),
                ],
            )

        assert len(captured_reqs) == 1
        assert captured_reqs[0].image_path == str(fake_src)


# ---------------------------------------------------------------------------
# 8. DISPATCH ORDER: is_kontext wins over is_img2img
# ---------------------------------------------------------------------------


class TestDispatchOrderKontextBeforeImgImg:
    """is_kontext dispatch wins over is_img2img (MFluxImageGenerator) when both --image
    and --strength are provided with a kontext model.

    Why: CRITICAL correctness requirement — both kontext and img2img key on --image.
         Wrong dispatch order silently routes kontext to MFluxImageGenerator.
    What: Provides --image and --strength together with --model dev-kontext.
          Asserts KontextImageGenerator is called (not MFluxImageGenerator).
    """

    def test_kontext_wins_over_img2img_when_strength_given(self, tmp_path: Path) -> None:
        """is_kontext takes priority over img2img when --strength is also provided.

        Why: dev-kontext has kind="edit", so the t2i guard (strength required for
             t2i with --image) does not trigger. But even if --strength is passed,
             the dispatch must route to KontextImageGenerator, not to MFluxImageGenerator.
             This test proves the dispatch order is correct.
        What: Patches KontextImageGenerator AND MFluxImageGenerator; invokes with
              --model dev-kontext --image src --strength 0.8; asserts
              KontextImageGenerator.generate was called and MFluxImageGenerator was
              not instantiated.
        Test: assert mock_kontext_gen.generate.called.
              assert not mock_mflux_gen_cls.called.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_kontext_gen = MagicMock()
        mock_kontext_gen.generate.return_value = fake_result
        mock_kontext_cls = MagicMock(return_value=mock_kontext_gen)

        mock_mflux_gen_cls = MagicMock()

        with (
            patch("xgen.dispatch.KontextImageGenerator", mock_kontext_cls),
            patch("xgen.dispatch.MFluxImageGenerator", mock_mflux_gen_cls),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "make the sky purple",
                    "--model",
                    "dev-kontext",
                    "--image",
                    str(fake_src),
                    "--strength",
                    "0.8",
                ],
            )

        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"
        assert mock_kontext_gen.generate.called, "KontextImageGenerator.generate was not called"
        assert not mock_mflux_gen_cls.called, "MFluxImageGenerator was incorrectly instantiated"

    def test_kontext_does_not_route_to_mflux_on_happy_path(self, tmp_path: Path) -> None:
        """dev-kontext routes to KontextImageGenerator (not MFluxImageGenerator).

        Why: Additional dispatch-order proof — the happy path (no --strength)
             must also not fall through to MFluxImageGenerator.
        What: Patches both generators; invokes with --model dev-kontext --image src;
              asserts KontextImageGenerator called, MFluxImageGenerator not.
        Test: assert mock_kontext_gen.generate.called.
              assert not mock_mflux_gen_cls.called.
        """
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_kontext_gen = MagicMock()
        mock_kontext_gen.generate.return_value = fake_result
        mock_kontext_cls = MagicMock(return_value=mock_kontext_gen)

        mock_mflux_gen_cls = MagicMock()

        with (
            patch("xgen.dispatch.KontextImageGenerator", mock_kontext_cls),
            patch("xgen.dispatch.MFluxImageGenerator", mock_mflux_gen_cls),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "make the sky purple",
                    "--model",
                    "dev-kontext",
                    "--image",
                    str(fake_src),
                ],
            )

        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"
        assert mock_kontext_gen.generate.called, "KontextImageGenerator.generate was not called"
        assert not mock_mflux_gen_cls.called, "MFluxImageGenerator was incorrectly instantiated"


# ---------------------------------------------------------------------------
# 9. KontextImageGenerator.generate() — mocked Flux1Kontext
# ---------------------------------------------------------------------------


class TestKontextGeneratorGenerate:
    """KontextImageGenerator calls mocked Flux1Kontext with confirmed kwargs."""

    def test_generate_calls_kontext_with_image_path(self, tmp_path: Path) -> None:
        """generate() passes image_path to Flux1Kontext.generate_image.

        Why: Confirms the confirmed mflux kwarg name (image_path) is used.
        What: Calls KontextImageGenerator.generate() with image_path set;
              asserts mock received image_path="/tmp/source.png".
        Test: assert call_kwargs["image_path"] == "/tmp/source.png".
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, mock_kontext_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=42,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T0")

        with patch.dict("sys.modules", _patch_modules(mock_kontext_cls, mock_model_config)):
            result = gen.generate(req)

        assert result.path.exists()
        call_kwargs = mock_kontext_instance.generate_image.call_args.kwargs
        assert call_kwargs["image_path"] == "/tmp/source.png"
        assert call_kwargs["seed"] == 42

    def test_generate_passes_scheduler_linear(self, tmp_path: Path) -> None:
        """generate() always passes scheduler="linear" to Flux1Kontext.

        Why: Flux1Kontext in mflux 0.18.0 requires scheduler="linear".
        What: Calls generate(); asserts scheduler="linear" in call kwargs.
        Test: assert call_kwargs["scheduler"] == "linear".
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, mock_kontext_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T1")

        with patch.dict("sys.modules", _patch_modules(mock_kontext_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_kontext_instance.generate_image.call_args.kwargs
        assert call_kwargs["scheduler"] == "linear"

    def test_generate_no_negative_prompt_passed(self, tmp_path: Path) -> None:
        """generate() does NOT pass negative_prompt to Flux1Kontext.

        Why: Flux1Kontext.generate_image has no negative_prompt parameter.
        What: Calls generate(); asserts "negative_prompt" not in call kwargs.
        Test: assert "negative_prompt" not in call_kwargs.
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, mock_kontext_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T2")

        with patch.dict("sys.modules", _patch_modules(mock_kontext_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_kontext_instance.generate_image.call_args.kwargs
        assert "negative_prompt" not in call_kwargs

    def test_generate_no_mask_passed(self, tmp_path: Path) -> None:
        """generate() does NOT pass any mask kwarg to Flux1Kontext.

        Why: Flux1Kontext.generate_image has no mask parameter (unlike Flux1Fill).
        What: Calls generate(); asserts no mask-related key in call kwargs.
        Test: assert "masked_image_path" not in call_kwargs.
              assert "mask_path" not in call_kwargs.
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, mock_kontext_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T3")

        with patch.dict("sys.modules", _patch_modules(mock_kontext_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_kontext_instance.generate_image.call_args.kwargs
        assert "masked_image_path" not in call_kwargs
        assert "mask_path" not in call_kwargs
        assert "mask" not in call_kwargs

    def test_generate_passes_guidance_2_5(self, tmp_path: Path) -> None:
        """generate() passes the registry default guidance=2.5.

        Why: dev-kontext default_guidance=2.5; the CLI resolves this from the
             registry.  Confirms the critical guidance value flows through.
        What: Calls generate() with guidance=2.5; asserts guidance=2.5 in call.
        Test: assert call_kwargs["guidance"] == 2.5.
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, mock_kontext_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            guidance=2.5,
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T4")

        with patch.dict("sys.modules", _patch_modules(mock_kontext_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_kontext_instance.generate_image.call_args.kwargs
        assert call_kwargs["guidance"] == 2.5

    def test_generate_uses_correct_model_config(self, tmp_path: Path) -> None:
        """generate() passes ModelConfig.dev_kontext() as model_config kwarg.

        Why: Flux1Kontext requires the dedicated Kontext ModelConfig.
        What: Calls generate() with model="dev-kontext"; asserts return value
              of mock_model_config.dev_kontext() was passed as model_config=.
        Test: assert mock_kontext_cls.call_args.kwargs["model_config"] is
              mock_model_config.dev_kontext.return_value.
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, _, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T5")

        with patch.dict("sys.modules", _patch_modules(mock_kontext_cls, mock_model_config)):
            gen.generate(req)

        assert (
            mock_kontext_cls.call_args.kwargs["model_config"]
            is mock_model_config.dev_kontext.return_value
        )


# ---------------------------------------------------------------------------
# 10. JSON sidecar — Kontext provenance
# ---------------------------------------------------------------------------


class TestKontextSidecar:
    """JSON sidecar records Kontext provenance when metadata=True."""

    def test_sidecar_has_kontext_provenance(self, tmp_path: Path) -> None:
        """JSON sidecar contains kontext.image_path and kontext.image_strength.

        Why: Provenance tracking lets users reproduce or audit Kontext runs.
        What: Calls generate() with metadata=True; reads the sidecar; asserts
              sidecar["kontext"]["image_path"] is present.
        Test: assert sidecar["kontext"]["image_path"] == "/tmp/source.png".
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_kontext_cls, mock_model_config)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=42,
            metadata=True,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T6")

        with patch.dict("sys.modules", patch_mods):
            result = gen.generate(req)

        sidecar = result.path.with_suffix(".json")
        assert sidecar.exists(), "JSON sidecar was not written"
        meta = json.loads(sidecar.read_text())
        assert "kontext" in meta, "kontext key missing from sidecar"
        assert meta["kontext"]["image_path"] == "/tmp/source.png"

    def test_sidecar_no_metadata_not_written(self, tmp_path: Path) -> None:
        """JSON sidecar is NOT written when metadata=False.

        Why: Users can suppress sidecars (--no-metadata).
        What: Calls generate() with metadata=False; asserts no .json sidecar.
        Test: assert not result.path.with_suffix(".json").exists().
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_kontext_cls, mock_model_config)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=5,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "T7")

        with patch.dict("sys.modules", patch_mods):
            result = gen.generate(req)

        assert not result.path.with_suffix(".json").exists()


# ---------------------------------------------------------------------------
# 11. ValueError when image_path is None
# ---------------------------------------------------------------------------


class TestKontextGeneratorValidation:
    """KontextImageGenerator.generate() raises ValueError for missing image_path."""

    def test_none_image_path_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with image_path=None raises ValueError.

        Why: KontextImageGenerator must not silently call the API without a source.
        What: Calls generate() with image_path=None; expects ValueError.
        Test: pytest.raises(ValueError, match="source image").
        """
        from xgen.generators.kontext import KontextImageGenerator

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path=None,
            seed=1,
            metadata=False,
        )
        gen = KontextImageGenerator()
        with pytest.raises(ValueError, match="source image"):
            gen.generate(req)


# ---------------------------------------------------------------------------
# 12. Low-RAM eviction
# ---------------------------------------------------------------------------


class TestKontextLowRam:
    """KontextImageGenerator evicts the model after each generation in low-RAM mode."""

    def test_low_ram_calls_unload(self, tmp_path: Path) -> None:
        """generate() clears _model_cache after generation when low_ram=True.

        Why: low_ram mode must evict Flux1Kontext weights (~34 GB) after each call.
        What: Configures KontextImageGenerator with low_ram config; calls generate();
              asserts _model_cache is empty afterwards.
        Test: assert gen._model_cache == {} after generate().
        """
        from xgen.config import AppConfig
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_kontext_cls, mock_model_config)

        cfg = AppConfig()
        cfg_low = cfg.model_copy(update={"low_ram": True})

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(config=cfg_low, _now_tag_fn=lambda: "TLR")

        with patch.dict("sys.modules", patch_mods):
            gen.generate(req)

        assert gen._model_cache == {}


# ---------------------------------------------------------------------------
# 13. Model cache hit
# ---------------------------------------------------------------------------


class TestKontextCacheHit:
    """KontextImageGenerator reuses cached model on repeated calls."""

    def test_second_call_does_not_reload_model(self, tmp_path: Path) -> None:
        """Second generate() call with same params reuses the cached Flux1Kontext.

        Why: Reloading ~34 GB weights on each call would be prohibitively slow.
        What: Calls generate() twice; asserts Flux1Kontext constructor called once.
        Test: assert mock_kontext_cls.call_count == 1.
        """
        from xgen.generators.kontext import KontextImageGenerator

        mock_kontext_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_kontext_cls, mock_model_config)

        req = GenerationRequest(
            prompt="make the sky purple",
            output_dir=tmp_path,
            model="dev-kontext",
            image_path="/tmp/source.png",
            seed=1,
            metadata=False,
        )

        gen = KontextImageGenerator(_now_tag_fn=lambda: "TC")

        with patch.dict("sys.modules", patch_mods):
            gen.generate(req)
            gen.generate(req)

        assert mock_kontext_cls.call_count == 1


# ---------------------------------------------------------------------------
# 14. Integration smoke (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_dev_kontext_real_generation(tmp_path: Path) -> None:
    """Real Kontext instruction-edit generation with dev-kontext model.

    Why: Confirms the end-to-end Kontext pipeline produces a valid PNG when
         run against actual Flux1Kontext weights.
    What: Creates a tiny solid-colour source image; invokes xgen image with
          --model dev-kontext --image src.png --width 128 --height 128 --steps 2;
          asserts exit_code == 0 and PNG exists.
         Requires FLUX.1-Kontext-dev weights (~34 GB).
    Test: result.exit_code == 0; len(generated_pngs) >= 1.
    """
    from PIL import Image as PILImage

    src = tmp_path / "source.png"
    PILImage.new("RGB", (128, 128), color=(80, 120, 160)).save(src)

    result = runner.invoke(
        app,
        [
            "image",
            "make the sky purple and stormy",
            "--model",
            "dev-kontext",
            "--image",
            str(src),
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
    generated = [p for p in png_files if p != src]
    assert generated, "No PNG was generated"
