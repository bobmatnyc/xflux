"""Tests for the model registry, multi-model dispatch, and CLI validation.

All tests are OFFLINE — no model downloads, no real generation, no network.
All mflux imports are intercepted via sys.modules patching or the generate()
path is not exercised (CLI --help / validation tests only).

Coverage:
  R1. Registry maps each supported short name to the correct mflux class/config.
  R2. Registry kind fields are "t2i" or "edit" as expected.
  R3. zimage-turbo default steps are few (distilled model).
  R4. CLI: unknown --model gives a clean error, no traceback.
  R5. CLI: edit model without --image gives a clean error.
  R6. CLI: t2i model with --image gives a clean error.
  R7. CLI: --model zimage-turbo resolves to few effective steps when --steps omitted.
  R8. Generator: dispatches to correct mflux class per model name.
  R9. Generator: caches model per (name, quantize); different quantize → new load.
  R10. Generator: edit model with no image_path raises ValueError.
  R11. Generator: unknown model name raises ValueError with helpful message.
  R12. _build_generate_kwargs: guidance=None for nullable guidance-free models.
  R13. _build_generate_kwargs: negative_prompt omitted for Ideogram.
  R14. _build_generate_kwargs: image_paths built for edit models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.model_registry import (
    MODEL_REGISTRY,
    SUPPORTED_MODELS,
    ModelSpec,
    UnverifiedModelError,
    ensure_model_enabled,
)
from xgen.models import GenerationRequest, ImageResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a scenic mountain lake at sunset",
        "output_dir": Path("/tmp/xgen-registry-tests"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _fake_image_result(path: Path) -> ImageResult:
    """Return a stub ImageResult pointing at *path*."""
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


def _make_mflux_patch(
    class_module: str,
    class_name: str,
    mock_instance: MagicMock,
) -> dict[str, Any]:
    """Build a sys.modules patch dict for the given mflux model class + ModelConfig."""
    mock_cls = MagicMock(return_value=mock_instance)
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
        class_module: MagicMock(**{class_name: mock_cls}),
    }, mock_cls


# ---------------------------------------------------------------------------
# R1. Registry completeness and class mapping
# ---------------------------------------------------------------------------


class TestRegistryContents:
    """MODEL_REGISTRY contains all expected models with correct metadata."""

    def test_all_expected_short_names_present(self) -> None:
        """Registry contains exactly the six wired model names.

        Why: Acts as a contract test — any accidental removal or rename is caught.
        What: Asserts all six expected names are keys in MODEL_REGISTRY.
        Test: All six names in SUPPORTED_MODELS.
        """
        expected = {"dev", "schnell", "zimage-turbo", "qwen", "ideogram", "qwen-edit"}
        assert expected.issubset(set(MODEL_REGISTRY.keys())), (
            f"Missing from registry: {expected - set(MODEL_REGISTRY.keys())}"
        )

    def test_dev_maps_to_flux1(self) -> None:
        """dev model maps to Flux1 class in the flux txt2img module.

        Why: Changing the class or module path would silently break generation.
        What: Asserts class_name and class_module for dev.
        Test: equality checks.
        """
        spec = MODEL_REGISTRY["dev"]
        assert spec.class_name == "Flux1"
        assert "flux" in spec.class_module

    def test_schnell_maps_to_flux1(self) -> None:
        """schnell model also maps to Flux1 (same class, different ModelConfig)."""
        spec = MODEL_REGISTRY["schnell"]
        assert spec.class_name == "Flux1"
        assert spec.config_method == "schnell"

    def test_zimage_turbo_maps_to_zimage_class(self) -> None:
        """zimage-turbo maps to ZImage class in the z_image module."""
        spec = MODEL_REGISTRY["zimage-turbo"]
        assert spec.class_name == "ZImage"
        assert "z_image" in spec.class_module

    def test_qwen_maps_to_qwen_image_class(self) -> None:
        """qwen maps to QwenImage in the qwen txt2img module."""
        spec = MODEL_REGISTRY["qwen"]
        assert spec.class_name == "QwenImage"
        assert "qwen" in spec.class_module.lower()

    def test_ideogram_maps_to_ideogram4_class(self) -> None:
        """ideogram maps to Ideogram4 class."""
        spec = MODEL_REGISTRY["ideogram"]
        assert spec.class_name == "Ideogram4"

    def test_qwen_edit_maps_to_qwen_image_edit_class(self) -> None:
        """qwen-edit maps to QwenImageEdit class."""
        spec = MODEL_REGISTRY["qwen-edit"]
        assert spec.class_name == "QwenImageEdit"
        assert "edit" in spec.class_module.lower()

    def test_each_spec_has_positive_default_steps(self) -> None:
        """Every ModelSpec has default_steps > 0.

        Why: Zero or negative steps would cause model errors at runtime.
        What: Iterates all specs and asserts default_steps > 0.
        Test: Passes if no ValueError is raised.
        """
        for name, spec in MODEL_REGISTRY.items():
            assert spec.default_steps > 0, f"{name}.default_steps must be > 0"

    def test_each_spec_has_non_empty_class_fields(self) -> None:
        """Every ModelSpec has non-empty class_module, class_name, config_method."""
        for name, spec in MODEL_REGISTRY.items():
            assert spec.class_module, f"{name}.class_module is empty"
            assert spec.class_name, f"{name}.class_name is empty"
            assert spec.config_method, f"{name}.config_method is empty"


# ---------------------------------------------------------------------------
# R2. Kind classification
# ---------------------------------------------------------------------------


class TestRegistryKinds:
    """Model kind fields are correctly classified as t2i or edit."""

    def test_dev_is_t2i(self) -> None:
        assert MODEL_REGISTRY["dev"].kind == "t2i"

    def test_schnell_is_t2i(self) -> None:
        assert MODEL_REGISTRY["schnell"].kind == "t2i"

    def test_zimage_turbo_is_t2i(self) -> None:
        assert MODEL_REGISTRY["zimage-turbo"].kind == "t2i"

    def test_qwen_is_t2i(self) -> None:
        assert MODEL_REGISTRY["qwen"].kind == "t2i"

    def test_ideogram_is_t2i(self) -> None:
        assert MODEL_REGISTRY["ideogram"].kind == "t2i"

    def test_qwen_edit_is_edit(self) -> None:
        """qwen-edit must be classified as edit — it requires an input image.

        Why: Kind drives CLI validation (--image required) and generator kwargs.
        What: Asserts kind == "edit" for qwen-edit.
        Test: equality check.
        """
        assert MODEL_REGISTRY["qwen-edit"].kind == "edit"


# ---------------------------------------------------------------------------
# R3. Per-model defaults
# ---------------------------------------------------------------------------


class TestModelDefaults:
    """Per-model default steps/guidance values are sensible for each architecture."""

    def test_zimage_turbo_uses_few_default_steps(self) -> None:
        """zimage-turbo default_steps is ≤ 8 (distilled model, fast inference).

        Why: Z-Image-Turbo is a distilled/guidance-free model designed for 4–8
             steps; a high step count wastes time and may degrade quality.
        What: Asserts MODEL_REGISTRY["zimage-turbo"].default_steps <= 8.
        Test: <= comparison.
        """
        assert MODEL_REGISTRY["zimage-turbo"].default_steps <= 8, (
            f"zimage-turbo default_steps should be ≤ 8 for a distilled model, "
            f"got {MODEL_REGISTRY['zimage-turbo'].default_steps}"
        )

    def test_schnell_uses_few_default_steps(self) -> None:
        """schnell default_steps is ≤ 8 (designed for 4-step inference)."""
        assert MODEL_REGISTRY["schnell"].default_steps <= 8

    def test_dev_uses_more_steps_than_turbo(self) -> None:
        """dev needs more steps than the distilled zimage-turbo model."""
        assert MODEL_REGISTRY["dev"].default_steps > MODEL_REGISTRY["zimage-turbo"].default_steps

    def test_zimage_turbo_is_guidance_free(self) -> None:
        """zimage-turbo default_guidance is None (guidance-free distilled model)."""
        assert MODEL_REGISTRY["zimage-turbo"].default_guidance is None

    def test_schnell_is_guidance_free(self) -> None:
        """schnell default_guidance is None (guidance-free)."""
        assert MODEL_REGISTRY["schnell"].default_guidance is None

    def test_dev_has_positive_default_guidance(self) -> None:
        """dev default_guidance is a positive float."""
        spec = MODEL_REGISTRY["dev"]
        assert spec.default_guidance is not None
        assert spec.default_guidance > 0.0

    def test_supported_models_list_is_sorted(self) -> None:
        """SUPPORTED_MODELS is alphabetically sorted."""
        assert SUPPORTED_MODELS == sorted(SUPPORTED_MODELS)


# ---------------------------------------------------------------------------
# R4. CLI — unknown model gives clean error
# ---------------------------------------------------------------------------


class TestCliUnknownModel:
    """xgen image --model unknown → clean exit 1, no traceback."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_unknown_model_exits_1(self, runner: CliRunner) -> None:
        """Passing an unknown --model name exits with code 1.

        Why: A raw ValueError traceback is confusing; the CLI must intercept the
             unknown model and print a user-friendly error with the supported list.
        What: Invokes 'xgen image "prompt" --model unicorn-xl' via CliRunner;
              asserts exit_code == 1 and the output mentions "unicorn-xl".
        Test: exit_code == 1 and "unicorn-xl" in output.
        """
        result = runner.invoke(app, ["image", "a prompt text here", "--model", "unicorn-xl"])
        assert result.exit_code == 1, f"Expected exit 1, got {result.exit_code}"
        assert "unicorn-xl" in result.output

    def test_unknown_model_output_mentions_supported(self, runner: CliRunner) -> None:
        """Error message for unknown model mentions supported choices.

        Why: Users need to see valid options in the error, not just the failure.
        What: Invokes with unknown model; asserts at least one valid model name
              appears in the output.
        Test: "dev" in output (the most common model name).
        """
        result = runner.invoke(app, ["image", "a prompt text here", "--model", "not-a-model"])
        assert "dev" in result.output or "Supported" in result.output

    def test_no_traceback_for_unknown_model(self, runner: CliRunner) -> None:
        """No raw Python traceback is shown for an unknown model.

        Why: Tracebacks expose internals and confuse end users.
        What: Asserts "Traceback" does not appear in output.
        Test: "Traceback" not in output.
        """
        result = runner.invoke(app, ["image", "a prompt text here", "--model", "bad-model"])
        assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# R5. CLI — edit model without --image gives clean error
# ---------------------------------------------------------------------------


class TestCliEditModelWithoutImage:
    """xgen image --model qwen-edit (no --image) → clean exit 1."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_edit_model_without_image_exits_1(self, runner: CliRunner) -> None:
        """qwen-edit without --image exits with code 1 and explains the requirement.

        Why: qwen-edit MUST have an input image; silently generating with no
             image would cause a runtime error deep inside mflux.
        What: Invokes 'xgen image "prompt" --model qwen-edit' without --image;
              asserts exit_code == 1 and the error mentions --image.
        Test: exit_code == 1 and "--image" in output.
        """
        result = runner.invoke(app, ["image", "a stylised watercolour", "--model", "qwen-edit"])
        assert result.exit_code == 1, f"Expected exit 1, got {result.exit_code}"
        assert "--image" in result.output or "image" in result.output.lower()

    def test_edit_model_error_is_not_a_traceback(self, runner: CliRunner) -> None:
        """Error for missing --image on edit model is a user message, not a traceback."""
        result = runner.invoke(app, ["image", "a prompt text here", "--model", "qwen-edit"])
        assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# R6. CLI — t2i model with --image gives clean error
# ---------------------------------------------------------------------------


class TestCliT2iModelWithImage:
    """xgen image --model dev --image foo.png → clean exit 1."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_t2i_model_with_image_exits_1(self, runner: CliRunner) -> None:
        """dev model with --image provided exits with code 1.

        Why: The image command's --image flag is exclusively for edit models;
             accepting it silently for t2i models would confuse users and waste
             time (the image would be ignored).
        What: Invokes 'xgen image "prompt" --model dev --image /some/path.png';
              asserts exit_code == 1.
        Test: exit_code == 1.
        """
        result = runner.invoke(
            app, ["image", "a forest scene", "--model", "dev", "--image", "/some/img.png"]
        )
        assert result.exit_code == 1, f"Expected exit 1, got {result.exit_code}"

    def test_t2i_model_with_image_error_message_is_clear(self, runner: CliRunner) -> None:
        """Error message explains that --image is not for text-to-image models."""
        result = runner.invoke(
            app, ["image", "a forest scene", "--model", "schnell", "--image", "/img.png"]
        )
        assert result.exit_code == 1
        output_lower = result.output.lower()
        # Error should mention either "image" context or "text-to-image" or "edit"
        assert (
            "--image" in result.output or "text-to-image" in output_lower or "edit" in output_lower
        )


# ---------------------------------------------------------------------------
# R7. CLI — per-model default steps resolution
# ---------------------------------------------------------------------------


class TestCliModelDefaultSteps:
    """--model zimage-turbo omitting --steps should yield the turbo default (≤ 8)."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_resolve_image_params_zimage_turbo_default_steps(self) -> None:
        """_resolve_params returns zimage-turbo's registry default when steps=None.

        Why: Directly tests the resolution helper (now in request_builder, shared
             between CLI and API) without going through the CLI.
        What: Calls _resolve_params("zimage-turbo", steps=None, ...);
              asserts returned steps <= 8.
        Test: effective_steps <= 8.
        """
        from xgen.request_builder import _resolve_params

        effective_steps, _g, _q = _resolve_params(
            "zimage-turbo", steps=None, guidance=None, quantize=None, default_guidance=3.5
        )
        assert effective_steps <= 8, (
            f"Expected steps ≤ 8 for zimage-turbo default, got {effective_steps}"
        )

    def test_resolve_image_params_explicit_steps_wins(self) -> None:
        """Explicitly passed steps override the model registry default.

        Why: User-specified values must always take precedence over defaults.
        What: Calls _resolve_params("zimage-turbo", steps=15, ...);
              asserts returned steps == 15.
        Test: effective_steps == 15.
        """
        from xgen.request_builder import _resolve_params

        effective_steps, _g, _q = _resolve_params(
            "zimage-turbo", steps=15, guidance=None, quantize=None, default_guidance=3.5
        )
        assert effective_steps == 15

    def test_resolve_image_params_dev_default_steps(self) -> None:
        """dev model resolves to its registry default_steps when steps=None."""
        from xgen.request_builder import _resolve_params

        effective_steps, _g, _q = _resolve_params(
            "dev", steps=None, guidance=None, quantize=None, default_guidance=3.5
        )
        expected = MODEL_REGISTRY["dev"].default_steps
        assert effective_steps == expected

    def test_resolve_image_params_guidance_free_model_uses_config_fallback(self) -> None:
        """For guidance-free models with None guidance, fallback to a non-None float.

        Why: GenerationRequest.guidance is typed as float; we must never pass None.
        What: Calls with "schnell" (guidance-free); asserts returned guidance is float.
        Test: isinstance(effective_guidance, float).
        """
        from xgen.request_builder import _resolve_params

        _s, effective_guidance, _q = _resolve_params(
            "schnell", steps=None, guidance=None, quantize=None, default_guidance=3.5
        )
        assert isinstance(effective_guidance, float), (
            f"Expected float guidance for guidance-free model, got {effective_guidance!r}"
        )


# ---------------------------------------------------------------------------
# R8. Generator — dispatches to correct mflux class per model name
# ---------------------------------------------------------------------------


class TestGeneratorDispatch:
    """MFluxImageGenerator loads the correct mflux class based on registry spec."""

    def _mock_instance(self) -> MagicMock:
        """Return a mock mflux model instance with a generate_image returning a fake image."""
        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        instance = MagicMock()
        instance.generate_image.return_value = fake_image
        return instance

    def test_dev_model_loads_flux1(self, tmp_path: Path) -> None:
        """dev model loads Flux1 from mflux.models.flux.variants.txt2img.flux.

        Why: The registry maps "dev" → Flux1; the generator must respect this.
        What: Patches sys.modules for the flux module; calls generate() with
              model="dev"; asserts Flux1 constructor was called.
        Test: mock_flux1_cls.call_count == 1.
        """
        from xgen.generators.image import MFluxImageGenerator

        instance = self._mock_instance()
        mock_cls = MagicMock(return_value=instance)

        req = _make_req(model="dev", output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
            },
        ):
            gen.generate(req)

        assert mock_cls.call_count == 1

    def test_zimage_turbo_loads_zimage_class(self, tmp_path: Path) -> None:
        """zimage-turbo model loads ZImage from the z_image module.

        Why: Wrong class would silently load the wrong weights or fail entirely.
        What: Patches sys.modules for z_image module; calls generate() with
              model="zimage-turbo"; asserts ZImage constructor was called.
              ZImage returns PIL directly, so the mock also returns PIL directly.
        Test: mock_zimage_cls.call_count == 1.
        """
        from xgen.generators.image import MFluxImageGenerator

        # ZImage.generate_image returns PIL.Image directly (not GeneratedImage)
        fake_pil = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_pil  # PIL, not .image wrapper
        mock_cls = MagicMock(return_value=instance)

        req = _make_req(model="zimage-turbo", output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.z_image": MagicMock(),
                "mflux.models.z_image.variants": MagicMock(),
                "mflux.models.z_image.variants.z_image": MagicMock(ZImage=mock_cls),
            },
        ):
            gen.generate(req)

        assert mock_cls.call_count == 1

    def test_qwen_model_loads_qwen_image_class(self, tmp_path: Path) -> None:
        """qwen model loads QwenImage from the qwen txt2img module."""
        from xgen.generators.image import MFluxImageGenerator

        instance = self._mock_instance()
        mock_cls = MagicMock(return_value=instance)

        req = _make_req(model="qwen", output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.qwen": MagicMock(),
                "mflux.models.qwen.variants": MagicMock(),
                "mflux.models.qwen.variants.txt2img": MagicMock(),
                "mflux.models.qwen.variants.txt2img.qwen_image": MagicMock(QwenImage=mock_cls),
            },
        ):
            gen.generate(req)

        assert mock_cls.call_count == 1

    def test_ideogram_model_loads_ideogram4_class(self, tmp_path: Path) -> None:
        """ideogram model loads Ideogram4 from the ideogram4 module."""
        from xgen.generators.image import MFluxImageGenerator

        instance = self._mock_instance()
        mock_cls = MagicMock(return_value=instance)

        req = _make_req(model="ideogram", output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.ideogram4": MagicMock(Ideogram4=mock_cls),
            },
        ):
            gen.generate(req)

        assert mock_cls.call_count == 1


# ---------------------------------------------------------------------------
# R9. Generator — model cache per (name, quantize)
# ---------------------------------------------------------------------------


class TestGeneratorModelCache:
    """MFluxImageGenerator caches the loaded model per (name, quantize) key."""

    def _mock_flux_patch(self, mock_cls: MagicMock) -> dict[str, Any]:
        return {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
            "mflux.models.flux": MagicMock(),
            "mflux.models.flux.variants": MagicMock(),
            "mflux.models.flux.variants.txt2img": MagicMock(),
            "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
        }

    def test_same_model_and_quantize_loads_only_once(self, tmp_path: Path) -> None:
        """Model constructor called once for two generate() calls with same params.

        Why: Prevents reloading multi-GB weights on every generate() call.
        What: Calls generate() twice with model="dev", quantize=8; asserts
              the constructor was called exactly once.
        Test: mock_cls.call_count == 1.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=instance)

        gen = MFluxImageGenerator()
        req = _make_req(model="dev", quantize=8, output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", self._mock_flux_patch(mock_cls)):
            gen.generate(req)
            gen.generate(req)

        assert mock_cls.call_count == 1, (
            f"Expected constructor called once; got {mock_cls.call_count}"
        )

    def test_different_quantize_loads_new_model(self, tmp_path: Path) -> None:
        """Different quantize values produce separate cache entries (two loads).

        Why: 4-bit and 8-bit weights are incompatible; the cache must not reuse
             the wrong quantized model.
        What: Calls generate() with quantize=8 then quantize=4; asserts
              constructor called twice.
        Test: mock_cls.call_count == 2.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=instance)

        gen = MFluxImageGenerator()
        req_8bit = _make_req(model="dev", quantize=8, output_dir=tmp_path, metadata=False)
        req_4bit = _make_req(model="dev", quantize=4, output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", self._mock_flux_patch(mock_cls)):
            gen.generate(req_8bit)
            gen.generate(req_4bit)

        assert mock_cls.call_count == 2

    def test_different_model_names_load_different_instances(self, tmp_path: Path) -> None:
        """dev and schnell are separate cache entries even though both use Flux1.

        Why: dev and schnell have different ModelConfig (weights differ);
             they must not share a cached instance.
        What: Calls generate() with model="dev" then model="schnell";
              asserts the constructor was called twice.
        Test: mock_cls.call_count == 2.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=instance)

        gen = MFluxImageGenerator()
        req_dev = _make_req(model="dev", quantize=8, output_dir=tmp_path, metadata=False)
        req_schnell = _make_req(model="schnell", quantize=8, output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", self._mock_flux_patch(mock_cls)):
            gen.generate(req_dev)
            gen.generate(req_schnell)

        assert mock_cls.call_count == 2


# ---------------------------------------------------------------------------
# R10. Generator — edit model without image_path raises ValueError
# ---------------------------------------------------------------------------


class TestGeneratorEditModelValidation:
    """MFluxImageGenerator raises ValueError for edit models missing image_path."""

    def test_qwen_edit_without_image_path_raises_value_error(self, tmp_path: Path) -> None:
        """edit model (qwen-edit) with req.image_path=None raises ValueError.

        Why: QwenImageEdit requires image_paths; passing None would cause a
             confusing TypeError deep inside mflux.  We catch it early with a
             clear message.
        What: Patches mflux modules; calls generate() with model="qwen-edit"
              and image_path=None; asserts ValueError is raised before the model
              is even loaded (registry check happens first).
        Test: pytest.raises(ValueError, match="image").
        """
        from xgen.generators.image import MFluxImageGenerator

        # The generator validates image_path before calling generate_image.
        # We still need to patch ModelConfig import and the class module.
        instance = MagicMock()
        mock_cls = MagicMock(return_value=instance)

        req = _make_req(
            model="qwen-edit",
            image_path=None,
            output_dir=tmp_path,
            metadata=False,
        )
        gen = MFluxImageGenerator()

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.qwen": MagicMock(),
                "mflux.models.qwen.variants": MagicMock(),
                "mflux.models.qwen.variants.edit": MagicMock(),
                "mflux.models.qwen.variants.edit.qwen_image_edit": MagicMock(
                    QwenImageEdit=mock_cls
                ),
            },
        ):
            with pytest.raises(ValueError, match="image"):
                gen.generate(req)


# ---------------------------------------------------------------------------
# R11. Generator — unknown model raises ValueError
# ---------------------------------------------------------------------------


class TestGeneratorUnknownModel:
    """MFluxImageGenerator raises ValueError for unknown model names."""

    def test_unknown_model_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with an unknown model name raises ValueError immediately.

        Why: Unknown models fail at registry lookup, not deep inside mflux —
             the error message can tell users the supported model list.
        What: Calls generate() with model="not-a-real-model"; asserts ValueError
              with a message containing "Supported".
        Test: pytest.raises(ValueError, match="Supported").
        """
        from xgen.generators.image import MFluxImageGenerator

        req = _make_req(model="not-a-real-model", output_dir=tmp_path, metadata=False)
        gen = MFluxImageGenerator()

        with pytest.raises(ValueError, match="[Ss]upported"):
            gen.generate(req)


# ---------------------------------------------------------------------------
# R12–R14. _build_generate_kwargs behaviour
# ---------------------------------------------------------------------------


class TestBuildGenerateKwargs:
    """_build_generate_kwargs produces correct kwargs for each model category."""

    def _make_spec(self, **overrides: Any) -> ModelSpec:
        """Build a minimal ModelSpec with sensible defaults, applying overrides."""
        defaults: dict[str, Any] = {
            "class_module": "mflux.models.flux.variants.txt2img.flux",
            "class_name": "Flux1",
            "config_method": "dev",
            "kind": "t2i",
            "default_steps": 20,
            "default_guidance": 3.5,
            "default_quantize": 8,
        }
        defaults.update(overrides)
        return ModelSpec(**defaults)

    def test_guidance_is_none_for_nullable_guidance_free_spec(self) -> None:
        """kwargs["guidance"] is None for nullable_guidance=True, default_guidance=None.

        Why: ZImage and Ideogram accept guidance=None; passing 0.0 instead of None
             could affect inference behaviour.
        What: Builds a spec with nullable_guidance=True, default_guidance=None;
              calls _build_generate_kwargs; asserts guidance is None.
        Test: kwargs["guidance"] is None.
        """
        from xgen.generators.image import _build_generate_kwargs

        spec = self._make_spec(nullable_guidance=True, default_guidance=None)
        req = _make_req(guidance=0.0)
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert kwargs["guidance"] is None, (
            f"Expected guidance=None for guidance-free nullable spec, got {kwargs['guidance']!r}"
        )

    def test_guidance_is_float_for_non_nullable_spec(self) -> None:
        """kwargs["guidance"] is a float when nullable_guidance=False.

        Why: Flux1 and QwenImage require float guidance; passing None would TypeError.
        What: Builds a spec with nullable_guidance=False; asserts guidance is float.
        Test: isinstance(kwargs["guidance"], float).
        """
        from xgen.generators.image import _build_generate_kwargs

        spec = self._make_spec(nullable_guidance=False, default_guidance=3.5)
        req = _make_req(guidance=3.5)
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert isinstance(kwargs["guidance"], float)

    def test_negative_prompt_omitted_when_not_supported(self) -> None:
        """negative_prompt key is absent when spec.supports_negative_prompt=False.

        Why: Ideogram4.generate_image has no negative_prompt parameter; passing
             it would raise TypeError.
        What: Builds a spec with supports_negative_prompt=False; asserts
              "negative_prompt" not in returned kwargs.
        Test: "negative_prompt" not in kwargs.
        """
        from xgen.generators.image import _build_generate_kwargs

        spec = self._make_spec(supports_negative_prompt=False)
        req = _make_req(negative_prompt="blurry, dark")
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert "negative_prompt" not in kwargs, (
            "negative_prompt should be omitted for models that don't support it"
        )

    def test_negative_prompt_included_when_supported(self) -> None:
        """negative_prompt key is present when spec.supports_negative_prompt=True."""
        from xgen.generators.image import _build_generate_kwargs

        spec = self._make_spec(supports_negative_prompt=True)
        req = _make_req(negative_prompt="blurry")
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert "negative_prompt" in kwargs

    def test_edit_model_builds_image_paths_list(self) -> None:
        """Edit model kwargs contain image_paths (list) built from req.image_path.

        Why: QwenImageEdit.generate_image requires image_paths: list[str], not a
             single image_path string.
        What: Builds an edit spec; calls with req.image_path="/in.png";
              asserts kwargs["image_paths"] == ["/in.png"].
        Test: kwargs["image_paths"] == ["/in.png"].
        """
        from xgen.generators.image import _build_generate_kwargs

        spec = self._make_spec(kind="edit")
        req = _make_req(image_path="/path/to/input.png")
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert kwargs.get("image_paths") == ["/path/to/input.png"], (
            f"Expected image_paths=['/path/to/input.png'], got {kwargs.get('image_paths')!r}"
        )

    def test_edit_model_without_image_path_raises(self) -> None:
        """Edit model spec with req.image_path=None raises ValueError."""
        from xgen.generators.image import _build_generate_kwargs

        spec = self._make_spec(kind="edit")
        req = _make_req(image_path=None)
        with pytest.raises(ValueError, match="image"):
            _build_generate_kwargs(spec, req, seed=42)


# ---------------------------------------------------------------------------
# R15. ModelSpec — model_path_override field and generator forwarding
# ---------------------------------------------------------------------------


class TestModelPathOverride:
    """model_path_override is forwarded to the mflux constructor as model_path."""

    def _make_spec_with_override(self, override: str | None) -> ModelSpec:
        """Build a t2i ModelSpec with the given model_path_override."""
        return ModelSpec(
            class_module="mflux.models.flux.variants.txt2img.flux",
            class_name="Flux1",
            config_method="dev",
            kind="t2i",
            default_steps=20,
            default_guidance=3.5,
            default_quantize=8,
            model_path_override=override,
        )

    def test_model_path_override_field_defaults_to_none(self) -> None:
        """ModelSpec.model_path_override defaults to None.

        Why: Existing registry entries must not change behaviour — the override
             should be opt-in only.
        What: Instantiate a ModelSpec without model_path_override; assert None.
        Test: spec.model_path_override is None.
        """
        spec = self._make_spec_with_override(None)
        assert spec.model_path_override is None

    def test_model_path_override_field_stores_string(self) -> None:
        """ModelSpec.model_path_override stores the supplied string.

        Why: The field must round-trip the override value for the generator to use.
        What: Instantiate ModelSpec with model_path_override="org/repo"; assert value.
        Test: spec.model_path_override == "org/repo".
        """
        spec = self._make_spec_with_override("org/repo")
        assert spec.model_path_override == "org/repo"

    def test_existing_registry_entries_have_no_override(self) -> None:
        """All existing registry entries have model_path_override=None.

        Why: Adding the field must not silently change the download behaviour
             of any already-working model.
        What: Iterate all entries that existed before this change; assert None.
        Test: model_path_override is None for dev, schnell, zimage-turbo, qwen,
              ideogram, qwen-edit.
        """
        legacy_names = {"dev", "schnell", "zimage-turbo", "qwen", "ideogram", "qwen-edit"}
        for name in legacy_names:
            spec = MODEL_REGISTRY[name]
            assert spec.model_path_override is None, (
                f"{name}.model_path_override should be None, got {spec.model_path_override!r}"
            )

    def test_generator_passes_model_path_when_override_set(self, tmp_path: Path) -> None:
        """Generator passes model_path kwarg to mflux constructor when override is set.

        Why: model_path_override is the mechanism for pointing at community-quantised
             builds; if it is not forwarded the right weights will never load.
        What: Patches sys.modules so the flux class module resolves to a mock.
              Builds a fake registry entry (via a monkey-patch approach) with
              model_path_override="mlx-community/test-8bit", calls generate(), and
              asserts the mock constructor was called with model_path set.
        Test: mock_cls.call_args.kwargs["model_path"] == "mlx-community/test-8bit".
        """
        from xgen.generators.image import MFluxImageGenerator
        from xgen.model_registry import MODEL_REGISTRY, ModelSpec

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=instance)

        # Register a temporary model entry with an override.
        _override_path = "mlx-community/test-8bit"
        _tmp_name = "_test_override_model"
        _tmp_spec = ModelSpec(
            class_module="mflux.models.flux.variants.txt2img.flux",
            class_name="Flux1",
            config_method="dev",
            kind="t2i",
            default_steps=1,
            default_guidance=3.5,
            default_quantize=8,
            model_path_override=_override_path,
        )
        MODEL_REGISTRY[_tmp_name] = _tmp_spec
        try:
            gen = MFluxImageGenerator()
            req = _make_req(model=_tmp_name, output_dir=tmp_path, metadata=False)

            with patch.dict(
                "sys.modules",
                {
                    "mflux": MagicMock(),
                    "mflux.models": MagicMock(),
                    "mflux.models.common": MagicMock(),
                    "mflux.models.common.config": MagicMock(),
                    "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                    "mflux.models.flux": MagicMock(),
                    "mflux.models.flux.variants": MagicMock(),
                    "mflux.models.flux.variants.txt2img": MagicMock(),
                    "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
                },
            ):
                gen.generate(req)
        finally:
            del MODEL_REGISTRY[_tmp_name]

        assert mock_cls.call_count == 1
        call_kwargs = mock_cls.call_args[1]  # keyword args dict
        assert "model_path" in call_kwargs, (
            f"Expected model_path in constructor kwargs; got {list(call_kwargs)}"
        )
        assert call_kwargs["model_path"] == _override_path, (
            f"Expected model_path={_override_path!r}, got {call_kwargs['model_path']!r}"
        )

    def test_qwen_2512_has_model_path_override(self) -> None:
        """qwen-2512 registry entry has a non-None model_path_override.

        Why: qwen-2512 uses the same class/config as qwen but a different repo;
             the override is the mechanism that redirects the download.
        What: Asserts MODEL_REGISTRY["qwen-2512"].model_path_override is not None
              and contains a HF org/repo-style path.
        Test: model_path_override is not None and contains "/".
        """
        spec = MODEL_REGISTRY["qwen-2512"]
        assert spec.model_path_override is not None, "qwen-2512 requires a model_path_override"
        assert "/" in spec.model_path_override, (
            f"Expected HF-style org/repo in override, got {spec.model_path_override!r}"
        )

    def test_generator_omits_model_path_when_override_is_none(self, tmp_path: Path) -> None:
        """Generator does NOT pass model_path when model_path_override is None.

        Why: Passing model_path=None explicitly is harmless for most mflux models,
             but keeping it absent is cleaner and more backward-compatible.
        What: Calls generate() for the "dev" model (override=None); asserts the
              mock constructor was called WITHOUT model_path in its kwargs.
        Test: "model_path" not in mock_cls.call_args.kwargs.
        """
        from xgen.generators.image import MFluxImageGenerator

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_image
        mock_cls = MagicMock(return_value=instance)

        gen = MFluxImageGenerator()
        req = _make_req(model="dev", output_dir=tmp_path, metadata=False)

        with patch.dict(
            "sys.modules",
            {
                "mflux": MagicMock(),
                "mflux.models": MagicMock(),
                "mflux.models.common": MagicMock(),
                "mflux.models.common.config": MagicMock(),
                "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                "mflux.models.flux": MagicMock(),
                "mflux.models.flux.variants": MagicMock(),
                "mflux.models.flux.variants.txt2img": MagicMock(),
                "mflux.models.flux.variants.txt2img.flux": MagicMock(Flux1=mock_cls),
            },
        ):
            gen.generate(req)

        call_kwargs = mock_cls.call_args[1]
        assert "model_path" not in call_kwargs, (
            f"model_path should be absent when override is None; got {list(call_kwargs)}"
        )


# ---------------------------------------------------------------------------
# R16. New model entries — qwen-2512
# ---------------------------------------------------------------------------


class TestQwen2512RegistryEntry:
    """qwen-2512 registry entry has the correct wiring and uses model_path_override."""

    def test_qwen_2512_present_in_registry(self) -> None:
        """qwen-2512 is present in MODEL_REGISTRY.

        Why: Contract test — accidental removal breaks this model for all users.
        What: Asserts "qwen-2512" in MODEL_REGISTRY.
        Test: "qwen-2512" in MODEL_REGISTRY.
        """
        assert "qwen-2512" in MODEL_REGISTRY

    def test_qwen_2512_kind_is_t2i(self) -> None:
        """qwen-2512 kind is t2i (text-to-image, no input image needed)."""
        assert MODEL_REGISTRY["qwen-2512"].kind == "t2i"

    def test_qwen_2512_maps_to_qwen_image_class(self) -> None:
        """qwen-2512 uses QwenImage class — same class as base qwen.

        Why: qwen-2512 is the same model architecture; only the weights differ.
        What: Asserts class_name == "QwenImage" and class_module contains "qwen".
        Test: equality and substring checks.
        """
        spec = MODEL_REGISTRY["qwen-2512"]
        assert spec.class_name == "QwenImage"
        assert "qwen" in spec.class_module

    def test_qwen_2512_config_method_is_qwen_image(self) -> None:
        """qwen-2512 config_method is "qwen_image" (matches base qwen entry)."""
        assert MODEL_REGISTRY["qwen-2512"].config_method == "qwen_image"

    def test_qwen_2512_has_positive_default_steps(self) -> None:
        """qwen-2512 default_steps is > 0."""
        assert MODEL_REGISTRY["qwen-2512"].default_steps > 0

    def test_qwen_2512_in_supported_models(self) -> None:
        """qwen-2512 appears in the SUPPORTED_MODELS list.

        Why: SUPPORTED_MODELS drives help text; users must see new models listed.
        What: Asserts "qwen-2512" in SUPPORTED_MODELS.
        Test: "qwen-2512" in SUPPORTED_MODELS.
        """
        assert "qwen-2512" in SUPPORTED_MODELS


# ---------------------------------------------------------------------------
# R17. New model entries — flux2-klein-4b and flux2-klein-9b
# ---------------------------------------------------------------------------


class TestFlux2KleinRegistryEntries:
    """flux2-klein-4b and flux2-klein-9b entries have correct FLUX.2 wiring."""

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_klein_present_in_registry(self, name: str) -> None:
        """Klein model is present in MODEL_REGISTRY.

        Why: Contract test — accidental removal breaks Klein for all users.
        What: Asserts name in MODEL_REGISTRY.
        Test: name in MODEL_REGISTRY.
        """
        assert name in MODEL_REGISTRY

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_klein_kind_is_t2i(self, name: str) -> None:
        """Klein models are text-to-image (no input image required)."""
        assert MODEL_REGISTRY[name].kind == "t2i"

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_klein_maps_to_flux2klein_class(self, name: str) -> None:
        """Klein models use the Flux2Klein class in the flux2 txt2img module.

        Why: Wrong class would load different weights or crash at runtime.
        What: Asserts class_name == "Flux2Klein" and "flux2" in class_module.
        Test: equality and substring checks.
        """
        spec = MODEL_REGISTRY[name]
        assert spec.class_name == "Flux2Klein"
        assert "flux2" in spec.class_module

    def test_klein_4b_config_method(self) -> None:
        """flux2-klein-4b uses flux2_klein_4b config method."""
        assert MODEL_REGISTRY["flux2-klein-4b"].config_method == "flux2_klein_4b"

    def test_klein_9b_config_method(self) -> None:
        """flux2-klein-9b uses flux2_klein_9b config method."""
        assert MODEL_REGISTRY["flux2-klein-9b"].config_method == "flux2_klein_9b"

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_klein_does_not_support_negative_prompt(self, name: str) -> None:
        """Klein models have supports_negative_prompt=False.

        Why: Flux2Klein.generate_image has no negative_prompt parameter; passing
             it would raise TypeError at runtime.
        What: Asserts spec.supports_negative_prompt is False.
        Test: spec.supports_negative_prompt == False.
        """
        assert MODEL_REGISTRY[name].supports_negative_prompt is False

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_klein_has_positive_guidance(self, name: str) -> None:
        """Klein models have default_guidance > 1.0 (enables CFG in generate_image)."""
        spec = MODEL_REGISTRY[name]
        assert spec.default_guidance is not None
        assert spec.default_guidance > 1.0

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_klein_in_supported_models(self, name: str) -> None:
        """Klein models appear in SUPPORTED_MODELS list."""
        assert name in SUPPORTED_MODELS

    @pytest.mark.parametrize("name", ["flux2-klein-4b", "flux2-klein-9b"])
    def test_build_generate_kwargs_omits_negative_prompt_for_klein(self, name: str) -> None:
        """_build_generate_kwargs omits negative_prompt for Klein models.

        Why: Passing negative_prompt to a model that does not accept it would
             raise TypeError inside mflux.
        What: Builds kwargs for a Klein-style spec (supports_negative_prompt=False);
              asserts "negative_prompt" is absent.
        Test: "negative_prompt" not in kwargs.
        """
        from xgen.generators.image import _build_generate_kwargs

        spec = MODEL_REGISTRY[name]
        req = _make_req(negative_prompt="blurry, dark")
        kwargs = _build_generate_kwargs(spec, req, seed=42)
        assert "negative_prompt" not in kwargs, (
            f"negative_prompt must be absent for {name} (supports_negative_prompt=False)"
        )


# ---------------------------------------------------------------------------
# R18. New model entries — ernie-image and ernie-image-turbo
# ---------------------------------------------------------------------------


class TestErnieImageRegistryEntries:
    """ernie-image and ernie-image-turbo entries have correct ERNIE wiring."""

    @pytest.mark.parametrize("name", ["ernie-image", "ernie-image-turbo"])
    def test_ernie_present_in_registry(self, name: str) -> None:
        """ERNIE model is present in MODEL_REGISTRY.

        Why: Contract test — accidental removal breaks ERNIE for all users.
        What: Asserts name in MODEL_REGISTRY.
        Test: name in MODEL_REGISTRY.
        """
        assert name in MODEL_REGISTRY

    @pytest.mark.parametrize("name", ["ernie-image", "ernie-image-turbo"])
    def test_ernie_kind_is_t2i(self, name: str) -> None:
        """ERNIE models are text-to-image (no input image required)."""
        assert MODEL_REGISTRY[name].kind == "t2i"

    @pytest.mark.parametrize("name", ["ernie-image", "ernie-image-turbo"])
    def test_ernie_maps_to_ernie_image_class(self, name: str) -> None:
        """ERNIE models use the ErnieImage class in the ernie_image module.

        Why: Wrong class would load different weights or crash at runtime.
        What: Asserts class_name == "ErnieImage" and "ernie" in class_module.
        Test: equality and substring checks.
        """
        spec = MODEL_REGISTRY[name]
        assert spec.class_name == "ErnieImage"
        assert "ernie" in spec.class_module

    def test_ernie_image_config_method(self) -> None:
        """ernie-image uses ernie_image config method."""
        assert MODEL_REGISTRY["ernie-image"].config_method == "ernie_image"

    def test_ernie_image_turbo_config_method(self) -> None:
        """ernie-image-turbo uses ernie_image_turbo config method."""
        assert MODEL_REGISTRY["ernie-image-turbo"].config_method == "ernie_image_turbo"

    @pytest.mark.parametrize("name", ["ernie-image", "ernie-image-turbo"])
    def test_ernie_returns_pil_directly(self, name: str) -> None:
        """ERNIE models have returns_pil_directly=True.

        Why: ErnieImage.generate_image returns PIL.Image, not GeneratedImage;
             the generator must know this to extract the image correctly.
        What: Asserts spec.returns_pil_directly is True.
        Test: spec.returns_pil_directly == True.
        """
        assert MODEL_REGISTRY[name].returns_pil_directly is True

    def test_ernie_image_turbo_uses_few_steps(self) -> None:
        """ernie-image-turbo default_steps is <= 8 (fast turbo model).

        Why: ERNIE Turbo is designed for ~8-step inference; higher default steps
             waste time with minimal quality gain.
        What: Asserts default_steps <= 8.
        Test: <= comparison.
        """
        assert MODEL_REGISTRY["ernie-image-turbo"].default_steps <= 8

    def test_ernie_image_turbo_guidance_is_low(self) -> None:
        """ernie-image-turbo default_guidance is <= 1.0 (no CFG, single-pass mode).

        Why: ERNIE Turbo was trained at guidance=1.0; higher guidance enables CFG
             which the turbo model was not designed for.
        What: Asserts default_guidance <= 1.0.
        Test: <= comparison.
        """
        spec = MODEL_REGISTRY["ernie-image-turbo"]
        assert spec.default_guidance is not None
        assert spec.default_guidance <= 1.0

    def test_ernie_image_has_positive_guidance(self) -> None:
        """ernie-image default_guidance > 1.0 (enables CFG for full model)."""
        spec = MODEL_REGISTRY["ernie-image"]
        assert spec.default_guidance is not None
        assert spec.default_guidance > 1.0

    @pytest.mark.parametrize("name", ["ernie-image", "ernie-image-turbo"])
    def test_ernie_in_supported_models(self, name: str) -> None:
        """ERNIE models appear in SUPPORTED_MODELS list."""
        assert name in SUPPORTED_MODELS


class TestOptInGate:
    """The requires_opt_in gate (ensure_model_enabled) for crash-prone models.

    Why: qwen-2512 has been observed to trigger a NATIVE MLX crash (SIGSEGV in
         libmlx during eval) that aborts the whole in-process desktop app — a
         native abort no `except` can catch. The gate refuses such a model up
         front (a clean, catchable exception → FAILED job) unless the user
         explicitly opts in, keeping the app alive by default.
    """

    def test_qwen_2512_is_gated(self) -> None:
        """The corrected qwen-2512 ModelSpec is flagged requires_opt_in=True."""
        assert MODEL_REGISTRY["qwen-2512"].requires_opt_in is True

    def test_ordinary_models_are_not_gated(self) -> None:
        """No ordinary model is gated — the base qwen loads without opt-in."""
        assert MODEL_REGISTRY["qwen"].requires_opt_in is False
        assert MODEL_REGISTRY["dev"].requires_opt_in is False

    def test_gated_model_without_optin_raises(self) -> None:
        """A gated model without opt-in raises UnverifiedModelError with a clear message."""
        with pytest.raises(UnverifiedModelError) as excinfo:
            ensure_model_enabled("qwen-2512", unverified_enabled=False)
        msg = str(excinfo.value)
        assert "qwen-2512" in msg
        assert "XGEN_ENABLE_UNVERIFIED_MODELS" in msg
        # It is a RuntimeError subclass so broad `except Exception` (the job
        # worker) already catches it and turns it into a FAILED job.
        assert isinstance(excinfo.value, RuntimeError)

    def test_gated_model_with_optin_is_allowed(self) -> None:
        """Opting in (unverified_enabled=True) lets the gated model through (no raise)."""
        ensure_model_enabled("qwen-2512", unverified_enabled=True)  # must not raise

    def test_ordinary_model_never_raises(self) -> None:
        """A non-gated model is a no-op regardless of the opt-in flag."""
        ensure_model_enabled("dev", unverified_enabled=False)
        ensure_model_enabled("qwen", unverified_enabled=False)

    def test_unknown_model_is_noop(self) -> None:
        """An unknown model is not the gate's concern (validated later); no raise here."""
        ensure_model_enabled("does-not-exist", unverified_enabled=False)
