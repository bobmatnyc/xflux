"""Unit tests for ControlNet Canny edge / upscaler mode.

All tests are OFFLINE — no model downloads, no network, no real mflux.
Flux1Controlnet and ModelConfig are monkeypatched via sys.modules.

Coverage:
  1. Registry: three controlnet entries present with correct flags.
  2. GenerationRequest.controlnet_strength: bounds validation (0.0–1.0).
  3. GenerationRequest.control_image: None and path accepted.
  4. CLI validation: --control-image on unsupported model → exit 1.
  5. CLI validation: --controlnet-strength without --control-image → exit 1.
  6. CLI validation: --controlnet-strength out of range → exit 1.
  7. CLI validation: --style-ref + --control-image mutual exclusion → exit 1.
  8. CLI routing: --control-image on dev-controlnet-canny exits 0.
  9. CLI routing: control_image + controlnet_strength forwarded to request.
 10. ControlnetImageGenerator.generate(): mocked Flux1Controlnet called with
     confirmed kwargs (controlnet_image_path, controlnet_strength, scheduler).
 11. JSON sidecar records "controlnet" provenance block.
 12. ControlnetImageGenerator raises ValueError when control_image is None/empty.
 13. Integration smoke: real dev-controlnet-canny render (skipped by default).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from xgen.cli import app
from xgen.model_registry import MODEL_REGISTRY
from xgen.models import GenerationRequest

runner = CliRunner()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest with ControlNet fields; override via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a city skyline from above",
        "output_dir": Path("/tmp/xgen-controlnet-test"),
        "metadata": False,
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_fake_result(tmp_path: Path) -> Any:
    """Return a fake ImageResult for mocking ControlnetImageGenerator."""
    from xgen.models import ImageResult

    fake_png = tmp_path / "out.png"
    fake_png.write_bytes(b"FAKEPNG")
    return ImageResult(
        path=fake_png,
        prompt="stub",
        seed=1,
        model="dev-controlnet-canny",
        steps=20,
        guidance=4.0,
        width=64,
        height=64,
    )


def _make_mock_modules(tmp_path: Path) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build mock Flux1Controlnet class, instance, and ModelConfig.

    Why: Provides reusable mock infrastructure so individual tests can focus on
         specific assertions rather than boilerplate setup.
    What: Creates a fake PIL image that saves to tmp_path, wires a mock
          Flux1Controlnet that returns a GeneratedImage-like mock (has .image attr),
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

    mock_cn_instance = MagicMock()
    mock_cn_instance.generate_image.return_value = fake_generated_image
    mock_cn_cls = MagicMock(return_value=mock_cn_instance)

    mock_model_config = MagicMock()
    mock_model_config.dev_controlnet_canny.return_value = MagicMock()
    mock_model_config.schnell_controlnet_canny.return_value = MagicMock()
    mock_model_config.dev_controlnet_upscaler.return_value = MagicMock()

    return mock_cn_cls, mock_cn_instance, mock_model_config


def _patch_modules(
    mock_cn_cls: MagicMock,
    mock_model_config: MagicMock,
) -> dict[str, Any]:
    """Return a sys.modules patch dict for mflux ControlNet imports.

    Why: Avoids real mflux import so tests run offline on any platform.
    What: Maps the confirmed import paths to mocks that intercept lazy imports
          inside ControlnetImageGenerator.generate().
    Test: Used internally by test methods.
    """
    return {
        "mflux": MagicMock(),
        "mflux.models": MagicMock(),
        "mflux.models.flux": MagicMock(),
        "mflux.models.flux.variants": MagicMock(),
        "mflux.models.flux.variants.controlnet": MagicMock(),
        "mflux.models.flux.variants.controlnet.flux_controlnet": MagicMock(
            Flux1Controlnet=mock_cn_cls
        ),
        "mflux.models.common": MagicMock(),
        "mflux.models.common.config": MagicMock(),
        "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
    }


# ---------------------------------------------------------------------------
# 1. Registry: three controlnet entries with correct flags
# ---------------------------------------------------------------------------


class TestRegistryControlnetEntries:
    """All three ControlNet model entries exist with correct flags."""

    def test_dev_controlnet_canny_in_registry(self) -> None:
        """dev-controlnet-canny is registered with supports_controlnet=True.

        Why: Registry is the single source of truth — entry must exist for the
             CLI to route correctly.
        What: Looks up dev-controlnet-canny in MODEL_REGISTRY; asserts presence
              and supports_controlnet flag.
        Test: assert "dev-controlnet-canny" in MODEL_REGISTRY.
              assert MODEL_REGISTRY["dev-controlnet-canny"].supports_controlnet is True.
        """
        assert "dev-controlnet-canny" in MODEL_REGISTRY
        spec = MODEL_REGISTRY["dev-controlnet-canny"]
        assert spec.supports_controlnet is True
        assert spec.supports_negative_prompt is False
        assert spec.config_method == "dev_controlnet_canny"
        assert spec.default_steps == 20
        assert spec.default_guidance == 4.0

    def test_schnell_controlnet_canny_in_registry(self) -> None:
        """schnell-controlnet-canny is registered with nullable guidance.

        Why: schnell is guidance-free; nullable_guidance=True ensures the generator
             omits guidance from the call rather than passing a float.
        What: Looks up schnell-controlnet-canny; asserts nullable_guidance and
              default_guidance=None.
        Test: assert MODEL_REGISTRY["schnell-controlnet-canny"].nullable_guidance is True.
              assert MODEL_REGISTRY["schnell-controlnet-canny"].default_guidance is None.
        """
        assert "schnell-controlnet-canny" in MODEL_REGISTRY
        spec = MODEL_REGISTRY["schnell-controlnet-canny"]
        assert spec.supports_controlnet is True
        assert spec.nullable_guidance is True
        assert spec.default_guidance is None
        assert spec.supports_negative_prompt is False
        assert spec.default_steps == 4

    def test_dev_controlnet_upscaler_in_registry(self) -> None:
        """dev-controlnet-upscaler is registered with supports_controlnet=True.

        Why: Upscaler variant uses the same Flux1Controlnet class with a different
             ModelConfig factory (dev_controlnet_upscaler).
        What: Looks up dev-controlnet-upscaler; asserts supports_controlnet and
              config_method.
        Test: assert MODEL_REGISTRY["dev-controlnet-upscaler"].config_method ==
              "dev_controlnet_upscaler".
        """
        assert "dev-controlnet-upscaler" in MODEL_REGISTRY
        spec = MODEL_REGISTRY["dev-controlnet-upscaler"]
        assert spec.supports_controlnet is True
        assert spec.config_method == "dev_controlnet_upscaler"
        assert spec.supports_negative_prompt is False
        assert spec.default_steps == 20

    def test_non_controlnet_models_have_false_flag(self) -> None:
        """Models without ControlNet support have supports_controlnet=False.

        Why: Default must be False so existing models are unaffected by the new flag.
        What: Checks dev, schnell, qwen, ideogram; asserts all have
              supports_controlnet=False.
        Test: for model in ("dev", "schnell", "qwen"): assert not supports_controlnet.
        """
        for model_name in ("dev", "schnell", "qwen", "zimage-turbo", "ideogram"):
            assert not MODEL_REGISTRY[model_name].supports_controlnet, (
                f"Expected {model_name!r} to have supports_controlnet=False"
            )


# ---------------------------------------------------------------------------
# 2. GenerationRequest.controlnet_strength validation
# ---------------------------------------------------------------------------


class TestControlnetStrengthValidation:
    """controlnet_strength must be None or in [0.0, 1.0]."""

    def test_none_accepted(self) -> None:
        """None controlnet_strength is accepted — mflux defaults to 1.0.

        Why: Most ControlNet calls omit explicit strength; None must not raise.
        What: Creates req with controlnet_strength=None; asserts field is None.
        Test: assert req.controlnet_strength is None.
        """
        req = _make_req(controlnet_strength=None)
        assert req.controlnet_strength is None

    def test_zero_accepted(self) -> None:
        """0.0 controlnet_strength is accepted (lower bound).

        Why: 0.0 is valid (ignores the control image entirely).
        What: Creates req with controlnet_strength=0.0; asserts field == 0.0.
        Test: assert req.controlnet_strength == 0.0.
        """
        req = _make_req(controlnet_strength=0.0)
        assert req.controlnet_strength == 0.0

    def test_one_accepted(self) -> None:
        """1.0 controlnet_strength is accepted (upper bound — full conditioning).

        Why: 1.0 is the mflux default when no strength is specified.
        What: Creates req with controlnet_strength=1.0; asserts field == 1.0.
        Test: assert req.controlnet_strength == 1.0.
        """
        req = _make_req(controlnet_strength=1.0)
        assert req.controlnet_strength == 1.0

    def test_midpoint_accepted(self) -> None:
        """0.5 controlnet_strength is accepted (midpoint).

        Why: Boundary test for an intermediate valid value.
        What: Creates req with controlnet_strength=0.5; asserts field == 0.5.
        Test: assert req.controlnet_strength == 0.5.
        """
        req = _make_req(controlnet_strength=0.5)
        assert req.controlnet_strength == 0.5

    def test_negative_rejected(self) -> None:
        """Negative controlnet_strength raises ValidationError.

        Why: Negative conditioning strength is undefined in the ControlNet API.
        What: Attempts controlnet_strength=-0.1; expects ValidationError.
        Test: pytest.raises(ValidationError).
        """
        with pytest.raises(ValidationError):
            _make_req(controlnet_strength=-0.1)

    def test_above_one_rejected(self) -> None:
        """controlnet_strength > 1.0 raises ValidationError.

        Why: Values above 1.0 exceed the valid ControlNet conditioning range.
        What: Attempts controlnet_strength=1.1; expects ValidationError.
        Test: pytest.raises(ValidationError).
        """
        with pytest.raises(ValidationError):
            _make_req(controlnet_strength=1.1)


# ---------------------------------------------------------------------------
# 3. GenerationRequest.control_image field
# ---------------------------------------------------------------------------


class TestControlImageField:
    """control_image accepts None and path strings."""

    def test_none_accepted(self) -> None:
        """None control_image is accepted (default — no ControlNet).

        Why: Most requests are pure t2i; control_image=None must not raise.
        What: Creates req with control_image=None; asserts field is None.
        Test: assert req.control_image is None.
        """
        req = _make_req(control_image=None)
        assert req.control_image is None

    def test_path_string_accepted(self) -> None:
        """A path string is accepted as control_image.

        Why: Users pass filesystem paths as strings from the CLI.
        What: Creates req with control_image="/path/to/edge.png"; asserts stored.
        Test: assert req.control_image == "/path/to/edge.png".
        """
        req = _make_req(control_image="/path/to/edge.png")
        assert req.control_image == "/path/to/edge.png"


# ---------------------------------------------------------------------------
# 4. CLI validation: --control-image on unsupported model → exit 1
# ---------------------------------------------------------------------------


class TestCliControlImageModelGuard:
    """CLI rejects --control-image on non-ControlNet models."""

    def test_control_image_on_dev_exits_one(self, tmp_path: Path) -> None:
        """--control-image on the plain 'dev' model exits 1 with clear error.

        Why: 'dev' uses Flux1 not Flux1Controlnet — passing a control image
             would cause a cryptic mflux error deep inside model loading.
        What: Invokes CLI with --model dev --control-image edge.png;
              asserts exit_code == 1 and "ControlNet" in output.
        Test: assert result.exit_code == 1.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev",
                "--control-image",
                str(fake_edge),
            ],
        )
        assert result.exit_code == 1
        assert "ControlNet" in result.output or "controlnet" in result.output.lower()

    def test_control_image_on_schnell_exits_one(self, tmp_path: Path) -> None:
        """--control-image on plain 'schnell' exits 1 (not ControlNet-capable).

        Why: Same guard as 'dev' — model must have supports_controlnet=True.
        What: Invokes CLI with --model schnell --control-image edge.png;
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "schnell",
                "--control-image",
                str(fake_edge),
            ],
        )
        assert result.exit_code == 1

    def test_control_image_on_qwen_exits_one(self, tmp_path: Path) -> None:
        """--control-image on 'qwen' exits 1 (not ControlNet-capable).

        Why: qwen is a different model family with no ControlNet adapter.
        What: Invokes CLI with --model qwen --control-image edge.png; exit 1.
        Test: assert result.exit_code == 1.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "qwen",
                "--control-image",
                str(fake_edge),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 5. CLI validation: --controlnet-strength without --control-image → exit 1
# ---------------------------------------------------------------------------


class TestCliControlnetStrengthRequiresControlImage:
    """CLI rejects --controlnet-strength when --control-image is absent."""

    def test_strength_without_control_image_exits_one(self) -> None:
        """--controlnet-strength without --control-image exits 1 with clear error.

        Why: Strength alone is meaningless without a control image — the user has
             almost certainly made a mistake.
        What: Invokes CLI with --controlnet-strength 0.8 and no --control-image;
              asserts exit_code == 1 and --control-image appears in output.
        Test: assert result.exit_code == 1; "--control-image" in result.output.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev-controlnet-canny",
                "--controlnet-strength",
                "0.8",
            ],
        )
        assert result.exit_code == 1
        assert "--control-image" in result.output


# ---------------------------------------------------------------------------
# 6. CLI validation: --controlnet-strength out of range → exit 1
# ---------------------------------------------------------------------------


class TestCliControlnetStrengthBounds:
    """CLI rejects --controlnet-strength outside [0.0, 1.0]."""

    def test_strength_above_one_exits_one(self, tmp_path: Path) -> None:
        """--controlnet-strength > 1.0 exits 1 with a clear error.

        Why: Values above 1.0 exceed the valid conditioning-scale range.
        What: Invokes CLI with --controlnet-strength 1.5; asserts exit_code 1.
        Test: assert result.exit_code == 1.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev-controlnet-canny",
                "--control-image",
                str(fake_edge),
                "--controlnet-strength",
                "1.5",
            ],
        )
        assert result.exit_code == 1

    def test_strength_negative_exits_one(self, tmp_path: Path) -> None:
        """--controlnet-strength < 0.0 exits 1.

        Why: Negative conditioning strength is undefined.
        What: Invokes CLI with --controlnet-strength -0.1; asserts exit_code 1.
        Test: assert result.exit_code == 1.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev-controlnet-canny",
                "--control-image",
                str(fake_edge),
                "--controlnet-strength",
                "-0.1",
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 7. CLI validation: --style-ref + --control-image mutual exclusion → exit 1
# ---------------------------------------------------------------------------


class TestCliMutualExclusionStyleRefControlImage:
    """--style-ref and --control-image cannot be used together."""

    def test_style_ref_and_control_image_exits_one(self, tmp_path: Path) -> None:
        """Combining --style-ref and --control-image exits 1.

        Why: Redux (--style-ref) and ControlNet (--control-image) are separate modes;
             combining them is unsupported in the mflux API.
        What: Invokes CLI with both --style-ref and --control-image;
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev",
                "--style-ref",
                str(fake_ref),
                "--control-image",
                str(fake_edge),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 7b. CLI validation: ControlNet model without --control-image exits 1 (Finding 1)
# ---------------------------------------------------------------------------


class TestCliControlnetRequiresControlImage:
    """ControlNet models without --control-image exit 1 with clear error (Finding 1 fix).

    Before the fix, these calls silently fell through to MFluxImageGenerator and
    caused a cryptic TypeError inside mflux when Flux1Controlnet was called
    without a controlnet_image_path.
    """

    def test_dev_controlnet_canny_without_control_image_exits_one(self) -> None:
        """dev-controlnet-canny with no --control-image exits 1 with clear error.

        Why: Locks in the Finding 1 regression fix — the bug was that a controlnet
             model without --control-image fell through to MFluxImageGenerator.
        What: Invokes CLI with only --model dev-controlnet-canny (no --control-image);
              asserts exit_code == 1 and error message mentions --control-image.
        Test: assert result.exit_code == 1.
              assert "--control-image" in result.output or "control-image" in result.output.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev-controlnet-canny",
            ],
        )
        assert result.exit_code == 1
        assert "control-image" in result.output.lower()

    def test_schnell_controlnet_canny_without_control_image_exits_one(self) -> None:
        """schnell-controlnet-canny with no --control-image exits 1.

        Why: All three ControlNet models must require --control-image; schnell variant
             was equally broken.
        What: Invokes CLI with --model schnell-controlnet-canny (no --control-image);
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "schnell-controlnet-canny",
            ],
        )
        assert result.exit_code == 1
        assert "control-image" in result.output.lower()

    def test_dev_controlnet_upscaler_without_control_image_exits_one(self) -> None:
        """dev-controlnet-upscaler with no --control-image exits 1.

        Why: Upscaler variant must also require --control-image.
        What: Invokes CLI with --model dev-controlnet-upscaler (no --control-image);
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev-controlnet-upscaler",
            ],
        )
        assert result.exit_code == 1
        assert "control-image" in result.output.lower()

    def test_empty_string_control_image_exits_one(self) -> None:
        """--control-image '' (empty string) exits 1 — coherent with Finding 2 fix.

        Why: is_controlnet uses `control_image is not None` so "" would have been
             routed to ControlnetImageGenerator, causing ValueError inside the
             generator instead of a clean CLI error.  The Finding 1 guard uses
             `not control_image` which rejects both None and "", making behavior
             coherent (Finding 2 fix).
        What: Invokes CLI with --model dev-controlnet-canny --control-image '';
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "a city skyline",
                "--model",
                "dev-controlnet-canny",
                "--control-image",
                "",
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 8. CLI routing: --control-image on dev-controlnet-canny exits 0
# ---------------------------------------------------------------------------


class TestCliControlnetRouting:
    """CLI routes --control-image to ControlnetImageGenerator and exits 0."""

    def test_control_image_on_dev_controlnet_canny_exits_zero(self, tmp_path: Path) -> None:
        """--control-image on dev-controlnet-canny exits 0 (happy path).

        Why: Confirms the CLI-to-ControlNet wiring is correct for the primary
             Canny conditioning model.
        What: Patches ControlnetImageGenerator; invokes CLI with
              --model dev-controlnet-canny --control-image edge.png;
              asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_cn = MagicMock()
        mock_cn.generate.return_value = fake_result

        with (
            patch("xgen.dispatch.ControlnetImageGenerator", return_value=mock_cn),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "a city skyline from above",
                    "--model",
                    "dev-controlnet-canny",
                    "--control-image",
                    str(fake_edge),
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"

    def test_control_image_on_schnell_controlnet_canny_exits_zero(self, tmp_path: Path) -> None:
        """--control-image on schnell-controlnet-canny exits 0.

        Why: Confirms the fast (4-step) Canny variant also routes correctly.
        What: Patches ControlnetImageGenerator; invokes CLI with
              --model schnell-controlnet-canny --control-image edge.png;
              asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_cn = MagicMock()
        mock_cn.generate.return_value = fake_result

        with (
            patch("xgen.dispatch.ControlnetImageGenerator", return_value=mock_cn),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "a city skyline from above",
                    "--model",
                    "schnell-controlnet-canny",
                    "--control-image",
                    str(fake_edge),
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"

    def test_control_image_on_dev_controlnet_upscaler_exits_zero(self, tmp_path: Path) -> None:
        """--control-image on dev-controlnet-upscaler exits 0 (Finding 3).

        Why: Catches registration typos in config_method="dev_controlnet_upscaler"
             that would fail silently if only canny models are routing-tested.
        What: Patches ControlnetImageGenerator; invokes CLI with
              --model dev-controlnet-upscaler --control-image edge.png;
              asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_cn = MagicMock()
        mock_cn.generate.return_value = fake_result

        with (
            patch("xgen.dispatch.ControlnetImageGenerator", return_value=mock_cn),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "a city skyline from above",
                    "--model",
                    "dev-controlnet-upscaler",
                    "--control-image",
                    str(fake_edge),
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"


# ---------------------------------------------------------------------------
# 9. CLI routing: fields forwarded to GenerationRequest
# ---------------------------------------------------------------------------


class TestCliControlnetFieldForwarding:
    """CLI correctly forwards control_image and controlnet_strength to the request."""

    def test_control_image_forwarded_to_request(self, tmp_path: Path) -> None:
        """--control-image path is forwarded to GenerationRequest.control_image.

        Why: Confirms the data pipeline from CLI flag to GenerationRequest is
             wired correctly — the generator must receive the actual path.
        What: Captures the GenerationRequest passed to the mock generator;
              asserts req.control_image == the provided path.
        Test: assert captured_req.control_image == str(fake_edge).
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_cn = MagicMock()
        captured_reqs: list[GenerationRequest] = []

        def capture_generate(req: GenerationRequest) -> Any:
            captured_reqs.append(req)
            return fake_result

        mock_cn.generate.side_effect = capture_generate

        with (
            patch("xgen.dispatch.ControlnetImageGenerator", return_value=mock_cn),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "a city skyline",
                    "--model",
                    "dev-controlnet-canny",
                    "--control-image",
                    str(fake_edge),
                ],
            )

        assert len(captured_reqs) == 1
        assert captured_reqs[0].control_image == str(fake_edge)

    def test_controlnet_strength_forwarded_to_request(self, tmp_path: Path) -> None:
        """--controlnet-strength value is forwarded in the GenerationRequest.

        Why: Confirms the strength knob reaches the generator unchanged.
        What: Invokes CLI with --controlnet-strength 0.7; captures req;
              asserts req.controlnet_strength == 0.7.
        Test: assert captured_reqs[0].controlnet_strength == 0.7.
        """
        fake_edge = tmp_path / "edge.png"
        fake_edge.write_bytes(b"EDGEPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_cn = MagicMock()
        captured_reqs: list[GenerationRequest] = []

        def capture_generate(req: GenerationRequest) -> Any:
            captured_reqs.append(req)
            return fake_result

        mock_cn.generate.side_effect = capture_generate

        with (
            patch("xgen.dispatch.ControlnetImageGenerator", return_value=mock_cn),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "a city skyline",
                    "--model",
                    "dev-controlnet-canny",
                    "--control-image",
                    str(fake_edge),
                    "--controlnet-strength",
                    "0.7",
                ],
            )

        assert len(captured_reqs) == 1
        assert captured_reqs[0].controlnet_strength == 0.7


# ---------------------------------------------------------------------------
# 10. ControlnetImageGenerator.generate() — mocked Flux1Controlnet
# ---------------------------------------------------------------------------


class TestControlnetGeneratorGenerate:
    """ControlnetImageGenerator calls mocked Flux1Controlnet with confirmed kwargs."""

    def test_generate_calls_controlnet_with_image_path(self, tmp_path: Path) -> None:
        """generate() passes controlnet_image_path to Flux1Controlnet.generate_image.

        Why: Confirms the confirmed mflux kwarg name (controlnet_image_path,
             not control_image or similar) is used correctly.
        What: Calls ControlnetImageGenerator.generate() with control_image="edge.png";
              asserts mock_cn_instance.generate_image was called with
              controlnet_image_path="edge.png".
        Test: assert call_kwargs["controlnet_image_path"] == "edge.png".
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            seed=42,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T0")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            result = gen.generate(req)

        assert result.path.exists()
        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert call_kwargs["controlnet_image_path"] == "edge.png"
        assert call_kwargs["seed"] == 42

    def test_generate_passes_controlnet_strength(self, tmp_path: Path) -> None:
        """generate() passes controlnet_strength to Flux1Controlnet.generate_image.

        Why: Confirms the strength value reaches mflux with the correct kwarg name.
        What: Calls generate() with controlnet_strength=0.6; asserts the value
              appears in generate_image call kwargs.
        Test: assert call_kwargs["controlnet_strength"] == 0.6.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            controlnet_strength=0.6,
            seed=7,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T1")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert call_kwargs["controlnet_strength"] == 0.6

    def test_generate_default_strength_is_one(self, tmp_path: Path) -> None:
        """generate() defaults controlnet_strength to 1.0 when not set.

        Why: mflux uses 1.0 as the default; passing it explicitly ensures
             consistent behaviour and a correct sidecar record.
        What: Calls generate() without controlnet_strength; asserts
              generate_image received controlnet_strength=1.0.
        Test: assert call_kwargs["controlnet_strength"] == 1.0.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            controlnet_strength=None,
            seed=99,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T2")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert call_kwargs["controlnet_strength"] == 1.0

    def test_generate_passes_scheduler_linear(self, tmp_path: Path) -> None:
        """generate() always passes scheduler="linear" to Flux1Controlnet.

        Why: ControlNet in mflux 0.18.0 requires scheduler="linear"; omitting
             it (or using the default "euler") produces degraded results.
        What: Calls generate(); asserts scheduler="linear" in call kwargs.
        Test: assert call_kwargs["scheduler"] == "linear".
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            seed=1,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T3")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert call_kwargs["scheduler"] == "linear"

    def test_generate_no_negative_prompt_passed(self, tmp_path: Path) -> None:
        """generate() does NOT pass negative_prompt to Flux1Controlnet.

        Why: Flux1Controlnet.generate_image does not accept negative_prompt;
             passing it would raise a TypeError at runtime.
        What: Calls generate(); asserts "negative_prompt" not in call kwargs.
        Test: assert "negative_prompt" not in call_kwargs.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            seed=1,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T4")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert "negative_prompt" not in call_kwargs

    def test_generate_uses_correct_model_config(self, tmp_path: Path) -> None:
        """generate() passes ModelConfig.dev_controlnet_canny() as model_config kwarg.

        Why: Flux1Controlnet requires the dedicated ControlNet ModelConfig which
             loads the Canny adapter weights alongside Flux dev.
             Using ModelConfig.dev() would fail at model init.
        What: Calls generate() with model="dev-controlnet-canny"; asserts the return
              value of mock_model_config.dev_controlnet_canny() was passed as the
              model_config= kwarg to the Flux1Controlnet constructor.
        Test: assert mock_cn_cls.call_args.kwargs["model_config"] is
              mock_model_config.dev_controlnet_canny.return_value.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, _, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            seed=1,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T5")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        assert (
            mock_cn_cls.call_args.kwargs["model_config"]
            is mock_model_config.dev_controlnet_canny.return_value
        )

    def test_generate_schnell_omits_guidance(self, tmp_path: Path) -> None:
        """generate() omits guidance kwarg for schnell-controlnet-canny (guidance-free).

        Why: schnell is guidance-free; passing a float guidance to
             Flux1Controlnet.generate_image with the schnell config would be ignored
             at best and raise an error at worst.
        What: Calls generate() with model="schnell-controlnet-canny";
              asserts "guidance" not in generate_image call kwargs.
        Test: assert "guidance" not in call_kwargs.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="schnell-controlnet-canny",
            control_image="edge.png",
            seed=1,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T6")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert "guidance" not in call_kwargs

    def test_generate_schnell_warns_when_guidance_passed(self, tmp_path: Path) -> None:
        """generate() emits a yellow warning when guidance is passed to guidance-free model.

        Why: Silent discard of --guidance on schnell-controlnet-canny is confusing;
             the user should learn their flag had no effect (Finding 4 fix).
        What: Patches rprint to capture output; calls generate() with
              model="schnell-controlnet-canny" and req.guidance=3.0;
              asserts a warning mentioning "guidance" was printed and generation
              still succeeds (guidance omitted from generate_image call).
        Test: assert any("guidance" in msg.lower() for msg in printed).
              assert result.path.exists().
              assert "guidance" not in call_kwargs.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="schnell-controlnet-canny",
            control_image="edge.png",
            guidance=3.0,  # explicitly passed but will be ignored (guidance-free model)
            seed=1,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "TW")
        printed: list[str] = []

        with (
            patch(
                "xgen.generators.controlnet.rprint",
                side_effect=lambda *a, **kw: printed.append(str(a[0])),
            ),
            patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)),
        ):
            result = gen.generate(req)

        assert result.path.exists()
        assert any("guidance" in msg.lower() for msg in printed), (
            f"Expected guidance warning in rprint output, got: {printed}"
        )
        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert "guidance" not in call_kwargs

    def test_generate_dev_includes_guidance(self, tmp_path: Path) -> None:
        """generate() includes guidance kwarg for dev-controlnet-canny (not guidance-free).

        Why: dev-controlnet-canny has default_guidance=4.0; it must be passed
             so mflux applies CFG correctly.
        What: Calls generate() with model="dev-controlnet-canny" and guidance=4.0;
              asserts guidance=4.0 in generate_image call kwargs.
        Test: assert call_kwargs["guidance"] == 4.0.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, mock_cn_instance, mock_model_config = _make_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            guidance=4.0,
            seed=1,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T7")

        with patch.dict("sys.modules", _patch_modules(mock_cn_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_cn_instance.generate_image.call_args.kwargs
        assert call_kwargs.get("guidance") == 4.0


# ---------------------------------------------------------------------------
# 11. JSON sidecar — ControlNet provenance
# ---------------------------------------------------------------------------


class TestControlnetSidecar:
    """JSON sidecar records ControlNet provenance when metadata=True."""

    def test_sidecar_has_controlnet_provenance(self, tmp_path: Path) -> None:
        """JSON sidecar contains controlnet.control_image and controlnet_strength.

        Why: Provenance tracking lets users reproduce or audit ControlNet runs.
        What: Calls generate() with metadata=True; reads the sidecar; asserts
              sidecar["controlnet"]["control_image"] and
              sidecar["controlnet"]["controlnet_strength"] are present.
        Test: assert sidecar["controlnet"]["control_image"] == "edge.png".
              assert sidecar["controlnet"]["controlnet_strength"] == 0.8.
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_cn_cls, mock_model_config)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            controlnet_strength=0.8,
            seed=42,
            metadata=True,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T8")

        with patch.dict("sys.modules", patch_mods):
            result = gen.generate(req)

        sidecar = result.path.with_suffix(".json")
        assert sidecar.exists(), "JSON sidecar was not written"
        meta = json.loads(sidecar.read_text())
        assert "controlnet" in meta, "controlnet key missing from sidecar"
        assert meta["controlnet"]["control_image"] == "edge.png"
        assert meta["controlnet"]["controlnet_strength"] == 0.8

    def test_sidecar_no_metadata_not_written(self, tmp_path: Path) -> None:
        """JSON sidecar is NOT written when metadata=False.

        Why: Users can suppress sidecars (--no-metadata); respecting this
             prevents unwanted file I/O.
        What: Calls generate() with metadata=False; asserts no .json sidecar.
        Test: assert not result.path.with_suffix(".json").exists().
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        mock_cn_cls, _, mock_model_config = _make_mock_modules(tmp_path)
        patch_mods = _patch_modules(mock_cn_cls, mock_model_config)

        req = GenerationRequest(
            prompt="a city skyline from above",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image="edge.png",
            seed=5,
            metadata=False,
        )

        gen = ControlnetImageGenerator(_now_tag_fn=lambda: "T9")

        with patch.dict("sys.modules", patch_mods):
            result = gen.generate(req)

        assert not result.path.with_suffix(".json").exists()


# ---------------------------------------------------------------------------
# 12. ValueError when control_image is None/empty
# ---------------------------------------------------------------------------


class TestControlnetGeneratorValidation:
    """ControlnetImageGenerator.generate() raises ValueError for missing control image."""

    def test_none_control_image_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with control_image=None raises ValueError.

        Why: ControlnetImageGenerator must not silently fall back to t2i when no
             control image is provided — the caller routed here intentionally.
        What: Calls generate() with control_image=None; expects ValueError.
        Test: pytest.raises(ValueError, match="control image").
        """
        from xgen.generators.controlnet import ControlnetImageGenerator

        req = GenerationRequest(
            prompt="a city skyline",
            output_dir=tmp_path,
            model="dev-controlnet-canny",
            control_image=None,
            seed=1,
            metadata=False,
        )
        gen = ControlnetImageGenerator()
        with pytest.raises(ValueError, match="control image"):
            gen.generate(req)


# ---------------------------------------------------------------------------
# 13. Integration smoke (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_dev_controlnet_canny_real_generation(tmp_path: Path) -> None:
    """Real ControlNet Canny generation with dev-controlnet-canny model.

    Why: Confirms the end-to-end ControlNet pipeline produces a valid PNG when
         run against actual mflux Flux1Controlnet weights (not mocked).
    What: Creates a tiny solid-colour control image; invokes the image command
          with --model dev-controlnet-canny --control-image <edge.png> --width 128
          --height 128 --steps 2; asserts exit_code == 0 and a PNG exists.
         Requires dev-controlnet-canny adapter weights downloaded from HuggingFace
         (~3.6 GB adapter + ~20 GB Flux dev base).
    Test: result.exit_code == 0; len(generated_pngs) >= 1.
    """
    from PIL import Image as PILImage

    ctrl = tmp_path / "control.png"
    PILImage.new("RGB", (128, 128), color=(200, 100, 50)).save(ctrl)

    result = runner.invoke(
        app,
        [
            "image",
            "a futuristic building following the edge structure in the reference",
            "--model",
            "dev-controlnet-canny",
            "--control-image",
            str(ctrl),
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
    generated = [p for p in png_files if p != ctrl]
    assert generated, "No PNG was generated"
