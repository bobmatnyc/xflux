"""Unit tests for FLUX Redux style-reference mode.

All tests are OFFLINE — no model downloads, no network, no real mflux.
Flux1Redux and ModelConfig are monkeypatched via sys.modules.

Coverage:
  1. GenerationRequest.style_ref_images: list handling, empty/None.
  2. GenerationRequest.redux_strength: bounds validation (0.0–1.0).
  3. CLI --style-ref on dev routes to ReduxImageGenerator (mocked).
  4. CLI --style-ref on a non-Redux model (schnell) exits 1 with clear error.
  5. CLI --style-ref + --image together exits 1 (mutually exclusive).
  6. CLI --redux-strength out of range exits 1.
  7. ReduxImageGenerator.generate() calls mocked Flux1Redux with confirmed kwargs.
  8. JSON sidecar records redux provenance (style_ref_images, redux_strength).
  9. ReduxImageGenerator raises ValueError when style_ref_images is empty.
 10. Integration smoke: real Redux render (skipped by default).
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
from xgen.models import GenerationRequest

runner = CliRunner()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest with Redux fields; override via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a serene mountain lake at dusk",
        "output_dir": Path("/tmp/xgen-redux-test"),
        "metadata": False,
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_fake_result(tmp_path: Path) -> Any:
    """Return a fake ImageResult for mocking the ReduxImageGenerator."""
    from xgen.models import ImageResult

    fake_png = tmp_path / "out.png"
    fake_png.write_bytes(b"FAKEPNG")
    return ImageResult(
        path=fake_png,
        prompt="stub",
        seed=1,
        model="dev-redux",
        steps=20,
        guidance=3.5,
        width=64,
        height=64,
    )


# ---------------------------------------------------------------------------
# 1. GenerationRequest.style_ref_images
# ---------------------------------------------------------------------------


class TestStyleRefImages:
    """style_ref_images accepts a list of paths or None."""

    def test_none_accepted(self) -> None:
        """None style_ref_images is accepted (default — no Redux).

        Why: Most requests are pure t2i; style_ref_images=None must not raise.
        What: Creates req with style_ref_images=None; asserts field is None.
        Test: assert req.style_ref_images is None.
        """
        req = _make_req(style_ref_images=None)
        assert req.style_ref_images is None

    def test_single_path_accepted(self) -> None:
        """A single-element list is accepted.

        Why: Most Redux calls use one reference image.
        What: Creates req with style_ref_images=["ref.png"]; asserts field.
        Test: assert req.style_ref_images == ["ref.png"].
        """
        req = _make_req(style_ref_images=["ref.png"])
        assert req.style_ref_images == ["ref.png"]

    def test_multiple_paths_accepted(self) -> None:
        """A multi-element list is accepted (mflux supports multiple refs).

        Why: Flux1Redux.generate_image accepts list[Path|str] for all refs.
        What: Creates req with two paths; asserts both are stored.
        Test: assert len(req.style_ref_images) == 2.
        """
        req = _make_req(style_ref_images=["a.png", "b.png"])
        assert len(req.style_ref_images) == 2  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. GenerationRequest.redux_strength validation
# ---------------------------------------------------------------------------


class TestReduxStrengthValidation:
    """redux_strength must be None or in [0.0, 1.0]."""

    def test_none_accepted(self) -> None:
        """None (absent) redux_strength is accepted — mflux defaults to 1.0.

        Why: Most Redux calls omit explicit strength; None must not raise.
        What: Creates req with redux_strength=None; asserts field is None.
        Test: assert req.redux_strength is None.
        """
        req = _make_req(redux_strength=None)
        assert req.redux_strength is None

    def test_zero_accepted(self) -> None:
        """0.0 redux_strength is accepted (lower bound — ignore the reference).

        Why: 0.0 is valid even if it produces minimal style influence.
        What: Creates req with redux_strength=0.0; asserts field == 0.0.
        Test: assert req.redux_strength == 0.0.
        """
        req = _make_req(redux_strength=0.0)
        assert req.redux_strength == 0.0

    def test_one_accepted(self) -> None:
        """1.0 redux_strength is accepted (upper bound — full style influence).

        Why: 1.0 is the mflux default when no strength is specified.
        What: Creates req with redux_strength=1.0; asserts field == 1.0.
        Test: assert req.redux_strength == 1.0.
        """
        req = _make_req(redux_strength=1.0)
        assert req.redux_strength == 1.0

    def test_midpoint_accepted(self) -> None:
        """0.5 redux_strength is accepted (midpoint).

        Why: Boundary test for an intermediate value.
        What: Creates req with redux_strength=0.5; asserts field == 0.5.
        Test: assert req.redux_strength == 0.5.
        """
        req = _make_req(redux_strength=0.5)
        assert req.redux_strength == 0.5

    def test_negative_rejected(self) -> None:
        """Negative redux_strength raises ValidationError.

        Why: Negative values produce nonsensical embedding scale.
        What: Attempts redux_strength=-0.1; expects ValidationError.
        Test: pytest.raises(ValidationError).
        """
        with pytest.raises(ValidationError):
            _make_req(redux_strength=-0.1)

    def test_above_one_rejected(self) -> None:
        """redux_strength > 1.0 raises ValidationError.

        Why: Values above 1.0 exceed the valid scale range.
        What: Attempts redux_strength=1.1; expects ValidationError.
        Test: pytest.raises(ValidationError).
        """
        with pytest.raises(ValidationError):
            _make_req(redux_strength=1.1)


# ---------------------------------------------------------------------------
# 3. CLI routing: --style-ref on dev → ReduxImageGenerator
# ---------------------------------------------------------------------------


class TestCliReduxRouting:
    """CLI routes --style-ref to ReduxImageGenerator and exits 0."""

    def test_style_ref_on_dev_exits_zero(self, tmp_path: Path) -> None:
        """--style-ref on dev model exits 0 and calls ReduxImageGenerator.

        Why: Confirms the happy-path CLI-to-Redux wiring is correct.
        What: Patches ReduxImageGenerator; invokes CLI with --style-ref ref.png
              --model dev; asserts exit_code == 0.
        Test: assert result.exit_code == 0.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_redux = MagicMock()
        mock_redux.generate.return_value = fake_result

        with (
            patch("xgen.dispatch.ReduxImageGenerator", return_value=mock_redux),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            result = runner.invoke(
                app,
                [
                    "image",
                    "a mountain lake",
                    "--model",
                    "dev",
                    "--style-ref",
                    str(fake_ref),
                ],
            )
        assert result.exit_code == 0, f"Expected 0, got {result.exit_code}: {result.output}"

    def test_style_ref_passes_paths_to_generator(self, tmp_path: Path) -> None:
        """--style-ref path is forwarded to ReduxImageGenerator as style_ref_images.

        Why: Confirms the data pipeline from CLI flag to GenerationRequest is
             correctly wired — the generator must receive the actual path.
        What: Captures the GenerationRequest passed to mock_redux.generate();
              asserts req.style_ref_images contains the provided path.
        Test: assert str(fake_ref) in req.style_ref_images.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_redux = MagicMock()
        captured_reqs: list[GenerationRequest] = []

        def capture_generate(req: GenerationRequest) -> Any:
            captured_reqs.append(req)
            return fake_result

        mock_redux.generate.side_effect = capture_generate

        with (
            patch("xgen.dispatch.ReduxImageGenerator", return_value=mock_redux),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "a mountain lake",
                    "--model",
                    "dev",
                    "--style-ref",
                    str(fake_ref),
                ],
            )

        assert len(captured_reqs) == 1
        assert captured_reqs[0].style_ref_images == [str(fake_ref)]

    def test_redux_strength_forwarded(self, tmp_path: Path) -> None:
        """--redux-strength value is forwarded in the GenerationRequest.

        Why: Confirms the strength knob reaches the generator unchanged.
        What: Invokes CLI with --redux-strength 0.7; captures req; asserts value.
        Test: assert captured_reqs[0].redux_strength == 0.7.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")

        fake_result = _make_fake_result(tmp_path)
        mock_redux = MagicMock()
        captured_reqs: list[GenerationRequest] = []

        def capture_generate(req: GenerationRequest) -> Any:
            captured_reqs.append(req)
            return fake_result

        mock_redux.generate.side_effect = capture_generate

        with (
            patch("xgen.dispatch.ReduxImageGenerator", return_value=mock_redux),
            patch("xgen.cli.render_lock") as mock_lock,
        ):
            mock_lock.return_value.__enter__ = MagicMock(return_value=None)
            mock_lock.return_value.__exit__ = MagicMock(return_value=False)
            runner.invoke(
                app,
                [
                    "image",
                    "a mountain lake",
                    "--model",
                    "dev",
                    "--style-ref",
                    str(fake_ref),
                    "--redux-strength",
                    "0.7",
                ],
            )

        assert len(captured_reqs) == 1
        assert captured_reqs[0].redux_strength == 0.7


# ---------------------------------------------------------------------------
# 4. CLI guard: --style-ref on non-Redux model → exit 1
# ---------------------------------------------------------------------------


class TestCliReduxModelGuard:
    """CLI rejects --style-ref on non-Redux models with a clear error."""

    def test_style_ref_on_schnell_exits_one(self, tmp_path: Path) -> None:
        """--style-ref on schnell exits 1 with clear error about Redux capability.

        Why: schnell lacks the Redux adapter weights — using it silently would
             produce a confusing mflux error deep inside model loading.
        What: Invokes CLI with --model schnell --style-ref ref.png;
              asserts exit_code == 1 and "Redux" in output.
        Test: assert result.exit_code == 1; "Redux" in result.output.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a mountain lake",
                "--model",
                "schnell",
                "--style-ref",
                str(fake_ref),
            ],
        )
        assert result.exit_code == 1
        assert "Redux" in result.output or "redux" in result.output.lower()

    def test_style_ref_on_zimage_exits_one(self, tmp_path: Path) -> None:
        """--style-ref on zimage-turbo exits 1 (not Redux-capable).

        Why: Same guard as schnell — model must have supports_redux=True.
        What: Invokes CLI with --model zimage-turbo --style-ref ref.png;
              asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a mountain lake",
                "--model",
                "zimage-turbo",
                "--style-ref",
                str(fake_ref),
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 5. CLI guard: --style-ref + --image → exit 1
# ---------------------------------------------------------------------------


class TestCliReduxMutualExclusion:
    """--style-ref and --image cannot be used together."""

    def test_style_ref_and_image_exits_one(self, tmp_path: Path) -> None:
        """Combining --style-ref and --image exits 1 with mutual-exclusion error.

        Why: Redux style conditioning and img2img denoising are incompatible
             in mflux — Flux1Redux.generate_image has no image_path kwarg.
        What: Invokes CLI with both --style-ref and --image; asserts exit_code 1.
        Test: assert result.exit_code == 1.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        fake_src = tmp_path / "src.png"
        fake_src.write_bytes(b"SRCPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a mountain lake",
                "--model",
                "dev",
                "--style-ref",
                str(fake_ref),
                "--image",
                str(fake_src),
                "--strength",
                "0.8",
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 6. CLI guard: --redux-strength out of range → exit 1
# ---------------------------------------------------------------------------


class TestCliReduxStrengthBounds:
    """CLI rejects --redux-strength outside [0.0, 1.0]."""

    def test_redux_strength_above_one_exits_one(self, tmp_path: Path) -> None:
        """--redux-strength > 1.0 exits 1 with a clear error.

        Why: Values above 1.0 exceed the valid embedding-scale range.
        What: Invokes CLI with --redux-strength 1.5; asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a mountain lake",
                "--model",
                "dev",
                "--style-ref",
                str(fake_ref),
                "--redux-strength",
                "1.5",
            ],
        )
        assert result.exit_code == 1

    def test_redux_strength_negative_exits_one(self, tmp_path: Path) -> None:
        """--redux-strength < 0 exits 1.

        Why: Negative scale is nonsensical for embedding weighting.
        What: Invokes CLI with --redux-strength -0.1; asserts exit_code == 1.
        Test: assert result.exit_code == 1.
        """
        fake_ref = tmp_path / "ref.png"
        fake_ref.write_bytes(b"REFPNG")
        result = runner.invoke(
            app,
            [
                "image",
                "a mountain lake",
                "--model",
                "dev",
                "--style-ref",
                str(fake_ref),
                "--redux-strength",
                "-0.1",
            ],
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 6b. CLI guard: --redux-strength without --style-ref → exit 1
# ---------------------------------------------------------------------------


class TestCliReduxStrengthRequiresStyleRef:
    """CLI rejects --redux-strength when --style-ref is absent."""

    def test_redux_strength_without_style_ref_exits_one(self) -> None:
        """--redux-strength without --style-ref exits 1 with a clear error message.

        Why: Without --style-ref, Redux is not active; the user has almost
             certainly made a mistake rather than intentionally passing a
             strength for a plain t2i run.
        What: Invokes CLI with --redux-strength 0.7 and no --style-ref;
              asserts exit_code == 1 and the error text names --style-ref.
        Test: assert result.exit_code == 1; "--style-ref" in result.output.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "x",
                "--model",
                "dev",
                "--redux-strength",
                "0.7",
            ],
        )
        assert result.exit_code == 1
        assert "--style-ref" in result.output

    def test_redux_strength_out_of_range_without_style_ref_exits_one(self) -> None:
        """Out-of-range --redux-strength without --style-ref exits 1, not a traceback.

        Why: An out-of-range value (e.g. 1.5) must not reach GenerationRequest
             and produce an opaque pydantic ValidationError.  The missing
             --style-ref guard must fire first.
        What: Invokes CLI with --redux-strength 1.5 and no --style-ref;
              asserts exit_code == 1 (not an unhandled exception / traceback).
        Test: assert result.exit_code == 1; result.exception is None.
        """
        result = runner.invoke(
            app,
            [
                "image",
                "x",
                "--model",
                "dev",
                "--redux-strength",
                "1.5",
            ],
        )
        assert result.exit_code == 1
        # SystemExit(1) from typer.Exit is a controlled exit, not a traceback.
        # Confirm no unhandled exception (e.g. pydantic ValidationError) leaked.
        assert result.exception is None or isinstance(result.exception, SystemExit)


# ---------------------------------------------------------------------------
# 7. ReduxImageGenerator.generate() — mocked Flux1Redux
# ---------------------------------------------------------------------------


class TestReduxGeneratorGenerate:
    """ReduxImageGenerator calls mocked Flux1Redux with confirmed kwargs."""

    def _build_mock_modules(
        self,
        tmp_path: Path,
    ) -> tuple[MagicMock, MagicMock, MagicMock]:
        """Build mock redux class, instance, and ModelConfig.

        Why: Provides reusable mock infrastructure so individual tests can
             focus on specific assertion rather than setup boilerplate.
        What: Creates a fake PIL image that saves to tmp_path/out.png,
              wires a mock Flux1Redux class that returns a GeneratedImage-like
              mock, and a mock ModelConfig with .dev_redux().
        Test: Used internally by test methods.
        """
        fake_pil = MagicMock()

        def fake_save(path: Path) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"FAKEPNG")

        fake_pil.save = fake_save

        fake_generated_image = MagicMock()
        fake_generated_image.image = fake_pil

        mock_redux_instance = MagicMock()
        mock_redux_instance.generate_image.return_value = fake_generated_image
        mock_redux_cls = MagicMock(return_value=mock_redux_instance)

        mock_model_config = MagicMock()
        mock_model_config.dev_redux.return_value = MagicMock()

        return mock_redux_cls, mock_redux_instance, mock_model_config

    def _patch_modules(
        self,
        mock_redux_cls: MagicMock,
        mock_model_config: MagicMock,
    ) -> dict[str, Any]:
        """Return a sys.modules patch dict for mflux Redux imports.

        Why: Avoids real mflux import so tests run offline on any platform.
        What: Maps the confirmed import paths to mocks that intercept lazy
              imports inside ReduxImageGenerator.generate().
        Test: Used internally by test methods.
        """
        return {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.flux": MagicMock(),
            "mflux.models.flux.variants": MagicMock(),
            "mflux.models.flux.variants.redux": MagicMock(),
            "mflux.models.flux.variants.redux.flux_redux": MagicMock(Flux1Redux=mock_redux_cls),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
        }

    def test_generate_calls_redux_with_image_paths(self, tmp_path: Path) -> None:
        """generate() passes redux_image_paths to Flux1Redux.generate_image.

        Why: Confirms the confirmed mflux Redux kwarg name is used correctly
             (redux_image_paths, not style_ref_images or similar).
        What: Calls ReduxImageGenerator.generate() with style_ref_images=["ref.png"];
              asserts mock_redux_instance.generate_image was called with
              redux_image_paths containing Path("ref.png").
        Test: assert call_kwargs["redux_image_paths"] == [Path("ref.png")].
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, mock_redux_instance, mock_model_config = self._build_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a serene mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["ref.png"],
            seed=42,
            metadata=False,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T0")

        with patch.dict("sys.modules", self._patch_modules(mock_redux_cls, mock_model_config)):
            result = gen.generate(req)

        assert result.path.exists()
        call_kwargs = mock_redux_instance.generate_image.call_args.kwargs
        assert call_kwargs["redux_image_paths"] == [Path("ref.png")]
        assert call_kwargs["seed"] == 42

    def test_generate_passes_strengths_when_set(self, tmp_path: Path) -> None:
        """generate() passes redux_image_strengths when redux_strength is set.

        Why: Confirms the strength scaling reaches mflux with correct list form.
             mflux expects list[float] not a scalar.
        What: Calls generate() with redux_strength=0.6 and one ref image;
              asserts redux_image_strengths==[0.6] was passed.
        Test: assert call_kwargs["redux_image_strengths"] == [0.6].
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, mock_redux_instance, mock_model_config = self._build_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a serene mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["ref.png"],
            redux_strength=0.6,
            seed=7,
            metadata=False,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T1")

        with patch.dict("sys.modules", self._patch_modules(mock_redux_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_redux_instance.generate_image.call_args.kwargs
        assert call_kwargs["redux_image_strengths"] == [0.6]

    def test_generate_strengths_none_when_not_set(self, tmp_path: Path) -> None:
        """generate() passes redux_image_strengths=None when redux_strength absent.

        Why: When the user omits --redux-strength, mflux defaults each image
             to 1.0 internally; passing None is the correct way to communicate this.
        What: Calls generate() without redux_strength; asserts strengths=None.
        Test: assert call_kwargs["redux_image_strengths"] is None.
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, mock_redux_instance, mock_model_config = self._build_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a serene mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["ref.png"],
            redux_strength=None,
            seed=99,
            metadata=False,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T2")

        with patch.dict("sys.modules", self._patch_modules(mock_redux_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_redux_instance.generate_image.call_args.kwargs
        assert call_kwargs["redux_image_strengths"] is None

    def test_generate_uses_dev_redux_model_config(self, tmp_path: Path) -> None:
        """generate() passes ModelConfig.dev_redux() return value as model_config kwarg.

        Why: Flux1Redux requires the dedicated dev-redux ModelConfig which
             loads the SigLIP + ReduxEncoder adapter weights alongside Flux dev.
             Using ModelConfig.dev() would fail at model init.
        What: Calls generate(); asserts the return value of mock_model_config.dev_redux()
              was passed as the model_config= kwarg to the Flux1Redux constructor.
        Test: assert mock_redux_cls.call_args.kwargs["model_config"] is
              mock_model_config.dev_redux.return_value.
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, _, mock_model_config = self._build_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a serene mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["ref.png"],
            seed=1,
            metadata=False,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T3")

        with patch.dict("sys.modules", self._patch_modules(mock_redux_cls, mock_model_config)):
            gen.generate(req)

        assert (
            mock_redux_cls.call_args.kwargs["model_config"]
            is mock_model_config.dev_redux.return_value
        )

    def test_generate_broadcasts_strength_to_multiple_refs(self, tmp_path: Path) -> None:
        """generate() broadcasts redux_strength uniformly to all N reference images.

        Why: Confirms the N>1 broadcast logic — each image in the list must
             receive the same scalar, not just the first one.
        What: Calls generate() with style_ref_images=["a.png","b.png"] and
              redux_strength=0.5; asserts redux_image_paths and
              redux_image_strengths match the expected broadcast values.
        Test: assert call_kwargs["redux_image_paths"] == [Path("a.png"), Path("b.png")]
              assert call_kwargs["redux_image_strengths"] == [0.5, 0.5]
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, mock_redux_instance, mock_model_config = self._build_mock_modules(tmp_path)

        req = GenerationRequest(
            prompt="a serene mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["a.png", "b.png"],
            redux_strength=0.5,
            seed=77,
            metadata=False,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T6")

        with patch.dict("sys.modules", self._patch_modules(mock_redux_cls, mock_model_config)):
            gen.generate(req)

        call_kwargs = mock_redux_instance.generate_image.call_args.kwargs
        assert call_kwargs["redux_image_paths"] == [Path("a.png"), Path("b.png")]
        assert call_kwargs["redux_image_strengths"] == [0.5, 0.5]


# ---------------------------------------------------------------------------
# 8. JSON sidecar — Redux provenance
# ---------------------------------------------------------------------------


class TestReduxSidecar:
    """JSON sidecar records Redux provenance when metadata=True."""

    def _build_mock_modules(self, tmp_path: Path) -> tuple[MagicMock, MagicMock]:
        """Build minimal mock infrastructure for sidecar tests."""
        fake_pil = MagicMock()

        def fake_save(path: Path) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"FAKEPNG")

        fake_pil.save = fake_save
        fake_generated_image = MagicMock()
        fake_generated_image.image = fake_pil

        mock_redux_instance = MagicMock()
        mock_redux_instance.generate_image.return_value = fake_generated_image
        mock_redux_cls = MagicMock(return_value=mock_redux_instance)
        mock_model_config = MagicMock()

        return mock_redux_cls, mock_model_config

    def test_sidecar_has_redux_provenance(self, tmp_path: Path) -> None:
        """JSON sidecar contains redux.style_ref_images and redux.redux_strength.

        Why: Provenance tracking lets users reproduce or audit Redux runs.
        What: Calls generate() with metadata=True; reads the sidecar; asserts
              sidecar["redux"]["style_ref_images"] matches the input paths and
              sidecar["redux"]["redux_strength"] matches the input value.
        Test: assert sidecar["redux"]["style_ref_images"] == ["ref.png"].
              assert sidecar["redux"]["redux_strength"] == 0.8.
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, mock_model_config = self._build_mock_modules(tmp_path)
        patch_modules = {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.flux": MagicMock(),
            "mflux.models.flux.variants": MagicMock(),
            "mflux.models.flux.variants.redux": MagicMock(),
            "mflux.models.flux.variants.redux.flux_redux": MagicMock(Flux1Redux=mock_redux_cls),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
        }

        req = GenerationRequest(
            prompt="a serene mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["ref.png"],
            redux_strength=0.8,
            seed=42,
            metadata=True,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T4")

        with patch.dict("sys.modules", patch_modules):
            result = gen.generate(req)

        sidecar = result.path.with_suffix(".json")
        assert sidecar.exists(), "JSON sidecar was not written"
        meta = json.loads(sidecar.read_text())
        assert "redux" in meta, "redux key missing from sidecar"
        assert meta["redux"]["style_ref_images"] == ["ref.png"]
        assert meta["redux"]["redux_strength"] == 0.8

    def test_sidecar_strengths_list_recorded(self, tmp_path: Path) -> None:
        """Sidecar records the expanded redux_image_strengths list.

        Why: The list form ([0.8]) is what was actually passed to mflux,
             not just the scalar — recording it aids reproducibility.
        What: Calls generate() with redux_strength=0.8 and one ref;
              asserts sidecar["redux"]["redux_image_strengths"] == [0.8].
        Test: assert sidecar["redux"]["redux_image_strengths"] == [0.8].
        """
        from xgen.generators.redux import ReduxImageGenerator

        mock_redux_cls, mock_model_config = self._build_mock_modules(tmp_path)
        patch_modules = {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.flux": MagicMock(),
            "mflux.models.flux.variants": MagicMock(),
            "mflux.models.flux.variants.redux": MagicMock(),
            "mflux.models.flux.variants.redux.flux_redux": MagicMock(Flux1Redux=mock_redux_cls),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=mock_model_config),
        }

        req = GenerationRequest(
            prompt="mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=["ref.png"],
            redux_strength=0.8,
            seed=5,
            metadata=True,
        )

        gen = ReduxImageGenerator(_now_tag_fn=lambda: "T5")
        with patch.dict("sys.modules", patch_modules):
            result = gen.generate(req)

        meta = json.loads(result.path.with_suffix(".json").read_text())
        assert meta["redux"]["redux_image_strengths"] == [0.8]


# ---------------------------------------------------------------------------
# 9. ValueError when style_ref_images is empty/None
# ---------------------------------------------------------------------------


class TestReduxGeneratorValidation:
    """ReduxImageGenerator.generate() raises ValueError for empty/None refs."""

    def test_empty_style_ref_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with style_ref_images=[] raises ValueError.

        Why: An empty list provides no reference images — mflux would fail with
             a cryptic error inside Flux1Redux; raising early is cleaner.
        What: Calls generate() with style_ref_images=[]; expects ValueError.
        Test: pytest.raises(ValueError, match="reference image").
        """
        from xgen.generators.redux import ReduxImageGenerator

        req = GenerationRequest(
            prompt="a mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=[],
            seed=1,
            metadata=False,
        )
        gen = ReduxImageGenerator()
        with pytest.raises(ValueError, match="reference image"):
            gen.generate(req)

    def test_none_style_ref_raises_value_error(self, tmp_path: Path) -> None:
        """generate() with style_ref_images=None raises ValueError.

        Why: ReduxImageGenerator must not silently fall back to t2i when no
             reference is provided — the caller routed here intentionally.
        What: Calls generate() with style_ref_images=None; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        from xgen.generators.redux import ReduxImageGenerator

        req = GenerationRequest(
            prompt="a mountain lake",
            output_dir=tmp_path,
            model="dev",
            style_ref_images=None,
            seed=1,
            metadata=False,
        )
        gen = ReduxImageGenerator()
        with pytest.raises(ValueError):
            gen.generate(req)


# ---------------------------------------------------------------------------
# 10. Integration smoke (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_redux_real_generation(tmp_path: Path) -> None:
    """Real Redux style-reference generation with dev-redux model.

    Why: Confirms the end-to-end Redux pipeline produces a valid PNG when
         run against actual mflux Flux1Redux weights (not mocked).
    What: Creates a tiny solid-colour reference image; invokes the image
          command with --model dev --style-ref <ref.png> --width 128
          --height 128 --steps 2; asserts exit_code == 0 and a PNG exists.
         Requires dev-redux model weights cached locally (~20 GB).
    Test: result.exit_code == 0; len(png_files) >= 1.
    """
    from PIL import Image as PILImage

    ref = tmp_path / "ref.png"
    PILImage.new("RGB", (64, 64), color=(200, 100, 50)).save(ref)

    result = runner.invoke(
        app,
        [
            "image",
            "a vibrant sunset over the ocean in the style of the reference",
            "--model",
            "dev",
            "--style-ref",
            str(ref),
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
    generated = [p for p in png_files if p != ref]
    assert generated, "No PNG was generated"
