"""Unit tests for the request_builder module (no CliRunner, no mflux).

Why: build_image_request() is the shared resolution core used by both the CLI
     and the forthcoming Python API. Testing it directly (without Typer) lets us
     verify mode detection, guard error messages, and precedence logic in pure Python.
What: Exercises ImageRequestError for invalid inputs, GenerationMode selection,
     preset/theme precedence (explicit_* flags), and GenerationRequest field values.
Test: All tests are offline-safe — no model downloads, no generation, no mflux.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from xgen.config import AppConfig
from xgen.models import GenerationRequest
from xgen.request_builder import (
    ImageRequestError,
    build_image_request,
)

# ---------------------------------------------------------------------------
# Helper: minimal valid kwargs for build_image_request
# ---------------------------------------------------------------------------


def _minimal_kwargs(**overrides: object) -> dict[str, object]:
    """Return the minimum kwargs needed to get a successful build_image_request call.

    Why: Avoids repeating all required params in every test; callers override
         just the one parameter under test.
    What: Defaults to model='dev', a valid prompt, and no optional modes.
    Test: Tests use this as the base and override specific fields.
    """
    base: dict[str, object] = {
        "prompt": "a red fox in snow",
        "model": "dev",
        "input_image": None,
        "strength": None,
        "steps": None,
        "guidance": None,
        "width": 1152,
        "height": 1536,
        "quantize": None,
        "seed": None,
        "output_dir": Path("outputs"),
        "raw_prompt": False,
        "style_ref": None,
        "redux_strength": None,
        "control_image": None,
        "controlnet_strength": None,
        "mask": None,
        "theme_name": None,
        "preset_name": None,
        "config": AppConfig(),
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# ImageRequestError
# ---------------------------------------------------------------------------


class TestImageRequestError:
    """ImageRequestError carries rich_message and exit_code attributes."""

    def test_default_exit_code_is_one(self) -> None:
        """Why: The CLI maps all validation errors to exit code 1; this must be the default.
        What: Construct without exit_code; assert exit_code == 1.
        Test: Direct construction + attribute check.
        """
        err = ImageRequestError("some message")
        assert err.exit_code == 1

    def test_custom_exit_code(self) -> None:
        """Why: Ensures the exit_code plumbing works for any future non-1 errors.
        What: Construct with exit_code=2; assert exit_code == 2.
        Test: Direct construction + attribute check.
        """
        err = ImageRequestError("msg", exit_code=2)
        assert err.exit_code == 2

    def test_rich_message_matches_constructor_arg(self) -> None:
        """Why: cli.py passes e.rich_message to rprint — must equal the original message.
        What: Construct with a Rich-markup string; assert rich_message matches.
        Test: Direct construction + attribute check.
        """
        msg = "[red]Error: unknown --model 'foo'.[/red]"
        err = ImageRequestError(msg)
        assert err.rich_message == msg

    def test_is_subclass_of_exception(self) -> None:
        """Why: cli.py catches ImageRequestError; it must be catchable as Exception.
        What: Assert isinstance(err, Exception) is True.
        Test: Direct construction + isinstance check.
        """
        err = ImageRequestError("msg")
        assert isinstance(err, Exception)


# ---------------------------------------------------------------------------
# Basic mode detection
# ---------------------------------------------------------------------------


class TestModeDetection:
    """GenerationMode returned by build_image_request reflects the active flags."""

    def test_plain_t2i_returns_plain(self) -> None:
        """Why: Default text-to-image call with model='dev' must dispatch to 'plain'.
        What: No special flags; assert mode == 'plain'.
        Test: Call build_image_request with minimal kwargs, check mode.
        """
        req, mode = build_image_request(**_minimal_kwargs())  # type: ignore[arg-type]
        assert mode == "plain"
        assert isinstance(req, GenerationRequest)

    def test_style_ref_returns_redux(self) -> None:
        """Why: --style-ref activates Redux mode; must be reflected in mode literal.
        What: Pass style_ref=['ref.png'], model='dev'; assert mode == 'redux'.
        Test: Call with style_ref set; check mode.
        """
        _, mode = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(style_ref=["ref.png"])
        )
        assert mode == "redux"

    def test_mask_returns_fill(self) -> None:
        """Why: --mask on a Fill model must dispatch to 'fill'.
        What: Pass mask=<path>, model='dev-fill', input_image=<path>; assert mode == 'fill'.
        Test: Call with mask + input_image on dev-fill; check mode.
        """
        _, mode = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                model="dev-fill",
                mask=Path("mask.png"),
                input_image="source.png",
            )
        )
        assert mode == "fill"

    def test_kontext_model_with_image_returns_kontext(self) -> None:
        """Why: dev-kontext + --image activates Kontext mode.
        What: Pass model='dev-kontext', input_image='src.png'; assert mode == 'kontext'.
        Test: Call with kontext model + image; check mode.
        """
        _, mode = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                model="dev-kontext",
                input_image="source.png",
            )
        )
        assert mode == "kontext"

    def test_control_image_with_controlnet_model_returns_controlnet(self) -> None:
        """Why: --control-image with a controlnet model must dispatch to 'controlnet'.
        What: Pass control_image='edge.png', model='dev-controlnet-canny'; assert mode == 'controlnet'.
        Test: Call with controlnet model + control_image; check mode.
        """
        _, mode = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                model="dev-controlnet-canny",
                control_image="edge.png",
            )
        )
        assert mode == "controlnet"

    def test_img2img_returns_plain(self) -> None:
        """Why: img2img (--image + --strength) is handled internally by MFluxImageGenerator;
        the mode remains 'plain' to route to the standard generator.
        What: Pass input_image + strength on model='dev'; assert mode == 'plain'.
        Test: Call with input_image + strength; check mode.
        """
        _, mode = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                input_image="source.png",
                strength=0.8,
            )
        )
        assert mode == "plain"


# ---------------------------------------------------------------------------
# Guard errors: messages must match the original cli.py messages exactly
# ---------------------------------------------------------------------------


class TestGuardErrorMessages:
    """Each guard raises ImageRequestError with the exact same message as the old cli.py."""

    def test_unknown_model_raises(self) -> None:
        """Why: cli.py raised rprint+Exit for unknown models; request_builder must raise ImageRequestError.
        What: Pass model='not-a-real-model'; assert ImageRequestError and 'Supported' in message.
        Test: pytest.raises + str(e.value) check.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(**_minimal_kwargs(model="not-a-real-model"))  # type: ignore[arg-type]
        assert "Supported" in exc_info.value.rich_message

    def test_style_ref_and_image_together_raises(self) -> None:
        """Why: --style-ref and --image are mutually exclusive; guard must fire.
        What: Pass style_ref=['ref.png'] and input_image='src.png'; assert ImageRequestError.
        Test: pytest.raises; check message contains 'cannot be used together'.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(
                    style_ref=["ref.png"],
                    input_image="src.png",
                )
            )
        assert "--style-ref and --image cannot be used together" in exc_info.value.rich_message

    def test_style_ref_on_non_redux_model_raises(self) -> None:
        """Why: Redux requires model='dev'; using schnell must raise.
        What: Pass style_ref=['ref.png'], model='schnell'; assert ImageRequestError.
        Test: pytest.raises; check message mentions Redux-capable models.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(
                    style_ref=["ref.png"],
                    model="schnell",
                )
            )
        assert "does not support Redux style-reference" in exc_info.value.rich_message

    def test_redux_strength_without_style_ref_raises(self) -> None:
        """Why: --redux-strength without --style-ref is an error.
        What: Pass redux_strength=0.5 with no style_ref; assert ImageRequestError.
        Test: pytest.raises; check message.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(redux_strength=0.5)
            )
        assert "--redux-strength requires --style-ref" in exc_info.value.rich_message

    def test_strength_without_image_raises(self) -> None:
        """Why: --strength requires --image; using it without --image is an error.
        What: Pass strength=0.8 with no input_image; assert ImageRequestError.
        Test: pytest.raises; check message.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(**_minimal_kwargs(strength=0.8))  # type: ignore[arg-type]
        assert "--strength requires --image" in exc_info.value.rich_message

    def test_edit_model_without_image_raises(self) -> None:
        """Why: Edit models (qwen-edit) require --image; omitting it must raise.
        What: Pass model='qwen-edit' with no input_image; assert ImageRequestError.
        Test: pytest.raises; check message contains 'image-editing model'.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(**_minimal_kwargs(model="qwen-edit"))  # type: ignore[arg-type]
        assert "image-editing model" in exc_info.value.rich_message

    def test_t2i_model_with_image_but_no_strength_raises(self) -> None:
        """Why: Using --image on a t2i model without --strength is undefined behaviour.
        What: Pass input_image='src.png', no strength, model='dev'; assert ImageRequestError.
        Test: pytest.raises; check message mentions --strength.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(input_image="src.png")
            )
        assert "--strength" in exc_info.value.rich_message

    def test_controlnet_strength_without_control_image_raises(self) -> None:
        """Why: --controlnet-strength requires --control-image; standalone use is an error.
        What: Pass controlnet_strength=0.9 with no control_image; assert ImageRequestError.
        Test: pytest.raises; check message.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(controlnet_strength=0.9)
            )
        assert "--controlnet-strength requires --control-image" in exc_info.value.rich_message

    def test_controlnet_model_without_control_image_raises(self) -> None:
        """Why: A controlnet model without --control-image would cause a cryptic TypeError.
        What: Pass model='dev-controlnet-canny' without control_image; assert ImageRequestError.
        Test: pytest.raises; check message mentions --control-image.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(model="dev-controlnet-canny")
            )
        assert "requires --control-image" in exc_info.value.rich_message

    def test_mask_without_fill_model_raises(self) -> None:
        """Why: --mask only valid with Fill-capable models; using it with 'dev' must raise.
        What: Pass mask=<path>, model='dev'; assert ImageRequestError.
        Test: pytest.raises; check message mentions Fill-capable.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(mask=Path("mask.png"))
            )
        assert "Fill-capable" in exc_info.value.rich_message

    def test_fill_model_without_image_raises(self) -> None:
        """Why: dev-fill requires --image; omitting it must raise.
        What: Pass model='dev-fill', mask=<path>, no input_image; assert ImageRequestError.
        Test: pytest.raises; check message mentions 'requires --image'.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(model="dev-fill", mask=Path("mask.png"))
            )
        assert "requires --image" in exc_info.value.rich_message

    def test_fill_model_without_mask_raises(self) -> None:
        """Why: dev-fill requires --mask; omitting it must raise.
        What: Pass model='dev-fill', input_image='src.png', no mask; assert ImageRequestError.
        Test: pytest.raises; check message mentions 'requires --mask'.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(model="dev-fill", input_image="src.png")
            )
        assert "requires --mask" in exc_info.value.rich_message

    def test_kontext_model_without_image_raises(self) -> None:
        """Why: dev-kontext requires --image; omitting it must raise.
        What: Pass model='dev-kontext', no input_image; assert ImageRequestError.
        Test: pytest.raises; check message mentions 'requires --image'.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(**_minimal_kwargs(model="dev-kontext"))  # type: ignore[arg-type]
        assert "requires --image" in exc_info.value.rich_message

    def test_exit_code_is_always_one(self) -> None:
        """Why: All validation errors must produce exit code 1 for CLI consistency.
        What: Trigger any validation error; assert e.exit_code == 1.
        Test: pytest.raises; check exit_code attribute.
        """
        with pytest.raises(ImageRequestError) as exc_info:
            build_image_request(**_minimal_kwargs(model="unknown-model"))  # type: ignore[arg-type]
        assert exc_info.value.exit_code == 1


# ---------------------------------------------------------------------------
# Explicit-flag precedence
# ---------------------------------------------------------------------------


class TestExplicitFlagPrecedence:
    """The explicit_* boolean bridge replicates ParameterSource.DEFAULT semantics."""

    def test_explicit_steps_wins_over_model_default(self) -> None:
        """Why: If user passed --steps explicitly, it beats the model registry default.
        What: Pass steps=15 with explicit_steps=True for model='zimage-turbo' (default=4);
             assert req.steps == 15.
        Test: Call build_image_request with explicit_steps=True; check req.steps.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(steps=15, model="zimage-turbo"),
            explicit_steps=True,
        )
        assert req.steps == 15

    def test_implicit_steps_uses_model_default(self) -> None:
        """Why: When user did NOT pass --steps, the model registry default applies.
        What: Pass steps=None, explicit_steps=False for model='zimage-turbo' (default=4);
             assert req.steps == 4.
        Test: Call build_image_request with steps=None; check req.steps.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(model="zimage-turbo"),
            explicit_steps=False,
        )
        assert req.steps == 4

    def test_explicit_width_beats_config_default(self) -> None:
        """Why: explicit_width=True must mean the user's value wins regardless of preset.
        What: Pass width=512, explicit_width=True; assert req.width == 512.
        Test: Direct call; check req.width.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(width=512),
            explicit_width=True,
        )
        assert req.width == 512


# ---------------------------------------------------------------------------
# GenerationRequest field wiring
# ---------------------------------------------------------------------------


class TestGenerationRequestFields:
    """Verify that build_image_request wires all fields into GenerationRequest correctly."""

    def test_prompt_forwarded(self) -> None:
        """Why: The prompt is the core input; must reach GenerationRequest unchanged.
        What: Pass prompt='test prompt here'; assert req.prompt == 'test prompt here'.
        Test: Direct call; attribute check.
        """
        # Disable the image system prompt for this run so the exact-forwarding
        # assertion isn't affected by the appended default directive (that
        # behaviour has its own dedicated tests below).
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                prompt="test prompt here", system_prompt="", system_negative_prompt=""
            )
        )
        assert req.prompt == "test prompt here"

    def test_seed_forwarded(self) -> None:
        """Why: Reproducibility requires the seed to reach GenerationRequest.
        What: Pass seed=42; assert req.seed == 42.
        Test: Direct call; attribute check.
        """
        req, _ = build_image_request(**_minimal_kwargs(seed=42))  # type: ignore[arg-type]
        assert req.seed == 42

    def test_output_dir_forwarded(self) -> None:
        """Why: Output location must be preserved for the generator to save files correctly.
        What: Pass output_dir=Path('/tmp/test'); assert req.output_dir == Path('/tmp/test').
        Test: Direct call; attribute check.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(output_dir=Path("/tmp/test"))
        )
        assert req.output_dir == Path("/tmp/test")

    def test_style_ref_forwarded_to_request(self) -> None:
        """Why: Redux style references must reach GenerationRequest as style_ref_images.
        What: Pass style_ref=['a.png', 'b.png'], model='dev'; assert req.style_ref_images matches.
        Test: Direct call; attribute check.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(style_ref=["a.png", "b.png"])
        )
        assert req.style_ref_images == ["a.png", "b.png"]

    def test_mask_path_forwarded_as_string(self) -> None:
        """Why: GenerationRequest.mask_path is str|None; Path must be converted to str.
        What: Pass mask=Path('mask.png') on dev-fill with input_image; assert req.mask_path is str.
        Test: Direct call; type and value check on req.mask_path.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                model="dev-fill",
                mask=Path("mask.png"),
                input_image="source.png",
            )
        )
        assert req.mask_path == "mask.png"

    def test_no_negative_prompt_for_guidance_free_model(self) -> None:
        """Why: Guidance-free models (zimage-turbo) ignore negative prompts; must be None.
        What: Check that even with theme/preset fragments, guidance-free model gets None.
        Test: Call with model='zimage-turbo'; assert req.negative_prompt is None.
        """
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(model="zimage-turbo")
        )
        assert req.negative_prompt is None


# ---------------------------------------------------------------------------
# Image system prompt (positive append + gated negative merge + precedence)
# ---------------------------------------------------------------------------


class TestImageSystemPrompt:
    """Verify the persisted/overridable image system prompt injection.

    Why: build_image_request is the single GENERATE choke point where a POSITIVE
         directive is appended (all models) and a NEGATIVE list is merged (only
         guidance models). Precedence is tri-state per field: per-request
         non-None override (incl. "") > persisted default (if enabled) > none.
    What: Exercises default injection, the guidance/negative gate, per-request
         override, and the "" explicit-disable, using an isolated settings file
         so the persisted default is deterministic and offline-safe.
    Test: See each method.
    """

    def _cfg(self, tmp_path: Path, **settings: object) -> AppConfig:
        """Return an AppConfig bound to an isolated settings.json.

        Why: Persisted-default tests must not read the real Application Support
             settings; writing an explicit file makes the persisted state
             deterministic. With no `settings`, the file is left absent so
             SettingsStore falls back to the built-in defaults (enabled=True).
        """
        settings_path = tmp_path / "settings.json"
        if settings:
            from xgen.settings_store import SettingsStore

            SettingsStore(path=settings_path).update(settings)
        return AppConfig(settings_path=settings_path, output_dir=tmp_path)

    def test_positive_appended_for_all_models(self, tmp_path: Path) -> None:
        """Why: The positive directive applies to ALL models, guidance or not.
        What: For dev/schnell/zimage-turbo/ideogram/qwen, the default positive is
             appended after the user prompt.
        Test: Each req.prompt starts with the user text and contains the default
             positive fragment.
        """
        from xgen.settings_store import DEFAULT_IMAGE_SYSTEM_PROMPT

        cfg = self._cfg(tmp_path)
        for model in ("dev", "schnell", "zimage-turbo", "ideogram", "qwen"):
            req, _ = build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(prompt="a red fox", model=model, config=cfg)
            )
            assert req.prompt.startswith("a red fox"), model
            assert DEFAULT_IMAGE_SYSTEM_PROMPT in req.prompt, model

    def test_negative_present_for_guidance_models(self, tmp_path: Path) -> None:
        """Why: The negative list only helps models that run CFG.
        What: dev (guidance 3.5) and qwen (guidance 4.0) get the default negative.
        Test: 'extra limbs' appears in req.negative_prompt for both.
        """
        cfg = self._cfg(tmp_path)
        for model in ("dev", "qwen"):
            req, _ = build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(model=model, config=cfg)
            )
            assert req.negative_prompt is not None, model
            assert "extra limbs" in req.negative_prompt, model

    def test_negative_gated_out_for_guidance_free_models(self, tmp_path: Path) -> None:
        """Why: schnell/zimage-turbo are guidance-free (default_guidance is None);
             a negative would be a silent no-op, so the gate must drop it.
        What: Neither model receives the system negative.
        Test: req.negative_prompt is None for both.
        """
        cfg = self._cfg(tmp_path)
        for model in ("schnell", "zimage-turbo"):
            req, _ = build_image_request(  # type: ignore[arg-type]
                **_minimal_kwargs(model=model, config=cfg)
            )
            assert req.negative_prompt is None, model

    def test_negative_absent_for_non_negative_model(self, tmp_path: Path) -> None:
        """Why: ideogram has supports_negative_prompt=False (no negative kwarg).
        What: The system negative is not merged even though the positive is appended.
        Test: req.negative_prompt is None; the positive still lands in req.prompt.
        """
        from xgen.settings_store import DEFAULT_IMAGE_SYSTEM_PROMPT

        cfg = self._cfg(tmp_path)
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(model="ideogram", config=cfg)
        )
        assert req.negative_prompt is None
        assert DEFAULT_IMAGE_SYSTEM_PROMPT in req.prompt

    def test_per_request_override_wins(self, tmp_path: Path) -> None:
        """Why: A per-request non-None override beats the persisted default.
        What: system_prompt='CUSTOMPOS' / system_negative_prompt='CUSTOMNEG' on dev.
        Test: req.prompt ends with CUSTOMPOS; req.negative_prompt == 'CUSTOMNEG'.
        """
        cfg = self._cfg(tmp_path)
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                prompt="a fox",
                model="dev",
                config=cfg,
                system_prompt="CUSTOMPOS",
                system_negative_prompt="CUSTOMNEG",
            )
        )
        assert req.prompt == "a fox, CUSTOMPOS"
        assert req.negative_prompt == "CUSTOMNEG"

    def test_empty_string_disables_for_this_request(self, tmp_path: Path) -> None:
        """Why: "" is the explicit per-request disable (distinct from None=inherit).
        What: system_prompt='' / system_negative_prompt='' on dev.
        Test: req.prompt is unchanged; req.negative_prompt is None.
        """
        cfg = self._cfg(tmp_path)
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(
                prompt="a fox",
                model="dev",
                config=cfg,
                system_prompt="",
                system_negative_prompt="",
            )
        )
        assert req.prompt == "a fox"
        assert req.negative_prompt is None

    def test_persisted_custom_default_used_when_no_override(self, tmp_path: Path) -> None:
        """Why: An edited persisted default must flow through when no override given.
        What: Persist image_system_prompt='PERSISTPOS' / image_negative_prompt=
             'PERSISTNEG'; call dev with no per-request override.
        Test: req.prompt ends with PERSISTPOS; req.negative_prompt == 'PERSISTNEG'.
        """
        cfg = self._cfg(
            tmp_path,
            image_system_prompt="PERSISTPOS",
            image_negative_prompt="PERSISTNEG",
        )
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(prompt="a fox", model="dev", config=cfg)
        )
        assert req.prompt == "a fox, PERSISTPOS"
        assert req.negative_prompt == "PERSISTNEG"

    def test_disabled_master_switch_suppresses_default(self, tmp_path: Path) -> None:
        """Why: image_system_prompt_enabled=False disables both persisted directives.
        What: Persist enabled=False; call dev with no per-request override.
        Test: req.prompt unchanged; req.negative_prompt is None.
        """
        cfg = self._cfg(tmp_path, image_system_prompt_enabled=False)
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(prompt="a fox", model="dev", config=cfg)
        )
        assert req.prompt == "a fox"
        assert req.negative_prompt is None

    def test_override_beats_disabled_master_switch(self, tmp_path: Path) -> None:
        """Why: A per-request override is opt-in even when the master switch is off.
        What: Persist enabled=False but pass system_prompt='OPTIN' on dev.
        Test: req.prompt ends with OPTIN (the None-vs-"" precedence still holds).
        """
        cfg = self._cfg(tmp_path, image_system_prompt_enabled=False)
        req, _ = build_image_request(  # type: ignore[arg-type]
            **_minimal_kwargs(prompt="a fox", model="dev", config=cfg, system_prompt="OPTIN")
        )
        assert req.prompt == "a fox, OPTIN"


# ---------------------------------------------------------------------------
# No typer/click/rich imports
# ---------------------------------------------------------------------------


def test_request_builder_has_no_framework_imports() -> None:
    """Why: request_builder.py must be framework-free so the Python API can use it.
    What: Import xgen.request_builder and verify no typer/click/rich in its __spec__
         (proxy: check the module's source does not directly import those names).
    Test: Import the module; use its __file__ to read source; assert no framework import.
    """
    import xgen.request_builder as rb

    assert rb.__file__ is not None
    source = Path(rb.__file__).read_text()
    # Must not import typer, click, or rich at module level or via lazy import.
    assert "import typer" not in source
    assert "import click" not in source
    assert "from rich" not in source
    assert "import rich" not in source
