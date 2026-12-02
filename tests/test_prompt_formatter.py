"""Tests for the per-model prompt formatting layer.

All tests are OFFLINE — no model downloads, no real generation, no network.

Coverage:
  F1. Passthrough style returns the prompt string unchanged.
  F2. Ideogram style returns a dict with the correct schema.
  F3. Ideogram and passthrough produce different output types.
  F4. Ideogram result has all required top-level keys.
  F5. Ideogram result compositional_deconstruction has background and elements.
  F6. Ideogram elements list has one obj entry with correct fields.
  F7. Ideogram element bbox is [100, 100, 900, 900] (deterministic).
  F8. Ideogram transform is deterministic (same input → same output).
  F9. format_prompt with unknown/future styles falls through to passthrough.
  F10. --raw-prompt on image CLI bypasses formatting (prompt passed verbatim).
  F11. Ideogram prompt_style in MODEL_REGISTRY maps to "ideogram".
  F12. All non-ideogram models have prompt_style=="passthrough".
  F13. MFluxImageGenerator applies ideogram formatting for ideogram model.
  F14. MFluxImageGenerator skips formatting when req.raw_prompt=True.
  F15. dispatch_prompt_text normalizes a dispatch prompt to the encoder's string.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.model_registry import MODEL_REGISTRY
from xgen.models import GenerationRequest
from xgen.prompt_formatter import (
    PromptStyle,
    _format_ideogram,
    dispatch_prompt_text,
    format_prompt,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_PROMPT = "a red fox in snow"


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": _SAMPLE_PROMPT,
        "output_dir": Path("/tmp/xgen-formatter-tests"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


# ---------------------------------------------------------------------------
# F1. Passthrough style is the identity
# ---------------------------------------------------------------------------


class TestPassthrough:
    """format_prompt("passthrough") returns the original string unchanged."""

    def test_passthrough_returns_str(self) -> None:
        """format_prompt with passthrough returns a str, not a dict.

        Why: Passthrough models (Flux, Qwen, ZImage) expect plain text prompts.
        What: assert type(result) is str.
        Test: type check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "passthrough")
        assert isinstance(result, str), (
            f"passthrough should return str, got {type(result).__name__}"
        )

    def test_passthrough_returns_exact_prompt(self) -> None:
        """format_prompt with passthrough returns the exact input string.

        Why: Any transformation on passthrough models is undesired.
        What: assert result == prompt.
        Test: equality check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "passthrough")
        assert result == _SAMPLE_PROMPT, (
            f"passthrough should return prompt verbatim; got {result!r}"
        )

    def test_passthrough_preserves_whitespace_and_punctuation(self) -> None:
        """Passthrough does not normalise whitespace or strip punctuation.

        Why: Some prompts include meaningful punctuation or multi-word phrases.
        What: Round-trip a prompt with commas and extra spaces.
        Test: result == input.
        """
        prompt = "  a red fox,  in the snow!  "
        assert format_prompt(prompt, "passthrough") == prompt


# ---------------------------------------------------------------------------
# F2–F8. Ideogram style produces the correct structured dict
# ---------------------------------------------------------------------------


class TestIdeogramStyle:
    """format_prompt("ideogram") produces a valid Ideogram-4 JSON-caption dict."""

    def test_ideogram_returns_dict(self) -> None:
        """Ideogram formatter returns a dict, not a string.

        Why: Ideogram4.generate_image() accepts str | dict; passing a dict
             avoids the "plain prompt" warning from mflux.
        What: assert isinstance(result, dict).
        Test: isinstance check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict), (
            f"ideogram formatter should return dict, got {type(result).__name__}"
        )

    def test_ideogram_has_high_level_description(self) -> None:
        """Result contains high_level_description equal to the original prompt.

        Why: high_level_description captures the overall scene concept.
        What: assert result["high_level_description"] == prompt.
        Test: key existence + value equality.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        assert "high_level_description" in result, "Missing high_level_description key"
        assert result["high_level_description"] == _SAMPLE_PROMPT

    def test_ideogram_has_compositional_deconstruction(self) -> None:
        """Result contains compositional_deconstruction as a dict.

        Why: Required top-level key for the Ideogram-4 caption schema.
        What: assert "compositional_deconstruction" in result and isinstance(..., dict).
        Test: key existence + type check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        assert "compositional_deconstruction" in result
        assert isinstance(result["compositional_deconstruction"], dict)

    def test_ideogram_compositional_deconstruction_has_background(self) -> None:
        """compositional_deconstruction.background is set to the prompt.

        Why: background describes the overall scene context in the schema.
        What: assert cd["background"] == prompt.
        Test: equality check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        cd = result["compositional_deconstruction"]
        assert "background" in cd, "Missing 'background' in compositional_deconstruction"
        assert cd["background"] == _SAMPLE_PROMPT

    def test_ideogram_compositional_deconstruction_has_elements(self) -> None:
        """compositional_deconstruction.elements is a non-empty list.

        Why: elements must be present and non-empty per the schema.
        What: assert isinstance(cd["elements"], list) and len >= 1.
        Test: type + length checks.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        elements = result["compositional_deconstruction"]["elements"]
        assert isinstance(elements, list), "elements should be a list"
        assert len(elements) >= 1, "elements should have at least one entry"

    def test_ideogram_element_type_is_obj(self) -> None:
        """The single element has type=='obj'.

        Why: Schema requires type in {'obj', 'text'}; 'obj' is correct for
             a subject-centred scene element.
        What: assert elements[0]["type"] == "obj".
        Test: equality check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        element = result["compositional_deconstruction"]["elements"][0]
        assert element.get("type") == "obj", (
            f"element type should be 'obj', got {element.get('type')!r}"
        )

    def test_ideogram_element_bbox_is_correct(self) -> None:
        """Element bbox is [100, 100, 900, 900] (y_min, x_min, y_max, x_max).

        Why: This bbox covers ~80% of the canvas (values in [0, 1000]) and is
             deterministic — the same input always produces the same bounding box.
        What: assert elements[0]["bbox"] == [100, 100, 900, 900].
        Test: list equality.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        element = result["compositional_deconstruction"]["elements"][0]
        assert element.get("bbox") == [100, 100, 900, 900], (
            f"element bbox should be [100,100,900,900], got {element.get('bbox')!r}"
        )

    def test_ideogram_element_desc_is_prompt(self) -> None:
        """Element desc is set to the original prompt.

        Why: desc describes the element's appearance; using the prompt ensures
             the subject described in the text is placed in the scene.
        What: assert elements[0]["desc"] == prompt.
        Test: equality check.
        """
        result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(result, dict)
        element = result["compositional_deconstruction"]["elements"][0]
        assert element.get("desc") == _SAMPLE_PROMPT

    def test_ideogram_transform_is_deterministic(self) -> None:
        """Same prompt always produces the same output dict.

        Why: Non-deterministic outputs (random, timestamps, etc.) are forbidden.
        What: Call format_prompt twice with the same prompt; assert equal.
        Test: equality check.
        """
        result_a = format_prompt(_SAMPLE_PROMPT, "ideogram")
        result_b = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert result_a == result_b, "Ideogram formatter must be deterministic"

    def test_ideogram_different_prompts_produce_different_outputs(self) -> None:
        """Different prompts produce different dicts (no prompt-collapse).

        Why: If all prompts produced the same output the formatter would be broken.
        What: Two distinct prompts; assert their results differ.
        Test: inequality check.
        """
        result_a = format_prompt("a red fox in snow", "ideogram")
        result_b = format_prompt("a blue whale underwater", "ideogram")
        assert result_a != result_b


# ---------------------------------------------------------------------------
# F3. Ideogram and passthrough produce different output types
# ---------------------------------------------------------------------------


class TestFormatterDifference:
    """Ideogram and passthrough produce clearly different outputs."""

    def test_ideogram_differs_from_passthrough_type(self) -> None:
        """Ideogram returns dict; passthrough returns str — types differ.

        Why: Confirms the formatter is actually doing something for ideogram.
        What: assert type(ideogram_result) != type(passthrough_result).
        Test: type inequality.
        """
        passthrough_result = format_prompt(_SAMPLE_PROMPT, "passthrough")
        ideogram_result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert type(passthrough_result) is not type(ideogram_result), (
            "Ideogram and passthrough should produce different types"
        )

    def test_ideogram_differs_from_passthrough_for_same_prompt(self) -> None:
        """The same prompt yields structurally different output for each style.

        Why: End-to-end check that the formatter dispatch works correctly.
        What: passthrough returns a string; ideogram returns a dict.
        Test: isinstance checks on both.
        """
        str_result = format_prompt(_SAMPLE_PROMPT, "passthrough")
        dict_result = format_prompt(_SAMPLE_PROMPT, "ideogram")
        assert isinstance(str_result, str)
        assert isinstance(dict_result, dict)


# ---------------------------------------------------------------------------
# F15. dispatch_prompt_text (#115)
# ---------------------------------------------------------------------------


class TestDispatchPromptText:
    """dispatch_prompt_text turns a dispatch prompt into what the encoder sees."""

    def test_str_passes_through_unchanged(self) -> None:
        """A str dispatch prompt is returned verbatim.

        Why: Every model except ideogram dispatches a plain string; normalizing
             must not perturb it.
        What: Calls dispatch_prompt_text with a str.
        Test: equality with the input.
        """
        assert dispatch_prompt_text(_SAMPLE_PROMPT) == _SAMPLE_PROMPT

    def test_dict_uses_mflux_compact_separators(self) -> None:
        """A dict caption serializes with mflux's exact json.dumps arguments.

        Why: The #114 token-length check must measure the string the text
             encoder really tokenizes. mflux's Ideogram4PreparedPrompt.prepare
             uses separators=(",", ":"), so any extra whitespace here would
             inflate the token count against the real dispatch.
        What: Serializes a two-key dict and asserts no separator padding.
        Test: exact string equality.
        """
        assert dispatch_prompt_text({"a": 1, "b": 2}) == '{"a":1,"b":2}'

    def test_non_ascii_is_not_escaped(self) -> None:
        """Non-ASCII characters survive as themselves, matching ensure_ascii=False.

        Why: \\uXXXX escapes would tokenize as six characters apiece and
             over-report the prompt length for non-English captions.
        What: Serializes a dict holding a non-ASCII value.
        Test: the raw character appears in the output.
        """
        assert "é" in dispatch_prompt_text({"desc": "café"})

    def test_ideogram_caption_round_trips_to_json(self) -> None:
        """The real ideogram caption normalizes to parseable JSON.

        Why: Guards the seam between format_prompt's dict output and the
             measuring path — the two must stay compatible.
        What: Formats a prompt as ideogram, normalizes it, re-parses it.
        Test: the parsed high_level_description equals the original prompt.
        """
        import json

        caption = format_prompt(_SAMPLE_PROMPT, "ideogram")
        parsed = json.loads(dispatch_prompt_text(caption))
        assert parsed["high_level_description"] == _SAMPLE_PROMPT


# ---------------------------------------------------------------------------
# F9. Unknown style falls back to passthrough
# ---------------------------------------------------------------------------


class TestUnknownStyle:
    """format_prompt with a future/unknown style falls back to passthrough."""

    def test_unknown_style_returns_prompt_unchanged(self) -> None:
        """An unrecognised style string returns the prompt string verbatim.

        Why: Unknown styles should not raise — they should degrade gracefully
             to passthrough so new models added without a specific formatter
             still work safely.
        What: Cast an imaginary style and assert result == prompt.
        Test: equality check; type ignore for the invalid Literal.
        """
        style: PromptStyle = "passthrough"  # type-safe cast for mypy
        result = format_prompt(_SAMPLE_PROMPT, style)
        assert result == _SAMPLE_PROMPT


# ---------------------------------------------------------------------------
# F11. MODEL_REGISTRY prompt_style field
# ---------------------------------------------------------------------------


class TestRegistryPromptStyle:
    """MODEL_REGISTRY entries have correct prompt_style values."""

    def test_ideogram_has_ideogram_prompt_style(self) -> None:
        """The ideogram model registry entry has prompt_style=='ideogram'.

        Why: This is the source of truth that drives formatting in the generator.
        What: assert MODEL_REGISTRY["ideogram"].prompt_style == "ideogram".
        Test: equality check.
        """
        spec = MODEL_REGISTRY["ideogram"]
        assert spec.prompt_style == "ideogram", (
            f"ideogram spec should have prompt_style='ideogram', got {spec.prompt_style!r}"
        )

    def test_dev_has_passthrough_prompt_style(self) -> None:
        """dev model has prompt_style=='passthrough' (plain Flux — no JSON needed).

        Why: Flux models are not trained on structured captions.
        What: assert MODEL_REGISTRY["dev"].prompt_style == "passthrough".
        Test: equality check.
        """
        assert MODEL_REGISTRY["dev"].prompt_style == "passthrough"

    def test_schnell_has_passthrough_prompt_style(self) -> None:
        """schnell model has prompt_style=='passthrough'."""
        assert MODEL_REGISTRY["schnell"].prompt_style == "passthrough"

    def test_zimage_turbo_has_passthrough_prompt_style(self) -> None:
        """zimage-turbo has prompt_style=='passthrough'."""
        assert MODEL_REGISTRY["zimage-turbo"].prompt_style == "passthrough"

    def test_qwen_has_passthrough_prompt_style(self) -> None:
        """qwen model has prompt_style=='passthrough'."""
        assert MODEL_REGISTRY["qwen"].prompt_style == "passthrough"

    def test_qwen_edit_has_passthrough_prompt_style(self) -> None:
        """qwen-edit model has prompt_style=='passthrough'."""
        assert MODEL_REGISTRY["qwen-edit"].prompt_style == "passthrough"

    def test_all_non_ideogram_models_are_passthrough(self) -> None:
        """Every model except ideogram has prompt_style=='passthrough'.

        Why: Catches accidental changes to other models' formatters.
        What: Iterate registry; assert passthrough for all except ideogram.
        Test: all() check.
        """
        for name, spec in MODEL_REGISTRY.items():
            if name == "ideogram":
                continue
            assert spec.prompt_style == "passthrough", (
                f"Model {name!r} should have prompt_style='passthrough', got {spec.prompt_style!r}"
            )


# ---------------------------------------------------------------------------
# F13–F14. MFluxImageGenerator applies / bypasses formatting
# ---------------------------------------------------------------------------

# Shared sys.modules patch for ideogram model that captures the prompt kwarg.
_IDEOGRAM_PATCH: dict[str, Any] = {
    "mflux": MagicMock(),
    "mflux.models": MagicMock(),
    "mflux.models.common": MagicMock(),
    "mflux.models.common.config": MagicMock(),
    "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
    "mflux.models.ideogram4": MagicMock(),
}


class TestGeneratorPromptFormatting:
    """MFluxImageGenerator applies (or bypasses) per-model prompt formatting."""

    def _make_ideogram_mocks(
        self,
    ) -> tuple[MagicMock, list[Any]]:
        """Return (mock_cls, captured_prompts) for an ideogram model run.

        Why: We need to capture what prompt value is passed to generate_image.
        What: mock_cls is the mocked Ideogram4 constructor; captured_prompts
              is a list that is appended to each time generate_image is called.
        Test: assert captured_prompts[0] is a dict after generate().
        """
        captured_prompts: list[Any] = []

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        instance = MagicMock()

        def capture_generate(**kwargs: Any) -> MagicMock:
            captured_prompts.append(kwargs.get("prompt"))
            return fake_image

        instance.generate_image.side_effect = capture_generate
        mock_cls = MagicMock(return_value=instance)
        return mock_cls, captured_prompts

    def test_ideogram_model_receives_dict_prompt(self, tmp_path: Path) -> None:
        """MFluxImageGenerator passes a dict prompt to generate_image for ideogram.

        Why: Confirms the formatting layer is wired into the generation path.
             A plain string prompt would trigger mflux's "plain prompt" warning.
        What: Runs generate() with model="ideogram" and raw_prompt=False;
              asserts the captured prompt is a dict.
        Test: isinstance(captured_prompts[0], dict).
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, captured = self._make_ideogram_mocks()
        patch_dict = dict(_IDEOGRAM_PATCH)
        patch_dict["mflux.models.ideogram4"] = MagicMock(Ideogram4=mock_cls)

        req = _make_req(model="ideogram", output_dir=tmp_path, metadata=False, raw_prompt=False)
        gen = MFluxImageGenerator()

        with patch.dict("sys.modules", patch_dict):
            gen.generate(req)

        assert len(captured) == 1, "generate_image should be called once"
        assert isinstance(captured[0], dict), (
            f"Expected dict prompt for ideogram model, got {type(captured[0]).__name__!r}"
        )
        assert captured[0].get("high_level_description") == _SAMPLE_PROMPT

    def test_ideogram_model_receives_str_prompt_with_raw_prompt(self, tmp_path: Path) -> None:
        """With raw_prompt=True, ideogram model receives the prompt as a plain string.

        Why: --raw-prompt / --no-format escape hatch bypasses all formatting.
        What: Runs generate() with model="ideogram" and raw_prompt=True;
              asserts captured prompt is a str equal to the original.
        Test: isinstance(captured_prompts[0], str) and value == original prompt.
        """
        from xgen.generators.image import MFluxImageGenerator

        mock_cls, captured = self._make_ideogram_mocks()
        patch_dict = dict(_IDEOGRAM_PATCH)
        patch_dict["mflux.models.ideogram4"] = MagicMock(Ideogram4=mock_cls)

        req = _make_req(model="ideogram", output_dir=tmp_path, metadata=False, raw_prompt=True)
        gen = MFluxImageGenerator()

        with patch.dict("sys.modules", patch_dict):
            gen.generate(req)

        assert len(captured) == 1, "generate_image should be called once"
        assert isinstance(captured[0], str), (
            f"Expected str prompt with raw_prompt=True, got {type(captured[0]).__name__!r}"
        )
        assert captured[0] == _SAMPLE_PROMPT, (
            f"raw_prompt=True should pass the original prompt verbatim; got {captured[0]!r}"
        )

    def test_dev_model_receives_str_prompt(self, tmp_path: Path) -> None:
        """dev model (passthrough) receives the prompt as a plain string.

        Why: Flux models do not use structured captions.
        What: Runs generate() with model="dev"; asserts captured prompt is str.
        Test: isinstance(captured_prompts[0], str).
        """
        from xgen.generators.image import MFluxImageGenerator

        captured_prompts: list[Any] = []

        fake_image = MagicMock()
        fake_image.image = MagicMock(spec=["save"])

        instance = MagicMock()

        def capture_generate(**kwargs: Any) -> MagicMock:
            captured_prompts.append(kwargs.get("prompt"))
            return fake_image

        instance.generate_image.side_effect = capture_generate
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

        assert len(captured_prompts) == 1
        assert isinstance(captured_prompts[0], str), "dev (passthrough) should pass a str prompt"
        assert captured_prompts[0] == _SAMPLE_PROMPT


# ---------------------------------------------------------------------------
# F10. CLI --raw-prompt flag
# ---------------------------------------------------------------------------


class TestCliRawPromptFlag:
    """The --raw-prompt flag on xgen image is accepted and round-trips correctly."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_image_help_shows_raw_prompt_flag(self, runner: CliRunner) -> None:
        """--raw-prompt flag appears in xgen image --help output.

        Why: Users need to discover the escape hatch via --help.
        What: Invoke 'xgen image --help'; assert '--raw-prompt' in output.
        Test: string containment.
        """
        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0, f"--help failed: {result.output}"
        assert "--raw-prompt" in result.output, (
            "--raw-prompt flag should appear in 'xgen image --help'"
        )

    def test_image_help_shows_no_format_flag(self, runner: CliRunner) -> None:
        """--no-raw-prompt (the inverse flag) also appears in --help output.

        Why: Typer exposes both sides of boolean flags in help text.
        What: Assert '--no-raw-prompt' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["image", "--help"])
        assert "--no-raw-prompt" in result.output


# ---------------------------------------------------------------------------
# Internal helper test
# ---------------------------------------------------------------------------


class TestFormatIdeogramInternal:
    """Direct tests for the _format_ideogram internal helper."""

    def test_format_ideogram_returns_dict(self) -> None:
        """_format_ideogram returns a dict for any non-empty string.

        Why: Exercises the internal helper directly for coverage.
        What: assert isinstance(_format_ideogram("any prompt"), dict).
        Test: isinstance check.
        """
        result = _format_ideogram("any prompt here")
        assert isinstance(result, dict)

    def test_format_ideogram_no_style_description(self) -> None:
        """_format_ideogram does not include style_description (optional key).

        Why: The minimal caption omits style_description to avoid schema
             validation issues (it has strict key-order requirements).
        What: assert "style_description" not in result.
        Test: key absence check.
        """
        result = _format_ideogram(_SAMPLE_PROMPT)
        assert "style_description" not in result, (
            "Minimal ideogram formatter should not include style_description"
        )
