"""Offline tests for the anatomy/quality guard (Layer 1 + Layer 2).

All tests are OFFLINE — no Ollama, no network, no real image generation.
Detectors are mocked; generation callbacks are stubs.

Coverage:
  Layer 1: anatomy negatives appended for guidance models; not for guidance-free
            or models that don't support negative_prompt; user override merges.
  Layer 2: defect → retry up to N; clean on attempt k → stop early; all-fail →
            flagged; --no-anatomy-guard → skipped entirely (guard disabled);
            detector-unavailable → graceful pass-through with skipped verdict.
  JSON output shape: anatomy_guard key in ImageResult and --json CLI output.
  Seed derivation: retry_seed is deterministic.
  Config: anatomy_guard/anatomy_retries flow through AppConfig and CLI flag.
  OllamaDetector parsing: defects_found is always list[str]; nested arrays
            and placeholder-echo shapes cannot produce a str()-coerced element.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from xgen.anatomy_guard import (
    _OLLAMA_DETECT_PROMPT,
    ANATOMY_NEGATIVE_PROMPTS,
    AnatomyDetector,
    AnatomyGuard,
    DetectionResult,
    GuardOutcome,
    OllamaAnatomyDetector,
    build_anatomy_negative,
    retry_seed,
)
from xgen.models import GenerationRequest, ImageResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a red fox in a snowy forest",
        "output_dir": Path("/tmp/xgen-test-output"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_image_result(path: Path, seed: int = 42) -> ImageResult:
    """Return a stub ImageResult pointing at path."""
    return ImageResult(
        path=path,
        prompt="stub prompt",
        seed=seed,
        model="dev",
        steps=1,
        guidance=3.5,
        width=64,
        height=64,
    )


class _ConstantDetector(AnatomyDetector):
    """Detector that always returns the same result.

    Why: Simplest mock — every call to detect() returns a fixed DetectionResult.
    What: Stores the result at construction; detect() returns it unconditionally.
    Test: Used to verify clean/flagged paths in the guard retry loop.
    """

    def __init__(self, defect: bool, issues: list[str] | None = None) -> None:
        self._result = DetectionResult(defect=defect, issues=issues or [])
        self.call_count = 0

    def detect(self, image_path: Path) -> DetectionResult:
        self.call_count += 1
        return self._result


class _SequenceDetector(AnatomyDetector):
    """Detector that returns results from a pre-defined sequence.

    Why: Tests that need detect() to succeed on attempt k (but fail before that)
         require a stateful detector.
    What: Pops results from a list; raises IndexError if exhausted (test bug).
    Test: Used to verify early-stop on clean detection mid-retry.
    """

    def __init__(self, results: list[DetectionResult]) -> None:
        self._results = list(results)
        self.call_count = 0

    def detect(self, image_path: Path) -> DetectionResult:
        self.call_count += 1
        return self._results.pop(0)


class _RaisingDetector(AnatomyDetector):
    """Detector that always raises an exception (simulates Ollama unavailable).

    Why: Tests graceful degradation when the detector is not reachable.
    What: detect() always raises ConnectionRefusedError.
    Test: Guard must return verdict="skipped-no-detector" and original path.
    """

    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc or ConnectionRefusedError("Connection refused")

    def detect(self, image_path: Path) -> DetectionResult:
        raise self._exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Layer 1 — build_anatomy_negative
# ---------------------------------------------------------------------------


class TestBuildAnatomyNegative:
    """build_anatomy_negative merges built-in tokens, extras, and existing."""

    def test_returns_all_builtin_tokens(self) -> None:
        """All ANATOMY_NEGATIVE_PROMPTS tokens appear in the result.

        Why: Guards that tokens from the canonical list are always included.
        What: Calls build_anatomy_negative(None); checks each token present.
        Test: All tokens in ANATOMY_NEGATIVE_PROMPTS appear in result string.
        """
        result = build_anatomy_negative(None)
        for token in ANATOMY_NEGATIVE_PROMPTS:
            assert token in result, f"Missing token: {token!r}"

    def test_appends_extra_tokens(self) -> None:
        """User-supplied extra tokens are appended after built-ins.

        Why: Config.anatomy_negatives_extra must extend, not replace, the list.
        What: Passes extra=["bad eyes", "lazy eye"]; asserts both in result.
        Test: "bad eyes" in result and "lazy eye" in result.
        """
        result = build_anatomy_negative(None, extra=["bad eyes", "lazy eye"])
        assert "bad eyes" in result
        assert "lazy eye" in result
        assert "extra limbs" in result  # built-in still present

    def test_preserves_existing_negative_prompt(self) -> None:
        """Existing negative prompt is included (not replaced).

        Why: Users may have their own negatives; the guard must not discard them.
        What: Passes existing="blurry, low quality"; asserts it appears in result.
        Test: "blurry" in result.
        """
        result = build_anatomy_negative("blurry, low quality")
        assert "blurry" in result
        assert "extra limbs" in result

    def test_no_existing_no_extra_is_pure_builtins(self) -> None:
        """With no args, result equals comma-joined ANATOMY_NEGATIVE_PROMPTS.

        Why: Documents the baseline behaviour.
        What: Builds expected string and compares to result.
        Test: result == ", ".join(ANATOMY_NEGATIVE_PROMPTS).
        """
        expected = ", ".join(ANATOMY_NEGATIVE_PROMPTS)
        assert build_anatomy_negative(None) == expected

    def test_empty_string_existing_treated_as_absent(self) -> None:
        """Empty-string existing prompt is handled gracefully (no trailing comma).

        Why: Callers may pass "" when no negative prompt was set.
        What: Calls build_anatomy_negative(""); asserts no double-comma or
              leading/trailing comma artefacts.
        Test: result does not start or end with ", ".
        """
        result = build_anatomy_negative("")
        assert not result.startswith(", ")
        assert not result.endswith(", ")


# ---------------------------------------------------------------------------
# retry_seed — deterministic seed derivation
# ---------------------------------------------------------------------------


class TestRetrySeed:
    """retry_seed(base, attempt) is deterministic and wraps at 2^32."""

    def test_attempt_1_offset(self) -> None:
        """First retry seed equals base + 1 * 37.

        Why: Verifies the formula base + attempt * 37.
        What: retry_seed(100, 1) == 137.
        Test: assert retry_seed(100, 1) == 137.
        """
        assert retry_seed(100, 1) == 137

    def test_attempt_2_offset(self) -> None:
        """Second retry uses attempt=2 giving base + 74."""
        assert retry_seed(0, 2) == 74

    def test_wrap_around(self) -> None:
        """Seed wraps at 2**32 — stays in valid unsigned-32-bit range."""
        max_seed = 2**32 - 1
        result = retry_seed(max_seed, 1)
        assert result == 36  # (2^32 - 1 + 37) % 2^32 == 36

    def test_different_attempts_give_different_seeds(self) -> None:
        """Different attempt values produce different seeds for the same base."""
        base = 500
        seeds = [retry_seed(base, i) for i in range(1, 5)]
        assert len(set(seeds)) == 4, "All retry seeds should be distinct"

    def test_same_base_same_attempt_is_deterministic(self) -> None:
        """Same inputs always produce the same output."""
        assert retry_seed(42, 3) == retry_seed(42, 3)


# ---------------------------------------------------------------------------
# Layer 1 — augment_request_negatives
# ---------------------------------------------------------------------------


class TestAugmentRequestNegatives:
    """AnatomyGuard.augment_request_negatives applies Layer 1 correctly."""

    def test_applies_for_guidance_model_with_neg_support(self) -> None:
        """Augmented for supports_negative_prompt=True, default_guidance=3.5.

        Why: "dev" model is guidance-capable — Layer 1 must fire.
        What: augment_request_negatives(supports_negative_prompt=True,
              default_guidance=3.5); assert "extra limbs" in result.
        Test: "extra limbs" in result.
        """
        guard = AnatomyGuard()
        result = guard.augment_request_negatives(
            prompt="a fox",
            negative_prompt=None,
            supports_negative_prompt=True,
            default_guidance=3.5,
        )
        assert result is not None
        assert "extra limbs" in result

    def test_skipped_for_guidance_free_model(self) -> None:
        """Not augmented when default_guidance is None (guidance-free model).

        Why: zimage-turbo / schnell don't use negative prompts in inference.
        What: augment_request_negatives(default_guidance=None); assert None returned.
        Test: result is None.
        """
        guard = AnatomyGuard()
        result = guard.augment_request_negatives(
            prompt="a fox",
            negative_prompt=None,
            supports_negative_prompt=True,
            default_guidance=None,
        )
        assert result is None

    def test_skipped_when_model_does_not_support_neg_prompt(self) -> None:
        """Not augmented when supports_negative_prompt=False (e.g. ideogram).

        Why: Ideogram4 doesn't accept a negative_prompt parameter.
        What: augment_request_negatives(supports_negative_prompt=False); assert None.
        Test: result is None (original negative_prompt returned unchanged).
        """
        guard = AnatomyGuard()
        result = guard.augment_request_negatives(
            prompt="a fox",
            negative_prompt=None,
            supports_negative_prompt=False,
            default_guidance=3.5,
        )
        assert result is None

    def test_merges_existing_user_negatives(self) -> None:
        """Existing negative prompt is preserved in the augmented result.

        Why: Users' own negative keywords must not be discarded.
        What: Passes negative_prompt="blurry"; asserts "blurry" in result.
        Test: "blurry" in result and "extra limbs" in result.
        """
        guard = AnatomyGuard()
        result = guard.augment_request_negatives(
            prompt="a fox",
            negative_prompt="blurry",
            supports_negative_prompt=True,
            default_guidance=3.5,
        )
        assert result is not None
        assert "blurry" in result
        assert "extra limbs" in result

    def test_extra_negatives_from_config_are_merged(self) -> None:
        """anatomy_negatives_extra list is appended to built-in tokens.

        Why: Config extension must reach the augmented string.
        What: Constructs guard with extra=["bad eyes"]; asserts in result.
        Test: "bad eyes" in result.
        """
        guard = AnatomyGuard(anatomy_negatives_extra=["bad eyes"])
        result = guard.augment_request_negatives(
            prompt="a fox",
            negative_prompt=None,
            supports_negative_prompt=True,
            default_guidance=3.5,
        )
        assert result is not None
        assert "bad eyes" in result


# ---------------------------------------------------------------------------
# Layer 2 — apply_guard
# ---------------------------------------------------------------------------


class TestApplyGuard:
    """AnatomyGuard.apply_guard — detection + retry logic."""

    def test_clean_on_first_attempt_no_retries(self, tmp_path: Path) -> None:
        """Clean detection on first attempt → verdict=clean, retries_used=0.

        Why: Happy path — no retries needed.
        What: inject clean detector; assert verdict="clean" and retries_used=0.
        Test: outcome.verdict == "clean", outcome.retries_used == 0.
        """
        guard = AnatomyGuard(anatomy_retries=3, detector=_ConstantDetector(defect=False))
        image_path = tmp_path / "test.png"
        image_path.touch()

        generate_fn_calls: list[int] = []

        def _gen(seed: int) -> Path:
            generate_fn_calls.append(seed)
            p = tmp_path / f"retry_{seed}.png"
            p.touch()
            return p

        result = guard.apply_guard(
            initial_image_path=image_path,
            base_seed=42,
            detector_model="moondream",
            generate_fn=_gen,
        )
        assert result.outcome.verdict == "clean"
        assert result.outcome.retries_used == 0
        assert result.outcome.attempts == 1
        assert result.final_path == image_path
        assert generate_fn_calls == []  # no retries fired

    def test_defect_then_clean_on_retry(self, tmp_path: Path) -> None:
        """Defect on first detect → retry once → clean → stop early.

        Why: Guard must stop as soon as a clean result is found.
        What: Sequence detector returns defect=True then defect=False.
              Asserts retries_used=1 and verdict=clean.
        Test: outcome.retries_used == 1, outcome.verdict == "clean".
        """
        detector = _SequenceDetector(
            [
                DetectionResult(defect=True, issues=["extra finger"]),
                DetectionResult(defect=False, issues=[]),
            ]
        )
        guard = AnatomyGuard(anatomy_retries=3, detector=detector)

        initial = tmp_path / "initial.png"
        initial.touch()
        retry_path = tmp_path / "retry.png"
        retry_path.touch()

        call_count = 0

        def _gen(seed: int) -> Path:
            nonlocal call_count
            call_count += 1
            return retry_path

        result = guard.apply_guard(
            initial_image_path=initial,
            base_seed=100,
            detector_model="moondream",
            generate_fn=_gen,
        )
        assert result.outcome.verdict == "clean"
        assert result.outcome.retries_used == 1
        assert result.outcome.attempts == 2
        assert call_count == 1

    def test_all_retries_exhausted_verdict_flagged(self, tmp_path: Path) -> None:
        """All retries fail → verdict=flagged, retries_used==anatomy_retries.

        Why: After exhausting retries the guard must return the last result
             and mark it as flagged rather than raising an error.
        What: Always-defective detector; anatomy_retries=2.
              Assert verdict="flagged", retries_used=2, attempts=3.
        Test: outcome.verdict == "flagged", outcome.retries_used == 2.
        """
        detector = _ConstantDetector(defect=True, issues=["extra limb"])
        guard = AnatomyGuard(anatomy_retries=2, detector=detector)

        initial = tmp_path / "initial.png"
        initial.touch()
        last_path = tmp_path / "last.png"
        last_path.touch()

        retry_count = 0

        def _gen(seed: int) -> Path:
            nonlocal retry_count
            retry_count += 1
            return last_path

        result = guard.apply_guard(
            initial_image_path=initial,
            base_seed=42,
            detector_model="moondream",
            generate_fn=_gen,
        )
        assert result.outcome.verdict == "flagged"
        assert result.outcome.retries_used == 2
        assert result.outcome.attempts == 3
        assert retry_count == 2
        assert "extra limb" in result.outcome.defects_found

    def test_detector_unavailable_graceful_passthrough(self, tmp_path: Path) -> None:
        """Detector raises → verdict=skipped-no-detector, original path returned.

        Why: Ollama may not be running; the guard must not crash generation.
        What: _RaisingDetector; assert verdict="skipped-no-detector" and
              final_path == initial_image_path.
        Test: outcome.verdict == "skipped-no-detector".
        """
        guard = AnatomyGuard(anatomy_retries=3, detector=_RaisingDetector())
        image_path = tmp_path / "test.png"
        image_path.touch()

        result = guard.apply_guard(
            initial_image_path=image_path,
            base_seed=42,
            detector_model="moondream",
            generate_fn=lambda s: image_path,
        )
        assert result.outcome.verdict == "skipped-no-detector"
        assert result.outcome.ran is True
        assert result.final_path == image_path
        assert result.outcome.retries_used == 0

    def test_retry_uses_deterministic_seeds(self, tmp_path: Path) -> None:
        """Retry generation receives seeds derived by retry_seed(base, attempt).

        Why: Reproducibility requires that retry seeds are deterministic.
        What: Defective then clean; capture seeds passed to _gen;
              assert seed == retry_seed(base_seed, 1).
        Test: captured_seeds[0] == retry_seed(base_seed, 1).
        """
        detector = _SequenceDetector(
            [
                DetectionResult(defect=True, issues=["fused fingers"]),
                DetectionResult(defect=False, issues=[]),
            ]
        )
        guard = AnatomyGuard(anatomy_retries=3, detector=detector)

        initial = tmp_path / "initial.png"
        initial.touch()
        base_seed = 77

        captured_seeds: list[int] = []

        def _gen(seed: int) -> Path:
            captured_seeds.append(seed)
            p = tmp_path / f"r_{seed}.png"
            p.touch()
            return p

        guard.apply_guard(
            initial_image_path=initial,
            base_seed=base_seed,
            detector_model="moondream",
            generate_fn=_gen,
        )
        from xgen.anatomy_guard import retry_seed as _retry_seed

        assert captured_seeds == [_retry_seed(base_seed, 1)]

    def test_zero_retries_immediately_flagged(self, tmp_path: Path) -> None:
        """With anatomy_retries=0, defect immediately yields verdict=flagged.

        Why: Retries=0 means "detect but never regenerate".
        What: anatomy_retries=0 + always-defective detector; assert flagged, 0 retries.
        Test: verdict == "flagged", retries_used == 0.
        """
        detector = _ConstantDetector(defect=True, issues=["bad anatomy"])
        guard = AnatomyGuard(anatomy_retries=0, detector=detector)
        initial = tmp_path / "test.png"
        initial.touch()

        result = guard.apply_guard(
            initial_image_path=initial,
            base_seed=10,
            detector_model="moondream",
            generate_fn=lambda s: initial,
        )
        assert result.outcome.verdict == "flagged"
        assert result.outcome.retries_used == 0
        assert result.outcome.attempts == 1


# ---------------------------------------------------------------------------
# GuardOutcome.to_dict — JSON serialisation
# ---------------------------------------------------------------------------


class TestGuardOutcomeToDict:
    """GuardOutcome.to_dict() returns a JSON-serialisable dict."""

    def test_dict_keys_match_fields(self) -> None:
        """to_dict() output has all required keys.

        Why: --json output depends on this exact shape.
        What: Build GuardOutcome; call to_dict(); assert all keys present.
        Test: {"ran", "verdict", "defects_found", "retries_used", "attempts"} all in d.
        """
        outcome = GuardOutcome(
            ran=True,
            verdict="clean",
            defects_found=[],
            retries_used=0,
            attempts=1,
        )
        d = outcome.to_dict()
        assert set(d.keys()) == {"ran", "verdict", "defects_found", "retries_used", "attempts"}

    def test_dict_is_json_serialisable(self) -> None:
        """to_dict() output can be round-tripped through json.dumps/loads.

        Why: CLI --json output must be parseable by downstream tools.
        What: json.dumps(to_dict()) must not raise; round-trip must match.
        Test: json.loads(json.dumps(d)) == d.
        """
        outcome = GuardOutcome(
            ran=True,
            verdict="flagged",
            defects_found=["extra finger", "fused"],
            retries_used=3,
            attempts=4,
        )
        d = outcome.to_dict()
        assert json.loads(json.dumps(d)) == d

    def test_defects_found_is_a_copy(self) -> None:
        """to_dict() defects_found is a list copy, not the original reference.

        Why: Callers must not inadvertently mutate the GuardOutcome via its dict.
        What: Modify d["defects_found"] after calling to_dict(); assert outcome unchanged.
        Test: outcome.defects_found remains unchanged after modifying d["defects_found"].
        """
        outcome = GuardOutcome(
            ran=True,
            verdict="flagged",
            defects_found=["extra limb"],
            retries_used=1,
            attempts=2,
        )
        d = outcome.to_dict()
        issues_list = d["defects_found"]
        assert isinstance(issues_list, list)
        issues_list.append("new issue")
        assert outcome.defects_found == ["extra limb"]


# ---------------------------------------------------------------------------
# ImageResult anatomy_guard field
# ---------------------------------------------------------------------------


class TestImageResultAnatomyGuardField:
    """ImageResult.anatomy_guard carries the guard outcome dict."""

    def test_anatomy_guard_defaults_to_none(self) -> None:
        """ImageResult.anatomy_guard is None by default.

        Why: Existing callers that don't use the guard must not break.
        What: Instantiate ImageResult without anatomy_guard; assert None.
        Test: result.anatomy_guard is None.
        """
        result = _make_image_result(Path("/tmp/x.png"))
        assert result.anatomy_guard is None

    def test_anatomy_guard_carries_dict(self) -> None:
        """anatomy_guard field can hold a dict from GuardOutcome.to_dict().

        Why: The generator writes outcome.to_dict() into the result field.
        What: Instantiate ImageResult with anatomy_guard={"verdict": "clean",...}.
        Test: result.anatomy_guard["verdict"] == "clean".
        """
        from xgen.anatomy_guard import GuardOutcome

        outcome = GuardOutcome(
            ran=True, verdict="clean", defects_found=[], retries_used=0, attempts=1
        )
        result = ImageResult(
            path=Path("/tmp/x.png"),
            prompt="a fox",
            seed=42,
            model="dev",
            steps=1,
            guidance=3.5,
            width=64,
            height=64,
            anatomy_guard=outcome.to_dict(),
        )
        assert result.anatomy_guard is not None
        assert result.anatomy_guard["verdict"] == "clean"


# ---------------------------------------------------------------------------
# CLI integration — --anatomy-guard / --no-anatomy-guard / --json
# ---------------------------------------------------------------------------


class TestCLIAnatomyGuardFlags:
    """CLI --anatomy-guard, --no-anatomy-guard, --anatomy-retries, --json."""

    @pytest.fixture()
    def runner(self) -> CliRunner:
        """Provide a Typer CliRunner for each test."""
        return CliRunner()

    def _mock_modules(self) -> dict[str, Any]:
        """Return the sys.modules patch dict for mflux mocking."""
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

    def test_image_help_shows_anatomy_guard_flags(self, runner: CliRunner) -> None:
        """--anatomy-guard / --no-anatomy-guard appear in image --help.

        Why: Confirms CLI registration of the new flags.
        What: Invokes 'xgen image --help'; asserts flag names in output.
        Test: "--anatomy-guard" and "--no-anatomy-guard" in output.
        """
        from xgen.cli import app

        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0, result.output
        assert "--anatomy-guard" in result.output
        assert "--no-anatomy-guard" in result.output
        assert "--anatomy-retries" in result.output

    def test_image_help_shows_json_flag(self, runner: CliRunner) -> None:
        """--json flag appears in image --help.

        Why: Confirms JSON output flag is registered.
        What: Invokes 'xgen image --help'; asserts "--json" in output.
        Test: "--json" in output.
        """
        from xgen.cli import app

        result = runner.invoke(app, ["image", "--help"])
        assert result.exit_code == 0, result.output
        assert "--json" in result.output

    def test_no_anatomy_guard_skips_guard(self, runner: CliRunner, tmp_path: Path) -> None:
        """--no-anatomy-guard disables the guard (anatomy_guard=None in result).

        Why: Users who don't want detection overhead can opt out.
        What: Mock generator; invoke with --no-anatomy-guard; assert JSON
              anatomy_guard is null.
        Test: json_output["anatomy_guard"] is None.
        """
        from xgen.cli import app
        from xgen.generators.image import MFluxImageGenerator

        fake_result = _make_image_result(tmp_path / "out.png")
        fake_result = fake_result.model_copy(update={"anatomy_guard": None})
        (tmp_path / "out.png").touch()

        with patch.object(MFluxImageGenerator, "generate", return_value=fake_result):
            result = runner.invoke(
                app,
                [
                    "image",
                    "a red fox",
                    "--model",
                    "dev",
                    "--no-anatomy-guard",
                    "--json",
                    "--output",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["anatomy_guard"] is None

    def test_json_output_includes_anatomy_guard_key(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """--json output always contains an anatomy_guard key.

        Why: Downstream tools must be able to rely on the key being present.
        What: Mock generator returning a result with anatomy_guard dict; invoke
              with --json; parse output; assert key present.
        Test: "anatomy_guard" in json.loads(result.output).
        """
        from xgen.cli import app
        from xgen.generators.image import MFluxImageGenerator

        guard_dict: dict[str, Any] = {
            "ran": True,
            "verdict": "clean",
            "defects_found": [],
            "retries_used": 0,
            "attempts": 1,
        }
        fake_result = _make_image_result(tmp_path / "out.png")
        fake_result = fake_result.model_copy(update={"anatomy_guard": guard_dict})
        (tmp_path / "out.png").touch()

        with patch.object(MFluxImageGenerator, "generate", return_value=fake_result):
            result = runner.invoke(
                app,
                [
                    "image",
                    "a red fox",
                    "--model",
                    "dev",
                    "--json",
                    "--output",
                    str(tmp_path),
                ],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert "anatomy_guard" in data
        assert data["anatomy_guard"]["verdict"] == "clean"


# ---------------------------------------------------------------------------
# MFluxImageGenerator anatomy guard integration (mocked generation)
# ---------------------------------------------------------------------------


class TestImageGeneratorAnatomyGuardIntegration:
    """MFluxImageGenerator passes guard outcome into ImageResult."""

    def _mflux_patch(self) -> dict[str, Any]:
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

    def test_guard_disabled_gives_none_outcome(self, tmp_path: Path) -> None:
        """When anatomy_guard=False in config, result.anatomy_guard is None.

        Why: Disabled guard must not run detection or modify the result.
        What: Inject clean detector; config.anatomy_guard=False; assert None.
        Test: result.anatomy_guard is None.
        """
        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        cfg = AppConfig(anatomy_guard=False)
        clean_detector = _ConstantDetector(defect=False)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T0",
            _anatomy_detector=clean_detector,
        )
        req = _make_req(output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", self._mflux_patch()):
            result = gen.generate(req)

        assert result.anatomy_guard is None
        assert clean_detector.call_count == 0

    def test_guard_enabled_clean_result_has_guard_dict(self, tmp_path: Path) -> None:
        """When guard is on and image is clean, anatomy_guard dict present.

        Why: Even clean results must carry the guard outcome for transparency.
        What: config.anatomy_guard=True; clean detector; assert anatomy_guard not None.
        Test: result.anatomy_guard["verdict"] == "clean".
        """
        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        cfg = AppConfig(anatomy_guard=True)
        clean_detector = _ConstantDetector(defect=False)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T1",
            _anatomy_detector=clean_detector,
        )
        req = _make_req(output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", self._mflux_patch()):
            result = gen.generate(req)

        assert result.anatomy_guard is not None
        assert result.anatomy_guard["verdict"] == "clean"
        assert result.anatomy_guard["retries_used"] == 0

    def test_detector_unavailable_gives_skipped_verdict(self, tmp_path: Path) -> None:
        """When detector raises, result.anatomy_guard["verdict"] == "skipped-no-detector".

        Why: Graceful degradation: Ollama offline must not block generation.
        What: _RaisingDetector; config.anatomy_guard=True; assert skipped verdict.
        Test: result.anatomy_guard["verdict"] == "skipped-no-detector".
        """
        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        cfg = AppConfig(anatomy_guard=True)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T2",
            _anatomy_detector=_RaisingDetector(),
        )
        req = _make_req(output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", self._mflux_patch()):
            result = gen.generate(req)

        assert result.anatomy_guard is not None
        assert result.anatomy_guard["verdict"] == "skipped-no-detector"

    def test_layer1_negatives_not_applied_for_guidance_free_model(self, tmp_path: Path) -> None:
        """Anatomy negatives are NOT applied for zimage-turbo (guidance-free).

        Why: Guidance-free models don't use negative prompts.
        What: model="zimage-turbo"; assert no negative_prompt in generate_image kwargs.
        Test: No "extra limbs" in the kwargs passed to generate_image.
        """
        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        cfg = AppConfig(anatomy_guard=True)
        clean_detector = _ConstantDetector(defect=False)

        captured_kwargs: list[dict[str, Any]] = []

        fake_pil = MagicMock()
        fake_pil.image = MagicMock(spec=["save"])

        mock_instance = MagicMock()

        def _capture_kwargs(**kwargs: Any) -> MagicMock:
            captured_kwargs.append(dict(kwargs))
            return fake_pil

        mock_instance.generate_image.side_effect = _capture_kwargs
        mock_cls = MagicMock(return_value=mock_instance)

        zimage_modules = {
            "mflux": MagicMock(),
            "mflux.models": MagicMock(),
            "mflux.models.common": MagicMock(),
            "mflux.models.common.config": MagicMock(),
            "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
            "mflux.models.z_image": MagicMock(),
            "mflux.models.z_image.variants": MagicMock(),
            "mflux.models.z_image.variants.z_image": MagicMock(ZImage=mock_cls),
        }

        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T3",
            _anatomy_detector=clean_detector,
        )
        req = _make_req(model="zimage-turbo", output_dir=tmp_path, metadata=False)

        with patch.dict("sys.modules", zimage_modules):
            gen.generate(req)

        assert len(captured_kwargs) >= 1
        kw = captured_kwargs[0]
        # zimage-turbo is guidance-free: negative_prompt should NOT be augmented
        neg = kw.get("negative_prompt")
        if neg is not None:
            # If it was passed (for another reason), it must not contain anatomy tokens
            assert "extra limbs" not in str(neg)


# ---------------------------------------------------------------------------
# OllamaAnatomyDetector parsing — regression tests for the defects_found bugs
# ---------------------------------------------------------------------------


def _make_ollama_stream(vlm_json: str) -> io.BytesIO:
    """Encode a VLM JSON response as a single-chunk Ollama stream line.

    Why: Ollama streams newline-delimited JSON objects; each has a "response"
         key.  This helper encodes the whole VLM answer as one chunk so tests
         can focus on parsing behaviour without the HTTP layer.
    What: Returns a BytesIO of one JSON line containing {"response": vlm_json,
          "done": true}.
    Test: Used by TestOllamaDetectorParsing to mock urlopen.
    """
    line = json.dumps({"response": vlm_json, "done": True}).encode("utf-8") + b"\n"
    return io.BytesIO(line)


class TestOllamaDetectorParsing:
    """OllamaAnatomyDetector.detect() parsing — offline, urlopen mocked.

    Regression suite for two confirmed bugs (commit fix/anatomy-defects-echo):
      1. Placeholder echo: model returns "..." or ["...", "..."] verbatim.
      2. Nested-array coercion: issues=[["a","b"]] → str()-d to one element.

    All tests mock urllib.request.urlopen so no Ollama/network is needed.
    """

    def _detect_with_vlm_response(self, tmp_path: Path, vlm_json: str) -> DetectionResult:
        """Run OllamaAnatomyDetector.detect() against a synthetic VLM response.

        Why: Isolates the parsing logic from HTTP/network concerns.
        What: Creates a tiny PNG stub, monkeypatches urlopen to return a
              single-chunk Ollama stream containing vlm_json, then calls detect().
        Test: Used by all tests in this class.
        """
        image_path = tmp_path / "stub.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\n")  # minimal PNG header

        detector = OllamaAnatomyDetector(model="moondream", base_url="http://localhost:11434")
        stream = _make_ollama_stream(vlm_json)

        # urllib.request.urlopen is used as a context manager
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=stream)
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            return detector.detect(image_path)

    def test_normal_defect_response_gives_list_of_strings(self, tmp_path: Path) -> None:
        """Normal flat-array issues returns a proper list[str] of descriptions.

        Why: Happy-path regression — confirms the parser still works correctly
             for well-formed model output after the bug fix.
        What: VLM returns {"defect": true, "issues": ["extra finger", "fused hands"]};
              asserts defects_found is ["extra finger", "fused hands"].
        Test: isinstance(issues[i], str) for all i; no stringified inner lists.
        """
        vlm_json = '{"defect": true, "issues": ["extra finger on left hand", "fused ring and middle fingers"]}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.defect is True
        assert result.issues == ["extra finger on left hand", "fused ring and middle fingers"]
        for item in result.issues:
            assert isinstance(item, str)

    def test_nested_array_issues_are_flattened(self, tmp_path: Path) -> None:
        """Nested issues array is flattened rather than str()-coerced to one element.

        Why: Regression — before the fix, issues=[["a","b","c"]] produced
             defects_found=["['a', 'b', 'c']"] (one ugly str()-of-list element).
        What: VLM returns {"defect": true, "issues": [["extra limb", "bad hand"]]};
              asserts defects_found == ["extra limb", "bad hand"] (two separate strings).
        Test: len(issues) == 2; no element starts with "[".
        """
        vlm_json = '{"defect": true, "issues": [["extra limb", "bad hand"]]}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.defect is True
        assert result.issues == [
            "extra limb",
            "bad hand",
        ], f"Nested array must be flattened; got: {result.issues!r}"
        for item in result.issues:
            assert isinstance(item, str)
            assert not item.startswith("["), (
                f"Element must not be a stringified inner list; got: {item!r}"
            )

    def test_placeholder_echo_not_returned_literally(self, tmp_path: Path) -> None:
        """If the model echoes '...' placeholders they are returned as strings, not crashed.

        Why: Even if a degraded/hallucinating model still echoes the old
             "..." placeholder, the parser must not crash and must return
             the echoed strings as individual list elements — callers can
             decide whether they look like real defects.  The important
             invariant is that defects_found is always a list[str], never
             a list containing a stringified inner list.
        What: VLM returns {"defect": true, "issues": ["...", "...", "..."]};
              asserts defects_found is ["...", "...", "..."] (three separate
              strings, each "..."), NOT ["['...', '...', '...']"].
        Test: len(issues) == 3; no element is a stringified list like "['...']".
        """
        vlm_json = '{"defect": true, "issues": ["...", "...", "..."]}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.defect is True
        # Each element must be its own string — not a single stringified list
        assert len(result.issues) == 3, f"Expected 3 separate strings; got: {result.issues!r}"
        for item in result.issues:
            assert isinstance(item, str)
            assert "[" not in item, f"Element must not be a stringified list; got: {item!r}"

    def test_nested_placeholder_echo_coercion_prevented(self, tmp_path: Path) -> None:
        """The original reported bug shape cannot reappear.

        Why: The bug produced defects_found=["['...', '...', '...', '...']"] —
             a single element that is a Python-list str() representation.
             This test asserts that shape is impossible with the fixed parser.
        What: Feeds the worst-case nested-placeholder form
              {"defect": true, "issues": [["...", "...", "...", "..."]]} and
              asserts no element in defects_found looks like a stringified list.
        Test: No element in defects_found contains "['..." pattern.
        """
        vlm_json = '{"defect": true, "issues": [["...", "...", "...", "..."]]}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.defect is True
        for item in result.issues:
            assert isinstance(item, str)
            # The reported bug shape: a string that starts with "['" (stringified Python list)
            assert not item.startswith("['"), (
                f"Stringified list escaped into defects_found; got: {item!r}"
            )

    def test_clean_image_response_gives_empty_issues(self, tmp_path: Path) -> None:
        """Clean image (defect=false) gives defect=False and empty issues list.

        Why: No-defect path must remain unaffected by the parsing fix.
        What: VLM returns {"defect": false, "issues": []}; asserts defect=False,
              issues=[].
        Test: result.defect is False; result.issues == [].
        """
        vlm_json = '{"defect": false, "issues": []}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.defect is False
        assert result.issues == []

    def test_issues_non_list_type_degrades_to_empty(self, tmp_path: Path) -> None:
        """If issues is not a list (e.g. a string), it degrades to empty list.

        Why: Defensive parsing — a badly-formed VLM response like
             {"defect": true, "issues": "some text"} must not crash.
        What: Feeds {"defect": true, "issues": "some text"}; asserts
              result.defect=True and result.issues==[] (graceful degradation).
        Test: result.issues == []; no TypeError raised.
        """
        vlm_json = '{"defect": true, "issues": "some malformed text"}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.defect is True
        assert result.issues == [], f"Non-list issues must degrade to []; got: {result.issues!r}"

    def test_prompt_contains_no_bare_placeholder(self) -> None:
        """The VLM prompt does not contain bare '...' as a copyable placeholder.

        Why: The original prompt had issues: ["..."] which the model echoed
             verbatim.  The fixed prompt uses concrete illustrative text.
        What: Checks that '\"...\"' (JSON string "...") does not appear in the
              constant _OLLAMA_DETECT_PROMPT.
        Test: '"..."' not in _OLLAMA_DETECT_PROMPT.
        """
        assert '"..."' not in _OLLAMA_DETECT_PROMPT, (
            "Prompt still contains bare '...' placeholder which the model can echo"
        )

    def test_empty_strings_filtered_from_issues(self, tmp_path: Path) -> None:
        """Empty and whitespace-only issue strings are dropped from the output.

        Why: A VLM may return empty strings or whitespace in the issues array,
             which would produce useless elements like "" or "   " in the output.
        What: Feeds {"defect": true, "issues": ["real defect", "", "   "]}; asserts
              only "real defect" appears in result.issues.
        Test: result.issues == ["real defect"].
        """
        vlm_json = '{"defect": true, "issues": ["real defect", "", "   "]}'
        result = self._detect_with_vlm_response(tmp_path, vlm_json)
        assert result.issues == ["real defect"], (
            f"Empty/whitespace strings must be filtered; got: {result.issues!r}"
        )


# ---------------------------------------------------------------------------
# Advisory 1 — OllamaAnatomyDetector.detect() bounded retry on JSONDecodeError
# ---------------------------------------------------------------------------


class TestOllamaDetectorJsonRetry:
    """detect() retries on transient JSONDecodeError; exhausting retries raises RuntimeError.

    Why: Moondream may emit a malformed streaming response on its first
         inference call (model warm-up).  detect() must recover transparently
         rather than propagating the raw JSONDecodeError to callers.
    What: Two scenarios — (a) _run_detect raises JSONDecodeError once then
          succeeds: detect() must return the successful DetectionResult; (b)
          _run_detect always raises JSONDecodeError: detect() must raise a
          RuntimeError containing "transient JSON decode" after all retries.
    """

    def test_retry_recovers_on_single_json_decode_error(self, tmp_path: Path) -> None:
        """detect() returns result when _run_detect fails once then succeeds.

        Why: Validates that the retry loop catches JSONDecodeError and continues.
        What: Monkeypatch _run_detect on the instance (not the class) to raise
              JSONDecodeError on the first call, then return a clean
              DetectionResult on the second call.  Assert detect() returns the
              DetectionResult and time.sleep was called once (backoff occurred).
        Test: result.defect is False; time.sleep called once.
        """
        detector = OllamaAnatomyDetector(model="moondream", base_url="http://localhost:11434")
        image_path = tmp_path / "stub.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\n")

        expected = DetectionResult(defect=False, issues=[])
        call_count = 0

        def _flaky_run_detect(path: Path) -> DetectionResult:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise json.JSONDecodeError("bad json", "", 0)
            return expected

        # Patch on the instance so `self` is NOT passed to the replacement.
        with (
            patch.object(detector, "_run_detect", _flaky_run_detect),
            patch("xgen.anatomy_guard.time.sleep") as mock_sleep,
        ):
            result = detector.detect(image_path)

        assert result == expected
        assert call_count == 2
        mock_sleep.assert_called_once()

    def test_all_retries_exhausted_raises_runtime_error(self, tmp_path: Path) -> None:
        """detect() raises RuntimeError with diagnostic message after all retries fail.

        Why: After exhausting retries the caller (AnatomyGuard.apply_guard)
             must receive a RuntimeError, not a raw JSONDecodeError, so it can
             log a meaningful warning and degrade gracefully.
        What: Monkeypatch _run_detect on the instance to always raise
              JSONDecodeError.  Assert detect() raises RuntimeError whose
              message contains "transient JSON decode" and the model name.
        Test: RuntimeError raised; "transient JSON decode" in str(exc);
              model name in str(exc).
        """
        detector = OllamaAnatomyDetector(model="moondream", base_url="http://localhost:11434")
        image_path = tmp_path / "stub.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\n")

        def _always_fail(path: Path) -> DetectionResult:
            raise json.JSONDecodeError("always bad", "", 0)

        # Patch on the instance so `self` is NOT passed to the replacement.
        with (
            patch.object(detector, "_run_detect", _always_fail),
            patch("xgen.anatomy_guard.time.sleep"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                detector.detect(image_path)

        msg = str(exc_info.value)
        assert "transient JSON decode" in msg, f"Expected diagnostic message; got: {msg!r}"
        assert "moondream" in msg, f"Model name missing from diagnostic; got: {msg!r}"

    def test_non_json_decode_errors_are_not_retried(self, tmp_path: Path) -> None:
        """detect() does not retry on non-JSONDecodeError exceptions.

        Why: Only JSONDecodeError is transient; connection errors should propagate
             immediately so AnatomyGuard can degrade gracefully without delay.
        What: Monkeypatch _run_detect on the instance to raise
              ConnectionRefusedError.  Assert it propagates immediately
              (call_count == 1) without sleeping or retrying.
        Test: ConnectionRefusedError raised; called exactly once.
        """
        detector = OllamaAnatomyDetector(model="moondream", base_url="http://localhost:11434")
        image_path = tmp_path / "stub.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\n")

        call_count = 0

        def _connection_error(path: Path) -> DetectionResult:
            nonlocal call_count
            call_count += 1
            raise ConnectionRefusedError("Ollama not running")

        # Patch on the instance so `self` is NOT passed to the replacement.
        with patch.object(detector, "_run_detect", _connection_error):
            with pytest.raises(ConnectionRefusedError):
                detector.detect(image_path)

        assert call_count == 1, "Non-JSONDecodeError must NOT be retried"


# ---------------------------------------------------------------------------
# Advisory 2 — seed-suffix vs sidecar consistency on anatomy-retry runs
# ---------------------------------------------------------------------------


class TestAnatomyRetrySeedConsistency:
    """Filename seed suffix matches JSON sidecar seed on anatomy-retry runs.

    Why: When the anatomy guard retries with a new seed, the output filename
         embeds the retry seed but the JSON sidecar previously wrote the
         original seed — causing a mismatch that confuses reproducibility.
    What: The generator now tracks final_seed (updated in _retry_generate)
          and writes it into both the ImageResult.seed field and the sidecar.
    """

    def _mflux_patch(self) -> dict[str, Any]:
        """Return sys.modules patch dict for mflux mocking."""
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

    def test_seed_in_result_matches_filename_stem_after_anatomy_retry(self, tmp_path: Path) -> None:
        """ImageResult.seed matches the seed embedded in the output filename.

        Why: On anatomy-retry runs the filename already embeds the retry seed;
             ImageResult.seed must agree so callers can reproduce the result.
        What: Inject a detector that returns defect=True on the first call
              (triggers retry), then defect=False on the second call (clean).
              Assert ImageResult.seed matches the seed in the filename stem.
        Test: str(result.seed) in result.path.stem.
        """

        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        detector = _SequenceDetector(
            [
                DetectionResult(defect=True, issues=["extra finger"]),
                DetectionResult(defect=False, issues=[]),
            ]
        )
        cfg = AppConfig(anatomy_guard=True, anatomy_retries=3)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T0",
            _anatomy_detector=detector,
        )
        req = _make_req(output_dir=tmp_path, metadata=False, seed=42, model="dev")

        with patch.dict("sys.modules", self._mflux_patch()):
            result = gen.generate(req)

        # The filename stem must contain the actual seed used.
        assert str(result.seed) in result.path.stem, (
            f"Filename stem {result.path.stem!r} does not contain seed {result.seed}"
        )
        # The retry seed (base=42, attempt=1) must differ from base seed.
        from xgen.anatomy_guard import retry_seed as _retry_seed

        expected_retry_seed = _retry_seed(42, 1)
        assert result.seed == expected_retry_seed, (
            f"Expected seed {expected_retry_seed} after one retry; got {result.seed}"
        )

    def test_sidecar_seed_matches_filename_stem_after_anatomy_retry(self, tmp_path: Path) -> None:
        """JSON sidecar seed matches the seed embedded in the output filename.

        Why: The sidecar is authoritative for reproducibility — it must record
             the seed that actually produced the accepted image, not the base seed.
        What: Same retry scenario as above; enable metadata=True; read the JSON
              sidecar and assert sidecar["seed"] matches the seed in the stem.
        Test: str(sidecar["seed"]) in result.path.stem.
        """
        import json as _json

        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        detector = _SequenceDetector(
            [
                DetectionResult(defect=True, issues=["fused fingers"]),
                DetectionResult(defect=False, issues=[]),
            ]
        )
        cfg = AppConfig(anatomy_guard=True, anatomy_retries=3)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T1",
            _anatomy_detector=detector,
        )
        req = _make_req(output_dir=tmp_path, metadata=True, seed=100, model="dev")

        with patch.dict("sys.modules", self._mflux_patch()):
            result = gen.generate(req)

        sidecar_path = result.path.with_suffix(".json")
        assert sidecar_path.exists(), f"Sidecar not written: {sidecar_path}"
        sidecar = _json.loads(sidecar_path.read_text())
        sidecar_seed = sidecar["seed"]

        assert str(sidecar_seed) in result.path.stem, (
            f"Sidecar seed {sidecar_seed} not found in filename stem {result.path.stem!r}"
        )

    def test_no_retry_seed_matches_original(self, tmp_path: Path) -> None:
        """When no anatomy retry occurs, seed in filename and sidecar equals req.seed.

        Why: Ensures the final_seed tracking does not corrupt the seed on
             the happy path (no retries needed).
        What: Clean detector; req.seed=77; assert result.seed == 77 and
              "77" in filename stem.
        Test: result.seed == 77; "77" in result.path.stem.
        """
        import json as _json

        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        detector = _ConstantDetector(defect=False)
        cfg = AppConfig(anatomy_guard=True, anatomy_retries=3)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T2",
            _anatomy_detector=detector,
        )
        req = _make_req(output_dir=tmp_path, metadata=True, seed=77, model="dev")

        with patch.dict("sys.modules", self._mflux_patch()):
            result = gen.generate(req)

        assert result.seed == 77
        assert "77" in result.path.stem, f"Seed 77 not in filename stem {result.path.stem!r}"
        sidecar = _json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["seed"] == 77

    def test_sidecar_seed_not_poisoned_when_retry_generation_fails(self, tmp_path: Path) -> None:
        """sidecar seed equals ORIGINAL seed when a retry _generate_one raises.

        Why: If final_seed is updated before _generate_one is called and the
             call then raises, the sidecar would record the retry seed while
             the accepted file on disk has the original seed in its stem.
             This is the exact mismatch Advisory 2 was meant to prevent.
        What: Inject detector that returns defect=True on first call (triggers
              retry).  Monkeypatch _generate_one so it succeeds for call 1
              (initial) but raises RuntimeError on call 2 (retry).  The guard
              catches the exception and returns the initial path, which has the
              original seed in its stem.  Assert sidecar["seed"] and
              result.seed both equal the original seed, NOT the retry seed.
        Test: sidecar["seed"] == 42; result.seed == 42;
              str(42) in result.path.stem.
        NOTE: Without the fix (final_seed = new_seed BEFORE _generate_one),
              this test fails because sidecar["seed"] == retry_seed(42, 1).
        """
        import json as _json

        from xgen.config import AppConfig
        from xgen.generators.image import MFluxImageGenerator

        # Detector fires defect=True once, causing a retry attempt.
        # The retry will fail, so the guard returns the initial path.
        detector = _SequenceDetector([DetectionResult(defect=True, issues=["extra limb"])])
        cfg = AppConfig(anatomy_guard=True, anatomy_retries=3)
        gen = MFluxImageGenerator(
            config=cfg,
            _now_tag_fn=lambda: "T3",
            _anatomy_detector=detector,
        )
        req = _make_req(output_dir=tmp_path, metadata=True, seed=42, model="dev")

        call_count = 0
        original_generate_one = gen._generate_one  # type: ignore[attr-defined]

        def _generate_one_fail_on_retry(
            req_inner: Any,
            spec_inner: Any,
            seed_inner: int,
            model_inner: Any,
            augmented_negative: Any,
        ) -> tuple[Any, Any]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call (initial generation) succeeds.
                return original_generate_one(
                    req_inner, spec_inner, seed_inner, model_inner, augmented_negative
                )
            # Second call (retry) raises — simulates disk full, OOM, etc.
            raise RuntimeError("Simulated generation failure on retry")

        with (
            patch.dict("sys.modules", self._mflux_patch()),
            patch.object(gen, "_generate_one", _generate_one_fail_on_retry),
        ):
            result = gen.generate(req)

        # The retry failed, so the accepted file is from the initial generation.
        assert result.seed == 42, (
            f"result.seed should be original 42, not retry seed; got {result.seed}"
        )
        assert "42" in result.path.stem, (
            f"Filename stem {result.path.stem!r} should contain original seed 42"
        )
        sidecar = _json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["seed"] == 42, (
            f"Sidecar seed should be 42 (original); got {sidecar['seed']}. "
            f"This indicates final_seed was poisoned before _generate_one completed."
        )


class TestSystemPromptCoexistence:
    """The image system prompt (request_builder) and the anatomy guard's Layer-1
    augmentation (generators/image.py) both touch the negative prompt; verify
    they coexist without clobbering each other or crashing.

    Why: build_image_request injects a system negative for guidance models; the
         generator later runs AnatomyGuard.augment_request_negatives on top of
         that same negative. Both sets of tokens must survive (harmless
         redundancy is acceptable — see build_anatomy_negative's no-dedup note).
    What: Build a dev request with a distinctive custom system negative, then
         apply the Layer-1 augmentation to the resulting negative_prompt.
    Test: Both the custom system token and an anatomy-guard token are present,
         no exception raised.
    """

    def test_system_negative_and_anatomy_negative_both_present(self, tmp_path: Path) -> None:
        from xgen.config import AppConfig
        from xgen.request_builder import build_image_request

        cfg = AppConfig(settings_path=tmp_path / "settings.json", output_dir=tmp_path)
        req, _ = build_image_request(
            prompt="a fox",
            model="dev",
            input_image=None,
            strength=None,
            steps=None,
            guidance=None,
            width=1024,
            height=1024,
            quantize=None,
            seed=None,
            output_dir=tmp_path,
            raw_prompt=False,
            style_ref=None,
            redux_strength=None,
            control_image=None,
            controlnet_strength=None,
            mask=None,
            theme_name=None,
            preset_name=None,
            config=cfg,
            system_negative_prompt="watermark, signature",
        )
        # The request already carries the custom system negative.
        assert req.negative_prompt is not None
        assert "watermark" in req.negative_prompt

        # The anatomy guard's Layer-1 augmentation runs downstream on this value.
        guard = AnatomyGuard()
        augmented = guard.augment_request_negatives(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            supports_negative_prompt=True,
            default_guidance=3.5,
        )
        assert augmented is not None
        # Both the system negative and the anatomy-guard tokens survive.
        assert "watermark" in augmented
        assert "extra limbs" in augmented
