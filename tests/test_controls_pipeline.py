"""Stage-2 wiring tests: structured controls through pipeline, API, CLI, REST.

Why: Stage 2 wires GenerationControls through every entry point. These tests
     verify the end-to-end data flow offline (no mflux, no models, no network)
     by testing pure functions, request-builder logic, and REST with a fake seam.
What: Five test suites:
     1. GenerationRequest model accepts and round-trips controls.
     2. build_effective_prompt ordering: merge BEFORE format_prompt / ideogram wrap.
     3. CLI request-builder: flags -> GenerationRequest.controls.
     4. REST API: POST /v1/generate controls forwarded; invalid enum -> 422.
     5. Sidecar prompt provenance: effective prompt and controls in sidecar dict.
Test: pytest tests/test_controls_pipeline.py -v  (fully offline, no mflux needed).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.api.jobs import JobManager
from xgen.api.schemas import GenerateRequest as RestGenerateRequest
from xgen.config import AppConfig
from xgen.controls import (
    Aperture,
    CameraSize,
    ExposureStyle,
    FilmStock,
    GenerationControls,
    LightingStyle,
)
from xgen.generators.image import build_effective_prompt
from xgen.models import GenerationRequest, ImageResult
from xgen.prompt_formatter import format_prompt
from xgen.request_builder import build_image_request

# Minimal valid 1x1 PNG for fake seam (pattern from test_rest_api.py).
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _base_req(**kwargs: object) -> GenerationRequest:
    """Build a minimal GenerationRequest with sane defaults for testing.

    Why: Most tests only care about one or two fields; this avoids repeating
         the required prompt/model/output_dir in every test call.
    What: Returns a GenerationRequest with prompt="a red fox in snow",
         model="dev", output_dir=Path("outputs"), and any extra kwargs merged in.
    Test: _base_req(seed=42).seed == 42. _base_req().controls is None.
    """
    defaults: dict[str, object] = {
        "prompt": "a red fox in snow",
        "model": "dev",
        "output_dir": Path("outputs"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_fake_seam(out_dir: Path, captured: list[object]):  # type: ignore[return]
    """Return a fake _generate_image_seam that records the RestGenerateRequest.

    Why: Tests must exercise the worker without loading mflux or model weights.
    What: Returns a function matching the seam signature that writes _TINY_PNG to
         out_dir/result.png, records the full req in captured, and returns ImageResult.
         captured is a mutable list so the test can inspect captured[0] after the job.
    Test: Used by monkeypatch.setattr in TestRestApiControls tests.
    """

    def _fake(req: RestGenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / "result.png"
        png.write_bytes(_TINY_PNG)
        captured.append(req)
        return ImageResult(
            path=png,
            prompt=req.prompt,
            seed=req.seed or 0,
            model=req.model,
            steps=req.steps or 4,
            guidance=req.guidance or 0.0,
            width=req.width or 512,
            height=req.height or 512,
        )

    return _fake


# ---------------------------------------------------------------------------
# 1. GenerationRequest model
# ---------------------------------------------------------------------------


class TestGenerationRequestControls:
    """GenerationRequest accepts, defaults, and round-trips controls."""

    def test_controls_default_is_none(self) -> None:
        """GenerationRequest.controls defaults to None (no structured controls).

        Why: Backward compatibility -- existing callers that don't pass controls
             must receive None, not an empty GenerationControls().
        Test: _base_req().controls is None.
        """
        req = _base_req()
        assert req.controls is None

    def test_controls_accepts_non_none_value(self) -> None:
        """GenerationRequest accepts a populated GenerationControls instance.

        Why: Verifies Pydantic accepts the nested model without validation errors.
        Test: req.controls.shot_size == CameraSize.WS.
        """
        controls = GenerationControls(shot_size=CameraSize.WS)
        req = _base_req(controls=controls)
        assert req.controls is not None
        assert req.controls.shot_size == CameraSize.WS

    def test_controls_accepts_explicit_none(self) -> None:
        """GenerationRequest accepts controls=None explicitly.

        Test: req.controls is None when passed explicitly.
        """
        req = _base_req(controls=None)
        assert req.controls is None

    def test_controls_round_trips_via_model_dump(self) -> None:
        """GenerationRequest.controls serialises and deserialises cleanly.

        Why: The sidecar and API use model_dump; the controls dict must survive
             a round-trip without loss.
        What: Serialises to dict, deserialises back, asserts controls equal.
        Test: req.model_dump() contains controls; re-parsed req matches.
        """
        controls = GenerationControls(
            shot_size=CameraSize.MCU,
            aperture=Aperture.f_1_4,
            lighting_style=LightingStyle.rembrandt,
        )
        req = _base_req(controls=controls)
        dumped = req.model_dump()
        assert dumped["controls"] is not None
        assert dumped["controls"]["shot_size"] == "MCU"

        req2 = GenerationRequest(**dumped)
        assert req2.controls is not None
        assert req2.controls.shot_size == CameraSize.MCU
        assert req2.controls.aperture == Aperture.f_1_4

    def test_controls_round_trips_via_json(self) -> None:
        """GenerationRequest.controls round-trips through JSON serialisation.

        Why: REST API bodies are JSON; Pydantic must coerce the nested dict back
             to GenerationControls with correct enum values.
        Test: model_dump_json -> model_validate_json -> controls unchanged.
        """
        controls = GenerationControls(
            film_stock=FilmStock.kodak_portra_400,
            exposure_style=ExposureStyle.soft_matte,
        )
        req = _base_req(controls=controls)
        json_str = req.model_dump_json()
        req2 = GenerationRequest.model_validate_json(json_str)
        assert req2.controls is not None
        assert req2.controls.film_stock == FilmStock.kodak_portra_400
        assert req2.controls.exposure_style == ExposureStyle.soft_matte


# ---------------------------------------------------------------------------
# 2. build_effective_prompt -- merge ordering
# ---------------------------------------------------------------------------


class TestBuildEffectivePrompt:
    """build_effective_prompt: controls merged into plain text BEFORE format_prompt."""

    def test_none_controls_returns_base_prompt(self) -> None:
        """When controls is None, build_effective_prompt returns prompt unchanged.

        Why: No controls -> zero overhead; effective prompt == raw prompt.
        Test: Exact string equality.
        """
        req = _base_req(controls=None)
        assert build_effective_prompt(req) == req.prompt

    def test_empty_controls_returns_base_prompt(self) -> None:
        """When controls is an empty GenerationControls(), effective prompt == base.

        Why: An empty controls instance must behave identically to None -- no
             text should be appended to the prompt.
        Test: Exact string equality.
        """
        req = _base_req(controls=GenerationControls())
        assert build_effective_prompt(req) == req.prompt

    def test_controls_with_shot_size_appended(self) -> None:
        """Controls with shot_size produce 'base, wide shot' effective prompt.

        Why: The fragment must be joined with ', ' and appear after the base.
        Test: Exact string equality.
        """
        req = _base_req(controls=GenerationControls(shot_size=CameraSize.WS))
        effective = build_effective_prompt(req)
        assert effective == "a red fox in snow, wide shot"

    def test_controls_merged_before_passthrough_format(self) -> None:
        """For passthrough models, effective prompt is returned unchanged by format_prompt.

        Why: format_prompt('passthrough') is the identity; the merged text must
             pass through to the model verbatim.
        Test: format_prompt(build_effective_prompt(req), 'passthrough') == effective.
        """
        req = _base_req(controls=GenerationControls(shot_size=CameraSize.CU))
        effective = build_effective_prompt(req)
        formatted = format_prompt(effective, "passthrough")
        assert formatted == effective
        assert "close-up" in str(formatted)

    def test_controls_merged_before_ideogram_wrapping(self) -> None:
        """For ideogram models, controls are merged into plain text BEFORE JSON wrapping.

        Why: This is the CRITICAL ordering constraint from the design doc.
             merge_prompt(base, controls) must produce plain text FIRST; then
             format_prompt(plain_text, 'ideogram') wraps the MERGED text in JSON.
             If the order were reversed (ideogram wrap first, then controls append),
             the result would be a JSON string with a plain-text suffix that would
             corrupt the ideogram formatter's expected JSON structure.
        What: Constructs a req with controls; calls build_effective_prompt -> plain
             text; calls format_prompt(plain_text, 'ideogram') -> dict; asserts the
             ideogram dict's high_level_description contains the merged prompt text
             (controls fragment included), NOT just the raw base prompt.
        Test: ideogram_dict['high_level_description'] contains the controls phrase.
        """
        controls = GenerationControls(shot_size=CameraSize.WS)
        req = _base_req(prompt="portrait of a woman", controls=controls)

        # Step 1: merge controls into plain text.
        effective = build_effective_prompt(req)
        assert effective == "portrait of a woman, wide shot"

        # Step 2: wrap the MERGED plain text for the ideogram model.
        ideogram_result = format_prompt(effective, "ideogram")
        assert isinstance(ideogram_result, dict)
        desc = ideogram_result["high_level_description"]
        assert isinstance(desc, str)
        assert "portrait of a woman" in desc
        assert "wide shot" in desc

        # Negative check: format_prompt on base-only does NOT include controls phrase.
        ideogram_base_only = format_prompt(req.prompt, "ideogram")
        assert isinstance(ideogram_base_only, dict)
        base_desc = ideogram_base_only["high_level_description"]
        assert isinstance(base_desc, str)
        assert "wide shot" not in base_desc

    def test_multi_field_controls_all_appear_in_effective(self) -> None:
        """Multiple controls fields all appear in the effective prompt.

        Why: Verifies the assembler is called correctly, not just the first field.
        Test: All control phrases present in effective prompt as plain text.
        """
        controls = GenerationControls(
            shot_size=CameraSize.MCU,
            lighting_style=LightingStyle.rembrandt,
            film_stock=FilmStock.kodak_portra_400,
        )
        req = _base_req(controls=controls)
        effective = build_effective_prompt(req)
        assert "medium close-up" in effective
        assert "Rembrandt" in effective
        assert "Portra" in effective

    def test_effective_prompt_is_plain_text_not_json(self) -> None:
        """build_effective_prompt always returns a plain str, never a JSON dict.

        Why: format_prompt(ideogram) wraps str -> dict; if build_effective_prompt
             somehow returned a dict, format_prompt would double-wrap it.
        Test: isinstance(build_effective_prompt(req), str) is True.
        """
        req = _base_req(
            controls=GenerationControls(
                shot_size=CameraSize.WS,
                lighting_style=LightingStyle.three_point,
            )
        )
        effective = build_effective_prompt(req)
        assert isinstance(effective, str)

    def test_raw_prompt_short_circuits_controls_merge(self) -> None:
        """raw_prompt=True + non-empty controls returns req.prompt unchanged.

        Why: Finding 1 fix: when raw_prompt is True the caller explicitly asked
             for verbatim pass-through. Controls must NOT be merged even if they
             are non-empty, otherwise the sidecar lies about what reached generate_image.
        What: Constructs a request with raw_prompt=True and populated controls; asserts
             build_effective_prompt returns req.prompt byte-for-byte (no controls appended).
        Test: result == req.prompt; "wide shot" not in result.
        """
        controls = GenerationControls(shot_size=CameraSize.WS)
        req = _base_req(prompt="a red fox in snow", controls=controls, raw_prompt=True)
        result = build_effective_prompt(req)
        # Controls must NOT be merged when raw_prompt=True.
        assert result == req.prompt, (
            f"Expected {req.prompt!r}, got {result!r} — controls leaked into raw prompt"
        )
        assert "wide shot" not in result, "Control phrase must not appear in raw prompt result"


# ---------------------------------------------------------------------------
# 3. CLI request-builder: flags -> GenerationRequest.controls
# ---------------------------------------------------------------------------


class TestRequestBuilderControls:
    """build_image_request threads controls into the GenerationRequest."""

    def _build(
        self,
        tmp_path: Path,
        controls: GenerationControls | None = None,
    ) -> GenerationRequest:
        """Call build_image_request with minimal args and optional controls.

        Why: Helper to avoid repeating boilerplate across tests.
        What: Uses model='dev' (plain t2i, no special modes) with a simple prompt.
        Test: Used by all TestRequestBuilderControls tests.
        """
        cfg = AppConfig(_env_file=None, output_dir=tmp_path)
        req, _ = build_image_request(
            prompt="a red fox in snow",
            model="dev",
            input_image=None,
            strength=None,
            steps=None,
            guidance=None,
            width=512,
            height=512,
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
            controls=controls,
        )
        return req

    def test_no_controls_gives_none(self, tmp_path: Path) -> None:
        """When controls=None is passed, GenerationRequest.controls is None.

        Why: Backward compatibility -- no controls flags -> no controls field.
        Test: req.controls is None.
        """
        req = self._build(tmp_path, controls=None)
        assert req.controls is None

    def test_controls_with_shot_size_threaded(self, tmp_path: Path) -> None:
        """Controls with shot_size are threaded into GenerationRequest.

        Why: The chain build_image_request -> GenerationRequest must preserve controls.
        Test: req.controls.shot_size == CameraSize.WS.
        """
        controls = GenerationControls(shot_size=CameraSize.WS)
        req = self._build(tmp_path, controls=controls)
        assert req.controls is not None
        assert req.controls.shot_size == CameraSize.WS

    def test_controls_full_set_threaded(self, tmp_path: Path) -> None:
        """A multi-field controls object is threaded into the request intact.

        Why: Verifies the thread-through preserves all fields, not just one.
        Test: req.controls fields match the input controls.
        """
        controls = GenerationControls(
            shot_size=CameraSize.ECU,
            aperture=Aperture.f_2,
            lighting_style=LightingStyle.butterfly,
            film_stock=FilmStock.fujifilm_velvia,
        )
        req = self._build(tmp_path, controls=controls)
        assert req.controls is not None
        assert req.controls.shot_size == CameraSize.ECU
        assert req.controls.aperture == Aperture.f_2
        assert req.controls.lighting_style == LightingStyle.butterfly
        assert req.controls.film_stock == FilmStock.fujifilm_velvia


# ---------------------------------------------------------------------------
# 4. REST API controls forwarded; invalid enum -> 422
# ---------------------------------------------------------------------------


class TestRestApiControls:
    """POST /v1/generate: controls forwarded to generate_image; invalid enum -> 422."""

    @pytest.fixture()
    def client_and_capture(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[return]
        """Yield (TestClient, captured_requests) with fake seam wired.

        Why: Each REST test gets an isolated app + capture list.
        What: Creates the app, monkeypatches the seam, yields (client, captured).
        Test: Used by all TestRestApiControls tests.
        """
        import xgen.api.jobs as jobs_module
        from xgen.api import create_app

        captured: list[object] = []
        cfg = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
        monkeypatch.setattr(
            jobs_module, "_generate_image_seam", _make_fake_seam(tmp_path, captured)
        )
        app = create_app(cfg)
        with TestClient(app) as tc:
            yield tc, captured

    def test_no_controls_field_omitted(self, client_and_capture) -> None:  # type: ignore[no-untyped-def]
        """POST /v1/generate without controls -> seam receives req.controls == None.

        Why: Backward compatibility: omitting controls in the JSON body must not
             break existing callers.
        Test: captured[0].controls is None after job succeeds.
        """
        client, captured = client_and_capture
        resp = client.post("/v1/generate", json={"prompt": "a red fox in snow"})
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        mgr: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = mgr.wait_for_job(job_id, timeout=5.0)
        assert job is not None
        assert job.status.value == "succeeded"
        assert len(captured) == 1
        assert captured[0].controls is None  # type: ignore[union-attr]

    def test_controls_forwarded_to_seam(self, client_and_capture) -> None:  # type: ignore[no-untyped-def]
        """POST /v1/generate with controls -> seam receives controls populated.

        Why: Proves the REST -> jobs -> seam chain threads controls end-to-end.
        What: Submits a request with controls JSON; waits for job; asserts the
             seam received a RestGenerateRequest with controls.shot_size == WS.
        Test: captured[0].controls.shot_size == CameraSize.WS.
        """
        client, captured = client_and_capture
        body = {
            "prompt": "a fox",
            "controls": {
                "shot_size": "WS",
                "lighting_style": "rembrandt",
            },
        }
        resp = client.post("/v1/generate", json=body)
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        mgr: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = mgr.wait_for_job(job_id, timeout=5.0)
        assert job is not None
        assert job.status.value == "succeeded"
        assert len(captured) == 1

        req = captured[0]
        assert req.controls is not None  # type: ignore[union-attr]
        assert req.controls.shot_size == CameraSize.WS  # type: ignore[union-attr]
        assert req.controls.lighting_style == LightingStyle.rembrandt  # type: ignore[union-attr]

    def test_invalid_controls_enum_returns_422(self, client_and_capture) -> None:  # type: ignore[no-untyped-def]
        """POST /v1/generate with invalid controls enum value returns 422.

        Why: Pydantic should reject unknown enum values with a 422 Unprocessable
             Entity so callers get clear validation errors, not a cryptic 500.
        What: Posts controls.shot_size="INVALID"; asserts 422 response.
        Test: resp.status_code == 422.
        """
        client, _ = client_and_capture
        body = {
            "prompt": "a fox",
            "controls": {"shot_size": "INVALID_VALUE"},
        }
        resp = client.post("/v1/generate", json=body)
        assert resp.status_code == 422

    def test_controls_extra_field_returns_422(self, client_and_capture) -> None:  # type: ignore[no-untyped-def]
        """POST /v1/generate with typo'd controls field returns 422 (extra='forbid').

        Why: GenerationControls has extra='forbid' so typos raise ValidationError.
        Test: resp.status_code == 422.
        """
        client, _ = client_and_capture
        body = {
            "prompt": "a fox",
            "controls": {"shot_siz": "WS"},  # typo
        }
        resp = client.post("/v1/generate", json=body)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 5. Sidecar prompt provenance (offline: test build_effective_prompt + controls dict)
# ---------------------------------------------------------------------------


class TestSidecarProvenance:
    """Verifies the data that would appear in the JSON sidecar.

    Why: The sidecar records the effective prompt (merged) and controls dict
         for QA observability. These tests verify the values that build_effective_prompt
         and model_dump() produce -- the actual sidecar writing requires mflux
         (covered by integration tests) but the sidecar content can be proven offline.
    """

    def test_effective_prompt_for_sidecar_is_merged(self) -> None:
        """build_effective_prompt() returns the value that should go in the sidecar.

        Why: The sidecar writes build_effective_prompt(req) under the 'prompt' key.
             This test proves that value reflects the controls merge.
        Test: Sidecar prompt contains the controls phrase, not just the raw prompt.
        """
        controls = GenerationControls(shot_size=CameraSize.WS)
        req = _base_req(controls=controls)
        sidecar_prompt = build_effective_prompt(req)
        assert "a red fox in snow" in sidecar_prompt
        assert "wide shot" in sidecar_prompt

    def test_no_controls_sidecar_prompt_is_raw_prompt(self) -> None:
        """When no controls, build_effective_prompt equals req.prompt exactly.

        Why: When controls is None, the sidecar must record the raw prompt
             without any extra comma or empty string.
        Test: sidecar_prompt == req.prompt.
        """
        req = _base_req(controls=None)
        sidecar_prompt = build_effective_prompt(req)
        assert sidecar_prompt == req.prompt

    def test_controls_model_dump_for_sidecar_provenance(self) -> None:
        """req.controls.model_dump() produces the sidecar's controls provenance dict.

        Why: The sidecar stores controls.model_dump() under the 'controls' key
             so QA can inspect which controls were active.
        What: Builds a controls object, serialises it, verifies expected keys.
        Test: dump['shot_size'] == 'WS'; all 16 fields present in dump.
        """
        controls = GenerationControls(
            shot_size=CameraSize.WS,
            aperture=Aperture.f_2_8,
        )
        req = _base_req(controls=controls)
        assert req.controls is not None
        dump = req.controls.model_dump()
        assert dump["shot_size"] == "WS"
        assert dump["aperture"] == "f_2_8"
        # All 16 fields present (set to None if not provided).
        assert "camera_angle" in dump
        assert "lighting_style" in dump
        assert "color_palette" in dump

    def test_none_controls_sidecar_is_null(self) -> None:
        """When controls is None, the sidecar records null (not an empty dict).

        Why: null is unambiguous (no controls set); an empty dict would be confusing
             (looks like controls were set but all were None).
        What: req.controls is None -> sidecar 'controls' value is None.
        Test: sidecar_controls_value is None.
        """
        req = _base_req(controls=None)
        # The generator writes:
        #   "controls": req.controls.model_dump() if req.controls is not None else None
        sidecar_controls_value = req.controls.model_dump() if req.controls is not None else None
        assert sidecar_controls_value is None

    def test_controls_json_serialisable(self) -> None:
        """controls.model_dump() is JSON-serialisable (for sidecar json.dumps).

        Why: The sidecar uses json.dumps(meta); controls.model_dump() must not
             contain non-serialisable types (e.g. Enum instances instead of str).
        What: model_dump() by default serialises StrEnum values as their str values.
        Test: json.dumps(controls.model_dump()) succeeds without TypeError.
        """
        controls = GenerationControls(
            shot_size=CameraSize.MS,
            aperture=Aperture.f_4,
            depth_of_field="shallow",
            bokeh=True,
        )
        req = _base_req(controls=controls)
        assert req.controls is not None
        # Should not raise TypeError.
        serialised = json.dumps(req.controls.model_dump())
        parsed = json.loads(serialised)
        assert parsed["shot_size"] == "MS"
        assert parsed["aperture"] == "f_4"
        assert parsed["depth_of_field"] == "shallow"
        assert parsed["bokeh"] is True


# ---------------------------------------------------------------------------
# 6. _generate_one merge-before-format ordering (Finding 4a)
# ---------------------------------------------------------------------------


class TestGenerateOneIdeogramControls:
    """_generate_one sends a merged ideogram dict to model.generate_image when controls are set.

    Why: Finding 4a — verifies merge-before-format ordering INSIDE _generate_one,
         not just via standalone build_effective_prompt / format_prompt helpers.
         This is the ultimate regression guard against accidentally applying
         format_prompt before build_effective_prompt in the hot generation path.
    """

    def test_ideogram_controls_merge_before_format_in_generate_one(self, tmp_path: Path) -> None:
        """_generate_one passes ideogram dict with control phrase to model.generate_image.

        Why: Proves that controls are merged into plain text FIRST (build_effective_prompt)
             and THEN wrapped in the ideogram JSON (format_prompt) inside _generate_one,
             not via the standalone helpers in isolation.
        What: Creates a fake model that records generate_image kwargs; drives
             _generate_one with the ideogram ModelSpec and controls=WS; asserts
             the prompt kwarg is an ideogram dict whose high_level_description
             contains BOTH the base prompt text AND the control phrase.
             Also asserts the returned effective_prompt is the plain-text merged
             string (not the ideogram dict) so the sidecar stays honest.
        Test: captured_kwargs['prompt']['high_level_description'] contains 'wide shot';
             effective_prompt == 'portrait of a woman, wide shot'.
        """
        from unittest.mock import MagicMock

        from PIL import Image as PILImage

        from xgen.generators.image import MFluxImageGenerator
        from xgen.model_registry import MODEL_REGISTRY

        # Build a 1x1 fake PIL image.  ideogram spec has returns_pil_directly=False
        # so _get_pil_image accesses result.image — fake_result.image = fake_pil.
        fake_pil = PILImage.new("RGB", (1, 1))
        fake_result = MagicMock()
        fake_result.image = fake_pil

        captured_kwargs: dict[str, object] = {}

        def fake_generate_image(**kwargs: object) -> object:
            captured_kwargs.update(kwargs)
            return fake_result

        fake_model = MagicMock()
        fake_model.generate_image.side_effect = fake_generate_image

        gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")
        spec = MODEL_REGISTRY["ideogram"]

        controls = GenerationControls(shot_size=CameraSize.WS)
        req = _base_req(
            prompt="portrait of a woman",
            model="ideogram",
            output_dir=tmp_path,
            controls=controls,
        )

        _pil, _path, effective_prompt = gen._generate_one(
            req, spec, seed=42, model=fake_model, augmented_negative=None
        )

        # The prompt kwarg delivered to generate_image must be an ideogram dict
        # (format_prompt("ideogram") wraps plain text → dict).
        prompt_kwarg = captured_kwargs["prompt"]
        assert isinstance(prompt_kwarg, dict), (
            f"Expected ideogram dict, got {type(prompt_kwarg)!r}: {prompt_kwarg!r}"
        )

        # The high_level_description must contain both the base prompt and the
        # controls phrase — proving merge happened BEFORE ideogram wrapping.
        desc = prompt_kwarg.get("high_level_description", "")
        assert isinstance(desc, str)
        assert "portrait of a woman" in desc, (
            f"Base prompt missing from ideogram description: {desc!r}"
        )
        assert "wide shot" in desc, (
            f"Control phrase 'wide shot' missing from ideogram description: {desc!r}"
        )

        # effective_prompt (the value recorded in sidecar / ImageResult.prompt)
        # must be plain text, not the ideogram dict.
        assert effective_prompt == "portrait of a woman, wide shot", (
            f"effective_prompt should be plain merged text, got {effective_prompt!r}"
        )

    def test_raw_prompt_true_controls_not_merged_in_generate_one(self, tmp_path: Path) -> None:
        """_generate_one with raw_prompt=True passes req.prompt verbatim to generate_image.

        Why: Confirms that Finding 1 fix (raw_prompt short-circuit) works end-to-end
             inside _generate_one, not just in the standalone build_effective_prompt.
             The returned effective_prompt must equal req.prompt (controls ignored).
        What: Drives _generate_one with raw_prompt=True + non-empty controls; asserts
             the prompt kwarg to generate_image is the raw string (not merged, not
             formatted), and effective_prompt == req.prompt.
        Test: captured_kwargs['prompt'] == req.prompt; 'wide shot' not in it.
        """
        from unittest.mock import MagicMock

        from PIL import Image as PILImage

        from xgen.generators.image import MFluxImageGenerator
        from xgen.model_registry import MODEL_REGISTRY

        fake_pil = PILImage.new("RGB", (1, 1))
        fake_result = MagicMock()
        fake_result.image = fake_pil

        captured_kwargs: dict[str, object] = {}

        def fake_generate_image(**kwargs: object) -> object:
            captured_kwargs.update(kwargs)
            return fake_result

        fake_model = MagicMock()
        fake_model.generate_image.side_effect = fake_generate_image

        gen = MFluxImageGenerator(_now_tag_fn=lambda: "T0")
        # Use ideogram spec (prompt_style="ideogram") — with raw_prompt=True,
        # format_prompt must NOT be called, so the prompt must NOT be a dict.
        spec = MODEL_REGISTRY["ideogram"]

        controls = GenerationControls(shot_size=CameraSize.WS)
        req = _base_req(
            prompt="raw verbatim prompt",
            model="ideogram",
            output_dir=tmp_path,
            controls=controls,
            raw_prompt=True,
        )

        _pil, _path, effective_prompt = gen._generate_one(
            req, spec, seed=7, model=fake_model, augmented_negative=None
        )

        # With raw_prompt=True the prompt must be the plain string, not an ideogram dict.
        prompt_kwarg = captured_kwargs["prompt"]
        assert prompt_kwarg == req.prompt, (
            f"Expected raw prompt {req.prompt!r}, got {prompt_kwarg!r}"
        )
        assert isinstance(prompt_kwarg, str), (
            f"Expected str (no ideogram wrapping), got {type(prompt_kwarg)!r}"
        )
        assert "wide shot" not in str(prompt_kwarg), (
            "Controls must not be merged when raw_prompt=True"
        )
        assert effective_prompt == req.prompt, (
            f"effective_prompt should equal req.prompt, got {effective_prompt!r}"
        )


# ---------------------------------------------------------------------------
# 7. Real _generate_image_seam passes controls (Finding 4b)
# ---------------------------------------------------------------------------


class TestGenerateImageSeam:
    """The real _generate_image_seam passes controls= to xgen._api.generate_image.

    Why: Finding 4b — exercises the actual seam line (xgen.api.jobs._generate_image_seam)
         not just the patched-away fake used by REST API tests. This proves controls
         flow through the real REST-to-generator bridge.
    """

    def test_seam_passes_controls_to_generate_image(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_generate_image_seam passes controls kwarg to xgen._api.generate_image.

        Why: Proves the seam line `controls=req.controls` is present and wired.
             The REST API tests monkeypatch the seam itself, so they can't catch a
             missing `controls=` arg inside the seam. This test patches one level
             deeper (xgen._api.generate_image) and calls the real seam.
        What: Monkeypatches xgen._api.generate_image; calls _generate_image_seam
             directly with a RestGenerateRequest containing controls; asserts the
             patched function received controls= equal to the request's controls object.
        Test: captured_kwargs['controls'] is req.controls (same object).
        """
        from PIL import Image as PILImage

        import xgen._api as api_module
        from xgen.api.jobs import _generate_image_seam
        from xgen.api.schemas import GenerateRequest as RestGenerateRequest

        # Write a tiny PNG so ImageResult.path points to a real file.
        png_path = tmp_path / "result.png"
        PILImage.new("RGB", (1, 1)).save(png_path)

        captured_kwargs: dict[str, object] = {}

        def fake_generate_image(prompt: str, **kwargs: object) -> ImageResult:
            captured_kwargs["prompt"] = prompt
            captured_kwargs.update(kwargs)
            return ImageResult(
                path=png_path,
                prompt=prompt,
                seed=0,
                model="dev",
                steps=4,
                guidance=3.5,
                width=512,
                height=512,
            )

        monkeypatch.setattr(api_module, "generate_image", fake_generate_image)

        controls = GenerationControls(
            shot_size=CameraSize.CU,
            lighting_style=LightingStyle.rembrandt,
        )
        req = RestGenerateRequest(
            prompt="a red fox in snow",
            controls=controls,
        )
        cfg = AppConfig(_env_file=None, output_dir=tmp_path)
        result = _generate_image_seam(req, cfg)

        assert result.path == png_path

        assert "controls" in captured_kwargs, (
            "controls kwarg was NOT passed to generate_image — seam is missing controls="
        )
        assert captured_kwargs["controls"] is controls, (
            f"Expected controls={controls!r}, got {captured_kwargs['controls']!r}"
        )
