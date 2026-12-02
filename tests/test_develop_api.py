"""Tests for POST /v1/develop and the generalised JobManager (FastAPI + jobs).

Why: Verifies the RAW-develop REST surface end-to-end — multipart upload,
     trusted server-local-path mode (gated by api_allow_local_paths),
     job submission through the SAME single-worker queue as /v1/generate,
     status/result retrieval with format-aware media types, and
     path-traversal-safe filename handling — entirely OFFLINE (no rawpy, no
     mflux, no network). All tests monkeypatch xgen.api.jobs._develop_seam
     with a fake that writes a tiny output file and returns a DevelopResult,
     mirroring the _generate_image_seam pattern in tests/test_rest_api.py.
What: Mirrors tests/test_rest_api.py's client fixture and synchronisation
     style (JobManager.wait_for_job(), never arbitrary sleeps).
Test: See individual test docstrings.

Coverage:
  1. Multipart upload -> job submit -> status -> result (PNG).
  2. Server-side source_path REJECTED (403) when api_allow_local_paths=False.
  3. Server-side source_path ACCEPTED when api_allow_local_paths=True.
  4. remove_mask REJECTED (403) when api_allow_local_paths=False.
  5. Missing both file and source_path -> 422.
  6. Invalid 'spec' JSON -> 422.
  7. Path-traversal-safe filename: a malicious filename never escapes the
     scratch dir and never appears verbatim in the saved path.
  8. The develop route is reachable even when the Lightbox mount is enabled
     (registered before the Mount("/") catch-all).
  9. Result media type reflects a non-PNG output_format (JPEG/TIFF).
 10. Develop jobs and generate jobs share the same single worker/queue.
 11. Upload-size cap (XGEN_API_MAX_UPLOAD_MB): oversized upload -> 413;
     within-cap upload succeeds; the bounded-read helper enforces the cap
     independent of a lying/absent Content-Length.
 12. The uploaded scratch file is deleted once its job reaches a terminal
     state (success and failure).
 13. spec.ai_enhance (and ai_enhance_instruction) flow through the JSON
     'spec' body into the built DevelopSpec, same as every other field.
 14. The five "lens upgrade" fields (defringe/clarity/tone/vibrance/acutance)
     flow through the JSON 'spec' body into the built DevelopSpec — a
     regression guard for the bug where DevelopSpecBody silently dropped
     these fields (model_validate() ignores unknown keys) even though the
     web UI's "Upgrade lens" feature POSTs them.
 15. ai_enhance_mode/upscale_resolution/softness/ai_enhance_amount flow
     through the JSON 'spec' body into the built DevelopSpec (both
     "faithful" and "creative"), guarding against the same silent-drop bug
     as item 14.
 16. GET /v1/jobs/{id}.progress reflects real progress_cb calls reported by
     the worker while a develop job is still running (not just at
     completion), and stays 0.0 for a deterministic-only develop job.
 17. text_guard/text_guard_strength (the text/detail-preservation guard
     knobs) flow through the JSON 'spec' body into the built DevelopSpec,
     guarding against the same silent-drop bug as items 14/15.
 18. aperture (synthetic depth-of-field) flows through the JSON 'spec' body
     into the built DevelopSpec, guarding against the same silent-drop bug
     as items 14/15/17; an out-of-[0,1] value is rejected with 422.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from xgen.api.diagnostics import NAME_TRUNCATION_MARKER, PART_NAME_LIMIT, SNIFF_LIMIT
from xgen.api.jobs import (
    DevelopProgress,
    DevelopProgressCallback,
    DevelopResult,
    DevelopSpec,
    JobManager,
    JobStatus,
)
from xgen.config import AppConfig

# A minimal valid 1x1 PNG so result_path.exists() checks and FileResponse work.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_fake_develop_seam(out_dir: Path, *, output_format: str = "png", suffix: str = ".png"):
    """Return a fake _develop_seam that writes a real tiny file and records calls.

    Why: Tests must exercise the worker without loading rawpy/mflux.
    What: Returns a function matching the _develop_seam signature that writes
         _TINY_PNG to out_dir/<uuid>.<suffix> (content is always the tiny PNG
         bytes regardless of suffix — only the media-type detection cares
         about the extension) and returns a DevelopResult. Appends every
         received DevelopSpec to `calls` so tests can inspect what the route
         built (e.g. which source path was used).
    Test: Used by monkeypatch.setattr in the lifecycle tests.
    """
    calls: list[DevelopSpec] = []

    def _fake(
        spec: DevelopSpec,
        config: AppConfig,
        progress_cb: DevelopProgressCallback | None = None,
        **_kwargs: object,
    ) -> DevelopResult:
        calls.append(spec)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"result{suffix}"
        out_path.write_bytes(_TINY_PNG)
        return DevelopResult(
            path=out_path,
            source=spec.source,
            ops_applied=[],
            output_format=output_format,  # type: ignore[arg-type]
            removal=None,
        )

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


def _make_app(tmp_path: Path, **config_overrides: object) -> TestClient:
    """Build a TestClient with an isolated tmp output/scratch dir.

    Why: Each test gets its own JobManager + worker thread + scratch dir so
         job/file state never leaks between tests.
    """
    from xgen.api import create_app

    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "output",
        develop_scratch_dir=tmp_path / "scratch",
        organize_by_date=False,
        api_serve_lightbox=False,
        **config_overrides,  # type: ignore[arg-type]
    )
    app = create_app(cfg)
    return TestClient(app)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Default client: api_serve_lightbox=False, api_allow_local_paths=False."""
    with _make_app(tmp_path) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# 1. Multipart upload lifecycle
# ---------------------------------------------------------------------------


class TestMultipartUploadLifecycle:
    """POST /v1/develop with a multipart file upload."""

    def test_upload_submit_status_result(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The primary input mode (file upload) must work end-to-end.
        What: POST a multipart file + spec; poll status; download result.
        Test: Assert 200 submit, succeeded status, kind=='develop', and PNG bytes.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"dehaze": 0.5})},
            files={"file": ("photo.CR2", b"not a real raw file", "application/octet-stream")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"]
        assert body["status"] == "queued"

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(body["job_id"], timeout=5.0)
        assert job is not None
        assert job.status == JobStatus.SUCCEEDED

        status_resp = client.get(f"/v1/jobs/{body['job_id']}")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["status"] == "succeeded"
        assert status_body["kind"] == "develop"
        assert status_body["result_available"] is True

        result_resp = client.get(f"/v1/jobs/{body['job_id']}/result")
        assert result_resp.status_code == 200
        assert result_resp.headers["content-type"] == "image/png"
        assert result_resp.content == _TINY_PNG

        # The uploaded file was written under the scratch dir with a validated
        # extension — never the literal client filename.
        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        saved_source = fake.calls[0].source  # type: ignore[attr-defined]
        assert saved_source.parent == tmp_path / "scratch"
        assert saved_source.suffix == ".cr2"
        assert saved_source.stem != "photo"

    def test_missing_file_and_source_path_returns_422(self, client: TestClient) -> None:
        """Why: The route must require exactly one source (file or source_path).
        What: POST with only a spec (no file, no source_path); assert 422.
        Test: Assert status_code == 422.
        """
        resp = client.post("/v1/develop", data={"spec": json.dumps({})})
        assert resp.status_code == 422

    def test_invalid_spec_json_returns_422(self, client: TestClient) -> None:
        """Why: A malformed 'spec' part must be rejected with a clear 422, not a 500.
        What: POST with spec="{not json"; assert 422.
        Test: Assert status_code == 422.
        """
        resp = client.post(
            "/v1/develop",
            data={"spec": "{not valid json"},
            files={"file": ("photo.png", b"data", "image/png")},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 13. ai_enhance forwarding
# ---------------------------------------------------------------------------


class TestAiEnhanceForwarding:
    """spec.ai_enhance flows from the JSON 'spec' body into the built DevelopSpec."""

    def test_ai_enhance_true_is_accepted_and_forwarded(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: POST /v1/develop must accept ai_enhance the same way it accepts
             every other DevelopSpec knob — no special-casing needed since the
             route builds DevelopSpec from DevelopSpecBody.model_dump().
        What: POSTs a spec with ai_enhance=True (and a custom
             ai_enhance_instruction); the (mocked) _develop_seam is never
             actually asked to run a generative pass — only the DevelopSpec
             it receives is inspected — so this stays fully offline.
        Test: Assert 200 submit, succeeded status, and the DevelopSpec
             forwarded to _develop_seam has ai_enhance=True and the given
             instruction.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={
                "spec": json.dumps(
                    {"ai_enhance": True, "ai_enhance_instruction": "boost the fine detail"}
                )
            },
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.ai_enhance is True
        assert forwarded_spec.ai_enhance_instruction == "boost the fine detail"

    def test_ai_enhance_tiff16_combination_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The DevelopSpec model_validator's tiff16/ai_enhance guard must
             surface as a clean 422 through the API, not a 500.
        What: POSTs a spec with ai_enhance=True and output_format="tiff16";
             asserts 422 and that no job was ever submitted.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "output_format": "tiff16"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 14. Lens-upgrade field forwarding (regression guard)
# ---------------------------------------------------------------------------


class TestLensFieldsForwarding:
    """The five lens-upgrade fields flow from the JSON 'spec' body into DevelopSpec.

    Why: DevelopSpecBody previously omitted defringe/clarity/tone/vibrance/
         acutance entirely. Pydantic's model_validate() silently drops JSON
         keys that aren't declared fields, so a client (the web UI's
         "Upgrade lens" feature) POSTing e.g. {"clarity": 0.5} would have that
         value vanish before post_develop() ever builds a DevelopSpec — no
         error, no warning, just a no-op. This class guards against that
         regression permanently.
    """

    def test_lens_fields_are_forwarded_to_built_develop_spec(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Every one of the five lens fields must survive the JSON ->
             DevelopSpecBody -> DevelopSpec round-trip, not just be accepted
             by the schema (a field can validate yet still not be forwarded
             if it's dropped by model_dump() or missing on DevelopSpec).
        What: POSTs a spec with all five lens fields set to distinct,
             non-default values; inspects the DevelopSpec the (mocked)
             _develop_seam actually received.
        Test: Assert 200/succeeded, and forwarded_spec.{defringe,clarity,
             tone,vibrance,acutance} all equal the posted values.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        lens_values = {
            "defringe": 0.1,
            "clarity": 0.5,
            "tone": 0.3,
            "vibrance": 0.2,
            "acutance": 0.4,
        }
        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps(lens_values)},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        for field, value in lens_values.items():
            assert getattr(forwarded_spec, field) == value, field

    def test_lens_field_out_of_range_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: DevelopSpecBody's lens fields must carry the SAME Field(ge=0.0,
             le=1.0) constraint as DevelopSpec — otherwise an out-of-range
             value would either be silently accepted here and rejected later
             (a worse error site) or accepted outright.
        What: POSTs clarity=1.5 (out of [0.0, 1.0]); asserts 422 and that no
             job was ever submitted.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"clarity": 1.5})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 14b. aperture forwarding (regression guard, same pattern as lens fields)
# ---------------------------------------------------------------------------


class TestApertureFieldForwarding:
    """DevelopSpecBody.aperture flows into the built DevelopSpec and is
    bounds-checked the same way as the five lens fields (see
    TestLensFieldsForwarding above).
    """

    def test_aperture_is_forwarded_to_built_develop_spec(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """aperture=0.4 flows through the JSON 'spec' body into DevelopSpec.aperture."""
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"aperture": 0.4})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.aperture == 0.4

    def test_aperture_out_of_range_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """aperture=1.5 (out of [0.0, 1.0]) is rejected with 422; no job submitted.

        Why: DevelopSpecBody.aperture must carry the same
             Field(ge=0.0, le=1.0) bound as DevelopSpec.aperture — otherwise
             an out-of-range value would either be silently accepted here
             and rejected later (a worse error site) or accepted outright.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"aperture": 1.5})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 15. ai_enhance_mode forwarding (regression guard)
# ---------------------------------------------------------------------------


class TestAiEnhanceModeForwarding:
    """ai_enhance_mode/upscale_resolution/softness/ai_enhance_amount flow
    from the JSON 'spec' body into DevelopSpec.

    Why: Guards against repeating the exact bug fixed for the five lens
         fields (TestLensFieldsForwarding) — a new DevelopSpec field that is
         forgotten on DevelopSpecBody is silently dropped by
         model_validate(), never reaching the built DevelopSpec.
    """

    def test_ai_enhance_mode_creative_is_forwarded(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: "creative" must survive the JSON -> DevelopSpecBody ->
             DevelopSpec round-trip, not just validate against the Literal.
        What: POSTs a spec with ai_enhance=True and
             ai_enhance_mode="creative"; inspects the DevelopSpec the
             (mocked) _develop_seam actually received.
        Test: Assert 200/succeeded and
             forwarded_spec.ai_enhance_mode == "creative".
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "ai_enhance_mode": "creative"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.ai_enhance_mode == "creative"

    def test_ai_enhance_mode_defaults_to_faithful(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: SeedVR2 ("faithful") adds real resolution while genuinely
             preserving fine detail — a client that never sends
             ai_enhance_mode should get THAT behaviour by default, not the
             hallucinating "creative" re-render.
        What: POSTs a spec with only ai_enhance=True (no ai_enhance_mode);
             asserts the built DevelopSpec defaults to "faithful".
        Test: forwarded_spec.ai_enhance_mode == "faithful".
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.ai_enhance_mode == "faithful"

    def test_ai_enhance_mode_invalid_value_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: ai_enhance_mode is a closed Literal — an unrecognised value
             must be rejected with a clean 422, not silently coerced or
             passed through as a string neither bridge understands.
        What: POSTs ai_enhance_mode="extreme" (not a valid member); asserts
             422 and that no job was ever submitted.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "ai_enhance_mode": "extreme"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]

    def test_upscale_resolution_and_softness_are_forwarded(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: upscale_resolution/softness are NEW DevelopSpec fields (the
             "faithful"/SeedVR2 knobs) — they must not repeat the exact
             silent-drop bug fixed for the five lens fields and
             ai_enhance_mode.
        What: POSTs a spec with ai_enhance=True, upscale_resolution="1.5x",
             and softness=0.4 (mode omitted -> "faithful"); inspects the
             DevelopSpec the (mocked) _develop_seam actually received.
        Test: Assert 200/succeeded, forwarded_spec.upscale_resolution ==
             "1.5x", and forwarded_spec.softness == 0.4.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={
                "spec": json.dumps(
                    {"ai_enhance": True, "upscale_resolution": "1.5x", "softness": 0.4}
                )
            },
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.upscale_resolution == "1.5x"
        assert forwarded_spec.softness == 0.4

    def test_upscale_resolution_and_softness_default(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A client that never sends upscale_resolution/softness must
             get DevelopSpec's own defaults ("2x" / 0.0), not something the
             schema silently invented. #119 moved the softness default from
             0.18 to 0.0 — it is mflux's INPUT pre-downsample, so 0.18 fed
             SeedVR2 a 2.26x bicubic round-trip of the photo.
        What: POSTs a spec with only ai_enhance=True; asserts the built
             DevelopSpec's upscale_resolution == "2x" and softness == 0.0.
        Test: forwarded_spec.upscale_resolution == "2x";
             forwarded_spec.softness == 0.0.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.upscale_resolution == "2x"
        assert forwarded_spec.softness == 0.0

    def test_text_guard_is_forwarded(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: text_guard/text_guard_strength are NEW DevelopSpec fields
             (the text/detail-preservation guard knobs) — they must not
             repeat the exact silent-drop bug fixed for the five lens
             fields and ai_enhance_mode.
        What: POSTs a spec with ai_enhance=True, text_guard=False, and
             text_guard_strength=0.3; inspects the DevelopSpec the (mocked)
             _develop_seam actually received.
        Test: Assert 200/succeeded, forwarded_spec.text_guard is False, and
             forwarded_spec.text_guard_strength == 0.3.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={
                "spec": json.dumps(
                    {"ai_enhance": True, "text_guard": False, "text_guard_strength": 0.3}
                )
            },
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.text_guard is False
        assert forwarded_spec.text_guard_strength == 0.3

    def test_text_guard_defaults_true_when_omitted(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A client that never sends text_guard must get DevelopSpec's
             own default (True, guard ON), not something the schema
             silently invented.
        What: POSTs a spec with only ai_enhance=True; asserts the built
             DevelopSpec's text_guard is True and text_guard_strength == 1.0.
        Test: forwarded_spec.text_guard is True;
             forwarded_spec.text_guard_strength == 1.0.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.text_guard is True
        assert forwarded_spec.text_guard_strength == 1.0

    def test_text_guard_strength_out_of_range_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: DevelopSpecBody's text_guard_strength must carry the SAME
             Field(ge=0.0, le=1.0) constraint as DevelopSpec.
        What: POSTs text_guard_strength=1.5 (out of [0.0, 1.0]); asserts 422
             and that no job was ever submitted.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "text_guard_strength": 1.5})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]

    def test_softness_out_of_range_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: DevelopSpecBody's softness must carry the SAME
             Field(ge=0.0, le=1.0) constraint as DevelopSpec.
        What: POSTs softness=1.5 (out of [0.0, 1.0]); asserts 422 and that
             no job was ever submitted.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "softness": 1.5})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]

    def test_ai_enhance_amount_is_forwarded(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: ai_enhance_amount (the "creative" img2img denoise strength)
             must survive the JSON -> DevelopSpecBody -> DevelopSpec
             round-trip.
        What: POSTs a spec with ai_enhance=True, ai_enhance_mode="creative",
             and ai_enhance_amount=0.6; inspects the DevelopSpec the (mocked)
             _develop_seam actually received.
        Test: Assert 200/succeeded and forwarded_spec.ai_enhance_amount == 0.6.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={
                "spec": json.dumps(
                    {
                        "ai_enhance": True,
                        "ai_enhance_mode": "creative",
                        "ai_enhance_amount": 0.6,
                    }
                )
            },
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.ai_enhance_amount == 0.6

    def test_ai_enhance_amount_defaults_to_none(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A client that never sends ai_enhance_amount must get the
             module default (applied in run_develop, not the schema) rather
             than an arbitrary schema-level default.
        What: POSTs a spec with only ai_enhance_mode="creative" (no
             ai_enhance_amount); asserts the built DevelopSpec's
             ai_enhance_amount is None.
        Test: forwarded_spec.ai_enhance_amount is None.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "ai_enhance_mode": "creative"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.ai_enhance_amount is None

    def test_ai_enhance_amount_out_of_range_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: DevelopSpecBody's ai_enhance_amount must carry the SAME
             Field(ge=0.1, le=0.97) constraint as DevelopSpec.
        What: POSTs ai_enhance_amount=0.99 (out of [0.1, 0.97]); asserts 422
             and that no job was ever submitted.
        Test: Assert status_code == 422; assert _develop_seam never called.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True, "ai_enhance_amount": 0.99})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 2-4. Trusted server-side path mode
# ---------------------------------------------------------------------------


class TestServerSidePathMode:
    """spec.source_path (and remove_mask) gated by api_allow_local_paths."""

    def test_source_path_rejected_when_disabled(self, tmp_path: Path) -> None:
        """Why: A public/default-configured server must never allow a client to
             name an arbitrary server-local file to read.
        What: api_allow_local_paths=False (default); POST with spec.source_path
             set and no file; assert 403.
        Test: Assert status_code == 403.
        """
        with _make_app(tmp_path) as client:
            src = tmp_path / "on_disk.png"
            src.write_bytes(_TINY_PNG)
            resp = client.post("/v1/develop", data={"spec": json.dumps({"source_path": str(src)})})
            assert resp.status_code == 403

    def test_source_path_accepted_when_enabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Trusted/internal deployments may opt in to skip re-uploading
             files already on the server's filesystem.
        What: api_allow_local_paths=True; POST with spec.source_path set;
             assert 200 and the DevelopSpec built uses that exact path.
        Test: Assert submit succeeds and the fake seam received source_path.
        """
        with _make_app(tmp_path, api_allow_local_paths=True) as client:
            fake = _make_fake_develop_seam(tmp_path / "results")
            monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

            src = tmp_path / "on_disk.png"
            src.write_bytes(_TINY_PNG)

            resp = client.post("/v1/develop", data={"spec": json.dumps({"source_path": str(src)})})
            assert resp.status_code == 200

            manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
            job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
            assert job is not None and job.status == JobStatus.SUCCEEDED
            assert fake.calls[0].source == src  # type: ignore[attr-defined]

    def test_source_path_must_be_absolute(self, tmp_path: Path) -> None:
        """Why: A relative path is ambiguous (relative to what CWD?) and must
             be rejected rather than silently resolved.
        What: api_allow_local_paths=True; POST with a relative source_path;
             assert 422.
        Test: Assert status_code == 422.
        """
        with _make_app(tmp_path, api_allow_local_paths=True) as client:
            resp = client.post(
                "/v1/develop", data={"spec": json.dumps({"source_path": "relative/photo.png"})}
            )
            assert resp.status_code == 422

    def test_remove_mask_rejected_when_disabled(self, tmp_path: Path) -> None:
        """Why: remove_mask is also a server-local file read and must be gated
             by the same trust boundary as source_path.
        What: api_allow_local_paths=False; upload a file but also set
             spec.remove_mask; assert 403.
        Test: Assert status_code == 403.
        """
        with _make_app(tmp_path) as client:
            resp = client.post(
                "/v1/develop",
                data={"spec": json.dumps({"remove_mask": str(tmp_path / "mask.png")})},
                files={"file": ("photo.png", _TINY_PNG, "image/png")},
            )
            assert resp.status_code == 403


# ---------------------------------------------------------------------------
# 7. Path traversal safety
# ---------------------------------------------------------------------------


class TestPathTraversalSafety:
    """A malicious client filename must never influence the on-disk path."""

    def test_traversal_filename_is_sanitised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: UploadFile.filename is client-controlled; using it directly as
             a path component would allow writing outside the scratch dir.
        What: Upload with filename "../../../../etc/passwd.png"; assert the
             saved source path stays under the configured scratch dir with a
             UUID-based name, and the literal ".." never appears in it.
        Test: Assert saved path is under scratch dir and contains no "..".
        """
        with _make_app(tmp_path) as client:
            fake = _make_fake_develop_seam(tmp_path / "results")
            monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

            resp = client.post(
                "/v1/develop",
                data={"spec": json.dumps({})},
                files={
                    "file": (
                        "../../../../etc/passwd.png",
                        _TINY_PNG,
                        "image/png",
                    )
                },
            )
            assert resp.status_code == 200

            manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
            job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
            assert job is not None and job.status == JobStatus.SUCCEEDED

            saved_source = fake.calls[0].source  # type: ignore[attr-defined]
            assert ".." not in saved_source.parts
            assert saved_source.parent == tmp_path / "scratch"
            assert saved_source.suffix == ".png"


# ---------------------------------------------------------------------------
# 8. Route registered before the Lightbox mount
# ---------------------------------------------------------------------------


class TestRouteRegistrationOrder:
    """/v1/develop must be reachable even when the Lightbox SPA is mounted at '/'."""

    def test_develop_route_reachable_with_lightbox_enabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Starlette matches routes in registration order; Mount("/") would
             swallow /v1/develop if it were registered after the mount.
        What: Build an app with api_serve_lightbox=True; POST /v1/develop;
             assert it is handled by the API (200), not the Lightbox catch-all.
        Test: Assert status_code == 200 (not 404 from the Lightbox SPA).
        """
        from xgen.api import create_app

        cfg = AppConfig(
            _env_file=None,
            output_dir=tmp_path / "output",
            develop_scratch_dir=tmp_path / "scratch",
            organize_by_date=False,
            api_serve_lightbox=True,
            api_lightbox_root=tmp_path / "output",
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            fake = _make_fake_develop_seam(tmp_path / "results")
            monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

            resp = client.post(
                "/v1/develop",
                data={"spec": json.dumps({})},
                files={"file": ("photo.png", _TINY_PNG, "image/png")},
            )
            assert resp.status_code == 200
            assert "job_id" in resp.json()


# ---------------------------------------------------------------------------
# 9. Non-PNG result media type
# ---------------------------------------------------------------------------


class TestResultMediaType:
    """GET /v1/jobs/{id}/result detects media type from the output file suffix."""

    def test_jpeg_output_format_media_type(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: develop jobs can produce JPEG/TIFF, not just PNG; the download
             route must report the correct content-type for each.
        What: Fake seam writes a ".jpg" file; assert content-type image/jpeg.
        Test: Assert response content-type == "image/jpeg".
        """
        fake = _make_fake_develop_seam(tmp_path / "results", output_format="jpeg", suffix=".jpg")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"output_format": "jpeg"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        job_id = resp.json()["job_id"]
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        manager.wait_for_job(job_id, timeout=5.0)

        result_resp = client.get(f"/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 200
        assert result_resp.headers["content-type"] == "image/jpeg"

    def test_tiff_output_format_media_type(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: tiff16 output must also be served with the correct media type.
        What: Fake seam writes a ".tiff" file; assert content-type image/tiff.
        Test: Assert response content-type == "image/tiff".
        """
        fake = _make_fake_develop_seam(tmp_path / "results", output_format="tiff16", suffix=".tiff")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"output_format": "tiff16"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        job_id = resp.json()["job_id"]
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        manager.wait_for_job(job_id, timeout=5.0)

        result_resp = client.get(f"/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 200
        assert result_resp.headers["content-type"] == "image/tiff"


# ---------------------------------------------------------------------------
# 10. Single-worker invariant across job kinds
# ---------------------------------------------------------------------------


class TestSharedSingleWorker:
    """Develop and generate jobs are serialised through the same worker/queue."""

    def test_develop_job_queues_behind_running_generate_job(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A develop job's generative-removal step must never run
             concurrently with an image-generation job in the same MLX process —
             proving both kinds share one worker.
        What: Submit a generate job that blocks in the seam; while it runs,
             submit a develop job; assert the develop job stays queued until
             the generate job's gate is released.
        Test: Assert develop job status == queued while generate job runs.
        """
        from xgen.models import ImageResult

        started = threading.Event()
        gate = threading.Event()

        def _blocking_generate_seam(
            req: object, config: AppConfig, **_kwargs: object
        ) -> ImageResult:
            started.set()
            gate.wait(timeout=5.0)
            return ImageResult(
                path=Path("/dev/null"),
                prompt="job A",
                seed=0,
                model="dev",
                steps=4,
                guidance=0.0,
                width=512,
                height=512,
            )

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _blocking_generate_seam)
        fake_develop = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake_develop)

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]

        gen_id = client.post("/v1/generate", json={"prompt": "job A blocks"}).json()["job_id"]
        assert started.wait(timeout=5.0), "worker never started the generate job"

        dev_resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        dev_id = dev_resp.json()["job_id"]

        dev_job = manager.get(dev_id)
        assert dev_job is not None
        assert dev_job.status == JobStatus.QUEUED

        gate.set()
        gen_done = manager.wait_for_job(gen_id, timeout=5.0)
        dev_done = manager.wait_for_job(dev_id, timeout=5.0)
        assert gen_done is not None and gen_done.status == JobStatus.SUCCEEDED
        assert dev_done is not None and dev_done.status == JobStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# 11. Upload-size cap (XGEN_API_MAX_UPLOAD_MB)
# ---------------------------------------------------------------------------


class TestUploadSizeCap:
    """POST /v1/develop enforces AppConfig.api_max_upload_mb."""

    def test_upload_exceeding_cap_returns_413(self, tmp_path: Path) -> None:
        """Why: An unbounded upload could exhaust memory/disk on a single request.
        What: Configures a 1 MiB cap; uploads a 2 MiB file; asserts 413 with a
             clean JSON body (not a traceback).
        Test: Assert status_code == 413; assert response is valid JSON.
        """
        with _make_app(tmp_path, api_max_upload_mb=1) as client:
            oversized = b"\x00" * (2 * 1024 * 1024)
            resp = client.post(
                "/v1/develop",
                data={"spec": json.dumps({})},
                files={"file": ("photo.png", oversized, "image/png")},
            )
            assert resp.status_code == 413
            body = resp.json()
            assert "detail" in body

    def test_upload_within_cap_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The cap must not reject ordinary, well-within-budget uploads.
        What: Configures a 1 MiB cap; uploads a tiny file; asserts the job
             submits and completes normally (mocked seam).
        Test: Assert status_code == 200 and the job succeeds.
        """
        with _make_app(tmp_path, api_max_upload_mb=1) as client:
            fake = _make_fake_develop_seam(tmp_path / "results")
            monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

            resp = client.post(
                "/v1/develop",
                data={"spec": json.dumps({})},
                files={"file": ("photo.png", _TINY_PNG, "image/png")},
            )
            assert resp.status_code == 200

            manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
            job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
            assert job is not None and job.status == JobStatus.SUCCEEDED

    def test_bounded_read_rejects_body_exceeding_cap_independent_of_header(self) -> None:
        """Why: A client can lie about (or omit) Content-Length; the real
             enforcement must happen during the read itself, not just from
             trusting the header.
        What: Calls xgen.api.app._read_upload_bounded directly against a fake
             UploadFile whose chunked body exceeds max_bytes; asserts
             HTTPException(413) is raised partway through the read, without
             relying on any Content-Length header at all.
        Test: pytest.raises with status_code == 413.
        """
        from xgen.api.app import _read_upload_bounded

        class _FakeUploadFile:
            """Minimal async-read stand-in for fastapi.UploadFile."""

            def __init__(self, chunks: list[bytes]) -> None:
                self._chunks = list(chunks)

            async def read(self, size: int = -1) -> bytes:
                if not self._chunks:
                    return b""
                return self._chunks.pop(0)

        fake_file = _FakeUploadFile([b"a" * 6, b"b" * 6])  # 12 bytes total

        async def _run() -> bytes:
            return await _read_upload_bounded(fake_file, max_bytes=10)  # type: ignore[arg-type]

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(_run())
        assert exc_info.value.status_code == 413


# ---------------------------------------------------------------------------
# 12. Upload scratch-file cleanup
# ---------------------------------------------------------------------------


class TestUploadCleanup:
    """The uploaded multipart scratch file is deleted once its job finishes."""

    def test_upload_dest_removed_after_successful_job(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Every successful upload must not accumulate forever in the
             scratch dir — only the job's own result (elsewhere) survives.
        What: Uploads a file, waits for the (mocked) job to succeed, then
             asserts the uploaded scratch path no longer exists on disk.
        Test: assert not saved_source.exists().
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        saved_source = fake.calls[0].source  # type: ignore[attr-defined]
        assert not saved_source.exists()

    def test_upload_dest_removed_after_failed_job(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Cleanup must not depend on the job succeeding — a failed
             develop job must not leak its uploaded input either.
        What: Monkeypatches _develop_seam to raise; waits for the job to
             fail; asserts the uploaded scratch path no longer exists.
        Test: assert not dest.exists() after the job fails.
        """
        calls: list[DevelopSpec] = []

        def _failing_seam(
            spec: DevelopSpec,
            config: AppConfig,
            progress_cb: DevelopProgressCallback | None = None,
            **_kwargs: object,
        ) -> DevelopResult:
            calls.append(spec)
            raise RuntimeError("boom")

        monkeypatch.setattr("xgen.api.jobs._develop_seam", _failing_seam)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.FAILED

        assert len(calls) == 1
        assert not calls[0].source.exists()


# ---------------------------------------------------------------------------
# 16. Real per-step develop-job progress (GET /v1/jobs/{id}.progress)
# ---------------------------------------------------------------------------


class TestDevelopJobProgress:
    """GET /v1/jobs/{id}.progress/.stage/.step reflects real progress_cb calls from the worker."""

    def test_progress_reflects_seam_progress_cb_calls_while_running(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The /improve progress ring needs real stage-aware progress
             instead of a fake time estimate that parks at 89% — GET
             /v1/jobs/{id} must reflect whatever the develop worker's
             progress_cb (wired through _develop_seam -> run_develop -> the
             generative bridges -> JobManager.report_progress) reports WHILE
             the job is still running, not just after it completes.
        What: A fake _develop_seam calls its progress_cb with a
             DevelopProgress(stage="enhance", fraction=0.4, step=2,
             total_steps=5), signals a "reported" event, then blocks on a
             "release" event before calling progress_cb with fraction=1.0 and
             returning a DevelopResult. The test waits for "reported", polls
             GET /v1/jobs/{id} and asserts progress/stage/stage_label/step/
             total_steps while status is still "running", then releases the
             gate and asserts the job succeeds with progress reflecting the
             final call.
        Test: status_body["progress"] == 0.4, status_body["stage"] ==
             "enhance", status_body["stage_label"] == "Enhancing",
             status_body["step"] == 2, status_body["total_steps"] == 5 while
             status == "running"; the job succeeds afterward with
             progress == 1.0.
        """
        reported = threading.Event()
        release = threading.Event()

        def _gated_seam(
            spec: DevelopSpec,
            config: AppConfig,
            progress_cb: DevelopProgressCallback | None = None,
            **_kwargs: object,
        ) -> DevelopResult:
            assert progress_cb is not None
            progress_cb(
                DevelopProgress(
                    stage="enhance", label="Enhancing", fraction=0.4, step=2, total_steps=5
                )
            )
            reported.set()
            release.wait(timeout=5.0)
            progress_cb(
                DevelopProgress(
                    stage="enhance", label="Enhancing", fraction=1.0, step=5, total_steps=5
                )
            )
            out_dir = tmp_path / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "result.png"
            out_path.write_bytes(_TINY_PNG)
            return DevelopResult(
                path=out_path,
                source=spec.source,
                ops_applied=["ai_enhance"],
                output_format="png",
                removal=None,
            )

        monkeypatch.setattr("xgen.api.jobs._develop_seam", _gated_seam)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        assert reported.wait(timeout=5.0), "worker never reported progress"

        status_body = client.get(f"/v1/jobs/{job_id}").json()
        assert status_body["status"] == "running"
        assert status_body["progress"] == pytest.approx(0.4)
        assert status_body["stage"] == "enhance"
        assert status_body["stage_label"] == "Enhancing"
        assert status_body["step"] == 2
        assert status_body["total_steps"] == 5

        release.set()

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        final_body = client.get(f"/v1/jobs/{job_id}").json()
        assert final_body["progress"] == pytest.approx(1.0)

    def test_progress_stays_zero_for_deterministic_only_job(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A develop job with no generative pass (no removal, no
             ai_enhance) must report progress==0.0 throughout — nothing ever
             calls report_progress for it.
        What: Uses the ordinary (non-gated) fake seam, which never touches
             progress_cb; asserts the succeeded job's status response has
             progress == 0.0 and stage/stage_label/step/total_steps at their
             inert defaults.
        Test: status_body["progress"] == 0.0; status_body["stage"] == "";
              status_body["stage_label"] == ""; status_body["step"] is None;
              status_body["total_steps"] is None.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"dehaze": 0.5})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        job_id = resp.json()["job_id"]

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        status_body = client.get(f"/v1/jobs/{job_id}").json()
        assert status_body["progress"] == 0.0
        assert status_body["stage"] == ""
        assert status_body["stage_label"] == ""
        assert status_body["step"] is None
        assert status_body["total_steps"] is None


class TestJobManagerReportProgress:
    """JobManager.report_progress() unit-level behaviour (no HTTP layer)."""

    def test_report_progress_updates_snapshot_under_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: report_progress is the sole writer of Job.progress/stage/
             stage_label/step/total_steps after job creation; get_snapshot()
             must observe its update immediately since both go through the
             same lock.
        What: Submits a develop job (seam monkeypatched to a trivial instant
             fake so the worker never touches rawpy/mflux), calls
             report_progress(job_id, DevelopProgress(stage="enhance",
             label="Enhancing", fraction=0.7, step=7, total_steps=10))
             directly, and asserts get_snapshot(job_id) reflects all five
             fields.
        Test: get_snapshot(...).progress == 0.7, .stage == "enhance",
              .stage_label == "Enhancing", .step == 7, .total_steps == 10.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        cfg = AppConfig(_env_file=None, output_dir=tmp_path / "output", organize_by_date=False)
        manager = JobManager(config=cfg, max_history=10)
        spec = DevelopSpec(source=tmp_path / "photo.png")
        job_id = manager.submit_develop(spec)

        manager.report_progress(
            job_id,
            DevelopProgress(
                stage="enhance", label="Enhancing", fraction=0.7, step=7, total_steps=10
            ),
        )
        snap = manager.get_snapshot(job_id)
        assert snap is not None
        assert snap.progress == pytest.approx(0.7)
        assert snap.stage == "enhance"
        assert snap.stage_label == "Enhancing"
        assert snap.step == 7
        assert snap.total_steps == 10

    def test_report_progress_clamps_out_of_range_fraction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A generative bridge's fraction math must never be able to push
             a job's reported progress outside [0.0, 1.0].
        What: Calls report_progress with fraction=1.5 then fraction=-0.5;
              asserts the snapshot clamps to 1.0 and 0.0 respectively.
        Test: get_snapshot(...).progress == 1.0 after fraction=1.5;
              == 0.0 after fraction=-0.5.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        cfg = AppConfig(_env_file=None, output_dir=tmp_path / "output", organize_by_date=False)
        manager = JobManager(config=cfg, max_history=10)
        spec = DevelopSpec(source=tmp_path / "photo.png")
        job_id = manager.submit_develop(spec)

        manager.report_progress(
            job_id,
            DevelopProgress(
                stage="enhance", label="Enhancing", fraction=1.5, step=1, total_steps=1
            ),
        )
        assert manager.get_snapshot(job_id).progress == pytest.approx(1.0)  # type: ignore[union-attr]

        manager.report_progress(
            job_id,
            DevelopProgress(
                stage="enhance", label="Enhancing", fraction=-0.5, step=1, total_steps=1
            ),
        )
        assert manager.get_snapshot(job_id).progress == pytest.approx(0.0)  # type: ignore[union-attr]

    def test_report_progress_on_unknown_job_is_a_noop(self, tmp_path: Path) -> None:
        """Why: A progress_cb closure may fire after its job was evicted from
             history; report_progress must never raise in that case.
        What: Calls report_progress with a job_id that was never submitted;
              asserts no exception is raised.
        Test: manager.report_progress("does-not-exist", ...) does not raise.
        """
        cfg = AppConfig(_env_file=None, output_dir=tmp_path / "output", organize_by_date=False)
        manager = JobManager(config=cfg, max_history=10)

        manager.report_progress(
            "does-not-exist",
            DevelopProgress(
                stage="enhance", label="Enhancing", fraction=0.5, step=1, total_steps=2
            ),
        )  # must not raise

        assert manager.get_snapshot("does-not-exist") is None


# ---------------------------------------------------------------------------
# 19. Two-phase interim result (Stage 2)
# ---------------------------------------------------------------------------


class TestDevelopJobInterimResult:
    """GET /v1/jobs/{id}.interim_available and .../result?interim=1 reflect
    a real interim result reported mid-run by _develop_seam.
    """

    def test_interim_available_while_running_and_result_interim_serves_it(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The whole point of the interim result is that a caller can
             fetch a fast preview WHILE the slow generative stage is still
             running — this must actually work end-to-end through the real
             HTTP routes, not just at the JobManager unit level.
        What: A gated fake _develop_seam calls its progress_cb with a
             DevelopProgress(stage="interim", interim_result_path=<real PNG>)
             , signals "reported", then blocks until "release" before
             finishing normally. While blocked (job still RUNNING): GET
             /v1/jobs/{id} shows interim_available=True; GET
             /v1/jobs/{id}/result?interim=1 -> 200 with the interim file's
             bytes; GET /v1/jobs/{id}/result (no interim) -> 409 (job not
             yet succeeded). After release, the job succeeds and GET
             /v1/jobs/{id} shows interim_available=False (even though
             interim_result_path is still set internally — the RUNNING gate
             is what flips), and GET .../result?interim=1 now 409s too
             (status is no longer RUNNING).
        Test: See inline asserts.
        """
        reported = threading.Event()
        release = threading.Event()
        interim_bytes = _TINY_PNG  # distinct content check not needed — same tiny PNG is fine
        interim_path = tmp_path / "interim.png"
        interim_path.write_bytes(interim_bytes)

        def _gated_seam(
            spec: DevelopSpec,
            config: AppConfig,
            progress_cb: DevelopProgressCallback | None = None,
            **_kwargs: object,
        ) -> DevelopResult:
            assert progress_cb is not None
            progress_cb(
                DevelopProgress(
                    stage="interim",
                    label="Interim preview ready",
                    fraction=0.0,
                    step=None,
                    total_steps=None,
                    interim_result_path=interim_path,
                )
            )
            reported.set()
            release.wait(timeout=5.0)
            out_dir = tmp_path / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "result.png"
            out_path.write_bytes(_TINY_PNG)
            return DevelopResult(
                path=out_path,
                source=spec.source,
                ops_applied=["ai_enhance:seedvr2"],
                output_format="png",
                removal=None,
            )

        monkeypatch.setattr("xgen.api.jobs._develop_seam", _gated_seam)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"ai_enhance": True})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        assert reported.wait(timeout=5.0), "worker never reported the interim result"

        status_body = client.get(f"/v1/jobs/{job_id}").json()
        assert status_body["status"] == "running"
        assert status_body["interim_available"] is True

        interim_resp = client.get(f"/v1/jobs/{job_id}/result?interim=1")
        assert interim_resp.status_code == 200
        assert interim_resp.content == interim_bytes

        not_ready_resp = client.get(f"/v1/jobs/{job_id}/result")
        assert not_ready_resp.status_code == 409

        release.set()

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        final_status_body = client.get(f"/v1/jobs/{job_id}").json()
        assert final_status_body["interim_available"] is False

        final_interim_resp = client.get(f"/v1/jobs/{job_id}/result?interim=1")
        assert final_interim_resp.status_code == 409

    def test_no_interim_for_deterministic_only_job(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A deterministic-only develop job never produces an interim —
             the API must reflect that faithfully, not just default-False by
             omission.
        What: Uses the ordinary (non-gated) fake seam, which never touches
             progress_cb; asserts interim_available stays False and
             ?interim=1 always 409s, both while running (best-effort — the
             fake seam here completes synchronously so "while running" is
             not independently observable) and after completion.
        Test: status_body["interim_available"] is False;
             GET .../result?interim=1 -> 409.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"dehaze": 0.5})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        job_id = resp.json()["job_id"]

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        status_body = client.get(f"/v1/jobs/{job_id}").json()
        assert status_body["interim_available"] is False

        interim_resp = client.get(f"/v1/jobs/{job_id}/result?interim=1")
        assert interim_resp.status_code == 409


class TestJobManagerReportProgressInterim:
    """JobManager.report_progress() unit-level handling of an interim signal."""

    def test_interim_result_path_set_and_added_to_cleanup_paths_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The interim scratch file must be deleted once the job reaches
             a terminal state, exactly like any other job-input intermediate
             — that only happens if it lands in job.cleanup_paths.
        What: Calls report_progress twice with the SAME interim_result_path
             (mirroring a real run reporting other progress after the
             interim); asserts get_snapshot().interim_result_path matches
             and the path appears in job.cleanup_paths exactly once (not
             duplicated). The seam is monkeypatched to a trivial instant fake
             (mirrors TestJobManagerReportProgress above) so the worker never
             touches the real pipeline while this test manually drives
             report_progress.
        Test: See inline asserts.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        cfg = AppConfig(_env_file=None, output_dir=tmp_path / "output", organize_by_date=False)
        manager = JobManager(config=cfg, max_history=10)
        spec = DevelopSpec(source=tmp_path / "source.png")
        job_id = manager.submit_develop(spec)

        interim_path = tmp_path / "interim.png"
        interim_path.write_bytes(_TINY_PNG)

        manager.report_progress(
            job_id,
            DevelopProgress(
                stage="interim",
                label="Interim preview ready",
                fraction=0.0,
                step=None,
                total_steps=None,
                interim_result_path=interim_path,
            ),
        )
        manager.report_progress(
            job_id,
            DevelopProgress(
                stage="interim",
                label="Interim preview ready",
                fraction=0.0,
                step=None,
                total_steps=None,
                interim_result_path=interim_path,
            ),
        )

        snap = manager.get_snapshot(job_id)
        assert snap is not None
        assert snap.interim_result_path == interim_path

        job = manager.get(job_id)
        assert job is not None
        assert job.cleanup_paths.count(interim_path) == 1


class TestQualityFieldForwarding:
    """DevelopSpecBody.quality flows into the built DevelopSpec.

    Mirrors TestApertureFieldForwarding — a regression guard for the same
    silent-drop bug (DevelopSpecBody must be kept in sync with DevelopSpec
    field-for-field, since model_validate() ignores unknown keys).
    """

    def test_quality_is_forwarded_to_built_develop_spec(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """quality="fast" flows through the JSON 'spec' body into DevelopSpec.quality."""
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"quality": "fast"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.quality == "fast"

    def test_quality_omitted_defaults_to_none(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An omitted quality field leaves DevelopSpec.quality as None (falls
        back to the persisted settings default at run_develop time).
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        manager.wait_for_job(resp.json()["job_id"], timeout=5.0)

        forwarded_spec = fake.calls[0]  # type: ignore[attr-defined]
        assert forwarded_spec.quality is None

    def test_quality_invalid_value_rejected_with_422(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """quality="ultra" (not a QualityLevel) is rejected with 422; no job submitted."""
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"quality": "ultra"})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert fake.calls == []  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 19. Request-body diagnostics on a missing required body field (issue #113)
# ---------------------------------------------------------------------------


class TestRequestDiagnostics:
    """A 422 "spec Field required" now says WHY the field was missing.

    Why: Issue #113 — the Improve page intermittently got
         {"loc":["body","spec"],"msg":"Field required","input":null} from
         POST /v1/develop although its only caller always appends `spec`. That
         payload is byte-identical for a multipart body missing the part, a
         JSON body, an empty body, and a body-less POST, so it could not be
         diagnosed and the failure was never reproduced. These tests pin the
         diagnostic that separates those cases (xgen/api/diagnostics.py).
    What: Posts each of those request shapes and asserts the added
         `request_diagnostic` distinguishes them, that the legacy `detail`
         payload is unchanged, and that a normal (non-body) 422 stays terse.
    Test: The individual test docstrings below.
    """

    _BOUNDARY = "----WebKitFormBoundaryXgen113"
    _MULTIPART_CT = f"multipart/form-data; boundary={_BOUNDARY}"

    @classmethod
    def _multipart(cls, *parts: bytes) -> bytes:
        """Assemble a raw multipart body from pre-built part blocks.

        Needed because the hostile bodies below are deliberately malformed in
        ways no HTTP client library will encode for you (a raw quote inside a
        filename, a `;name=` inside a filename).
        """
        delimiter = b"--" + cls._BOUNDARY.encode()
        out = b""
        for part in parts:
            out += delimiter + b"\r\n" + part + b"\r\n"
        return out + delimiter + b"--\r\n"

    def test_detail_payload_is_unchanged(self, client: TestClient) -> None:
        """The legacy `detail` shape every client/test reads is untouched.

        Why: The diagnostic is additive; enriching the 422 must not alter the
             FastAPI-standard payload any existing caller parses.
        What: POST a file with no `spec` part; assert `detail` still carries the
             exact missing-field error FastAPI has always produced.
        Test: Assert status 422 and detail[0] equals FastAPI's missing error.
        """
        resp = client.post("/v1/develop", files={"file": ("p.png", _TINY_PNG, "image/png")})
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["type"] == "missing"
        assert detail[0]["loc"] == ["body", "spec"]
        assert detail[0]["msg"] == "Field required"

    def test_multipart_without_spec_reports_the_parts_that_did_arrive(
        self, client: TestClient
    ) -> None:
        """A body that arrived but lacked `spec` is identified as exactly that.

        Why: This is the "client really did omit the part" case — the one a
             client-side FormData bug would produce. It must be distinguishable
             from a body that never arrived at all.
        What: POST multipart carrying only `file`; assert the diagnostic shows a
             read stream, a non-zero byte count, and lists `file` but not `spec`.
        Test: body_stream_read, body_bytes_received > 0, form_part_names ==
             ["file"] -- and the file's NAME never appears (the part-name scan
             must not match `filename="..."`).
        """
        resp = client.post("/v1/develop", files={"file": ("p.png", _TINY_PNG, "image/png")})
        diag = resp.json()["request_diagnostic"]
        assert diag["content_type"].startswith("multipart/form-data")
        assert diag["body_stream_read"] is True
        assert diag["body_bytes_received"] > 0
        assert diag["form_part_names"] == ["file"]
        assert "p.png" not in resp.text
        assert diag["path"] == "/v1/develop"
        assert diag["method"] == "POST"

    def test_empty_multipart_body_is_rejected_as_a_bad_request(self, client: TestClient) -> None:
        """A multipart content-type with an EMPTY body is a 400 naming the empty body.

        Why: This is the shape the #113 recurrence actually took — WKWebView
             emitted a correct `----WebKitFormBoundary…` content-type and then
             sent `Content-Length: 0` with no body. It used to reach form
             parsing and fail with a 422 blaming a MISSING `spec` FIELD, which
             pointed every investigation at the client's form-building when the
             client had built the form correctly and no body was transmitted.
             A body-less multipart request is malformed by definition (the
             smallest legal body is still its own closing delimiter), so the
             accurate answer is a 400 that says so.
        What: POST a zero-length body under a well-formed multipart
             content-type; assert 400, a detail that names the empty body rather
             than any field, and that the diagnostic still travels with it.
        Test: status 400; "Content-Length: 0" in the detail and no "Field
             required"; request_diagnostic reports the declared zero length and
             the content-type that was sent.
        """
        resp = client.post("/v1/develop", content=b"", headers={"Content-Type": self._MULTIPART_CT})
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert "Empty request body" in detail
        assert "Content-Length: 0" in detail
        assert "Field required" not in resp.text
        diag = resp.json()["request_diagnostic"]
        assert diag["content_type"] == self._MULTIPART_CT
        assert diag["content_length"] == "0"
        assert diag["body_bytes_received"] == 0
        assert diag["path"] == "/v1/develop"

    def test_odd_cased_empty_multipart_still_gets_its_415(self, client: TestClient) -> None:
        """CONTROL — the casing rejection keeps winning over the empty-body one.

        Why: Both guards refuse the same request for different true reasons, and
             the 413 -> 415 -> 400 order is the contract. An odd-cased request
             cannot be parsed as a form NO MATTER what its body holds, so casing
             is the fact the caller must fix first; letting the newer empty-body
             check pre-empt it would send a client off to rebuild a body that
             was never the problem. Passes at HEAD too — this pins the ordering
             against future reshuffling, it does not assert new behaviour.
        What: POST a zero-length body under an UPPERCASE multipart media type.
        Test: status 415 (not 400) with "case" in the detail.
        """
        resp = client.post(
            "/v1/develop",
            content=b"",
            headers={"Content-Type": f"MULTIPART/FORM-DATA; boundary={self._BOUNDARY}"},
        )
        assert resp.status_code == 415
        assert "case" in resp.json()["detail"].lower()

    def test_non_empty_multipart_without_spec_keeps_its_422(self, client: TestClient) -> None:
        """CONTROL — a genuinely missing `spec` is still a 422, not the new 400.

        Why: The empty-body 400 must be narrow. A body that DID arrive and
             really is missing the part is a different failure with a different
             fix, and it is the case FastAPI's "Field required" describes
             correctly. Passes at HEAD; it guards the new rejection's blast
             radius.
        What: POST a real multipart body carrying only `file`.
        Test: status 422 with the unchanged missing-`spec` detail.
        """
        resp = client.post("/v1/develop", files={"file": ("p.png", _TINY_PNG, "image/png")})
        assert resp.status_code == 422
        assert resp.json()["detail"][0]["loc"] == ["body", "spec"]
        assert resp.json()["request_diagnostic"]["body_bytes_received"] > 0

    def test_json_body_reports_json_content_type(self, client: TestClient) -> None:
        """A JSON caller is identified by its content-type, not guessed at.

        Why: "A stale build posting JSON" was a leading hypothesis for #113 that
             the old 422 could neither confirm nor rule out.
        What: POST an application/json body; assert the diagnostic names it AND
             flags that the body stream was never read -- Starlette's
             Request.form() short-circuits to an empty FormData for a non-form
             content-type, so a real, non-empty JSON body still counts zero
             received bytes. Reporting only the byte count would misread this as
             "the client sent nothing"; body_stream_read is what disambiguates.
        Test: content_type is application/json, body_stream_read is False, and
             a non-zero content_length was nonetheless declared.
        """
        resp = client.post("/v1/develop", json={"spec": {"dehaze": 0.5}})
        assert resp.status_code == 422
        diag = resp.json()["request_diagnostic"]
        assert diag["content_type"] == "application/json"
        assert diag["body_stream_read"] is False
        assert int(diag["content_length"]) > 0

    def test_body_less_post_reports_no_content_type(self, client: TestClient) -> None:
        """A POST with no body and no content-type is identified as such.

        Why: The third shape that produced the identical legacy 422.
        What: POST nothing at all; assert the diagnostic shows no content-type
             and zero received bytes.
        Test: content_type is None and body_bytes_received == 0.
        """
        resp = client.post("/v1/develop")
        assert resp.status_code == 422
        diag = resp.json()["request_diagnostic"]
        assert diag["content_type"] is None
        assert diag["body_bytes_received"] == 0

    def test_diagnostic_never_leaks_part_values(self, client: TestClient) -> None:
        """Only part NAMES are captured — never values, filenames, or text inside them.

        Why: The sniff buffer sees raw body bytes, so it must be proven it can
             never carry a user's prompt, instruction, filename, or image data
             into a log or an HTTP response. The first version of this test used
             only a BENIGN filename, which is exactly why it gave false
             assurance: the scan it guarded free-searched the whole 8 KiB for
             `name="..."`, so EVERY hostile shape below was harvested as a
             "part name" and copied into both the 422 body and a WARNING log
             (issue #113). A leak test that only tries the benign case proves
             nothing.
        What: Posts the benign body plus five hostile ones whose secrets sit
             precisely where a free scan finds them — inside a filename, after a
             `;` inside a filename, inside a plain part VALUE, inside a UTF-8
             filename, and (the same hostile filename) delivered one byte per
             ASGI chunk so no chunk-boundary assumption can hide the leak.
        Test: form_part_names is exactly the genuine part names in every case,
             and no secret appears anywhere in resp.text.
        """
        benign_secret = "SUPER-SECRET-INSTRUCTION-VALUE"
        benign_filename = "my-private-holiday-photo.png"
        resp = client.post(
            "/v1/develop",
            data={"note": benign_secret},
            files={"file": (benign_filename, _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert resp.json()["request_diagnostic"]["form_part_names"] == ["note", "file"]
        assert benign_secret not in resp.text
        assert benign_filename not in resp.text

        hostile: list[tuple[str, bytes, str, list[str]]] = [
            (
                'filename containing name="..."',
                self._multipart(
                    b'Content-Disposition: form-data; name="file"; '
                    b'filename="beach name="LEAKED-FILENAME-2019".png"\r\n'
                    b"Content-Type: image/png\r\n\r\nPNG"
                ),
                "LEAKED-FILENAME-2019",
                ["file"],
            ),
            (
                'filename containing ;name="..."',
                self._multipart(
                    b'Content-Disposition: form-data; name="file"; '
                    b'filename="a;name="MY-DIVORCE-PAPERS".pdf"\r\n\r\nX'
                ),
                "MY-DIVORCE-PAPERS",
                ["file"],
            ),
            (
                'part VALUE containing name="..."',
                self._multipart(
                    b'Content-Disposition: form-data; name="note"\r\n\r\n'
                    b'please remove the mailbox that says name="JOHN SMITH, 42 ELM ST"'
                ),
                "JOHN SMITH, 42 ELM ST",
                ["note"],
            ),
            (
                "UTF-8 filename with an embedded name=",
                self._multipart(
                    'Content-Disposition: form-data; name="file"; '
                    'filename="休暇 name="住所-東京都渋谷区".png"\r\n\r\nX'.encode()
                ),
                "住所-東京都渋谷区",
                ["file"],
            ),
            (
                "part VALUE forging a whole Content-Disposition line",
                self._multipart(
                    b'Content-Disposition: form-data; name="prompt"\r\n\r\n'
                    b'Content-Disposition: form-data; name="PATIENT-MRN-88213"'
                ),
                "PATIENT-MRN-88213",
                ["prompt"],
            ),
        ]
        for label, body, secret, expected_names in hostile:
            resp = client.post(
                "/v1/develop", content=body, headers={"Content-Type": self._MULTIPART_CT}
            )
            assert resp.status_code == 422, label
            diag = resp.json()["request_diagnostic"]
            assert diag["form_part_names"] == expected_names, f"{label}: {diag}"
            assert secret not in resp.text, label

        # Same hostile filename, delivered one byte per ASGI `http.request`
        # chunk: the scan must not depend on where the chunk boundaries fell.
        chunked_body = self._multipart(
            b'Content-Disposition: form-data; name="file"; '
            b'filename="x name="CHUNK-SPLIT-LEAK".png"\r\n\r\nX'
        )
        resp = client.post(
            "/v1/develop",
            content=(chunked_body[i : i + 1] for i in range(len(chunked_body))),
            headers={"Content-Type": self._MULTIPART_CT},
        )
        assert resp.status_code == 422
        assert resp.json()["request_diagnostic"]["form_part_names"] == ["file"]
        assert "CHUNK-SPLIT-LEAK" not in resp.text

    def test_part_name_is_read_regardless_of_disposition_parameter_order(
        self, client: TestClient
    ) -> None:
        """`filename="x"; name="spec"` still reports `spec`, not `x`.

        Why: Anchoring the scan to the FIRST `name=` on a Content-Disposition
             line is only safe if it is a real left-to-right parameter parse;
             a naive "first match wins" would report the filename whenever a
             client emits the parameters in the other order (RFC 7578 fixes no
             order, and non-browser clients do vary).
        What: POST a part whose Content-Disposition puts `filename` first.
        Test: form_part_names == ["file"] and the filename never appears.
        """
        body = self._multipart(
            b'Content-Disposition: form-data; filename="private-holiday.png"; name="file"\r\n\r\nX'
        )
        resp = client.post(
            "/v1/develop", content=body, headers={"Content-Type": self._MULTIPART_CT}
        )
        assert resp.status_code == 422
        assert resp.json()["request_diagnostic"]["form_part_names"] == ["file"]
        assert "private-holiday" not in resp.text

    def test_over_long_part_name_is_clipped_and_marked_not_dropped(
        self, client: TestClient
    ) -> None:
        """An over-long part name is reported clipped, never silently omitted.

        Why: The earlier scan bounded names to 64 characters and dropped
             anything longer, so a 70-character part name produced
             `form_part_names: []` — which under this module's own
             documentation reads as "the client omitted the part", the precise
             misdiagnosis it exists to prevent (issue #113).
        What: POST a part whose name is far longer than PART_NAME_LIMIT.
        Test: the list is non-empty, the entry starts with the real name and
             carries the truncation marker.
        """
        long_name = "s" * (PART_NAME_LIMIT + 72)
        body = self._multipart(
            b'Content-Disposition: form-data; name="' + long_name.encode() + b'"\r\n\r\nX'
        )
        resp = client.post(
            "/v1/develop", content=body, headers={"Content-Type": self._MULTIPART_CT}
        )
        assert resp.status_code == 422
        names = resp.json()["request_diagnostic"]["form_part_names"]
        assert names == ["s" * PART_NAME_LIMIT + NAME_TRUNCATION_MARKER]

    def test_part_name_list_is_flagged_when_the_body_outruns_the_sniff_window(
        self, client: TestClient
    ) -> None:
        """A part list cut short by SNIFF_LIMIT says so.

        Why: Only the first SNIFF_LIMIT bytes are scanned, so a large upload
             reports the parts that fit and nothing about the rest. Without a
             flag, that short list is indistinguishable from a complete one and
             an investigator concludes the client omitted a part it in fact
             sent later in the body.
        What: POST a body larger than SNIFF_LIMIT with a second part beyond the
             window, and a small body for contrast.
        Test: form_part_names_truncated is True for the large body and False
             for the small one.
        """
        big = self._multipart(
            b'Content-Disposition: form-data; name="file"; filename="p.png"\r\n\r\n'
            + b"A" * (SNIFF_LIMIT * 2),
            b'Content-Disposition: form-data; name="beyond-the-window"\r\n\r\nx',
        )
        resp = client.post("/v1/develop", content=big, headers={"Content-Type": self._MULTIPART_CT})
        assert resp.status_code == 422
        diag = resp.json()["request_diagnostic"]
        assert diag["form_part_names"] == ["file"]
        assert diag["form_part_names_truncated"] is True

        resp = client.post("/v1/develop", files={"file": ("p.png", _TINY_PNG, "image/png")})
        assert resp.json()["request_diagnostic"]["form_part_names_truncated"] is False

    def test_diagnostic_reports_no_client_disconnected_field(self, client: TestClient) -> None:
        """The diagnostic carries no client-disconnect flag.

        Why: The flag it used to carry was structurally always False. A request
             whose peer disconnects mid-body is aborted before validation runs,
             so it yields no 422 and no diagnostic at all — the flag could never
             be observed True, while a permanent `false` reads as positive
             evidence the client stayed connected (issue #113).
        What: Assert the key is absent rather than present-and-always-false.
        Test: "client_disconnected" not in the diagnostic.
        """
        resp = client.post("/v1/develop", files={"file": ("p.png", _TINY_PNG, "image/png")})
        assert "client_disconnected" not in resp.json()["request_diagnostic"]

    def test_odd_cased_multipart_content_type_is_refused_naming_the_casing(
        self, client: TestClient
    ) -> None:
        """A multipart content-type Starlette will not treat as a form is refused outright.

        Why: Starlette compares the parsed media type against the literal
             lowercase `multipart/form-data`, and python-multipart's
             parse_options_header lowercases the media type ONLY when the header
             has no parameters — so a real multipart request (which always
             carries `boundary=`) with different casing is not treated as a form
             at all: the body is never read and every part is lost, producing
             byte-for-byte issue #113's symptom. This used to reach the 422
             handler, where the odd casing was merely VISIBLE in the diagnostic's
             `content_type` and had to be spotted by a reader. It is now refused
             up front instead, which is strictly better: the response names the
             cause rather than requiring it to be inferred, and the same guard
             closes the upload-cap bypass this casing allowed (the cap was gated
             on a case-sensitive comparison). No working client regresses —
             an odd-cased multipart request could never have succeeded.
        What: POST a well-formed multipart body under an uppercased
             content-type.
        Test: 415 (not the old 422), with the detail naming media-type casing
             and echoing the casing the client actually sent.
        """
        body = self._multipart(
            b'Content-Disposition: form-data; name="file"; filename="p.png"\r\n\r\nX'
        )
        resp = client.post(
            "/v1/develop",
            content=body,
            headers={"Content-Type": f"MULTIPART/FORM-DATA; boundary={self._BOUNDARY}"},
        )
        assert resp.status_code == 415
        detail = resp.json()["detail"]
        assert "case" in detail.lower()
        assert "MULTIPART/FORM-DATA" in detail
        # The remedy is spelled out, and the boundary is explicitly protected.
        assert "multipart/form-data" in detail
        assert "boundary" in detail

    def test_non_body_validation_error_stays_terse(self, client: TestClient) -> None:
        """A validation error that is not a missing BODY field gets no diagnostic.

        Why: The diagnostic exists for the one ambiguity it resolves; adding it
             to every 422 would bloat ordinary query/path-param errors.
        What: Trigger a non-missing body error (a `spec` that is present but
             semantically invalid) and assert no diagnostic is attached.
        Test: "request_diagnostic" not in the response payload.
        """
        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"quality": "ultra"})},
            files={"file": ("p.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 422
        assert "request_diagnostic" not in resp.json()

    def test_successful_upload_is_unaffected_by_the_middleware(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The body-counting middleware does not disturb a normal upload.

        Why: BodyDiagnosticsMiddleware wraps ASGI `receive` on every POST; if it
             mishandled a chunk it would corrupt real multi-megabyte uploads.
        What: Run the ordinary happy-path upload and assert it still submits.
        Test: Assert 200 and a job_id in the response.
        """
        fake = _make_fake_develop_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake)

        resp = client.post(
            "/v1/develop",
            data={"spec": json.dumps({"dehaze": 0.4})},
            files={"file": ("photo.png", _TINY_PNG, "image/png")},
        )
        assert resp.status_code == 200
        assert resp.json()["job_id"]
