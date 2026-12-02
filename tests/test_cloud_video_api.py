"""Tests for POST /v1/video/generate, GET /v1/video/models, and the CLOUD_VIDEO job kind.

Why: Verifies the cloud-video REST surface end-to-end — JSON submission, job
     submission through the SAME single-worker queue as every other job kind,
     status/result retrieval with a video media type, and the model catalogue
     endpoint — entirely OFFLINE (no httpx, no real key). Every lifecycle test
     monkeypatches xgen.api.jobs._cloud_video_seam with a fake that writes a
     tiny MP4 and returns its Path, mirroring the _video_extend_seam pattern in
     tests/test_video_extend_api.py.
Test: See individual test docstrings.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.api.jobs import JobKind, JobManager, JobStatus
from xgen.cloud_video.pipeline import CloudVideoSpec
from xgen.config import AppConfig

_TINY_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16  # enough for a FileResponse


def _make_fake_seam(out_dir: Path):
    """Return a fake _cloud_video_seam that writes a tiny MP4 and records specs."""
    calls: list[CloudVideoSpec] = []

    def _fake(spec: CloudVideoSpec, config: AppConfig) -> Path:
        calls.append(spec)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "cloud.mp4"
        out_path.write_bytes(_TINY_MP4)
        return out_path

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


def _make_app(tmp_path: Path, **overrides: object) -> TestClient:
    from xgen.api import create_app

    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "output",
        develop_scratch_dir=tmp_path / "scratch",
        organize_by_date=False,
        api_serve_lightbox=False,
        **overrides,  # type: ignore[arg-type]
    )
    return TestClient(create_app(cfg))


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with _make_app(tmp_path) as test_client:
        yield test_client


class TestModelsCatalogue:
    """GET /v1/video/models flattens each provider's CATALOGUE."""

    def test_lists_both_providers(self, client: TestClient) -> None:
        resp = client.get("/v1/video/models")
        assert resp.status_code == 200
        models = resp.json()
        by_name = {m["name"]: m for m in models}
        assert by_name["alibaba/wan-2.7/text-to-video"]["provider"] == "atlascloud"
        assert by_name["Wan-AI/wan2.7-t2v"]["provider"] == "together"
        assert all(m["kind"] == "t2v" for m in models)


class TestGenerateLifecycle:
    """POST /v1/video/generate JSON submission → status → result."""

    def test_submit_status_result(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The JSON t2v request must work end-to-end.
        What: POST a prompt+provider+model; poll status; download result.
        Test: 200 submit, succeeded, kind=='cloud_video', video/mp4 bytes.
        """
        fake = _make_fake_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._cloud_video_seam", fake)

        resp = client.post(
            "/v1/video/generate",
            json={
                "prompt": "a red fox trotting through fresh snow",
                "provider": "atlascloud",
                "model": "alibaba/wan-2.7/text-to-video",
                "duration_s": 4,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"]
        assert body["status"] == "queued"

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(body["job_id"], timeout=5.0)
        assert job is not None
        assert job.status == JobStatus.SUCCEEDED
        assert job.kind == JobKind.CLOUD_VIDEO

        status_resp = client.get(f"/v1/jobs/{body['job_id']}")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["status"] == "succeeded"
        assert status_body["kind"] == "cloud_video"
        assert status_body["result_available"] is True

        result_resp = client.get(f"/v1/jobs/{body['job_id']}/result")
        assert result_resp.status_code == 200
        assert result_resp.headers["content-type"].startswith("video/mp4")

        # The route built a spec carrying the request fields.
        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        built = fake.calls[0]  # type: ignore[attr-defined]
        assert built.prompt == "a red fox trotting through fresh snow"
        assert built.provider == "atlascloud"
        assert built.model == "alibaba/wan-2.7/text-to-video"
        assert built.duration_s == 4


class TestValidation:
    """Request validation (422s) and provider gating."""

    def test_short_prompt_is_422(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/video/generate",
            json={"prompt": "x", "provider": "atlascloud", "model": "m"},
        )
        assert resp.status_code == 422

    def test_unknown_provider_is_422(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/video/generate",
            json={"prompt": "a red fox running", "provider": "bogus", "model": "m"},
        )
        assert resp.status_code == 422

    def test_zero_duration_is_422(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/video/generate",
            json={
                "prompt": "a red fox running",
                "provider": "together",
                "model": "m",
                "duration_s": 0,
            },
        )
        assert resp.status_code == 422


class TestJobManagerSubmit:
    """JobManager.submit_cloud_video direct unit coverage."""

    def test_submit_returns_id_and_kind(self, tmp_path: Path) -> None:
        """submit_cloud_video stores a CLOUD_VIDEO job retrievable by id."""
        cfg = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
        mgr = JobManager(config=cfg)
        spec = CloudVideoSpec(
            prompt="a red fox", provider="atlascloud", model="alibaba/wan-2.7/text-to-video"
        )
        job_id = mgr.submit_cloud_video(spec)
        assert job_id
        job = mgr.get(job_id)
        assert job is not None
        assert job.kind == JobKind.CLOUD_VIDEO
        assert job.cloud_video_spec is spec
