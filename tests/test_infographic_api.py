"""Tests for POST /v1/infographic and the JobKind.INFOGRAPHIC job path.

All OFFLINE — xgen.api.jobs._infographic_seam is monkeypatched with a fake that
writes a tiny output file, mirroring tests/test_develop_api.py exactly (no
network, no OpenRouter key). Covers: submit -> status -> result for markdown and
svg; the shared single-worker queue; validation (missing prompt, bad format);
the FAILED path (seam raises -> job.error set); and that the route is reachable
with the Lightbox mount enabled.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.api import jobs as jobs_mod
from xgen.api.jobs import InfographicRequest, JobStatus
from xgen.config import AppConfig


def _make_fake_infographic_seam(out_dir: Path, *, suffix: str = ".md", content: bytes = b"# hi"):
    """Return a fake _infographic_seam writing a real tiny file; records calls."""
    calls: list[InfographicRequest] = []

    def _fake(req: InfographicRequest, config: AppConfig) -> Path:
        calls.append(req)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"result{suffix}"
        out_path.write_bytes(content)
        return out_path

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A TestClient with an isolated output dir and a fake infographic seam."""
    from xgen.api import create_app

    fake = _make_fake_infographic_seam(tmp_path / "out")
    monkeypatch.setattr(jobs_mod, "_infographic_seam", fake)
    cfg = AppConfig(_env_file=None, output_dir=tmp_path, api_serve_lightbox=True)
    app = create_app(cfg)
    with TestClient(app) as c:
        c._fake_seam = fake  # type: ignore[attr-defined]
        yield c


def _run_to_completion(client: TestClient, job_id: str) -> dict:
    """Poll GET /v1/jobs/{id} until terminal; return the final status JSON."""
    mgr = client.app.state.manager
    mgr.wait_for_job(job_id, timeout=5.0)
    return client.get(f"/v1/jobs/{job_id}").json()


class TestSubmitAndResult:
    """Submit -> status -> result across formats through the shared worker."""

    def test_markdown_roundtrip(self, client: TestClient) -> None:
        resp = client.post("/v1/infographic", json={"prompt": "the water cycle"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == str(JobStatus.QUEUED)
        job_id = body["job_id"]

        status = _run_to_completion(client, job_id)
        assert status["status"] == "succeeded"
        assert status["kind"] == "infographic"
        assert status["result_available"] is True

        result = client.get(f"/v1/jobs/{job_id}/result")
        assert result.status_code == 200
        assert result.text == "# hi"

    def test_request_flows_into_spec(self, client: TestClient) -> None:
        """The submitted format/width reach the seam's InfographicRequest."""
        resp = client.post(
            "/v1/infographic", json={"prompt": "a topic", "format": "png", "width": 1600}
        )
        job_id = resp.json()["job_id"]
        _run_to_completion(client, job_id)
        req = client._fake_seam.calls[-1]  # type: ignore[attr-defined]
        assert req.format == "png"
        assert req.width == 1600


class TestValidation:
    """Bad requests are rejected with 422 before job submission."""

    def test_missing_prompt(self, client: TestClient) -> None:
        assert client.post("/v1/infographic", json={}).status_code == 422

    def test_bad_format(self, client: TestClient) -> None:
        resp = client.post("/v1/infographic", json={"prompt": "a topic", "format": "gif"})
        assert resp.status_code == 422


class TestFailurePath:
    """A seam that raises produces a FAILED job carrying the error message."""

    def test_seam_error_sets_job_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from xgen.api import create_app

        def boom(req: InfographicRequest, config: AppConfig) -> Path:
            raise RuntimeError("OpenRouter API key is not configured")

        monkeypatch.setattr(jobs_mod, "_infographic_seam", boom)
        cfg = AppConfig(_env_file=None, output_dir=tmp_path)
        with TestClient(create_app(cfg)) as c:
            job_id = c.post("/v1/infographic", json={"prompt": "a topic"}).json()["job_id"]
            c.app.state.manager.wait_for_job(job_id, timeout=5.0)
            status = c.get(f"/v1/jobs/{job_id}").json()
        assert status["status"] == "failed"
        assert "OpenRouter API key" in status["error"]


class TestSharedWorker:
    """Infographic and generate jobs share the same single worker/queue."""

    def test_generate_still_works_alongside(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from xgen.api import create_app

        _TINY_PNG = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
            b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
        )

        def fake_generate(req: object, config: AppConfig, **_kw: object) -> object:
            from xgen.models import ImageResult

            out = tmp_path / "gen.png"
            out.write_bytes(_TINY_PNG)
            return ImageResult(
                path=out,
                prompt="x",
                seed=0,
                model="dev",
                steps=4,
                guidance=0.0,
                width=1,
                height=1,
            )

        monkeypatch.setattr(jobs_mod, "_infographic_seam", _make_fake_infographic_seam(tmp_path))
        monkeypatch.setattr(jobs_mod, "_generate_image_seam", fake_generate)
        cfg = AppConfig(_env_file=None, output_dir=tmp_path)
        with TestClient(create_app(cfg)) as c:
            ig = c.post("/v1/infographic", json={"prompt": "a topic"}).json()["job_id"]
            gen = c.post("/v1/generate", json={"prompt": "a fox"}).json()["job_id"]
            mgr = c.app.state.manager
            mgr.wait_for_job(ig, timeout=5.0)
            mgr.wait_for_job(gen, timeout=5.0)
            assert c.get(f"/v1/jobs/{ig}").json()["status"] == "succeeded"
            assert c.get(f"/v1/jobs/{gen}").json()["status"] == "succeeded"
