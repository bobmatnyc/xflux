"""Tests for POST /v1/video/extend and the VIDEO_EXTEND JobManager kind.

Why: Verifies the video-extend REST surface end-to-end — multipart upload,
     trusted server-local-path mode (gated by api_allow_local_paths), job
     submission through the SAME single-worker queue as every other job kind,
     status/result retrieval with a video media type, and upload-size capping —
     entirely OFFLINE (no ffmpeg, no OpenRouter, no Wan/mlx). Every test
     monkeypatches xgen.api.jobs._video_extend_seam with a fake that writes a
     tiny MP4 and returns its Path, mirroring the _develop_seam pattern in
     tests/test_develop_api.py.
Test: See individual test docstrings.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.api.jobs import JobKind, JobManager, JobStatus
from xgen.config import AppConfig
from xgen.video_extend.pipeline import VideoExtendSpec

_TINY_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16  # enough for a FileResponse


def _make_fake_seam(out_dir: Path):
    """Return a fake _video_extend_seam that writes a tiny MP4 and records specs."""
    calls: list[VideoExtendSpec] = []

    def _fake(spec: VideoExtendSpec, config: AppConfig) -> Path:
        calls.append(spec)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "extended.mp4"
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


class TestMultipartLifecycle:
    """POST /v1/video/extend with a multipart video upload."""

    def test_upload_submit_status_result(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The primary input mode (file upload) must work end-to-end.
        What: POST a multipart video + spec; poll status; download result.
        Test: 200 submit, succeeded, kind=='video_extend', video/mp4 bytes.
        """
        fake = _make_fake_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._video_extend_seam", fake)

        resp = client.post(
            "/v1/video/extend",
            data={"spec": json.dumps({"prompt": "keep panning left"})},
            files={"file": ("clip.mp4", _TINY_MP4, "video/mp4")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"]
        assert body["status"] == "queued"

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(body["job_id"], timeout=5.0)
        assert job is not None
        assert job.status == JobStatus.SUCCEEDED
        assert job.kind == JobKind.VIDEO_EXTEND

        status_resp = client.get(f"/v1/jobs/{body['job_id']}")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["status"] == "succeeded"
        assert status_body["kind"] == "video_extend"
        assert status_body["result_available"] is True

        result_resp = client.get(f"/v1/jobs/{body['job_id']}/result")
        assert result_resp.status_code == 200
        assert result_resp.headers["content-type"].startswith("video/mp4")

        # The route built a spec whose source is the uploaded (UUID-named) file,
        # NOT the client-supplied filename.
        assert len(fake.calls) == 1  # type: ignore[attr-defined]
        built = fake.calls[0]  # type: ignore[attr-defined]
        assert built.prompt == "keep panning left"
        assert "clip.mp4" not in str(built.source)
        assert str(built.source).endswith(".mp4")

    def test_cloud_backend_flows_into_spec(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A backend='cloud' request builds a VideoExtendSpec carrying the cloud fields.

        Why: The cloud backend must be selectable via the existing multipart route
             with no new endpoint and full backward compatibility.
        What: POST a multipart video + spec{backend:cloud, duration_s}; assert the
             seam received a spec with backend=='cloud' and the cloud knobs.
        Test: 200 submit, succeeded, spec.backend=='cloud', spec.duration_s==10.
        """
        fake = _make_fake_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._video_extend_seam", fake)

        resp = client.post(
            "/v1/video/extend",
            data={
                "spec": json.dumps(
                    {"prompt": "keep drifting", "backend": "cloud", "duration_s": 10}
                )
            },
            files={"file": ("clip.mp4", _TINY_MP4, "video/mp4")},
        )
        assert resp.status_code == 200
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

        built = fake.calls[0]  # type: ignore[attr-defined]
        assert built.backend == "cloud"
        assert built.provider == "atlascloud"
        assert built.cloud_model == "alibaba/wan-2.7/image-to-video"
        assert built.duration_s == 10

    def test_default_backend_is_local(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A request without a backend field defaults to local (backward compatible)."""
        fake = _make_fake_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._video_extend_seam", fake)

        resp = client.post(
            "/v1/video/extend",
            data={"spec": json.dumps({"prompt": "x"})},
            files={"file": ("clip.mp4", _TINY_MP4, "video/mp4")},
        )
        assert resp.status_code == 200
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert fake.calls[0].backend == "local"  # type: ignore[attr-defined]

    def test_uploaded_scratch_file_cleaned_up(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The uploaded source is deleted once the job reaches a terminal state."""
        fake = _make_fake_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._video_extend_seam", fake)

        resp = client.post(
            "/v1/video/extend",
            data={"spec": json.dumps({"prompt": "x"})},
            files={"file": ("clip.mp4", _TINY_MP4, "video/mp4")},
        )
        body = resp.json()
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        manager.wait_for_job(body["job_id"], timeout=5.0)
        built = fake.calls[0]  # type: ignore[attr-defined]
        assert not Path(built.source).exists()


class TestInputModes:
    """source_path gating and missing-input handling."""

    def test_source_path_rejected_when_local_paths_disabled(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A bare source_path is 403 when api_allow_local_paths is False."""
        video = tmp_path / "server.mp4"
        video.write_bytes(_TINY_MP4)
        resp = client.post(
            "/v1/video/extend",
            data={"spec": json.dumps({"source_path": str(video), "prompt": "x"})},
        )
        assert resp.status_code == 403

    def test_source_path_accepted_when_enabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bare source_path is accepted when api_allow_local_paths is True."""
        fake = _make_fake_seam(tmp_path / "results")
        monkeypatch.setattr("xgen.api.jobs._video_extend_seam", fake)
        video = tmp_path / "server.mp4"
        video.write_bytes(_TINY_MP4)
        with _make_app(tmp_path, api_allow_local_paths=True) as client:
            resp = client.post(
                "/v1/video/extend",
                data={"spec": json.dumps({"source_path": str(video), "prompt": "x"})},
            )
            assert resp.status_code == 200
            manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
            job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
            assert job is not None and job.status == JobStatus.SUCCEEDED
            assert fake.calls[0].source == video  # type: ignore[attr-defined]

    def test_missing_file_and_source_path_is_422(self, client: TestClient) -> None:
        """Neither a file nor a source_path -> 422."""
        resp = client.post("/v1/video/extend", data={"spec": json.dumps({"prompt": "x"})})
        assert resp.status_code == 422

    def test_invalid_spec_json_is_422(self, client: TestClient) -> None:
        """Malformed 'spec' JSON -> 422."""
        resp = client.post(
            "/v1/video/extend",
            data={"spec": "{not json"},
            files={"file": ("clip.mp4", _TINY_MP4, "video/mp4")},
        )
        assert resp.status_code == 422


class TestUploadCap:
    """XGEN_API_MAX_UPLOAD_MB enforcement."""

    def test_oversized_upload_rejected(self, tmp_path: Path) -> None:
        """An upload larger than the configured cap -> 413."""
        with _make_app(tmp_path, api_max_upload_mb=1) as client:
            big = b"\x00" * (2 * 1024 * 1024)  # 2 MiB > 1 MiB cap
            resp = client.post(
                "/v1/video/extend",
                data={"spec": json.dumps({"prompt": "x"})},
                files={"file": ("clip.mp4", big, "video/mp4")},
            )
            assert resp.status_code == 413


class TestJobManagerSubmit:
    """JobManager.submit_video_extend direct unit coverage."""

    def test_submit_returns_id_and_kind(self, tmp_path: Path) -> None:
        """submit_video_extend stores a VIDEO_EXTEND job retrievable by id."""
        cfg = AppConfig(_env_file=None, output_dir=tmp_path, develop_scratch_dir=tmp_path)
        mgr = JobManager(config=cfg)
        spec = VideoExtendSpec(source=tmp_path / "in.mp4", prompt="x")
        job_id = mgr.submit_video_extend(spec)
        assert job_id
        job = mgr.get(job_id)
        assert job is not None
        assert job.kind == JobKind.VIDEO_EXTEND
        assert job.video_extend_spec is spec
