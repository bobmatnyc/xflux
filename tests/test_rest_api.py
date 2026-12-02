"""Tests for the xgen REST API (FastAPI + async job queue).

Why: Verifies the REST layer end-to-end — job submission, polling, result
     download, error mapping, model listing, health, and the single-worker
     invariant — entirely OFFLINE (no mflux, no model weights, no network).
What: All tests monkeypatch xgen.api.jobs._generate_image_seam with a fake that
     writes a tiny 1x1 PNG and returns an ImageResult, so the worker thread runs
     real code paths without loading mflux. Synchronisation uses
     JobManager.wait_for_job() (threading.Event) — never arbitrary sleeps.
Test: See individual test docstrings.

Coverage:
  1. POST /v1/generate returns 200 + job_id for a valid body.
  2. POST /v1/generate with a missing/short prompt -> 422.
  3. POST /v1/generate with a bad model name still queues (validation in worker).
  4. Job lifecycle: submit -> poll succeeded -> GET result returns PNG bytes.
  5. Failure path: seam raises -> job failed -> GET result -> 404.
  6. GET /v1/models lists MODEL_REGISTRY keys (incl. dev, zimage-turbo).
  7. GET /v1/health returns status ok + worker_running True.
  8. Single-worker invariant: a job submitted while another runs stays queued.
  9. `import xgen` does NOT import fastapi (sys.modules check, subprocess).
  10. GET /v1/jobs/{id}/result?format=png|jpeg|tiff re-encodes a stored PNG
      result to each format (200, correct content-type, Pillow-decodable);
      an unrecognised format value -> 400.
  11. app.dependency_overrides[get_job_manager] substitutes a fake JobManager
      for a single request (issue #102 DI seam).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.models import ImageResult

# A minimal valid 1x1 PNG so result_path.exists() checks and FileResponse work.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_fake_seam(out_dir: Path):
    """Return a fake _generate_image_seam that writes a real tiny PNG.

    Why: Tests must exercise the worker without loading mflux or model weights.
    What: Returns a function matching the seam signature that writes _TINY_PNG to
         out_dir/<seed>.png and returns an ImageResult pointing at it.
    Test: Used by monkeypatch.setattr in the lifecycle tests.
    """

    def _fake(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"{req.seed or 0}.png"
        png.write_bytes(_TINY_PNG)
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


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Yield a TestClient wrapping a fresh create_app() with a tmp output dir.

    Why: Each test gets an isolated app (its own JobManager + worker thread) so
         job state never leaks between tests.
    What: Builds an AppConfig with output_dir=tmp_path (no dotenv), constructs the
         app via create_app, and yields a TestClient.
    Test: Used by all HTTP-level tests in this module.
    """
    from xgen.api import create_app

    # api_serve_lightbox=False isolates these tests to the REST API surface only.
    # The combined REST+Lightbox stack is exercised in test_serve_lightbox.py.
    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path,
        organize_by_date=False,
        api_serve_lightbox=False,
    )
    app = create_app(cfg)
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# 1-3. POST /v1/generate
# ---------------------------------------------------------------------------


class TestGenerateEndpoint:
    """POST /v1/generate submission and validation."""

    def test_valid_body_returns_job_id(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Submission must return a job_id immediately with status queued.
        What: POST a valid body; assert 200, non-empty job_id, status=='queued'.
             _generate_image_seam is mocked (mirroring every other test in
             this module) and the job is waited to completion before the
             test returns — an unmocked "dev"-model request would attempt a
             REAL, possibly slow/network-dependent mflux weight load on the
             background worker thread; leaving that job still in flight when
             a later, unrelated test starts risks xgen.render_lock's
             process-wide lock/depth-counter being held mid-acquire when that
             later test makes its own render_lock() invariant assertions
             (see tests/test_warm_manager.py).
        Test: Assert response shape; wait_for_job reaches SUCCEEDED.
        """
        monkeypatch.setattr(
            "xgen.api.jobs._generate_image_seam", _make_fake_seam(tmp_path / "valid-body")
        )
        resp = client.post("/v1/generate", json={"prompt": "a red fox in snow"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"]
        assert body["status"] == "queued"

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(body["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.SUCCEEDED

    def test_missing_prompt_returns_422(self, client: TestClient) -> None:
        """Why: Pydantic validation must reject a request with no prompt.
        What: POST {} (no prompt); assert 422.
        Test: Assert status_code == 422.
        """
        resp = client.post("/v1/generate", json={})
        assert resp.status_code == 422

    def test_short_prompt_returns_422(self, client: TestClient) -> None:
        """Why: prompt has min_length=3; a 2-char prompt must be rejected.
        What: POST {"prompt": "ab"}; assert 422.
        Test: Assert status_code == 422.
        """
        resp = client.post("/v1/generate", json={"prompt": "ab"})
        assert resp.status_code == 422

    def test_negative_seed_returns_422(self, client: TestClient) -> None:
        """Why: seed has ge=0; a negative seed must be rejected at the schema layer.
        What: POST a body with seed=-1; assert 422.
        Test: Assert status_code == 422.
        """
        resp = client.post("/v1/generate", json={"prompt": "a fox", "seed": -1})
        assert resp.status_code == 422

    def test_bad_model_still_queues(self, client: TestClient) -> None:
        """Why: Model-name validation happens in the worker, not at submission —
             a bad model must still produce a queued job (and later fail).
        What: POST with model='nonexistent'; assert 200 and status=='queued'.
             _generate_image_seam is intentionally left UNMOCKED — the whole
             point of this test is that the real generate_image() ->
             build_image_request() rejects the unknown model name with a
             ValueError, which MODEL_REGISTRY lookup raises before ever
             reaching _dispatch_image/render_lock, so this fails fast. Waits
             for the job to reach FAILED before returning so no background
             job is still in flight when a later, unrelated test starts (see
             test_valid_body_returns_job_id's docstring for why that matters).
        Test: Assert the job is accepted; the worker marks it FAILED quickly.
        """
        resp = client.post("/v1/generate", json={"prompt": "a fox", "model": "nonexistent-model"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "queued"

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(resp.json()["job_id"], timeout=5.0)
        assert job is not None and job.status == JobStatus.FAILED


# ---------------------------------------------------------------------------
# 4. Job lifecycle (success path)
# ---------------------------------------------------------------------------


class TestJobLifecycle:
    """submit -> poll succeeded -> download result."""

    def test_success_lifecycle(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The full happy path must end with a downloadable PNG.
        What: Monkeypatch the seam to write a tiny PNG; submit; wait_for_job;
             assert status succeeded, result_available True, and the result
             endpoint returns image/png bytes.
        Test: Assert PNG content type and body == _TINY_PNG.
        """
        monkeypatch.setattr(
            "xgen.api.jobs._generate_image_seam", _make_fake_seam(tmp_path / "results")
        )

        resp = client.post("/v1/generate", json={"prompt": "a red fox", "seed": 7})
        job_id = resp.json()["job_id"]

        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None
        assert job.status == JobStatus.SUCCEEDED

        status_resp = client.get(f"/v1/jobs/{job_id}")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["status"] == "succeeded"
        assert status_body["result_available"] is True
        assert status_body["error"] is None

        result_resp = client.get(f"/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 200
        assert result_resp.headers["content-type"] == "image/png"
        assert result_resp.content == _TINY_PNG

    def test_unknown_job_status_404(self, client: TestClient) -> None:
        """Why: Polling an unknown job_id must return 404.
        What: GET /v1/jobs/<random>; assert 404.
        Test: Assert status_code == 404.
        """
        resp = client.get("/v1/jobs/does-not-exist")
        assert resp.status_code == 404

    def test_result_conflict_while_queued(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Requesting the result of a not-yet-finished job must return 409.
        What: Use a seam that blocks; submit; immediately GET result; assert 409.
        Test: Assert status_code == 409 while running, then release.
        """
        gate = threading.Event()

        def _blocking_seam(
            req: GenerateRequest, config: AppConfig, **_kwargs: object
        ) -> ImageResult:
            gate.wait(timeout=5.0)
            return ImageResult(
                path=Path("/dev/null"),
                prompt=req.prompt,
                seed=req.seed or 0,
                model=req.model,
                steps=4,
                guidance=0.0,
                width=512,
                height=512,
            )

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _blocking_seam)

        job_id = client.post("/v1/generate", json={"prompt": "a fox"}).json()["job_id"]
        # The job is queued or running but not finished — result must 409.
        result_resp = client.get(f"/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 409
        gate.set()  # release the worker so the thread can finish cleanly


# ---------------------------------------------------------------------------
# 4b. GET /v1/jobs/{id}/result?format=... re-encoding
# ---------------------------------------------------------------------------


def _make_fake_seam_real_png(out_dir: Path):
    """Return a fake _generate_image_seam that writes a REAL, Pillow-decodable PNG.

    Why: _make_fake_seam()/_TINY_PNG above is a hand-crafted, minimal PNG that
         is valid enough for a raw byte-for-byte FileResponse comparison but
         its IDAT payload does not actually round-trip through Pillow's
         decoder (confirmed: Image.open(...).load() raises "broken data
         stream"). The format-re-encode endpoint under test here calls
         Image.open() on the stored file, so the fake job's result must be a
         genuinely valid PNG.
    What: Returns a function matching the seam signature that writes a real
         2x2 RGB PNG (via PIL) to out_dir/<seed>.png and returns an
         ImageResult pointing at it.
    """

    def _fake(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"{req.seed or 0}.png"
        Image.new("RGB", (2, 2), color=(200, 60, 60)).save(png, format="PNG")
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


class TestResultFormat:
    """?format=png|jpeg|tiff re-encodes the stored result; unknown -> 400."""

    def _succeeded_job_id(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> str:
        """Submit a fake job and wait for it to succeed; return its job_id.

        Why: Every test in this class needs the same "stored, Pillow-decodable
             PNG result" starting point — factored out so each test stays
             focused on its one format assertion.
        """
        monkeypatch.setattr(
            "xgen.api.jobs._generate_image_seam", _make_fake_seam_real_png(tmp_path / "fmt-results")
        )
        resp = client.post("/v1/generate", json={"prompt": "a red fox", "seed": 3})
        job_id: str = resp.json()["job_id"]
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None
        assert job.status == JobStatus.SUCCEEDED
        return job_id

    @pytest.mark.parametrize(
        ("fmt", "content_type", "pillow_format"),
        [
            ("png", "image/png", "PNG"),
            ("jpeg", "image/jpeg", "JPEG"),
            ("tiff", "image/tiff", "TIFF"),
        ],
    )
    def test_format_reencodes_and_decodes(
        self,
        client: TestClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fmt: str,
        content_type: str,
        pillow_format: str,
    ) -> None:
        """Why: Save-As must be able to fetch any of the three formats from a
             stored PNG result, and the bytes it gets back must actually be
             valid in that format (not just correctly-labelled).
        What: GET /result?format=<fmt> on a succeeded (PNG-stored) job; assert
             200, the expected content-type, and that Pillow can open the
             response body and reports the matching format.
        Test: Parametrized over png (passthrough)/jpeg/tiff (re-encode).
        """
        job_id = self._succeeded_job_id(client, tmp_path, monkeypatch)

        resp = client.get(f"/v1/jobs/{job_id}/result?format={fmt}")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == content_type

        with Image.open(BytesIO(resp.content)) as decoded:
            assert decoded.format == pillow_format

    def test_bogus_format_returns_400(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: An unrecognised format value must be rejected, not silently
             ignored or passed through.
        What: GET /result?format=bogus on a succeeded job; assert 400.
        Test: Assert status_code == 400.
        """
        job_id = self._succeeded_job_id(client, tmp_path, monkeypatch)

        resp = client.get(f"/v1/jobs/{job_id}/result?format=bogus")
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# 5. Failure path
# ---------------------------------------------------------------------------


class TestFailurePath:
    """A seam that raises must mark the job failed and 404 the result."""

    def test_seam_raises_marks_failed(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A generation error must not crash the worker — the job is failed.
        What: Monkeypatch the seam to raise; submit; wait; assert failed + error
             populated; GET result -> 404.
        Test: Assert status failed, error non-None, result endpoint 404.
        """

        def _raising_seam(
            req: GenerateRequest, config: AppConfig, **_kwargs: object
        ) -> ImageResult:
            raise RuntimeError("boom: model exploded")

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _raising_seam)

        job_id = client.post("/v1/generate", json={"prompt": "a fox"}).json()["job_id"]
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        job = manager.wait_for_job(job_id, timeout=5.0)
        assert job is not None
        assert job.status == JobStatus.FAILED

        status_body = client.get(f"/v1/jobs/{job_id}").json()
        assert status_body["status"] == "failed"
        assert status_body["error"] is not None
        assert "boom" in status_body["error"]
        assert status_body["result_available"] is False

        result_resp = client.get(f"/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 404

    def test_worker_survives_failure(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The worker must keep processing after a job fails.
        What: Submit a failing job, then a succeeding one; assert the second succeeds.
        Test: Assert the second job reaches SUCCEEDED.
        """
        calls: list[str] = []

        def _seam(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
            calls.append(req.prompt)
            if req.prompt == "fail me please":
                raise RuntimeError("intentional failure")
            out = tmp_path / "results"
            out.mkdir(parents=True, exist_ok=True)
            png = out / f"{req.prompt[:4]}.png"
            png.write_bytes(_TINY_PNG)
            return ImageResult(
                path=png,
                prompt=req.prompt,
                seed=0,
                model=req.model,
                steps=4,
                guidance=0.0,
                width=512,
                height=512,
            )

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _seam)
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]

        fail_id = client.post("/v1/generate", json={"prompt": "fail me please"}).json()["job_id"]
        ok_id = client.post("/v1/generate", json={"prompt": "succeed now"}).json()["job_id"]

        fail_job = manager.wait_for_job(fail_id, timeout=5.0)
        ok_job = manager.wait_for_job(ok_id, timeout=5.0)
        assert fail_job is not None and fail_job.status == JobStatus.FAILED
        assert ok_job is not None and ok_job.status == JobStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# 6-7. /v1/models and /v1/health
# ---------------------------------------------------------------------------


class TestModelsAndHealth:
    """GET /v1/models and GET /v1/health."""

    def test_models_lists_registry_keys(self, client: TestClient) -> None:
        """Why: Clients need the list of valid model names and their defaults.
        What: GET /v1/models; assert it contains dev and zimage-turbo with kinds.
        Test: Assert known names present and kind in {t2i, edit}.
        """
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        models = resp.json()
        names = {m["name"] for m in models}
        assert "dev" in names
        assert "zimage-turbo" in names
        for m in models:
            assert m["kind"] in {"t2i", "edit"}
            assert m["default_steps"] > 0

    def test_health_ok(self, client: TestClient) -> None:
        """Why: Health endpoint must report ok and a live worker.
        What: GET /v1/health; assert status ok, version non-empty, worker_running True.
        Test: Assert the three fields.
        """
        resp = client.get("/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["version"]
        assert body["worker_running"] is True


# ---------------------------------------------------------------------------
# 8. Single-worker invariant
# ---------------------------------------------------------------------------


class TestSingleWorkerInvariant:
    """Only one job runs at a time; a second job queues behind the first."""

    def test_second_job_queues_behind_running(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A single worker thread must serialise generation — proving two
             concurrent generations cannot run and OOM the GPU.
        What: Use a seam that signals when it starts and blocks on a gate. Submit
             job A (enters seam, blocks), then job B. While A blocks, assert B is
             still queued. Release the gate; both complete.
        Test: Assert B status == queued while A runs; both succeed after release.
        """
        started = threading.Event()
        gate = threading.Event()

        def _gated_seam(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
            if req.prompt == "job A first":
                started.set()
                gate.wait(timeout=5.0)
            return ImageResult(
                path=Path("/dev/null"),
                prompt=req.prompt,
                seed=0,
                model=req.model,
                steps=4,
                guidance=0.0,
                width=512,
                height=512,
            )

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _gated_seam)
        manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]

        a_id = client.post("/v1/generate", json={"prompt": "job A first"}).json()["job_id"]
        assert started.wait(timeout=5.0), "worker never started job A"

        b_id = client.post("/v1/generate", json={"prompt": "job B second"}).json()["job_id"]

        # A is blocked in the seam (RUNNING); B must still be QUEUED.
        b_job = manager.get(b_id)
        assert b_job is not None
        assert b_job.status == JobStatus.QUEUED

        a_job = manager.get(a_id)
        assert a_job is not None
        assert a_job.status == JobStatus.RUNNING

        # Release the gate; both jobs should now complete.
        gate.set()
        a_done = manager.wait_for_job(a_id, timeout=5.0)
        b_done = manager.wait_for_job(b_id, timeout=5.0)
        assert a_done is not None and a_done.status == JobStatus.SUCCEEDED
        assert b_done is not None and b_done.status == JobStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# 9. import xgen does not import fastapi
# ---------------------------------------------------------------------------


class TestImportIsolation:
    """`import xgen` must not pull in fastapi (kept behind the api extra)."""

    def test_import_xgen_does_not_import_fastapi(self) -> None:
        """Why: fastapi is an optional extra; the core package must import without it.
        What: In a fresh interpreter, import xgen and assert fastapi is absent from
             sys.modules.
        Test: Assert subprocess exits 0.
        """
        import subprocess
        import sys

        script = (
            "import xgen, sys; "
            "assert 'fastapi' not in sys.modules, "
            "f\"fastapi leaked into import xgen: {[m for m in sys.modules if 'fastapi' in m]}\"; "
            "print('ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"Subprocess failed (rc={result.returncode}):\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )


# ---------------------------------------------------------------------------
# 10. JobManager unit-level: bounded history eviction
# ---------------------------------------------------------------------------


class TestJobManagerEviction:
    """Bounded history: completed jobs are evicted once over max_history."""

    def test_eviction_keeps_within_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: Long-running servers must not grow the job store without bound.
        What: Construct a JobManager with max_history=3, a fast seam; submit 6
             jobs and wait for each; assert the store never exceeds the limit.
        Test: Assert len(_jobs) <= 3 after all jobs finish.
        """
        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _make_fake_seam(tmp_path / "ev"))
        cfg = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
        manager = JobManager(config=cfg, max_history=3)

        for i in range(6):
            jid = manager.submit(GenerateRequest(prompt=f"prompt number {i}", seed=i))
            manager.wait_for_job(jid, timeout=5.0)

        with manager._lock:
            assert len(manager._jobs) <= 3

    def test_wait_for_job_not_none_under_maximum_eviction_pressure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: wait_for_job must never return None for a completed job.

        Why: The original implementation called self.get(job_id) after the event
             fired — a re-lookup that could return None if eviction ran between
             the event.set() in the worker and the get() call. The fix returns the
             held `job` reference directly, which is immune to eviction.
        What: Use max_history=1 (maximum eviction pressure) so each new submit
             evicts the previous completed job. Assert wait_for_job() always
             returns a non-None succeeded job, never None.
        Test: Assert result is not None and result.status == SUCCEEDED for every
             iteration with max_history=1 and 5 successive single-job submissions.
        """
        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", _make_fake_seam(tmp_path / "pr"))
        cfg = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
        # max_history=1 means every new job evicts the previous completed job on submit.
        manager = JobManager(config=cfg, max_history=1)

        for i in range(5):
            jid = manager.submit(GenerateRequest(prompt=f"eviction pressure test {i}", seed=i))
            result = manager.wait_for_job(jid, timeout=5.0)
            # Must never be None — the fix returns the held reference, not a re-lookup.
            assert result is not None, (
                f"wait_for_job returned None on iteration {i} under eviction pressure "
                "(regression: do not re-fetch job via get() after event fires)"
            )
            assert result.status == JobStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# 11. Depends() seam — app.dependency_overrides substitutes a fake JobManager
# ---------------------------------------------------------------------------


class TestJobManagerDependencyOverride:
    """Demonstrates the get_job_manager DI seam added for issue #102.

    Why: create_app() attaches the JobManager to app.state.manager, and every
         route reads it via the get_job_manager dependency (Depends(get_job_manager))
         rather than reaching into request.app.state.manager inline. That
         indirection means a test can substitute a fake JobManager for a
         single request via app.dependency_overrides, without monkeypatching
         any module global — a seam existing tests do not use (they read
         client.app.state.manager directly, see TestSingleWorkerInvariant),
         but which is now available for tests that want it.
    """

    def test_health_uses_overridden_job_manager(self, client: TestClient) -> None:
        """Why: Proves GET /v1/health reads the JobManager via the
             get_job_manager dependency, not an unoverridable direct
             reference — installing a fake via app.dependency_overrides
             changes the route's behaviour.
        What: The real JobManager's worker thread is alive (is_worker_alive()
             -> True). Installs a fake JobManager whose is_worker_alive()
             returns False, calls GET /v1/health, and asserts the response
             reflects the FAKE's value. app.state.manager itself (read
             directly by other tests, e.g. TestSingleWorkerInvariant) is left
             completely untouched by the override.
        Test: worker_running == False in the response even though
             client.app.state.manager.is_worker_alive() is True.
        """
        from xgen.api.app import get_job_manager

        class _FakeJobManager:
            def is_worker_alive(self) -> bool:
                return False

        real_manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
        assert real_manager.is_worker_alive() is True

        client.app.dependency_overrides[get_job_manager] = lambda: _FakeJobManager()  # type: ignore[attr-defined]
        try:
            resp = client.get("/v1/health")
        finally:
            client.app.dependency_overrides.clear()  # type: ignore[attr-defined]

        assert resp.status_code == 200
        assert resp.json()["worker_running"] is False

        # The override is scoped to the dependency_overrides dict, not
        # app.state — the real manager is unaffected and still alive.
        assert client.app.state.manager is real_manager  # type: ignore[attr-defined]
        assert real_manager.is_worker_alive() is True
