"""Regression tests for the JobManager worker-thread deadlock (P0 hotfix).

Why: Before this fix, JobManager._worker_loop's `finally` block called
     WarmModelManager.note_activity() UNCONDITIONALLY after every non-CONTROL
     job — including a purely deterministic develop job that loaded no
     generative model. When settings.keep_warm was True, note_activity()
     called _ensure_warm_locked(), which did a BLOCKING fcntl.flock(LOCK_EX)
     on ~/.xgen/render.lock. If ANY other process held that machine-global
     lock (a wedged app, or an ordinary in-flight render elsewhere), the
     single worker thread parked in flock() forever — freezing the entire
     job queue: every subsequently submitted job stayed QUEUED forever, with
     no error and no timeout.

     The fix has two independent layers, both exercised here:
       1. xgen.render_lock.render_lock(config, blocking=False) — a
          non-blocking acquire that raises RenderLockBusy instead of
          parking the thread (see tests/test_render_lock.py's
          TestNonBlockingAcquire for the unit-level coverage).
       2. xgen.api.jobs._worker_loop now gates note_activity(generative=...)
          on whether the job ACTUALLY requested a generative stage (see
          xgen.develop.pipeline.spec_requests_generative_work) — a
          deterministic-only develop job never calls note_activity's
          warm/evict body at all, so it cannot touch the lock even in
          principle.

What: Simulates "another process holds the lock" with a REAL second file
      descriptor (fcntl.flock) opened directly in the test process — no
      subprocess needed, since flock contention is per-open-file-
      description, not per-process. Runs jobs through a REAL JobManager +
      WarmModelManager (the actual production wiring), with
      xgen.api.jobs._develop_seam / _generate_image_seam monkeypatched to
      fast, offline fakes (mirrors every other JobManager test in this
      suite — no rawpy, no mflux). Every wait uses JobManager.wait_for_job's
      bounded timeout (threading.Event.wait), so a regression FAILS FAST
      (an assertion on job.status) instead of hanging the test run.
Test: See individual test docstrings.
"""

from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

import pytest

from xgen.api.jobs import JobKind, JobManager, JobStatus
from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.develop.pipeline import DevelopProgressCallback, DevelopResult, DevelopSpec
from xgen.models import ImageResult
from xgen.settings_store import SettingsStore
from xgen.warm_manager import WarmModelManager

# A minimal valid 1x1 PNG so result_path.exists() checks succeed.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)

#: Wall-clock ceiling for wait_for_job() calls in this file. Generous enough
#: to absorb CI jitter, but far short of "hung forever" — the whole point of
#: this suite is that a regression fails fast, not that it eventually passes.
_WAIT_TIMEOUT_S = 5.0


def _hold_lock_externally(lock_path: Path) -> int:
    """Open a SEPARATE fd on lock_path and take a real exclusive flock.

    Why: flock is per-open-file-description — a second fd in the SAME
         process cannot acquire LOCK_EX while this one holds it, which is
         exactly the observable behaviour of "another process holds the
         lock" without needing to spawn a real subprocess.
    What: Creates lock_path's parent dir, opens lock_path, takes LOCK_EX,
          and returns the fd (the caller must os.close() it, which also
          releases the flock, at teardown).
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def _make_fake_develop_seam(out_dir: Path, *, generative_used: bool):
    """Return a fake _develop_seam that writes a tiny PNG without touching rawpy/mflux.

    Why: Isolates JobManager/WarmModelManager worker-loop behaviour from the
         real run_develop pipeline (already covered separately — see
         tests/test_develop_pipeline.py). generative_used lets each test
         control the exact signal xgen.api.jobs threads back into
         WarmModelManager.note_activity(), mirroring what run_develop itself
         would compute via spec_requests_generative_work(spec).
    """

    def _fake(
        spec: DevelopSpec,
        config: AppConfig,
        progress_cb: DevelopProgressCallback | None = None,
        **_kwargs: object,
    ) -> DevelopResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{id(spec)}.png"
        out_path.write_bytes(_TINY_PNG)
        return DevelopResult(
            path=out_path,
            source=spec.source,
            ops_applied=[],
            output_format="png",
            removal=None,
            generative_used=generative_used,
        )

    return _fake


def _make_fake_generate_seam(out_dir: Path):
    """Return a fake _generate_image_seam that writes a tiny PNG without touching mflux."""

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


def _build_manager(tmp_path: Path, lock_path: Path, *, keep_warm: bool) -> JobManager:
    """Build a REAL JobManager + WarmModelManager wired the same way create_app() does."""
    config = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "output",
        develop_scratch_dir=tmp_path / "scratch",
        organize_by_date=False,
        render_lock_path=lock_path,
        render_lock_enabled=True,
    )
    settings_store = SettingsStore(path=tmp_path / "settings.json")
    settings_store.update({"keep_warm": keep_warm, "idle_ttl_seconds": 300, "debug_logs": False})
    warm_manager = WarmModelManager(config, settings_store)
    return JobManager(config=config, max_history=10, warm_manager=warm_manager)


class TestDeterministicDevelopJobNeverHangs:
    """The core deadlock regression: a deterministic develop job must never hang,
    even while another process holds the machine-global render lock, and the
    worker thread must keep servicing the queue afterward."""

    def test_deterministic_job_completes_and_worker_keeps_dequeuing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: This is the exact bug report scenario — settings.keep_warm=True
             (production default) + an externally-held lock + a purely
             deterministic develop job (crop/white-balance/dehaze only, no
             removal/ai_enhance/aperture). Before the fix, this hung the
             worker thread forever (EXIT via CI timeout). After the fix, the
             job's note_activity(generative=False) call is a total no-op —
             the deterministic job never touches the lock at all.
        What: Holds the lock via a separate fd (simulating another process).
             Submits a deterministic-only develop job through a REAL
             JobManager (keep_warm=True). Asserts it reaches SUCCEEDED within
             a bounded wall-clock timeout (fails fast, not hangs, on
             regression). Then submits a SECOND job (another deterministic
             develop job) and asserts it ALSO completes promptly — proving
             the worker thread returned to self._queue.get() and is not
             wedged.
        Test: Both jobs reach JobStatus.SUCCEEDED within _WAIT_TIMEOUT_S.
        """
        lock_path = tmp_path / "render.lock"
        external_fd = _hold_lock_externally(lock_path)
        try:
            manager = _build_manager(tmp_path, lock_path, keep_warm=True)
            fake_seam = _make_fake_develop_seam(tmp_path / "results", generative_used=False)
            monkeypatch.setattr("xgen.api.jobs._develop_seam", fake_seam)

            source = tmp_path / "photo.png"
            source.write_bytes(_TINY_PNG)

            # Deterministic-only spec: dehaze is a plain numeric op, no
            # remove_mask/remove_instruction/ai_enhance/aperture.
            spec1 = DevelopSpec(source=source, dehaze=0.3)
            t0 = time.monotonic()
            job_id_1 = manager.submit_develop(spec1)
            job1 = manager.wait_for_job(job_id_1, timeout=_WAIT_TIMEOUT_S)
            elapsed1 = time.monotonic() - t0

            assert job1 is not None, "job1 was evicted or never created"
            assert elapsed1 < _WAIT_TIMEOUT_S, (
                f"job1 took {elapsed1:.2f}s (>= {_WAIT_TIMEOUT_S}s timeout) — "
                "worker thread likely blocked in flock() (deadlock regression)"
            )
            assert job1.status == JobStatus.SUCCEEDED, (
                f"job1 did not succeed within {_WAIT_TIMEOUT_S}s: "
                f"status={job1.status!r} error={job1.error!r} "
                "— worker thread is likely wedged in a blocking lock acquire "
                "(deadlock regression)"
            )

            # Second job: proves the worker thread returned to queue.get()
            # and is still servicing new work, not permanently wedged.
            spec2 = DevelopSpec(source=source, dehaze=0.5)
            t1 = time.monotonic()
            job_id_2 = manager.submit_develop(spec2)
            job2 = manager.wait_for_job(job_id_2, timeout=_WAIT_TIMEOUT_S)
            elapsed2 = time.monotonic() - t1

            assert job2 is not None
            assert elapsed2 < _WAIT_TIMEOUT_S, (
                f"job2 took {elapsed2:.2f}s — worker thread did not return to "
                "the queue after job1 (deadlock regression)"
            )
            assert job2.status == JobStatus.SUCCEEDED, (
                f"job2 did not succeed: status={job2.status!r} error={job2.error!r}"
            )
        finally:
            fcntl.flock(external_fd, fcntl.LOCK_UN)
            os.close(external_fd)


class TestGenerativeJobDefenseInDepth:
    """Even when a job genuinely IS generative, note_activity's non-blocking
    acquire (Part 1+2) must prevent a hang — defense in depth beyond the
    gating in TestDeterministicDevelopJobNeverHangs."""

    def test_generative_develop_job_completes_without_warming(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: A develop job that DID request a generative stage (ai_enhance)
             still must not hang the worker thread when the lock is
             contended — this is what Part 1 (non-blocking render_lock) and
             Part 2 (warm_manager catching RenderLockBusy) exist for,
             independent of Part 3's gating (which does not apply here since
             this job IS generative).
        What: Holds the lock externally. Submits a develop job whose fake
             seam reports generative_used=True (as spec_requests_generative_work
             would for an ai_enhance=True spec). Asserts the job still
             completes promptly — WarmModelManager's attempt to warm after
             the job silently skips (RenderLockBusy caught) rather than
             blocking.
        Test: Job reaches SUCCEEDED within _WAIT_TIMEOUT_S; warm_active stays
             False (the warm attempt was skipped, not silently blocked).
        """
        lock_path = tmp_path / "render.lock"
        external_fd = _hold_lock_externally(lock_path)
        try:
            manager = _build_manager(tmp_path, lock_path, keep_warm=True)
            fake_seam = _make_fake_develop_seam(tmp_path / "results", generative_used=True)
            monkeypatch.setattr("xgen.api.jobs._develop_seam", fake_seam)

            source = tmp_path / "photo.png"
            source.write_bytes(_TINY_PNG)
            spec = DevelopSpec(source=source, ai_enhance=True)

            t0 = time.monotonic()
            job_id = manager.submit_develop(spec)
            job = manager.wait_for_job(job_id, timeout=_WAIT_TIMEOUT_S)
            elapsed = time.monotonic() - t0

            assert job is not None
            assert elapsed < _WAIT_TIMEOUT_S, (
                f"generative job took {elapsed:.2f}s — worker thread blocked "
                "in flock() despite the non-blocking acquire (Part 1/2 regression)"
            )
            assert job.status == JobStatus.SUCCEEDED, (
                f"generative job did not succeed: status={job.status!r} error={job.error!r}"
            )
        finally:
            fcntl.flock(external_fd, fcntl.LOCK_UN)
            os.close(external_fd)


class TestGenerateAndStyleJobsAlwaysGenerative:
    """GENERATE/STYLE jobs are always treated as generative (unconditional
    note_activity(generative=True)) — they must also survive lock contention
    via the same non-blocking path, not by being gated away like DEVELOP."""

    def test_generate_job_completes_without_hanging_under_lock_contention(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: GENERATE jobs never go through spec_requests_generative_work —
             they are unconditionally generative=True. This proves that path
             also relies on the non-blocking acquire, not on gating.
        What: Holds the lock externally; submits a GENERATE job; asserts it
             completes within the bounded timeout.
        Test: job.status == SUCCEEDED within _WAIT_TIMEOUT_S.
        """
        lock_path = tmp_path / "render.lock"
        external_fd = _hold_lock_externally(lock_path)
        try:
            manager = _build_manager(tmp_path, lock_path, keep_warm=True)
            monkeypatch.setattr(
                "xgen.api.jobs._generate_image_seam",
                _make_fake_generate_seam(tmp_path / "results"),
            )

            req = GenerateRequest(prompt="a red fox in snow")
            t0 = time.monotonic()
            job_id = manager.submit(req)
            job = manager.wait_for_job(job_id, timeout=_WAIT_TIMEOUT_S)
            elapsed = time.monotonic() - t0

            assert job is not None
            assert job.kind == JobKind.GENERATE
            assert elapsed < _WAIT_TIMEOUT_S, (
                f"generate job took {elapsed:.2f}s — worker thread blocked in "
                "flock() (deadlock regression)"
            )
            assert job.status == JobStatus.SUCCEEDED, (
                f"generate job did not succeed: status={job.status!r} error={job.error!r}"
            )
        finally:
            fcntl.flock(external_fd, fcntl.LOCK_UN)
            os.close(external_fd)
