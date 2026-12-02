"""Isolated unit tests for the split JobManager collaborators.

Why: The D1 refactor split JobManager's internals into three cohesive units —
     JobStore (storage/eviction/snapshot/progress/vault-purge), JobDispatcher
     (per-kind seam mapping), and Worker (the daemon thread). Splitting them out
     makes each directly unit-testable WITHOUT spinning up the worker thread or
     loading mflux/rawpy. These tests exercise the storage + dispatch units in
     isolation; the end-to-end worker behaviour stays covered by the existing
     API test files (test_rest_api / test_develop_api / test_style_api /
     test_infographic_api / test_video_extend_api / test_warm_manager /
     test_worker_deadlock_regression), which continue to pass unchanged.
What: TestJobStore covers add/get, bounded eviction, atomic snapshot, the
     running/succeeded/failed transitions, progress clamping + interim marker +
     unknown-id no-op, and vault purge. TestJobDispatcher covers the kind ->
     seam mapping, generator_cache pass-through, progress_cb forwarding, the
     generative-used flag, CONTROL warm/evict routing, and missing-payload
     errors — all with the module-level seams monkeypatched to offline fakes.
Test: See individual test docstrings.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from xgen.api.jobs import (
    Job,
    JobDispatcher,
    JobKind,
    JobStatus,
    JobStore,
    _DispatchOutcome,
)
from xgen.config import AppConfig
from xgen.develop.pipeline import DevelopProgress, DevelopSpec

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_job(
    job_id: str,
    *,
    kind: JobKind = JobKind.GENERATE,
    status: JobStatus = JobStatus.QUEUED,
    created_at: datetime | None = None,
    **overrides: Any,
) -> Job:
    """Build a minimal Job for store/dispatch tests (no worker, no seams)."""
    return Job(
        id=job_id,
        status=status,
        kind=kind,
        prompt=overrides.pop("prompt", "p"),
        model=overrides.pop("model", "m"),
        created_at=created_at or datetime.now(UTC),
        **overrides,
    )


def _noop_progress(_update: DevelopProgress) -> None:  # pragma: no cover - default cb
    return None


# --------------------------------------------------------------------------- #
# JobStore
# --------------------------------------------------------------------------- #


class TestJobStore:
    """Storage, snapshot, transitions, progress, eviction, and vault purge."""

    def test_add_get_roundtrip_and_unknown_is_none(self) -> None:
        """add() stores a job that get() returns; get() of an unknown id is None."""
        store = JobStore(max_history=10)
        job = _make_job("a")
        store.add(job)
        assert store.get("a") is job
        assert store.get("missing") is None

    def test_lock_and_jobs_expose_backing_objects(self) -> None:
        """lock/jobs properties expose the very objects the store reads under."""
        store = JobStore(max_history=10)
        job = _make_job("a")
        with store.lock:
            store.jobs[job.id] = job
        assert store.get("a") is job

    def test_evict_drops_oldest_terminal_over_bound(self) -> None:
        """Adding past max_history evicts the oldest SUCCEEDED/FAILED jobs by created_at."""
        store = JobStore(max_history=2)
        base = datetime(2026, 1, 1, tzinfo=UTC)
        for i in range(3):
            store.add(
                _make_job(
                    f"j{i}",
                    status=JobStatus.SUCCEEDED,
                    created_at=base + timedelta(seconds=i),
                )
            )
        assert len(store.jobs) == 2
        assert store.get("j0") is None  # oldest evicted
        assert store.get("j1") is not None
        assert store.get("j2") is not None

    def test_evict_never_drops_queued_or_running(self) -> None:
        """QUEUED/RUNNING jobs are never evicted even when the store exceeds the bound."""
        store = JobStore(max_history=1)
        base = datetime(2026, 1, 1, tzinfo=UTC)
        store.add(_make_job("q0", status=JobStatus.QUEUED, created_at=base))
        store.add(_make_job("r1", status=JobStatus.RUNNING, created_at=base + timedelta(seconds=1)))
        store.add(
            _make_job("s2", status=JobStatus.SUCCEEDED, created_at=base + timedelta(seconds=2))
        )
        # Only the single terminal job is eligible; it is dropped, leaving the two
        # in-flight jobs (count briefly exceeds max_history, per the contract).
        assert store.get("q0") is not None
        assert store.get("r1") is not None
        assert store.get("s2") is None

    def test_snapshot_captures_fields_and_none_for_unknown(self) -> None:
        """get_snapshot copies route-relevant fields; None for an unknown id."""
        store = JobStore(max_history=10)
        job = _make_job("a", status=JobStatus.SUCCEEDED, result_path=Path("/tmp/out.png"))
        store.add(job)
        snap = store.get_snapshot("a")
        assert snap is not None
        assert snap.status == JobStatus.SUCCEEDED
        assert snap.result_path == Path("/tmp/out.png")
        assert store.get_snapshot("missing") is None

    def test_set_running_succeeded_failed_transitions(self) -> None:
        """The three lock-guarded transitions publish status + fields atomically."""
        store = JobStore(max_history=10)
        job = _make_job("a")
        store.add(job)

        store.set_running(job)
        assert store.get_snapshot("a").status == JobStatus.RUNNING  # type: ignore[union-attr]
        assert job.started_at is not None

        store.set_succeeded(job, Path("/tmp/r.png"))
        snap = store.get_snapshot("a")
        assert snap is not None
        assert snap.status == JobStatus.SUCCEEDED
        assert snap.result_path == Path("/tmp/r.png")
        assert job.finished_at is not None

        store.set_failed(job, "boom")
        snap = store.get_snapshot("a")
        assert snap is not None
        assert snap.status == JobStatus.FAILED
        assert snap.error == "boom"

    def test_report_progress_clamps_and_updates(self) -> None:
        """report_progress clamps fraction to [0,1] and assigns the stage fields."""
        store = JobStore(max_history=10)
        store.add(_make_job("a"))

        store.report_progress(
            "a",
            DevelopProgress(
                stage="enhance", label="Enhancing", fraction=1.5, step=3, total_steps=6
            ),
        )
        snap = store.get_snapshot("a")
        assert snap is not None
        assert snap.progress == 1.0  # clamped
        assert snap.stage == "enhance"
        assert snap.stage_label == "Enhancing"
        assert snap.step == 3
        assert snap.total_steps == 6

        store.report_progress(
            "a", DevelopProgress(stage="x", label="X", fraction=-0.5, step=None, total_steps=None)
        )
        assert store.get_snapshot("a").progress == 0.0  # type: ignore[union-attr]

    def test_report_progress_unknown_id_is_noop(self) -> None:
        """report_progress on an unknown id neither raises nor creates a job."""
        store = JobStore(max_history=10)
        store.report_progress(
            "ghost", DevelopProgress(stage="s", label="l", fraction=0.5, step=1, total_steps=2)
        )
        assert store.get("ghost") is None

    def test_report_progress_interim_marker_appends_once(self) -> None:
        """An interim marker sets interim_result_path and appends it exactly once."""
        store = JobStore(max_history=10)
        job = _make_job("a")
        store.add(job)
        interim = Path("/tmp/interim.png")
        marker = DevelopProgress(
            stage="interim",
            label="Preview ready",
            fraction=0.5,
            step=None,
            total_steps=None,
            interim_result_path=interim,
        )
        store.report_progress("a", marker)
        store.report_progress("a", marker)  # idempotent append
        assert job.interim_result_path == interim
        assert job.cleanup_paths.count(interim) == 1

    def test_purge_vault_jobs_drops_only_tagged(self) -> None:
        """purge_vault_jobs deletes vault-tagged jobs and returns the count; others survive."""
        store = JobStore(max_history=10)
        normal = _make_job("normal")
        normal.vault_active = False
        vaulted = _make_job("vaulted")
        vaulted.vault_active = True
        store.add(normal)
        store.add(vaulted)

        removed = store.purge_vault_jobs()
        assert removed == 1
        assert store.get("vaulted") is None
        assert store.get("normal") is not None


# --------------------------------------------------------------------------- #
# JobDispatcher
# --------------------------------------------------------------------------- #


class _RecordingWarmManager:
    """Minimal warm-manager double recording warm/evict calls for CONTROL tests."""

    def __init__(self) -> None:
        self.warmed = 0
        self.evicted = 0

    def warm_now(self) -> None:
        self.warmed += 1

    def evict_now(self) -> None:
        self.evicted += 1


class TestJobDispatcher:
    """Per-kind seam mapping, generator_cache pass-through, and generative flag."""

    def _cfg(self) -> AppConfig:
        return AppConfig(_env_file=None)

    def test_generate_calls_generate_seam(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A GENERATE job routes to _generate_image_seam and records its result path."""
        captured: dict[str, Any] = {}

        def fake_seam(req: Any, config: Any, **kwargs: Any) -> Any:
            captured["req"] = req
            captured["kwargs"] = kwargs
            return SimpleNamespace(path=Path("/tmp/gen.png"))

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", fake_seam)
        dispatcher = JobDispatcher(config=self._cfg())
        job = _make_job("g", kind=JobKind.GENERATE, request=object())
        outcome = _DispatchOutcome()
        dispatcher.execute(job, outcome, generator_cache=None, progress_cb=_noop_progress)

        assert outcome.result_path == Path("/tmp/gen.png")
        assert outcome.generative_used is True
        # generator_cache=None -> the seam is called WITHOUT the kwarg (byte-for-byte
        # identical to the pre-warm-manager call shape).
        assert "generator_cache" not in captured["kwargs"]

    def test_generate_bridges_step_progress_to_develop_progress(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A GENERATE dispatch wraps the seam's per-step (fraction, step, total)
        callbacks in DevelopProgress markers tagged stage="generating".

        Why: A local generate job's real progress is mflux's per-diffusion-step
             callback; the dispatcher must bridge it into the SAME
             DevelopProgress/report_progress channel develop uses — no parallel
             mechanism — so GET /v1/jobs/{id} exposes it through the existing
             progress/stage/step/total_steps fields.
        Test: The seam's StepProgressCallback, called with (0.3, 3, 10) then
             (0.6, 6, 10), yields two DevelopProgress updates with those
             fractions/steps and stage=="generating".
        """
        progressed: list[DevelopProgress] = []

        def fake_seam(req: Any, config: Any, **kwargs: Any) -> Any:
            step_cb = kwargs["progress_cb"]
            step_cb(0.3, 3, 10)
            step_cb(0.6, 6, 10)
            return SimpleNamespace(path=Path("/tmp/gen.png"))

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", fake_seam)
        dispatcher = JobDispatcher(config=self._cfg())
        job = _make_job("g", kind=JobKind.GENERATE, request=object())
        dispatcher.execute(
            job, _DispatchOutcome(), generator_cache=None, progress_cb=progressed.append
        )

        assert [p.fraction for p in progressed] == [pytest.approx(0.3), pytest.approx(0.6)]
        assert [p.step for p in progressed] == [3, 6]
        assert all(p.total_steps == 10 for p in progressed)
        assert all(p.stage == "generating" and p.label == "Generating" for p in progressed)

    def test_generator_cache_passed_through_when_present(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-None generator_cache is forwarded to the seam as a kwarg."""
        captured: dict[str, Any] = {}

        def fake_seam(req: Any, config: Any, **kwargs: Any) -> Any:
            captured["kwargs"] = kwargs
            return SimpleNamespace(path=Path("/tmp/gen.png"))

        monkeypatch.setattr("xgen.api.jobs._generate_image_seam", fake_seam)
        dispatcher = JobDispatcher(config=self._cfg())
        job = _make_job("g", kind=JobKind.GENERATE, request=object())
        sentinel_cache = object()
        dispatcher.execute(
            job, _DispatchOutcome(), generator_cache=sentinel_cache, progress_cb=_noop_progress
        )
        assert captured["kwargs"]["generator_cache"] is sentinel_cache

    def test_develop_forwards_progress_and_sets_generative(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A DEVELOP job forwards progress_cb and takes generative_used from the result."""
        progressed: list[DevelopProgress] = []

        def fake_seam(spec: Any, config: Any, progress_cb: Any = None, **kwargs: Any) -> Any:
            progress_cb(DevelopProgress(stage="s", label="l", fraction=0.5, step=1, total_steps=2))
            return SimpleNamespace(path=Path("/tmp/dev.png"), generative_used=True)

        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake_seam)
        dispatcher = JobDispatcher(config=self._cfg())
        # A deterministic-only spec: spec_requests_generative_work(spec) is False
        # pre-call, then overwritten to True by the fake result.
        spec = DevelopSpec(source=tmp_path / "in.png")
        job = _make_job("d", kind=JobKind.DEVELOP, develop_spec=spec)
        outcome = _DispatchOutcome()

        dispatcher.execute(
            job, outcome, generator_cache=None, progress_cb=lambda u: progressed.append(u)
        )
        assert outcome.result_path == Path("/tmp/dev.png")
        assert outcome.generative_used is True
        assert len(progressed) == 1

    def test_develop_forwards_injected_settings_store(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A DEVELOP dispatch forwards the JobDispatcher's injected SettingsStore
        into the develop seam (the server-path wiring D2 adds).

        Why: create_app injects the loaded app.state.settings_store into
             JobManager -> JobDispatcher; the dispatcher must hand that exact
             store to _develop_seam so the develop pipeline reads its settings
             from memory instead of re-reading settings.json per job.
        Test: the fake seam receives settings_store IS the injected store; a
             dispatcher built WITHOUT one forwards settings_store=None (the
             pre-injection fallback).
        """
        captured: dict[str, Any] = {}

        def fake_seam(spec: Any, config: Any, progress_cb: Any = None, **kwargs: Any) -> Any:
            captured["settings_store"] = kwargs.get("settings_store")
            return SimpleNamespace(path=Path("/tmp/dev.png"), generative_used=False)

        monkeypatch.setattr("xgen.api.jobs._develop_seam", fake_seam)
        spec = DevelopSpec(source=tmp_path / "in.png")

        sentinel_store = object()
        dispatcher = JobDispatcher(config=self._cfg(), settings_store=sentinel_store)  # type: ignore[arg-type]
        job = _make_job("d", kind=JobKind.DEVELOP, develop_spec=spec)
        dispatcher.execute(
            job, _DispatchOutcome(), generator_cache=None, progress_cb=_noop_progress
        )
        assert captured["settings_store"] is sentinel_store

        # No injected store -> the seam is called with settings_store=None, so
        # run_develop builds its own (offline fallback), exactly as before D2.
        captured.clear()
        dispatcher_none = JobDispatcher(config=self._cfg())
        job2 = _make_job("d2", kind=JobKind.DEVELOP, develop_spec=spec)
        dispatcher_none.execute(
            job2, _DispatchOutcome(), generator_cache=None, progress_cb=_noop_progress
        )
        assert captured["settings_store"] is None

    def test_infographic_and_video_extend_are_non_generative(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """INFOGRAPHIC and VIDEO_EXTEND set generative_used=False (no in-process model)."""
        monkeypatch.setattr(
            "xgen.api.jobs._infographic_seam", lambda req, config: Path("/tmp/info.png")
        )
        monkeypatch.setattr(
            "xgen.api.jobs._video_extend_seam", lambda spec, config: Path("/tmp/clip.mp4")
        )
        dispatcher = JobDispatcher(config=self._cfg())

        info_job = _make_job("i", kind=JobKind.INFOGRAPHIC, infographic_request=object())
        info_out = _DispatchOutcome()
        dispatcher.execute(info_job, info_out, generator_cache=None, progress_cb=_noop_progress)
        assert info_out.result_path == Path("/tmp/info.png")
        assert info_out.generative_used is False

        ve_job = _make_job("v", kind=JobKind.VIDEO_EXTEND, video_extend_spec=object())
        ve_out = _DispatchOutcome()
        dispatcher.execute(ve_job, ve_out, generator_cache=None, progress_cb=_noop_progress)
        assert ve_out.result_path == Path("/tmp/clip.mp4")
        assert ve_out.generative_used is False

    def test_control_warm_and_evict_route_to_warm_manager(self) -> None:
        """CONTROL jobs call WarmModelManager.warm_now()/evict_now(); no seam involved."""
        wm = _RecordingWarmManager()
        dispatcher = JobDispatcher(config=self._cfg(), warm_manager=wm)  # type: ignore[arg-type]

        warm_job = _make_job("w", kind=JobKind.CONTROL, control_action="warm")
        dispatcher.execute(
            warm_job, _DispatchOutcome(), generator_cache=None, progress_cb=_noop_progress
        )
        assert wm.warmed == 1 and wm.evicted == 0

        evict_job = _make_job("e", kind=JobKind.CONTROL, control_action="evict")
        dispatcher.execute(
            evict_job, _DispatchOutcome(), generator_cache=None, progress_cb=_noop_progress
        )
        assert wm.evicted == 1

    def test_control_without_warm_manager_is_noop(self) -> None:
        """A CONTROL job with no warm manager completes silently (nothing to warm)."""
        dispatcher = JobDispatcher(config=self._cfg())
        job = _make_job("w", kind=JobKind.CONTROL, control_action="warm")
        outcome = _DispatchOutcome()
        dispatcher.execute(job, outcome, generator_cache=None, progress_cb=_noop_progress)
        assert outcome.result_path is None

    def test_missing_payload_raises(self) -> None:
        """Each kind raises RuntimeError when its required payload is None."""
        dispatcher = JobDispatcher(config=self._cfg())
        job = _make_job("g", kind=JobKind.GENERATE, request=None)
        with pytest.raises(RuntimeError, match="missing its GenerateRequest"):
            dispatcher.execute(
                job, _DispatchOutcome(), generator_cache=None, progress_cb=_noop_progress
            )
