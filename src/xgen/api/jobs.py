"""Thread-safe job queue and single-worker execution for image generation.

Why: A single background worker serialises generations to respect MemoryGuard
     / MLX memory limits on Apple Silicon — two concurrent generations in the
     same process would OOM. The queue ensures fairness (FIFO) and prevents
     concurrent weight loads. RAW-develop jobs (generative removal calls FLUX
     Fill/Kontext) and style-apply jobs (FLUX Kontext, via xgen.styles.apply)
     share the exact same memory constraint, so they ALL flow through the SAME
     queue and worker rather than a second one — the single-worker invariant
     covers all three job kinds.
What: JobStatus StrEnum: queued -> running -> succeeded/failed.
     JobKind StrEnum: generate | develop | style — discriminates which seam the
     worker calls and which request payload a Job carries.
     Job dataclass: id, status, kind, prompt, model, created_at, request OR
     develop_spec OR style_request (exactly one is non-None per kind),
     result_path, error, timestamps,
     progress (float, 0.0-1.0) plus stage/stage_label/step/total_steps — real
     stage-aware generation progress for a running develop job (see
     report_progress, DevelopProgress in xgen.develop.pipeline, and
     _StepProgressCallback in xgen.generators.image). style jobs do not
     report step-level progress (mirrors GENERATE jobs — see _style_seam).
     interim_result_path — set (DEVELOP jobs only) once run_develop's
     deterministic-ops-only preview is ready, WHILE the job is still
     RUNNING (see xgen.develop.pipeline._emit_interim); GET
     /v1/jobs/{id}/result?interim=1 serves it.
     _generate_image_seam / _develop_seam / _style_seam: module-level functions
     (monkeypatch targets for tests).
     JobManager: thread-safe job store + queue.Queue + single daemon worker thread.
     submit() enqueues a generate job; submit_develop() enqueues a develop job;
     submit_style() enqueues a style-apply job; all three return a job_id and
     share one FIFO queue/worker.
     get() returns the Job or None for unknown IDs.
     report_progress() updates a job's progress/stage fields under the lock —
     the worker wires it as a progress_cb into _develop_seam -> run_develop
     for DEVELOP jobs only.
     wait_for_job() uses threading.Event per job — no sleep loops.
Test: submit()/submit_develop()/submit_style() return a job_id; wait_for_job()
     blocks until succeeded/failed. Monkeypatching _generate_image_seam /
     _develop_seam / _style_seam allows offline testing (no mflux, no rawpy).
     Bounded history: after max_history jobs, oldest completed jobs are evicted
     regardless of kind. A fake _develop_seam that calls its progress_cb
     mid-run with a DevelopProgress demonstrates get_snapshot() reflects the
     updated progress/stage/stage_label/step/total_steps before the job
     completes.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xgen.api.schemas import GenerateRequest, InfographicRequest, StyleApplyRequest
from xgen.cloud_video.pipeline import CloudVideoSpec
from xgen.config import AppConfig
from xgen.develop.pipeline import (
    DevelopProgress,
    DevelopProgressCallback,
    DevelopResult,
    DevelopSpec,
    spec_requests_generative_work,
)
from xgen.models import ImageResult
from xgen.settings_store import SettingsStore
from xgen.video_extend.pipeline import VideoExtendSpec
from xgen.warm_manager import WarmModelManager

if TYPE_CHECKING:
    from xgen.generators.image import StepProgressCallback

logger = logging.getLogger(__name__)

#: Machine key / human label for a plain GENERATE job's per-step progress
#: markers. Mirrors run_develop's stage table (see DevelopProgress) so the API
#: exposes generate progress through the exact same job fields as develop —
#: there is no parallel progress mechanism.
_GENERATE_STAGE: str = "generating"
_GENERATE_STAGE_LABEL: str = "Generating"


def _vault_active_now() -> bool:
    """Return whether the private vault is unlocked right now (submit time).

    Why: The Job dataclass tags itself with this at construction (via
         default_factory) so every submit_* path is covered uniformly without
         duplicating the check. Lazy import avoids a jobs<->vault import concern
         and keeps this offline-safe.
    What: Returns xgen.vault.is_unlocked().
    Test: False by default; True while a (mocked) vault is unlocked (see
         tests/test_jobs.py).
    """
    from xgen import vault  # noqa: PLC0415 - lazy: keep import light + cycle-safe

    return vault.is_unlocked()


#: queue.get() timeout for the worker loop's idle poll — see _worker_loop.
#: Bounds how long a JUST-turned-idle warm hold can survive past
#: settings.idle_ttl_seconds before maybe_idle_evict() next gets a chance to
#: check it (worst case: this tick length). 10s is inside the 5-15s target
#: the warm-manager design calls for: responsive enough that an idle warm
#: hold doesn't linger noticeably past its TTL, without busy-polling.
_WORKER_POLL_TICK_SECONDS: float = 10.0

#: Control actions a JobKind.CONTROL job's control_action field may carry —
#: see JobManager.submit_warm_now / submit_evict_now.
_CONTROL_ACTION_WARM: str = "warm"
_CONTROL_ACTION_EVICT: str = "evict"


class JobStatus(StrEnum):
    """Lifecycle states for a generation job.

    Why: StrEnum lets status values be compared as strings and serialised
         by Pydantic without an extra .value call.
    What: queued -> running -> succeeded or failed.
    Test: assert JobStatus.QUEUED == "queued"; assert JobStatus.SUCCEEDED == "succeeded".
    """

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobKind(StrEnum):
    """Discriminates what a Job carries and which worker seam handles it.

    Why: Generalises JobManager to run image-generation, RAW-develop, and
         style-apply jobs through the same single-worker queue without
         parallel managers (which would defeat the single-worker
         memory-safety invariant the queue exists to enforce). CONTROL
         extends this to the warm-manager's warm-now/evict-now actions,
         which likewise must run on the worker thread (see
         xgen.warm_manager's module docstring) rather than being invoked
         directly from a FastAPI request thread.
    What: GENERATE -> Job.request is set, worker calls _generate_image_seam.
         DEVELOP -> Job.develop_spec is set, worker calls _develop_seam.
         STYLE -> Job.style_request is set, worker calls _style_seam.
         CONTROL -> Job.control_action is set ("warm" or "evict"), worker
         calls the matching WarmModelManager method directly (no seam — there
         is no external dependency to mock here).
    Test: assert JobKind.GENERATE == "generate"; assert JobKind.DEVELOP == "develop";
         assert JobKind.STYLE == "style"; assert JobKind.CONTROL == "control".
    """

    GENERATE = "generate"
    DEVELOP = "develop"
    STYLE = "style"
    INFOGRAPHIC = "infographic"
    VIDEO_EXTEND = "video_extend"
    CLOUD_VIDEO = "cloud_video"
    CONTROL = "control"


@dataclass
class Job:
    """Mutable state record for one job (image generation or RAW develop).

    Why: Centralises all per-job state so the worker and API routes share the
         same object rather than duplicating fields across two stores. A single
         dataclass (with a `kind` discriminator) keeps the queue/worker/eviction
         logic shared between generate, develop, and style jobs instead of
         forking it.
    What: Fields are mutated in-place by the worker under JobManager._lock.
         Exactly one of `request` (kind=GENERATE) / `develop_spec`
         (kind=DEVELOP) / `style_request` (kind=STYLE) is non-None, matching
         how submit()/submit_develop()/submit_style() construct the job.
         result_path is set to the saved output path on
         success. interim_result_path is set (DEVELOP jobs only, via
         report_progress — see its docstring) once run_develop's
         deterministic-ops-only preview is ready, WHILE the job is still
         RUNNING — a fast partial result the caller can serve back before the
         slow generative stage(s) finish (see
         xgen.develop.pipeline._emit_interim); it is also appended to
         cleanup_paths so the scratch file it points at is deleted once the
         job reaches a terminal state, exactly like any other job-input
         intermediate. cleanup_paths lists input-side intermediates (e.g. a
         POST /v1/develop or POST /v1/style/apply multipart upload's on-disk
         copy) that are safe to
         delete once the job reaches a terminal state — NEVER the job's own
         result_path, which the caller still needs to download. _event is
         set() when the job reaches a terminal state (succeeded/failed) so
         wait_for_job() can block without a sleep loop. progress is a float in
         [0.0, 1.0], and stage/stage_label/step/total_steps carry the
         matching machine key / human label / 1-based diffusion step (or
         None) — all five updated together by report_progress() while a
         develop job's ops run (deterministic stage markers and the removal /
         ai_enhance generative passes) — see _worker_loop. progress stays at
         its initial 0.0 and stage/stage_label/step/total_steps stay at their
         defaults ("" / "" / None / None) for generate AND style jobs, which
         never call report_progress at all (mirrors GENERATE — see
         _style_seam's docstring for why step-level progress is out of
         scope for v1).
    Test: Instantiate with minimal fields; assert status == JobStatus.QUEUED.
         Assert _event is unset initially; set it and assert wait returns promptly.
         Assert progress == 0.0, stage == "", stage_label == "", step is None,
         and total_steps is None by default. Assert interim_result_path is
         None by default.
    """

    id: str
    status: JobStatus
    kind: JobKind
    prompt: str
    model: str
    created_at: datetime
    request: GenerateRequest | None = None
    develop_spec: DevelopSpec | None = None
    style_request: StyleApplyRequest | None = None
    infographic_request: InfographicRequest | None = None
    video_extend_spec: VideoExtendSpec | None = None
    cloud_video_spec: CloudVideoSpec | None = None
    control_action: str | None = None
    result_path: Path | None = None
    interim_result_path: Path | None = None
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    cleanup_paths: list[Path] = field(default_factory=list)
    progress: float = 0.0
    stage: str = ""
    stage_label: str = ""
    step: int | None = None
    total_steps: int | None = None
    #: True when the private vault was unlocked at submit time (see
    #: xgen.vault.is_unlocked). Set automatically at construction via
    #: default_factory so EVERY submit_* path is covered uniformly. On
    #: POST /v1/vault/lock, JobManager.purge_vault_jobs() hard-deletes every job
    #: with this flag so a vault prompt / in-vault result path can never surface
    #: via GET /v1/jobs/{id} after the vault is locked (wipe-on-lock).
    vault_active: bool = field(default_factory=lambda: _vault_active_now())
    _event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable snapshot of a Job's status fields, captured atomically under the lock.

    Why: FastAPI routes must not read mutable Job fields after the lock is released —
         the worker thread may update status, result_path, or error concurrently.
         JobSnapshot captures a consistent view of all route-relevant fields in one
         lock acquisition, preventing torn reads.
    What: Frozen dataclass (immutable after construction) carrying the subset of Job
         fields needed by GET /v1/jobs/{id} and GET /v1/jobs/{id}/result. Callers
         check result_path.exists() outside the lock to avoid holding it during IO.
         progress/stage/stage_label/step/total_steps mirror the matching Job
         fields (see Job's docstring) — real stage-aware generation progress
         for develop jobs, at their defaults (0.0 / "" / "" / None / None)
         otherwise. interim_result_path mirrors Job.interim_result_path —
         non-None once a running develop job's deterministic-ops-only
         preview is ready; callers check .exists() outside the lock, same as
         result_path.
    Test: JobManager.get_snapshot(id) on a succeeded job returns status==SUCCEEDED
         and result_path matching the PNG written by the fake seam. A running
         develop job whose seam called report_progress(job_id, DevelopProgress(
         stage="enhance", label="Enhancing", fraction=0.4, step=2, total_steps=5))
         returns progress == 0.4, stage == "enhance", stage_label == "Enhancing",
         step == 2, total_steps == 5. A develop job whose seam reported an
         interim result returns interim_result_path matching that path.
    """

    id: str
    status: JobStatus
    kind: JobKind
    error: str | None
    created_at: datetime
    model: str
    prompt: str
    result_path: Path | None
    interim_result_path: Path | None
    progress: float
    stage: str
    stage_label: str
    step: int | None
    total_steps: int | None


def _generate_image_seam(
    req: GenerateRequest,
    config: AppConfig,
    generator_cache: Any = None,
    progress_cb: StepProgressCallback | None = None,
) -> ImageResult:
    """Resolve the request's provider and dispatch generation — the test seam.

    Why: Isolating the actual generation call here lets tests replace this
         function with a fake that writes a tiny PNG, without loading mflux or
         hitting the network. Routing through the provider registry (rather than
         calling generate_image directly) is what makes provider="fireworks"
         work with no change to the queue/worker: the provider is resolved BEFORE
         any local dispatch, so a cloud request never touches the MLX path.
    What: Resolves req.provider via xgen.providers.resolve_provider and calls
         provider.generate(req, config, generator_cache, progress_cb). The
         local (MLX) provider forwards into the existing generate_image() ->
         _dispatch_image chain unchanged (and honours generator_cache AND
         progress_cb — the latter drives the running job's real per-step
         progress bar); the cloud providers perform a single REST call and
         ignore both generator_cache and progress_cb (no observable diffusion
         steps). Both return the same ImageResult shape, so downstream consumers
         are provider-agnostic. Provider modules are imported lazily so
         mflux/httpx stay out of the import path for callers that never generate.
    Test: Monkeypatch xgen.api.jobs._generate_image_seam to return a fake
         ImageResult; submit a job; assert the worker calls the monkeypatched
         version. With resolve_provider monkeypatched, a provider="fireworks"
         request routes to the Fireworks provider and a provider="local" request
         to the MLX provider (see tests/test_generate_api.py). A local job whose
         provider forwards progress_cb reports increasing progress on the job
         snapshot (see tests/test_jobs.py::TestGenerateJobProgress).
    """
    from xgen.providers.registry import resolve_provider  # noqa: PLC0415 — lazy; keeps deps out

    provider = resolve_provider(req.provider)
    return provider.generate(req, config, generator_cache=generator_cache, progress_cb=progress_cb)


def _develop_seam(
    spec: DevelopSpec,
    config: AppConfig,
    progress_cb: DevelopProgressCallback | None = None,
    generator_cache: Any = None,
    settings_store: SettingsStore | None = None,
) -> DevelopResult:
    """Thin adapter to run_develop() — the test monkeypatch target for develop jobs.

    Why: Isolating the actual pipeline call here lets tests replace this function
         with a fake that writes a tiny output file, without loading rawpy or
         mflux (generative removal routes through FLUX Fill/Kontext). progress_cb
         is forwarded so the worker can report real stage-aware progress on the
         running job without the seam itself needing any job-management
         knowledge — see _worker_loop, the only production caller. settings_store
         is forwarded so the develop pipeline reads debug_logs/default_quality/
         ai_enhance_max_long_edge from the server's ONE already-loaded
         SettingsStore (app.state.settings_store, injected into JobManager ->
         JobDispatcher) instead of re-reading settings.json from disk per job;
         None (the pre-injection default) makes run_develop build its own store
         exactly as before, so nothing changes for callers that don't inject one.
    What: Calls run_develop(spec, config, progress_cb=progress_cb,
         generator_cache=..., settings_store=settings_store) and returns its
         DevelopResult. run_develop is imported lazily so rawpy/mflux stay out of
         the import path for callers that only use the generate flow.
    Test: Monkeypatch xgen.api.jobs._develop_seam to return a fake DevelopResult;
         submit a develop job; assert the worker calls the monkeypatched version.
         A fake seam that calls progress_cb mid-run with a DevelopProgress is
         used to assert JobManager.report_progress updates the job's snapshot
         (see TestDevelopJobProgress).
    """
    from xgen.develop.pipeline import run_develop  # noqa: PLC0415 — lazy; keeps rawpy/mflux out

    return run_develop(
        spec,
        config,
        progress_cb=progress_cb,
        generator_cache=generator_cache,
        settings_store=settings_store,
    )


def _style_seam(
    req: StyleApplyRequest, config: AppConfig, generator_cache: Any = None
) -> ImageResult:
    """Thin adapter from StyleApplyRequest to apply_style() — the test monkeypatch target.

    Why: Isolating the actual apply_style() call here lets tests replace this
         function with a fake that writes a tiny PNG, without loading mflux
         (FLUX Kontext) or resolving a real style template. Mirrors
         _generate_image_seam's shape exactly — style-apply jobs do not
         report step-level progress (unlike DEVELOP jobs), the same as plain
         GENERATE jobs: Job.progress/stage/stage_label/step/total_steps stay
         at their defaults for the whole job lifetime. A future revision MAY
         wire per-step progress the same way _develop_seam does; v1 keeps
         parity with GENERATE instead since the API contract
         (JobStatusResponse) does not yet promise it for style jobs.
    What: Resolves req.template_name via find_style_template (raising
         StyleTemplateLoadError -> caught by _worker_loop's broad except,
         same as any other job failure), then calls apply_style() with
         req.source_path (which the route MUST have resolved to a concrete
         on-disk path before calling submit_style — see post_style_apply)
         and the request's instruction_override/guidance/steps/
         target_long_edge overrides. apply_style/find_style_template are
         imported lazily so mflux/mlx stay out of the import path for
         callers that only use the generate flow.
    Test: Monkeypatch xgen.api.jobs._style_seam to return a fake ImageResult;
         submit a style job; assert the worker calls the monkeypatched
         version. req.source_path is None -> raises RuntimeError (surfaced
         as a FAILED job with that error message).
    """
    from xgen.styles.apply import apply_style  # noqa: PLC0415 — lazy; keeps mflux out of test scope
    from xgen.styles.loader import find_style_template  # noqa: PLC0415

    if req.source_path is None:
        raise RuntimeError("style-apply job is missing a resolved source_path")

    template = find_style_template(req.template_name)
    if template is None:
        raise ValueError(f"Style template {req.template_name!r} not found")

    return apply_style(
        req.source_path,
        template=template,
        instruction_override=req.instruction_override,
        guidance=req.guidance,
        steps=req.steps,
        target_long_edge=req.target_long_edge,
        config=config,
        generator_cache=generator_cache,
    )


def _infographic_seam(req: InfographicRequest, config: AppConfig) -> Path:
    """Thin adapter from InfographicRequest to run_infographic() — the test monkeypatch target.

    Why: Isolating the actual pipeline call here lets tests replace this function
         with a fake that writes a tiny output file, WITHOUT hitting the network
         (OpenRouter) — mirroring the _develop_seam/_style_seam pattern exactly.
         Infographic jobs do NOT take a generator_cache: the pipeline uses no
         MLX/mflux model (content comes from OpenRouter, rendering is local), so
         there is no warm generator to reuse.
    What: Builds an InfographicSpec from the request and calls run_infographic,
         returning the output file Path. run_infographic (and its httpx/resvg-py
         deps) is imported lazily so callers that only use the generate flow
         never load them.
    Test: Monkeypatch xgen.api.jobs._infographic_seam to return a fake Path;
         submit an infographic job; assert the worker calls the monkeypatched
         version (see tests/test_infographic_api.py).
    """
    from xgen.infographic.pipeline import (  # noqa: PLC0415 — lazy; keeps httpx/resvg out
        InfographicSpec,
        run_infographic,
    )

    spec = InfographicSpec(
        prompt=req.prompt,
        format=req.format,
        width=req.width,
        height=req.height,
        model=req.model,
    )
    result = run_infographic(spec, config)
    return result.path


def _video_extend_seam(spec: VideoExtendSpec, config: AppConfig) -> Path:
    """Thin adapter to run_video_extend() — the test monkeypatch target.

    Why: Isolating the actual pipeline call here lets tests replace this
         function with a fake that writes a tiny MP4, WITHOUT loading the Wan
         venv/mlx-video or hitting OpenRouter — mirroring the
         _develop_seam/_style_seam/_infographic_seam pattern exactly.
         Video-extend jobs do NOT take a generator_cache: the continuation clip
         runs in the Wan subprocess (out of this process's MLX space), so there
         is no in-process warm generator to reuse.
    What: Calls run_video_extend(spec, config) and returns the final
          concatenated video's Path. run_video_extend (and its ffmpeg/httpx/Wan
          seams) is imported lazily so callers that only use the generate flow
          never load them.
    Test: Monkeypatch xgen.api.jobs._video_extend_seam to return a fake Path;
          submit a video-extend job; assert the worker calls the monkeypatched
          version (see tests/test_video_extend_api.py).
    """
    from xgen.video_extend.pipeline import (
        run_video_extend,  # noqa: PLC0415 — lazy; keeps ffmpeg/Wan out
    )

    result = run_video_extend(spec, config)
    return result.path


def _cloud_video_seam(spec: CloudVideoSpec, config: AppConfig) -> Path:
    """Thin adapter to run_cloud_video() — the test monkeypatch target.

    Why: Isolating the actual pipeline call here lets tests replace this
         function with a fake that writes a tiny MP4, WITHOUT hitting the cloud
         provider (httpx) — mirroring the _video_extend_seam pattern exactly.
         Cloud-video jobs do NOT take a generator_cache: the render runs entirely
         on the provider's servers (out of this process's MLX space), so there is
         no in-process warm generator to reuse.
    What: Calls run_cloud_video(spec, config) and returns the downloaded MP4's
          Path. run_cloud_video (and its httpx-importing providers) is imported
          lazily so callers that only use the generate flow never load them.
    Test: Monkeypatch xgen.api.jobs._cloud_video_seam to return a fake Path;
          submit a cloud-video job; assert the worker calls the monkeypatched
          version (see tests/test_cloud_video_api.py).
    """
    from xgen.cloud_video.pipeline import (
        run_cloud_video,  # noqa: PLC0415 — lazy; keeps httpx out
    )

    result = run_cloud_video(spec, config)
    return result.path


#: Signature of the per-job progress callback threaded from the Worker into a
#: DEVELOP dispatch (calls JobStore.report_progress under the store lock).
_ProgressCallback = Callable[[DevelopProgress], None]


def _make_generate_progress_cb(report_cb: _ProgressCallback) -> StepProgressCallback:
    """Adapt the Worker's DevelopProgress reporter into a StepProgressCallback.

    Why: A GENERATE job's real progress comes from mflux's per-diffusion-step
         InLoopCallback, surfaced to xgen as a StepProgressCallback
         (fraction, step, total_steps). The Worker's report_progress path
         speaks DevelopProgress (the shared, stage-aware progress carrier used
         by GET /v1/jobs/{id}). This bridge wraps each per-step
         (fraction, step, total_steps) in a DevelopProgress tagged with the
         "generating" stage so a plain generate job reports through the EXACT
         same Job.progress/stage/step/total_steps fields as a develop job — no
         parallel mechanism. Since each generate job produces exactly one image
         (POST /v1/generate has no multi-image count), the per-step fraction of
         that single diffusion run IS the whole-job fraction; no cross-image
         composition is needed here.
    What: Returns a StepProgressCallback that, on each call, invokes report_cb
         with DevelopProgress(stage=_GENERATE_STAGE, label=_GENERATE_STAGE_LABEL,
         fraction=fraction, step=step, total_steps=total_steps). The fraction is
         clamped downstream by JobStore.report_progress.
    Test: See tests/test_jobs.py::TestGenerateJobProgress — a fake generate seam
         that calls its progress_cb with rising fractions makes get_snapshot
         report those fractions/steps with stage=="generating".
    """

    def _step(fraction: float, step: int | None, total_steps: int | None) -> None:
        report_cb(
            DevelopProgress(
                stage=_GENERATE_STAGE,
                label=_GENERATE_STAGE_LABEL,
                fraction=fraction,
                step=step,
                total_steps=total_steps,
            )
        )

    return _step


class JobStore:
    """Thread-safe storage for Job records with bounded-history eviction.

    Why: Splitting the pure storage concern (the _jobs dict, its lock, snapshot
         reads, progress bookkeeping, and eviction) out of the queue/worker
         lets each be reasoned about and unit-tested in isolation. All
         mutation of a Job's route-visible fields flows through this one lock,
         so a FastAPI route can never observe a torn read.
    What: Owns the _jobs dict and the threading.Lock that guards it. add()
         stores a Job and evicts old completed ones over max_history. get()
         returns a Job (or None). get_snapshot() captures an immutable view
         atomically. set_running/set_succeeded/set_failed apply a single
         terminal or running transition under the lock. report_progress()
         updates a running develop job's progress/stage fields (plus the
         one-shot interim marker). purge_vault_jobs() hard-deletes every
         vault-tagged job.
    Test: add() then get() round-trips a Job; get("missing") is None; adding
         past max_history evicts the oldest terminal jobs; report_progress on
         an unknown id is a silent no-op (see tests/test_jobs.py).
    """

    def __init__(self, max_history: int) -> None:
        """Initialise an empty store with a fresh lock.

        Why: The lock and dict are created here so JobManager can share the
             very same objects (for white-box test access via manager._lock /
             manager._jobs) without a second lock that could desynchronise.
        What: Sets _max_history, an empty _jobs dict, and a threading.Lock.
        Test: JobStore(5)._jobs == {}; JobStore(5)._max_history == 5.
        """
        self._max_history: int = max_history
        self._jobs: dict[str, Job] = {}
        self._lock: threading.Lock = threading.Lock()

    @property
    def lock(self) -> threading.Lock:
        """The lock guarding _jobs (shared with the owning JobManager)."""
        return self._lock

    @property
    def jobs(self) -> dict[str, Job]:
        """The backing job dict (shared with the owning JobManager)."""
        return self._jobs

    def add(self, job: Job) -> None:
        """Store a Job under the lock and evict old completed jobs over the bound.

        Why: submit_* paths all add exactly one job then enqueue it; folding the
             lock + eviction here keeps that discipline in one place.
        What: Under _lock, inserts job by id and calls _evict_old_jobs().
        Test: After add(), get(job.id) returns it; adding past max_history drops
             the oldest terminal entries.
        """
        with self._lock:
            self._jobs[job.id] = job
            self._evict_old_jobs()

    def get(self, job_id: str) -> Job | None:
        """Return the Job for job_id, or None if unknown.

        Why: Routes return 404 when this returns None rather than raising.
        What: Acquires lock, looks up job_id in _jobs, returns Job or None.
        Test: get("nonexistent") returns None; get(added_id) returns a Job.
        """
        with self._lock:
            return self._jobs.get(job_id)

    def get_snapshot(self, job_id: str) -> JobSnapshot | None:
        """Return an immutable snapshot of the job's status fields, or None.

        Why: Routes must not read mutable Job fields after releasing the lock —
             the worker updates status/result_path/error atomically under this
             lock. Snapshotting all needed fields in a single acquisition
             guarantees consistency.
        What: Under _lock, copies the route-relevant fields into a frozen
             JobSnapshot. Callers check result_path.exists() outside the lock.
        Test: get_snapshot on a succeeded job returns status==SUCCEEDED and the
             written result_path; None for an unknown id.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return JobSnapshot(
                id=job.id,
                status=job.status,
                kind=job.kind,
                error=job.error,
                created_at=job.created_at,
                model=job.model,
                prompt=job.prompt,
                result_path=job.result_path,
                interim_result_path=job.interim_result_path,
                progress=job.progress,
                stage=job.stage,
                stage_label=job.stage_label,
                step=job.step,
                total_steps=job.total_steps,
            )

    def set_running(self, job: Job) -> None:
        """Transition a job to RUNNING under the lock, stamping started_at.

        Why: The worker moves a dequeued job to RUNNING in a single lock block
             before releasing the lock for the (long, lock-free) seam call.
        What: Under _lock, sets status=RUNNING and started_at=now.
        Test: After set_running(job), get_snapshot(job.id).status == RUNNING.
        """
        with self._lock:
            job.status = JobStatus.RUNNING
            job.started_at = datetime.now(UTC)

    def set_succeeded(self, job: Job, result_path: Path | None) -> None:
        """Transition a job to SUCCEEDED under the lock, recording result_path.

        Why: A single lock block publishes the terminal state and its output
             path together, so a route never sees SUCCEEDED without result_path.
        What: Under _lock, sets status=SUCCEEDED, result_path, finished_at=now.
        Test: After set_succeeded(job, p), get_snapshot(job.id).result_path == p.
        """
        with self._lock:
            job.status = JobStatus.SUCCEEDED
            job.result_path = result_path
            job.finished_at = datetime.now(UTC)

    def set_failed(self, job: Job, error: str) -> None:
        """Transition a job to FAILED under the lock, recording the error string.

        Why: Mirrors set_succeeded for the failure path so the worker's except
             branch stays a one-liner and lock discipline lives here.
        What: Under _lock, sets status=FAILED, error, finished_at=now.
        Test: After set_failed(job, "boom"), get_snapshot(job.id).error == "boom".
        """
        with self._lock:
            job.status = JobStatus.FAILED
            job.error = error
            job.finished_at = datetime.now(UTC)

    def report_progress(self, job_id: str, update: DevelopProgress) -> None:
        """Update a running develop job's progress/stage fields under the lock.

        Why: The develop worker's progress_cb is the only writer of
             Job.progress/stage/stage_label/step/total_steps after creation;
             routing every write through the same lock get_snapshot() reads
             under prevents a torn read where a route sees a partially-updated
             Job.
        What: Under _lock, looks up job_id; when found, clamps update.fraction
             to [0.0, 1.0] and assigns progress/stage/stage_label/step/
             total_steps in one atomic update. When update.interim_result_path
             is set (the one-per-run "interim" marker — see
             xgen.develop.pipeline._emit_interim), ALSO sets
             job.interim_result_path and appends it to job.cleanup_paths
             (idempotent) so the scratch file is deleted at terminal state.
             Silently a no-op when job_id is unknown (evicted or a stale
             progress_cb closure).
        Test: A develop job whose fake seam calls report_progress mid-run with a
             DevelopProgress reflects those fields in get_snapshot before it
             completes. report_progress("unknown-id", ...) is a silent no-op. A
             fraction of 1.5 clamps to 1.0; -0.5 clamps to 0.0. An interim
             marker sets interim_result_path and appends the path exactly once.
        """
        clamped = max(0.0, min(1.0, update.fraction))
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.progress = clamped
                job.stage = update.stage
                job.stage_label = update.label
                job.step = update.step
                job.total_steps = update.total_steps
                if update.interim_result_path is not None:
                    job.interim_result_path = update.interim_result_path
                    if update.interim_result_path not in job.cleanup_paths:
                        job.cleanup_paths.append(update.interim_result_path)

    def purge_vault_jobs(self) -> int:
        """Hard-delete every job tagged vault_active; return how many were removed.

        Why: On POST /v1/vault/lock the private space closes. Any job submitted
             while the vault was open may hold a vault prompt or in-vault result
             path in memory; deleting those entries before detaching guarantees
             GET /v1/jobs/{id} can never surface vault content after lock
             (wipe-on-lock). Closed unconditionally regardless of job status.
        What: Under _lock, collects all job ids whose Job.vault_active is True
             and deletes them from _jobs. Returns the count deleted.
        Test: a job submitted while the vault was unlocked is gone after
             purge_vault_jobs(); a normal (vault_active=False) job survives.
        """
        with self._lock:
            vault_ids = [jid for jid, job in self._jobs.items() if job.vault_active]
            for jid in vault_ids:
                del self._jobs[jid]
            return len(vault_ids)

    def _evict_old_jobs(self) -> None:
        """Remove oldest completed jobs when the store exceeds max_history.

        Why: Prevents unbounded memory growth in long-running server sessions.
        What: Called under _lock from add(). Removes the oldest SUCCEEDED or
             FAILED jobs (by created_at) until the count of COMPLETED jobs fits
             within max_history. QUEUED and RUNNING jobs are never evicted, so
             the total store count may briefly exceed max_history while many
             jobs are in-flight (the bound applies to completed entries only).
        Test: Add max_history + 1 terminal jobs; assert len(jobs) <= max_history.
        """
        if len(self._jobs) <= self._max_history:
            return
        terminal = [
            j for j in self._jobs.values() if j.status in (JobStatus.SUCCEEDED, JobStatus.FAILED)
        ]
        terminal.sort(key=lambda j: j.created_at)
        to_evict = len(self._jobs) - self._max_history
        for job in terminal[:to_evict]:
            del self._jobs[job.id]


@dataclass
class _DispatchOutcome:
    """Mutable out-param for JobDispatcher.execute — result path + generative flag.

    Why: The worker needs the "did this job use a generative model" signal even
         when the seam raises (it gates WarmModelManager.note_activity in the
         finally block). Passing this box in — mutated at the exact points the
         original monolithic loop assigned its local — preserves that
         signal-at-raise-time behaviour byte-for-byte.
    What: result_path is the job's output path (None for CONTROL / on failure).
         generative_used defaults True (the pre-branch default) and is
         overwritten per kind exactly as the original loop did.
    Test: On a raising infographic seam, generative_used is whatever execute set
         before the raise (False), matching the pre-refactor loop.
    """

    result_path: Path | None = None
    generative_used: bool = True


class JobDispatcher:
    """Maps a Job to its seam call — the per-kind dispatch of the worker loop.

    Why: Isolating "which seam handles which JobKind" from the thread/queue
         mechanics makes the dispatch mapping directly unit-testable and keeps
         the worker loop small. Constructor injection of config + warm_manager
         mirrors the project's DI/SOA house style.
    What: execute() dispatches on job.kind to the matching module-level seam
         (_generate_image_seam / _develop_seam / _style_seam / _infographic_seam
         / _video_extend_seam) or, for CONTROL, to WarmModelManager.warm_now()/
         evict_now(). It writes the result path and generative-used flag into
         the supplied _DispatchOutcome (mutated in place so the flag survives a
         seam exception, exactly as the original loop's local did). The seams
         are referenced by their bare module-global names so test monkeypatching
         of xgen.api.jobs._*_seam resolves at call time.
    Test: execute() on a GENERATE job calls _generate_image_seam and sets
         result_path; a DEVELOP job forwards progress_cb and sets
         generative_used from the DevelopResult; a CONTROL warm job calls
         WarmModelManager.warm_now() (see tests/test_jobs.py).
    """

    def __init__(
        self,
        config: AppConfig,
        warm_manager: WarmModelManager | None = None,
        settings_store: SettingsStore | None = None,
    ) -> None:
        """Store the config + optional warm manager/settings store the seams need.

        Why: config is forwarded to every seam; warm_manager backs CONTROL
             warm/evict actions (None disables them, exactly as before).
             settings_store is the server's ONE already-loaded SettingsStore
             (app.state.settings_store) forwarded into the DEVELOP seam so the
             develop pipeline reads its settings from memory instead of
             re-reading settings.json from disk per job; None (the default)
             preserves the pre-injection behaviour — run_develop then builds its
             own throwaway store exactly as before.
        What: Sets _config, _warm_manager, and _settings_store.
        Test: JobDispatcher(cfg)._warm_manager is None and
             JobDispatcher(cfg)._settings_store is None.
        """
        self._config: AppConfig = config
        self._warm_manager: WarmModelManager | None = warm_manager
        self._settings_store: SettingsStore | None = settings_store

    def execute(
        self,
        job: Job,
        outcome: _DispatchOutcome,
        *,
        generator_cache: Any = None,
        progress_cb: _ProgressCallback,
    ) -> None:
        """Run the seam for job.kind, writing result_path/generative_used to outcome.

        Why: This is the exact per-kind dispatch the monolithic _worker_loop ran
             inline, extracted verbatim. outcome is mutated (rather than
             returned) so the generative-used flag reflects the value at the
             point any seam raises — the worker reads it in its finally block.
        What: generator_cache is folded into seam_cache_kwargs (omitted entirely
             when None, so the seam call shape is byte-for-byte identical to
             pre-warm-manager code). Dispatches:
             CONTROL  -> WarmModelManager.warm_now()/evict_now() (no seam),
             DEVELOP  -> _develop_seam(spec, config, progress_cb=...,
                         settings_store=self._settings_store, **cache),
                         generative_used = spec_requests_generative_work(spec)
                         pre-call, then DevelopResult.generative_used,
             STYLE    -> _style_seam(req, config, **cache),
             INFOGRAPHIC -> _infographic_seam (generative_used=False),
             VIDEO_EXTEND -> _video_extend_seam (generative_used=False),
             CLOUD_VIDEO -> _cloud_video_seam (generative_used=False),
             GENERATE -> _generate_image_seam(req, config,
                         progress_cb=_make_generate_progress_cb(progress_cb),
                         **cache) — the bridge threads real per-step progress
                         for the local provider (cloud providers ignore it).
             Raises RuntimeError if a kind's payload is missing (same as before).
        Test: See class docstring + tests/test_jobs.py dispatch cases.
        """
        seam_cache_kwargs: dict[str, Any] = (
            {"generator_cache": generator_cache} if generator_cache is not None else {}
        )

        if job.kind == JobKind.CONTROL:
            outcome.result_path = None
            self._run_control(job)
        elif job.kind == JobKind.DEVELOP:
            if job.develop_spec is None:
                raise RuntimeError("develop job is missing its DevelopSpec")
            outcome.generative_used = spec_requests_generative_work(job.develop_spec)
            develop_result = _develop_seam(
                job.develop_spec,
                self._config,
                progress_cb=progress_cb,
                settings_store=self._settings_store,
                **seam_cache_kwargs,
            )
            outcome.result_path = develop_result.path
            outcome.generative_used = develop_result.generative_used
        elif job.kind == JobKind.STYLE:
            if job.style_request is None:
                raise RuntimeError("style job is missing its StyleApplyRequest")
            style_result = _style_seam(job.style_request, self._config, **seam_cache_kwargs)
            outcome.result_path = style_result.path
        elif job.kind == JobKind.INFOGRAPHIC:
            if job.infographic_request is None:
                raise RuntimeError("infographic job is missing its InfographicRequest")
            # Infographic jobs load NO MLX/mflux model (content via OpenRouter,
            # rendering local), so they never touch the warm hold.
            outcome.generative_used = False
            outcome.result_path = _infographic_seam(job.infographic_request, self._config)
        elif job.kind == JobKind.VIDEO_EXTEND:
            if job.video_extend_spec is None:
                raise RuntimeError("video-extend job is missing its VideoExtendSpec")
            # The continuation clip runs in the Wan subprocess (out of this
            # process's MLX space) and captioning is a network call, so this job
            # loads NO in-process MLX model — it never touches the warm hold.
            outcome.generative_used = False
            outcome.result_path = _video_extend_seam(job.video_extend_spec, self._config)
        elif job.kind == JobKind.CLOUD_VIDEO:
            if job.cloud_video_spec is None:
                raise RuntimeError("cloud-video job is missing its CloudVideoSpec")
            # The render runs entirely on the cloud provider's servers (out of
            # this process's MLX space), so this job loads NO in-process MLX
            # model — it never touches the warm hold (like INFOGRAPHIC/VIDEO_EXTEND).
            outcome.generative_used = False
            outcome.result_path = _cloud_video_seam(job.cloud_video_spec, self._config)
        else:
            if job.request is None:
                raise RuntimeError("generate job is missing its GenerateRequest")
            # Thread real per-step progress for the LOCAL provider: the bridge
            # wraps each mflux diffusion step in a DevelopProgress the store
            # reports under the same lock. Cloud providers accept and ignore
            # the callback (no observable steps), so their jobs stay at 0.0 /
            # the UI's indeterminate sweep.
            image_result = _generate_image_seam(
                job.request,
                self._config,
                progress_cb=_make_generate_progress_cb(progress_cb),
                **seam_cache_kwargs,
            )
            outcome.result_path = image_result.path

    def _run_control(self, job: Job) -> None:
        """Execute a CONTROL job's warm/evict action on the (worker) thread.

        Why: warm/evict must run on the worker thread that owns the render lock
             (see xgen.warm_manager). A no-op warm manager (None) still lets the
             job complete successfully — there is simply nothing to warm/evict.
        What: When a warm_manager is present, calls warm_now() for "warm",
             evict_now() for "evict", else raises RuntimeError for an unknown
             control_action.
        Test: A warm CONTROL job calls WarmModelManager.warm_now() exactly once.
        """
        if self._warm_manager is not None:
            if job.control_action == _CONTROL_ACTION_WARM:
                self._warm_manager.warm_now()
            elif job.control_action == _CONTROL_ACTION_EVICT:
                self._warm_manager.evict_now()
            else:
                raise RuntimeError(f"CONTROL job has unknown control_action {job.control_action!r}")


class Worker:
    """The single daemon thread that serialises all job execution.

    Why: A single background worker serialises generations to respect
         MemoryGuard / MLX limits on Apple Silicon — two concurrent generations
         in the same process would OOM. Encapsulating the thread lifecycle here
         (separate from storage and dispatch) makes the single-worker invariant
         explicit and independently testable.
    What: Owns the queue.Queue and the daemon thread. _run() loops forever with a
         TIMED queue.get so it can also service warm-model idle eviction with no
         separate timer thread. Each dequeued job: transitions to RUNNING via
         the store, dispatches via JobDispatcher, records SUCCEEDED/FAILED,
         deletes cleanup_paths, calls WarmModelManager.note_activity() for
         non-CONTROL jobs, and sets the job's Event. All collaborators
         (store, dispatcher, warm_manager, queue) are injected.
    Test: start() then submit via the store+queue; the job reaches a terminal
         state and its Event fires (exercised via JobManager in the suite).
    """

    def __init__(
        self,
        *,
        job_queue: queue.Queue[str],
        store: JobStore,
        dispatcher: JobDispatcher,
        warm_manager: WarmModelManager | None,
        poll_tick_seconds: float = _WORKER_POLL_TICK_SECONDS,
    ) -> None:
        """Wire the injected collaborators and build the (unstarted) daemon thread.

        Why: Constructor injection mirrors WarmModelManager/MFluxImageGenerator
             house style; the thread is built but NOT started here so the owner
             controls startup ordering.
        What: Stores queue/store/dispatcher/warm_manager/poll tick and creates
             the daemon Thread targeting _run (named "xgen-api-worker").
        Test: Worker(...).is_alive() is False before start(), True after.
        """
        self._queue: queue.Queue[str] = job_queue
        self._store: JobStore = store
        self._dispatcher: JobDispatcher = dispatcher
        self._warm_manager: WarmModelManager | None = warm_manager
        self._poll_tick_seconds: float = poll_tick_seconds
        self._thread: threading.Thread = threading.Thread(
            target=self._run,
            name="xgen-api-worker",
            daemon=True,
        )

    def start(self) -> None:
        """Start the daemon worker thread."""
        self._thread.start()

    def is_alive(self) -> bool:
        """Return True if the background worker thread is still running.

        Why: Health endpoint exposes this so operators can detect a crashed worker.
        What: Delegates to threading.Thread.is_alive().
        Test: After start(), is_alive() is True.
        """
        return self._thread.is_alive()

    def _run(self) -> None:
        """Consume job IDs from the queue and execute them one-at-a-time.

        Why: Runs in a daemon thread so the process exits cleanly when the main
             thread exits. A TIMED queue.get (rather than blocking forever) lets
             this same loop service warm-model idle eviction with no separate
             timer thread — see xgen.warm_manager for why ALL render-lock/
             model-lifecycle operations must run on THIS thread.
        What: Loops forever; blocks on queue.get(timeout=poll tick). On a timeout
             with no job pending, gives the warm manager (if any) a chance to
             maybe_idle_evict(). On a real job: skips it if evicted, transitions
             to RUNNING, resolves the warm manager's generator_cache (or None),
             dispatches via JobDispatcher into a _DispatchOutcome, records
             SUCCEEDED/FAILED, deletes cleanup_paths (best-effort; never the
             result_path), calls note_activity(generative=outcome.generative_used)
             for every NON-control job (even on failure — a failed job may still
             have loaded its model), and sets the job's Event. All job kinds
             share this one loop/thread, so no two generative jobs run
             concurrently.
        Test: Exercised via submit*/wait_for_job with monkeypatched seams and a
             fake WarmModelManager across the suite.
        """
        if self._warm_manager is not None:
            self._warm_manager.bind_worker_thread()

        while True:
            try:
                job_id = self._queue.get(timeout=self._poll_tick_seconds)
            except queue.Empty:
                if self._warm_manager is not None:
                    self._warm_manager.maybe_idle_evict()
                continue

            job = self._store.get(job_id)
            if job is None:
                self._queue.task_done()
                continue  # job was evicted before we got to it

            self._store.set_running(job)

            generator_cache = (
                self._warm_manager.generator_cache() if self._warm_manager is not None else None
            )

            # job_id (not job) is captured — report_progress re-looks-up the job
            # by id under the store lock on every call, so this closure stays
            # correct even if the Job object were ever replaced.
            def _report_progress(update: DevelopProgress, _job_id: str = job_id) -> None:
                self._store.report_progress(_job_id, update)

            # generative_used defaults True (the pre-branch default); the
            # dispatcher overwrites it at the same points the original loop did,
            # so the value read below in `finally` matches pre-refactor even
            # when the seam raises.
            outcome = _DispatchOutcome()
            try:
                self._dispatcher.execute(
                    job,
                    outcome,
                    generator_cache=generator_cache,
                    progress_cb=_report_progress,
                )
                self._store.set_succeeded(job, outcome.result_path)
            except Exception as exc:  # noqa: BLE001 — worker must not die on job failure
                self._store.set_failed(job, str(exc))
            finally:
                for cleanup_path in job.cleanup_paths:
                    try:
                        cleanup_path.unlink(missing_ok=True)
                    except OSError as cleanup_exc:
                        logger.warning(
                            "Failed to remove job cleanup path %s: %s",
                            cleanup_path,
                            cleanup_exc,
                        )
                if job.kind != JobKind.CONTROL and self._warm_manager is not None:
                    try:
                        self._warm_manager.note_activity(generative=outcome.generative_used)
                    except Exception:  # noqa: BLE001 - warm-hold bookkeeping must never fail a job
                        logger.warning("WarmModelManager.note_activity() failed", exc_info=True)
                job._event.set()
                self._queue.task_done()


class JobManager:
    """Thread-safe job facade composing JobStore + JobDispatcher + Worker.

    Why: Manages the full lifecycle of image generation jobs — submission,
         serialised execution, result storage, and bounded history eviction —
         without exposing threading primitives to the FastAPI routes. The
         responsibilities are split into a JobStore (storage/eviction), a
         JobDispatcher (per-kind seam mapping), and a Worker (the daemon
         thread); JobManager is the thin facade that wires them together and
         preserves the public API those collaborators back.
    What: Constructs the three collaborators and starts the Worker. submit*()
         build a Job, hand it to the store, and enqueue its id. get()/
         get_snapshot()/report_progress()/purge_vault_jobs() delegate to the
         store; wait_for_job() blocks on the Job's Event; is_worker_alive()
         delegates to the Worker. _lock and _jobs alias the store's lock and
         dict so existing white-box tests (with manager._lock: manager._jobs[..])
         keep working.
    Test: Create manager; submit a job with monkeypatched seam; wait_for_job()
         returns succeeded within 1s. Submit more than max_history jobs; assert
         eviction runs.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        max_history: int = 100,
        warm_manager: WarmModelManager | None = None,
        settings_store: SettingsStore | None = None,
    ) -> None:
        """Initialise the collaborators and start the background worker thread.

        Why: Starting the worker at construction time means routes never need to
             worry about whether the worker is running — it always is.
        What: Builds a JobStore (bounded by max_history), a shared queue.Queue,
             a JobDispatcher (config + warm_manager + settings_store), and a
             Worker over them, then starts the Worker. warm_manager is the opt-in
             server-only warm-model manager (see xgen.warm_manager) — when
             provided, the worker thread binds itself to it, routes dispatch
             through its GeneratorCache, calls note_activity() after every job,
             and services warm/evict control jobs. settings_store is the
             server's ONE already-loaded SettingsStore (app.state.settings_store)
             — forwarded through the dispatcher into the develop pipeline so it
             reads its settings from memory rather than re-reading settings.json
             from disk per develop job. Both default to None, which preserves the
             pre-injection behaviour exactly (the develop pipeline then builds
             its own throwaway store, as before). _lock and _jobs alias the
             store's internals for white-box test access.
        Test: Construct JobManager(); assert is_worker_alive() is True. Construct
             JobManager(warm_manager=wm); assert wm.bind_worker_thread was
             effectively called (wm._worker_thread_id is not None) shortly after.
        """
        self._config: AppConfig = config or AppConfig()
        self._max_history: int = max_history
        self._warm_manager: WarmModelManager | None = warm_manager
        self._settings_store: SettingsStore | None = settings_store
        self._store: JobStore = JobStore(max_history=max_history)
        self._queue: queue.Queue[str] = queue.Queue()
        self._dispatcher: JobDispatcher = JobDispatcher(
            config=self._config, warm_manager=warm_manager, settings_store=settings_store
        )
        self._worker: Worker = Worker(
            job_queue=self._queue,
            store=self._store,
            dispatcher=self._dispatcher,
            warm_manager=warm_manager,
        )
        # Alias the store's lock + dict so existing white-box tests that do
        # `with manager._lock: manager._jobs[id] = job` operate on the very same
        # objects the store reads under. These are shared references, never
        # reassigned, so mutation through either name is seen by both.
        self._lock: threading.Lock = self._store.lock
        self._jobs: dict[str, Job] = self._store.jobs
        self._worker.start()

    def submit(self, req: GenerateRequest, cleanup_paths: list[Path] | None = None) -> str:
        """Create a generate job, store it, enqueue it, and return the job_id.

        Why: Immediate return of job_id lets the HTTP caller poll for status
             instead of blocking the HTTP connection during generation (which can
             take 30+ seconds for large images on Apple Silicon).
        What: Generates a UUID job_id; creates a Job in QUEUED state (kind=GENERATE,
             storing the full request); stores it under the lock; enqueues job_id
             for the worker; evicts old jobs when over limit. Returns the new job_id.
             cleanup_paths (e.g. an uploaded img2img source's on-disk copy from the
             multipart /v1/generate route) are deleted by the worker once the job
             reaches a terminal state — same mechanism as submit_develop().
        Test: submit(req) returns a non-empty string; get(returned_id) returns a Job.
             Passing cleanup_paths results in those files being removed once the
             job finishes.
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.GENERATE,
            prompt=req.prompt,
            model=req.model,
            created_at=datetime.now(UTC),
            request=req,
            cleanup_paths=list(cleanup_paths) if cleanup_paths else [],
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def submit_develop(self, spec: DevelopSpec, cleanup_paths: list[Path] | None = None) -> str:
        """Create a RAW-develop job, store it, enqueue it, and return the job_id.

        Why: Mirrors submit() for the develop pipeline. Enqueuing onto the SAME
             queue/worker as generate jobs (rather than a second queue) preserves
             the single-worker memory-safety invariant — a develop job's
             generative-removal step and an image-generation job must never run
             concurrently in the same MLX process.
        What: Generates a UUID job_id; creates a Job in QUEUED state
             (kind=DEVELOP, storing the full spec); stores it under the lock;
             enqueues job_id for the worker; evicts old jobs when over limit.
             prompt/model are set to descriptive values (source filename /
             "develop") since DevelopSpec has no prompt of its own.
             cleanup_paths (e.g. a POST /v1/develop multipart upload's on-disk
             copy) are deleted by the worker once the job reaches a terminal
             state (succeeded or failed) — see _worker_loop.
        Test: submit_develop(spec) returns a non-empty string; get(id) returns a
             Job with kind == JobKind.DEVELOP. Passing cleanup_paths results in
             those files being removed once the job finishes (see
             tests/test_develop_api.py).
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.DEVELOP,
            prompt=str(spec.source),
            model="develop",
            created_at=datetime.now(UTC),
            develop_spec=spec,
            cleanup_paths=list(cleanup_paths) if cleanup_paths else [],
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def submit_style(self, req: StyleApplyRequest, cleanup_paths: list[Path] | None = None) -> str:
        """Create a style-apply job, store it, enqueue it, and return the job_id.

        Why: Mirrors submit_develop() for the "Apply Style" feature. Enqueuing
             onto the SAME queue/worker as generate/develop jobs (rather than
             a second queue) preserves the single-worker memory-safety
             invariant — a style-apply job's FLUX Kontext dispatch and an
             image-generation or RAW-develop job must never run concurrently
             in the same MLX process.
        What: Generates a UUID job_id; creates a Job in QUEUED state
             (kind=STYLE, storing the full request — req.source_path MUST
             already be resolved to a concrete on-disk path by the caller,
             see post_style_apply); stores it under the lock; enqueues
             job_id for the worker; evicts old jobs when over limit.
             prompt/model are set to descriptive values (template_name /
             "style") since StyleApplyRequest has no free-text prompt of its
             own. cleanup_paths (e.g. a POST /v1/style/apply multipart
             upload's on-disk copy) are deleted by the worker once the job
             reaches a terminal state (succeeded or failed) — see
             _worker_loop.
        Test: submit_style(req) returns a non-empty string; get(id) returns a
             Job with kind == JobKind.STYLE. Passing cleanup_paths results in
             those files being removed once the job finishes.
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.STYLE,
            prompt=req.template_name,
            model="style",
            created_at=datetime.now(UTC),
            style_request=req,
            cleanup_paths=list(cleanup_paths) if cleanup_paths else [],
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def submit_infographic(self, req: InfographicRequest) -> str:
        """Create an infographic job, store it, enqueue it, and return the job_id.

        Why: Mirrors submit()/submit_develop()/submit_style(). Enqueuing onto the
             SAME queue/worker preserves the single-worker invariant — although an
             infographic job uses NO MLX model itself, it must still not run
             concurrently with a generate/develop/style job, both to keep the
             worker model simple and because an SVG rasterisation is CPU work best
             serialised with GPU renders on this machine.
        What: Generates a UUID job_id; creates a Job in QUEUED state
             (kind=INFOGRAPHIC, storing the full request); stores it under the
             lock; enqueues job_id for the worker; evicts old jobs when over
             limit. prompt is the request prompt; model is a descriptive
             "infographic" (the request carries the real OpenRouter slug).
        Test: submit_infographic(req) returns a non-empty string; get(id) returns
             a Job with kind == JobKind.INFOGRAPHIC (see tests/test_infographic_api.py).
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.INFOGRAPHIC,
            prompt=req.prompt,
            model="infographic",
            created_at=datetime.now(UTC),
            infographic_request=req,
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def submit_video_extend(
        self, spec: VideoExtendSpec, cleanup_paths: list[Path] | None = None
    ) -> str:
        """Create a video-extend job, store it, enqueue it, and return the job_id.

        Why: Mirrors submit_develop()/submit_style(). Enqueuing onto the SAME
             queue/worker preserves the single-worker memory-safety invariant —
             the continuation clip's Wan I2V generation must not run concurrently
             with an in-process generate/develop/style job (both contend for the
             machine's GPU/RAM, even though Wan runs in a subprocess).
        What: Generates a UUID job_id; creates a Job in QUEUED state
             (kind=VIDEO_EXTEND, storing the full spec); stores it under the
             lock; enqueues job_id for the worker; evicts old jobs when over
             limit. prompt/model are set to descriptive values (source filename
             / "video_extend") since VideoExtendSpec has no free-text prompt of
             its own when captioning is used. cleanup_paths (e.g. a POST
             /v1/video/extend multipart upload's on-disk copy) are deleted by
             the worker once the job reaches a terminal state — see
             _worker_loop.
        Test: submit_video_extend(spec) returns a non-empty string; get(id)
             returns a Job with kind == JobKind.VIDEO_EXTEND. Passing
             cleanup_paths results in those files being removed once the job
             finishes (see tests/test_video_extend_api.py).
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.VIDEO_EXTEND,
            prompt=str(spec.source),
            model="video_extend",
            created_at=datetime.now(UTC),
            video_extend_spec=spec,
            cleanup_paths=list(cleanup_paths) if cleanup_paths else [],
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def submit_cloud_video(self, spec: CloudVideoSpec) -> str:
        """Create a cloud-video job, store it, enqueue it, and return the job_id.

        Why: Mirrors submit_infographic()/submit_video_extend(). Enqueuing onto
             the SAME queue/worker preserves the single-worker invariant —
             although a cloud-video job uses NO in-process MLX model (the render
             runs on the provider's servers), it still shares the one worker, so a
             long cloud video job may block other jobs for its duration. That is
             an accepted tradeoff, consistent with video-extend. No cleanup_paths:
             a cloud-video request is JSON-only (a text prompt) with no uploaded
             input file to delete.
        What: Generates a UUID job_id; creates a Job in QUEUED state
             (kind=CLOUD_VIDEO, storing the full spec); stores it under the lock;
             enqueues job_id for the worker; evicts old jobs when over limit.
             prompt is the request prompt; model is the provider-facing model slug.
        Test: submit_cloud_video(spec) returns a non-empty string; get(id) returns
             a Job with kind == JobKind.CLOUD_VIDEO (see tests/test_cloud_video_api.py).
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.CLOUD_VIDEO,
            prompt=spec.prompt,
            model=spec.model,
            created_at=datetime.now(UTC),
            cloud_video_spec=spec,
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def _submit_control(self, action: str) -> str:
        """Create and enqueue a CONTROL job carrying `action`; return its job_id.

        Why: warm/evict must run on the worker thread (see xgen.warm_manager) —
             routing them through the same queue/job machinery as every other
             job kind is the one mechanism already available for handing work
             to that thread, rather than inventing a second cross-thread
             signalling primitive.
        What: Shared by submit_warm_now/submit_evict_now. Builds a Job with
             kind=CONTROL and control_action=action, stores and enqueues it
             exactly like submit()/submit_develop()/submit_style().
        Test: See submit_warm_now/submit_evict_now.
        """
        job_id = str(uuid.uuid4())
        job = Job(
            id=job_id,
            status=JobStatus.QUEUED,
            kind=JobKind.CONTROL,
            prompt=action,
            model="control",
            created_at=datetime.now(UTC),
            control_action=action,
        )
        self._store.add(job)
        self._queue.put(job_id)
        return job_id

    def submit_warm_now(self) -> str:
        """Enqueue a CONTROL job that calls WarmModelManager.warm_now() on the worker thread.

        Why: Backs POST /v1/models/warm — lets a caller proactively warm up
             before a burst of renders.
        What: See _submit_control. A no-op warm manager (warm_manager=None at
             JobManager construction) still enqueues and completes the job
             successfully — there is simply nothing to warm.
        Test: submit_warm_now() returns a job_id; wait_for_job() on it reaches
             SUCCEEDED; the injected WarmModelManager's warm_now() was called
             exactly once (see tests/test_warm_manager.py's JobManager
             integration cases).
        """
        return self._submit_control(_CONTROL_ACTION_WARM)

    def submit_evict_now(self) -> str:
        """Enqueue a CONTROL job that calls WarmModelManager.evict_now() on the worker thread.

        Why: Backs POST /v1/models/evict ("Free now") and the keep_warm=False
             settings-update path (see xgen.api.app).
        What: See _submit_control / submit_warm_now.
        Test: submit_evict_now() returns a job_id; wait_for_job() on it reaches
             SUCCEEDED; the injected WarmModelManager's evict_now() was called
             exactly once.
        """
        return self._submit_control(_CONTROL_ACTION_EVICT)

    def get(self, job_id: str) -> Job | None:
        """Return the Job for the given ID, or None if unknown.

        Why: Routes return 404 when this returns None rather than raising.
        What: Delegates to JobStore.get (lock-guarded lookup).
        Test: get("nonexistent") returns None. get(submitted_id) returns a Job.
        """
        return self._store.get(job_id)

    def get_snapshot(self, job_id: str) -> JobSnapshot | None:
        """Return an immutable snapshot of the job's status fields, or None if unknown.

        Why: Routes must not read mutable Job fields after releasing the lock —
             the worker updates status, result_path, and error atomically under
             the lock. Snapshotting all needed fields in one acquisition
             guarantees consistency.
        What: Delegates to JobStore.get_snapshot. The caller then checks
             result_path.exists() outside the lock (filesystem IO must not
             block the critical section).
        Test: Submit and succeed a job; get_snapshot() returns status==SUCCEEDED
             and result_path matching the written PNG; returns None for unknown ID.
        """
        return self._store.get_snapshot(job_id)

    def report_progress(self, job_id: str, update: DevelopProgress) -> None:
        """Update a running develop job's progress/stage fields under the lock.

        Why: The develop worker's progress_cb is the only writer of
             Job.progress/stage/stage_label/step/total_steps after job creation;
             routing every write through the same lock get_snapshot() reads
             under prevents a torn read where a route sees a partially-updated
             Job.
        What: Delegates to JobStore.report_progress, which clamps
             update.fraction to [0.0, 1.0], assigns the progress/stage fields
             atomically, handles the one-shot interim marker, and is a silent
             no-op for an unknown job_id.
        Test: A develop job whose fake seam calls report_progress mid-run
             reflects the fields in get_snapshot before it completes;
             report_progress("unknown-id", ...) is a silent no-op; a fraction of
             1.5 clamps to 1.0 and -0.5 to 0.0; an interim marker sets
             interim_result_path and appends the path exactly once.
        """
        self._store.report_progress(job_id, update)

    def wait_for_job(self, job_id: str, timeout: float = 10.0) -> Job | None:
        """Block until the job reaches a terminal state or timeout expires.

        Why: Tests use this for deterministic synchronisation without sleep loops —
             the threading.Event fires as soon as the worker finishes the job.
        What: Looks up the job's _event under the lock, then waits on it with the
             given timeout. Returns the current Job state after the event fires or
             the timeout expires (caller checks status).
        Test: submit a job; call wait_for_job(id, timeout=5); assert status is
             succeeded or failed within that window (no arbitrary sleep needed).
        """
        job = self._store.get(job_id)
        if job is None:
            return None
        job._event.wait(timeout=timeout)
        # Return the reference held before the wait, NOT a re-lookup via get().
        # A re-lookup could return None if eviction ran between the event firing
        # and the get() call, silently swallowing a successfully completed job.
        return job

    def is_worker_alive(self) -> bool:
        """Return True if the background worker thread is still running.

        Why: Health endpoint exposes this so operators can detect a crashed worker.
        What: Delegates to threading.Thread.is_alive().
        Test: After construction, is_worker_alive() is True.
        """
        return self._worker.is_alive()

    def purge_vault_jobs(self) -> int:
        """Hard-delete every job tagged vault_active; return how many were removed.

        Why: On POST /v1/vault/lock the private space closes. Any job submitted
             while the vault was open may hold a vault prompt or an in-vault
             result path in memory; deleting those entries before detaching
             guarantees GET /v1/jobs/{id} can never surface vault content after
             lock (wipe-on-lock). Closed unconditionally regardless of job status.
        What: Delegates to JobStore.purge_vault_jobs, which under the lock
             collects all job ids whose Job.vault_active is True, deletes them,
             and returns the count.
        Test: a job submitted while the vault was unlocked is gone after
             purge_vault_jobs(); a normal (vault_active=False) job survives (see
             tests/test_jobs.py).
        """
        return self._store.purge_vault_jobs()
