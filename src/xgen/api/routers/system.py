"""System routes — GET /v1/health and the warm/evict model-control endpoints.

Why: Liveness probing plus the two "pay the cold-start cost now / free memory now"
     control endpoints.
What: Defines the system router. Behaviour is byte-identical to the original inline
     routes in create_app.
Test: tests/test_rest_api.py, tests/test_serve_low_ram.py, tests/test_warm_manager.py.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

import xgen
from xgen.api.deps import BoundedBodyRoute, get_job_manager
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import HealthResponse, JobSubmitResponse

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.get("/v1/health", response_model=HealthResponse)  # type: ignore[misc, unused-ignore]
def get_health(mgr: JobManager = Depends(get_job_manager)) -> HealthResponse:
    """Health check endpoint.

    Why: Standard liveness probe for load balancers and orchestration tools.
    What: Returns {"status": "ok", "version": xgen.__version__, "worker_running": bool}.
         worker_running is False if the background thread crashed (should never happen
         in production but is detectable here for monitoring).
    Test: GET /v1/health -> 200, status=="ok", worker_running==True.
    """
    return HealthResponse(
        status="ok",
        version=xgen.__version__,
        worker_running=mgr.is_worker_alive(),
    )


@router.post("/v1/models/warm", response_model=JobSubmitResponse)  # type: ignore[misc, unused-ignore]
def post_models_warm(mgr: JobManager = Depends(get_job_manager)) -> JobSubmitResponse:
    """Proactively warm the default develop AI models ahead of a render burst.

    Why: Lets a caller pay the cold-start cost once, up front, instead of
         on the first render of a session.
    What: Enqueues a CONTROL job (kind=CONTROL, control_action="warm")
         onto the SAME worker thread/queue as every other job — the
         worker calls WarmModelManager.warm_now(), which holds the outer
         render lock and preloads dev-kontext (generative removal) plus
         the SeedVR2 upscale model (the default "faithful" ai_enhance
         backend). Returns immediately with a job_id; poll
         GET /v1/jobs/{id} for completion, or GET /v1/settings for
         warm_active/resident_models.
    Test: POST /v1/models/warm -> 200 with a job_id; polling it to
         SUCCEEDED, GET /v1/settings then shows warm_active=True and a
         non-empty resident_models.
    """
    job_id = mgr.submit_warm_now()
    return JobSubmitResponse(job_id=job_id, status=str(JobStatus.QUEUED))


@router.post("/v1/models/evict", response_model=JobSubmitResponse)  # type: ignore[misc, unused-ignore]
def post_models_evict(mgr: JobManager = Depends(get_job_manager)) -> JobSubmitResponse:
    """Immediately free any warm-held model ("Free now").

    Why: Lets a caller reclaim the ~30 GB a warm hold occupies without
         waiting for the idle timeout — e.g. before launching another
         memory-heavy application.
    What: Enqueues a CONTROL job (control_action="evict") onto the worker
         thread — the worker calls WarmModelManager.evict_now(), which
         unloads every cached generator and releases the outer render
         lock. Returns immediately with a job_id.
    Test: POST /v1/models/evict while warm -> 200 with a job_id; polling
         it to SUCCEEDED, GET /v1/settings then shows warm_active=False
         and resident_models=[].
    """
    job_id = mgr.submit_evict_now()
    return JobSubmitResponse(job_id=job_id, status=str(JobStatus.QUEUED))
