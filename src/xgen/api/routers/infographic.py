"""POST /v1/infographic — infographic generation job submission (JSON-only body).

Why: Non-blocking submission mirroring POST /v1/generate — content is drafted via
     OpenRouter (an optional network provider) and rendered locally.
What: Defines the infographic router. Behaviour is byte-identical to the original
     inline route in create_app.
Test: tests/test_infographic_api.py.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from xgen.api.deps import BoundedBodyRoute, get_job_manager
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import InfographicJobResponse, InfographicRequest

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.post("/v1/infographic", response_model=InfographicJobResponse)  # type: ignore[misc, unused-ignore]
def post_infographic(
    body: InfographicRequest, mgr: JobManager = Depends(get_job_manager)
) -> InfographicJobResponse:
    """Submit an infographic generation job (JSON-only body).

    Why: Non-blocking submission mirroring POST /v1/generate — content is
         drafted via OpenRouter (an optional network provider) and then
         rendered locally, which can take several seconds, so it runs on the
         shared background worker/queue rather than blocking the request.
    What: Validates body via Pydantic (prompt/format/width/height/model),
         submits to JobManager.submit_infographic (enqueues onto the shared
         single-worker queue), returns {job_id, status: "queued"}. The result
         (markdown/mermaid/svg/png file) is fetched via the existing
         GET /v1/jobs/{id} + GET /v1/jobs/{id}/result endpoints, same as every
         other job kind. A missing OpenRouter key surfaces as a FAILED job
         with an actionable error (via GET /v1/jobs/{id}.error), not a 500.
    Test: POST {"prompt":"the water cycle","format":"svg"} -> 200 with job_id
         and status=="queued". POST {} (missing prompt) -> 422. See
         tests/test_infographic_api.py.
    """
    job_id = mgr.submit_infographic(body)
    return InfographicJobResponse(job_id=job_id, status=str(JobStatus.QUEUED))
