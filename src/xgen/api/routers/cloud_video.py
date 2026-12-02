"""POST /v1/video/generate + GET /v1/video/models — cloud text-to-video (MVP: t2v).

Why: Non-blocking cloud text-to-video submission. Unlike POST /v1/video/extend
     (multipart, local Wan I2V), this is a JSON-only text-to-video request routed
     to a cloud provider (AtlasCloud/Together) — no file input, so no multipart.
     Runs on the shared background worker/queue, exactly like every other job
     kind, and its status/result are fetched via the existing GET /v1/jobs/{id}
     and .../result endpoints (which already serve .mp4). This is a NEW router —
     the existing routers/video.py (video-extend) is left untouched.
What: POST /v1/video/generate takes a CloudVideoRequest JSON body, builds a
     CloudVideoSpec, submits it via JobManager.submit_cloud_video, and returns a
     CloudVideoJobResponse. GET /v1/video/models flattens each VIDEO_PROVIDERS
     provider's CATALOGUE into a VideoModelInfo list (mirrors GET /v1/models in
     routers/providers.py).
Test: tests/test_cloud_video_api.py.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from xgen.api.deps import BoundedBodyRoute, get_job_manager
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import CloudVideoJobResponse, CloudVideoRequest, VideoModelInfo
from xgen.cloud_video.pipeline import CloudVideoSpec
from xgen.providers.video_registry import VIDEO_PROVIDERS

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.post("/v1/video/generate", response_model=CloudVideoJobResponse)  # type: ignore[misc, unused-ignore]
def post_cloud_video(
    req: CloudVideoRequest,
    mgr: JobManager = Depends(get_job_manager),
) -> CloudVideoJobResponse:
    """Submit a cloud text-to-video job and return its queued job id.

    Why: A cloud video render takes tens of seconds to minutes, so it runs on the
         shared background worker/queue rather than blocking the request — the
         client polls GET /v1/jobs/{id} and downloads the MP4 from
         GET /v1/jobs/{id}/result (served as video/mp4), the same as every other
         job kind. A missing provider key or a provider-side failure surfaces as
         a FAILED job with an actionable error, not a 500.
    What: Builds a CloudVideoSpec from the validated CloudVideoRequest (output_dir
         left None so the server controls the write directory) and submits it via
         JobManager.submit_cloud_video. Returns the job id in QUEUED state.
    Test: See tests/test_cloud_video_api.py — a valid POST returns 200 + a queued
         job id; the job runs to SUCCEEDED (seam mocked) and the result is
         video/mp4.
    """
    spec = CloudVideoSpec(
        prompt=req.prompt,
        provider=req.provider,
        model=req.model,
        width=req.width,
        height=req.height,
        duration_s=req.duration_s,
        seed=req.seed,
    )
    job_id = mgr.submit_cloud_video(spec)
    return CloudVideoJobResponse(job_id=job_id, status=str(JobStatus.QUEUED))


@router.get("/v1/video/models", response_model=list[VideoModelInfo])  # type: ignore[misc, unused-ignore]
def list_video_models() -> list[VideoModelInfo]:
    """List all cloud text-to-video models, across providers.

    Why: The Video page needs valid model names AND which provider serves each
         one to populate a provider/model dropdown.
    What: Flattens each VIDEO_PROVIDERS provider's CATALOGUE (the single source
         of truth, VideoProviderModelSpec via VideoProvider.CATALOGUE) into a
         VideoModelInfo list, in registry order (together, atlascloud). Mirrors
         GET /v1/models in routers/providers.py.
    Test: GET /v1/video/models returns entries with a `provider` field; the list
         contains "alibaba/wan-2.7/text-to-video" (provider="atlascloud") and
         "Wan-AI/wan2.7-t2v" (provider="together").
    """
    return [
        VideoModelInfo(
            name=model_spec.name,
            provider=provider_name,
            kind=model_spec.kind,
            default_duration_s=model_spec.default_duration_s,
            moderated=model_spec.moderated,
        )
        for provider_name, provider_cls in VIDEO_PROVIDERS.items()
        for model_spec in provider_cls.CATALOGUE
    ]
