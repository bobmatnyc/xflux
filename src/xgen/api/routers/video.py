"""POST /v1/video/extend — video-extend job submission (multipart upload or path).

Why: Non-blocking submission mirroring POST /v1/develop — extending a video
     (last-frame extraction, OpenRouter captioning, one Wan I2V clip, then
     concatenation) runs on the shared background worker/queue.
What: Defines the video router. Behaviour is byte-identical to the original inline
     route in create_app.
Test: tests/test_video_extend_api.py.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from xgen.api.deps import (
    BoundedBodyRoute,
    _read_upload_bounded,
    _safe_video_suffix,
    get_config,
    get_job_manager,
    multipart_upload_guard,
)
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import VideoExtendJobResponse, VideoExtendSpecBody
from xgen.config import AppConfig
from xgen.video_extend.pipeline import VideoExtendSpec

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.post("/v1/video/extend", response_model=VideoExtendJobResponse)  # type: ignore[misc, unused-ignore]
async def post_video_extend(
    spec: str = Form(..., description="JSON-encoded VideoExtendSpecBody"),
    file: UploadFile | None = File(None, description="Source video to extend (primary mode)"),
    max_upload_bytes: int = Depends(multipart_upload_guard),
    mgr: JobManager = Depends(get_job_manager),
    cfg: AppConfig = Depends(get_config),
) -> VideoExtendJobResponse:
    """Submit a video-extend job via multipart upload or a trusted server path.

    Why: Non-blocking submission mirroring POST /v1/develop — extending a
         video (last-frame extraction, OpenRouter captioning, one Wan I2V
         clip, then concatenation) takes as long as any other generation, so
         it runs on the same background worker/queue rather than blocking the
         request. Reuses the SAME upload hardening (_read_upload_bounded, the
         UUID-named scratch destination, the api_allow_local_paths 403 gate)
         as POST /v1/develop rather than reinventing it.
    What: Two input modes, both via this one multipart/form-data route:
         1. `file` part present -> streamed to config.get_develop_scratch_dir()
            under a fresh UUID-based name (the client filename is NEVER used
            as an on-disk path component — only a validated VIDEO extension
            is kept).
         2. `file` absent, `spec.source_path` set -> used directly, but ONLY
            when config.api_allow_local_paths is True (else 403).
         Builds a VideoExtendSpec from the resolved source + the JSON `spec`
         body and submits it to the shared JobManager queue via
         submit_video_extend(). The final concatenated MP4 is fetched via the
         existing GET /v1/jobs/{id} + GET /v1/jobs/{id}/result endpoints, the
         same as every other job kind (result served as video/mp4). A missing
         OpenRouter key (when no prompt is supplied) or a missing Wan venv
         surfaces as a FAILED job with an actionable error, not a 500.
    Test: See tests/test_video_extend_api.py — multipart upload succeeds and
         the job runs to SUCCEEDED (seam mocked); a bare source_path is
         rejected (403) when api_allow_local_paths is False and accepted when
         True; uploads exceeding XGEN_API_MAX_UPLOAD_MB are rejected with 413.
    """
    try:
        spec_data = json.loads(spec)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid 'spec' JSON: {exc}") from exc

    try:
        body = VideoExtendSpecBody.model_validate(spec_data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cleanup_paths: list[Path] = []
    if file is not None:
        upload_dir = cfg.get_develop_scratch_dir()
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{uuid.uuid4().hex}{_safe_video_suffix(file.filename)}"
        data = await _read_upload_bounded(file, max_upload_bytes)
        dest.write_bytes(data)
        source_path = dest
        # The upload is an intermediate the pipeline reads once at the start
        # of the job — never the final result the client downloads — so it is
        # deleted once the job reaches a terminal state (success OR failure).
        cleanup_paths.append(dest)
    elif body.source_path is not None:
        if not cfg.api_allow_local_paths:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Server-local source paths are disabled. Upload the file "
                    "via multipart/form-data, or set "
                    "XGEN_API_ALLOW_LOCAL_PATHS=1 to enable trusted "
                    "server-local-path mode."
                ),
            )
        if not body.source_path.is_absolute():
            raise HTTPException(status_code=422, detail="spec.source_path must be an absolute path")
        source_path = body.source_path
    else:
        raise HTTPException(
            status_code=422,
            detail=(
                "Either a 'file' upload or spec.source_path (with "
                "XGEN_API_ALLOW_LOCAL_PATHS=1) is required."
            ),
        )

    try:
        video_extend_spec = VideoExtendSpec(
            source=source_path,
            **body.model_dump(exclude={"source_path"}),
        )
    except ValidationError as exc:
        for _cleanup_path in cleanup_paths:
            _cleanup_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    job_id = mgr.submit_video_extend(video_extend_spec, cleanup_paths=cleanup_paths)
    return VideoExtendJobResponse(job_id=job_id, status=str(JobStatus.QUEUED))
