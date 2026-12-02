"""POST /v1/develop — RAW-develop job submission (multipart upload or server path).

Why: Non-blocking submission mirroring POST /v1/generate — the develop pipeline
     (RAW decode, crop/WB/dehaze, optional generative removal, encode) runs on the
     shared background worker/queue rather than blocking the request.
What: Defines the develop router. Behaviour is byte-identical to the original
     inline route in create_app.
Test: tests/test_develop_api.py.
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
    _safe_upload_suffix,
    get_config,
    get_job_manager,
    multipart_upload_guard,
)
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import DevelopJobResponse, DevelopSpecBody
from xgen.config import AppConfig
from xgen.develop.pipeline import DevelopSpec

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.post("/v1/develop", response_model=DevelopJobResponse)  # type: ignore[misc, unused-ignore]
async def post_develop(
    spec: str = Form(..., description="JSON-encoded DevelopSpecBody"),
    file: UploadFile | None = File(None, description="RAW/image source (primary mode)"),
    max_upload_bytes: int = Depends(multipart_upload_guard),
    mgr: JobManager = Depends(get_job_manager),
    cfg: AppConfig = Depends(get_config),
) -> DevelopJobResponse:
    """Submit a RAW-develop job via multipart upload or a trusted server path.

    Why: Non-blocking submission mirroring POST /v1/generate — the develop
         pipeline (RAW decode, crop/WB/dehaze, optional generative removal,
         encode) can take just as long as a plain generation, so it runs on
         the same background worker/queue rather than blocking the request.
    What: Two input modes, both via this one multipart/form-data route:
         1. `file` part present -> streamed to config.get_develop_scratch_dir()
            under a fresh UUID-based name (the client filename is NEVER used
            as an on-disk path component — only a validated extension is kept).
         2. `file` absent, `spec.source_path` set -> used directly, but ONLY
            when config.api_allow_local_paths is True (else 403). The same
            gate applies to `spec.remove_mask`, which is also a server-local
            path read.
         Builds a DevelopSpec from the resolved source + the JSON `spec` body
         and submits it to the shared JobManager queue via submit_develop().
    Test: See tests/test_develop_api.py — multipart upload succeeds; a bare
         source_path is rejected (403) when api_allow_local_paths is False
         and accepted when True; malicious filenames never escape the
         scratch dir. Uploads exceeding XGEN_API_MAX_UPLOAD_MB are
         rejected with 413, checked both via the Content-Length header
         (fast rejection before reading the body) and during the actual
         read (see _read_upload_bounded — a lying/missing Content-Length
         cannot bypass the cap).
    """
    try:
        spec_data = json.loads(spec)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid 'spec' JSON: {exc}") from exc

    try:
        body = DevelopSpecBody.model_validate(spec_data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cleanup_paths: list[Path] = []
    if file is not None:
        upload_dir = cfg.get_develop_scratch_dir()
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{uuid.uuid4().hex}{_safe_upload_suffix(file.filename)}"
        data = await _read_upload_bounded(file, max_upload_bytes)
        dest.write_bytes(data)
        source_path = dest
        # The upload is an intermediate the develop pipeline reads once at
        # the start of the job — it is never the final result the client
        # downloads via GET /v1/jobs/{id}/result — so it is deleted once
        # the job reaches a terminal state (success OR failure). See
        # JobManager._worker_loop's cleanup_paths handling.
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

    if body.remove_mask is not None and not cfg.api_allow_local_paths:
        raise HTTPException(
            status_code=403,
            detail=(
                "spec.remove_mask requires XGEN_API_ALLOW_LOCAL_PATHS=1 "
                "(it reads a server-local file)."
            ),
        )

    try:
        develop_spec = DevelopSpec(
            source=source_path,
            **body.model_dump(exclude={"source_path"}),
        )
    except ValidationError as exc:
        # The upload already landed on disk but no job will ever consume
        # it — clean up immediately rather than waiting for a job that
        # never gets submitted.
        for _cleanup_path in cleanup_paths:
            _cleanup_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    job_id = mgr.submit_develop(develop_spec, cleanup_paths=cleanup_paths)
    return DevelopJobResponse(job_id=job_id, status=str(JobStatus.QUEUED))
