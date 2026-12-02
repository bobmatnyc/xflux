"""/v1/jobs/{id} and /v1/jobs/{id}/result — job status polling and result download.

Why: Callers poll job status and download the finished output (or a develop job's
     interim preview) rather than blocking on the render.
What: Defines the jobs router. Behaviour is byte-identical to the original inline
     routes in create_app (same paths, query params, status codes, error shapes,
     media types, and ?format= re-encode logic).
Test: tests/test_rest_api.py, tests/test_develop_api.py.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image

from xgen.api.deps import BoundedBodyRoute, get_config, get_job_manager
from xgen.api.jobs import JobManager, JobSnapshot, JobStatus
from xgen.api.schemas import JobStatusResponse
from xgen.config import AppConfig

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)

#: Media types for GET /v1/jobs/{id}/result, keyed by output file suffix.
#: Covers both generate-job PNGs and every develop-job output_format.
_RESULT_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    # Infographic (non-image) outputs — served as-is (no ?format re-encode path).
    ".md": "text/markdown; charset=utf-8",
    ".mmd": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    # Video-extend outputs — served as-is (no ?format re-encode path).
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}

#: GET /v1/jobs/{id}/result?format=... — the stored-file suffixes considered
#: "already in that format" (passthrough, no re-encode) for each accepted
#: query value.
_RESULT_FORMAT_PASSTHROUGH_SUFFIXES: dict[str, frozenset[str]] = {
    "png": frozenset({".png"}),
    "jpeg": frozenset({".jpg", ".jpeg"}),
    "tiff": frozenset({".tif", ".tiff"}),
}

#: GET /v1/jobs/{id}/result?format=... — (Pillow format name, download
#: extension, media type) for each accepted query value, used only when the
#: stored file must be re-encoded (see _RESULT_FORMAT_PASSTHROUGH_SUFFIXES).
_RESULT_FORMAT_ENCODERS: dict[str, tuple[str, str, str]] = {
    "png": ("PNG", ".png", "image/png"),
    "jpeg": ("JPEG", ".jpg", "image/jpeg"),
    "tiff": ("TIFF", ".tiff", "image/tiff"),
}


def _serve_output_file(path: Path, format: str | None, cfg: AppConfig) -> Response:
    """Stream `path` back, optionally re-encoded to `format` — shared by
    the final-result and interim-result branches of GET
    /v1/jobs/{id}/result.

    Why: The final result and the interim preview are both "just a
         develop-pipeline output file on disk" as far as serving them
         goes — factoring the format-passthrough/re-encode logic out
         here means ?format= behaves identically for both, and there is
         exactly one place that knows how to turn a stored file into an
         HTTP Response.
    What: With no `format` (or one that already matches path's own
          container — see _RESULT_FORMAT_PASSTHROUGH_SUFFIXES): returns
          the file as-is via FileResponse, media type from
          _RESULT_MEDIA_TYPES (falls back to application/octet-stream).
          Otherwise (format is one of png/jpeg/tiff, case-insensitive,
          and does not match): opens the file with Pillow, re-encodes it
          in memory to the requested format (JPEG/TIFF converted to RGB
          first; JPEG quality from config.develop_jpeg_quality), and
          returns it as a Response with the correct media type and a
          Content-Disposition filename carrying the new extension. An
          unrecognised `format` value -> 400.
    Test: See get_job_result's own Test note — exercised through the
         route for both the final result and ?interim=1.
    """
    stored_suffix = path.suffix.lower()

    if format is not None:
        fmt = format.lower()
        if fmt not in _RESULT_FORMAT_ENCODERS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown format {format!r}; expected one of: png, jpeg, tiff",
            )
        if stored_suffix not in _RESULT_FORMAT_PASSTHROUGH_SUFFIXES[fmt]:
            pillow_format, ext, media_type = _RESULT_FORMAT_ENCODERS[fmt]
            with Image.open(path) as opened:
                img = opened.convert("RGB") if fmt in ("jpeg", "tiff") else opened
                buffer = BytesIO()
                if fmt == "jpeg":
                    img.save(buffer, format=pillow_format, quality=cfg.develop_jpeg_quality)
                else:
                    img.save(buffer, format=pillow_format)
            filename = f"{path.stem}{ext}"
            return Response(
                content=buffer.getvalue(),
                media_type=media_type,
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

    media_type = _RESULT_MEDIA_TYPES.get(stored_suffix, "application/octet-stream")
    return FileResponse(path=str(path), media_type=media_type, filename=path.name)


@router.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)  # type: ignore[misc, unused-ignore]
def get_job_status(job_id: str, mgr: JobManager = Depends(get_job_manager)) -> JobStatusResponse:
    """Get the current status of a generation or develop job.

    Why: Polling endpoint for callers to detect when a job is done. Shared
         by both job kinds so callers only need to learn one status flow.
    What: Snapshots all job fields atomically under the lock via get_snapshot();
         returns JobStatusResponse with current status, kind, error (if
         failed), result_available flag, interim_available flag (True
         only while RUNNING and a develop job's fast preview exists on
         disk — see xgen.develop.pipeline._emit_interim), and
         progress/stage/stage_label/step/total_steps (real stage-aware
         generation progress for a running develop job; progress 0.0 and
         stage/stage_label/step/total_steps at their defaults for
         generate jobs). Returns 404 if job_id is unknown.
    Test: GET /v1/jobs/{unknown} -> 404. GET /v1/jobs/{known} -> 200 with
         status and kind fields. A develop job whose seam reports progress
         mid-run returns that progress/stage/stage_label/step/total_steps
         before the job completes. A running develop job whose seam
         reported an interim result returns interim_available=True; the
         same job returns interim_available=False once it reaches a
         terminal state (even though interim_result_path itself is left
         set — the RUNNING gate is what matters).
    """
    # get_snapshot() reads all fields under a single lock acquisition, preventing
    # torn reads where the worker updates status and result_path atomically but
    # the route reads them separately after the lock is released.
    snap: JobSnapshot | None = mgr.get_snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    # Filesystem checks outside the lock — IO must not block the critical section.
    result_available = (
        snap.status == JobStatus.SUCCEEDED
        and snap.result_path is not None
        and snap.result_path.exists()
    )
    interim_available = (
        snap.status == JobStatus.RUNNING
        and snap.interim_result_path is not None
        and snap.interim_result_path.exists()
    )
    return JobStatusResponse(
        job_id=snap.id,
        status=str(snap.status),
        kind=str(snap.kind),
        error=snap.error,
        created_at=snap.created_at,
        model=snap.model,
        prompt=snap.prompt,
        result_available=result_available,
        interim_available=interim_available,
        progress=snap.progress,
        stage=snap.stage,
        stage_label=snap.stage_label,
        step=snap.step,
        total_steps=snap.total_steps,
    )


@router.get("/v1/jobs/{job_id}/result")  # type: ignore[misc, unused-ignore]
def get_job_result(
    job_id: str,
    format: str | None = None,
    interim: int = 0,
    mgr: JobManager = Depends(get_job_manager),
    cfg: AppConfig = Depends(get_config),
) -> Response:
    """Download the generated output file for a completed job, or its interim preview.

    Why: Provides the actual output (generated PNG, or a develop job's
         PNG/JPEG/TIFF) via HTTP so clients do not need filesystem access
         to the output directory. The optional `format` query param lets
         the Improve UI's "Save As" offer JPEG/PNG/TIFF regardless of
         which container the develop job actually wrote (develop now
         always writes PNG — see DevelopSpec's default — so this is the
         only way to obtain a JPEG/TIFF copy without a second job).
         `interim=1` lets a caller fetch a develop job's fast,
         deterministic-ops-only preview (see
         xgen.develop.pipeline._emit_interim) WHILE the job is still
         running, instead of waiting for the slow generative stage(s).
    What: interim=1 (truthy) takes an entirely separate path: the job
         must be RUNNING with an on-disk interim_result_path (mirroring
         GET /v1/jobs/{id}'s interim_available check) or this 409s;
         success serves that file via _serve_output_file (so ?format=
         behaves identically to the final result). interim=0 (the
         default) is the EXACT pre-existing behaviour: validates job
         exists and is succeeded, 409 while queued/running, 404 when
         failed or the result file is missing, then serves
         snap.result_path via _serve_output_file.
    Test: GET result before success -> 409. GET result after success -> 200
         with content-type matching the file extension (PNG for generate
         jobs; PNG for develop jobs by default). GET result for failed job
         -> 404 with structured error. ?format=jpeg/tiff/png on a stored
         PNG -> 200 with the re-encoded bytes decoding as that format
         (passthrough when format=png). ?format=bogus -> 400. ?interim=1
         on a RUNNING develop job with an interim ready -> 200 with that
         file's bytes; ?interim=1 with no interim yet (or on a
         non-develop job, or once the job is no longer RUNNING) -> 409;
         ?interim=1&format=jpeg re-encodes the interim the same way the
         final result does.
    """
    # Snapshot atomically under the lock; filesystem checks are done below outside lock.
    snap = mgr.get_snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")

    if interim:
        if (
            snap.status != JobStatus.RUNNING
            or snap.interim_result_path is None
            or not snap.interim_result_path.exists()
        ):
            raise HTTPException(
                status_code=409,
                detail=f"Job {job_id!r} has no interim result available right now",
            )
        return _serve_output_file(snap.interim_result_path, format, cfg)

    if snap.status in (JobStatus.QUEUED, JobStatus.RUNNING):
        raise HTTPException(
            status_code=409,
            detail=f"Job {job_id!r} is still {snap.status} — try again later",
        )
    if snap.status == JobStatus.FAILED:
        raise HTTPException(
            status_code=404,
            detail=f"Job {job_id!r} failed: {snap.error}",
        )
    # result_path.exists() checked outside the lock (IO must not block critical section).
    if snap.result_path is None or not snap.result_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Job {job_id!r} result file not found on disk",
        )

    return _serve_output_file(snap.result_path, format, cfg)
