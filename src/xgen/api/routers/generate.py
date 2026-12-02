"""POST /v1/generate — image generation job submission (text-to-image / img2img).

Why: Non-blocking submission — returns immediately with a job_id so the caller
     polls /v1/jobs/{id} rather than blocking on a 30-60+ second render.
What: Defines the generate router. Behaviour is byte-identical to the original
     inline route in create_app (same paths, bodies, status codes, error shapes).
Test: tests/test_generate_api.py, tests/test_rest_api.py.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from xgen.api.deps import (
    MULTIPART_FORM_DATA,
    BoundedBodyRoute,
    _read_body_bounded,
    _read_upload_bounded,
    _safe_upload_suffix,
    get_config,
    get_job_manager,
    multipart_upload_guard,
)
from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import GenerateRequest, JobSubmitResponse
from xgen.config import AppConfig
from xgen.media_type import parsed_media_type

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.post("/v1/generate", response_model=JobSubmitResponse)  # type: ignore[misc, unused-ignore]
async def post_generate(
    request: Request,
    max_upload_bytes: int = Depends(multipart_upload_guard),
    mgr: JobManager = Depends(get_job_manager),
    cfg: AppConfig = Depends(get_config),
) -> JobSubmitResponse:
    """Submit an image generation job (JSON text-to-image, or multipart img2img).

    Why: Non-blocking submission — returns immediately with a job_id so the
         caller can poll /v1/jobs/{id} rather than waiting 30-60+ seconds.
         The route accepts both a plain JSON body (the original text-to-image
         path, unchanged) AND a multipart/form-data body carrying an optional
         source image for LOCAL img2img — mirroring POST /v1/develop's
         `spec`+`file` pattern and reusing the same upload hardening.
    What: Two request shapes on this one route:
         1. application/json body -> parsed directly as GenerateRequest
            (text-to-image; the pre-existing behaviour).
         2. multipart/form-data -> `spec` (JSON GenerateRequest) + optional
            `file`. When `file` is present it is streamed to the scratch dir
            under a fresh UUID name (client filename NEVER used as a path
            component — only a validated extension) and its path is set as
            the request's img2img source (image_path); the upload is deleted
            once the job reaches a terminal state (cleanup_paths). A source
            image is only meaningful for the LOCAL provider — combining it
            with provider="fireworks" is a 422 (Fireworks is text-to-image
            only in v1). Provider selection itself is carried in the body's
            `provider` field and resolved at the generate seam.
    Test: POST {"prompt": "a fox"} (JSON) -> 200, job_id + status=="queued".
         POST {} (missing prompt) -> 422. POST {"prompt":"..","provider":
         "fireworks"} -> 200 (routed to Fireworks in the worker). A multipart
         body with a file + provider=local sets image_path for img2img; the
         same file + provider=fireworks -> 422. See tests/test_generate_api.py.
    """
    # Media types are case-insensitive (RFC 9110 8.3.1), so this dispatch goes
    # through the same parser as the upload guard — see xgen.media_type.
    # multipart_upload_guard has already 415'd an odd-cased multipart body by
    # the time this runs; parsing the header the same way keeps the two from ever
    # disagreeing about which shape a request is.
    #
    # Exact EQUALITY is correct here: routing picks which parser to run, so it
    # has to name one media type exactly — treating `multipart/form-data-evil` as
    # a form would hand Starlette a body it cannot parse. The size cap wants the
    # opposite and no longer asks this question at all: it caps EVERY body on
    # this route, JSON included, because `await request.json()` below buffers
    # whatever arrives straight into RSS. Same parser, different policy, on
    # purpose — see _enforce_upload_size in xgen.api.deps.
    content_type = request.headers.get("content-type", "")
    cleanup_paths: list[Path] = []

    if parsed_media_type(content_type) == MULTIPART_FORM_DATA:
        form = await request.form()
        spec_raw = form.get("spec")
        if not isinstance(spec_raw, str):
            raise HTTPException(
                status_code=422, detail="Multipart body requires a 'spec' JSON form field."
            )
        try:
            spec_data = json.loads(spec_raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid 'spec' JSON: {exc}") from exc
        try:
            body = GenerateRequest.model_validate(spec_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        # request.form() yields starlette's UploadFile; fastapi.UploadFile is a
        # subclass, so isinstance against it would miss the real object here.
        # getlist collects EVERY `file` part — one for local img2img / a
        # single-image cloud edit, or several for a multi-image cloud edit
        # model (#108). Each is streamed to the scratch dir under a fresh UUID
        # name (client filename NEVER used as a path component).
        uploads = [u for u in form.getlist("file") if isinstance(u, StarletteUploadFile)]
        if uploads:
            upload_dir = cfg.get_develop_scratch_dir()
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved: list[str] = []
            for upload in uploads:
                dest = upload_dir / f"{uuid.uuid4().hex}{_safe_upload_suffix(upload.filename)}"
                data = await _read_upload_bounded(upload, max_upload_bytes)
                dest.write_bytes(data)
                cleanup_paths.append(dest)
                saved.append(str(dest))
            # image_path/image_paths are server-controlled — set from the saved
            # uploads, never from a client-supplied JSON path. A single upload
            # sets image_path only (backward-compatible); several set image_paths
            # AND image_path (to the first) so single-image consumers keep working.
            update: dict[str, object] = {"image_path": saved[0]}
            if len(saved) > 1:
                update["image_paths"] = saved
            body = body.model_copy(update=update)
    else:
        # NOT request.json(): that buffers the whole body unbounded, so a chunked
        # request (which declares no Content-Length for the guard to check) could
        # defeat the cap by omitting one header. _read_body_bounded is the same
        # second layer the multipart branch gets from _read_upload_bounded above.
        raw_body = await _read_body_bounded(request, max_upload_bytes)
        try:
            json_data = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON body: {exc}") from exc
        try:
            body = GenerateRequest.model_validate(json_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # A source image is accepted by the LOCAL provider (any local model — the
    # img2img strength path, single image only) and by a CLOUD image-EDIT model
    # (Together/AtlasCloud Kontext/edit families — the source image(s) inlined as
    # base64 data-URIs by the provider). A cloud t2i model given a source image,
    # or MORE source images than the model's max_images (#108), is rejected early
    # (and the uploads cleaned up) rather than queueing a job that would fail in
    # the worker.
    # Lazy import — xgen.providers.registry pulls in the provider classes, which
    # import xgen.api.schemas; importing it at module top would create a cycle
    # whenever xgen.providers is imported before xgen.api.
    from xgen.providers.registry import (  # noqa: PLC0415
        provider_model_max_images,
        provider_supports_edit_model,
    )

    def _reject(detail: str) -> HTTPException:
        for _cp in cleanup_paths:
            _cp.unlink(missing_ok=True)
        return HTTPException(status_code=422, detail=detail)

    image_paths = body.all_image_paths
    if image_paths:
        if body.provider == "local":
            if len(image_paths) > 1:
                raise _reject(
                    "The local provider accepts a single source image for img2img, "
                    f"but {len(image_paths)} were uploaded. Multi-image editing "
                    "requires a cloud multi-image edit model (e.g. "
                    "google/nano-banana-2/edit)."
                )
        elif not provider_supports_edit_model(body.provider, body.model):
            raise _reject(
                f"The {body.provider} model {body.model!r} is text-to-image only "
                "and cannot accept a source image. Select a cloud image-edit "
                "model, or use provider='local' for img2img."
            )
        else:
            max_images = provider_model_max_images(body.provider, body.model)
            if len(image_paths) > max_images:
                raise _reject(
                    f"The {body.provider} model {body.model!r} accepts at most "
                    f"{max_images} source image(s), but {len(image_paths)} were "
                    "uploaded. Remove some source images and retry."
                )

    job_id = mgr.submit(body, cleanup_paths=cleanup_paths)
    return JobSubmitResponse(job_id=job_id, status=str(JobStatus.QUEUED))
