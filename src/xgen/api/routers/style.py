"""/v1/style/* — style-apply job submission plus style-template CRUD.

Why: Groups the one style-apply submission route and the six style-template
     endpoints (list, detail, thumbnail, create, update, delete) into one domain
     router.
What: Defines the style router. Behaviour is byte-identical to the original inline
     routes in create_app (same paths, bodies, status codes, error shapes).
Test: tests/test_style_api.py, tests/test_styles_apply.py, tests/test_serve_style.py.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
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
from xgen.api.schemas import (
    StyleApplyJobResponse,
    StyleApplyRequest,
    StyleTemplateBody,
    StyleTemplateDetail,
    StyleTemplateInfo,
)
from xgen.config import AppConfig
from xgen.styles.loader import StyleTemplateLoadError
from xgen.styles.loader import delete_style_template as _delete_style_template_file
from xgen.styles.loader import find_style_template as _find_style_template
from xgen.styles.loader import list_style_templates as _list_style_templates
from xgen.styles.loader import save_style_template as _save_style_template
from xgen.styles.schema import ResolvedStyleTemplate, StyleTemplateSpec

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)

#: Media types for GET /v1/style/templates/{name}/thumbnail, keyed by the
#: resolved thumbnail file's extension. Template reference thumbnails may be
#: .webp (job results never are — see jobs router's _RESULT_MEDIA_TYPES).
_THUMBNAIL_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _resolved_to_detail(resolved: ResolvedStyleTemplate) -> StyleTemplateDetail:
    """Convert a ResolvedStyleTemplate into its API response shape.

    Why: Shared by GET /v1/style/templates/{name} (and reused in spirit by
         _spec_to_detail for the create/update routes) so the response shape
         is built in exactly one place.
    What: Field-for-field copy from resolved.spec plus resolved.source_root/
         source_dir/reference_thumbnail/example_image.
    Test: A ResolvedStyleTemplate with instruction="x" round-trips to
         StyleTemplateDetail.instruction == "x".
    """
    return StyleTemplateDetail(
        name=resolved.spec.name,
        description=resolved.spec.description,
        instruction=resolved.spec.instruction,
        model=resolved.spec.model,
        steps=resolved.spec.steps,
        guidance=resolved.spec.guidance,
        image_strength=resolved.spec.image_strength,
        target_long_edge=resolved.spec.target_long_edge,
        tags=resolved.spec.tags,
        source_root=resolved.source_root,
        source_dir=resolved.source_dir,
        reference_thumbnail=resolved.reference_thumbnail,
        reference_thumbnail_relative=resolved.spec.reference_thumbnail,
        example_image=resolved.example_image,
    )


def _spec_to_detail(
    spec: StyleTemplateSpec, *, source_root: str, source_dir: Path
) -> StyleTemplateDetail:
    """Convert a freshly-saved StyleTemplateSpec into its API response shape.

    Why: POST/PUT /v1/style/templates must NOT resolve the response via
         _find_style_template — a project-local or builtin template with the
         same name would shadow the just-saved user-tier one (project/global/
         builtin precedence), silently returning stale data instead of what
         was actually written. Building the response directly from the saved
         spec + the known write location avoids that shadowing hazard.
    What: Field-for-field copy from spec, with reference_thumbnail/
         example_image resolved relative to source_dir (mirrors
         xgen.styles.loader._load_style_template_from_dir's resolution).
    Test: _spec_to_detail(spec, source_root="global", source_dir=d) returns
         source_dir == d and source_root == "global" regardless of any
         higher-precedence template with the same name.
    """
    return StyleTemplateDetail(
        name=spec.name,
        description=spec.description,
        instruction=spec.instruction,
        model=spec.model,
        steps=spec.steps,
        guidance=spec.guidance,
        image_strength=spec.image_strength,
        target_long_edge=spec.target_long_edge,
        tags=spec.tags,
        source_root=source_root,
        source_dir=source_dir,
        reference_thumbnail=(
            source_dir / spec.reference_thumbnail if spec.reference_thumbnail else None
        ),
        reference_thumbnail_relative=spec.reference_thumbnail,
        example_image=(source_dir / spec.example_image if spec.example_image else None),
    )


@router.post("/v1/style/apply", response_model=StyleApplyJobResponse)  # type: ignore[misc, unused-ignore]
async def post_style_apply(
    spec: str = Form(..., description="JSON-encoded StyleApplyRequest"),
    file: UploadFile | None = File(None, description="Source image to stylize (primary mode)"),
    max_upload_bytes: int = Depends(multipart_upload_guard),
    mgr: JobManager = Depends(get_job_manager),
    cfg: AppConfig = Depends(get_config),
) -> StyleApplyJobResponse:
    """Submit a style-apply job via multipart upload or a trusted server path.

    Why: Non-blocking submission mirroring POST /v1/develop — applying a
         style template (a FLUX Kontext dispatch) takes as long as any
         other generation, so it runs on the same background worker/queue
         rather than blocking the request. Reuses the SAME upload
         hardening (_read_upload_bounded, _safe_upload_suffix, the
         api_allow_local_paths 403 gate) as POST /v1/develop rather than
         reinventing it.
    What: Two input modes, both via this one multipart/form-data route:
         1. `file` part present -> streamed to config.get_develop_scratch_dir()
            under a fresh UUID-based name (the client filename is NEVER used
            as an on-disk path component — only a validated extension is kept;
            the scratch dir is shared with POST /v1/develop's uploads — both
            are equally transient job-input intermediates).
         2. `file` absent, `spec.source_path` set -> used directly, but ONLY
            when config.api_allow_local_paths is True (else 403).
         The referenced style template is resolved via find_style_template
         up front — an unknown template_name fails fast as a 422 (cleaning
         up any uploaded file first) rather than after a job has already
         been queued. Builds the final StyleApplyRequest (with source_path
         replaced by the resolved on-disk path) and submits it to the
         shared JobManager queue via submit_style().
    Test: See tests/test_style_api.py — multipart upload succeeds; a bare
         source_path is rejected (403) when api_allow_local_paths is False
         and accepted when True; an unknown template_name -> 422; uploads
         exceeding XGEN_API_MAX_UPLOAD_MB are rejected with 413.
    """
    try:
        spec_data = json.loads(spec)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid 'spec' JSON: {exc}") from exc

    try:
        body = StyleApplyRequest.model_validate(spec_data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cleanup_paths: list[Path] = []
    if file is not None:
        upload_dir = cfg.get_develop_scratch_dir()
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{uuid.uuid4().hex}{_safe_upload_suffix(file.filename)}"
        data = await _read_upload_bounded(file, max_upload_bytes)
        dest.write_bytes(data)
        resolved_source = dest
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
        resolved_source = body.source_path
    else:
        raise HTTPException(
            status_code=422,
            detail=(
                "Either a 'file' upload or spec.source_path (with "
                "XGEN_API_ALLOW_LOCAL_PATHS=1) is required."
            ),
        )

    try:
        resolved_template = _find_style_template(body.template_name)
    except StyleTemplateLoadError as exc:
        for _cleanup_path in cleanup_paths:
            _cleanup_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if resolved_template is None:
        for _cleanup_path in cleanup_paths:
            _cleanup_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=f"Style template {body.template_name!r} not found",
        )

    style_req = body.model_copy(update={"source_path": resolved_source})

    job_id = mgr.submit_style(style_req, cleanup_paths=cleanup_paths)
    return StyleApplyJobResponse(job_id=job_id, status=str(JobStatus.QUEUED))


@router.get("/v1/style/templates", response_model=list[StyleTemplateInfo])  # type: ignore[misc, unused-ignore]
def get_style_templates() -> list[StyleTemplateInfo]:
    """List all discovered style templates across project-local, global, and built-in roots.

    Why: Mirrors GET /v1/models — clients need to know valid template
         names before submitting a StyleApplyRequest.
    What: Returns a StyleTemplateInfo for each template found by
         _list_style_templates(), in discovery order (project, then
         global, then builtin).
    Test: GET /v1/style/templates returns a list containing at least the
         3 built-in templates.
    """
    return [
        StyleTemplateInfo(
            name=t.spec.name,
            source_root=t.source_root,
            model=t.spec.model,
            steps=t.spec.steps,
            guidance=t.spec.guidance,
            target_long_edge=t.spec.target_long_edge,
            description=t.spec.description,
            tags=t.spec.tags,
            has_reference_thumbnail=t.reference_thumbnail is not None,
        )
        for t in _list_style_templates()
    ]


@router.get("/v1/style/templates/{name}", response_model=StyleTemplateDetail)  # type: ignore[misc, unused-ignore]
def get_style_template(name: str) -> StyleTemplateDetail:
    """Show the full resolved detail of one style template.

    Why: Before applying or editing a template, callers need the full
         instruction and resolved asset paths.
    What: Resolves `name` via _find_style_template (project -> global ->
         builtin); 404 if not found, 422 if the template exists but fails
         validation.
    Test: GET /v1/style/templates/pen-ink-crosshatch-portrait -> 200 with
         instruction non-empty. GET /v1/style/templates/nonexistent -> 404.
    """
    try:
        resolved = _find_style_template(name)
    except StyleTemplateLoadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"Style template {name!r} not found")
    return _resolved_to_detail(resolved)


@router.get("/v1/style/templates/{name}/thumbnail")  # type: ignore[misc, unused-ignore]
def get_style_template_thumbnail(name: str) -> Response:
    """Stream a style template's reference thumbnail (or example image) bytes.

    Why: StyleTemplateInfo/StyleTemplateDetail only ever exposed
         has_reference_thumbnail (a bool) and resolved Path fields — there
         was no route to actually fetch the image bytes, so the gallery
         could never render a real preview. Mirrors GET /v1/jobs/{id}/result's
         streaming/content-type pattern.
    What: Resolves `name` via _find_style_template (the only caller
         input — there is no path query param, so the served file is
         always whatever THAT template's validated spec points to, never
         a caller-supplied path). Prefers reference_thumbnail, falls back
         to example_image. Re-verifies the resolved file is contained
         within the template's own source_dir before serving (defence in
         depth: StyleTemplateSpec's validator already rejects absolute
         reference_thumbnail/example_image strings, but a relative path
         with ".." segments would still pass that check and could
         otherwise escape source_dir once joined + resolved). 404 when
         the template has neither asset, the resolved path escapes
         source_dir, or the file is missing from disk. Content-Type is
         inferred from the file extension (_THUMBNAIL_MEDIA_TYPES);
         a 1-hour public cache header is set since template assets are
         edited via PUT (which callers can cache-bust by re-fetching
         after a save, same as any other static asset).
    Test: GET .../thumbnail for a template with a real reference_thumbnail
         -> 200, correct Content-Type, bytes match the file on disk. GET
         for a template with neither asset -> 404. GET for an unknown
         template name -> 404. A reference_thumbnail YAML value crafted
         with ".." to escape source_dir -> 404, never serves the escaped
         file.
    """
    try:
        resolved = _find_style_template(name)
    except StyleTemplateLoadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"Style template {name!r} not found")

    thumb_path = resolved.reference_thumbnail or resolved.example_image
    if thumb_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Style template {name!r} has no reference thumbnail or example image",
        )

    resolved_thumb = thumb_path.resolve()
    resolved_dir = resolved.source_dir.resolve()
    try:
        resolved_thumb.relative_to(resolved_dir)
    except ValueError:
        raise HTTPException(
            status_code=404,
            detail=f"Style template {name!r} thumbnail path is invalid",
        ) from None
    if not resolved_thumb.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Style template {name!r} thumbnail file not found on disk",
        )

    media_type = _THUMBNAIL_MEDIA_TYPES.get(
        resolved_thumb.suffix.lower(), "application/octet-stream"
    )
    return FileResponse(
        path=str(resolved_thumb),
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post("/v1/style/templates", response_model=StyleTemplateDetail, status_code=201)  # type: ignore[misc, unused-ignore]
def create_style_template(body: StyleTemplateBody) -> StyleTemplateDetail:
    """Create a new user-tier style template.

    Why: Powers the template-authoring CRUD path — validates the body via
         StyleTemplateSpec (re-running its "must do something" and
         absolute-path-rejection validators) before ever touching disk.
    What: Builds a StyleTemplateSpec from body, writes it to
         ~/Library/Application Support/xflux/style-templates/<name>/template.yaml via
         _save_style_template (user tier ONLY — see
         xgen.styles.loader.save_style_template), and returns the
         resulting detail. A name colliding with an existing user-tier
         template silently overwrites it (save_style_template is a
         create-or-replace write, same as PUT).
    Test: POST with a valid body -> 201, response.model == "dev-kontext"
         (default). POST with instruction="  " -> 422. A subsequent GET
         /v1/style/templates/{name} resolves to source_root == "global".
    """
    try:
        spec = StyleTemplateSpec.model_validate(body.model_dump())
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    saved_path = _save_style_template(spec)
    return _spec_to_detail(spec, source_root="global", source_dir=saved_path.parent)


@router.put("/v1/style/templates/{name}", response_model=StyleTemplateDetail)  # type: ignore[misc, unused-ignore]
def update_style_template(name: str, body: StyleTemplateBody) -> StyleTemplateDetail:
    """Create-or-replace the user-tier style template named `name`.

    Why: The URL path segment is authoritative for the template's name —
         body.name is ignored so a client can never accidentally rename a
         template via a body/URL mismatch.
    What: Builds a StyleTemplateSpec from body with name forced to `name`,
         writes it to ~/Library/Application Support/xflux/style-templates/<name>/
         template.yaml via
         _save_style_template (user tier ONLY), and returns the resulting
         detail. Like save_style_template itself, this is a
         create-or-replace write — PUT on a name with no existing
         user-tier template creates one rather than 404ing, standard PUT
         (idempotent upsert) semantics.
    Test: PUT with a valid body -> 200, response.name == the URL name
         even if body.name differs. PUT with instruction="  " -> 422.
    """
    try:
        spec = StyleTemplateSpec.model_validate({**body.model_dump(), "name": name})
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    saved_path = _save_style_template(spec)
    return _spec_to_detail(spec, source_root="global", source_dir=saved_path.parent)


@router.delete("/v1/style/templates/{name}", status_code=204)  # type: ignore[misc, unused-ignore]
def delete_style_template_route(name: str) -> Response:
    """Delete the user-tier style template named `name`.

    Why: Only user-tier (global) templates are mutable — a project-local
         or package builtin template must never be deletable through the
         API, so this checks the resolved source_root BEFORE deleting.
    What: Resolves `name` via _find_style_template; 404 if not found at
         all, 403 if found but not source_root == "global", otherwise
         deletes ~/Library/Application Support/xflux/style-templates/<name> via
         _delete_style_template_file and returns 204 No Content.
    Test: DELETE on a user-tier template -> 204, subsequent GET -> 404
         (or falls through to a lower tier if one exists). DELETE on
         "pen-ink-crosshatch-portrait" (builtin) -> 403. DELETE on an
         unknown name -> 404.
    """
    try:
        resolved = _find_style_template(name)
    except StyleTemplateLoadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"Style template {name!r} not found")
    if resolved.source_root != "global":
        raise HTTPException(
            status_code=403,
            detail=(
                f"Style template {name!r} is a {resolved.source_root}-tier template "
                "and cannot be deleted via the API; only user-tier templates "
                "(created via POST/PUT /v1/style/templates) are mutable."
            ),
        )
    try:
        _delete_style_template_file(name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)
