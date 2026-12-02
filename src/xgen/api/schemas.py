"""Request/response Pydantic schemas for the xgen REST API.

Why: Typed contract models ensure FastAPI generates accurate OpenAPI docs and
     validates every request before it reaches job submission logic.
What: GenerateRequest mirrors the safe subset of generate_image() kwargs. It is
     DEFINED in xgen.generate_request and re-exported here, because
     xgen.providers.* needs the same type and must not import the API package
     (see that module's docstring for the import cycle that caused); this stays
     its API-facing name. JobSubmitResponse, JobStatusResponse, ModelInfo,
     HealthResponse are typed response bodies. ErrorResponse is used for 4xx/5xx
     error bodies. StyleApplyRequest/StyleApplyJobResponse/StyleTemplateBody
     mirror DevelopSpecBody/DevelopJobResponse for the "Apply Style" feature
     (see xgen.styles).
Test: GenerateRequest with prompt shorter than 3 chars raises ValidationError.
     GenerateRequest with bad seed (<0) raises ValidationError.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from xgen.develop.pipeline import AiEnhanceMode, DevelopFormat

# Re-export: GenerateRequest lives in the API-independent xgen.generate_request
# so xgen.providers.* can import it without importing the API package (which
# eagerly builds the FastAPI app, whose routers import xgen.providers.registry —
# a runtime cycle). `from xgen.api.schemas import GenerateRequest` is unchanged.
from xgen.generate_request import GenerateRequest as GenerateRequest  # noqa: PLC0414
from xgen.settings_store import (
    MAX_AI_ENHANCE_MAX_LONG_EDGE,
    MAX_IDLE_TTL_SECONDS,
    MIN_AI_ENHANCE_MAX_LONG_EDGE,
    MIN_IDLE_TTL_SECONDS,
    QualityLevel,
    ThemeMode,
)


class JobSubmitResponse(BaseModel):
    """Response body for POST /v1/generate (immediate, before generation starts).

    Why: Returns the job_id so the caller can poll status without blocking.
    What: job_id is a UUID string. status is always "queued" on submit.
    Test: Assert job_id is non-empty string; assert status == "queued".
    """

    job_id: str
    status: str  # always "queued" at submit time


class JobStatusResponse(BaseModel):
    """Response body for GET /v1/jobs/{job_id}.

    Why: Single typed response for any job state — callers check status field
         to determine whether to poll again or fetch the result.
    What: status is one of queued/running/succeeded/failed. error is non-None
         only when status == "failed". result_available is True only when
         status == "succeeded" and the result file exists on disk.
         interim_available is True only while status == "running" AND a
         develop job's fast, deterministic-ops-only preview (see
         xgen.develop.pipeline._emit_interim) exists on disk — fetch it via
         GET /v1/jobs/{id}/result?interim=1; always False for generate/style
         jobs and for a deterministic-only develop job (which never produces
         one). kind
         distinguishes a text-to-image job ("generate") from a RAW-develop
         job ("develop") — both share this same status/result flow. progress
         is a float in [0.0, 1.0]: real per-diffusion-step progress. For a
         running develop job it covers deterministic op markers plus removal /
         ai_enhance diffusion steps; for a running LOCAL generate job it is the
         per-step fraction of the single diffusion run (stage="generating").
         Populated from JobSnapshot.progress; stays at 0.0 for CLOUD generate
         jobs (their single opaque HTTP call has no observable steps) until the
         job completes. stage is the current/last machine-readable stage key
         (e.g. "dehaze", "enhance_load", "enhance" for develop; "generating"
         for a local generate job; see xgen.develop.pipeline.run_develop's
         STAGES table) and stage_label its human caption (e.g. "Dehaze",
         "Loading model", "Enhancing", "Generating"); both default to ""
         (never set) for cloud generate jobs. step/total_steps are the 1-based
         current/total diffusion step for a generative stage, else both None.
    Test: Assert result_available is False for queued/running/failed jobs.
         Assert error is None for non-failed jobs. Assert progress defaults to
         0.0 and reflects JobManager.get_snapshot(...).progress otherwise.
         Assert stage/stage_label default to "" and step/total_steps default
         to None for a cloud generate job. Assert interim_available defaults to
         False and is True only for a running develop job with a real,
         on-disk interim_result_path.
    """

    job_id: str
    status: str
    kind: str = "generate"
    error: str | None = None
    created_at: datetime
    model: str
    prompt: str
    result_available: bool
    interim_available: bool = False
    progress: float = Field(
        0.0, ge=0.0, le=1.0, description="Fraction complete (0.0-1.0) for the current job"
    )
    stage: str = Field(
        "", description="Machine-readable current/last develop stage key; '' if never set"
    )
    stage_label: str = Field(
        "", description="Human caption for `stage` (e.g. 'Enhancing'); '' if never set"
    )
    step: int | None = Field(
        None, ge=1, description="1-based current diffusion step for a generative stage, else null"
    )
    total_steps: int | None = Field(
        None, ge=1, description="Total diffusion steps for a generative stage, else null"
    )


class DevelopSpecBody(BaseModel):
    """JSON 'spec' part of POST /v1/develop — DevelopSpec minus source/output_dir.

    Why: Mirrors xgen.develop.pipeline.DevelopSpec field-for-field so the API
         and the (future) CLI/Python-API share identical validation semantics,
         while keeping two fields out of client control:
           - source: supplied out-of-band, either the uploaded `file` part
             (primary mode) or source_path below (trusted mode only).
           - output_dir: always server-controlled (config.get_output_dir) —
             letting a client dictate an arbitrary server-side write directory
             is an unnecessary attack surface for a v1 API.
    What: source_path and remove_mask are both server-local filesystem paths;
         both are only honoured when AppConfig.api_allow_local_paths is True
         (enforced by the route, not by this schema — a schema cannot see
         config). defringe/clarity/tone/vibrance/acutance (the five "lens
         upgrade" ops) use the SAME type/default/constraint as DevelopSpec
         (float | None = None, Field(ge=0.0, le=1.0)) — a field missing here
         would be silently dropped by model_validate() before ever reaching
         DevelopSpec, since post_develop builds DevelopSpec via
         `**body.model_dump(...)` (an unknown-to-pydantic key never survives
         that round-trip). ai_enhance/ai_enhance_mode/upscale_resolution/
         softness/ai_enhance_amount/ai_enhance_instruction request the
         generative detail pass, same as the Python-API DevelopSpec fields —
         ai_enhance_mode ("faithful"/"creative", default "faithful") selects
         which generative bridge runs: "faithful" is mflux's SeedVR2-3B
         diffusion upscaler, dispatched at upscale_resolution (default "2x")
         and softness (Field(ge=0.0, le=1.0), default 0.0 — mflux's input
         pre-downsample; see DevelopSpec.softness); text_guard (bool, default True) and
         text_guard_strength (Field(ge=0.0, le=1.0), default 1.0) control
         SeedVR2's text/detail-preservation guard (see xgen.develop.upscale.
         blend_preserve_detail) — ON by default, only meaningful for
         "faithful"; ai_enhance_blend (Field(ge=0.0, le=1.0), default 0.5)
         pulls the result back toward a plain upscale (see
         DevelopSpec.ai_enhance_blend); "creative" is the plain t2i img2img re-render,
         using ai_enhance_amount (mflux's image_strength — the fraction of
         the ORIGINAL to PRESERVE, higher is CLOSER to the source;
         Field(ge=0.1, le=0.97), ignored for "faithful") and
         ai_enhance_instruction (the img2img prompt override, ignored for
         "faithful"). aperture (Field(ge=0.0, le=1.0), default 0.0) requests
         synthetic depth-of-field — Apple Depth Pro depth estimation plus a
         progressive background blur, auto-focused on the nearest subject;
         see xgen.develop.pipeline.DevelopSpec.aperture and
         xgen.develop.refocus/xgen.develop.ops.apply_depth_of_field for the
         full pipeline. quality (QualityLevel | None, default None) selects
         the Fast/Balanced/Best develop-speed preset for the generative
         stages (see xgen.develop.pipeline.QUALITY_PRESETS); None falls back
         to the persisted Settings.default_quality. Every one of these MUST be kept in sync with
         DevelopSpec's own fields the same way the five lens fields now are
         (this is exactly the bug this docstring warns about above).
         Field-level validation (crop XOR crop_aspect, tiff16 XOR
         removal/ai_enhance, upscale_resolution's pattern, etc.) is
         re-checked when the final DevelopSpec is built.
    Test: A body with only defaults validates. output_format accepts
         "png"/"tiff16"/"jpeg" and rejects other strings (422). A body with
         ai_enhance=True validates and flows into the built DevelopSpec. A
         body with clarity/acutance set flows both into the built DevelopSpec
         (see tests/test_develop_api.py::TestLensFieldsForwarding). A body
         with ai_enhance_mode="creative" and ai_enhance_amount=0.6 flows both
         into the built DevelopSpec, and a body with ai_enhance_mode=
         "faithful" (or omitted — the default), upscale_resolution="1.5x", and
         softness=0.4 likewise flows both into the built DevelopSpec (see
         TestAiEnhanceModeForwarding — note 0.4 is only an arbitrary
         non-default probe value, NOT a recommended one: softness is mflux's
         input pre-downsample and its recommended value is the 0.0 default). aperture=-0.1 or aperture=1.1 raise a
         422 ValidationError; aperture=0.4 flows into the built DevelopSpec.
    """

    crop: tuple[int, int, int, int] | None = None
    crop_aspect: tuple[int, int] | None = None
    wb_temp: float = 0.0
    wb_tint: float = 0.0
    wb_auto: bool = False
    dehaze: float | None = None
    sharpen: float | None = None
    defringe: float | None = Field(default=None, ge=0.0, le=1.0)
    clarity: float | None = Field(default=None, ge=0.0, le=1.0)
    tone: float | None = Field(default=None, ge=0.0, le=1.0)
    vibrance: float | None = Field(default=None, ge=0.0, le=1.0)
    acutance: float | None = Field(default=None, ge=0.0, le=1.0)
    remove_mask: Path | None = Field(
        None, description="Server-local mask path; requires api_allow_local_paths=True"
    )
    remove_instruction: str | None = None
    remove_prompt: str | None = None
    ai_enhance: bool = False
    ai_enhance_mode: AiEnhanceMode = "faithful"
    upscale_resolution: str = "2x"
    softness: float = Field(default=0.0, ge=0.0, le=1.0)
    text_guard: bool = True
    text_guard_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    # #119: blend back toward the plain upscale — SAME default/bounds as
    # DevelopSpec.ai_enhance_blend, which owns the rationale.
    ai_enhance_blend: float = Field(default=0.5, ge=0.0, le=1.0)
    ai_enhance_amount: float | None = Field(default=None, ge=0.1, le=0.97)
    ai_enhance_instruction: str | None = None
    # Synthetic depth-of-field: SAME type/default/bounds as DevelopSpec.aperture
    # (Field(ge=0.0, le=1.0) here reproduces DevelopSpec's own
    # _validate_aperture field_validator bound — a client request with
    # aperture < 0.0 or > 1.0 is rejected as 422 before ever reaching
    # DevelopSpec). 0.0 (default) = off.
    aperture: float = Field(default=0.0, ge=0.0, le=1.0)
    # Fast/Balanced/Best develop-speed control — SAME type/default as
    # DevelopSpec.quality: None (default) falls back to the persisted
    # Settings.default_quality; an explicit value here always wins. See
    # xgen.develop.pipeline.QUALITY_PRESETS.
    quality: QualityLevel | None = None
    output_format: DevelopFormat = "png"
    jpeg_quality: int | None = None
    source_path: Path | None = Field(
        None,
        description=(
            "Trusted server-local source path, used instead of a multipart "
            "file upload. Requires api_allow_local_paths=True."
        ),
    )


class DevelopJobResponse(BaseModel):
    """Response body for POST /v1/develop (immediate, before the pipeline runs).

    Why: Mirrors JobSubmitResponse but is kept distinct for OpenAPI clarity —
         develop jobs and generate jobs are documented as separate operations.
    What: job_id is a UUID string. status is always "queued" on submit.
    Test: Assert job_id is non-empty string; assert status == "queued".
    """

    job_id: str
    status: str  # always "queued" at submit time


class StyleApplyRequest(BaseModel):
    """JSON 'spec' part of POST /v1/style/apply — mirrors DevelopSpecBody's role.

    Why: Applying a style template needs the template name plus optional
         per-run overrides (instruction/guidance/steps), and a source image
         supplied either via multipart upload (primary mode) or a trusted
         server-local path (source_path, gated by api_allow_local_paths —
         same duality as POST /v1/develop's `spec.source_path`).
    What: template_name is required (min_length=1) — resolved via
         find_style_template at request-handling time (a schema cannot see
         the loader, so an unknown template surfaces as a 404/422 from the
         route, not from this schema). instruction_override/guidance/steps/
         target_long_edge mirror xgen.styles.apply.apply_style's own override
         parameters (None = use the template's own value, then the built-in
         default for target_long_edge — see
         xgen.styles.apply.DEFAULT_TARGET_LONG_EDGE). source_path is a
         server-local filesystem path; only honoured when
         AppConfig.api_allow_local_paths is True (enforced by the route, not
         by this schema — see post_style_apply).
    Test: A body with only template_name validates. template_name="" raises
         ValidationError (422). guidance=-1.0 raises ValidationError.
         target_long_edge=100 or target_long_edge=4000 raises ValidationError
         (outside [256, 2048]). A body with source_path set but no file part
         is accepted by the schema (the route enforces api_allow_local_paths).
    """

    template_name: str = Field(..., min_length=1, description="Style template name to apply")
    instruction_override: str | None = Field(
        default=None, description="Replace the template's instruction for this run only"
    )
    guidance: float | None = Field(default=None, gt=0.0, description="Override guidance scale")
    steps: int | None = Field(default=None, gt=0, description="Override inference steps")
    target_long_edge: int | None = Field(
        default=None,
        ge=256,
        le=2048,
        description=(
            "Override the render-canvas long-edge (px) for this run only; "
            "None = template's target_long_edge, else the built-in default (1024)."
        ),
    )
    source_path: Path | None = Field(
        None,
        description=(
            "Trusted server-local source image path, used instead of a multipart "
            "file upload. Requires api_allow_local_paths=True."
        ),
    )


class StyleApplyJobResponse(BaseModel):
    """Response body for POST /v1/style/apply (immediate, before generation starts).

    Why: Mirrors DevelopJobResponse/JobSubmitResponse but is kept distinct for
         OpenAPI clarity — style-apply jobs are documented as their own operation.
    What: job_id is a UUID string. status is always "queued" on submit.
    Test: Assert job_id is non-empty string; assert status == "queued".
    """

    job_id: str
    status: str  # always "queued" at submit time


class StyleTemplateBody(BaseModel):
    """Request body for POST/PUT /v1/style/templates[/{name}] — mirrors StyleTemplateSpec.

    Why: A separate API-layer schema (rather than reusing StyleTemplateSpec
         directly as a FastAPI body type) keeps the REST contract explicit in
         the OpenAPI docs and insulates xgen.styles.schema from FastAPI/
         pydantic request-body quirks — same rationale as DevelopSpecBody
         mirroring DevelopSpec field-for-field.
    What: Field-for-field mirror of StyleTemplateSpec (name, description,
         instruction, model, steps, guidance, image_strength,
         target_long_edge, reference_thumbnail, example_image, tags). The
         route builds a StyleTemplateSpec from this body (which re-runs
         StyleTemplateSpec's own validators — "must do something" /
         absolute-path rejection / target_long_edge range) and persists it
         via xgen.styles.loader.save_style_template (user tier only).
    Test: A body with only name+instruction validates. instruction="   "
         flows into StyleTemplateSpec construction and raises a 422
         ValidationError from the route (schema-level min_length=3 alone
         would NOT catch whitespace-only — the route re-validates via
         StyleTemplateSpec, which does). target_long_edge=100 raises a 422
         ValidationError.
    """

    name: str = Field(..., min_length=1)
    description: str = ""
    instruction: str = Field(..., min_length=3)
    model: str = "dev-kontext"
    steps: int | None = Field(default=None, gt=0)
    guidance: float | None = Field(default=None, gt=0.0)
    image_strength: float | None = None
    target_long_edge: int | None = Field(default=None, ge=256, le=2048)
    reference_thumbnail: str | None = None
    example_image: str | None = None
    tags: list[str] = Field(default_factory=list)


class StyleTemplateInfo(BaseModel):
    """Summary of one style template for GET /v1/style/templates.

    Why: Callers need to know which template names are valid and where each
         comes from before submitting a StyleApplyRequest — mirrors ModelInfo's
         role for GET /v1/models.
    What: name/source_root/model/steps/guidance/target_long_edge/description/
         tags mirror the matching xgen.styles.schema.StyleTemplateSpec
         fields. has_reference_thumbnail is True when the template resolved a
         reference_thumbnail path (the actual image is not embedded here).
    Test: Assert name is non-empty; assert source_root in
         {"project", "global", "builtin"}.
    """

    name: str
    source_root: str
    model: str
    steps: int | None
    guidance: float | None
    target_long_edge: int | None
    description: str
    tags: list[str]
    has_reference_thumbnail: bool


class StyleTemplateDetail(BaseModel):
    """Full resolved detail of one style template for GET/POST/PUT /v1/style/templates[/{name}].

    Why: Callers (agents, a future UI) need the full instruction and resolved
         asset paths before applying or editing a template — mirrors
         xgen.styles.schema.ResolvedStyleTemplate but as an API-safe response
         body (Path fields serialise to plain strings over JSON).
    What: Field-for-field mirror of StyleTemplateSpec plus source_root/
         source_dir (which tier the template came from) and the resolved
         absolute reference_thumbnail/example_image paths (None when unset).
         reference_thumbnail_relative carries the RAW, template-dir-relative
         string exactly as stored in template.yaml (StyleTemplateSpec.
         reference_thumbnail) — distinct from reference_thumbnail (the
         resolved absolute Path) because StyleTemplateBody.reference_thumbnail
         must be relative. Without this field, an edit-then-save round-trip
         (GET detail -> PUT body) has no relative value to send back and
         silently wipes the thumbnail reference on save.
    Test: Assert instruction is non-empty; assert source_root in
         {"project", "global", "builtin"}. A template with
         reference_thumbnail: "thumb.png" in its YAML resolves
         reference_thumbnail_relative == "thumb.png" (not an absolute path).
    """

    name: str
    description: str
    instruction: str
    model: str
    steps: int | None
    guidance: float | None
    image_strength: float | None
    target_long_edge: int | None
    tags: list[str]
    source_root: str
    source_dir: Path
    reference_thumbnail: Path | None
    reference_thumbnail_relative: str | None = None
    example_image: Path | None


class InfographicRequest(BaseModel):
    """Request body for POST /v1/infographic.

    Why: Defines the safe subset of InfographicSpec exposed via REST. JSON-only
         (no file upload) — the simplest shape, mirroring GenerateRequest — since
         an infographic is generated purely from a text prompt.
    What: prompt is required (min 3 chars). format is one of
         markdown/mermaid/svg/png (default markdown). width/height are optional
         raster dimensions, only meaningful for format="png" (the built
         InfographicSpec's own model_validator rejects them on other formats,
         surfaced as a 400 by the route). model optionally overrides the
         configured OpenRouter slug. output_dir is intentionally NOT exposed —
         the server always controls the write directory (same stance as
         DevelopSpecBody).
    Test: prompt="" raises ValidationError. format="gif" raises ValidationError.
         prompt="the water cycle" with no other fields validates. width=100 with
         format="png" validates; the non-png dimension check happens when the
         InfographicSpec is built in the seam.
    """

    prompt: str = Field(..., min_length=3, description="Infographic topic/prompt")
    format: Literal["markdown", "mermaid", "svg", "png"] = Field(
        "markdown", description="Output format: markdown, mermaid, svg, or png"
    )
    width: int | None = Field(None, ge=64, le=8192, description="Raster width in px (png only)")
    height: int | None = Field(None, ge=64, le=8192, description="Raster height in px (png only)")
    model: str | None = Field(None, description="OpenRouter model slug override")


class InfographicJobResponse(BaseModel):
    """Response body for POST /v1/infographic (immediate, before generation).

    Why: Mirrors JobSubmitResponse/DevelopJobResponse but kept distinct for
         OpenAPI clarity — infographic jobs are documented as their own operation.
    What: job_id is a UUID string. status is always "queued" on submit.
    Test: Assert job_id is non-empty string; assert status == "queued".
    """

    job_id: str
    status: str  # always "queued" at submit time


class VideoExtendSpecBody(BaseModel):
    """JSON 'spec' part of POST /v1/video/extend — VideoExtendSpec minus source.

    Why: Mirrors xgen.video_extend.pipeline.VideoExtendSpec field-for-field so
         the API and the CLI/Python-API share identical validation semantics,
         while keeping two fields out of client control:
           - source: supplied out-of-band, either the uploaded `file` part
             (primary mode) or source_path below (trusted mode only).
           - output_dir: always server-controlled (config.get_output_dir) —
             letting a client dictate an arbitrary server-side write directory
             is an unnecessary attack surface.
    What: prompt, when set, is the continuation prompt used directly (the vision
         captioning step is SKIPPED). frames/fps/seed/width/height are optional
         generation overrides (None = backend default). vision_model optionally
         overrides config.video_extend_vision_model (the model that captions the
         last frame when no prompt is supplied). backend selects the
         continuation-clip generator: "local" (default — Wan2.1 I2V on this
         machine, the original behaviour) or "cloud" (a cloud i2v provider from
         the last frame inlined as base64). provider/cloud_model/duration_s apply
         only to the cloud backend (provider default "atlascloud"; frames/fps are
         ignored by the cloud provider). source_path is a trusted server-local
         video path, only honoured when AppConfig.api_allow_local_paths is True
         (enforced by the route, not by this schema — a schema cannot see
         config). Every field MUST be kept in sync with VideoExtendSpec's own
         fields.
    Test: A body with only defaults validates (backend defaults "local").
         frames=41/seed=7 flow into the built VideoExtendSpec. prompt="pan left
         slowly" flows through and suppresses the vision step. backend="cloud"
         routes to the cloud i2v provider. See tests/test_video_extend_api.py.
    """

    prompt: str | None = Field(
        None, description="Continuation prompt; when set, skips vision captioning"
    )
    frames: int | None = Field(None, gt=0, description="Wan I2V frame count (default 81; 4n+1)")
    fps: int | None = Field(None, gt=0, description="Output FPS override (Wan uses 16 natively)")
    seed: int | None = Field(None, ge=0, description="Base RNG seed for the continuation clip")
    width: int | None = Field(None, gt=0, description="Clip width px (default: source dimensions)")
    height: int | None = Field(
        None, gt=0, description="Clip height px (default: source dimensions)"
    )
    vision_model: str | None = Field(
        None, description="OpenRouter vision model slug override for last-frame captioning"
    )
    backend: Literal["local", "cloud"] = Field(
        "local", description="Continuation-clip backend: 'local' Wan2.1 I2V or 'cloud' i2v provider"
    )
    provider: Literal["together", "atlascloud"] = Field(
        "atlascloud", description="Cloud i2v provider (cloud backend only)"
    )
    cloud_model: str = Field(
        "alibaba/wan-2.7/image-to-video",
        description="Cloud i2v model slug (cloud backend only)",
    )
    duration_s: float | None = Field(
        None,
        gt=0,
        description="Cloud clip duration in seconds (cloud backend only; None = default)",
    )
    source_path: Path | None = Field(
        None,
        description=(
            "Trusted server-local source video path, used instead of a multipart "
            "file upload. Requires api_allow_local_paths=True."
        ),
    )


class VideoExtendJobResponse(BaseModel):
    """Response body for POST /v1/video/extend (immediate, before the pipeline runs).

    Why: Mirrors DevelopJobResponse/JobSubmitResponse but kept distinct for
         OpenAPI clarity — video-extend jobs are documented as their own
         operation.
    What: job_id is a UUID string. status is always "queued" on submit.
    Test: Assert job_id is non-empty string; assert status == "queued".
    """

    job_id: str
    status: str  # always "queued" at submit time


class CloudVideoRequest(BaseModel):
    """Request body for POST /v1/video/generate (cloud text-to-video, MVP: t2v only).

    Why: Defines the safe subset of CloudVideoSpec exposed via REST. JSON-only
         (no file upload) — text-to-video is generated purely from a prompt, so
         there is no multipart shape (mirrors InfographicRequest, NOT the
         multipart VideoExtendSpecBody). image-to-video is phase 2 and has no
         field here.
    What: prompt is required (min 3 chars). provider selects the cloud backend
         ("together" or "atlascloud"). model is the provider-facing model slug
         (see GET /v1/video/models). width/height/duration_s are optional
         generation overrides (all > 0); seed is optional (>= 0). output_dir is
         intentionally NOT exposed — the server always controls the write
         directory (same stance as InfographicRequest/VideoExtendSpecBody).
    Test: prompt="" raises ValidationError. provider="bogus" raises
         ValidationError. prompt="a red fox", provider="atlascloud",
         model="alibaba/wan-2.7/text-to-video" validates. duration_s=0 raises.
    """

    prompt: str = Field(..., min_length=3, description="Text prompt for video generation")
    provider: Literal["together", "atlascloud"] = Field(
        ..., description="Cloud video provider: 'together' or 'atlascloud'"
    )
    model: str = Field(..., description="Provider model slug (see GET /v1/video/models)")
    width: int | None = Field(
        None, gt=0, description="Output width in px (mapped to a provider preset)"
    )
    height: int | None = Field(
        None, gt=0, description="Output height in px (mapped to a provider preset)"
    )
    duration_s: float | None = Field(
        None, gt=0, description="Clip duration in seconds; None = provider default"
    )
    seed: int | None = Field(None, ge=0, description="RNG seed; None = random")


class CloudVideoJobResponse(BaseModel):
    """Response body for POST /v1/video/generate (immediate, before the render runs).

    Why: Mirrors VideoExtendJobResponse/InfographicJobResponse but kept distinct
         for OpenAPI clarity — cloud-video jobs are documented as their own
         operation.
    What: job_id is a UUID string. status is always "queued" on submit.
    Test: Assert job_id is non-empty string; assert status == "queued".
    """

    job_id: str
    status: str  # always "queued" at submit time


class VideoModelInfo(BaseModel):
    """Summary of one cloud text-to-video model for GET /v1/video/models.

    Why: The Video page needs valid model names AND which provider serves each
         one so a provider/model dropdown can be populated and filtered. Mirrors
         ModelInfo's role for image models.
    What: name is the provider-facing model slug. provider is the registry key
         ("together"/"atlascloud"). kind is "t2v" for every MVP model.
         default_duration_s is the provider's default clip length (or null).
         moderated mirrors VideoProviderModelSpec.moderated (informational badge
         only; no MVP model sets it).
    Test: Assert provider in {"together","atlascloud"}; assert kind == "t2v".
    """

    name: str
    provider: str
    kind: str = "t2v"
    default_duration_s: float | None = None
    moderated: bool = False


class ModelInfo(BaseModel):
    """Summary of one model for GET /v1/models (local or cloud provider).

    Why: Callers need to know which model names are valid, their defaults, and
         which provider serves them before submitting a GenerateRequest. The
         provider field lets the Generate UI filter models by the selected
         provider toggle.
    What: name is the CLI/API model key. kind is "t2i" or "edit".
         default_steps and default_guidance mirror ModelSpec fields.
         provider is "local" for MODEL_REGISTRY entries and "fireworks" for the
         cloud FLUX models. supports_img2img reflects the serving provider's
         capability (local = True, together/atlascloud = True, fireworks = False);
         it is provider-level, so the UI distinguishes a source-image-taking model
         by kind=="edit" for cloud providers. moderated mirrors
         ProviderModelSpec.moderated (default False for local models, which
         have no provider-side content filter) — informational only, surfaced
         by the Generate UI as a badge; it never blocks selection. max_images
         mirrors ProviderModelSpec.max_images (#108) — the max source images an
         edit model accepts (1 for t2i/local/single-image edit; 3 or 6 for the
         AtlasCloud multi-image edit models). The Generate UI reads it to offer
         up to N uploads and to reject an over-limit submission client-side.
    Test: Assert name matches a MODEL_REGISTRY key for local entries.
         Assert kind in {"t2i", "edit"}. Assert provider in
         {"local","fireworks","together","atlascloud"}. Assert max_images >= 1.
    """

    name: str
    kind: str
    default_steps: int
    default_guidance: float | None
    provider: str = "local"
    supports_img2img: bool = True
    moderated: bool = False
    max_images: int = 1


class HealthResponse(BaseModel):
    """Response body for GET /v1/health.

    Why: Standard health endpoint for load balancers, scripts, and monitoring.
    What: status is "ok" when the server is running. version is xgen.__version__.
         worker_running is True when the background job worker thread is alive.
    Test: Assert status == "ok" on a fresh app. Assert version is non-empty string.
    """

    status: str
    version: str
    worker_running: bool


class OutputStatusResponse(BaseModel):
    """Response body for GET /v1/output/status.

    Why: The default output root lives on a REMOVABLE volume, so "can anything be
         written right now" is a question whose answer changes while the app is
         running. Before #116 nothing could ask it — the only check ran at job
         submission, after the user had already done the work. This is the shape
         the UI banner polls.
    What: available is False when the pre-flight guard rejects the configured
         directory. reason is an xgen.output_guard.OutputDirReason value (plus
         "ok" when available), so a client branches on a code rather than on
         prose. path is the directory a job would actually write into; root is the
         configured output root, which is what the Settings page changes and
         therefore what an alert should name. message is the guard's own text —
         null when available.
    Test: tests/test_output_status_api.py.
    """

    available: bool
    reason: str
    path: str
    root: str
    message: str | None = None


class ErrorResponse(BaseModel):
    """Structured error body for 4xx/5xx responses.

    Why: Consistent error format lets callers handle errors uniformly without
         parsing unstructured text.
    What: error is a short error code/type. detail is the human-readable message.
    Test: Assert error is non-empty for any error response.
    """

    error: str
    detail: str


class SettingsBody(BaseModel):
    """Partial-update request body for PUT /v1/settings.

    Why: Every field is optional so a caller can update just one setting
         (e.g. only idle_ttl_seconds) without re-sending the whole state —
         xgen.settings_store.SettingsStore.update() merges this onto the
         current persisted settings before re-validating the whole model.
    What: Mirrors xgen.settings_store.Settings field-for-field, with the same
         idle_ttl_seconds bounds (MIN_IDLE_TTL_SECONDS..MAX_IDLE_TTL_SECONDS)
         re-declared here so an out-of-range value is rejected as a 422 by
         FastAPI's own request validation, before ever reaching SettingsStore.
         ai_enhance_max_long_edge mirrors xgen.settings_store.Settings'
         own field_validator: 0 (uncapped) or
         [MIN_AI_ENHANCE_MAX_LONG_EDGE, MAX_AI_ENHANCE_MAX_LONG_EDGE].
    Test: A body with only idle_ttl_seconds validates; keep_warm/debug_logs/
         default_quality/ai_enhance_max_long_edge stay None (untouched by the
         update). idle_ttl_seconds=10 raises a 422 ValidationError (below
         MIN_IDLE_TTL_SECONDS). default_quality="bogus" raises a 422
         ValidationError (not a QualityLevel). ai_enhance_max_long_edge=100
         raises a 422 ValidationError (below MIN_AI_ENHANCE_MAX_LONG_EDGE and
         not 0); ai_enhance_max_long_edge=0 validates. theme="dark" validates;
         theme="bogus" raises a 422 ValidationError (not a ThemeMode).
    """

    keep_warm: bool | None = None
    idle_ttl_seconds: int | None = Field(
        default=None, ge=MIN_IDLE_TTL_SECONDS, le=MAX_IDLE_TTL_SECONDS
    )
    debug_logs: bool | None = None
    default_quality: QualityLevel | None = None
    ai_enhance_max_long_edge: int | None = None
    theme: ThemeMode | None = None
    #: New/absolute output root directory. When provided, PUT /v1/settings
    #: expands (~), resolves, CREATES it (mkdir -p) and verifies it is a
    #: writable directory before persisting — an un-creatable/unwritable path
    #: is rejected as a 422 there (not validated for existence here, since the
    #: whole point is to create it). None/omitted leaves the persisted value
    #: untouched (model_dump(exclude_none=True) drops it). See
    #: xgen.api.app.put_settings and xgen.settings_store.Settings.output_root.
    output_root: str | None = None
    #: Image system prompt fields — mirror xgen.settings_store.Settings. All
    #: optional so a partial PUT touches only what it sends; None/omitted is
    #: dropped by model_dump(exclude_none=True), while "" IS sent through (a
    #: valid persisted value meaning "no positive/negative directive").
    #: image_system_prompt_enabled=false is the master switch that suppresses
    #: both persisted directives while keeping their text.
    image_system_prompt: str | None = None
    image_negative_prompt: str | None = None
    image_system_prompt_enabled: bool | None = None

    @field_validator("ai_enhance_max_long_edge")
    @classmethod
    def _validate_ai_enhance_max_long_edge(cls, v: int | None) -> int | None:
        """Reject any value other than None (untouched), 0 (uncapped), or the
        sane [MIN, MAX] band — mirrors xgen.settings_store.Settings' own
        validator so an out-of-range PUT is rejected here (422) before ever
        reaching SettingsStore.

        Test: See SettingsBody's own Test note.
        """
        if v is None or v == 0:
            return v
        if not (MIN_AI_ENHANCE_MAX_LONG_EDGE <= v <= MAX_AI_ENHANCE_MAX_LONG_EDGE):
            raise ValueError(
                "ai_enhance_max_long_edge must be 0 (uncapped) or in "
                f"[{MIN_AI_ENHANCE_MAX_LONG_EDGE}, {MAX_AI_ENHANCE_MAX_LONG_EDGE}], got {v}"
            )
        return v


class SettingsResponse(BaseModel):
    """Response body for GET/PUT /v1/settings — persisted settings + live status.

    Why: A caller (the desktop app's settings panel) needs both what is
         PERSISTED (keep_warm/idle_ttl_seconds/debug_logs/default_quality) and
         what is happening RIGHT NOW (is a model actually warm/resident, how
         much memory is it using) in one call, rather than combining two
         separate endpoints.
    What: keep_warm/idle_ttl_seconds/debug_logs/default_quality/
         ai_enhance_max_long_edge/theme mirror xgen.settings_store.Settings.
         warm_active reflects WarmModelManager.warm_active (True only while
         the outer render lock is held warm). resident_models lists the
         GeneratorCache keys currently populated (e.g. ["kontext",
         "seedvr2"]) — empty when not warm. active_memory_gb is MLX's
         current active-memory figure (via xgen._mlx_shim.get_active_memory),
         0.0 when MLX is unavailable or no memory is currently active.
    Test: A fresh server (no jobs run yet) returns warm_active=False,
         resident_models=[], default_quality="balanced",
         ai_enhance_max_long_edge=4096. After a warm_now() control job
         completes, warm_active=True and resident_models is non-empty.
    """

    keep_warm: bool
    idle_ttl_seconds: int
    debug_logs: bool
    default_quality: QualityLevel
    ai_enhance_max_long_edge: int
    theme: ThemeMode
    #: The currently-persisted output root override (an absolute path), or null
    #: when unset — in which case outputs fall back to AppConfig.output_dir /
    #: XGEN_OUTPUT_DIR. output_root_effective is the actual root in use right
    #: now (the persisted override when set, else the effective default), so a
    #: caller can display "where outputs go" without re-deriving the fallback.
    output_root: str | None
    output_root_effective: str
    #: Image system prompt — mirrors xgen.settings_store.Settings. The GENERATE
    #: UI pre-fills its Advanced field pair from these; the Settings page edits
    #: them directly. image_system_prompt is the POSITIVE directive appended to
    #: every image prompt; image_negative_prompt is the NEGATIVE list merged in
    #: for guidance models only; image_system_prompt_enabled is the master
    #: switch for both persisted defaults.
    image_system_prompt: str
    image_negative_prompt: str
    image_system_prompt_enabled: bool
    #: Private-vault status. vault_enabled is the PERSISTED bookkeeping flag
    #: (the user has opened the vault at least once); vault_unlocked is the LIVE
    #: process-memory state (xgen.vault.is_unlocked()) — computed like
    #: warm_active, never persisted, and reset to False on restart. See
    #: xgen.vault.
    vault_enabled: bool
    vault_unlocked: bool
    #: Live warm-model status (never persisted). warm_active is True only while
    #: the render lock is held warm; resident_models lists the currently-cached
    #: generator keys (empty when cold); active_memory_gb is MLX's active-memory
    #: figure (0.0 when MLX is unavailable).
    warm_active: bool
    resident_models: list[str]
    active_memory_gb: float


class VaultUnlockBody(BaseModel):
    """Request body for POST /v1/vault/unlock — the session passphrase.

    Why: The passphrase is the sparsebundle key, entered fresh each session. It
         is used only to attach the encrypted image and is NEVER persisted,
         logged, or echoed back.
    What: A single required `password` string. No validation beyond presence —
         a wrong password surfaces as a 401 from the unlock route, not a 422
         here.
    Test: {"password": "..."} validates; an empty body is a 422 (missing field).
    """

    password: str


class VaultStatusResponse(BaseModel):
    """Response body for POST /v1/vault/unlock and /v1/vault/lock.

    Why: A minimal, secret-free acknowledgement of the new lock state so the
         front end can flip its "🔒 Private" affordance.
    What: `unlocked` is the resulting live state — True after a successful
         unlock, False after lock.
    Test: unlock -> {"unlocked": true}; lock -> {"unlocked": false}.
    """

    unlocked: bool
