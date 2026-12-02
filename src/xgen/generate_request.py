"""GenerateRequest — the generate contract shared by the API and provider layers.

Why: `xgen.providers.*` and `xgen.api.*` both need this one type: the API layer
     parses it off the wire, the provider layer consumes it. Defining it inside
     `xgen.api.schemas` made the providers import the API PACKAGE, and
     `xgen/api/__init__.py` eagerly imports the whole FastAPI app — whose routers
     import `xgen.providers.registry` — so a type-only need closed a real runtime
     cycle and every module under `xgen/providers/` failed to cold-import
     (`ImportError: cannot import name 'ImageProvider' from partially initialized
     module 'xgen.providers.base'`). This module depends on nothing but
     `xgen.controls`, so both layers can import it freely and the provider layer
     no longer reaches up into the API layer. Same shape as `xgen.media_type`.
What: The `GenerateRequest` pydantic model, unchanged in fields and validation.
     `xgen.api.schemas` re-exports it, so `from xgen.api.schemas import
     GenerateRequest` — the import every route, job, and test already uses —
     keeps working and stays the API-facing name.
Test: tests/test_provider_cold_import.py cold-imports every `xgen.providers.*`
     module in a fresh interpreter (the cycle this file breaks). Field/validation
     behaviour is covered by the existing tests/test_rest_api.py and
     tests/test_providers.py suites, which import it via `xgen.api.schemas`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from xgen.controls import GenerationControls


class GenerateRequest(BaseModel):
    """Request body for POST /v1/generate.

    Why: Defines the safe subset of generate_image() parameters exposed via REST,
         plus the cloud-provider selector. Text-to-image parameters for both the
         local MLX provider and the Fireworks cloud provider are included; local
         img2img is supported via an uploaded source image (multipart mode — the
         route sets image_path server-side), not a client-supplied path.
    What: Prompt is required (min 3 chars). model defaults to "dev". All dimension
         and step params are optional — the local seam passes None to let
         generate_image() apply per-model defaults from the registry. provider
         selects which xgen.providers adapter runs ("local" default, or
         "fireworks"). aspect_ratio is the Fireworks-only aspect enum
         (Fireworks takes aspect_ratio, not width/height); the local provider
         ignores it and uses width/height. image_path/image_strength drive
         img2img — image_path is populated by the multipart route from the
         uploaded file (NEVER a client-supplied filesystem path over JSON). It is
         honoured by the LOCAL provider (strength-based img2img on any model) and
         by a CLOUD image-EDIT model (Together/AtlasCloud Kontext/edit families,
         which inline the source as a base64 data-URI); a cloud t2i model given a
         source image is rejected. image_strength applies only to LOCAL img2img.
    Test: prompt="" raises ValidationError. seed=-1 raises ValidationError.
         prompt="a fox" with no other fields validates successfully, with
         provider defaulting to "local". provider="fireworks" validates;
         provider="bogus" raises ValidationError.
    """

    prompt: str = Field(..., min_length=3, description="Text prompt for image generation")
    model: str = Field("dev", description="Model name (see GET /v1/models)")
    provider: Literal["local", "fireworks", "together", "atlascloud"] = Field(
        "local",
        description=(
            "Image provider: 'local' (MLX), 'fireworks' (cloud), 'together' "
            "(cloud), or 'atlascloud' (cloud)"
        ),
    )
    seed: int | None = Field(None, ge=0, description="RNG seed; None = random")
    steps: int | None = Field(None, ge=1, description="Diffusion steps; None = model default")
    width: int | None = Field(None, ge=64, description="Output width in pixels (local provider)")
    height: int | None = Field(None, ge=64, description="Output height in pixels (local provider)")
    guidance: float | None = Field(None, ge=0.0, description="Guidance scale; None = model default")
    aspect_ratio: str | None = Field(
        None,
        description=(
            "Fireworks-only aspect ratio enum (e.g. '1:1', '16:9', '9:16'); "
            "ignored by the local provider, which uses width/height."
        ),
    )
    # Server-populated (multipart route only): the on-disk path of an uploaded
    # source image for LOCAL img2img. Never accepted from a JSON body directly —
    # the route sets it after streaming the upload to the scratch dir.
    image_path: str | None = Field(
        None, description="Server-side img2img source path (set by the multipart route)"
    )
    # Server-populated (multipart route only): the on-disk paths of MULTIPLE
    # uploaded source images for a multi-image cloud EDIT model (#108 — e.g.
    # google/nano-banana-2/edit composing several inputs). Never accepted from a
    # JSON body directly. Backward-compatible: a single upload sets image_path
    # only (image_paths stays None); a multi-upload sets image_paths AND
    # image_path (to the first) so single-image consumers keep working. Read the
    # unified list via all_image_paths.
    image_paths: list[str] | None = Field(
        None, description="Server-side multi-image edit source paths (set by the multipart route)"
    )
    image_strength: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Img2img denoising strength 0.0-1.0 (local provider, requires a source image)",
    )
    disable_moderation: bool | None = Field(
        None,
        description=(
            "Per-request override for provider-side content moderation "
            "(cloud providers only). None = use the server default "
            "(config.disable_moderation). True disables the provider's safety "
            "filter; the provider still enforces its Terms of Service."
        ),
    )
    controls: GenerationControls | None = Field(
        default=None,
        description=(
            "Structured visual-style controls (camera, lighting, illustration). "
            "Merged into the prompt before generation; null = no structured controls."
        ),
    )
    #: Per-request image-system-prompt overrides (tri-state, LOCAL provider only —
    #: injected at the build_image_request choke point). null (default) inherits
    #: the persisted Settings.image_system_prompt / image_negative_prompt (when
    #: image_system_prompt_enabled); "" explicitly disables the system prompt for
    #: THIS request; a non-empty string overrides it for THIS request. See
    #: xgen.request_builder.build_image_request.
    system_prompt: str | None = Field(
        None,
        description=(
            "Per-request positive system-prompt override (local provider). "
            "null = inherit persisted default; '' = disable; text = override."
        ),
    )
    system_negative_prompt: str | None = Field(
        None,
        description=(
            "Per-request negative system-prompt override (local provider; guidance "
            "models only). null = inherit persisted default; '' = disable; text = override."
        ),
    )

    @property
    def all_image_paths(self) -> list[str]:
        """Return every source-image path for this request, in order (#108).

        Why: A request may carry ONE source image (image_path — local img2img or
             a single-image cloud edit) or MANY (image_paths — a multi-image
             cloud edit model). Providers and the route need the unified list
             without re-deriving the fallback each time.
        What: image_paths when it is set and non-empty; else [image_path] when
             image_path is set; else [].
        Test: image_path only -> [that]; image_paths=[a,b] -> [a,b]; neither -> [].
        """
        if self.image_paths:
            return list(self.image_paths)
        if self.image_path is not None:
            return [self.image_path]
        return []
