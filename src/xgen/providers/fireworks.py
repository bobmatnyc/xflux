"""FireworksProvider — Fireworks.ai cloud text-to-image adapter (v1: t2i only).

!!! IMAGE INFERENCE ENTITLEMENT-BLOCKED — READ BEFORE RELYING ON THIS PROVIDER !!!
    Retested 2026-07-12 with a FUNDED account ($168 prepaid balance). Result:
    the key is valid for the CONTROL PLANE — GET /inference/v1/models returns
    HTTP 200 and STILL LISTS flux-1-schnell-fp8 — but the image inference call
    POST .../flux-1-schnell-fp8/text_to_image STILL returns HTTP 401
    Unauthorized, while a WRONG model slug returns 404. That 401-vs-404 split
    isolates the failure to a specific IMAGE-INFERENCE entitlement/deprecation
    block on the account: it is NOT a billing problem (account funded), NOT a
    bad key (control plane works), and NOT a code bug (a bad slug 404s as
    expected). The earlier 2026-07-11 run saw the same 401; a docs.fireworks.ai
    changelog entry (2026-06-10) states image generation is deprecated, which is
    consistent with this account-level block. Consequence: this adapter is built
    to the DOCUMENTED response shape but has NOT been observed producing a real
    image. It is kept REGISTERED and functional-on-paper — it will work
    unchanged if/when Fireworks re-enables image inference for the account. It
    FAILS CLEANLY — selecting provider="fireworks" surfaces the real HTTP
    status/body as a clear failed-job error (never a fabricated result). For a
    verified-working cloud path use provider="together" (TogetherProvider); the
    local (MLX) provider is the verified-working on-device path.

Why: Adds a cloud image backend behind the same ImageProvider interface as the
     local MLX path, so the Generate UI and the /v1/generate route can offload a
     render to Fireworks' synchronous FLUX workflow endpoint without any change
     to the job queue or result-download endpoints. This is an optional
     network provider (alongside OpenRouter, Together and AtlasCloud) —
     it runs ONLY when a request explicitly selects
     provider="fireworks".
What: generate() POSTs to the synchronous FLUX workflow text_to_image endpoint
     with Bearer auth, decodes the returned image, saves a PNG (standard stem)
     under config.get_output_dir("images"), writes the SAME Generate-shape JSON
     sidecar the local path writes PLUS provider="fireworks" and the request
     params (so the gallery provenance panel shows it), and returns an
     ImageResult. Errors are actionable: a missing key names FIREWORKS_API_KEY /
     .env.local; a CONTENT_FILTERED finish reason surfaces as a clear moderation
     error; any non-2xx response surfaces its status + body. supports_img2img is
     False — an uploaded source image is rejected with a clear message (v1 is
     text-to-image only; img2img is delivered via the LOCAL provider).

     Response shape: Fireworks' documented synchronous shape is JSON
     {base64, finishReason, seed}. This adapter decodes that primary shape and
     ALSO falls back to a raw image/* body (bytes) defensively, so it is robust
     to either serialisation. The API key is NEVER logged.

     Moderation: when config.disable_moderation is True the request body sets
     the documented provider-side safety_check=False; this controls PROVIDER
     filters only and never exempts the caller from Fireworks' Terms of Service,
     which Fireworks still enforces independently.

     TODO(kontext/i2i): the async Kontext / image-to-image workflow endpoints
     are intentionally out of v1 scope — a future provider method can add them
     without touching this t2i path.
Test: With httpx.post monkeypatched to return a fake JSON base64 response,
     generate() decodes it, saves a PNG + sidecar (with provider="fireworks"),
     and returns an ImageResult — never touching the network. A missing key
     raises with "FIREWORKS_API_KEY" in the message; finishReason
     "CONTENT_FILTERED" raises a moderation error; an uploaded image_path
     raises a text-to-image-only error. The request body includes
     safety_check=False when disable_moderation is True and omits it otherwise.
"""

from __future__ import annotations

import base64
import binascii
import random
from typing import TYPE_CHECKING, Any, ClassVar

from xgen.config import AppConfig
from xgen.generate_request import GenerateRequest
from xgen.media_type import parsed_media_type
from xgen.models import ImageResult
from xgen.providers.base import ImageProvider, ProviderModelSpec

if TYPE_CHECKING:
    from xgen.generators.image import StepProgressCallback

#: Synchronous FLUX workflow text-to-image endpoint template. {model} is a bare
#: model slug (e.g. "flux-1-schnell-fp8") under the shared "fireworks" account.
_ENDPOINT_TEMPLATE = (
    "https://api.fireworks.ai/inference/v1/workflows/"
    "accounts/fireworks/models/{model}/text_to_image"
)

#: Aspect-ratio enum Fireworks accepts for FLUX t2i (it takes aspect_ratio, NOT
#: width/height). Requests outside this set are rejected before the network call.
_ALLOWED_ASPECT_RATIOS: frozenset[str] = frozenset(
    {"1:1", "16:9", "9:16", "3:2", "2:3", "4:3", "3:4", "21:9", "9:21"}
)

#: Fallback aspect ratio when a request names none.
_DEFAULT_ASPECT_RATIO = "1:1"

#: Per-model default inference steps (distilled schnell is 4-step; dev is fuller).
_MODEL_DEFAULT_STEPS: dict[str, int] = {
    "flux-1-schnell-fp8": 4,
    "flux-1-dev": 28,
}

#: Default guidance when a request names none.
_DEFAULT_GUIDANCE: float = 3.5

#: HTTP timeout (seconds) for the synchronous generation call.
_REQUEST_TIMEOUT_SECONDS: float = 180.0

#: Upper bound for a randomly-chosen seed when the request omits one (so the
#: sidecar always records a concrete, reproducible seed).
_MAX_RANDOM_SEED: int = 2**31 - 1


class FireworksProvider(ImageProvider):
    """Fireworks.ai cloud text-to-image provider (synchronous FLUX workflows)."""

    name = "fireworks"
    supports_img2img = False
    #: Single source of truth for GET /v1/models / MCP list_models (#97) —
    #: built from _MODEL_DEFAULT_STEPS above, so the two can never drift.
    CATALOGUE: ClassVar[tuple[ProviderModelSpec, ...]] = tuple(
        ProviderModelSpec(name=model_name, default_steps=steps, default_guidance=_DEFAULT_GUIDANCE)
        for model_name, steps in _MODEL_DEFAULT_STEPS.items()
    )

    def generate(
        self,
        req: GenerateRequest,
        config: AppConfig,
        generator_cache: Any = None,
        progress_cb: StepProgressCallback | None = None,
    ) -> ImageResult:
        """Render `req` via Fireworks, save a PNG + sidecar, return an ImageResult.

        Why/What/Test: see the module docstring. generator_cache is accepted for
             interface uniformity and ignored (no on-device model to warm).
             progress_cb is likewise accepted and ignored: a cloud render is a
             single opaque HTTP call with no observable diffusion steps, so no
             per-step progress can be reported (the UI keeps its indeterminate
             sweep for cloud providers).
        """
        import httpx  # noqa: PLC0415 — lazy; keeps httpx out of import-light paths

        if req.image_path is not None:
            raise ValueError(
                "The Fireworks provider is text-to-image only in v1 and cannot "
                "accept a source image. Use the local (MLX) provider for img2img."
            )

        # #111: validate the output directory before spending a cloud API call.
        # This provider mkdir'd it only after the render came back, so an
        # unmounted output volume threw away the request AND the money, and
        # reported it as a bare OSError naming the mount point.
        from xgen.output_guard import (  # noqa: PLC0415 — lazy; mirrors this module's import policy
            ensure_output_dir_writable,
        )

        ensure_output_dir_writable(config.get_output_dir("images"))

        key = config.fireworks_api_key
        if not key:
            raise RuntimeError(
                "Fireworks provider is not configured: set FIREWORKS_API_KEY in "
                ".env.local (a git-ignored file at the project root) to use "
                "cloud generation."
            )

        model = req.model
        aspect_ratio = req.aspect_ratio or _DEFAULT_ASPECT_RATIO
        if aspect_ratio not in _ALLOWED_ASPECT_RATIOS:
            raise ValueError(
                f"Unsupported Fireworks aspect_ratio {aspect_ratio!r}. "
                f"Expected one of: {', '.join(sorted(_ALLOWED_ASPECT_RATIOS))}."
            )
        steps = req.steps if req.steps is not None else _MODEL_DEFAULT_STEPS.get(model, 4)
        guidance = req.guidance if req.guidance is not None else _DEFAULT_GUIDANCE
        seed = req.seed if req.seed is not None else random.randint(0, _MAX_RANDOM_SEED)

        body: dict[str, Any] = {
            "prompt": req.prompt,
            "aspect_ratio": aspect_ratio,
            "guidance_scale": guidance,
            "num_inference_steps": steps,
            "seed": seed,
        }
        # Provider-side moderation control ONLY (see module docstring). A
        # per-request override (req.disable_moderation) wins over the server
        # default (config.disable_moderation). The documented safety toggle for
        # the FLUX workflow endpoint is sent only when moderation is disabled so
        # the default request stays minimal.
        disable_moderation = (
            req.disable_moderation
            if req.disable_moderation is not None
            else config.disable_moderation
        )
        if disable_moderation:
            body["safety_check"] = False

        url = _ENDPOINT_TEMPLATE.format(model=model)
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            resp = httpx.post(url, headers=headers, json=body, timeout=_REQUEST_TIMEOUT_SECONDS)
        except httpx.HTTPError as exc:  # network/timeout — never leak the key
            raise RuntimeError(f"Fireworks request failed: {exc}") from exc

        image_bytes, returned_seed = _decode_fireworks_response(resp, seed)
        if returned_seed is not None:
            seed = returned_seed

        # --- Re-encode to a real PNG with the standard stem + sidecar ------- #
        # Fireworks may return JPEG bytes (or a raw image body) despite the
        # .png filename and the image/png content-type served by the result
        # endpoint (which trusts the extension, not the bytes). Re-encoding the
        # decoded image to PNG makes the file honestly match its name/type and
        # keeps it consistent with the local (MLX) provider's PNG output.
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image as PILImage  # noqa: PLC0415

        from xgen.generators.image import (  # noqa: PLC0415 — lazy; mflux stays out of import path
            _build_output_stem,
            _default_now_tag,
        )

        out_dir = config.get_output_dir("images")
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _build_output_stem(req.prompt, model, seed, _default_now_tag)
        out_path = out_dir / f"{stem}.png"

        with PILImage.open(BytesIO(image_bytes)) as opened:
            width, height = opened.size
            opened.save(out_path, format="PNG")

        import json  # noqa: PLC0415

        meta: dict[str, object] = {
            "prompt": req.prompt,
            "seed": seed,
            "model": model,
            "steps": steps,
            "guidance": guidance,
            "width": width,
            "height": height,
            "quantize": None,
            "loras": [],
            "anatomy_guard": None,
            "controls": req.controls.model_dump() if req.controls is not None else None,
            "img2img": None,
            # Cloud-provider provenance — surfaced by the gallery provenance
            # panel (see lightbox/static/app.js renderGenerateHistory).
            "provider": "fireworks",
            "aspect_ratio": aspect_ratio,
        }
        out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

        return ImageResult(
            path=out_path,
            prompt=req.prompt,
            seed=seed,
            model=model,
            steps=steps,
            guidance=guidance,
            width=width,
            height=height,
        )


def _decode_fireworks_response(resp: Any, request_seed: int) -> tuple[bytes, int | None]:
    """Extract PNG/image bytes (and any returned seed) from a Fireworks response.

    Why: Fireworks' documented synchronous shape is JSON {base64, finishReason,
         seed}, but the FLUX workflow endpoint can also return a raw image body.
         Handling both keeps the adapter robust to either serialisation, and
         concentrates all response parsing (including the CONTENT_FILTERED and
         non-2xx error paths) in one place.
    What: On a non-2xx status, raises RuntimeError with the status + body text
         (which never contains the API key). On a JSON body: raises a clear
         moderation error when finishReason == "CONTENT_FILTERED"; otherwise
         decodes the base64 field (tries "base64", then "image"/"data"). On a
         binary image body: returns resp.content directly. Returns
         (image_bytes, returned_seed_or_None).
    Test: A fake 200 JSON response with base64 -> decoded bytes + seed. A fake
         200 JSON with finishReason CONTENT_FILTERED -> RuntimeError mentioning
         moderation. A 401 response -> RuntimeError mentioning 401. A binary
         image/png 200 -> resp.content returned verbatim.
    """
    status = resp.status_code
    content_type = resp.headers.get("content-type", "")

    if status != 200:
        detail = resp.text[:500] if hasattr(resp, "text") else ""
        raise RuntimeError(f"Fireworks generation failed (HTTP {status}): {detail or '(no body)'}")

    # Media types are case-insensitive per RFC 9110 8.3.1, so a server answering
    # `Application/JSON` must not be misread as a binary image body. This goes
    # through the same parser as the request-side guards rather than a substring
    # test, which would also match `application/json-seq` — a streaming type whose
    # body is NOT a single JSON document. xgen.media_type carries the parser
    # precisely so the provider layer can share it without importing xgen.api:
    # the API package eagerly builds the FastAPI app, whose routers import
    # xgen.providers.registry, so any provider -> xgen.api edge closes a runtime
    # cycle (see xgen.generate_request).
    if parsed_media_type(content_type) == "application/json":
        data = resp.json()
        finish = data.get("finishReason")
        if finish == "CONTENT_FILTERED":
            raise RuntimeError(
                "Fireworks flagged this prompt/result as filtered content "
                "(finishReason=CONTENT_FILTERED); adjust the prompt and retry."
            )
        b64 = data.get("base64") or data.get("image") or data.get("data")
        if not b64 or not isinstance(b64, str):
            raise RuntimeError(
                "Fireworks returned a JSON response without a decodable image "
                f"field (keys: {sorted(data.keys())})."
            )
        try:
            image_bytes = base64.b64decode(b64)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"Fireworks base64 image could not be decoded: {exc}") from exc
        returned_seed = data.get("seed")
        seed_val = returned_seed if isinstance(returned_seed, int) else None
        return image_bytes, seed_val

    # Defensive fallback: a raw image body (image/jpeg, image/png, …).
    return resp.content, None
