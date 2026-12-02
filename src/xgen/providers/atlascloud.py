"""AtlasCloudProvider — AtlasCloud cloud text-to-image adapter (v1: t2i only).

Why: Adds a THIRD cloud image backend behind the same ImageProvider interface as
     the local MLX path (alongside Together, whose adapter this clones, and the
     entitlement-blocked Fireworks adapter). AtlasCloud hosts FLUX.1 models on a
     documented synchronous REST endpoint, so the Generate UI and /v1/generate
     route can offload a render without any change to the job queue or the
     result-download endpoints. This is a network exception in an otherwise
     fully-local tool (alongside OpenRouter, Fireworks, and Together) — it runs
     ONLY when a request explicitly selects provider="atlascloud".
What: generate() POSTs to
     https://api.atlascloud.ai/api/v1/model/generateImage with Bearer auth
     (the maintainer's `apikey-…` token is a raw Bearer credential) and requests
     synchronous, base64 output (enable_sync_mode=true + enable_base64_output=true),
     so the image bytes come back inline in ONE call — no submit→poll loop. It
     decodes the returned data-URI, RE-ENCODES to a genuine PNG (per commit
     1e6bfd6 — the API returns JPEG bytes), saves it under
     config.get_output_dir("images") with the standard stem, writes the SAME
     Generate-shape JSON sidecar the local path writes PLUS provider="atlascloud"
     and the request params, and returns an ImageResult. Errors are actionable:
     a missing key names ATLASCLOUD_API_KEY / .env.local; a safety rejection
     (has_nsfw_contents) surfaces as a clear moderation error; any non-2xx or
     failed prediction surfaces its status + body (never the key).

     Request shape (verified by a live smoke test on 2026-07-13): AtlasCloud
     takes width/height (NOT an aspect-ratio enum), seed, num_images, and the
     three enable_* booleans. Body:
       {model, prompt, width, height, num_inference_steps, seed, num_images:1,
        enable_safety_checker:<bool>, enable_sync_mode:true,
        enable_base64_output:true}
     NOTE: the flux-schnell model was observed to ignore width/height/step
     overrides server-side (it returned 1024x1024 regardless); the saved file
     and sidecar therefore record the ACTUAL decoded dimensions, not the
     requested ones — always honest about what was produced.

     Model catalogue expansion (live-verified 2026-07-14): one flagship t2i
     model was added per AtlasCloud model family, picked from the
     authoritative authenticated GET /api/v1/models catalogue (NOT the public
     docs/blog pages, which advertise stale or ambiguous ids — e.g. "Ideogram
     v3" no longer exists; the live catalogue has only Ideogram v4). Each
     addition below was smoke-tested end-to-end through THIS module's
     _decode_atlascloud_response with a real key (benign prompt, sync + base64
     mode): HTTP 200 and a real decodable image.
       - FLUX family: `black-forest-labs/flux-2-pro/text-to-image` (FLUX.2,
         the generation above the already-shipped FLUX.1 dev/schnell).
         Ignores requested width/height (always returns 1024x1024 in testing).
       - Seedream family: `bytedance/seedream-v5.0-lite`. The nominal flagship
         `bytedance/seedream-v5.0-pro/text-to-image` returned a Cloudflare 504
         gateway timeout on repeated attempts (including a 2-minute hang) —
         held back as unreliable rather than shipped unverified; Lite is the
         verified-working Seedream pick. Ignores requested width/height
         (returns 2048x2048 regardless of a smaller request).
       - Imagen family: `google/imagen4-ultra` (no `/text-to-image` suffix —
         confirmed against the live catalogue; the suffixed form 404s).
         Ignores requested width/height (returns 1024x1024 regardless).
       - Nano Banana family: `google/nano-banana-2/text-to-image` (the newer
         "nanobanana-2" family generation, distinct from the older
         "nanobanana"/"nano-banana-pro" family also present in the
         catalogue). Unlike the others, it does NOT silently ignore
         width/height — an unsupported combination (e.g. 768x512) is REJECTED
         with HTTP 400 "Request parameters are invalid" rather than coerced;
         the default 1024x1024 request is a supported preset.
       - Z-Image family: `z-image/turbo` (NOT `z-ai/z-image-turbo` — the
         catalogue's actual id has no org prefix). Ignores requested
         width/height (returns 1024x1536 regardless of a square request).
       - Wan family (text-to-image only): `alibaba/wan-2.7/text-to-image` and
         `alibaba/wan-2.7-pro/text-to-image`. Both use the uniform default body
         + standard decoder (no Wan 2.6 image entry existed to mirror). The
         base `wan-2.7` was smoke-tested end-to-end 2026-07-15: HTTP 200 + a
         real decodable image; it ignores requested width/height (returned
         2048x2048 for a 1024x1024 request), so the saved file/sidecar record
         the actual decoded size. `wan-2.7-pro` mirrors the same shape (same
         provider, same family) and was not individually smoke-tested. The
         img2img/edit Wan 2.7 variants are intentionally held back — same
         public-URL-hosting blocker as the other editing models
         (supports_img2img stays False).

     Per-model NON-uniform request bodies (added this pass, live-verified
     2026-07-14 — see the _MODEL_ADAPTERS registry at the bottom of this
     module). Two models reject the uniform width/height body above and need a
     differently-shaped request; a tiny per-model adapter registry supplies it
     while the other seven keep the default body untouched:
       - Ideogram v4 (`ideogram/v4/quality/text-to-image`): takes a named
         `image_size` aspect enum (square_hd -> 1024x1024, landscape_16_9 ->
         1024x576, portrait_9_16, landscape_4_3, portrait_3_4). Sending
         width/height 400s with a pricing-expression error naming
         `image_size_obj` — that object form is NOT the API param; `image_size`
         (the enum) is. Ideogram DOES honour enable_safety_checker, so
         provider-side moderation is preserved for it.
       - GPT-Image (`openai/gpt-image-1/text-to-image`): OpenAI-shaped — a
         `size` string ("1024x1024"/"1024x1536"/"1536x1024") plus `n`. It
         REJECTS `enable_safety_checker` and width/height with HTTP 400
         "Unknown parameter", so the safety flag is omitted (no provider-side
         moderation toggle exists for this model).
     Response note: BOTH still return the standard envelope
     (data.outputs[0] as a base64 data-URI), so the DEFAULT decoder parses
     them unchanged — the per-model mechanism carries a parse_response override
     seam, but no model needs it today.

     Response shape (verified): a 200 envelope
       {"code":200,"message":"success",
        "data":{"id","model","outputs":["data:image/jpeg;base64,…"],
                "has_nsfw_contents","status":"completed","error":"","urls":…}}
     This adapter decodes data.outputs[0] (a data-URI) into image bytes; the API
     key is NEVER logged.

     Moderation: AtlasCloud exposes a boolean `enable_safety_checker`. Our
     moderation flag maps as the inverse — moderation OFF (disable_moderation
     True) -> enable_safety_checker False; moderation ON -> True. Like the other
     cloud adapters this controls the PROVIDER filter only and never exempts the
     caller from AtlasCloud's Terms of Service, which AtlasCloud still enforces
     independently.

     img2img / image-edit: supports_img2img is True. A live probe on 2026-07-15
     DISPROVED the earlier "needs a publicly reachable URL" assumption — the
     image-edit path shares the SAME generateImage endpoint as t2i (discriminated
     by an /edit-family `model` id) and accepts the LOCAL source image INLINE as
     a base64 data-URI in the `image` field (`data:image/png;base64,...`), with
     NO public-hosting step. When an /edit-family model (see
     _EDIT_MODEL_DEFAULT_STEPS) is selected AND a source image is set, generate()
     reuses the SAME sync+base64 body (enable_sync_mode + enable_base64_output)
     plus a source-image field, and the SAME _decode_atlascloud_response decoder.

     Multi-image edit (#108): five edit models genuinely compose SEVERAL source
     images via the `images` ARRAY field (array of base64 PNG data-URIs, order
     preserved) — google/nano-banana-2/edit, bytedance/seedream-v4.5/edit,
     black-forest-labs/flux-2-pro/edit (each max 6), and the qwen edit family
     alibaba/qwen-image/edit-plus + qwen/qwen-image-2.0/edit (hard max 3). The
     per-model cap lives in _EDIT_MODEL_MAX_IMAGES; max > 1 ALSO selects the
     request field — the `images` array vs the scalar `image`. BUG FIX: the qwen
     edit family SILENTLY IGNORES the scalar `image` (does t2i instead), so it
     goes through `images: [dataURI]` even at N=1. black-forest-labs/
     flux-kontext-dev is the one single-image edit model (max 1) and keeps the
     confirmed-working scalar `image` field untouched. Guards: an edit model
     with NO source image raises a clear "requires a source image" error before
     any network call; more than max_images sources raises a clear over-limit
     error; a plain t2i model given a source image raises a clear
     "text-to-image only" error (unchanged convention).
Test: With httpx.post monkeypatched to return a fake AtlasCloud envelope,
     generate() decodes data.outputs[0], saves a PNG + sidecar (with
     provider="atlascloud"), and returns an ImageResult — never touching the
     network. A missing key raises with "ATLASCLOUD_API_KEY" in the message; a
     has_nsfw_contents rejection raises a moderation error; a non-200 raises with
     the status. The request body sets enable_safety_checker False when
     moderation is disabled and True when enabled. For an edit model + an
     uploaded image, the body carries an `image` data-URI; an edit model without
     an image raises "requires a source image"; a t2i model with an image raises
     a text-to-image-only error.
"""

from __future__ import annotations

import base64
import binascii
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from xgen.config import AppConfig
from xgen.generate_request import GenerateRequest
from xgen.models import ImageResult
from xgen.providers.base import (
    ImageProvider,
    ProviderModelSpec,
    encode_image_as_png_data_uri,
)

if TYPE_CHECKING:
    from xgen.generators.image import StepProgressCallback

#: Synchronous AtlasCloud image-generation endpoint (no polling — enable_sync_mode).
_ENDPOINT = "https://api.atlascloud.ai/api/v1/model/generateImage"

#: Per-model default inference steps (distilled schnell/turbo models are
#: 4-step; dev/pro/ultra-tier models get a fuller default). Live-verified on
#: 2026-07-14 against AtlasCloud's authenticated GET /api/v1/models catalogue
#: (the single source of exact model-id strings — NOT the marketing docs,
#: which were stale/ambiguous, e.g. advertising a "Ideogram v3" id that no
#: longer exists). Each entry below was smoke-tested end-to-end through
#: _decode_atlascloud_response with a real key: HTTP 200 + a real decodable
#: image. See the module docstring for the full per-model verification notes.
_MODEL_DEFAULT_STEPS: dict[str, int] = {
    "black-forest-labs/flux-schnell": 4,
    "black-forest-labs/flux-dev": 28,
    "black-forest-labs/flux-2-pro/text-to-image": 20,
    "bytedance/seedream-v5.0-lite": 20,
    "google/imagen4-ultra": 20,
    "google/nano-banana-2/text-to-image": 4,
    "z-image/turbo": 4,
    # Wan 2.7 text-to-image (Alibaba). Text-to-image only — the img2img/edit
    # variants are intentionally held back (same public-URL-hosting blocker as
    # the other editing models; supports_img2img stays False). No existing Wan
    # 2.6 image entry to mirror, so both use the uniform default body/decoder
    # (_DEFAULT_ADAPTER): num_inference_steps + enable_* booleans. Alibaba is a
    # permissive family (not openai/google), so neither is moderated.
    "alibaba/wan-2.7/text-to-image": 20,
    "alibaba/wan-2.7-pro/text-to-image": 20,
    # Per-model non-uniform request body (see _MODEL_ADAPTERS at the bottom of
    # this module). Live-verified 2026-07-14. steps below are cosmetic — neither
    # model's custom body forwards num_inference_steps (Ideogram takes an
    # `image_size` enum + no steps; GPT-Image is OpenAI-shaped, no steps).
    "ideogram/v4/quality/text-to-image": 20,
    "openai/gpt-image-1/text-to-image": 20,
}

#: Per-model default inference steps for the image-EDIT (img2img) models. These
#: share the SAME generateImage endpoint and the SAME sync+base64 body as the
#: t2i models above, plus a source-image field (see generate()). Live-probe
#: verified 2026-07-15: the local source image is accepted INLINE as a base64
#: data-URI (no public hosting). kind="edit" in the CATALOGUE distinguishes them
#: from t2i so the Generate UI can reveal a source-image upload control.
#:   - black-forest-labs/flux-kontext-dev: FLUX.1 Kontext instruction-edit —
#:     SINGLE image via the scalar `image` field (confirmed working; left as-is).
#:   - qwen/qwen-image-2.0/edit: Qwen-Image 2.0 edit — up to 3 images via the
#:     `images` ARRAY field. BUG FIX (#108): the scalar `image` field is accepted
#:     (200) by this model but SILENTLY IGNORED (it does text-to-image instead),
#:     so even a single image MUST go through `images: [dataURI]`.
#: Multi-image edit models (#108), live-verified via the `images` array field
#: (order preserved). google-vendored ids are moderated (see _MODERATED_MODELS):
#:   - google/nano-banana-2/edit: up to 6 images (moderated).
#:   - bytedance/seedream-v4.5/edit: up to 6 images.
#:   - black-forest-labs/flux-2-pro/edit: up to 6 images.
#:   - alibaba/qwen-image/edit-plus: HARD max 3 (the provider 400s above 3).
_EDIT_MODEL_DEFAULT_STEPS: dict[str, int] = {
    "black-forest-labs/flux-kontext-dev": 28,
    "qwen/qwen-image-2.0/edit": 4,
    "google/nano-banana-2/edit": 4,
    "bytedance/seedream-v4.5/edit": 20,
    "black-forest-labs/flux-2-pro/edit": 20,
    "alibaba/qwen-image/edit-plus": 4,
}

#: Per-model HARD cap on source images for the edit models (#108). 1 for the
#: single-image FLUX.1 Kontext model; 3 or 6 for the multi-image models (the
#: provider 400s above the qwen-family cap of 3). This is ALSO the switch that
#: selects the request field: max > 1 -> the `images` ARRAY field (genuine
#: multi-image; also the qwen bug-fix path even at N=1); max == 1 -> the scalar
#: `image` field (the confirmed-working Kontext path, left untouched). Derived
#: keys MUST match _EDIT_MODEL_DEFAULT_STEPS exactly.
_EDIT_MODEL_MAX_IMAGES: dict[str, int] = {
    "black-forest-labs/flux-kontext-dev": 1,
    "qwen/qwen-image-2.0/edit": 3,
    "google/nano-banana-2/edit": 6,
    "bytedance/seedream-v4.5/edit": 6,
    "black-forest-labs/flux-2-pro/edit": 6,
    "alibaba/qwen-image/edit-plus": 3,
}

#: The set of AtlasCloud model ids that are image-EDIT models (require a source
#: image). Derived from _EDIT_MODEL_DEFAULT_STEPS so the two never drift.
_EDIT_MODELS: frozenset[str] = frozenset(_EDIT_MODEL_DEFAULT_STEPS)

#: Default guidance advertised via GET /v1/models / MCP list_models (#97).
#: NOT used as a runtime fallback in generate() below — AtlasCloud's request
#: body forwards req.guidance as-is (see the "guidance" key further down).
_DEFAULT_GUIDANCE: float = 3.5

#: Models whose PROVIDER enforces a non-bypassable content policy — the
#: OpenAI- and Google-vendored families (model id starts "openai/" or
#: "google/"). See providers/together.py's _MODERATED_MODELS for the
#: confirming smoke test (openai/gpt-image family rejects filtered prompts
#: server-side regardless of enable_safety_checker/disable_moderation). The
#: permissive families (FLUX, Seedream, Z-Image) have no such hard block and
#: stay unmarked; Ideogram is deliberately excluded (softer, unconfirmed
#: moderation). Kept as a standalone set so CATALOGUE construction below
#: stays a single derived comprehension.
_MODERATED_MODELS: frozenset[str] = frozenset(
    {
        "google/imagen4-ultra",
        "google/nano-banana-2/text-to-image",
        "openai/gpt-image-1/text-to-image",
        # Multi-image edit, google-vendored (#108).
        "google/nano-banana-2/edit",
    }
)

#: Fallback dimensions when a request names none (FLUX default).
_DEFAULT_WIDTH = 1024
_DEFAULT_HEIGHT = 1024

#: HTTP timeout (seconds) for the synchronous generation call.
_REQUEST_TIMEOUT_SECONDS: float = 180.0

#: Upper bound for a randomly-chosen seed when the request omits one (so the
#: sidecar always records a concrete, reproducible seed).
_MAX_RANDOM_SEED: int = 2**31 - 1


class AtlasCloudProvider(ImageProvider):
    """AtlasCloud cloud text-to-image provider (synchronous generateImage endpoint)."""

    name = "atlascloud"
    supports_img2img = True
    #: Single source of truth for GET /v1/models / MCP list_models (#97) — built
    #: from _MODEL_DEFAULT_STEPS (t2i) + _EDIT_MODEL_DEFAULT_STEPS (edit) above,
    #: so the two can never drift. The edit entries carry kind="edit" so the
    #: Generate UI can reveal a source-image upload control for them.
    CATALOGUE: ClassVar[tuple[ProviderModelSpec, ...]] = tuple(
        ProviderModelSpec(
            name=model_name,
            default_steps=steps,
            default_guidance=_DEFAULT_GUIDANCE,
            moderated=model_name in _MODERATED_MODELS,
        )
        for model_name, steps in _MODEL_DEFAULT_STEPS.items()
    ) + tuple(
        ProviderModelSpec(
            name=model_name,
            default_steps=steps,
            default_guidance=_DEFAULT_GUIDANCE,
            kind="edit",
            moderated=model_name in _MODERATED_MODELS,
            max_images=_EDIT_MODEL_MAX_IMAGES[model_name],
        )
        for model_name, steps in _EDIT_MODEL_DEFAULT_STEPS.items()
    )

    def generate(
        self,
        req: GenerateRequest,
        config: AppConfig,
        generator_cache: Any = None,
        progress_cb: StepProgressCallback | None = None,
    ) -> ImageResult:
        """Render `req` via AtlasCloud, save a PNG + sidecar, return an ImageResult.

        Why/What/Test: see the module docstring. generator_cache is accepted for
             interface uniformity and ignored (no on-device model to warm).
             progress_cb is likewise accepted and ignored: a cloud render is a
             single opaque HTTP call with no observable diffusion steps, so no
             per-step progress can be reported (the UI keeps its indeterminate
             sweep for cloud providers).
        """
        import httpx  # noqa: PLC0415 — lazy; keeps httpx out of import-light paths

        model = req.model
        is_edit = model in _EDIT_MODELS
        source_paths = req.all_image_paths
        max_images = _EDIT_MODEL_MAX_IMAGES.get(model, 1)
        if is_edit and not source_paths:
            raise ValueError(
                f"The AtlasCloud model {model!r} is an image-edit model and "
                "requires a source image. Upload a source image to use it."
            )
        if not is_edit and source_paths:
            raise ValueError(
                f"The AtlasCloud model {model!r} is text-to-image only and cannot "
                "accept a source image. Select an edit model (e.g. "
                "black-forest-labs/flux-kontext-dev) or the local (MLX) provider."
            )
        if is_edit and len(source_paths) > max_images:
            raise ValueError(
                f"The AtlasCloud model {model!r} accepts at most {max_images} "
                f"source image(s), but {len(source_paths)} were provided. Remove "
                "some source images and retry."
            )

        # #111: validate the output directory before spending a cloud API call.
        # This provider mkdir'd it only after the render came back, so an
        # unmounted output volume threw away the request AND the money, and
        # reported it as a bare OSError naming the mount point.
        from xgen.output_guard import (  # noqa: PLC0415 — lazy; mirrors this module's import policy
            ensure_output_dir_writable,
        )

        ensure_output_dir_writable(config.get_output_dir("images"))

        key = config.atlascloud_api_key
        if not key:
            raise RuntimeError(
                "AtlasCloud provider is not configured: set ATLASCLOUD_API_KEY in "
                ".env.local (a git-ignored file at the project root) to use "
                "cloud generation."
            )

        width = req.width if req.width is not None else _DEFAULT_WIDTH
        height = req.height if req.height is not None else _DEFAULT_HEIGHT
        default_steps = _EDIT_MODEL_DEFAULT_STEPS.get(model) or _MODEL_DEFAULT_STEPS.get(model, 4)
        steps = req.steps if req.steps is not None else default_steps
        seed = req.seed if req.seed is not None else random.randint(0, _MAX_RANDOM_SEED)

        # For an edit model, inline each LOCAL source image as a base64 data-URI
        # (live-probe verified 2026-07-15 — no public hosting needed). Empty for
        # a t2i model (guarded above). The field the body uses depends on
        # use_images_array: the `images` ARRAY (genuine multi-image AND the qwen
        # bug-fix path, order preserved) when max_images > 1, else the scalar
        # `image` (the confirmed-working single-image FLUX.1 Kontext path).
        image_data_uris = [encode_image_as_png_data_uri(p) for p in source_paths] if is_edit else []
        use_images_array = max_images > 1

        # Provider-side moderation control ONLY (see module docstring). A
        # per-request override (req.disable_moderation) wins over the server
        # default (config.disable_moderation). AtlasCloud's flag is the direct
        # inverse of "moderation off": enable_safety_checker == not disable_moderation.
        disable_moderation = (
            req.disable_moderation
            if req.disable_moderation is not None
            else config.disable_moderation
        )

        # Per-model request/response dispatch. Most models share ONE uniform
        # body + the standard `data.outputs[0]` decode (the _DEFAULT_ADAPTER);
        # Ideogram v4 and GPT-Image need a differently-shaped body (see
        # _MODEL_ADAPTERS at the bottom of this module). The response envelope
        # is uniform across all of them (live-verified), so parse_response is
        # the default decoder for every model today — the override seam exists
        # for a future model that diverges.
        adapter = _adapter_for(model)
        body = adapter.build_body(
            _BodyContext(
                prompt=req.prompt,
                model=model,
                width=width,
                height=height,
                steps=steps,
                seed=seed,
                disable_moderation=bool(disable_moderation),
                image_data_uris=image_data_uris,
                use_images_array=use_images_array,
            )
        )

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            resp = httpx.post(
                _ENDPOINT, headers=headers, json=body, timeout=_REQUEST_TIMEOUT_SECONDS
            )
        except httpx.HTTPError as exc:  # network/timeout — never leak the key
            raise RuntimeError(f"AtlasCloud request failed: {exc}") from exc

        image_bytes = adapter.parse_response(resp)

        # --- Re-encode to a real PNG with the standard stem + sidecar ------- #
        # AtlasCloud returns JPEG bytes (observed) despite the .png filename and
        # the image/png content-type served by the result endpoint (which trusts
        # the extension, not the bytes). Re-encoding the decoded image to PNG
        # makes the file honestly match its name/type and keeps it consistent
        # with the local (MLX) provider's PNG output (commit 1e6bfd6).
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
            actual_width, actual_height = opened.size
            opened.save(out_path, format="PNG")

        import json  # noqa: PLC0415

        meta: dict[str, object] = {
            "prompt": req.prompt,
            "seed": seed,
            "model": model,
            "steps": steps,
            "guidance": req.guidance,
            "width": actual_width,
            "height": actual_height,
            "quantize": None,
            "loras": [],
            "anatomy_guard": None,
            "controls": req.controls.model_dump() if req.controls is not None else None,
            "img2img": None,
            # Cloud-provider provenance — surfaced by the gallery provenance
            # panel (see lightbox/static/app.js renderGenerateHistory).
            "provider": "atlascloud",
        }
        out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

        return ImageResult(
            path=out_path,
            prompt=req.prompt,
            seed=seed,
            model=model,
            steps=steps,
            guidance=req.guidance if req.guidance is not None else 0.0,
            width=actual_width,
            height=actual_height,
        )


def _decode_atlascloud_response(resp: Any) -> bytes:
    """Extract image bytes from an AtlasCloud generateImage response.

    Why: AtlasCloud's synchronous shape is a JSON envelope
         {"code","message","data":{"outputs":["data:image/…;base64,…"],
         "has_nsfw_contents","status","error"}}. Concentrating all response
         parsing (including the safety-rejection and non-2xx error paths) in one
         place keeps generate() readable and mirrors the Together decoder.
    What: On a non-2xx status, raises RuntimeError with the status + body text
         (which never contains the API key); a body mentioning a safety/NSFW
         rejection is surfaced as a clear moderation error. On a 200 body, a
         truthy has_nsfw_contents (a list with any True, or a bare True) raises
         the moderation error; a non-"completed" status with a populated `error`
         raises with that error; otherwise data.outputs[0] (a base64 data-URI or
         bare base64) is decoded into image bytes. Returns the image bytes.
    Test: A fake 200 envelope with data.outputs[0] -> decoded bytes. A 400 body
         mentioning "safety" -> RuntimeError mentioning moderation. A 200 body
         with has_nsfw_contents [true] -> moderation error. A 401 -> RuntimeError
         mentioning 401. A 200 body without an outputs array -> RuntimeError
         naming the missing field.
    """
    status = resp.status_code

    if status != 200:
        detail = resp.text[:500] if hasattr(resp, "text") else ""
        lowered = detail.lower()
        # A genuine safety block, NOT the harmless `"has_nsfw_contents":null`
        # bookkeeping key that appears in EVERY envelope (including 400 parameter
        # errors) — matching bare "nsfw" there misreported real parameter/quota
        # errors as moderation. Look for actual rejection phrasing or the flag
        # set true.
        if (
            "safety" in lowered
            or "content policy" in lowered
            or '"has_nsfw_contents":true' in lowered.replace(" ", "")
        ):
            raise RuntimeError(
                "AtlasCloud flagged this prompt/result as filtered content "
                f"(HTTP {status}); adjust the prompt and retry. Detail: {detail}"
            )
        raise RuntimeError(f"AtlasCloud generation failed (HTTP {status}): {detail or '(no body)'}")

    envelope = resp.json()
    data = envelope.get("data") if isinstance(envelope, dict) else None
    if not isinstance(data, dict):
        keys = sorted(envelope.keys()) if isinstance(envelope, dict) else type(envelope).__name__
        raise RuntimeError(f"AtlasCloud returned a response without a `data` object (got: {keys}).")

    nsfw = data.get("has_nsfw_contents")
    nsfw_flagged = bool(any(nsfw)) if isinstance(nsfw, list) else bool(nsfw)
    if nsfw_flagged:
        raise RuntimeError(
            "AtlasCloud flagged this prompt/result as filtered content "
            "(has_nsfw_contents); adjust the prompt and retry."
        )

    prediction_status = data.get("status")
    error_detail = data.get("error")
    if prediction_status not in (None, "completed") and error_detail:
        raise RuntimeError(
            f"AtlasCloud prediction did not complete (status={prediction_status!r}): {error_detail}"
        )

    outputs = data.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise RuntimeError(
            f"AtlasCloud returned a response without an `outputs` image array "
            f"(data keys: {sorted(data.keys())})."
        )
    first = outputs[0]
    if not isinstance(first, str) or not first:
        raise RuntimeError(
            f"AtlasCloud returned an output that is not a decodable string "
            f"(got: {type(first).__name__})."
        )

    # Strip an optional `data:<mime>;base64,` data-URI prefix before decoding.
    # URI schemes are case-insensitive (RFC 3986 3.1), so `DATA:` / `Data:` is the
    # same prefix and must be stripped too — a case-sensitive test would leave it
    # in place and turn a valid response into a decode failure.
    b64 = first.split(",", 1)[1] if first[:5].lower() == "data:" else first
    try:
        return base64.b64decode(b64)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError(f"AtlasCloud base64 image could not be decoded: {exc}") from exc


# --------------------------------------------------------------------------- #
# Per-model request/response dispatch
# --------------------------------------------------------------------------- #
# Why: Most AtlasCloud models accept ONE uniform request body (width/height +
#      the enable_* booleans) and return ONE uniform envelope (data.outputs[0]).
#      Two models do NOT: Ideogram v4 takes a named `image_size` aspect enum in
#      place of width/height (sending width/height 400s with a pricing error
#      naming `image_size_obj`), and GPT-Image is OpenAI-shaped — a `size`
#      string plus `n`, and it REJECTS `enable_safety_checker`/width/height with
#      HTTP 400 "Unknown parameter". A tiny per-model adapter registry lets those
#      two override body-building without a cascade of `if model == …` branches
#      in generate(), and leaves the seven uniform-body models untouched.
# What: `_BodyContext` is the resolved, provider-agnostic set of generation
#      params generate() hands to a builder. Each `_ModelAdapter` pairs a
#      `build_body` with a `parse_response`; `_adapter_for(model)` returns the
#      model's adapter or `_DEFAULT_ADAPTER`. Response parsing is uniform across
#      every model today (all return the standard envelope — live-verified
#      2026-07-14), so every adapter uses `_decode_atlascloud_response`; the
#      parse_response field is a genuine override seam for a future model whose
#      response diverges (e.g. a URL-only or OpenAI `b64_json` shape).
# Test: tests/test_providers.py asserts the Ideogram body carries `image_size`
#      (and no width/height), the GPT-Image body carries `size`/`n` and omits
#      `enable_safety_checker`/width/height, and that a GPT-Image-style PNG
#      envelope round-trips through the resolved parser to bytes.


@dataclass(frozen=True)
class _BodyContext:
    """Resolved generation params handed to a per-model request-body builder.

    Why/What/Test: see the section banner above. Frozen so a builder cannot
         mutate shared state; `steps` is carried for the default builder and
         simply ignored by builders whose model takes no step count.
    """

    prompt: str
    model: str
    width: int
    height: int
    steps: int
    seed: int
    disable_moderation: bool
    #: For an image-EDIT model, the source images as `data:image/png;base64,...`
    #: data-URIs (order preserved), injected into the body. Empty for t2i models.
    image_data_uris: tuple[str, ...] | list[str] = ()
    #: True -> emit the `images` ARRAY field (multi-image models AND the qwen
    #: bug-fix path even at N=1); False -> emit the scalar `image` field (the
    #: single-image FLUX.1 Kontext path). Ignored when image_data_uris is empty.
    use_images_array: bool = False


#: A per-model request-body builder: resolved params -> AtlasCloud JSON body.
BodyBuilder = Callable[["_BodyContext"], dict[str, Any]]
#: A per-model response parser: an httpx-style response -> decoded image bytes.
ResponseParser = Callable[[Any], bytes]


@dataclass(frozen=True)
class _ModelAdapter:
    """Pairs a request-body builder with a response parser for one model shape."""

    build_body: BodyBuilder
    parse_response: ResponseParser


def _build_default_body(ctx: _BodyContext) -> dict[str, Any]:
    """The uniform body the seven standard AtlasCloud t2i models accept.

    Why/What/Test: the pre-existing shape (width/height + enable_* booleans),
         extracted verbatim so the non-overridden models are byte-for-byte
         unchanged. enable_safety_checker is the inverse of disable_moderation.
         For an image-EDIT model, the SAME body carries a source-image field:
         the `images` ARRAY (use_images_array — multi-image models AND the qwen
         bug-fix path, order preserved) or the scalar `image` (single-image
         Kontext). Both are omitted entirely for t2i models (empty
         image_data_uris), so their body is unchanged.
    """
    body: dict[str, Any] = {
        "model": ctx.model,
        "prompt": ctx.prompt,
        "width": ctx.width,
        "height": ctx.height,
        "num_inference_steps": ctx.steps,
        "seed": ctx.seed,
        "num_images": 1,
        "enable_safety_checker": not ctx.disable_moderation,
        "enable_sync_mode": True,
        "enable_base64_output": True,
    }
    if ctx.image_data_uris:
        if ctx.use_images_array:
            body["images"] = list(ctx.image_data_uris)
        else:
            body["image"] = ctx.image_data_uris[0]
    return body


#: Ideogram v4 supported aspect presets (name, width/height ratio). Live-verified
#: 2026-07-14: `image_size:"square_hd"` -> 1024x1024, `"landscape_16_9"` ->
#: 1024x576. width/height are rejected outright, so we map the requested aspect
#: to the nearest preset. (`square` 512x512 is intentionally omitted in favour of
#: the higher-quality `square_hd`.)
_IDEOGRAM_IMAGE_SIZES: tuple[tuple[str, float], ...] = (
    ("square_hd", 1.0),
    ("landscape_4_3", 4 / 3),
    ("landscape_16_9", 16 / 9),
    ("portrait_3_4", 3 / 4),
    ("portrait_9_16", 9 / 16),
)


def _nearest_aspect(width: int, height: int, presets: tuple[tuple[str, float], ...]) -> str:
    """Return the preset name whose aspect ratio is closest to width:height."""
    ratio = (width / height) if height else 1.0
    return min(presets, key=lambda pair: abs(pair[1] - ratio))[0]


def _build_ideogram_body(ctx: _BodyContext) -> dict[str, Any]:
    """Ideogram v4 body: a named `image_size` aspect enum, NOT width/height.

    Why/What/Test: sending width/height (or `image_size_obj`) 400s — the pricing
         expression needs the `image_size` enum. Ideogram DOES honour
         enable_safety_checker (verified 200), so provider-side moderation is
         preserved here. No num_inference_steps (unsupported).
    """
    return {
        "model": ctx.model,
        "prompt": ctx.prompt,
        "image_size": _nearest_aspect(ctx.width, ctx.height, _IDEOGRAM_IMAGE_SIZES),
        "seed": ctx.seed,
        "num_images": 1,
        "enable_safety_checker": not ctx.disable_moderation,
        "enable_sync_mode": True,
        "enable_base64_output": True,
    }


#: GPT-Image valid `size` strings (the only three OpenAI accepts), with their
#: width/height ratios for aspect mapping. Live-verified 2026-07-14.
_GPT_IMAGE_SIZES: tuple[tuple[str, float], ...] = (
    ("1024x1024", 1.0),
    ("1536x1024", 1536 / 1024),
    ("1024x1536", 1024 / 1536),
)


def _build_gpt_image_body(ctx: _BodyContext) -> dict[str, Any]:
    """GPT-Image body: OpenAI-shaped `size` + `n`; no safety_checker/width/height.

    Why/What/Test: GPT-Image REJECTS `enable_safety_checker` and width/height
         with HTTP 400 "Unknown parameter" (verified), and there is no
         provider-side moderation toggle for it, so the field is omitted
         entirely — disable_moderation has no effect here. `size` is mapped from
         the requested aspect to one of the three OpenAI presets;
         enable_sync_mode + enable_base64_output keep the single-call inline
         base64 contract the default decoder expects.
    """
    return {
        "model": ctx.model,
        "prompt": ctx.prompt,
        "size": _nearest_aspect(ctx.width, ctx.height, _GPT_IMAGE_SIZES),
        "n": 1,
        "enable_sync_mode": True,
        "enable_base64_output": True,
    }


def _build_nano_banana_edit_body(ctx: _BodyContext) -> dict[str, Any]:
    """google/nano-banana-2/edit body: `images` array, NO num_inference_steps.

    Why/What/Test: this multi-image edit model (#108) genuinely composes several
         source images via the `images` ARRAY field, but — like its google-
         vendored t2i sibling — it REJECTS `num_inference_steps` with HTTP 400
         "Request parameters are invalid" (live-verified 2026-07-16). Everything
         else (num_images, seed, enable_safety_checker, width/height) is accepted,
         but a minimal body is the robust, verified shape: model + prompt +
         images + seed + num_images, plus the sync/base64 flags the default
         decoder needs. enable_safety_checker is omitted — nano is a hard-
         moderated google model (moderated=True), so the toggle would not lift
         its provider-side filter anyway (mirrors the GPT-Image convention).
    """
    return {
        "model": ctx.model,
        "prompt": ctx.prompt,
        "images": list(ctx.image_data_uris),
        "seed": ctx.seed,
        "num_images": 1,
        "enable_sync_mode": True,
        "enable_base64_output": True,
    }


#: The default adapter: uniform body + standard envelope decode. Used by every
#: model that is not in _MODEL_ADAPTERS below.
_DEFAULT_ADAPTER = _ModelAdapter(
    build_body=_build_default_body, parse_response=_decode_atlascloud_response
)

#: Models whose REQUEST body diverges from the uniform default. Response parsing
#: is uniform across all AtlasCloud models today, so all reuse the default
#: decoder — the parse_response override seam is exercised but not yet needed.
_MODEL_ADAPTERS: dict[str, _ModelAdapter] = {
    "ideogram/v4/quality/text-to-image": _ModelAdapter(
        build_body=_build_ideogram_body, parse_response=_decode_atlascloud_response
    ),
    "openai/gpt-image-1/text-to-image": _ModelAdapter(
        build_body=_build_gpt_image_body, parse_response=_decode_atlascloud_response
    ),
    # Multi-image edit that rejects num_inference_steps (#108).
    "google/nano-banana-2/edit": _ModelAdapter(
        build_body=_build_nano_banana_edit_body, parse_response=_decode_atlascloud_response
    ),
}


def _adapter_for(model: str) -> _ModelAdapter:
    """Return the per-model adapter for `model`, or the uniform default."""
    return _MODEL_ADAPTERS.get(model, _DEFAULT_ADAPTER)
