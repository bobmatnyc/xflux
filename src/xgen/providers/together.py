"""TogetherProvider — Together AI cloud text-to-image adapter (v1: t2i only).

Why: Adds a SECOND, verified-working cloud image backend behind the same
     ImageProvider interface as the local MLX path (alongside the AtlasCloud and
     Fireworks adapters). The Generate UI and the /v1/generate route can offload
     a render to Together's synchronous /v1/images/generations endpoint without
     any change to the job queue or result-download endpoints. This is a network
     exception in an otherwise fully-local tool (alongside OpenRouter for
     infographics, Fireworks, and AtlasCloud) — it runs ONLY when a request
     explicitly selects provider="together".
What: generate() POSTs to https://api.together.xyz/v1/images/generations with
     Bearer auth, requests base64 output (response_format="base64"), decodes the
     returned image, saves a PNG (standard stem) under
     config.get_output_dir("images"), writes the SAME Generate-shape JSON sidecar
     the local path writes PLUS provider="together" and the request params (so
     the gallery provenance panel shows it), and returns an ImageResult. Errors
     are actionable: a missing key names TOGETHER_API_KEY / .env.local; a safety
     rejection surfaces as a clear moderation error (mirroring Fireworks'
     CONTENT_FILTERED handling); any non-2xx response surfaces its status + body.
     supports_img2img is False — see the note below.

     Request shape: Together takes width/height (NOT an aspect-ratio enum),
     steps, seed, n, and response_format. The documented FLUX.1-schnell default
     is 1024x1024 / 4 steps. The uniform body is:
       {model, prompt, width, height, steps, n:1, seed,
        response_format:"base64", disable_safety_checker:<bool>}

     Model catalogue expansion (live-verified 2026-07-14): one flagship t2i
     model was added per Together model family, picked from the authoritative
     authenticated GET /v1/models catalogue (filtered to type=="image"), NOT the
     public docs. Editing/img2img-only families (FLUX.1 Kontext) were EXCLUDED —
     they need a public image URL we do not host in v1. Each addition was
     smoke-tested end-to-end through THIS module's real generate() path with a
     real key (benign prompt): HTTP 200 and a real decodable image.

     Per-model quirks (see _MODEL_QUIRKS below). Together's models do NOT all
     accept the same optional fields: several reject `steps`, `seed`, or `n`
     with HTTP 400, two require a larger fixed square than 1024x1024, and
     Ideogram rejects width/height entirely in favour of a named `image_size`
     aspect enum. A tiny declarative quirks table drives one _build_body()
     helper that omits/forces exactly the fields each model needs; models with
     no entry use the uniform default body (schnell/dev unchanged). Response
     parsing is uniform across every model (all return data[0].b64_json —
     live-verified), so a single decoder handles them all. Verified matrix:
       - FLUX.1 family: `black-forest-labs/FLUX.1.1-pro` (the [pro] flagship
         above the shipped schnell/dev). Default body; returns 1024x1024.
       - FLUX.2 family: `black-forest-labs/FLUX.2-max` (the [max] flagship).
         Default body (accepts `steps`, unlike FLUX.2-pro which rejects it);
         returns 1024x1024.
       - RunDiffusion family: `RunDiffusion/Juggernaut-pro-flux`. Default body;
         returns 1024x1024.
       - Stability family: `stabilityai/stable-diffusion-xl-base-1.0` (SDXL).
         Default body; returns 1024x1024.
       - Qwen family: `Qwen/Qwen-Image-2.0-Pro`. Rejects `steps` (omitted);
         returns 1024x1024.
       - Google Imagen family: `google/imagen-4.0-ultra`. Rejects `steps`
         (omitted); honours seed; returns 1024x1024.
       - Google Gemini Flash family (Nano Banana 2):
         `google/flash-image-3.1`. Rejects `steps` (omitted); returns 1024x1024.
       - Google Gemini Pro family (Nano Banana Pro):
         `google/gemini-3-pro-image`. Rejects `steps` AND `n` (both omitted);
         returns 1024x1024.
       - OpenAI GPT-Image family: `openai/gpt-image-2`. Rejects `steps` AND
         `seed` (both omitted — the sidecar still records the resolved seed for
         provenance, it is simply not sent); returns 1024x1024.
       - Wan family: `Wan-AI/Wan2.6-image`. Rejects `steps` (omitted) and
         REJECTS 1024x1024 — the total pixel area must sit in a fixed band, so
         the body forces 1280x1280 (a supported area) regardless of the request;
         returns 1280x1280.
       - ByteDance Seedream family: `ByteDance/Seedream-5.0-lite`. Rejects
         `steps` (omitted) and requires a much larger area than 1024x1024, so
         the body forces 2048x2048; returns 2048x2048.
       - Ideogram family: `ideogram/ideogram-4.0`. REJECTS width/height — takes
         a named `image_size` aspect enum instead (square_hd, landscape_16_9,
         …), which we map from the requested aspect; also rejects `steps`.
         Returns 2048x2048 regardless of the requested size.

     Response shape: {"id", "data":[{"b64_json", "index", ...}], "model",
     "object":"list"}. This adapter decodes data[0].b64_json into image bytes;
     the API key is NEVER logged.

     Moderation: Together exposes a boolean `disable_safety_checker`. Our
     moderation flag maps directly — moderation ON -> disable_safety_checker
     False; moderation OFF -> True. Like Fireworks' safety_check this controls
     the PROVIDER filter only and never exempts the caller from Together's Terms
     of Service, which Together still enforces independently.

     img2img / image-edit: supports_img2img is True. A live probe on 2026-07-15
     DISPROVED the earlier "needs a publicly reachable URL" assumption — the FLUX
     Kontext edit models share the SAME /v1/images/generations endpoint as t2i
     and accept the LOCAL source image INLINE as a base64 data-URI in the
     `image_url` field, which MUST be a FULL data-URI WITH the mime prefix
     (`data:image/png;base64,...` — raw base64 is rejected with HTTP 400
     "invalid reference image"). No public-hosting step. When a Kontext edit
     model (see _EDIT_MODEL_DEFAULT_STEPS) is selected AND req.image_path is set,
     generate() reuses the SAME base64 body + `image_url`, and the SAME
     _decode_together_response decoder. Guards: an edit model with NO source
     image raises a clear "requires a source image" error before any network
     call; a plain t2i model given a source image raises a clear
     "text-to-image only" error (unchanged convention).
Test: With httpx.post monkeypatched to return a fake JSON b64_json response,
     generate() decodes it, saves a PNG + sidecar (with provider="together"),
     and returns an ImageResult — never touching the network. A missing key
     raises with "TOGETHER_API_KEY" in the message; a safety rejection raises a
     moderation error; a non-200 raises with the status. The request body sets
     disable_safety_checker True when moderation is disabled and False when
     enabled. Per-model bodies omit/force exactly the fields the quirks table
     names (e.g. no `steps` for imagen, no `seed` for gpt-image, `image_size`
     for ideogram). For a Kontext edit model + an uploaded image, the body
     carries an `image_url` data-URI (WITH the mime prefix); an edit model
     without an image raises "requires a source image"; a t2i model with an
     image raises a text-to-image-only error.
"""

from __future__ import annotations

import base64
import binascii
import random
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

#: Synchronous Together image-generation endpoint (no polling).
_ENDPOINT = "https://api.together.xyz/v1/images/generations"

#: Per-model default inference steps (distilled schnell is 4-step; the rest get a
#: fuller default). Live-verified on 2026-07-14 against Together's authenticated
#: GET /v1/models catalogue (the single source of exact model-id strings). Each
#: entry was smoke-tested end-to-end through generate() with a real key: HTTP 200
#: + a real decodable image. For models that reject `steps` (see _MODEL_QUIRKS),
#: this value is cosmetic — advertised via GET /v1/models but never sent.
_MODEL_DEFAULT_STEPS: dict[str, int] = {
    "black-forest-labs/FLUX.1-schnell": 4,
    "black-forest-labs/FLUX.1-dev": 28,
    "black-forest-labs/FLUX.1.1-pro": 28,
    "black-forest-labs/FLUX.2-max": 28,
    "RunDiffusion/Juggernaut-pro-flux": 28,
    "stabilityai/stable-diffusion-xl-base-1.0": 28,
    "Qwen/Qwen-Image-2.0-Pro": 28,
    "google/imagen-4.0-ultra": 28,
    "google/flash-image-3.1": 4,
    "google/gemini-3-pro-image": 28,
    "openai/gpt-image-2": 28,
    "Wan-AI/Wan2.6-image": 28,
    "ByteDance/Seedream-5.0-lite": 28,
    "ideogram/ideogram-4.0": 28,
}

#: Per-model default inference steps for the image-EDIT (img2img) models — the
#: FLUX.1 Kontext family. They share the SAME /v1/images/generations endpoint and
#: base64 body as the t2i models above, plus an `image_url` data-URI field (see
#: generate() + _build_body). Live-probe verified 2026-07-15: the local source
#: image is accepted INLINE as a full `data:image/png;base64,...` data-URI (no
#: public hosting). kind="edit" in the CATALOGUE distinguishes them from t2i so
#: the Generate UI can reveal a source-image upload control. Both are permissive
#: (BFL) models, so neither is moderated.
_EDIT_MODEL_DEFAULT_STEPS: dict[str, int] = {
    "black-forest-labs/FLUX.1-kontext-pro": 28,
    "black-forest-labs/FLUX.1-kontext-max": 28,
}

#: The set of Together model ids that are image-EDIT models (require a source
#: image). Derived from _EDIT_MODEL_DEFAULT_STEPS so the two never drift.
_EDIT_MODELS: frozenset[str] = frozenset(_EDIT_MODEL_DEFAULT_STEPS)

#: Default guidance advertised via GET /v1/models / MCP list_models (#97).
#: NOT used as a runtime fallback in generate() below — Together's request
#: body forwards req.guidance as-is (see the "guidance" key further down).
_DEFAULT_GUIDANCE: float = 3.5

#: Models whose PROVIDER enforces a non-bypassable content policy — the
#: OpenAI- and Google-vendored families (model id starts "openai/" or
#: "google/"). Confirmed 2026-07-14: openai/gpt-image-2 rejects filtered
#: prompts via OpenAI's server-side safety (safety_violations=[sexual]) and
#: NEITHER our disable_moderation flag NOR Together's disable_safety_checker
#: can bypass it — it is inherent to the vendored model, not a Together
#: setting. The permissive families (FLUX, RunDiffusion, Stability, Qwen,
#: Wan, Seedream) have no such hard block and stay unmarked. Ideogram is
#: deliberately excluded — its moderation is softer and unconfirmed. Kept as
#: a standalone set (rather than hand-editing each ProviderModelSpec) so
#: CATALOGUE construction below stays a single derived comprehension.
_MODERATED_MODELS: frozenset[str] = frozenset(
    {
        "google/imagen-4.0-ultra",
        "google/flash-image-3.1",
        "google/gemini-3-pro-image",
        "openai/gpt-image-2",
    }
)

#: Fallback dimensions when a request names none (FLUX.1-schnell default).
_DEFAULT_WIDTH = 1024
_DEFAULT_HEIGHT = 1024

#: HTTP timeout (seconds) for the synchronous generation call.
_REQUEST_TIMEOUT_SECONDS: float = 300.0

#: Upper bound for a randomly-chosen seed when the request omits one (so the
#: sidecar always records a concrete, reproducible seed).
_MAX_RANDOM_SEED: int = 2**31 - 1


@dataclass(frozen=True)
class _ModelQuirks:
    """Per-model deviations from Together's uniform images body (live-verified).

    Why/What/Test: see the module docstring's verified matrix. Most models accept
         the uniform body (no entry -> _DEFAULT_QUIRKS); the flags below name the
         exact optional fields a divergent model rejects, or a fixed square it
         requires. Frozen so the table is immutable shared state.

    Fields:
      supports_steps: send `steps` (some models 400 on it).
      supports_seed:  send `seed`  (gpt-image 400s on it).
      supports_n:     send `n`     (gemini-3-pro 400s on it).
      image_size_enum: replace width/height with a named `image_size` aspect
                       enum (Ideogram 400s on width/height).
      forced_width/forced_height: override the requested dims with a fixed
                       square the model's pixel-area band accepts (Wan/Seedream).
    """

    supports_steps: bool = True
    supports_seed: bool = True
    supports_n: bool = True
    image_size_enum: bool = False
    forced_width: int | None = None
    forced_height: int | None = None


#: The uniform default — every model without a _MODEL_QUIRKS entry uses this
#: (schnell/dev and the four default-body flagships).
_DEFAULT_QUIRKS = _ModelQuirks()

#: Models whose request body diverges from the uniform default. Live-verified
#: 2026-07-14 (see the module docstring). Response parsing is uniform across all
#: Together models, so there is no per-model response override.
_MODEL_QUIRKS: dict[str, _ModelQuirks] = {
    "Qwen/Qwen-Image-2.0-Pro": _ModelQuirks(supports_steps=False),
    "google/imagen-4.0-ultra": _ModelQuirks(supports_steps=False),
    "google/flash-image-3.1": _ModelQuirks(supports_steps=False),
    "google/gemini-3-pro-image": _ModelQuirks(supports_steps=False, supports_n=False),
    "openai/gpt-image-2": _ModelQuirks(supports_steps=False, supports_seed=False),
    "Wan-AI/Wan2.6-image": _ModelQuirks(
        supports_steps=False, forced_width=1280, forced_height=1280
    ),
    "ByteDance/Seedream-5.0-lite": _ModelQuirks(
        supports_steps=False, forced_width=2048, forced_height=2048
    ),
    "ideogram/ideogram-4.0": _ModelQuirks(supports_steps=False, image_size_enum=True),
}


#: Ideogram supported aspect presets (name, width/height ratio). Live-verified
#: 2026-07-14: `image_size:"square_hd"` -> a 2048x2048 result. width/height are
#: rejected outright, so we map the requested aspect to the nearest preset.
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


def _build_body(
    *,
    model: str,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    disable_moderation: bool,
    quirks: _ModelQuirks,
    image_data_uri: str | None = None,
) -> dict[str, Any]:
    """Build the Together request body for `model`, honouring its per-model quirks.

    Why/What/Test: most models take the uniform body (width/height + steps + seed
         + n + response_format + disable_safety_checker); the quirks omit the
         exact fields a model rejects, force a required square, or swap
         width/height for a named `image_size` enum. For a Kontext image-EDIT
         model, the SAME body carries an extra `image_url` data-URI field
         (image_data_uri, WITH the mime prefix); it is omitted for t2i models,
         so their body is unchanged. See the module docstring's verified matrix
         and tests/test_providers.py.
    """
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": 1,
        "response_format": "base64",
        "disable_safety_checker": bool(disable_moderation),
    }

    if quirks.image_size_enum:
        body["image_size"] = _nearest_aspect(width, height, _IDEOGRAM_IMAGE_SIZES)
    else:
        body["width"] = quirks.forced_width if quirks.forced_width is not None else width
        body["height"] = quirks.forced_height if quirks.forced_height is not None else height

    if quirks.supports_steps:
        body["steps"] = steps
    if quirks.supports_seed:
        body["seed"] = seed
    if not quirks.supports_n:
        body.pop("n", None)

    if image_data_uri is not None:
        body["image_url"] = image_data_uri

    return body


class TogetherProvider(ImageProvider):
    """Together AI cloud text-to-image provider (synchronous images endpoint)."""

    name = "together"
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
        """Render `req` via Together, save a PNG + sidecar, return an ImageResult.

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
        if is_edit and not source_paths:
            raise ValueError(
                f"The Together model {model!r} is an image-edit model and requires "
                "a source image. Upload a source image to use it."
            )
        if not is_edit and source_paths:
            raise ValueError(
                f"The Together model {model!r} is text-to-image only and cannot "
                "accept a source image. Select an edit model (e.g. "
                "black-forest-labs/FLUX.1-kontext-pro) or the local (MLX) provider."
            )
        # Together edit models are SINGLE-image only (#108): plural arrays are
        # silently ignored server-side (fall back to t2i), so more than one
        # source is rejected clearly rather than dropped. max_images is 1 for
        # every Together model (the CATALOGUE never advertises more).
        if is_edit and len(source_paths) > 1:
            raise ValueError(
                f"The Together model {model!r} accepts a single source image only, "
                f"but {len(source_paths)} were provided. For multi-image editing "
                "use an AtlasCloud multi-image edit model (e.g. "
                "google/nano-banana-2/edit)."
            )

        # #111: validate the output directory before spending a cloud API call.
        # This provider mkdir'd it only after the render came back, so an
        # unmounted output volume threw away the request AND the money, and
        # reported it as a bare OSError naming the mount point.
        from xgen.output_guard import (  # noqa: PLC0415 — lazy; mirrors this module's import policy
            ensure_output_dir_writable,
        )

        ensure_output_dir_writable(config.get_output_dir("images"))

        key = config.together_api_key
        if not key:
            raise RuntimeError(
                "Together provider is not configured: set TOGETHER_API_KEY in "
                ".env.local (a git-ignored file at the project root) to use "
                "cloud generation."
            )

        width = req.width if req.width is not None else _DEFAULT_WIDTH
        height = req.height if req.height is not None else _DEFAULT_HEIGHT
        default_steps = _EDIT_MODEL_DEFAULT_STEPS.get(model) or _MODEL_DEFAULT_STEPS.get(model, 4)
        steps = req.steps if req.steps is not None else default_steps
        seed = req.seed if req.seed is not None else random.randint(0, _MAX_RANDOM_SEED)

        # For a Kontext edit model, inline the LOCAL source image as a FULL
        # data-URI (WITH the mime prefix — raw base64 is rejected) in the
        # `image_url` field (live-probe verified 2026-07-15). None for t2i.
        image_data_uri = (
            encode_image_as_png_data_uri(source_paths[0]) if is_edit and source_paths else None
        )

        # Provider-side moderation control ONLY (see module docstring). A
        # per-request override (req.disable_moderation) wins over the server
        # default (config.disable_moderation). Together's flag is the direct
        # inverse of "moderation on": disable_safety_checker == disable_moderation.
        disable_moderation = (
            req.disable_moderation
            if req.disable_moderation is not None
            else config.disable_moderation
        )

        # Per-model request body. Most models share the uniform body; a handful
        # reject specific optional fields or require a fixed square / an
        # image_size enum (see _MODEL_QUIRKS + the module docstring's matrix).
        quirks = _MODEL_QUIRKS.get(model, _DEFAULT_QUIRKS)
        body = _build_body(
            model=model,
            prompt=req.prompt,
            width=width,
            height=height,
            steps=steps,
            seed=seed,
            disable_moderation=bool(disable_moderation),
            quirks=quirks,
            image_data_uri=image_data_uri,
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
            raise RuntimeError(f"Together request failed: {exc}") from exc

        image_bytes = _decode_together_response(resp)

        # --- Re-encode to a real PNG with the standard stem + sidecar ------- #
        # Together's returned bytes are often JPEG (observed) despite the .png
        # filename and the image/png content-type served by the result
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
            "provider": "together",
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


def _decode_together_response(resp: Any) -> bytes:
    """Extract PNG/image bytes from a Together images-generations response.

    Why: Together's synchronous shape is JSON {"data":[{"b64_json": ...}], ...}
         when response_format="base64". Concentrating all response parsing
         (including the safety-rejection and non-2xx error paths) in one place
         keeps the adapter's generate() readable and mirrors the Fireworks
         decoder.
    What: On a non-2xx status, raises RuntimeError with the status + body text
         (which never contains the API key); a body that mentions a safety/NSFW
         rejection is surfaced as a clear moderation error (mirroring Fireworks'
         CONTENT_FILTERED path). On a 200 JSON body, decodes data[0].b64_json
         into image bytes. Returns the image bytes.
    Test: A fake 200 JSON with data[0].b64_json -> decoded bytes. A 400 body
         mentioning "safety" -> RuntimeError mentioning moderation. A 401 ->
         RuntimeError mentioning 401. A 200 body without a b64_json field ->
         RuntimeError naming the missing field.
    """
    status = resp.status_code

    if status != 200:
        detail = resp.text[:500] if hasattr(resp, "text") else ""
        lowered = detail.lower()
        if "safety" in lowered or "nsfw" in lowered or "content policy" in lowered:
            raise RuntimeError(
                "Together flagged this prompt/result as filtered content "
                f"(HTTP {status}); adjust the prompt and retry. Detail: {detail}"
            )
        raise RuntimeError(f"Together generation failed (HTTP {status}): {detail or '(no body)'}")

    data = resp.json()
    items = data.get("data")
    if not isinstance(items, list) or not items:
        raise RuntimeError(
            f"Together returned a response without a `data` image array (keys: {sorted(data.keys())})."
        )
    first = items[0]
    b64 = first.get("b64_json") if isinstance(first, dict) else None
    if not b64 or not isinstance(b64, str):
        keys = sorted(first.keys()) if isinstance(first, dict) else type(first).__name__
        raise RuntimeError(
            f"Together returned an image object without a decodable `b64_json` field (got: {keys})."
        )
    try:
        return base64.b64decode(b64)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError(f"Together base64 image could not be decoded: {exc}") from exc
