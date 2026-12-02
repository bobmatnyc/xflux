"""Generative bridges: routes RAW-develop removal/ai_enhance requests to mflux.

Why: The deterministic develop ops (crop, white balance, dehaze, sharpen) cannot
     remove unwanted objects, fill gaps, or perform a genuine generative
     detail-enhancement pass — that requires a generative model. Rather than
     duplicate the Fill/Kontext/t2i dispatch logic that already exists for the
     CLI's --mask / --image / plain-generation modes, this module builds a
     minimal GenerationRequest and routes it through the same `_dispatch_image`
     used by cli.py and _api.py, inheriting the render lock, model cache,
     memory limits, and JSON sidecar for free.
What: apply_removal() accepts a source image path plus EXACTLY ONE of a mask path
      (routes to dev-fill / "fill" mode) or a free-text instruction (routes to
      dev-kontext / "kontext" mode), and returns the resulting ImageResult.
      apply_img2img_enhance() accepts a source image path plus a prompt and an
      image_strength (mflux's native img2img partial-denoise knob), and
      dispatches a plain t2i model (default "dev") in "plain" mode — used by
      ai_enhance's "creative" mode, which needs a genuine partial
      re-render rather than dev-kontext's instruction-edit (which anchors too
      hard to the input to diverge meaningfully even at high guidance).
      Both bridges share _resolve_dispatch_dimensions: oversized sources
      (largest edge > MAX_REMOVAL_EDGE) are downscaled before dispatch and a
      warning is logged — tiling is NOT implemented (v1 policy is
      downscale-and-accept; see apply_removal's docstring).
Test: See tests/test_develop_removal.py — patches `_dispatch_image` and asserts
      mode/model/prompt selection, the mutual-exclusion ValueError, and the
      downscale-and-warn path for an oversized source image.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

from xgen.config import AppConfig
from xgen.dispatch import GeneratorCacheProtocol, _dispatch_image
from xgen.generators.image import StepProgressCallback
from xgen.models import GenerationRequest, ImageResult
from xgen.request_builder import GenerationMode

logger = logging.getLogger(__name__)

#: Largest edge (px) FLUX Fill/Kontext can practically process in one pass.
#: Sources exceeding this are downscaled (never tiled — tiling is a tracked
#: follow-up) before dispatch. See apply_removal's "Hi-res policy" docstring.
MAX_REMOVAL_EDGE: int = 1536

#: FLUX models require height/width to be multiples of this value.
_DIM_MULTIPLE: int = 16

#: Default prompt for Fill mode when the caller does not supply fill_prompt.
_DEFAULT_FILL_PROMPT: str = "clean plausible background, seamless"


def _cache_kwargs(generator_cache: GeneratorCacheProtocol | None) -> dict[str, Any]:
    """Return {"generator_cache": ...} only when generator_cache is set.

    Why: _dispatch_image is a monkeypatch target in many offline tests, which
         replace it with a fixed-signature fake (req, mode, config,
         progress_cb=None) predating the warm-model-cache work. Omitting the
         kwarg entirely when generator_cache is None (the overwhelming common
         case — every CLI/script call site) keeps that call shape BYTE-FOR-
         BYTE identical to before this parameter existed, so those fakes need
         no changes and the "CLI path is unaffected" requirement holds at the
         call-shape level, not just behaviourally.
    Test: _cache_kwargs(None) == {}. _cache_kwargs(cache) ==
         {"generator_cache": cache}.
    """
    return {"generator_cache": generator_cache} if generator_cache is not None else {}


def _steps_kwargs(steps: int | None) -> dict[str, Any]:
    """Return {"steps": steps} only when steps is not None.

    Why: Mirrors _cache_kwargs's call-shape-preservation rationale (see
         above) — apply_removal/apply_img2img_enhance gained a `steps`
         parameter for the develop pipeline's Fast/Balanced/Best quality
         control (xgen.develop.pipeline.QUALITY_PRESETS), but omitting the
         kwarg entirely when steps is None keeps GenerationRequest's own
         default (30) exactly as it was before this parameter existed, for
         any caller — direct tests included — that doesn't pass one.
    Test: _steps_kwargs(None) == {}. _steps_kwargs(12) == {"steps": 12}.
    """
    return {"steps": steps} if steps is not None else {}


def _round_to_multiple(value: int, multiple: int) -> int:
    """Round value down to the nearest positive multiple of `multiple`.

    Why: FLUX models require height/width divisible by 16; naive downscaling
         can land on a non-multiple, which would raise deep inside mflux.
    What: Returns max(multiple, (value // multiple) * multiple).
    Test: _round_to_multiple(1543, 16) == 1536. _round_to_multiple(10, 16) == 16
          (floor is clamped to one multiple, never 0).
    """
    rounded = (value // multiple) * multiple
    return max(multiple, rounded)


def _resolve_removal_dimensions(image_path: Path) -> tuple[int, int, int, int, bool]:
    """Return (width, height, orig_width, orig_height, downscaled) for dispatch.

    Why: Both generative bridges (apply_removal's Fill/Kontext, and
         apply_img2img_enhance's plain t2i img2img) must pass explicit
         width/height to GenerationRequest — reading the source's actual
         dimensions keeps the output aligned with the source instead of
         falling back to the unrelated default 1152x1536. Returning the
         original dimensions alongside the resolved ones lets the caller
         (_resolve_dispatch_dimensions) detect and log ANY change (not just
         the hi-res-cap case) and lets run_develop resize the result back to
         the exact original size afterward.
    What: Opens image_path (metadata only) to read its size (orig_width,
          orig_height). If the largest edge exceeds MAX_REMOVAL_EDGE, scales
          both dimensions down proportionally so the largest edge equals
          MAX_REMOVAL_EDGE. Both dimensions are then rounded down to a
          multiple of _DIM_MULTIPLE (required by FLUX). downscaled is True
          only when the hi-res cap was applied; the caller must separately
          compare (width, height) to (orig_width, orig_height) to detect a
          rounding-only change (see _resolve_dispatch_dimensions).
    Test: A 3000x2000 source with MAX_REMOVAL_EDGE=1536 returns width/height
          with largest edge <= 1536, both multiples of 16, downscaled=True.
          A 1001x777 source (below MAX_REMOVAL_EDGE, not a multiple of 16)
          returns (992, 768, 1001, 777, False) — downscaled=False but the
          resolved dims still differ from the originals.
    """
    with Image.open(image_path) as img:
        orig_width, orig_height = img.size

    width, height = orig_width, orig_height
    largest = max(width, height)
    downscaled = False
    if largest > MAX_REMOVAL_EDGE:
        scale = MAX_REMOVAL_EDGE / largest
        width = round(width * scale)
        height = round(height * scale)
        downscaled = True

    width = _round_to_multiple(width, _DIM_MULTIPLE)
    height = _round_to_multiple(height, _DIM_MULTIPLE)
    return width, height, orig_width, orig_height, downscaled


def _resolve_dispatch_dimensions(image_path: Path, *, bridge_name: str) -> tuple[int, int]:
    """Resolve dispatch (width, height) for image_path, warning on any change.

    Why: Both apply_removal (Fill/Kontext) and apply_img2img_enhance (plain
         t2i img2img, used by ai_enhance's "creative" mode) must
         dispatch at dimensions divisible by 16, capped at MAX_REMOVAL_EDGE —
         sharing the dimension math and warn-on-change policy here avoids
         duplicating it across both bridges.
    What: Delegates to _resolve_removal_dimensions for the width/height
          computation; logs a warning (naming the calling bridge via
          bridge_name) when either the hi-res cap or multiple-of-16 rounding
          changed the dispatched size relative to the source; returns just
          (width, height) for the caller to pass straight to GenerationRequest.
    Test: See tests/test_develop_removal.py's hi-res/rounding tests (exercised
          via apply_removal) and tests/test_develop_pipeline.py's
          ai_enhance "creative" tests (exercised via apply_img2img_enhance).
    """
    width, height, orig_width, orig_height, downscaled = _resolve_removal_dimensions(image_path)
    was_changed = downscaled or (width, height) != (orig_width, orig_height)
    if was_changed:
        if downscaled:
            logger.warning(
                "%s: source image %s (%dx%d) exceeds MAX_REMOVAL_EDGE=%dpx; "
                "downscaling to %dx%d before dispatch (tiling not implemented "
                "— output resolution will be lower than the source; "
                "run_develop resizes its working buffer back to %dx%d after "
                "this step).",
                bridge_name,
                image_path,
                orig_width,
                orig_height,
                MAX_REMOVAL_EDGE,
                width,
                height,
                orig_width,
                orig_height,
            )
        else:
            logger.warning(
                "%s: source image %s (%dx%d) is not a multiple of %dpx; "
                "dispatching at %dx%d instead (FLUX models require "
                "dimensions divisible by %d) — run_develop resizes its "
                "working buffer back to %dx%d after this step.",
                bridge_name,
                image_path,
                orig_width,
                orig_height,
                _DIM_MULTIPLE,
                width,
                height,
                _DIM_MULTIPLE,
                orig_width,
                orig_height,
            )
    return width, height


def _check_mask_dimensions(image_path: Path, mask_path: Path) -> None:
    """Raise ValueError when mask_path's dimensions don't match image_path's.

    Why: Generative removal runs AFTER crop/white-balance/dehaze in
         run_develop's pipeline order, so a mask drawn against the *original*
         source can silently misalign with the post-crop working buffer
         (e.g. a mask meant to cover the bottom-right corner of a 4000x3000
         source would land somewhere else entirely on a 1024x1024 cropped
         buffer). Silently resizing the mask would compound the confusion —
         a hard, explicit error is safer than a best-effort guess.
    What: Opens both images (metadata only) and compares (width, height).
          Raises ValueError naming both sizes when they differ; no-op when
          they match.
    Test: A mask matching the image's size passes silently. A mismatched
          mask raises ValueError mentioning both sizes.
    """
    with Image.open(image_path) as img:
        image_size = img.size
    with Image.open(mask_path) as mask_img:
        mask_size = mask_img.size
    if image_size != mask_size:
        raise ValueError(
            f"apply_removal: mask dimensions {mask_size[0]}x{mask_size[1]} do "
            f"not match the working image dimensions "
            f"{image_size[0]}x{image_size[1]}. Generative removal runs after "
            "crop/white-balance/dehaze, so the mask must be drawn against "
            "the post-crop working buffer, not the original source — "
            "regenerate the mask at the exact working size (resizing it "
            "automatically here would silently misalign the edit)."
        )


def apply_removal(
    image_path: Path,
    *,
    mask_path: Path | None,
    instruction: str | None,
    fill_prompt: str | None,
    config: AppConfig,
    steps: int | None = None,
    progress_cb: StepProgressCallback | None = None,
    generator_cache: GeneratorCacheProtocol | None = None,
) -> ImageResult:
    """Remove/replace content in image_path via FLUX Fill (mask) or Kontext (instruction).

    Why: Bridges the deterministic develop pipeline to the existing generative
         image-editing infrastructure without duplicating its dispatch, model
         cache, render-lock, or sidecar logic.
    What: Exactly one of mask_path or instruction must be provided:
            - mask_path set -> builds a "dev-fill" GenerationRequest (prompt =
              fill_prompt or a neutral default) and dispatches in "fill" mode.
            - instruction set -> builds a "dev-kontext" GenerationRequest
              (prompt = instruction) and dispatches in "kontext" mode.
          Raises ValueError when neither or both are provided.
          The GenerationRequest's output_dir is config.get_develop_scratch_dir()
          — the result is an intermediate raster for the develop pipeline, not
          a final user-facing output.

          Mask/buffer size guard: when mask_path is set, its dimensions must
          exactly match image_path's dimensions (the post-crop working
          buffer) — a mismatch raises ValueError rather than silently
          resizing the mask (see _check_mask_dimensions).

          Hi-res policy (v1, approved): FLUX Fill/Kontext are not tiled. When
          image_path's largest edge exceeds MAX_REMOVAL_EDGE (1536 px), the
          request is dispatched at a downscaled resolution (largest edge ==
          MAX_REMOVAL_EDGE, both dimensions rounded to multiples of 16).
          Separately, ANY dimension change relative to image_path's actual
          size — including a rounding-only change for a source below
          MAX_REMOVAL_EDGE that isn't already a multiple of 16 — is logged as
          a warning via the standard logger (see _resolve_dispatch_dimensions),
          so a caller (run_develop) can resize the result back to the exact
          original size afterward. Tiling to preserve full resolution through
          the hi-res cap is a tracked follow-up, not implemented here.

          steps, when provided, overrides GenerationRequest's own default
          (30) — this is the develop pipeline's Fast/Balanced/Best quality
          control's real lever for removal (see
          xgen.develop.pipeline.QUALITY_PRESETS): fewer diffusion steps is
          the dominant cost/quality tradeoff for both dev-fill and
          dev-kontext, far more than model load. None (the default) omits
          the kwarg entirely, preserving GenerationRequest's own default —
          unchanged behaviour for any caller that doesn't pass one.

          progress_cb, when provided, is forwarded to _dispatch_image and from
          there to the Fill/Kontext generator's generate() — called once per
          diffusion step with (fraction, step, total_steps), so a caller
          (run_develop -> JobManager) can report real progress on a running
          job. None (the default) is a no-op.
    Test: See tests/test_develop_removal.py.
    """
    if bool(mask_path) == bool(instruction):
        raise ValueError(
            "apply_removal requires exactly one of mask_path or instruction "
            f"(got mask_path={mask_path!r}, instruction={instruction!r})."
        )

    if mask_path is not None:
        _check_mask_dimensions(image_path, mask_path)

    width, height = _resolve_dispatch_dimensions(image_path, bridge_name="apply_removal")

    scratch_dir = config.get_develop_scratch_dir()
    mode: GenerationMode
    if mask_path is not None:
        prompt = fill_prompt if fill_prompt is not None else _DEFAULT_FILL_PROMPT
        req = GenerationRequest(
            prompt=prompt,
            model="dev-fill",
            image_path=str(image_path),
            mask_path=str(mask_path),
            width=width,
            height=height,
            output_dir=scratch_dir,
            **_steps_kwargs(steps),
        )
        mode = "fill"
    else:
        # instruction is guaranteed non-None here by the exclusivity guard above.
        req = GenerationRequest(
            prompt=instruction or "",
            model="dev-kontext",
            image_path=str(image_path),
            width=width,
            height=height,
            output_dir=scratch_dir,
            **_steps_kwargs(steps),
        )
        mode = "kontext"

    return _dispatch_image(
        req, mode, config, progress_cb=progress_cb, **_cache_kwargs(generator_cache)
    )


def apply_img2img_enhance(
    image_path: Path,
    *,
    prompt: str,
    image_strength: float,
    config: AppConfig,
    model: str = "dev",
    steps: int | None = None,
    progress_cb: StepProgressCallback | None = None,
    generator_cache: GeneratorCacheProtocol | None = None,
) -> ImageResult:
    """Run a t2i img2img partial-denoise pass on image_path via GenerationRequest.

    Why: ai_enhance's "creative" mode needs a genuine partial re-render,
         not just an instruction-edit — dev-kontext (used by apply_removal)
         anchors hard to the input and barely moves pixels even at a much
         higher guidance (confirmed empirically: mean pixel diff ~5 either
         way). A plain t2i model (default "dev") dispatched with image_path +
         image_strength set is mflux's native img2img mode — see
         generators.image._build_generate_kwargs, which forwards both
         verbatim for any kind="t2i" ModelSpec — giving a real, tunable
         denoise-and-regenerate pass instead.
    What: Resolves dispatch width/height the same way apply_removal does
          (rounded to a multiple of 16, capped at MAX_REMOVAL_EDGE — see
          _resolve_dispatch_dimensions), builds a GenerationRequest with
          image_path=str(image_path), image_strength=image_strength (mflux's
          fraction of the ORIGINAL image to PRESERVE — verified against
          mflux's own config.py: init_time_step = max(1,
          int(num_inference_steps * strength)); time_steps =
          range(init_time_step, num_inference_steps), so HIGHER strength
          starts denoising LATER, runs FEWER steps, and stays CLOSER to the
          source; 0.0 ~= full re-render from noise, 1.0 ~= untouched), the
          given prompt and model (default "dev"), and dispatches via
          _dispatch_image in "plain" mode — the same mode ordinary
          --model dev generation uses. guidance/steps are left at the
          model's own defaults (not overridden) — image_strength alone
          controls how far the result diverges from image_path. output_dir
          is config.get_develop_scratch_dir() — the result is an
          intermediate raster for the develop pipeline, not a final
          user-facing output. steps, when provided, overrides
          GenerationRequest's own default (30) — the develop pipeline's
          Fast/Balanced/Best quality control's lever for "creative" ai_enhance
          (see xgen.develop.pipeline.QUALITY_PRESETS); None (the default)
          omits the kwarg, preserving the prior default for any caller that
          doesn't pass one. progress_cb, when provided, is forwarded to
          _dispatch_image and from there to MFluxImageGenerator.generate() —
          called once per diffusion step with (fraction, step, total_steps).
          None (the default) is a no-op.
    Test: See tests/test_develop_pipeline.py — ai_enhance's "creative"
          strength calls this (mocked _dispatch_image); asserts model,
          image_path, image_strength, prompt on the built GenerationRequest,
          and mode == "plain" on the dispatched call.
    """
    width, height = _resolve_dispatch_dimensions(image_path, bridge_name="apply_img2img_enhance")
    scratch_dir = config.get_develop_scratch_dir()
    req = GenerationRequest(
        prompt=prompt,
        model=model,
        image_path=str(image_path),
        image_strength=image_strength,
        width=width,
        height=height,
        output_dir=scratch_dir,
        **_steps_kwargs(steps),
    )
    return _dispatch_image(
        req, "plain", config, progress_cb=progress_cb, **_cache_kwargs(generator_cache)
    )
