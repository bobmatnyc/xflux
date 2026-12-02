"""Generative bridge: routes a resolved style template to FLUX Kontext.

Why: A style template is a reusable bundle of a Kontext instruction plus
     tuned model/params — this module is the one place that turns
     (template, source image) into an actual generation, the same way
     xgen.develop.removal.apply_removal bridges the RAW-develop pipeline to
     dev-fill/dev-kontext without duplicating dispatch, model-cache,
     render-lock, or sidecar logic. apply_style is a near-clone of
     apply_removal's instruction (Kontext) branch, generalised to accept a
     ResolvedStyleTemplate instead of a raw instruction string.
What: apply_style() accepts a resolved style template and a source image
     path, builds a GenerationRequest (prompt = the template's instruction,
     optionally overridden; model = template.spec.model, default
     "dev-kontext"; guidance/steps = the resolved override chain), and
     dispatches it through the SAME `_dispatch_image` seam used by cli.py,
     _api.py, and xgen.develop.removal — inheriting the render lock, model
     cache, memory limits, and JSON sidecar for free (KontextImageGenerator
     writes its own sidecar when GenerationRequest.metadata is True, the
     default — no separate sidecar-writing logic is needed here).
     dev-kontext preserves the SOURCE canvas rather than rendering at a
     model-native size, so a small source (e.g. a 400x400 photo) would
     otherwise produce a 400x400 output with no room for dense engraving-
     quality linework. _resolve_style_dimensions fixes this: sources whose
     long edge is below the resolved target_long_edge are upscaled
     (Lanczos, aspect-preserving, mod-16-aligned) to a scratch copy BEFORE
     dispatch; sources already at or above the target reuse the existing
     downscale-and-warn guard (_resolve_dispatch_dimensions) unchanged.
Test: See tests/test_styles_apply.py — patches `_dispatch_image` and asserts
     prompt/model/guidance/steps selection, the override precedence
     (explicit override > template value > GenerationRequest field default),
     the downscale-and-warn path for an oversized source image (shared with
     xgen.develop.removal via _resolve_dispatch_dimensions), and the new
     upscale-for-small-inputs path (target_long_edge precedence, Lanczos
     upscale, mod-16 alignment, scratch-file cleanup).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PIL import Image, ImageOps

from xgen.config import AppConfig
from xgen.develop.removal import (
    _DIM_MULTIPLE,
    _cache_kwargs,
    _resolve_dispatch_dimensions,
    _round_to_multiple,
)
from xgen.dispatch import GeneratorCacheProtocol, _dispatch_image
from xgen.generators.image import StepProgressCallback
from xgen.models import GenerationRequest, ImageResult
from xgen.styles.schema import ResolvedStyleTemplate

logger = logging.getLogger(__name__)

#: Long-edge (px) used when neither a per-call override nor the template's
#: own target_long_edge is set. dev-kontext preserves the source canvas, so
#: this is the effective "render resolution" for any style-apply run unless
#: overridden — 1024 gives dense pen-and-ink/engraving styles enough canvas
#: to render fine linework without excessive render time.
DEFAULT_TARGET_LONG_EDGE: int = 1024


def _resolve_style_dimensions(
    image_path: Path,
    *,
    target_long_edge: int,
    scratch_dir: Path,
) -> tuple[Path, int, int]:
    """Resolve the dispatch source path and (width, height) for apply_style.

    Why: dev-kontext preserves the SOURCE canvas, so a source smaller than
         the resolved target_long_edge must be upscaled BEFORE dispatch —
         passing a larger width/height to GenerationRequest alone does not
         enlarge the pixels dev-kontext conditions on. Sources already at or
         above target_long_edge reuse the existing hi-res downscale-and-round
         guard unchanged (shared with apply_removal/apply_img2img_enhance via
         _resolve_dispatch_dimensions) so this function never duplicates
         that cap logic.
    What: Opens image_path (metadata only) to read its size. When its long
          edge is SMALLER than target_long_edge, scales both dimensions up
          proportionally so the long edge equals target_long_edge, rounds
          each to a multiple of _DIM_MULTIPLE (FLUX requires this — via the
          shared _round_to_multiple), Lanczos-resamples the source to a
          fresh PNG under scratch_dir, and returns (scratch_path, new_width,
          new_height). When the source's long edge is already >=
          target_long_edge, delegates entirely to
          _resolve_dispatch_dimensions (the existing downscale-if-oversized/
          round-to-16 guard) and returns (image_path, width, height)
          UNCHANGED — no upscale, no new file written. The caller is
          responsible for deleting the returned path when it differs from
          image_path (compare by identity/equality).
    Test: A 400x400 source with target_long_edge=1024 returns a scratch path
          (not image_path) with width == height == 1024 (already a multiple
          of 16). A 2000x1500 source with target_long_edge=1024 returns
          image_path unchanged with dims capped per
          _resolve_dispatch_dimensions (no upscale — source already exceeds
          the target). A 1024x1024 source with target_long_edge=1024 returns
          image_path unchanged (already at target, mod-16 aligned, no-op).
    """
    with Image.open(image_path) as img:
        orig_width, orig_height = img.size

    source_long_edge = max(orig_width, orig_height)
    if source_long_edge < target_long_edge:
        scale = target_long_edge / source_long_edge
        new_width = _round_to_multiple(round(orig_width * scale), _DIM_MULTIPLE)
        new_height = _round_to_multiple(round(orig_height * scale), _DIM_MULTIPLE)

        scratch_dir.mkdir(parents=True, exist_ok=True)
        upscaled_path = scratch_dir / f"{image_path.stem}_upscaled_{new_width}x{new_height}.png"
        with Image.open(image_path) as img:
            # honor EXIF Orientation; no-op if absent
            oriented = ImageOps.exif_transpose(img)
            oriented.convert("RGB").resize((new_width, new_height), Image.Resampling.LANCZOS).save(
                upscaled_path
            )

        logger.info(
            "apply_style: source image %s (%dx%d) is below target_long_edge=%dpx; "
            "upscaling to %dx%d (Lanczos) before dispatch: %s",
            image_path,
            orig_width,
            orig_height,
            target_long_edge,
            new_width,
            new_height,
            upscaled_path,
        )
        return upscaled_path, new_width, new_height

    width, height = _resolve_dispatch_dimensions(image_path, bridge_name="apply_style")
    return image_path, width, height


def apply_style(
    image_path: Path,
    *,
    template: ResolvedStyleTemplate,
    instruction_override: str | None = None,
    guidance: float | None = None,
    steps: int | None = None,
    target_long_edge: int | None = None,
    config: AppConfig,
    progress_cb: StepProgressCallback | None = None,
    generator_cache: GeneratorCacheProtocol | None = None,
) -> ImageResult:
    """Apply a resolved style template to image_path via FLUX Kontext (or the template's model).

    Why: Bridges style templates to the existing generative image-editing
         infrastructure without duplicating its dispatch, model cache,
         render-lock, or sidecar logic — mirrors
         xgen.develop.removal.apply_removal's instruction/Kontext branch.
    What: The final instruction is instruction_override when provided,
          otherwise template.spec.instruction — prompt assembly happens
          entirely in this seam (Kontext bypasses prompt_formatter, so
          format_prompt is never called). guidance/steps resolve in this
          order: the explicit keyword argument, then the template's own
          spec.guidance/spec.steps, then (when both are None)
          GenerationRequest's own field defaults (3.5 / 30) — the same
          "no MODEL_REGISTRY resolution in the bridge" policy apply_removal
          uses. target_long_edge resolves in the SAME precedence shape: the
          explicit keyword argument, then template.spec.target_long_edge,
          then DEFAULT_TARGET_LONG_EDGE (1024) when both are None. Dispatch
          dimensions AND the dispatch source path are resolved together via
          _resolve_style_dimensions: a source smaller than the resolved
          target_long_edge is Lanczos-upscaled (aspect-preserving, mod-16
          aligned) to a scratch copy under config.get_develop_scratch_dir()
          BEFORE dispatch — dev-kontext preserves the source canvas, so
          upscaling the source is the only way to get a larger render; a
          source already at or above the target reuses the existing
          downscale-and-warn guard unchanged
          (xgen.develop.removal._resolve_dispatch_dimensions). The scratch
          upscaled copy (when one was written) is deleted after dispatch,
          success or failure — the user's original source file is NEVER
          modified or overwritten. output_dir is config.get_output_dir(
          "styles") — applied styles are a final user-facing output, not a
          develop-pipeline intermediate (unlike apply_removal's scratch_dir).
          progress_cb, when provided, is forwarded to _dispatch_image and
          from there to KontextImageGenerator.generate() — called once per
          diffusion step with (fraction, step, total_steps). None (the
          default) is a no-op.
    Test: See tests/test_styles_apply.py.
    """
    final_instruction = (
        instruction_override if instruction_override is not None else template.spec.instruction
    )
    if not final_instruction.strip():
        raise ValueError(
            "apply_style: resolved instruction is empty — provide a non-blank "
            "instruction_override or use a template with a non-blank instruction."
        )

    resolved_guidance = guidance if guidance is not None else template.spec.guidance
    resolved_steps = steps if steps is not None else template.spec.steps
    resolved_target_long_edge = (
        target_long_edge
        if target_long_edge is not None
        else (
            template.spec.target_long_edge
            if template.spec.target_long_edge is not None
            else DEFAULT_TARGET_LONG_EDGE
        )
    )

    dispatch_path, width, height = _resolve_style_dimensions(
        image_path,
        target_long_edge=resolved_target_long_edge,
        scratch_dir=config.get_develop_scratch_dir(),
    )

    req = GenerationRequest(
        prompt=final_instruction,
        model=template.spec.model,
        image_path=str(dispatch_path),
        width=width,
        height=height,
        output_dir=config.get_output_dir("styles"),
    )
    # None means "fall back to GenerationRequest's own field default" (3.5 /
    # 30) rather than a MODEL_REGISTRY lookup — same policy apply_removal
    # uses. GenerationRequest is a plain (non-frozen) BaseModel, so a
    # post-construction assignment is the simplest type-safe way to apply an
    # override only when one is actually resolved.
    if resolved_guidance is not None:
        req.guidance = resolved_guidance
    if resolved_steps is not None:
        req.steps = resolved_steps

    try:
        result = _dispatch_image(
            req, "kontext", config, progress_cb=progress_cb, **_cache_kwargs(generator_cache)
        )
    finally:
        # dispatch_path is a scratch upscale copy only when it differs from
        # the caller's original image_path (see _resolve_style_dimensions) —
        # clean it up unconditionally (success or failure) so scratch space
        # never accumulates; the user's original source is never touched.
        if dispatch_path != image_path:
            dispatch_path.unlink(missing_ok=True)

    # Record style provenance the reused Generate sidecar can't know about: the
    # style TEMPLATE that was applied and the ORIGINAL source photo (image_path,
    # never the scratch upscale copy). _dispatch_image wrote a Generate-shaped
    # sidecar during dispatch (GenerationRequest.metadata defaults True); merge
    # these two fields into it on disk so the gallery's provenance panel can
    # tell a styled output apart and show what it was made from.
    _record_style_provenance(
        result.path.with_suffix(".json"),
        style_template=template.spec.name,
        source_image=image_path,
    )
    return result


def _record_style_provenance(
    sidecar_path: Path, *, style_template: str, source_image: Path
) -> None:
    """Merge style provenance (template + source photo) into an existing sidecar.

    Why: apply_style reuses the Generate image sidecar (via _dispatch_image),
         which records the prompt/model/seed but NOT that a style template was
         applied or WHICH source photo it transformed — the two facts a gallery
         "what was done" panel needs to identify a styled output. The base
         generator has no concept of styles, so this seam patches them in after
         the fact.
    What: Reads the JSON sidecar _dispatch_image just wrote, adds `style_template`
          (the applied template's name) and `source_image` (the original source
          path as a string — never the scratch upscale copy), and writes it back
          to disk. A no-op when the sidecar is absent (GenerationRequest.metadata
          disabled) — there is nothing to augment.
    Test: See tests/test_styles_apply.py::test_style_sidecar_records_source_and_template.
    """
    if not sidecar_path.exists():
        return
    meta: dict[str, object] = json.loads(sidecar_path.read_text())
    meta["style_template"] = style_template
    meta["source_image"] = str(source_image)
    sidecar_path.write_text(json.dumps(meta, indent=2))


__all__ = ["DEFAULT_TARGET_LONG_EDGE", "apply_style"]
