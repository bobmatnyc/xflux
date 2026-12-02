"""RAW-develop pipeline orchestrator: composes the deterministic ops and the
generative-removal/ai_enhance bridges into a single run_develop() entry point.

Why: Crop, white balance, dehaze, generative removal, generative ai_enhance,
     and sharpen must run in a fixed, predictable order so the same
     DevelopSpec always produces the same pipeline shape (only the pixel
     values differ across models/seeds). Centralising the composition here
     keeps the CLI sub-app (a later step) a thin wrapper around one typed
     function.
What: DevelopSpec is the fully-typed, validated pipeline configuration.
      run_develop() decodes-or-opens the source into an RGBArray, applies crop,
      white balance, and dehaze in order, optionally routes through
      apply_removal() (generative object removal/replacement) and again for
      ai_enhance (a generative detail pass — "faithful" (default) runs
      apply_seedvr2_upscale's SeedVR2-3B faithful diffusion upscaler, which
      adds real resolution while preserving fine structure (faces, hands,
      text); "creative" runs apply_img2img_enhance's plain t2i img2img
      partial re-render, an honest re-interpretation that WILL alter fine
      detail. Both share the _run_generative_step scratch-file dance via a
      dispatch callback, but "faithful" skips the resize-back — SeedVR2 is
      intentionally RESOLUTION-CHANGING, unlike every other generative
      bridge), applies sharpen, optionally applies synthetic depth-of-field
      (aperture — Apple Depth Pro depth estimation via xgen.develop.refocus
      plus xgen.develop.ops.apply_depth_of_field, run LAST as a final
      optical effect), encodes to the requested container format, and
      writes a JSON sidecar. DevelopResult is the typed return value.
Test: See tests/test_develop_pipeline.py — end-to-end on a small synthetic PNG
      (bypasses rawpy), asserting output file + sidecar, ops_applied ordering,
      per-format encoding, and all validation guards (tiff16+removal,
      tiff16+ai_enhance, crop+crop_aspect exclusivity,
      remove_mask+remove_instruction exclusivity).
"""

from __future__ import annotations

import json
import logging
import re
import struct
import time
import typing
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, field_validator, model_validator

from xgen._mlx_shim import shim as _mlx_shim
from xgen.config import AppConfig
from xgen.develop.ops import (
    RGBArray,
    acutance,
    apply_depth_of_field,
    crop,
    crop_to_aspect,
    dehaze,
    local_contrast,
    reduce_chromatic_aberration,
    sharpen_detail,
    tone_curve,
    vibrance,
    white_balance,
)
from xgen.develop.raw import decode_raw, is_raw_path
from xgen.develop.refocus import compute_depth_map
from xgen.develop.removal import _cache_kwargs, apply_img2img_enhance, apply_removal
from xgen.develop.upscale import SeedVR2CacheProtocol, apply_seedvr2_upscale
from xgen.dispatch import GeneratorCacheProtocol
from xgen.generators.image import StepProgressCallback, _build_output_stem, _default_now_tag
from xgen.models import ImageResult
from xgen.output_guard import ensure_output_dir_writable
from xgen.paths import _xflux_logs_dir
from xgen.render_lock import render_lock
from xgen.settings_store import QualityLevel, SettingsStore

logger = logging.getLogger(__name__)


class DevelopGeneratorCacheProtocol(GeneratorCacheProtocol, SeedVR2CacheProtocol, Protocol):
    """Combined structural type covering every generative bridge run_develop calls.

    Why: run_develop forwards ONE generator_cache object to apply_removal/
         apply_img2img_enhance (which need GeneratorCacheProtocol.get) AND
         apply_seedvr2_upscale (which needs SeedVR2CacheProtocol.get_seedvr2)
         — xgen.warm_manager.GeneratorCache implements both structurally, so
         this Protocol is the type run_develop's own parameter carries.
    Test: xgen.warm_manager.GeneratorCache satisfies this Protocol
         structurally — see tests/test_warm_manager.py.
    """


#: Output container format for run_develop(). Mirrors AppConfig.develop_default_format.
DevelopFormat = Literal["png", "tiff16", "jpeg"]

#: Which generative bridge the ai_enhance pass dispatches to.
#: "faithful" (default): mflux's SeedVR2-3B diffusion upscaler
#:   (apply_seedvr2_upscale) — a genuinely FAITHFUL upscaler that adds real
#:   resolution while preserving fine structure (faces, hands, text); a
#:   head-to-head bake-off showed it keeping both interlocked hands AND face
#:   identity intact, in 1 diffusion step / ~4s / ~11.5 GB peak, versus the
#:   old dev-kontext "faithful" path (barely moved pixels — mean diff ~5 —
#:   since Kontext anchors hard to the input regardless of guidance; removed
#:   entirely, superseded by SeedVR2) and the img2img "creative" path (which
#:   genuinely hallucinates fine detail). SeedVR2 CHANGES the image's
#:   resolution — that is the point — so the pipeline must not resize its
#:   output back to the pre-step size (see run_develop's Why note and
#:   _run_generative_step's resize_back parameter).
#: "creative": apply_img2img_enhance's plain t2i img2img partial re-render
#:   (model "dev"). image_strength (see _AI_ENHANCE_CREATIVE_AMOUNT) is
#:   mflux's fraction-of-the-ORIGINAL-to-PRESERVE knob (verified empirically
#:   against mflux's own config.py: init_time_step = max(1,
#:   int(num_inference_steps * strength)); time_steps = range(init_time_step,
#:   num_inference_steps) — HIGHER strength means denoising starts LATER, so
#:   FEWER steps run and the result stays CLOSER to the source; 0.0 ~= full
#:   re-render from noise, 1.0 ~= untouched). At the tuned default (~0.88)
#:   this keeps the same subject/scene/identity while genuinely
#:   re-interpreting fine detail/texture — an honest creative re-render, not
#:   a faithful capture.
AiEnhanceMode = Literal["faithful", "creative"]

#: "creative" ai_enhance_mode prompt for the img2img (apply_img2img_enhance)
#: pass — a plain positive generation prompt, not an instruction (dev is a t2i
#: model, not an instruction-edit model). Paired with a high image_strength
#: (see _AI_ENHANCE_CREATIVE_AMOUNT — mflux's fraction-of-original-to-
#: PRESERVE) so the source composition/subject/identity is kept intact while
#: the prompt steers what the regenerated fine detail looks like.
_AI_ENHANCE_CREATIVE_PROMPT: str = (
    "professional high-resolution photograph, razor-sharp focus, fine "
    "realistic detail and texture, high micro-contrast and clarity, natural "
    "color, shot on a high-end camera and prime lens"
)

#: Default mflux img2img denoise strength for ai_enhance_mode="creative" —
#: this IS mflux's image_strength, the fraction of the ORIGINAL image to
#: PRESERVE (verified empirically against mflux's config.py; see
#: AiEnhanceMode's docstring for the exact formula). 0.0 ~= full
#: re-render from noise; 1.0 ~= untouched. HIGHER means CLOSER to the
#: source — the inverse of what the name "strength" might suggest for a
#: denoise amount. 0.88 is the empirically-confirmed sweet spot: enough
#: preserved structure that subject/identity/composition never drift, while
#: still regenerating real fine detail/texture for a visibly sharper result.
#: Below ~0.80 identity starts to drift; ~0.30 (the old, inverted default)
#: produced a near-total hallucination of a different photo. Matches the
#: /improve slider's default; used when ai_enhance_amount is unset.
_AI_ENHANCE_CREATIVE_AMOUNT: float = 0.88

#: Default SeedVR2 target: double the source's shortest edge. See
#: DevelopSpec.upscale_resolution and apply_seedvr2_upscale/_parse_resolution.
_AI_ENHANCE_DEFAULT_UPSCALE_RESOLUTION: str = "2x"

#: #119: default fraction of the plain (unsharpened) Lanczos upscale blended
#: back over SeedVR2's output — see DevelopSpec.ai_enhance_blend and
#: xgen.develop.upscale.blend_source_detail. Chosen from a measured sweep of a
#: REAL SeedVR2 run on a realistic 3000x2000 fixture, as the smallest value at
#: which the enhance pass is no worse than its pre-#119 behaviour on every
#: measured axis: flat-region grain retention 30.9% -> 45.2% of source,
#: resolved fine detail 77.4% -> 88.4%, fine-detail fidelity r=+0.59 -> +0.91,
#: silhouette rim 0.0465 -> 0.0480 luma (parity). Raw SeedVR2 (blend 0.0) keeps
#: only 12.6% of the grain and leaves a 0.0768 rim, 5.6x the source's own.
#: 0.0 reproduces raw SeedVR2 exactly; 1.0 is a plain upscale with no AI detail.
_AI_ENHANCE_DEFAULT_BLEND: float = 0.5

#: Matches a bare pixel integer ("768") or an mflux scale-factor string
#: ("2x", "1.5x") — the two forms SeedVR2.generate_image's `resolution`
#: kwarg accepts (see xgen.develop.upscale._parse_resolution).
_UPSCALE_RESOLUTION_PATTERN = re.compile(r"^\d+$|^\d+(\.\d+)?x$", re.IGNORECASE)


@dataclass(frozen=True)
class QualityPreset:
    """One Fast/Balanced/Best level's override values for the generative stages.

    Why: A Kontext removal costs ~4 minutes almost entirely from its 28-30
         step DIFFUSION pass, not model load — warm caching does not help
         diffusion step count, only load time. The real, measured lever is
         fewer diffusion steps (and, for the heaviest stage, a lower working
         resolution), so QUALITY_PRESETS is the one place that tradeoff is
         tuned, letting the pipeline apply it uniformly instead of scattering
         magic numbers across removal/ai_enhance call sites.
    What: removal_steps overrides the diffusion step count for generative
          removal (dev-fill / dev-kontext, via apply_removal's `steps`
          kwarg — GenerationRequest itself defaults steps to 30 when
          unset, which is exactly what "best" reproduces). creative_steps is
          the same override for ai_enhance_mode="creative"
          (apply_img2img_enhance's `steps` kwarg). SeedVR2
          (ai_enhance_mode="faithful") has NO step-count knob at all — mflux's
          SeedVR2.generate_image hardcodes num_inference_steps=1 — so its
          only real speed lever is the resolution it targets:
          upscale_resolution, when not None, REPLACES
          DevelopSpec.upscale_resolution for the SeedVR2 dispatch; None
          (used by "best" and "balanced" — SeedVR2 has no further step lever
          to reduce, so balanced leaves it alone) leaves
          DevelopSpec.upscale_resolution completely untouched.
    Test: See tests/test_develop_pipeline.py::TestQualityPresets.
    """

    removal_steps: int
    creative_steps: int
    upscale_resolution: str | None


#: Single source of truth for the develop pipeline's Fast/Balanced/Best
#: quality control (DevelopSpec.quality / Settings.default_quality — see
#: QualityPreset's docstring for what each field actually changes). Values
#: were chosen to be a REAL, tunable speed/quality tradeoff, not a token
#: gesture — edit this dict alone to retune any level.
#:   "best": today's exact defaults — removal_steps=30 and creative_steps=30
#:     both match GenerationRequest's own default (used implicitly before
#:     this quality control existed, since apply_removal/apply_img2img_enhance
#:     never set `steps`); upscale_resolution=None leaves
#:     DevelopSpec.upscale_resolution (default "2x") untouched. Byte-for-byte
#:     reproduction of pre-quality-control behaviour is a hard requirement.
#:   "balanced": a moderate step reduction on removal/creative (still good
#:     quality, meaningfully faster) — SeedVR2's working resolution is left
#:     alone since it has no step lever left to cut.
#:   "fast": an aggressive step reduction, plus a capped SeedVR2 working
#:     resolution (short-edge target ~1024px, well within the ~768-1024px
#:     range that stays clearly faster without breaking removal quality).
QUALITY_PRESETS: dict[QualityLevel, QualityPreset] = {
    "best": QualityPreset(removal_steps=30, creative_steps=30, upscale_resolution=None),
    "balanced": QualityPreset(removal_steps=20, creative_steps=20, upscale_resolution=None),
    "fast": QualityPreset(removal_steps=12, creative_steps=12, upscale_resolution="1024"),
}


#: Percentile of the Depth Pro depth map (0 = nearest .. 1 = farthest) used
#: to auto-select the "foreground" focus plane for spec.aperture > 0. A low
#: percentile (rather than the bare minimum, np.min) is robust to a handful
#: of noisy near-zero depth outliers while still landing solidly on the
#: nearest real subject. v1 scope is auto-foreground-focus ONLY — manual
#: focus-point (e.g. click-to-focus at an arbitrary depth) selection is a
#: clear future extension, not implemented here.
_APERTURE_FOCUS_PERCENTILE: float = 5.0


@dataclass(frozen=True)
class DevelopProgress:
    """One stage-aware progress update emitted by run_develop().

    Why: A single float (0..1) cannot distinguish "loading the model weights"
         from "on diffusion step 3 of 20" from "just finished dehaze" — all
         three looked identical to callers before this type existed, so the
         UI had nothing truthful to show during the long silent model-load or
         any deterministic op. Carrying a machine-readable stage key alongside
         a human label lets JobManager/the API forward both without either
         layer needing to know what each stage means.
    What: stage is the machine key (see run_develop's STAGES table in its
          docstring, e.g. "load", "dehaze", "enhance_load", "enhance").
          label is the matching human caption ("Loading photo", "Dehaze",
          "Loading model", "Enhancing"). fraction is 0.0-1.0 complete WITHIN
          the current generative pass (0.0 for every deterministic/model-load
          marker, which has no sub-progress of its own). step/total_steps are
          the 1-based current/total diffusion step for a generative stage
          ("removing"/"enhance"), else both None.
    Test: A deterministic marker (e.g. stage="dehaze") has fraction=0.0,
         step=None, total_steps=None. A generative marker built from
         StepProgressCallback's (frac, step, total) carries those values
         verbatim alongside stage="enhance"/"removing". The special
         stage="interim" marker (see _emit_interim) carries a non-None
         interim_result_path — the on-disk path of a fast,
         deterministic-ops-only preview render, emitted once per run right
         after the deterministic-ops block finishes and only when the spec
         includes at least one generative stage; every other marker's
         interim_result_path is None.
    """

    stage: str
    label: str
    fraction: float
    step: int | None
    total_steps: int | None
    interim_result_path: Path | None = None


#: Callback run_develop() invokes with a DevelopProgress at the start of each
#: op that actually runs, and (for the two generative passes) once per
#: diffusion step. None (the default) means "report nothing" — the pipeline's
#: behaviour and return value are unaffected either way.
DevelopProgressCallback = Callable[[DevelopProgress], None]


def _emit_stage(
    progress_cb: DevelopProgressCallback | None,
    stage: str,
    label: str,
) -> None:
    """Emit a deterministic/model-load DevelopProgress marker, if progress_cb is set.

    Why: Every non-generative stage marker (load/crop/white_balance/dehaze/
         removing_load/lens/enhance_load/sharpen/encode) shares the same shape
         — fraction=0.0, no step count — so centralising it here keeps
         run_develop's main body a flat list of "did this op run? emit, then
         run it" instead of repeating the DevelopProgress(...) construction at
         every call site.
    What: No-op when progress_cb is None. Otherwise calls
          progress_cb(DevelopProgress(stage=stage, label=label, fraction=0.0,
          step=None, total_steps=None)).
    Test: progress_cb=None is a no-op (no exception, nothing recorded).
         progress_cb=list.append style stub records exactly one
         DevelopProgress with the given stage/label and fraction=0.0.
    """
    if progress_cb is None:
        return
    progress_cb(
        DevelopProgress(stage=stage, label=label, fraction=0.0, step=None, total_steps=None)
    )


def _emit_interim(progress_cb: DevelopProgressCallback | None, path: Path) -> None:
    """Emit the one-per-run 'interim result available' DevelopProgress marker.

    Why: Callers (JobManager.report_progress, via _develop_seam) need a
         single, stable signal shape for "a fast, deterministic-ops-only
         preview is ready to serve while the slow generative stage(s) are
         still running" — reusing the existing DevelopProgress/progress_cb
         channel (rather than inventing a second callback parameter) means no
         new wiring is needed anywhere between run_develop and the API layer.
    What: No-op when progress_cb is None (same convention as _emit_stage).
          Otherwise calls progress_cb with DevelopProgress(stage="interim",
          label="Interim preview ready", fraction=0.0, step=None,
          total_steps=None, interim_result_path=path).
    Test: progress_cb=None is a no-op. A stub progress_cb records exactly one
         DevelopProgress with stage=="interim" and
         interim_result_path==path.
    """
    if progress_cb is None:
        return
    progress_cb(
        DevelopProgress(
            stage="interim",
            label="Interim preview ready",
            fraction=0.0,
            step=None,
            total_steps=None,
            interim_result_path=path,
        )
    )


def _make_generative_progress_cb(
    progress_cb: DevelopProgressCallback | None,
    stage: str,
    label: str,
    on_first_step: Callable[[], None] | None = None,
) -> StepProgressCallback | None:
    """Wrap a DevelopProgressCallback into the generic StepProgressCallback shape.

    Why: apply_removal/apply_img2img_enhance (and, beneath them,
         MFluxImageGenerator/FillImageGenerator/KontextImageGenerator) only
         know the generic (fraction, step, total_steps) shape — they must
         never import develop-specific types (see module docstrings in
         xgen.generators.image / xgen.develop.removal). This closure is the
         one seam that translates a generative bridge's raw per-step callback
         into the develop pipeline's richer DevelopProgress, tagged with
         whichever stage/label this generative pass represents
         ("removing"/"Removing object" or "enhance"/"Enhancing"). on_first_step
         additionally lets run_develop mark the debug log's model-load ->
         diffusion boundary (see _DevelopDebugLog and run_develop's Why note
         on debug-log timing) at the FIRST diffusion-step callback, entirely
         independent of whether a user-facing progress_cb was ever provided.
    What: Returns None only when BOTH progress_cb and on_first_step are None
          (so _run_generative_step's dispatch closures pass progress_cb=None
          straight through — no wrapping overhead, and no callback registered
          at all, when nobody is listening for either purpose). Otherwise
          returns a function matching StepProgressCallback that, on its FIRST
          invocation only, calls on_first_step() (when not None) BEFORE
          forwarding to progress_cb (when not None) with
          DevelopProgress(stage=stage, label=label, fraction=frac, step=step,
          total_steps=total) — on every subsequent invocation only the
          progress_cb forward happens.
    Test: progress_cb=None and on_first_step=None returns None. A given
         progress_cb wrapped for stage="enhance" and then invoked with
         (0.5, 3, 6) results in exactly one DevelopProgress(stage="enhance",
         label="Enhancing", fraction=0.5, step=3, total_steps=6) reaching the
         original progress_cb. progress_cb=None with on_first_step=<spy>
         invoked twice calls the spy exactly once (on the first call) and
         raises nothing on the second (progress_cb branch is skipped, not
         crashed). Both set, invoked three times: on_first_step fires once
         (first call only) and progress_cb fires all three times.
    """
    if progress_cb is None and on_first_step is None:
        return None

    _fired = False

    def _gen_cb(fraction: float, step: int | None, total: int | None) -> None:
        nonlocal _fired
        if on_first_step is not None and not _fired:
            _fired = True
            on_first_step()
        if progress_cb is not None:
            progress_cb(
                DevelopProgress(
                    stage=stage, label=label, fraction=fraction, step=step, total_steps=total
                )
            )

    return _gen_cb


class DevelopSpec(BaseModel):
    """Fully-typed, validated configuration for one run_develop() invocation.

    Why: A single Pydantic model lets the (future) CLI sub-app, the Python API,
         and tests share identical validation semantics without re-implementing
         the guard logic at each call site.
    What: Holds the source path, the four deterministic-op knobs (crop,
          white balance, dehaze), the five "lens upgrade" knobs (defringe,
          clarity, tone, vibrance, acutance — each a strength in [0.0, 1.0],
          None meaning skip; validated by pydantic Field(ge=0.0, le=1.0)), the
          two generative-removal knobs (mask XOR instruction, plus an
          optional custom fill prompt), and the generative ai_enhance knobs:
          ai_enhance (bool) turns the pass on; ai_enhance_mode
          ("faithful"/"creative", default "faithful"; see AiEnhanceMode)
          selects WHICH generative bridge runs — "faithful" is mflux's
          SeedVR2-3B diffusion upscaler (apply_seedvr2_upscale), the default
          because it adds real resolution while genuinely PRESERVING fine
          detail (faces, hands, text) rather than hallucinating over it;
          "creative" is a plain t2i img2img partial re-render (see
          _AI_ENHANCE_CREATIVE_PROMPT / _AI_ENHANCE_CREATIVE_AMOUNT), an
          honest re-interpretation that WILL alter fine detail. upscale_resolution
          (default "2x") is SeedVR2's target — either a bare pixel-count
          string ("768") or a scale-factor string ("2x", "1.5x"); validated
          by a field_validator against _UPSCALE_RESOLUTION_PATTERN and only
          meaningful for "faithful". softness (default 0.0, [0.0, 1.0]) is
          mflux's INPUT PRE-DOWNSAMPLE knob, not an output-softening one:
          SeedVR2Util.preprocess_image bicubic-downsamples the input by
          1 + softness*7 and back up again before diffusion, so 0.18 threw
          away 2.26x of linear resolution before the model ever saw the
          photo (#119 — measured: 43% of source sky grain retained, fine-
          detail correlation 0.73). Raise it only for a genuinely soft or
          noisy source that SeedVR2 over-sharpens; mflux's own default is
          likewise 0.0. Also only meaningful for "faithful". text_guard (default True) and
          text_guard_strength (default 1.0, [0.0, 1.0]) control SeedVR2's
          text/detail-preservation guard (xgen.develop.upscale.
          blend_preserve_detail) — SeedVR2 has no concept of glyphs and can
          mangle small text/fine lines even while faithfully reconstructing
          everything else, so the guard composites a faithful Lanczos+unsharp
          upscale back into just those divergent regions; ON by default,
          text_guard_strength=0.0 is an explicit no-op (pure SeedVR2); both
          are only meaningful for "faithful". ai_enhance_blend (default 0.5,
          [0.0, 1.0]) pulls the whole result back toward a plain unsharpened
          upscale of the same input (xgen.develop.upscale.blend_source_detail)
          — the dial for SeedVR2's own measured grain-stripping and edge
          over-sharpening, which the guard's sharpened reference layer cannot
          undo; 0.0 reproduces raw SeedVR2. ai_enhance_amount overrides mflux's
          image_strength (the fraction of the ORIGINAL to PRESERVE — higher
          is CLOSER to the source; see _AI_ENHANCE_CREATIVE_AMOUNT's
          docstring for the verified semantics) for "creative" (ignored for
          "faithful"); ai_enhance_instruction overrides the img2img prompt
          "creative" would otherwise use (ignored for "faithful" — SeedVR2
          takes no prompt). aperture (default 0.0, [0, 1], bounded by
          _validate_aperture) turns on synthetic depth-of-field: > 0.0 runs
          Apple Depth Pro (xgen.develop.refocus) to estimate per-pixel depth
          and xgen.develop.ops.apply_depth_of_field to blur everything
          progressively farther from an auto-detected nearest-subject focus
          plane (see run_develop's Why note for the op-order rationale).
          quality (Literal["fast","balanced","best"], default None) selects
          the Fast/Balanced/Best develop-speed preset applied to every
          generative stage (see QUALITY_PRESETS and run_develop's quality
          resolution) — None falls back to the persisted
          Settings.default_quality. The output format, and optional
          overrides for JPEG quality / output directory (default to the
          corresponding AppConfig values when None) round out the spec.
          Validated invariants (raised as ValueError via a model_validator):
            - crop and crop_aspect are mutually exclusive (both set -> error).
            - remove_mask and remove_instruction are mutually exclusive.
            - output_format="tiff16" is incompatible with removal or
              ai_enhance (every generative bridge, including SeedVR2, is
              8-bit; downgrading silently would surprise the caller).
            - upscale_resolution must match _UPSCALE_RESOLUTION_PATTERN
              (raised via a field_validator, independent of ai_enhance/mode).
          ai_enhance may be combined freely with remove_mask/remove_instruction:
          run_develop runs removal first (its existing pipeline position) and
          ai_enhance later, as two independent, sequential generative passes.
    Test: A spec with only source set is valid (no-op pipeline). Setting both
         crop and crop_aspect raises ValueError. Setting both remove_mask and
         remove_instruction raises ValueError. output_format="tiff16" with
         remove_mask set raises ValueError. output_format="tiff16" with
         ai_enhance=True raises ValueError. ai_enhance=True combined with
         remove_instruction is accepted (no error). ai_enhance_amount outside
         [0.1, 0.97] raises ValueError. ai_enhance_mode defaults to
         "faithful". upscale_resolution="bogus" raises ValueError;
         "2x"/"768" are both accepted. softness outside [0.0, 1.0] raises
         ValueError. aperture defaults to 0.0; aperture outside [0.0, 1.0]
         raises ValueError.
    """

    source: Path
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
    remove_mask: Path | None = None
    remove_instruction: str | None = None
    remove_prompt: str | None = None
    ai_enhance: bool = False
    # Only meaningful when ai_enhance is True. Selects WHICH generative
    # bridge runs (see AiEnhanceMode). Defaults to "faithful" — SeedVR2 adds
    # real resolution while genuinely preserving fine detail, unlike the
    # img2img "creative" path (which hallucinates over it).
    ai_enhance_mode: AiEnhanceMode = "faithful"
    # SeedVR2's target resolution — a bare pixel-count string ("768") or a
    # scale-factor string ("2x", "1.5x"). Only meaningful for "faithful".
    # See _parse_resolution in xgen.develop.upscale for how this is parsed
    # into mflux's int | ScaleFactor union.
    upscale_resolution: str = _AI_ENHANCE_DEFAULT_UPSCALE_RESOLUTION
    # #119: mflux's INPUT PRE-DOWNSAMPLE factor, mapped 0.0..1.0 -> 1x..8x —
    # SeedVR2Util.preprocess_image bicubic-downsamples the input by that factor
    # and back up again BEFORE diffusion. The old 0.18 default therefore meant
    # a 2.26x pre-downsample: the model never saw more than 44% of the source's
    # linear resolution, which is what smoothed sky grain and smeared fine
    # detail. 0.0 (mflux's own default) feeds the model the source as-is; raise
    # it only for a soft/noisy source that SeedVR2 over-sharpens. Only
    # meaningful for "faithful".
    softness: float = Field(default=0.0, ge=0.0, le=1.0)
    # Text/detail-preservation guard (see xgen.develop.upscale.
    # blend_preserve_detail): composites a faithful Lanczos+unsharp upscale
    # back into regions where SeedVR2 structurally diverged at a real edge
    # (text, fine lines) — SeedVR2 has no concept of glyphs and can mangle
    # small text even while faithfully reconstructing everything else. ON by
    # default. Only meaningful for "faithful" — ignored (never dispatched)
    # for "creative", which has no SeedVR2 pass to guard.
    text_guard: bool = True
    # Scales the guard's blend mask (0.0 = no-op/pure SeedVR2 .. 1.0 = full
    # strength). Only meaningful when text_guard is True and mode is
    # "faithful".
    text_guard_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    # #119: how far to pull the SeedVR2 result back toward a plain (unsharpened)
    # Lanczos upscale of the same input — 0.0 = raw SeedVR2, 1.0 = no AI detail
    # at all. Measured on a real SeedVR2 run over a 3000x2000 photo, raw SeedVR2
    # keeps 12.6% of the source's flat-sky grain and leaves a silhouette rim
    # 5.6x the source's own; see _AI_ENHANCE_DEFAULT_BLEND for the sweep behind
    # the default. Only meaningful for "faithful".
    # See xgen.develop.upscale.blend_source_detail.
    ai_enhance_blend: float = Field(default=_AI_ENHANCE_DEFAULT_BLEND, ge=0.0, le=1.0)
    # This IS mflux's image_strength for ai_enhance_mode="creative":
    # the fraction of the ORIGINAL image to PRESERVE (0.0=full re-render from
    # noise .. 1.0=untouched — HIGHER is CLOSER to the source; verified
    # against mflux's own config.py, see _AI_ENHANCE_CREATIVE_AMOUNT's
    # docstring). None = fall back to _AI_ENHANCE_CREATIVE_AMOUNT (0.88).
    # Ignored for "faithful". le=0.97 (not 1.0) keeps a sliver of denoise so
    # ai_enhance never becomes a silent no-op; ge=0.1 permits a deliberate
    # power-user "creative re-render" at the caller's own risk.
    ai_enhance_amount: float | None = Field(default=None, ge=0.1, le=0.97)
    # None = fall back to _AI_ENHANCE_CREATIVE_PROMPT. When set, always wins
    # over that default. Ignored for "faithful" — SeedVR2 takes no prompt.
    ai_enhance_instruction: str | None = None
    # Synthetic depth-of-field (aperture) blur: 0.0 (off, default) .. 1.0
    # (maximum). > 0.0 runs xgen.develop.refocus.compute_depth_map (Apple
    # Depth Pro, vendored in mflux) on the current working image and applies
    # xgen.develop.ops.apply_depth_of_field, auto-focused on the nearest
    # subject (see _APERTURE_FOCUS_PERCENTILE) — see run_develop's Why note
    # for why this runs LATE (after the detail/enhance/tone stack, just
    # before encode). Bounded to [0, 1] by _validate_aperture below.
    aperture: float = 0.0
    # Fast/Balanced/Best develop-speed control for the generative stages
    # (removal + ai_enhance) — see QUALITY_PRESETS. None (the default) means
    # "use the persisted settings default" (Settings.default_quality, itself
    # "balanced" out of the box — see run_develop's quality resolution); an
    # explicit value here always wins over that default.
    quality: QualityLevel | None = None
    output_format: DevelopFormat = "png"
    # None = fall back to config.develop_jpeg_quality / config.get_output_dir("develop").
    jpeg_quality: int | None = None
    output_dir: Path | None = None

    @field_validator("aperture")
    @classmethod
    def _validate_aperture(cls, v: float) -> float:
        """Reject an aperture value outside [0.0, 1.0].

        Why: apply_depth_of_field's CoC math assumes aperture in [0, 1]
             (see its docstring — aperture=1 combined with the maximum
             possible depth difference maps exactly to max_blur_px); an
             out-of-range value here would either silently no-op negative
             inputs in a confusing way or blow past the intended blur cap.
             Catching it at DevelopSpec construction time (like
             _validate_upscale_resolution) gives a clear, immediate error
             instead of a confusing result deep inside run_develop().
        What: Raises ValueError when v < 0.0 or v > 1.0; otherwise returns
              v unchanged.
        Test: aperture=0.0/0.5/1.0 all pass through unchanged. aperture=-0.1
              and aperture=1.1 both raise ValueError.
        """
        if v < 0.0 or v > 1.0:
            raise ValueError(f"DevelopSpec: aperture must be in [0.0, 1.0] — got {v!r}.")
        return v

    @field_validator("upscale_resolution")
    @classmethod
    def _validate_upscale_resolution(cls, v: str) -> str:
        """Reject an upscale_resolution that isn't a pixel count or scale factor.

        Why: apply_seedvr2_upscale._parse_resolution accepts exactly two
             shapes (a bare int or an "Nx" scale factor) — catching a
             malformed string here, at DevelopSpec construction time, gives a
             clear 422/ValueError instead of a confusing failure deep inside
             the SeedVR2 dispatch.
        What: Strips v and matches it against _UPSCALE_RESOLUTION_PATTERN;
              raises ValueError with a helpful message on no match.
        Test: "2x", "1.5x", "768" all pass through unchanged (stripped).
             "bogus", "", "2X " (internal space) raise ValueError. Note "2X"
             (trailing, no internal space) IS accepted — the pattern is
             case-insensitive.
        """
        stripped = v.strip()
        if not _UPSCALE_RESOLUTION_PATTERN.match(stripped):
            raise ValueError(
                f"DevelopSpec: upscale_resolution must be a bare pixel integer "
                f"(e.g. '768') or a scale-factor string (e.g. '2x', '1.5x') — got {v!r}."
            )
        return stripped

    @model_validator(mode="after")
    def _validate_spec(self) -> DevelopSpec:
        """Enforce the mutual-exclusion and format/removal/ai_enhance invariants.

        Why: Catching invalid combinations here (before any decode or dispatch
             work happens) gives a clear, immediate error instead of a
             confusing failure partway through run_develop().
        What: Raises ValueError when crop and crop_aspect are both set, when
              remove_mask and remove_instruction are both set, or when
              output_format is "tiff16" while removal and/or ai_enhance is
              requested (regardless of ai_enhance_mode — both bridges are
              8-bit). ai_enhance is intentionally NOT made mutually
              exclusive with remove_mask/remove_instruction — see the class
              docstring for the chosen sequential-passes behaviour.
        Test: See DevelopSpec class docstring.
        """
        if self.crop is not None and self.crop_aspect is not None:
            raise ValueError(
                "DevelopSpec: crop and crop_aspect are mutually exclusive; set at most one."
            )
        if self.remove_mask is not None and self.remove_instruction is not None:
            raise ValueError(
                "DevelopSpec: remove_mask and remove_instruction are mutually exclusive; "
                "set at most one."
            )
        _removal_requested = self.remove_mask is not None or self.remove_instruction is not None
        _generative_requested = _removal_requested or self.ai_enhance
        if self.output_format == "tiff16" and _generative_requested:
            raise ValueError(
                "DevelopSpec: output_format='tiff16' is incompatible with generative "
                "removal or ai_enhance (the Fill/Kontext, SeedVR2, and t2i img2img "
                "bridges are all 8-bit). Use 'png' or 'jpeg' when remove_mask, "
                "remove_instruction, or ai_enhance is set."
            )
        return self


class DevelopResult(BaseModel):
    """Outcome of a successful run_develop() invocation.

    Why: Typed result lets callers (CLI, tests) inspect what happened without
         re-parsing the JSON sidecar.
    What: Carries the final output path, the original source path, the ordered
          list of op names actually applied, the output container format, the
          generative-removal sub-result (None when no removal was requested),
          and the generative ai_enhance sub-result (None when ai_enhance was
          not requested) — the two are independent generative passes (removal
          is always dev-kontext/dev-fill; ai_enhance is SeedVR2 for
          "faithful" or a plain t2i img2img pass for "creative") and are
          tracked separately since both may run in the same pipeline.
          generative_used mirrors spec_requests_generative_work(spec) — True
          iff this run requested removal, ai_enhance, or aperture > 0.0 —
          and is the signal xgen.api.jobs' worker loop threads back into
          WarmModelManager.note_activity() so a purely deterministic develop
          job never touches the render lock (see note_activity's docstring).
    Test: Assert path exists; assert ops_applied is a list of strings in
         pipeline order; assert removal is None when neither remove_mask nor
         remove_instruction was set; assert ai_enhance is None when
         spec.ai_enhance was False; assert generative_used is False for a
         deterministic-only spec and True when ai_enhance or removal was
         requested.
    """

    path: Path
    source: Path
    ops_applied: list[str]
    output_format: DevelopFormat
    removal: ImageResult | None = None
    ai_enhance: ImageResult | None = None
    generative_used: bool = False


def spec_requests_generative_work(spec: DevelopSpec) -> bool:
    """Whether `spec` requests any generative stage (removal, ai_enhance, aperture).

    Why: Shared by run_develop (to decide whether to acquire render_lock at
         all and whether to emit an interim preview — see run_develop's Why
         notes) and by xgen.api.jobs' worker loop (to decide, BEFORE calling
         the develop seam, whether a develop job should be treated as
         generative for WarmModelManager.note_activity() gating — see
         xgen.warm_manager.WarmModelManager.note_activity's docstring). A
         purely deterministic spec (crop/white_balance/dehaze/sharpen only)
         never loads a generative model, so gating on this exact same
         boolean — computed once, from the spec alone, independent of
         whether the run later succeeds or fails — keeps the "did this job
         touch a generative model?" signal consistent everywhere it's used.
    What: Returns True iff spec.remove_mask is set, spec.remove_instruction
          is set, spec.ai_enhance is True, or spec.aperture > 0.0 — the same
          four fields that gate the generative stages inside run_develop's
          body. Pure function of the spec; never touches the filesystem or a
          model.
    Test: A spec with only crop/wb_auto/dehaze set (no remove_mask/
         remove_instruction/ai_enhance, aperture=0.0) returns False. A spec
         with ai_enhance=True (all else default) returns True. A spec with
         aperture=0.3 returns True.
    """
    return (
        spec.remove_mask is not None
        or spec.remove_instruction is not None
        or spec.ai_enhance
        or spec.aperture > 0.0
    )


def _load_source(source: Path) -> RGBArray:
    """Decode (RAW) or open (standard raster) source into an RGBArray.

    Why: The deterministic ops (crop/white_balance/dehaze/sharpen_detail) and the
         removal re-ingestion step both need the same float32 [0, 1] (H, W, 3)
         representation regardless of whether the input is a camera RAW file or
         an ordinary PNG/JPEG (e.g. the removal-generator's PNG output).
    What: RAW paths (is_raw_path) are decoded via decode_raw(..., output_bps=16)
          to retain full sensor precision through the float32 pipeline; the
          result is scaled from uint16 to [0, 1]. Non-RAW paths are opened via
          Pillow, converted to "RGB", and scaled from uint8 to [0, 1].
    Test: A RAW path routes through decode_raw with output_bps=16 (mocked in
          tests). A PNG path routes through PIL.Image.open and returns values
          in [0, 1] matching the source pixels / 255.
    """
    if is_raw_path(source):
        raw16 = decode_raw(source, output_bps=16)
        arr = raw16.astype(np.float32) / 65535.0
    else:
        with Image.open(source) as img:
            # Honor EXIF Orientation so a portrait shot stored as a landscape
            # raster + Orientation tag is baked upright once, at ingest, for all
            # downstream stages. No-op on images without an EXIF tag.
            # #115: exif_transpose returns a plain Image, never the ImageFile
            # Image.open yields — give it its own name rather than rebinding img.
            oriented = ImageOps.exif_transpose(img)
            arr = np.asarray(oriented.convert("RGB"), dtype=np.float32) / 255.0
    return typing.cast("RGBArray", arr)


def _save_png(arr: RGBArray, path: Path) -> None:
    """Save an RGBArray as an 8-bit PNG.

    Why: Shared by the pre-removal scratch raster (removal needs a real file
         on disk) and the final "png" output-format encoder.
    What: Scales [0, 1] float32 to [0, 255] uint8 (clipped) and saves via PIL.
    Test: Round-trip through PIL.Image.open; assert pixel values match
          round(arr * 255) within 1 (uint8 rounding).
    """
    uint8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(uint8, mode="RGB").save(path)


def _resize_rgb_array(arr: RGBArray, width: int, height: int) -> RGBArray:
    """Resize an RGBArray to exactly (width, height) via Lanczos resampling.

    Why: apply_removal dispatches at a resolution rounded to a multiple of 16
         (see removal._resolve_removal_dimensions), which can differ from the
         pre-removal buffer's exact size (e.g. a --crop of 1001x777). Without
         restoring the exact size, run_develop's final output would silently
         differ from what the caller asked for. The removal generator's
         output is already an 8-bit raster, so round-tripping through uint8
         here loses no additional precision.
    What: Converts arr to 8-bit, resizes via PIL.Image.resize(..., LANCZOS),
          and converts back to float32 [0, 1].
    Test: A (100, 100, 3) array resized to (64, 96) has shape (96, 64, 3)
          (PIL/array axis order: (width, height) in, (height, width, 3) out).
    """
    uint8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    resized = Image.fromarray(uint8, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    return typing.cast("RGBArray", np.asarray(resized, dtype=np.float32) / 255.0)


def _cleanup_scratch_file(path: Path) -> None:
    """Best-effort delete of a develop-pipeline scratch intermediate.

    Why: Scratch files (the pre-removal raster, the removal generator's PNG
         output) must not accumulate forever in
         config.get_develop_scratch_dir(), but a cleanup failure (permissions,
         already removed by another process) must never crash an otherwise-
         successful develop run — it is a best-effort tidy-up, not a
         correctness requirement.
    What: Unlinks path, treating a missing file as a silent no-op. Any other
          OSError is logged at warning level and swallowed (never raised).
    Test: Deleting an existing file removes it. Deleting a missing file is a
          no-op. An OSError raised by unlink() is caught and logged, not
          propagated.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to remove develop scratch file %s: %s", path, exc)


def _run_generative_step(
    arr: RGBArray,
    *,
    config: AppConfig,
    source_stem: str,
    scratch_stem_tag: str,
    now_tag: str,
    dispatch: Callable[[Path], ImageResult],
    resize_back: bool = True,
) -> tuple[RGBArray, ImageResult]:
    """Run one generative pass on arr via `dispatch` and re-ingest the result.

    Why: The generative-removal step and both ai_enhance modes need the
         exact same scratch-file dance — encode the current working array to
         an 8-bit PNG scratch raster (every generative bridge requires a real
         file on disk), dispatch, re-decode the result back into an
         RGBArray, resize it back to the pre-step exact size when the
         bridge's multiple-of-16 dimension rounding changed it (see
         removal._resolve_dispatch_dimensions), and delete both scratch
         intermediates on success or failure. Factoring this out keeps
         run_develop's removal and ai_enhance blocks identical in behaviour
         without duplicating the dance three times — `dispatch` is a thin
         closure over whichever bridge function (apply_removal,
         apply_img2img_enhance, or apply_seedvr2_upscale) and its
         bridge-specific arguments the caller needs, so this helper stays
         bridge-agnostic. resize_back=False exists SOLELY for
         apply_seedvr2_upscale (ai_enhance_mode="faithful"): unlike every
         other bridge, SeedVR2 changing the resolution IS the point of the
         call — resizing its output back to the pre-step size would silently
         discard the upscale it was dispatched to perform.
    What: Saves arr to a fresh PNG under config.get_develop_scratch_dir()
          (stem built from source_stem/scratch_stem_tag/now_tag, mirroring
          _build_output_stem's convention), calls dispatch(pre_path) to run
          the actual generative bridge, re-decodes the resulting
          ImageResult.path, and — only when resize_back is True (the
          default) — resizes it back to arr's original (height, width) if
          the bridge's dimension rounding changed it. Returns
          (new_arr, image_result); when resize_back is False, new_arr keeps
          whatever dimensions the bridge actually produced. Both scratch
          files (the pre-step PNG and the bridge's own output) are deleted
          before returning, via _cleanup_scratch_file — a best-effort
          cleanup that never masks a real dispatch failure.
    Test: See tests/test_develop_pipeline.py — a monkeypatched apply_removal/
          apply_img2img_enhance (via the removal-in-pipeline and
          ai-enhance-in-pipeline test classes) confirms the pre-step scratch
          PNG carries the current working array's pixels, the returned array
          reflects the stub's output, and both scratch files are gone
          afterward. A resize_back=False case (ai_enhance_mode="faithful")
          confirms the returned array keeps the stub's (larger) dimensions
          instead of being resized back to the pre-step size.
    """
    pre_height, pre_width = arr.shape[:2]
    scratch_dir = config.get_develop_scratch_dir()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    pre_stem = _build_output_stem(source_stem, scratch_stem_tag, 0, lambda: now_tag)
    pre_path = scratch_dir / f"{pre_stem}.png"
    _save_png(arr, pre_path)

    try:
        result = dispatch(pre_path)
    finally:
        # Delete the pre-step scratch raster on BOTH success and failure — it
        # has either been fully re-ingested below or will never be needed
        # again after dispatch raises.
        _cleanup_scratch_file(pre_path)

    new_arr = _load_source(result.path)
    # The bridge's own output is likewise just an intermediate for this
    # pipeline (not the user's final requested output) — delete it now that
    # its pixels have been re-ingested into new_arr.
    _cleanup_scratch_file(result.path)

    if resize_back and new_arr.shape[:2] != (pre_height, pre_width):
        # The generative bridge dispatches at a resolution rounded to a
        # multiple of 16, which can differ from this buffer's exact size.
        # Resize back so the pipeline continues at the exact size the caller
        # asked for.
        new_arr = _resize_rgb_array(new_arr, pre_width, pre_height)

    return new_arr, result


def _write_tiff16_rgb(arr_uint16: npt.NDArray[np.uint16], path: Path) -> None:
    """Write an uncompressed 16-bit-per-channel RGB TIFF (little-endian).

    Why: Pillow's Image core has no native 16-bit-per-channel colour mode (its
         "RGB" mode is always 8-bit internally; "I;16" is single-channel only),
         so preserving full bit depth for the "tiff16" develop output requires
         writing the container directly rather than going through PIL.Image.save.
    What: Emits a minimal baseline, uncompressed TIFF: an 8-byte header
          (byte-order "II", magic 42, IFD offset), the raw interleaved RGB16
          pixel data immediately after the header, a small trailer holding the
          BitsPerSample=[16,16,16] and SampleFormat=[1,1,1] arrays (each needs
          6 bytes — too large for an IFD entry's inline 4-byte value slot), and
          a single IFD with the standard baseline tags (ImageWidth, ImageLength,
          BitsPerSample, Compression=1 [none], PhotometricInterpretation=2
          [RGB], StripOffsets, SamplesPerPixel=3, RowsPerStrip=height,
          StripByteCounts, PlanarConfiguration=1 [chunky], SampleFormat=1
          [unsigned int]). Readable by Pillow (which downconverts to 8-bit
          "RGB" on open) and any baseline-TIFF-compliant reader/editor.
    Test: Write a small synthetic array; re-open with PIL and assert the
          high byte of each channel matches (Pillow reads 16-bit RGB TIFF by
          truncating to 8-bit). A dedicated struct-based reader in the test
          suite parses the file directly and asserts exact 16-bit values.
    """
    height, width, channels = arr_uint16.shape
    if channels != 3:
        raise ValueError(f"Expected an (H, W, 3) array, got shape {arr_uint16.shape}")

    pixel_data = np.ascontiguousarray(arr_uint16, dtype="<u2").tobytes()
    pixel_offset = 8  # immediately after the 8-byte header

    bits_per_sample = struct.pack("<3H", 16, 16, 16)
    sample_format = struct.pack("<3H", 1, 1, 1)
    bits_per_sample_offset = pixel_offset + len(pixel_data)
    sample_format_offset = bits_per_sample_offset + len(bits_per_sample)
    ifd_offset = sample_format_offset + len(sample_format)

    short_t, long_t = 3, 4

    def _entry(tag: int, typ: int, count: int, value: bytes) -> bytes:
        return struct.pack("<HHI", tag, typ, count) + value

    def _short(value: int) -> bytes:
        return struct.pack("<HH", value, 0)

    def _long(value: int) -> bytes:
        return struct.pack("<I", value)

    def _offset(value: int) -> bytes:
        return struct.pack("<I", value)

    # Entries MUST be sorted by ascending tag number per the TIFF 6.0 spec.
    entries = [
        _entry(256, long_t, 1, _long(width)),  # ImageWidth
        _entry(257, long_t, 1, _long(height)),  # ImageLength
        _entry(258, short_t, 3, _offset(bits_per_sample_offset)),  # BitsPerSample
        _entry(259, short_t, 1, _short(1)),  # Compression = none
        _entry(262, short_t, 1, _short(2)),  # PhotometricInterpretation = RGB
        _entry(273, long_t, 1, _long(pixel_offset)),  # StripOffsets
        _entry(277, short_t, 1, _short(3)),  # SamplesPerPixel
        _entry(278, long_t, 1, _long(height)),  # RowsPerStrip (single strip)
        _entry(279, long_t, 1, _long(len(pixel_data))),  # StripByteCounts
        _entry(284, short_t, 1, _short(1)),  # PlanarConfiguration = chunky
        _entry(339, short_t, 3, _offset(sample_format_offset)),  # SampleFormat
    ]
    ifd = struct.pack("<H", len(entries)) + b"".join(entries) + struct.pack("<I", 0)
    header = b"II" + struct.pack("<H", 42) + struct.pack("<I", ifd_offset)

    with path.open("wb") as f:
        f.write(header)
        f.write(pixel_data)
        f.write(bits_per_sample)
        f.write(sample_format)
        f.write(ifd)


def _encode(
    arr: RGBArray,
    output_dir: Path,
    stem: str,
    fmt: DevelopFormat,
    jpeg_quality: int,
) -> Path:
    """Encode arr to the requested container format under output_dir/stem.

    Why: Single dispatch point for the three supported output formats keeps
         run_develop's main flow free of format-specific branching.
    What: "png" -> 8-bit PNG via _save_png. "jpeg" -> 8-bit JPEG at
          jpeg_quality. "tiff16" -> 16-bit-per-channel TIFF via
          _write_tiff16_rgb (arr scaled from [0, 1] float32 to uint16).
          Returns the written file's path.
    Test: Each format produces a file with the expected extension and a
          re-openable image (tiff16 verified via the struct-based reader).
    """
    if fmt == "png":
        out_path = output_dir / f"{stem}.png"
        _save_png(arr, out_path)
    elif fmt == "jpeg":
        out_path = output_dir / f"{stem}.jpg"
        uint8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(uint8, mode="RGB").save(out_path, quality=jpeg_quality)
    else:
        out_path = output_dir / f"{stem}.tiff"
        uint16 = np.clip(arr * 65535.0, 0.0, 65535.0).astype(np.uint16)
        _write_tiff16_rgb(uint16, out_path)
    return out_path


def _encode_interim_result(
    arr: RGBArray,
    config: AppConfig,
    spec: DevelopSpec,
    source_stem: str,
    now_tag: str,
) -> Path:
    """Encode the current (deterministic-ops-only) working array to a scratch interim file.

    Why: run_develop's interim-result signal (see _emit_interim) needs a REAL
         file on disk the API can stream back via
         GET /v1/jobs/{id}/result?interim=1 while the slow generative
         stage(s) are still running. Reusing _encode — the exact same
         encoder the FINAL result uses — keeps the interim byte-for-byte
         consistent with what the final result would look like at this point
         in the pipeline, in the caller's requested output_format. Written
         under config.get_develop_scratch_dir() (NOT output_dir) since,
         unlike the final result, this file is a disposable intermediate —
         JobManager deletes it (via job.cleanup_paths) once the job reaches a
         terminal state, exactly like any other develop scratch file.
    What: Builds a fresh stem via _build_output_stem (tag "develop-interim")
          and calls _encode with spec.output_format and the resolved
          jpeg_quality (spec.jpeg_quality, or config.develop_jpeg_quality
          when unset — the same fallback the final encode uses). Returns the
          written path.
    Test: See tests/test_develop_pipeline.py — the returned path exists
         under config.get_develop_scratch_dir(), and decoding it reproduces
         arr's pixels (within format-appropriate tolerance) at the point it
         was called (i.e. before any generative stage ran).
    """
    scratch_dir = config.get_develop_scratch_dir()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    jpeg_quality = (
        spec.jpeg_quality if spec.jpeg_quality is not None else config.develop_jpeg_quality
    )
    stem = _build_output_stem(source_stem, "develop-interim", 0, lambda: now_tag)
    return _encode(arr, scratch_dir, stem, spec.output_format, jpeg_quality)


def _write_sidecar(
    out_path: Path,
    spec: DevelopSpec,
    ops_applied: list[str],
    removal_result: ImageResult | None,
    ai_enhance_result: ImageResult | None,
) -> dict[str, object]:
    """Build the JSON sidecar dict for a completed develop run and write it to disk.

    Why: run_develop's final result needs a machine-readable sidecar
         (source/ops/params/generative-sub-results) alongside the encoded
         image, matching the resolved DevelopSpec/DevelopResult contract
         exactly — the sidecar-write dance itself (dict shape + JSON
         serialisation + file write) is pure plumbing, independent of the
         pixel-level pipeline work above it, so it lives here as its own
         helper rather than inline at the end of run_develop's body.
    What: Assembles a dict with keys source (str), ops_applied (as given),
          output_format (spec.output_format), params (spec.model_dump(mode=
          "json")), removal and ai_enhance (each the corresponding
          ImageResult.model_dump(mode="json"), or None when that stage did
          not run), writes it via json.dumps(..., indent=2) to
          out_path.with_suffix(".json"), and returns the same dict so a
          caller (or test) can assert its exact contents without re-reading
          the file.
    Test: See tests/test_develop_pipeline.py::test_output_file_and_sidecar_written
         (reads the written file back and asserts its keys/values) and
         tests/test_develop_pipeline.py for a direct assertion on this
         helper's returned dict.
    """
    sidecar: dict[str, object] = {
        "source": str(spec.source),
        "ops_applied": ops_applied,
        "output_format": spec.output_format,
        "params": spec.model_dump(mode="json"),
        "removal": removal_result.model_dump(mode="json") if removal_result is not None else None,
        "ai_enhance": (
            ai_enhance_result.model_dump(mode="json") if ai_enhance_result is not None else None
        ),
    }
    out_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
    return sidecar


#: Bytes per GB — used to format debug-log memory figures in GB.
_DEBUG_LOG_GB: int = 1024**3


class _DevelopDebugLog:
    """Optional per-run debug log writer, gated by the settings_store debug_logs flag.

    Why: Diagnosing a slow develop run (which stage is slow? is the model
         load the bottleneck? did this run queue behind another render?)
         needs real per-stage timing and memory data — but that
         instrumentation must cost NOTHING when the user has not opted in
         (debug_logs is False by default). Every public method below starts
         with a single boolean check, so the common (disabled) case pays no
         time.monotonic() calls, no file I/O, and no MLX memory queries.
    What: enabled=False (the default) makes every method an immediate no-op
          and finish() returns None (nothing is ever written). enabled=True
          records: the resolved DevelopSpec (spec(), as JSON), one
          (stage, label, timestamp) mark per pipeline-stage transition
          (mark() — stage duration is derived at finish() time as the gap to
          the NEXT mark, or to finish()'s own call time for the last mark;
          this is the only granularity available without invasively
          instrumenting every generative bridge's internals, and it
          naturally covers "the model-load duration for a generative stage"
          as the gap from its "*_load" mark to the next mark), a memory
          sample (MLX active/peak/cache bytes, via xgen._mlx_shim — 0 when
          MLX is unavailable) tagged with a free-text label (memory() —
          bracketing each generative dispatch with a "before_x"/"after_x"
          pair), and a free-form event line (note() — used for the
          render-lock-wait signal, wired via render_lock's on_wait). finish()
          writes everything to one log file under xgen.paths._xflux_logs_dir()
          named "develop-<local-YYYYmmddTHHMMSS>-<run_id>.log" and returns
          its Path.
    Test: See tests/test_develop_pipeline.py::TestDevelopDebugLog — enabled
         writes a file containing the spec JSON, a duration line per mark(),
         every memory()/note() line, and a trailing total_time line;
         disabled (the default) writes no file at all, and finish() returns
         None.
    """

    def __init__(self, enabled: bool, run_id: str) -> None:
        """Store whether logging is active and reset all per-run buffers.

        Why: run_id (a short, filesystem-safe token — run_develop passes a
             short uuid4 hex, since it has no job_id of its own to reuse) is
             captured once here so finish() never needs a second argument.
        What: Sets self.enabled; when True, records the run's start time via
              time.monotonic(). Buffers (_marks, _events, _spec_line) start
              empty regardless of enabled (harmless to allocate).
        Test: _DevelopDebugLog(False, "x").enabled is False and every method
             call is a no-op. _DevelopDebugLog(True, "x").enabled is True.
        """
        self.enabled = enabled
        self._run_id = run_id
        self._marks: list[tuple[str, str, float]] = []
        self._events: list[str] = []
        self._spec_line: str = ""
        self._start = time.monotonic() if enabled else 0.0

    def spec(self, spec: DevelopSpec) -> None:
        """Record the resolved DevelopSpec as a single JSON line (no-op when disabled).

        Test: enabled=True: finish()'s file contains the spec's JSON dump.
             enabled=False: spec() does not raise and records nothing.
        """
        if not self.enabled:
            return
        self._spec_line = json.dumps(spec.model_dump(mode="json"), sort_keys=True, default=str)

    def mark(self, stage: str, label: str) -> None:
        """Record a (stage, label, now) timestamp mark (no-op when disabled).

        Test: enabled=True: two marks() a known interval apart produce a
             finish()-file duration line approximating that interval.
             enabled=False: mark() does not raise and records nothing.
        """
        if not self.enabled:
            return
        self._marks.append((stage, label, time.monotonic()))

    def memory(self, tag: str) -> None:
        """Record an MLX active/peak/cache memory sample (no-op when disabled).

        Why: Bracketing each generative dispatch with a "before_x"/"after_x"
             memory() call is the cheapest way to see how much a given
             generative stage actually allocated, without instrumenting mflux
             itself.
        What: Reads xgen._mlx_shim.get_active_memory/get_peak_memory/
              get_cache_memory (each 0 when MLX is unavailable — the shim's
              own no-op fallback) and appends one formatted GB line tagged
              with `tag`.
        Test: enabled=True with a mocked shim returning fixed byte counts:
             finish()'s file contains a line with `tag` and the matching GB
             values. enabled=False: memory() does not raise and never calls
             the shim.
        """
        if not self.enabled:
            return
        active = _mlx_shim.get_active_memory() or 0
        peak = _mlx_shim.get_peak_memory() or 0
        cache = _mlx_shim.get_cache_memory() or 0
        self._events.append(
            f"memory[{tag}] active={active / _DEBUG_LOG_GB:.3f}GB "
            f"peak={peak / _DEBUG_LOG_GB:.3f}GB cache={cache / _DEBUG_LOG_GB:.3f}GB"
        )

    def note(self, text: str) -> None:
        """Record a free-form event line (no-op when disabled).

        Why: Shared by the render-lock-wait signal (wired via render_lock's
             on_wait callback), the interim-result-written signal, and
             apply_seedvr2_upscale's ai_enhance resolution-cap event (wired
             via its on_cap_event callback, passed as dbg.note directly) —
             any one-off event that doesn't fit mark()/memory()'s fixed
             shapes.
        Test: enabled=True: finish()'s file contains `text` verbatim.
             enabled=False: note() does not raise and records nothing.
        """
        if not self.enabled:
            return
        self._events.append(text)

    def finish(self) -> Path | None:
        """Write the accumulated log to disk and return its path (None when disabled).

        Why: A single write at the very end of run_develop (rather than
             appending per-event) keeps the common (disabled) path's cost at
             exactly one boolean check, and avoids leaving a partially
             written log file behind on the happy path.
        What: No-op returning None when disabled. Otherwise: computes each
              mark's duration as the gap to the NEXT mark (or to this
              finish() call, for the last mark), assembles run_id / spec /
              per-stage durations / recorded events / a total_time summary
              into one text file under xgen.paths._xflux_logs_dir()
              (created if absent) named
              "develop-<local-YYYYmmddTHHMMSS>-<run_id>.log", and returns its
              Path.
        Test: enabled=True: the returned path exists under an isolated
             XGEN_LOGS_DIR and its text contains "run_id=<run_id>",
             "spec=", every mark's stage name with a "duration=...s" suffix,
             every recorded event, and "total_time=...s". enabled=False:
             returns None and creates no file.
        """
        if not self.enabled:
            return None
        total = time.monotonic() - self._start
        stage_lines = [
            f"stage={stage} label={label!r} duration="
            f"{(self._marks[i + 1][2] if i + 1 < len(self._marks) else time.monotonic()) - ts:.3f}s"
            for i, (stage, label, ts) in enumerate(self._marks)
        ]
        lines = [
            f"run_id={self._run_id}",
            f"spec={self._spec_line}",
            "--- stages ---",
            *stage_lines,
            "--- events ---",
            *self._events,
            f"total_time={total:.3f}s",
        ]
        logs_dir = _xflux_logs_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)
        now_tag = datetime.now().strftime("%Y%m%dT%H%M%S")
        log_path = logs_dir / f"develop-{now_tag}-{self._run_id}.log"
        log_path.write_text("\n".join(lines) + "\n")
        return log_path


def _emit_stage_and_mark(
    progress_cb: DevelopProgressCallback | None,
    dbg: _DevelopDebugLog,
    stage: str,
    label: str,
) -> None:
    """Emit both the progress_cb marker and the matching debug-log mark for one stage.

    Why: Every deterministic/model-load stage transition in run_develop needs
         BOTH the user-facing progress_cb marker (_emit_stage) and the
         debug-log mark (dbg.mark) recorded together, in that order — keeping
         the two-call sequence in one helper means run_develop's body calls a
         single function per stage transition instead of repeating both calls
         (or a local closure re-declaring them) at every call site.
    What: Calls _emit_stage(progress_cb, stage, label), then dbg.mark(stage,
          label). dbg.mark is a no-op when dbg.enabled is False (see
          _DevelopDebugLog), so this costs nothing beyond _emit_stage's own
          cost when debug logging is off.
    Test: A stub progress_cb and an enabled _DevelopDebugLog: calling this
         once records exactly one DevelopProgress on the stub AND exactly one
         (stage, label) mark on dbg. progress_cb=None with dbg disabled: no
         exception, nothing recorded on either side.
    """
    _emit_stage(progress_cb, stage, label)
    dbg.mark(stage, label)


def _emit_interim_preview(
    arr: RGBArray,
    config: AppConfig,
    spec: DevelopSpec,
    source_stem: str,
    now_tag: str,
    progress_cb: DevelopProgressCallback | None,
    dbg: _DevelopDebugLog,
) -> Path:
    """Encode the deterministic-ops-only interim preview and emit/log it.

    Why: run_develop's two-phase interim result (see its Why note and
         _emit_interim's docstring) is a fixed three-step sequence — encode
         the current working array to a scratch file, forward that path
         through the progress_cb channel, and note it in the debug log —
         performed once, right after the deterministic-ops block and before
         the render_lock/generative section. Bundling the sequence here keeps
         run_develop's body a single call instead of three inline statements.
    What: Calls _encode_interim_result(arr, config, spec, source_stem,
          now_tag) to write the scratch preview file, forwards the resulting
          path through _emit_interim(progress_cb, path), records a
          dbg.note() event naming the path (a no-op when dbg is disabled),
          and returns the path.
    Test: See tests/test_develop_pipeline.py's interim-result tests (Stage 2)
         — asserting run_develop emits exactly one stage="interim" marker
         with a real, existing interim_result_path for any spec requesting a
         generative stage. A direct unit test can assert this helper returns
         a path that decodes back to arr's pixels and that a stub progress_cb
         receives the matching marker.
    """
    interim_path = _encode_interim_result(arr, config, spec, source_stem, now_tag)
    _emit_interim(progress_cb, interim_path)
    dbg.note(f"interim result written: {interim_path}")
    return interim_path


def run_develop(
    spec: DevelopSpec,
    config: AppConfig,
    progress_cb: DevelopProgressCallback | None = None,
    generator_cache: DevelopGeneratorCacheProtocol | None = None,
    settings_store: SettingsStore | None = None,
) -> DevelopResult:
    """Run the full RAW-develop pipeline for one source image.

    Why: Fixes the pipeline order (decode -> crop -> white balance -> dehaze ->
         generative removal -> defringe -> clarity -> tone -> vibrance ->
         generative ai_enhance -> acutance -> sharpen -> aperture -> encode)
         so results are reproducible and the CLI/API only need to build a
         DevelopSpec. aperture (synthetic depth-of-field) runs LAST, after
         every other develop stage including sharpen/acutance: it is a
         final creative/optical effect (what a wide-aperture LENS would have
         done at capture time), not a detail-recovery step, so it should
         blur the FINISHED look — sharpening a region the pipeline is about
         to blur away would be wasted work, and, more importantly, applying
         aperture before sharpen/acutance would have those detail passes
         fighting the intentionally-blurred background (re-introducing fake
         "detail" into what should read as smooth bokeh). Running aperture
         after sharpen also means it sees the SAME finished pixels the user
         will actually look at, so its auto-focus depth estimate and its
         blur radii are computed against the real final image, not an
         intermediate one two more stages will still change.
         The anatomy guard (image.py's generate(), gated on
         self._config.anatomy_guard) is tuned for people-generation prompts;
         on faithful, subject-agnostic develop photos its moondream detector
         has produced false positives (e.g. flagging "extra/fused fingers" on
         a photo with no hands at all) that trigger extra re-roll passes and
         visibly degrade an otherwise-faithful edit. run_develop therefore
         builds a guard-disabled config (gen_config, via
         config.model_copy(update={"anatomy_guard": False})) and passes it —
         not the caller's config — to every generative sub-call (apply_removal,
         apply_img2img_enhance, and apply_seedvr2_upscale) so the guard never
         runs for the develop path. The deterministic ops, output encoding, and
         JSON sidecar keep using the original config unchanged; other
         generation paths (xgen image/video) are unaffected since only this
         local gen_config copy has the guard off.
         ai_enhance runs AFTER the deterministic tonal/colour ops (white
         balance, dehaze, defringe/clarity/tone/vibrance) so the generative
         detail pass sees the photo in its intended tone/colour, and BEFORE
         the final acutance/sharpen so the user's own sharpening controls
         always get the last word on top of the AI-enhanced result (mirroring
         how sharpen already stacks on top of the other lens-upgrade ops).
         Generative removal keeps its existing, earlier position (between
         dehaze and the lens-upgrade ops) — when both remove_mask/
         remove_instruction and ai_enhance are set, they run as two
         independent, sequential generative passes in that order.
    What: Loads spec.source into an RGBArray, applies crop (box or centred
          aspect — at most one, enforced by DevelopSpec), white balance (skipped
          when it would be a no-op), dehaze (when > 0.0), generative removal
          (when remove_mask or remove_instruction is set — the current array is
          encoded to an 8-bit PNG scratch raster, passed to apply_removal(),
          and the result is re-decoded back into an RGBArray for the remaining
          steps), the five "lens upgrade" ops in fixed order — defringe,
          clarity, tone, vibrance, acutance (each when its spec value is
          > 0.0) — with generative ai_enhance (when spec.ai_enhance is True)
          inserted between vibrance and acutance via the same scratch-encode/
          re-decode dance as removal (_run_generative_step), and finally
          sharpen (when > 0.0), so a user's separate sharpen control always
          stacks on top of both the lens-upgrade ops and ai_enhance.
          ai_enhance_mode selects WHICH generative bridge runs: "faithful"
          (default) is apply_seedvr2_upscale — mflux's SeedVR2-3B diffusion
          upscaler, dispatched at spec.upscale_resolution (default "2x") and
          spec.softness (default 0.0, mflux's input pre-downsample) — which
          adds real resolution while genuinely PRESERVING fine detail (faces,
          hands, text), unlike a hallucinating re-render. "creative" is
          apply_img2img_enhance's plain t2i img2img partial re-render (model
          "dev") at _AI_ENHANCE_CREATIVE_PROMPT (or spec.ai_enhance_instruction,
          when set) and an image_strength of spec.ai_enhance_amount (default
          _AI_ENHANCE_CREATIVE_AMOUNT, 0.88) — image_strength is mflux's
          fraction of the ORIGINAL to PRESERVE (verified against mflux's own
          config.py: higher means denoising starts later, so fewer steps run
          and the result stays closer to the source; 0.0 ~= full re-render
          from noise, 1.0 ~= untouched), so the tuned default keeps subject/
          identity/composition intact while still genuinely re-interpreting
          fine detail — an honest creative choice, not a faithful capture.
          spec.ai_enhance_amount and spec.ai_enhance_instruction are both
          ignored for "faithful" (SeedVR2 takes neither a prompt nor an
          image_strength); spec.upscale_resolution and spec.softness are
          both ignored for "creative". ops_applied records
          "ai_enhance:seedvr2" for "faithful" and "ai_enhance:creative" for
          "creative", followed by "text_guard" when "faithful" ran with
          spec.text_guard True (the default) — see xgen.develop.upscale.
          blend_preserve_detail; text_guard/text_guard_strength are both
          ignored for "creative" (no SeedVR2 pass to guard). Encodes the
          final array to spec.output_format under
          spec.output_dir (default config.get_output_dir("develop")), writes
          a JSON sidecar recording ops_applied/params/source/removal/
          ai_enhance, and returns a DevelopResult. jpeg_quality defaults to
          config.develop_jpeg_quality when spec.jpeg_quality is None.

          Removal/ai_enhance round-trip: removal and ai_enhance_mode=
          "creative" both dispatch at a resolution rounded to a multiple of
          16 (see removal._resolve_dispatch_dimensions), which can differ
          from the pre-step buffer's exact size. When it does, the
          re-ingested array is immediately resized (Lanczos) back to the
          pre-step buffer's exact (width, height) before the pipeline
          continues, so the final output always matches what the caller
          asked for (e.g. via --crop) — this briefly-different working
          resolution is an internal implementation detail, not something
          callers need to account for (see _run_generative_step, shared by
          removal and both ai_enhance modes). ai_enhance_mode="faithful" is
          the ONE exception: SeedVR2 changing the resolution IS the point of
          the call, so _run_generative_step is invoked with
          resize_back=False for that path — the working buffer (and
          therefore the final encoded output) keeps SeedVR2's actual
          upscaled dimensions; acutance/sharpen then run on that upscaled
          buffer, and encode writes it at the new size. Each generative
          step's two scratch intermediates (its pre-step PNG and the
          bridge's own output) are both deleted once re-ingested, on success
          and on failure, so they never accumulate under
          config.get_develop_scratch_dir().

          progress_cb, when provided, is called with a DevelopProgress marker
          at the start of every op that actually runs (see the STAGES table
          below) — including a "removing_load"/"enhance_load" ("Loading
          model") marker emitted immediately before dispatching either
          generative pass, so the long silent weight-load before the first
          diffusion step is no longer reported as blank. For the two
          generative passes (removal and ai_enhance), the underlying
          generator's per-step StepProgressCallback is wrapped (see
          _make_generative_progress_cb) into DevelopProgress(stage="removing"
          or "enhance", fraction/step/total_steps carried verbatim from the
          generator). Deterministic/model-load markers always carry
          fraction=0.0, step=None, total_steps=None. progress_cb=None (the
          default) means run_develop emits nothing at all — behaviour and
          return value are otherwise identical.

          Two-phase interim result: when the spec includes at least one
          generative stage (removal/ai_enhance/aperture), progress_cb also
          receives exactly one extra marker — stage="interim" (see
          _emit_interim) — immediately after the deterministic-ops block and
          BEFORE the render_lock/generative section, carrying
          interim_result_path: a real file (encoded via the same _encode
          used for the final result, into config.get_develop_scratch_dir())
          the caller can serve back to the user as a fast preview while the
          slow generative stage(s) are still running. A deterministic-only
          spec never emits this marker — its normal final result is already
          fast enough that a second encode would be pure overhead.

          settings_store (optional) injects the already-loaded SettingsStore
          (the server's app.state.settings_store, threaded in via
          JobManager -> JobDispatcher -> _develop_seam) so debug_logs/
          default_quality (and, forwarded to apply_seedvr2_upscale,
          ai_enhance_max_long_edge) come from that one in-memory Settings
          instead of a fresh per-call disk read — behaviour-preserving because
          PUT /v1/settings swaps the store's in-memory model in place. None
          (the offline CLI/direct-call default) falls back to a fresh
          SettingsStore(path=config.get_settings_path()), the exact read this
          function did before, so no server/app.state is required.

          Debug logging: when the persisted debug_logs setting (see
          xgen.settings_store, resolved once at the top of this call from the
          injected-or-fallback SettingsStore) is True, a
          detailed per-run log is written to
          xgen.paths._xflux_logs_dir()/develop-<timestamp>-<run-id>.log
          capturing the resolved spec, a duration per stage, an MLX active/
          peak/cache memory sample bracketing each generative stage, whether
          this run waited on the render lock, and a total-time summary (see
          _DevelopDebugLog). For each generative stage (removal/ai_enhance),
          the log reports model-load and diffusion as TWO separate durations
          instead of one conflated "*_load" bucket: "removing_load"/
          "enhance_load" covers stage-start through the FIRST diffusion-step
          callback (scratch-encode + model load/warm-cache-hit), and
          "removing"/"enhance" covers that first callback through the next
          stage transition (the remaining diffusion + save) — see
          _make_generative_progress_cb's on_first_step parameter, wired via
          removal_gen_cb/enhance_gen_cb below. Costs nothing beyond one
          settings-file read when debug_logs is False (the default).

          STAGES (stage key -> label), emitted in pipeline order, ONLY for
          ops that actually run:
            "load"          -> "Loading photo"   (always, first)
            "crop"          -> "Cropping"         (crop or crop_aspect)
            "white_balance" -> "White balance"
            "dehaze"        -> "Dehaze"
            "interim"       -> "Interim preview ready" (once, only when the
                                                     spec includes a
                                                     generative stage; see
                                                     above)
            "removing_load" -> "Loading model"    (before removal dispatch)
            "removing"      -> "Removing object"  (per diffusion step)
            "lens"          -> "Tone & color"      (once, before any of
                                                     defringe/clarity/tone/
                                                     vibrance that runs)
            "enhance_load"  -> "Loading model"     (before ai_enhance dispatch)
            "enhance"       -> "Enhancing detail" ("faithful"/SeedVR2) or
                               "Enhancing" ("creative"/img2img) (per diffusion
                                                     step)
            "sharpen"       -> "Sharpening"        (once, before acutance
                                                     and/or sharpen that runs)
            "aperture"      -> "Depth of field"    (spec.aperture > 0.0;
                                                     runs after sharpen, last
                                                     before encode)
            "encode"        -> "Saving"            (before the final encode)
    Test: See tests/test_develop_pipeline.py — a fake generative bridge
         (monkeypatched apply_seedvr2_upscale/apply_img2img_enhance) plus a
         spec that exercises white_balance/dehaze/ai_enhance/sharpen asserts
         progress_cb receives exactly the ordered stage-key sequence
         ["load", "white_balance", "dehaze", "interim", "enhance_load",
         "enhance", "sharpen", "encode"], with "enhance_load" strictly before
         the first "enhance" marker, and that the "enhance" marker's label is
         "Enhancing detail" for the default "faithful" mode. The "interim"
         marker carries a non-None interim_result_path pointing at a real,
         decodable file; a deterministic-only spec (no removal/ai_enhance/
         aperture) never emits it. A separate spec with aperture > 0.0
         (compute_depth_map monkeypatched to a stub returning a synthetic
         depth array) asserts "aperture" appears in both the stage sequence
         and ops_applied, strictly AFTER "sharpen" and strictly BEFORE
         "encode"; aperture=0.0 (the default) never calls compute_depth_map
         at all and never emits an "aperture" stage.
    """
    # #111: resolve and validate the output directory FIRST. This used to happen
    # at the very end (just before _encode), so an unmounted output volume killed
    # the run only after every deterministic op and both generative stages had
    # already run — and reported it as a bare
    # "[Errno 13] Permission denied: '/Volumes/Example'". Resolving once here and
    # reusing it at encode time also pins the dated directory for the whole run,
    # so a run spanning midnight encodes into the directory it validated.
    output_dir = (
        spec.output_dir if spec.output_dir is not None else config.get_output_dir("develop")
    )
    ensure_output_dir_writable(output_dir)

    ops_applied: list[str] = []
    now_tag = _default_now_tag()
    # Every generative sub-call (removal, img2img, SeedVR2) opts out of the
    # anatomy guard — see the Why note above.
    gen_config = config.model_copy(update={"anatomy_guard": False})

    # debug_logs and default_quality are both global settings (not per-request
    # fields — see xgen.settings_store) resolved once here. The injected
    # settings_store (the server's already-loaded app.state.settings_store,
    # threaded in via JobManager -> JobDispatcher -> _develop_seam) is used
    # when present, so the server path reads the SAME live in-memory Settings a
    # PUT /v1/settings updated (behaviour-preserving vs. a fresh disk read,
    # since PUT swaps the in-memory model). settings_store=None (the offline
    # CLI/direct-call default) falls back to a fresh
    # SettingsStore(path=config.get_settings_path()) — the exact throwaway read
    # this code did before, so no server/app.state is required. This resolved
    # Settings is ALSO forwarded to apply_seedvr2_upscale below (its
    # ai_enhance_max_long_edge cap), so the disk is read at most once per run.
    # When debug_logs is False (the default), dbg's every method is a
    # single-boolean-check no-op — zero time.monotonic()/file-IO/MLX-memory-
    # query overhead. See _DevelopDebugLog's class docstring.
    resolved_settings_store = (
        settings_store
        if settings_store is not None
        else SettingsStore(path=config.get_settings_path())
    )
    settings = resolved_settings_store.get()
    dbg = _DevelopDebugLog(settings.debug_logs, uuid.uuid4().hex[:8])
    dbg.spec(spec)

    # Quality resolution: per-request DevelopSpec.quality wins when set,
    # otherwise fall back to the persisted Settings.default_quality (itself
    # "balanced" out of the box — see settings_store.DEFAULT_QUALITY). See
    # QUALITY_PRESETS for exactly what each level changes.
    effective_quality: QualityLevel = (
        spec.quality if spec.quality is not None else settings.default_quality
    )
    quality_preset = QUALITY_PRESETS[effective_quality]
    dbg.note(f"quality={effective_quality}")

    def _emit(stage: str, label: str) -> None:
        """Emit both the progress_cb marker and the matching debug-log mark."""
        _emit_stage_and_mark(progress_cb, dbg, stage, label)

    _emit("load", "Loading photo")
    arr = _load_source(spec.source)

    if spec.crop is not None:
        _emit("crop", "Cropping")
        arr = crop(arr, spec.crop)
        ops_applied.append("crop")
    elif spec.crop_aspect is not None:
        _emit("crop", "Cropping")
        arr = crop_to_aspect(arr, spec.crop_aspect)
        ops_applied.append("crop_aspect")

    if spec.wb_auto or spec.wb_temp != 0.0 or spec.wb_tint != 0.0:
        _emit("white_balance", "White balance")
        arr = white_balance(arr, temp=spec.wb_temp, tint=spec.wb_tint, auto=spec.wb_auto)
        ops_applied.append("white_balance")

    if spec.dehaze is not None and spec.dehaze > 0.0:
        _emit("dehaze", "Dehaze")
        arr = dehaze(arr, spec.dehaze)
        ops_applied.append("dehaze")

    removal_result: ImageResult | None = None
    ai_enhance_result: ImageResult | None = None

    # Whether ANY generative stage will run — used both to decide (right
    # below) whether an interim, deterministic-ops-only preview is worth
    # producing at all (a deterministic-only spec's normal final result is
    # already fast — no separate interim needed, see Stage 2's Why note) and,
    # further down, whether the outer render_lock is acquired at all. Also
    # surfaced on DevelopResult.generative_used (see this function's return)
    # so xgen.api.jobs' worker loop can gate WarmModelManager.note_activity()
    # without re-deriving this same boolean — see spec_requests_generative_work.
    _generative_requested = spec_requests_generative_work(spec)

    # Two-phase interim result: once the deterministic ops above are done —
    # BEFORE any generative stage (removal/ai_enhance/aperture) starts, and
    # therefore before the potentially-long model load/diffusion wait — encode
    # the current working image and surface it via the SAME progress_cb
    # channel every other stage marker uses (see _emit_interim). Skipped
    # entirely for a deterministic-only spec: its normal final result is
    # already fast, so a second encode would be pure overhead for no benefit.
    if _generative_requested:
        _emit_interim_preview(arr, config, spec, spec.source.stem, now_tag, progress_cb, dbg)

    # One render_lock acquire for the WHOLE generative portion of the
    # pipeline (removal + ai_enhance + aperture), instead of a separate
    # acquire/release per stage — see this function's Why note. Every nested
    # `with render_lock(config)` inside apply_removal/apply_seedvr2_upscale/
    # apply_img2img_enhance/compute_depth_map re-enters this SAME outer lock
    # (render_lock's process-wide re-entrancy — see xgen.render_lock), so
    # clear_cache() fires at most once, on this block's exit, instead of once
    # per generative stage. A spec with NO generative stage requested (the
    # deterministic-only path) takes _generative_requested=False and never
    # acquires the lock at all — no model load is forced. on_wait feeds the
    # debug log (a no-op closure — and never even passed — when dbg is
    # disabled) so a run that queued behind another render is visible in its
    # own log without polling or scraping stderr.
    _lock_cm = (
        render_lock(config, on_wait=lambda: dbg.note("render_lock: waited for another render"))
        if _generative_requested
        else nullcontext()
    )
    with _lock_cm:
        if spec.remove_mask is not None or spec.remove_instruction is not None:
            _emit("removing_load", "Loading model")
            dbg.memory("before_removal")
            # on_first_step marks the debug log's "removing" stage the moment
            # the FIRST diffusion-step callback fires — everything before it
            # (encode-to-scratch + model load) stays attributed to
            # "removing_load"; everything after (the rest of diffusion +
            # save) is attributed to "removing". See run_develop's Why note
            # on debug-log timing.
            removal_gen_cb = _make_generative_progress_cb(
                progress_cb,
                "removing",
                "Removing object",
                on_first_step=(
                    (lambda: dbg.mark("removing", "Removing object")) if dbg.enabled else None
                ),
            )
            arr, removal_result = _run_generative_step(
                arr,
                config=config,
                source_stem=spec.source.stem,
                scratch_stem_tag="develop-pre-removal",
                now_tag=now_tag,
                dispatch=lambda pre_path: apply_removal(
                    pre_path,
                    mask_path=spec.remove_mask,
                    instruction=spec.remove_instruction,
                    fill_prompt=spec.remove_prompt,
                    config=gen_config,
                    steps=quality_preset.removal_steps,
                    progress_cb=removal_gen_cb,
                    **_cache_kwargs(generator_cache),
                ),
            )
            ops_applied.append("removal")
            dbg.memory("after_removal")

        _lens_group_will_run = any(
            value is not None and value > 0.0
            for value in (spec.defringe, spec.clarity, spec.tone, spec.vibrance)
        )
        if _lens_group_will_run:
            _emit("lens", "Tone & color")

        if spec.defringe is not None and spec.defringe > 0.0:
            arr = reduce_chromatic_aberration(arr, spec.defringe)
            ops_applied.append("defringe")

        if spec.clarity is not None and spec.clarity > 0.0:
            arr = local_contrast(arr, spec.clarity)
            ops_applied.append("clarity")

        if spec.tone is not None and spec.tone > 0.0:
            arr = tone_curve(arr, spec.tone)
            ops_applied.append("tone")

        if spec.vibrance is not None and spec.vibrance > 0.0:
            arr = vibrance(arr, spec.vibrance)
            ops_applied.append("vibrance")

        if spec.ai_enhance:
            is_faithful = spec.ai_enhance_mode == "faithful"
            enhance_label = "Enhancing detail" if is_faithful else "Enhancing"
            _emit("enhance_load", "Loading model")
            dbg.memory("before_ai_enhance")
            # on_first_step marks the debug log's "enhance" stage the moment
            # the FIRST diffusion-step callback fires — see the matching note
            # on removal_gen_cb above.
            enhance_gen_cb = _make_generative_progress_cb(
                progress_cb,
                "enhance",
                enhance_label,
                on_first_step=(lambda: dbg.mark("enhance", enhance_label)) if dbg.enabled else None,
            )
            # "fast"/"balanced" cap SeedVR2's working resolution (its only
            # real speed lever — see QUALITY_PRESETS); None (the default,
            # "best") leaves spec.upscale_resolution completely untouched.
            effective_upscale_resolution = (
                quality_preset.upscale_resolution
                if quality_preset.upscale_resolution is not None
                else spec.upscale_resolution
            )
            ai_enhance_dispatch: Callable[[Path], ImageResult]
            if is_faithful:

                def ai_enhance_dispatch(pre_path: Path) -> ImageResult:
                    return apply_seedvr2_upscale(
                        pre_path,
                        resolution=effective_upscale_resolution,
                        softness=spec.softness,
                        config=gen_config,
                        progress_cb=enhance_gen_cb,
                        text_guard=spec.text_guard,
                        text_guard_strength=spec.text_guard_strength,
                        source_blend=spec.ai_enhance_blend,
                        on_cap_event=dbg.note,
                        # Forward the Settings already resolved above (its
                        # ai_enhance_max_long_edge cap) so upscale never builds
                        # a second throwaway SettingsStore — one disk read per
                        # run, and the server path honours the injected store.
                        settings=settings,
                        **_cache_kwargs(generator_cache),
                    )

                # CRITICAL: SeedVR2 is RESOLUTION-CHANGING by design — the whole
                # point of "faithful" ai_enhance is to add real resolution, so
                # resize_back=False is required here (see _run_generative_step's
                # docstring and this function's Why note). Every other generative
                # step (removal, "creative") resizes back to the pre-step size;
                # this is the one deliberate exception.
                arr, ai_enhance_result = _run_generative_step(
                    arr,
                    config=config,
                    source_stem=spec.source.stem,
                    scratch_stem_tag="develop-pre-ai-enhance",
                    now_tag=now_tag,
                    dispatch=ai_enhance_dispatch,
                    resize_back=False,
                )
                ops_applied.append("ai_enhance:seedvr2")
                if spec.text_guard:
                    ops_applied.append("text_guard")
            else:
                prompt = (
                    spec.ai_enhance_instruction
                    if spec.ai_enhance_instruction is not None
                    else _AI_ENHANCE_CREATIVE_PROMPT
                )
                amount = (
                    spec.ai_enhance_amount
                    if spec.ai_enhance_amount is not None
                    else _AI_ENHANCE_CREATIVE_AMOUNT
                )

                def ai_enhance_dispatch(pre_path: Path) -> ImageResult:
                    return apply_img2img_enhance(
                        pre_path,
                        prompt=prompt,
                        image_strength=amount,
                        config=gen_config,
                        model="dev",
                        steps=quality_preset.creative_steps,
                        progress_cb=enhance_gen_cb,
                        **_cache_kwargs(generator_cache),
                    )

                arr, ai_enhance_result = _run_generative_step(
                    arr,
                    config=config,
                    source_stem=spec.source.stem,
                    scratch_stem_tag="develop-pre-ai-enhance",
                    now_tag=now_tag,
                    dispatch=ai_enhance_dispatch,
                )
                ops_applied.append("ai_enhance:creative")

            dbg.memory("after_ai_enhance")

        _sharpen_group_will_run = (spec.acutance is not None and spec.acutance > 0.0) or (
            spec.sharpen is not None and spec.sharpen > 0.0
        )
        if _sharpen_group_will_run:
            _emit("sharpen", "Sharpening")

        if spec.acutance is not None and spec.acutance > 0.0:
            arr = acutance(arr, spec.acutance)
            ops_applied.append("acutance")

        if spec.sharpen is not None and spec.sharpen > 0.0:
            arr = sharpen_detail(arr, spec.sharpen)
            ops_applied.append("sharpen")

        if spec.aperture > 0.0:
            # Runs LAST, after sharpen/acutance — see this function's Why note
            # for why aperture (a final creative/optical effect) must not run
            # before the detail-recovery stages it would otherwise fight.
            _emit("aperture", "Depth of field")
            dbg.memory("before_aperture")
            scratch_dir = config.get_develop_scratch_dir()
            scratch_dir.mkdir(parents=True, exist_ok=True)
            aperture_stem = _build_output_stem(
                spec.source.stem, "develop-pre-aperture", 0, lambda: now_tag
            )
            aperture_path = scratch_dir / f"{aperture_stem}.png"
            _save_png(arr, aperture_path)
            try:
                depth = compute_depth_map(aperture_path, gen_config)
            finally:
                _cleanup_scratch_file(aperture_path)
            # v1 auto-focus: the nearest subject, estimated as a low percentile
            # of the depth map (robust to a few noisy near-zero outliers) — see
            # _APERTURE_FOCUS_PERCENTILE. TODO/future extension: manual
            # focus-point (click-to-focus at an arbitrary depth) selection is
            # NOT implemented in v1.
            focus_depth = float(np.percentile(depth, _APERTURE_FOCUS_PERCENTILE))
            arr = apply_depth_of_field(arr, depth, focus_depth, spec.aperture)
            ops_applied.append("aperture")
            dbg.memory("after_aperture")

    # output_dir was resolved and validated at the top of this function (#111).
    output_dir.mkdir(parents=True, exist_ok=True)
    jpeg_quality = (
        spec.jpeg_quality if spec.jpeg_quality is not None else config.develop_jpeg_quality
    )

    _emit("encode", "Saving")
    out_stem = _build_output_stem(spec.source.stem, "develop", 0, lambda: now_tag)
    out_path = _encode(arr, output_dir, out_stem, spec.output_format, jpeg_quality)

    log_path = dbg.finish()
    if log_path is not None:
        logger.debug("develop debug log written to %s", log_path)

    _write_sidecar(out_path, spec, ops_applied, removal_result, ai_enhance_result)

    return DevelopResult(
        path=out_path,
        source=spec.source,
        ops_applied=ops_applied,
        output_format=spec.output_format,
        removal=removal_result,
        ai_enhance=ai_enhance_result,
        generative_used=_generative_requested,
    )
