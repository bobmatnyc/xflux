"""SeedVR2 faithful-upscale bridge: RAW-develop's default "Enhance detail" pass.

Why: The generative img2img "creative" re-render (xgen.develop.removal's
     apply_img2img_enhance) HALLUCINATES over fine detail — a real bake-off
     showed it melting distant faces/hands into blobs and drifting identity.
     SeedVR2-3B (shipped inside mflux) is a genuinely FAITHFUL diffusion
     upscaler: it preserves fine structure (hands, faces, text) while adding
     real resolution, in a single diffusion step (~4s, ~11.5 GB peak) — a
     categorically different tool from a t2i img2img partial re-render, so it
     gets its own bridge module rather than being folded into removal.py's
     GenerationRequest/_dispatch_image machinery (SeedVR2's generate_image
     signature — seed/image_path/resolution/softness — has no prompt, no
     steps/guidance, and is not a MODEL_REGISTRY ModelSpec; forcing it into
     that shape would be a worse fit than a small dedicated wrapper).
     SeedVR2 has no concept of glyphs, so it can still MANGLE small text/fine
     lines even while faithfully reconstructing everything else (a real
     failure: a jet's "VMFA-112" tail lettering became garbled) — that is the
     text/detail-preservation guard's job (blend_preserve_detail): composite
     a faithful (Lanczos + mild unsharp) upscale of the PRE-SeedVR2 input
     back into just the regions where SeedVR2's output structurally diverged
     from that faithful layer at a real edge (text, fine lines), keeping
     SeedVR2's genuinely-added detail everywhere else. Pure numpy/Pillow,
     ~milliseconds, no new dependency, no extra model pass. The exact
     algorithm and every constant below were tuned and validated by the PM
     against a real image — do not change the params.
What: apply_seedvr2_upscale() lazily imports mflux's SeedVR2 model
      (mflux.models.seedvr2.variants.upscale.seedvr2.SeedVR2, quantize=None,
      model_path=None, model_config=ModelConfig.seedvr2_3b()), applies the
      P0 perf hotfix from xgen.develop._mflux_patches (mflux's
      SeedVR2Util._hist_match hangs 16+ minutes on a pathological
      double-argsort; the patch is idempotent/best-effort and output-
      identical — see that module's docstring). Before dispatching, it also
      enforces a default OUTPUT-resolution cap (settings_store.Settings.
      ai_enhance_max_long_edge, default 4096px long edge, 0 = uncapped),
      which is what keeps a large source from producing a multi-minute,
      tens-of-GB run — SeedVR2's diffusion tensor AND every downstream
      text-guard box-blur pass scale with the OUTPUT resolution, not the
      source's, so bounding the output bounds both. The cap is applied by
      LOWERING THE SCALE FACTOR (see _capped_dispatch_plan), downscaling the
      source only when the source itself is larger than the capped output —
      feeding the model every source pixel that fits in the same output
      budget. It then acquires the
      machine-global render lock (mirroring xgen.dispatch._dispatch_image —
      SeedVR2 loads multi-GB MLX weights just like every other generator, so
      it must never run concurrently with one), calls
      model.generate_image(seed=..., image_path=..., resolution=...,
      softness=...), and — when text_guard is True (the default) — blends
      the result against a faithful re-upscale of the (possibly capped)
      input via blend_preserve_detail before saving; when text_guard is
      False, saves the raw SeedVR2 result unchanged (the pre-guard
      behaviour). Saves to a scratch PNG under
      config.get_develop_scratch_dir() and returns an ImageResult. The
      output resolution is intentionally DIFFERENT from the input (that is
      the entire point of an upscaler) — callers (xgen.develop.pipeline)
      must NOT resize the result back to the pre-step size, unlike the
      removal/creative-enhance bridges.
Test: See tests/test_develop_upscale.py — patches the lazy mflux import
      (sys.modules) and asserts: seed/image_path/resolution/softness are
      forwarded verbatim to SeedVR2.generate_image; the render lock is held
      during the call; the returned ImageResult.path exists and its
      width/height match the (upscaled) stub result, not the source; a
      "<int>x" resolution string is parsed into an mflux ScaleFactor while a
      bare integer string is parsed into a pixel resolution; blend_preserve_
      detail's synthetic-array behaviour (mask favours the faithful layer in
      a divergent high-contrast region, SeedVR2 in a smooth-detail region;
      strength=0 is an exact no-op). A real SeedVR2 run (no mocking) is
      @pytest.mark.integration (skipped by default — no model download in CI).
      Also covers the default resolution cap (_capped_dispatch_plan /
      _predicted_output_long_edge): the cap is met by lowering the dispatched
      resolution, and the source is downscaled only when the source's own
      long edge exceeds the cap; a small source and max_long_edge=0 are both
      left untouched.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter, ImageOps

from xgen.config import AppConfig, _ensure_mlx_configured
from xgen.develop._mflux_patches import (
    patch_mflux_seedvr2_hist_match as _patch_mflux_hist_match,
)
from xgen.develop.ops import RGBArray
from xgen.generators.image import (
    StepProgressCallback,
    _build_output_stem,
    _default_now_tag,
    _register_progress_callback,
)
from xgen.models import ImageResult
from xgen.render_lock import render_lock
from xgen.settings_store import Settings, SettingsStore

logger = logging.getLogger(__name__)

#: Model name recorded on the returned ImageResult and used in the scratch
#: filename stem. Mirrors mflux's own "seedvr2-3b" CLI model alias.
SEEDVR2_MODEL_NAME: str = "seedvr2-3b"


class SeedVR2CacheProtocol(Protocol):
    """Structural type for a persistent-SeedVR2-model cache (see xgen.warm_manager).

    Why: Mirrors xgen.dispatch.GeneratorCacheProtocol's role — lets
         apply_seedvr2_upscale accept xgen.warm_manager.GeneratorCache
         purely structurally, with zero import from this module into the
         server-only warm_manager module.
    What: get_seedvr2(config) returns the cached (or newly built) raw
          SeedVR2 model instance.
    Test: xgen.warm_manager.GeneratorCache.get_seedvr2() satisfies this
         Protocol structurally — see tests/test_warm_manager.py.
    """

    def get_seedvr2(self, config: AppConfig) -> Any: ...


# ---------------------------------------------------------------------------
# Text/detail-preservation guard — see blend_preserve_detail's docstring.
# Every constant below was tuned and validated by the PM against a real
# image (a jet's tail-lettering "VMFA-112"). Do NOT change these values.
# ---------------------------------------------------------------------------

#: PIL.ImageFilter.UnsharpMask params for the faithful layer's mild sharpen
#: (applied AFTER the Lanczos resize to the SeedVR2 output size).
_TEXT_GUARD_UNSHARP_RADIUS: float = 2.0
_TEXT_GUARD_UNSHARP_PERCENT: int = 110
_TEXT_GUARD_UNSHARP_THRESHOLD: int = 2

#: box() blur radius (pixels) for the divergence map (|seedvr2 - faithful|
#: luma) and the edge-magnitude map (|gradient(faithful luma)|).
_TEXT_GUARD_DIVERGENCE_RADIUS: int = 5
_TEXT_GUARD_EDGE_RADIUS: int = 5

#: Percentile band used to normalise the divergence/edge maps into [0, 1]
#: before combining them (norm()'s lo/hi).
_TEXT_GUARD_NORM_LOW_PERCENTILE: float = 70.0
_TEXT_GUARD_NORM_HIGH_PERCENTILE: float = 99.3

#: box() blur radius smoothing the combined divergence*edge mask into
#: coherent regions before thresholding.
_TEXT_GUARD_MASK_SMOOTH_RADIUS: int = 6

#: Threshold + ramp applied to the smoothed mask: values at/below THRESHOLD
#: become 0; values at/above THRESHOLD + RAMP become 1; linear in between.
_TEXT_GUARD_MASK_THRESHOLD: float = 0.10
_TEXT_GUARD_MASK_RAMP: float = 0.30

#: box() blur radius for the final feather pass — softens the mask edge so
#: the faithful/SeedVR2 seam is not visible in the blended output.
_TEXT_GUARD_FEATHER_RADIUS: int = 5


def _box_blur(a: npt.NDArray[np.float32], radius: int) -> npt.NDArray[np.float32]:
    """Separable box blur of a single-channel float32 plane via cumsum, 'edge' padding.

    Why: blend_preserve_detail's divergence/edge/mask maps each need a cheap,
         dependency-free (no OpenCV) blur applied several times — a
         cumulative-sum box blur is O(H*W) regardless of radius (unlike a
         naive sliding-window sum), which matters since this runs on every
         "faithful" ai_enhance pass by default.
    What: For radius <= 0, returns a copy of `a` unchanged. Otherwise pads
          `a` by `radius` on both axes with 'edge' replication, applies a
          1D box average (window = 2*radius + 1) along axis 0 then axis 1
          via the running-sum trick, and returns a float32 array the same
          shape as `a`.
    Test: A constant plane is unchanged (within float rounding) after
          _box_blur. A single 1.0 spike in an otherwise-zero plane spreads
          into a (2*radius+1)-wide box of value 1/(2*radius+1)^2 centred on
          the spike, with 'edge' padding keeping the array's own shape.
    """
    if radius <= 0:
        return a.astype(np.float32, copy=True)
    blurred = _box_blur_1d(a, radius, axis=0)
    blurred = _box_blur_1d(blurred, radius, axis=1)
    return blurred.astype(np.float32)


def _box_blur_1d(a: npt.NDArray[np.float32], radius: int, axis: int) -> npt.NDArray[np.float32]:
    """One axis of _box_blur's separable box average, via a padded cumsum.

    Why: Factoring the single-axis pass out of _box_blur keeps the 2D
         separable composition (axis 0 then axis 1) trivial to read, and
         keeps the cumsum index arithmetic in one place. The running-sum
         buffer is float32 (not float64) — halves memory and roughly doubles
         throughput on the multi-megapixel planes a large "faithful"
         ai_enhance source produces, and is numerically safe here: image-
         range data ([0, 1] or [0, 255]) accumulated over a single image's
         width/height is nowhere near float32's ~7-digit precision limit for
         a plain running sum (verified against the prior float64 output via
         np.allclose — see tests/test_develop_upscale.py).
    What: Pads `a` by `radius` along `axis` ('edge' mode), takes a cumulative
          sum along `axis` in float32 (prefixed with a zero slice), and
          returns, for each original index i, (running_sum[i + window] -
          running_sum[i]) / window where window = 2*radius + 1 — the
          standard O(1)-per-output-pixel box-average identity.
    Test: See _box_blur's Test note (this is its sole caller, exercised
          identically). tests/test_develop_upscale.py additionally asserts
          this float32 path is np.allclose to the previous float64
          implementation on random image-range arrays.
    """
    window = 2 * radius + 1
    pad_width: list[tuple[int, int]] = [(0, 0)] * a.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(a, pad_width, mode="edge")

    csum = np.cumsum(padded, axis=axis, dtype=np.float32)
    zero_shape = list(csum.shape)
    zero_shape[axis] = 1
    csum = np.concatenate([np.zeros(zero_shape, dtype=np.float32), csum], axis=axis)

    n = a.shape[axis]
    hi: list[slice] = [slice(None)] * a.ndim
    hi[axis] = slice(window, window + n)
    lo: list[slice] = [slice(None)] * a.ndim
    lo[axis] = slice(0, n)

    return ((csum[tuple(hi)] - csum[tuple(lo)]) / window).astype(np.float32)


def _normalize_percentile_band(
    a: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Rescale a into [0, 1] using the 70th/99.3rd percentiles as lo/hi.

    Why: blend_preserve_detail's divergence and edge-magnitude maps are
         heavy-tailed — real text/fine-line divergence is a SMALL fraction
         of total pixels — so a percentile band (rather than min/max) keeps
         the vast "nothing interesting happened here" majority pinned near 0
         while still resolving contrast among the sparse high-divergence
         pixels that matter.
    What: Computes lo = percentile(a, 70), hi = percentile(a, 99.3); returns
          clip((a - lo) / (hi - lo), 0, 1). When hi <= lo (a is
          constant/near-constant across the whole percentile band — no
          divergence/edge signal at all), returns an all-zero array of the
          same shape rather than dividing by ~0 (a genuine "nothing to
          preserve" case, not an error condition).
    Test: A constant array returns all zeros (hi == lo guard). An array with
          a small fraction of much-larger values maps those values near 1.0
          and the bulk of the array near/at 0.0.
    """
    lo = float(np.percentile(a, _TEXT_GUARD_NORM_LOW_PERCENTILE))
    hi = float(np.percentile(a, _TEXT_GUARD_NORM_HIGH_PERCENTILE))
    if hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    normalized: npt.NDArray[np.float32] = np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return normalized


def blend_preserve_detail(
    seedvr2_rgb: RGBArray,
    source_rgb: RGBArray,
    *,
    strength: float = 1.0,
) -> RGBArray:
    """Composite a faithful upscale back into regions where SeedVR2 diverged.

    Why: SeedVR2 has no concept of glyphs, so it can mangle small text/fine
         lines even while faithfully reconstructing everything else (see
         module docstring). A divergence x real-edge mask, built purely from
         pixels already in hand (no extra model pass), isolates exactly the
         regions where SeedVR2's own output structurally disagrees with a
         classic, trustworthy Lanczos+unsharp upscale AT a real
         high-contrast edge — the signature of mangled text/fine lines —
         and composites the faithful layer back in only there, leaving
         SeedVR2's genuinely-added detail untouched everywhere else. Every
         constant here was tuned and validated by the PM against a real
         image; implemented exactly per that validated algorithm.
    What: seedvr2_rgb and source_rgb must be the same (H, W, 3) float32
          [0, 1] shape — source_rgb is the FAITHFUL layer (the pre-SeedVR2
          source already Lanczos-resized to seedvr2_rgb's size and mildly
          unsharped; see _build_faithful_layer), not the raw source. Builds
          luma planes gS/gF (channel mean); div = box(|gS - gF|,
          _TEXT_GUARD_DIVERGENCE_RADIUS) (where SeedVR2 changed structure);
          edge = box(hypot(*gradient(gF)), _TEXT_GUARD_EDGE_RADIUS) (real
          high-contrast edges in the faithful layer); m = norm(div) *
          norm(edge) (both via _normalize_percentile_band); m =
          box(m, _TEXT_GUARD_MASK_SMOOTH_RADIUS); m = clip((m -
          _TEXT_GUARD_MASK_THRESHOLD) / _TEXT_GUARD_MASK_RAMP, 0, 1)
          (threshold + ramp); m = box(m, _TEXT_GUARD_FEATHER_RADIUS)
          (feather). `strength` (0..1) then scales the final mask
          (m = clip(m * strength, 0, 1)) before compositing
          out = source_rgb * m + seedvr2_rgb * (1 - m). strength <= 0.0 is a
          fast-path exact no-op: returns a copy of seedvr2_rgb without
          computing anything else. Raises ValueError when the two arrays'
          shapes differ or either is not (H, W, 3).
    Test: See tests/test_develop_upscale.py — a synthetic faithful array
          with a sharp high-contrast "text" block and a separate smooth
          area, and a seedvr2 array identical except the text block is
          replaced with a divergent/noisy pattern and the smooth area has
          mild extra fine detail: asserts the blended output in the text
          block is close to the faithful layer (mask -> ~1) and in the
          smooth area is close to seedvr2 (mask -> ~0); asserts strength=0.0
          returns seedvr2_rgb exactly (np.array_equal); asserts output
          shape/dtype (float32)/range ([0, 1]) match the inputs; asserts a
          shape mismatch raises ValueError.
    """
    if seedvr2_rgb.shape != source_rgb.shape:
        raise ValueError(
            "blend_preserve_detail: seedvr2_rgb and source_rgb must be the same "
            f"shape — got {seedvr2_rgb.shape} vs {source_rgb.shape}."
        )
    if seedvr2_rgb.ndim != 3 or seedvr2_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB arrays, got shape {seedvr2_rgb.shape}")

    if strength <= 0.0:
        return seedvr2_rgb.astype(np.float32, copy=True)

    g_seedvr2 = seedvr2_rgb.mean(axis=2).astype(np.float32)
    g_faithful = source_rgb.mean(axis=2).astype(np.float32)

    divergence = _box_blur(
        np.abs(g_seedvr2 - g_faithful).astype(np.float32), _TEXT_GUARD_DIVERGENCE_RADIUS
    )
    grad_y, grad_x = np.gradient(g_faithful)
    edge = _box_blur(np.hypot(grad_x, grad_y).astype(np.float32), _TEXT_GUARD_EDGE_RADIUS)

    mask = _normalize_percentile_band(divergence) * _normalize_percentile_band(edge)
    mask = _box_blur(mask, _TEXT_GUARD_MASK_SMOOTH_RADIUS)
    mask = np.clip((mask - _TEXT_GUARD_MASK_THRESHOLD) / _TEXT_GUARD_MASK_RAMP, 0.0, 1.0).astype(
        np.float32
    )
    mask = _box_blur(mask, _TEXT_GUARD_FEATHER_RADIUS)
    mask = np.clip(mask * float(strength), 0.0, 1.0).astype(np.float32)

    blended: npt.NDArray[np.float32] = (
        source_rgb * mask[..., None] + seedvr2_rgb * (1.0 - mask[..., None])
    ).astype(np.float32)
    return blended


def _build_faithful_layer(source_rgb: RGBArray, width: int, height: int) -> RGBArray:
    """Build the faithful (Lanczos-resize + mild unsharp) layer for the guard.

    Why: blend_preserve_detail needs a trustworthy, non-hallucinating
         reference at the SAME resolution as the SeedVR2 output to measure
         divergence against — a plain classic upscale (Lanczos) with a mild
         sharpen is exactly that reference, and is what the PM validated the
         guard's params against.
    What: Resizes source_rgb (float32 [0, 1]) to (width, height) via
          PIL.Image.Resampling.LANCZOS, applies
          PIL.ImageFilter.UnsharpMask(radius=_TEXT_GUARD_UNSHARP_RADIUS,
          percent=_TEXT_GUARD_UNSHARP_PERCENT,
          threshold=_TEXT_GUARD_UNSHARP_THRESHOLD), and returns a float32
          [0, 1] (height, width, 3) array.
    Test: A small synthetic source resized to a larger (width, height)
          returns an array of exactly that shape; values stay within
          [0, 1].
    """
    resized = _plain_upscale(source_rgb, width, height)
    uint8 = np.clip(resized * 255.0, 0.0, 255.0).astype(np.uint8)
    sharpened = Image.fromarray(uint8, mode="RGB").filter(
        ImageFilter.UnsharpMask(
            radius=_TEXT_GUARD_UNSHARP_RADIUS,
            percent=_TEXT_GUARD_UNSHARP_PERCENT,
            threshold=_TEXT_GUARD_UNSHARP_THRESHOLD,
        )
    )
    return (np.asarray(sharpened, dtype=np.float32) / 255.0).astype(np.float32)


def _plain_upscale(source_rgb: RGBArray, width: int, height: int) -> RGBArray:
    """Lanczos-resize source_rgb to (width, height) — no sharpening at all.

    Why: #119 — the honest reference for "what the photo actually looked like
         at this size". _build_faithful_layer is NOT that: its UnsharpMask
         (radius 2.0, 110%) measures 11.8x the source's own edge overshoot,
         which is fine for the guard's divergence comparison but makes it the
         wrong thing to blend a result back toward. blend_source_detail needs
         this unsharpened version.
    What: Resizes float32 [0, 1] source_rgb via PIL.Image.Resampling.LANCZOS
          and returns a float32 [0, 1] (height, width, 3) array.
    Test: Round-trips shape and stays within [0, 1]; a constant plane is
          unchanged by the resize.
    """
    uint8 = np.clip(source_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    resized = Image.fromarray(uint8, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    return (np.asarray(resized, dtype=np.float32) / 255.0).astype(np.float32)


def blend_source_detail(enhanced_rgb: RGBArray, plain_rgb: RGBArray, *, amount: float) -> RGBArray:
    """Composite an enhanced result back toward the plainly-upscaled source.

    Why: #119 — SeedVR2 is a restoration model, and measured against a real
         3000x2000 photo it behaves like one: it keeps 12.6% of the source's
         flat-sky grain (it reads grain as noise and removes it), pushes
         fine-detail energy to 179% of source, and leaves a bright rim at a
         high-contrast silhouette 5.6x the source's own. That is exactly the
         "aggressive noise reduction in the sky" and "over-processed" look
         reported against the develop pipeline, and no amount of feeding the
         model better input changes it — a sharper input makes it MORE
         aggressive, not less. A uniform blend back toward the plain Lanczos
         upscale is the one dial that trades the model's excess against the
         source's own texture continuously, and it costs almost none of the
         real resolution the model added (measured at amount=0.35: sky grain
         12.6% -> 35.2%, silhouette overshoot 0.0768 -> 0.0567, fine-detail
         fidelity r=0.814 -> 0.878, while resolved chart detail only moves
         91.3% -> 89.6%).
    What: Both arrays must be the same (H, W, 3) float32 [0, 1] shape —
          plain_rgb is the UNSHARPENED Lanczos upscale of the same source
          (see _plain_upscale), never _build_faithful_layer's sharpened
          variant. Returns enhanced_rgb * (1 - amount) + plain_rgb * amount,
          clipped to [0, 1]. amount <= 0.0 is a fast-path exact no-op
          (returns a copy of enhanced_rgb); amount is clamped at 1.0. Raises
          ValueError when the shapes differ or either is not (H, W, 3).
    Test: See tests/test_develop_upscale.py — amount=0.0 returns enhanced_rgb
          exactly; amount=1.0 returns plain_rgb; amount=0.5 is the midpoint;
          a shape mismatch raises ValueError; and, end to end on a realistic
          grainy fixture, a nonzero amount measurably restores flat-region
          grain the enhance stage removed.
    """
    if enhanced_rgb.shape != plain_rgb.shape:
        raise ValueError(
            "blend_source_detail: enhanced_rgb and plain_rgb must be the same "
            f"shape — got {enhanced_rgb.shape} vs {plain_rgb.shape}."
        )
    if enhanced_rgb.ndim != 3 or enhanced_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB arrays, got shape {enhanced_rgb.shape}")

    if amount <= 0.0:
        return enhanced_rgb.astype(np.float32, copy=True)

    weight = min(1.0, float(amount))
    blended: npt.NDArray[np.float32] = np.clip(
        enhanced_rgb * (1.0 - weight) + plain_rgb * weight, 0.0, 1.0
    ).astype(np.float32)
    return blended


def _parse_resolution(resolution: str) -> Any:
    """Parse a "<int>" pixel resolution or "<number>x" scale-factor string.

    Why: SeedVR2.generate_image's `resolution` kwarg accepts either a plain
         int (target shortest-edge pixels) or an mflux ScaleFactor (a
         multiplier on the source's own dimensions, e.g. "2x"). DevelopSpec
         keeps this knob as a plain string (upscale_resolution) so it is
         trivially JSON-serialisable across the API/CLI/UI boundary; parsing
         into mflux's actual union type is this bridge's job alone, done here
         (not in DevelopSpec) to keep pipeline.py free of any mflux import.
    What: Returns int(resolution) when it parses as a bare integer.
          Otherwise delegates to mflux.utils.scale_factor.ScaleFactor.parse
          (lazy-imported), which accepts "2x", "1.5x", etc. and raises
          ValueError on anything else. DevelopSpec's own field_validator
          (see pipeline.py) already rejects malformed strings before this
          function ever runs, but this function re-validates independently so
          it is safe to call directly (e.g. from tests or a future caller).
    Test: _parse_resolution("768") == 768 (bare int, not a ScaleFactor).
          _parse_resolution("2x") is a ScaleFactor with value == 2.
          _parse_resolution("bogus") raises ValueError.
    """
    text = resolution.strip()
    try:
        return int(text)
    except ValueError:
        pass

    from mflux.utils.scale_factor import ScaleFactor  # noqa: PLC0415

    return ScaleFactor.parse(text)


def _predicted_output_long_edge(width: int, height: int, resolution: Any) -> float:
    """Predict SeedVR2's output long-edge (px) for a (width, height) source.

    Why: apply_seedvr2_upscale's resolution cap needs to know, BEFORE calling
         the model, whether the output it is about to produce will exceed
         the configured ai_enhance_max_long_edge — this mirrors mflux's own
         SeedVR2Util.preprocess_image sizing math (short-edge target -> a
         uniform scale factor applied to both dimensions) closely enough for
         that prediction, without importing SeedVR2Util itself.
    What: resolution is either a bare int (an absolute short-edge pixel
          target, applied regardless of source size) or an mflux ScaleFactor
          (duck-typed via a `.value` attribute — a multiplier on the
          source's own short edge, e.g. 2.0 for "2x"). Computes
          target_res = resolution if isinstance(resolution, int) else
          resolution.value * min(width, height); scale =
          target_res / min(width, height); returns scale * max(width,
          height). Returns 0.0 when width or height is <= 0 (degenerate
          input — never actually reached in production, but keeps this
          function total).
    Test: A square 1000x1000 source with resolution=2 (ScaleFactor-like,
          value=2) predicts 2000.0. A 1000x2000 source with a bare int
          resolution=500 predicts 500 * (2000/1000) = 1000.0 — independent
          of the source's absolute pixel count, only its aspect ratio
          (mirrors SeedVR2's own short-edge-target behaviour). width=0
          returns 0.0.
    """
    if width <= 0 or height <= 0:
        return 0.0
    short_edge = min(width, height)
    long_edge = max(width, height)
    target_res = (
        float(resolution) if isinstance(resolution, int) else float(resolution.value) * short_edge
    )
    scale = target_res / short_edge
    return scale * long_edge


def _capped_dispatch_plan(
    width: int, height: int, resolution: Any, max_long_edge: int
) -> tuple[tuple[int, int] | None, Any]:
    """Plan how to hold SeedVR2's output long edge to max_long_edge: which
    source dims to feed it (None = the source untouched) and at what resolution.

    Why: SeedVR2's cost is a function of its OUTPUT size alone — mflux's
         SeedVR2Util.preprocess_image resizes the input to the output
         dimensions before diffusion, and every downstream text-guard
         box-blur pass runs at the output size too. So the cap only ever
         needed to bound the OUTPUT. #119: the previous plan bounded it by
         shrinking the SOURCE at the requested scale factor, which cost real
         detail for nothing — a 6000x4000 source at "2x" under a 4096 cap was
         Lanczos-downscaled to 2048x1365 and then diffusion-upscaled back to
         4096x2730, so the model never saw more than a third of the source's
         linear resolution and the final image was BELOW the source's own.
         Reducing the SCALE FACTOR first, and downscaling the source only
         when the source itself is larger than the capped output, produces
         the same output dimensions (identical diffusion tensor, identical
         runtime and memory) from up to 2x more real source detail. It also
         fixes the cap outright for a bare-int `resolution`: an absolute
         short-edge target ignores the source's size, so shrinking the source
         did not reduce the output at all — the cap was a pure no-op that
         still destroyed detail.
    What: max_long_edge <= 0 (uncapped), a degenerate source, or a predicted
          output already within budget all return (None, resolution) — the
          source and the caller's resolution both untouched, so the common
          small-source and already-bounded bare-int cases (e.g. the "fast"
          quality preset's "1024") cost nothing. Otherwise the output long
          edge is pinned to max_long_edge and:
          (a) when the SOURCE's own long edge exceeds max_long_edge, the
              source is Lanczos-downscalable to (width, height) scaled by
              max_long_edge / source_long_edge (each dim floored to 2px) —
              returned as the first element;
          (b) the returned resolution is the bare-int SHORT-EDGE pixel target
              that lands the (possibly downscaled) source's long edge exactly
              on max_long_edge: int(max_long_edge * short / long), at least 1.
          A bare int is returned (never a ScaleFactor) so this stays pure
          arithmetic with no mflux import — SeedVR2.generate_image accepts
          either.
    Test: A 3000x2000 source at "2x" under a 4096 cap returns (None, 2730) —
          the source is NOT downscaled and the effective scale drops to
          ~1.365x, versus the old plan's 2048x1365 downscale. A 6000x4000
          source under the same cap downscales the source to a 4096 long edge
          and returns an effective ~1x. A bare-int resolution whose predicted
          output exceeds the cap (e.g. 4000 on a 3000x2000 source) is now
          actually bounded. max_long_edge=0, a small source, and the "fast"
          preset's 1024 on a 9000x6000 source all return (None, resolution).
    """
    if max_long_edge <= 0:
        return None, resolution
    predicted = _predicted_output_long_edge(width, height, resolution)
    if predicted <= 0 or predicted <= max_long_edge:
        return None, resolution

    capped_dims: tuple[int, int] | None = None
    if max(width, height) > max_long_edge:
        scale_down = max_long_edge / max(width, height)
        new_width = max(2, int(width * scale_down))
        new_height = max(2, int(height * scale_down))
        if new_width < width or new_height < height:
            capped_dims = (new_width, new_height)
            width, height = new_width, new_height

    short_edge, long_edge = min(width, height), max(width, height)
    target = max(1, int(max_long_edge * short_edge / long_edge))
    return capped_dims, target


def apply_seedvr2_upscale(
    image_path: Path,
    *,
    resolution: str,
    softness: float,
    config: AppConfig,
    seed: int | None = None,
    progress_cb: StepProgressCallback | None = None,
    text_guard: bool = True,
    text_guard_strength: float = 1.0,
    source_blend: float = 0.0,
    generator_cache: SeedVR2CacheProtocol | None = None,
    on_cap_event: Callable[[str], None] | None = None,
    settings: Settings | None = None,
) -> ImageResult:
    """Upscale image_path via mflux's SeedVR2-3B faithful diffusion upscaler.

    Why: Bridges the RAW-develop pipeline's "faithful" ai_enhance mode to
         mflux's SeedVR2 model without forcing it through the t2i/edit
         GenerationRequest machinery (see module docstring) — the render
         lock, memory-limit setup, and scratch-file convention are still
         shared with every other generative bridge so develop's behaviour
         (single in-flight MLX model, RSS watchdog, scratch cleanup) stays
         uniform regardless of which bridge ran. text_guard is ON by default
         because SeedVR2 has no concept of glyphs and can mangle small
         text/fine lines even in an otherwise-faithful upscale (see module
         docstring) — a caller that wants raw, unguarded SeedVR2 output must
         opt out explicitly.
    What: Lazily imports ModelConfig and SeedVR2 (never at module import
          time — keeps `xflux photo develop --help` and offline tests fast).
          Resolves a random seed when seed is None (mirrors
          MFluxImageGenerator.generate()'s own `seed or random...` pattern,
          careful to preserve an explicit seed=0). Applies MLX memory limits
          via _ensure_mlx_configured (idempotent, once per process) and
          acquires config's render_lock for the model construction AND the
          generate_image call — SeedVR2 loads ~11.5 GB of weights into
          unified memory exactly like every other mflux model, so it must
          never run concurrently with another render. resolution is parsed
          via _parse_resolution into mflux's int | ScaleFactor union.
          progress_cb, when provided, is registered on the model's
          CallbackRegistry via the SAME _register_progress_callback /
          _StepProgressCallback machinery MFluxImageGenerator uses (SeedVR2
          is an nn.Module with an identical `.callbacks.register(...)`
          in-loop callback protocol) — SeedVR2 runs a single diffusion step,
          so the callback fires once with (fraction=1.0, step=1, total=1);
          callers needing an earlier "starting" marker emit their own
          "enhance_load" stage before calling this function (see
          xgen.develop.pipeline.run_develop).

          When text_guard is True (the default), the SeedVR2 result's own
          image (result.image — always a real PIL Image in production) is
          converted to a float32 [0, 1] array, image_path is re-opened and
          Lanczos+unsharp-resized to the SAME size via _build_faithful_layer,
          and blend_preserve_detail composites the two before the blended
          array is saved as the output PNG — text_guard_strength (0..1,
          default 1.0) is forwarded verbatim as blend_preserve_detail's
          `strength`. source_blend (0..1, default 0.0 here; the develop
          pipeline supplies its own policy default via
          DevelopSpec.ai_enhance_blend) then pulls the WHOLE frame back
          toward an unsharpened Lanczos upscale of the same input via
          blend_source_detail — the dial that answers SeedVR2's measured
          grain-stripping and edge over-sharpening, which the guard's own
          sharpened reference layer cannot. When text_guard is False AND
          source_blend is 0.0, the raw SeedVR2 result is saved unchanged via
          result.save() (the pre-guard behaviour, and the ONLY path exercised
          when result.image is not array-convertible, e.g. a test stub) — so
          no extra PIL round-trip/compute happens for callers who opt out of
          both.

          The result is saved to a fresh PNG under
          config.get_develop_scratch_dir() (an intermediate for the develop
          pipeline, not a final user-facing output — same convention as
          apply_removal/apply_img2img_enhance) and returned as an ImageResult
          whose width/height are the ACTUAL (upscaled) output dimensions, not
          image_path's — callers must not assume they match.

          Default output-resolution cap: before dispatching to SeedVR2, reads
          settings_store.Settings.ai_enhance_max_long_edge (default 4096px,
          0 = uncapped) from the injected `settings` snapshot when the caller
          supplies one (xgen.develop.pipeline.run_develop forwards the SAME
          Settings it already resolved, so the disk is read at most once per
          develop run instead of a second independent time here), falling back
          to a fresh SettingsStore(path=config.get_settings_path()).get() when
          settings is None (the offline/direct-call default) — and,
          when the source's PREDICTED SeedVR2 output long edge (see
          _predicted_output_long_edge) would exceed that cap, dispatches at a
          LOWER resolution that lands the output on the cap, Lanczos-
          downscaling the source to a scratch PNG only when the source's own
          long edge exceeds the cap (see _capped_dispatch_plan) — SeedVR2 (and,
          when text_guard is True, the faithful layer) then runs against THAT
          capped copy instead of image_path. This composes with
          the "fast"/"balanced" quality presets' own SeedVR2 resolution cap
          (xgen.develop.pipeline.QUALITY_PRESETS) automatically: whichever
          cap yields the smaller predicted output wins, since a bare-int
          `resolution` (e.g. "fast"'s "1024") already bounds the output
          independent of source size and is left untouched when its own
          predicted output is already under budget. A source already within
          budget is never touched. The returned ImageResult.path is still a
          scratch PNG under config.get_develop_scratch_dir(); only the input
          and target resolution fed to SeedVR2 change. Whenever the cap
          actually triggers, a one-line summary is emitted via logger.debug AND,
          when on_cap_event is provided, via on_cap_event(text) — the latter
          is how xgen.develop.pipeline.run_develop surfaces the event into
          its own per-run _DevelopDebugLog (via dbg.note), since the stdlib
          logger is silent by default and that debug log is the mechanism a
          user actually enables. on_cap_event is a no-op hook (None) unless
          a caller passes one; when the cap does not trigger, it is never
          called.
    Test: See module docstring.
    """
    try:
        from mflux.models.common.config.model_config import (  # noqa: PLC0415
            ModelConfig,
        )
        from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "mflux is required for SeedVR2 faithful upscaling. "
            "Install it with: uv sync  (needs Apple Silicon / MLX)"
        ) from exc

    # P0 perf hotfix: mflux's SeedVR2Util._hist_match hangs (16+ min) on a
    # pathological O(N log N) double-argsort permutation-inverse — see
    # xgen.develop._mflux_patches for the full rationale. Idempotent,
    # best-effort (never raises); safe to call unconditionally here.
    _patch_mflux_hist_match()

    resolved_resolution = _parse_resolution(resolution)
    # Preserve seed=0 — `seed or random...` would treat 0 as falsy.
    seed_value: int = seed if seed is not None else random.randint(0, 2**32 - 1)

    _ensure_mlx_configured(config)

    scratch_dir = config.get_develop_scratch_dir()
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Default output-resolution cap (settings_store.Settings.
    # ai_enhance_max_long_edge) — see this function's Why/What note above.
    # Bounds SeedVR2's predicted output long edge (and therefore the
    # diffusion tensor AND every downstream text-guard box-blur pass) to a
    # practical size, composing with the quality preset's own SeedVR2
    # resolution cap by taking whichever yields the smaller predicted
    # output.
    resolved_settings = (
        settings if settings is not None else SettingsStore(path=config.get_settings_path()).get()
    )
    max_long_edge = resolved_settings.ai_enhance_max_long_edge
    render_image_path = image_path
    with Image.open(image_path) as probe:
        source_width, source_height = probe.size
    capped_dims, dispatch_resolution = _capped_dispatch_plan(
        source_width, source_height, resolved_resolution, max_long_edge
    )
    if dispatch_resolution is not resolved_resolution:
        predicted = _predicted_output_long_edge(source_width, source_height, resolved_resolution)
        capped_source = (
            f"{capped_dims[0]}x{capped_dims[1]}" if capped_dims is not None else "unchanged"
        )
        logger.debug(
            "apply_seedvr2_upscale: capping output to %dpx for "
            "ai_enhance_max_long_edge=%d — source %dx%d -> %s, resolution %r -> %r "
            "(uncapped prediction %.0f)",
            max_long_edge,
            max_long_edge,
            source_width,
            source_height,
            capped_source,
            resolution,
            dispatch_resolution,
            predicted,
        )
        if on_cap_event is not None:
            on_cap_event(
                f"ai_enhance_cap: source {source_width}x{source_height} -> "
                f"{capped_source} (max_long_edge={max_long_edge}, "
                f"resolution={resolution!r}->{dispatch_resolution!r}, "
                f"predicted_output={predicted:.0f})"
            )
    if capped_dims is not None:
        capped_width, capped_height = capped_dims
        capped_path = (
            scratch_dir / f"{image_path.stem}_seedvr2src_{capped_width}x{capped_height}.png"
        )
        with Image.open(image_path) as src:
            # honor EXIF Orientation; no-op if absent
            # #115: bind to a new name — exif_transpose always returns a plain
            # Image (a copy when there is no transposition), never the ImageFile
            # Image.open yields, so rebinding `src` would mistype it.
            oriented = ImageOps.exif_transpose(src)
            oriented.convert("RGB").resize(
                (capped_width, capped_height), Image.Resampling.LANCZOS
            ).save(capped_path)
        render_image_path = capped_path

    with render_lock(config):
        if generator_cache is not None:
            model = generator_cache.get_seedvr2(config)
        else:
            model = SeedVR2(quantize=None, model_path=None, model_config=ModelConfig.seedvr2_3b())
        _register_progress_callback(model, progress_cb)
        result = model.generate_image(
            seed=seed_value,
            image_path=str(render_image_path),
            resolution=dispatch_resolution,
            softness=softness,
        )

    stem = _build_output_stem(image_path.stem, SEEDVR2_MODEL_NAME, seed_value, _default_now_tag)
    out_path = scratch_dir / f"{stem}.png"
    width, height = result.image.size

    if text_guard or source_blend > 0.0:
        seedvr2_rgb = (np.asarray(result.image.convert("RGB"), dtype=np.float32) / 255.0).astype(
            np.float32
        )
        with Image.open(render_image_path) as src_img:
            # honor EXIF Orientation; no-op if absent
            # #115: see the _seedvr2src cap block above — exif_transpose returns a
            # plain Image, so it gets its own name rather than rebinding src_img.
            oriented_src = ImageOps.exif_transpose(src_img)
            source_rgb = (np.asarray(oriented_src.convert("RGB"), dtype=np.float32) / 255.0).astype(
                np.float32
            )
        blended = seedvr2_rgb
        if text_guard:
            faithful = _build_faithful_layer(source_rgb, width, height)
            blended = blend_preserve_detail(blended, faithful, strength=text_guard_strength)
        if source_blend > 0.0:
            # #119: pull the whole frame back toward the UNSHARPENED upscale —
            # SeedVR2 strips flat-region grain and over-sharpens edges, and the
            # guard's own reference layer is sharpened, so it cannot undo that.
            blended = blend_source_detail(
                blended, _plain_upscale(source_rgb, width, height), amount=source_blend
            )
        blended_uint8 = np.clip(blended * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(blended_uint8, mode="RGB").save(str(out_path))
    else:
        result.save(str(out_path))

    return ImageResult(
        path=out_path,
        prompt="",
        seed=seed_value,
        model=SEEDVR2_MODEL_NAME,
        steps=1,
        guidance=1.0,
        width=width,
        height=height,
    )
