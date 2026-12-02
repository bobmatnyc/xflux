"""Deterministic image-adjustment primitives for the RAW develop pipeline.

Why: Crop, white balance, dehaze, and sharpen are the four foundational
     "develop" operations photographers expect before any creative retouching.
     Implementing them as pure numpy/Pillow functions (no OpenCV — keeps the
     dependency surface small and fully offline-testable) lets the develop CLI
     sub-app (a later step) compose them without any hidden state or I/O. The
     five "lens upgrade" ops (reduce_chromatic_aberration, local_contrast,
     tone_curve, vibrance, acutance) extend the same primitives with a
     deterministic, "expensive lens" look — still pure numpy/Pillow, no
     OpenCV, no ML models.
What: All functions operate on RGBArray — an (H, W, 3) float32 array scaled to
      [0, 1] — and return a new RGBArray of the same convention. Internally,
      operations that need Pillow filters (dehaze's/local_contrast's
      MinFilter-based dark-channel estimation, unsharp_mask) round-trip
      through uint8 PIL images and back; this loses sub-1/255 precision but
      is appropriate for these approximate, photographic-adjustment
      heuristics. dehaze()'s and local_contrast()'s edge-aware guided-filter
      low-pass (_guided_filter_plane) instead uses a pure-numpy,
      full-float-precision box filter (_box_filter_unbounded) for its
      internal statistics, since those are not bounded to [0, 1] in general.
      Every strength-scaled op is a no-op (returns a copy of the input) at
      strength <= 0.0.
Test: See tests/test_develop_ops.py — synthetic small arrays exercise crop
      dimensions, white_balance channel-mean shifts, unsharp_mask edge-gradient
      increase, dehaze dark-channel/contrast improvement, and the five lens
      ops' identity-at-zero and directional-effect contracts.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter

#: (H, W, 3) RGB image, float32, values in [0.0, 1.0].
RGBArray = npt.NDArray[np.float32]

#: Lower bound on the refined transmission map in dehaze() — prevents division
#: by near-zero transmission from blowing out recovered pixel values.
_DEHAZE_T0: float = 0.1

#: Fraction of brightest dark-channel pixels sampled to estimate atmospheric
#: light in dehaze() (dark-channel-prior convention: ~top 0.1%).
_DEHAZE_ATMOSPHERE_FRACTION: float = 0.001

#: NOTE on the atmospheric-light estimate above: a highlight-clipping guard
#: (excluding blown pixels from the candidate sample, on the reasoning that a
#: clipped channel reports a false COLOUR and atmospheric light is a colour)
#: was implemented and then REMOVED, because no fixture could be built where
#: it changed the result. The dark-channel prior already resists the case by
#: construction: candidates are ranked by min-over-channels, so an
#: asymmetrically clipped pixel (say R at 1.0 with G/B still in range) scores
#: on its LOWEST channel and loses to genuinely neutral highlights. Measured
#: on a frame with a large R-clipped block competing against a neutral
#: highlight band, the guard moved an untouched midtone region's colour by
#: 1.5e-05. The one real case that motivated it — an estimate of
#: [1.000, 0.850, 0.743] on a sky-dominated frame — was caused by the
#: upstream gray-world auto white balance blowing out R, and is fixed at that
#: source by white_balance()'s Gray-Edge estimator instead.

#: dehaze()'s guided-filter transmission-refinement radius, as a FRACTION of
#: min(H, W) — mirroring _LOCAL_CONTRAST_SIGMA_FRACTION's resolution-relative
#: convention rather than a fixed pixel count.
#:
#: This replaces a fixed `5 * odd_patch` (= 75px at the default patch=15) that
#: did not scale with resolution at all. 75px is 75% of a 100x100 unit-test
#: fixture but only 4.7% of a 2400x1600 photo and 1.9% of a 6000x4000 one, so
#: the transmission map was refined over a progressively NARROWER relative
#: neighbourhood as resolution rose. At photo resolution that leaves a narrow,
#: crisply-bounded band of mis-estimated transmission hugging a high-contrast
#: silhouette — the visible bright rim reported around a dark subject against
#: bright sky. (The guided filter is edge-AWARE but not edge-perfect: within
#: its window the transmission estimate still blends across an extreme
#: luminance boundary; a wider relative window pushes that blend out into a
#: gradual, imperceptible falloff instead of a discrete outline.)
#:
#: Measured on a 2400x1600 dark-subject-on-bright-sky fixture, peak luma
#: excess in the near-edge sky band above that image's own far-field sky
#: level, at the configured default strength=0.35 (the source fixture's own
#: baseline is +0.0089):
#:      radius  10px (0.6%) -> +0.0654      radius 120px ( 7.5%) -> +0.0176
#:      radius  25px (1.6%) -> +0.0461      radius 200px (12.5%) -> +0.0144
#:      radius  50px (3.1%) -> +0.0319      radius 320px (20.0%) -> +0.0096
#:      radius  75px (4.7%) -> +0.0246      radius 480px (30.0%) -> +0.0086
#:            (^ the old fixed value)
#: The rim falls monotonically with relative radius and reaches the fixture's
#: own baseline at ~20%, which is what this fraction selects. A wide radius is
#: also the physically correct choice: haze is a smoothly-varying atmospheric
#: veil, so its transmission map genuinely has almost no high-frequency
#: content — and _box_filter_unbounded is an integral-image filter, so cost is
#: O(H*W) regardless of radius. This is NOT a reintroduction of the #69
#: min/max clamp (see dehaze()'s docstring): the guided filter stays
#: continuous, so a smooth sky cannot be quilted by it at any radius.
_DEHAZE_GUIDED_RADIUS_FRACTION: float = 0.20

#: Ceiling on the scaled radius above, bounding the edge-padded working
#: buffers _box_filter_unbounded allocates on very large frames (a 6000x4000
#: image would otherwise ask for an 800px pad on every intermediate plane).
#: Still far wider, in relative terms, than the fixed 75px it replaces.
#:
#: The FLOOR is not a constant: it stays the old `5 * odd_patch` expression.
#: That floor is doing a different job from the fraction above, and both are
#: needed. The raw transmission estimate is quantised by a MinFilter over an
#: `odd_patch`-wide window, so the refinement window must span several patch
#: widths just to average that quantisation away — a requirement in ABSOLUTE
#: pixels, tied to the patch, not to the frame. The fraction handles the
#: opposite end: keeping the refinement window from becoming relatively
#: narrow (and so visually crisp) as resolution rises. Taking the larger of
#: the two means this change only ever WIDENS the radius relative to the
#: previous behaviour — small fixtures keep exactly their old 75px window
#: (0.20 * 100px = 20px would be well under the patch floor), while a real
#: photo gets the resolution-scaled one.
_DEHAZE_GUIDED_RADIUS_MAX: int = 400

#: Floor on the per-channel mean edge magnitude below which white_balance()'s
#: auto mode abandons its Gray-Edge estimate and falls back to plain
#: gray-world. See white_balance()'s docstring: Gray-Edge estimates the
#: illuminant from spatial DERIVATIVES, so a frame with no spatial variation
#: at all (a flat synthetic colour field) carries no edge evidence and would
#: yield a meaningless ratio of near-zero numbers. On such a frame there is
#: also no "dominant region vs the rest of the scene" conflict to get wrong —
#: the whole frame IS the one region — so gray-world is both the only
#: available estimator and a safe one. Any real photograph (including a very
#: smooth one: sensor grain alone puts the mean gradient around 4e-3 on a
#: 2400x1600 frame) sits orders of magnitude above this floor.
_AWB_EDGE_FLOOR: float = 1e-4

#: Rec.709 luma weights (R, G, B) used by every lens op that needs a
#: luminance/chroma split (reduce_chromatic_aberration, local_contrast,
#: vibrance's HSV round-trip only uses the value channel, so this is shared
#: by the first two).
_LUMA_WEIGHTS: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)

#: local_contrast()'s low-pass radius as a fraction of min(H, W). Reduced from
#: 0.025 to 0.006 (e.g. ~25px -> ~6px on a 1000px image): the larger radius
#: smeared a 40-60px transition halo into flat sky/background near
#: high-contrast edges and amplified the noise floor there into blotchy
#: low-frequency mottle (measured near-edge mottle at ~15x the surrounding
#: amplitude). The fine-texture clarity boost operates at a much smaller
#: scale than either radius, so shrinking it removes the halo/mottle
#: footprint without weakening the intended midtone-texture effect.
_LOCAL_CONTRAST_SIGMA_FRACTION: float = 0.006

#: local_contrast()'s detail-boost gain — amplifies the (luminance - blurred)
#: detail signal before scaling by strength. Nudged up slightly from the
#: pre-guided-filter value (1.6) because the guided-filter low-pass leaves
#: near-zero detail at strong edges (by design, to kill halos), so a bit more
#: gain is needed on genuine midtone/texture detail to keep similar "punch".
_LOCAL_CONTRAST_GAIN: float = 1.8

#: local_contrast()'s guided-filter edge-preservation threshold (He et al.
#: guided filter epsilon, on the luminance-variance scale in [0, 1]).
#: Governs the a = var / (var + eps) blend weight in _guided_filter_plane:
#: local variance >> eps -> a ~ 1 -> the low-pass reproduces the input almost
#: exactly there (detail ~ 0 -> no halo at strong edges); local variance <<
#: eps -> a ~ 0 -> ordinary box-filter smoothing (detail present -> midtone/
#: texture contrast still gets boosted). Tuned so a strong step edge
#: (variance close to the theoretical max for a [0, 1] plane) is preserved
#: while the fine in-focus texture used in local_contrast's own contrast
#: tests still yields enough detail to raise contrast.
_CLARITY_GUIDED_EPS: float = 0.015

#: dehaze()'s guided-filter transmission-refinement epsilon (He et al. guided
#: filter eps, cross-guided by luminance rather than self-guided — see
#: _guided_filter_plane's `guide` parameter). Governs the same
#: a = cov(guide, plane) / (var(guide) + eps) blend weight as
#: _CLARITY_GUIDED_EPS, but on the transmission map guided by image
#: luminance: where luminance varies strongly (a real scene edge), the
#: refined transmission tracks the raw per-pixel estimate closely (no
#: smoothing across the edge -> no DCP ringing); where luminance is flat
#: (uniform hazy sky/background), it behaves like an ordinary box low-pass
#: (transmission stays smooth, matching how haze actually varies). Measured
#: (see dehaze()'s docstring) to keep step-edge overshoot far below the 0.01
#: test bar while eliminating the min/max clamp's blocking artifact.
_DEHAZE_GUIDED_EPS: float = 1e-4

#: _detail_mask() parameters. The fine radius (fraction of min(H, W)) sets the
#: spatial scale of "detail" measured; the spread multiplier widens the energy
#: map into whole in-focus *regions* (so bokeh stays fully un-enhanced) rather
#: than isolated edges.
_DETAIL_MASK_FINE_FRACTION: float = 0.004
_DETAIL_MASK_SPREAD: float = 4.0

#: Below this saturation, vibrance leaves a pixel alone (ramping in over the
#: next _VIBRANCE_NEUTRAL_RAMP). Prevents boosting near-neutral pixels (pale
#: sky/snow), where a saturation push only amplifies faint colour noise.
_VIBRANCE_NEUTRAL_FLOOR: float = 0.06
_VIBRANCE_NEUTRAL_RAMP: float = 0.12

#: tone_curve()'s fixed sigmoid steepness. strength blends between identity
#: and this fixed-steepness S-curve, so the curve's *shape* is constant and
#: only its *weight* varies — this is what keeps the endpoints exact at every
#: strength while still letting strength read as "how much S-curve".
_TONE_CURVE_STEEPNESS: float = 10.0

#: vibrance()'s protected ("skin-tone") hue band, normalised to [0, 1)
#: (hue degrees / 360). Centred at ~35 degrees (orange/skin), matching the
#: ~20-50 degree band called out in the design.
_VIBRANCE_SKIN_HUE_CENTER: float = 35.0 / 360.0
_VIBRANCE_SKIN_HUE_SIGMA: float = 12.0 / 360.0

#: Maximum fraction by which vibrance's saturation boost is attenuated inside
#: the skin-tone hue band (1.0 would fully cancel the boost there).
_VIBRANCE_SKIN_ATTENUATION: float = 0.6

#: acutance()'s radius/amount-scale — deliberately smaller-radius, more
#: conservatively scaled than the user-facing sharpen() control so the two
#: read as distinct effects (micro-contrast vs general sharpening).
_ACUTANCE_RADIUS: float = 1.0
_ACUTANCE_AMOUNT_SCALE: float = 0.6

#: acutance()'s unsharp_mask threshold (normalised [0, 1] pixel-delta floor
#: below which UnsharpMask leaves a pixel alone). A small nonzero floor
#: prevents acutance from sharpening flat/low-amplitude regions (residual
#: sensor noise, near-uniform sky), which is where the small-radius unsharp
#: pass otherwise produces the most visible fine haloing/grain. Does not
#: change unsharp_mask()'s or sharpen()'s own public default (0.0).
_ACUTANCE_THRESHOLD: float = 0.025

#: sharpen_detail()'s unsharp_mask threshold — same role as _ACUTANCE_THRESHOLD
#: (a small nonzero pixel-delta floor below which UnsharpMask leaves a pixel
#: alone), applied to the pipeline's final user-facing sharpen step so it does
#: not amplify residual sensor noise/grain in flat regions. Does not change
#: unsharp_mask()'s own public default (0.0).
_SHARPEN_THRESHOLD: float = 0.02

#: sharpen_detail()'s unsharp radius — narrower than the legacy 2.0px default
#: used by a bare unsharp_mask() call, so any residual overshoot ring that
#: survives the detail-mask gate and local-extrema clamp below is confined to
#: fewer pixels.
_SHARPEN_RADIUS: float = 1.5

#: sharpen_detail()'s local min/max clamp window, in pixels (forced odd).
#: Neither a nonzero threshold nor the _detail_mask gate bounds the overshoot
#: *at* a strong edge itself (a large-amplitude step is both above the
#: threshold and squarely inside the detail mask, since that is exactly where
#: "detail" is) — clamping the sharpened result to the ORIGINAL image's own
#: local [min, max] envelope over this window is what actually eliminates the
#: halo, regardless of edge contrast: a genuine halo is, by definition, a
#: value the original image never had in that neighbourhood.
_SHARPEN_CLAMP_WINDOW: int = 5

#: sharpen_detail()'s clamp epsilon — widens the local [min, max] envelope
#: above by a small fixed margin on both sides before clipping. A zero-margin
#: clamp (the envelope alone) is tight enough to also flatten genuine
#: fine-texture micro-contrast wherever a 5px window already spans nearly its
#: full local range (which is common for fine, high-frequency texture, not
#: just silhouette edges) — read as an unwanted "hazy/soft" look. Once
#: acutance() is itself halo-safe at its source (_ACUTANCE_CLAMP_WINDOW
#: below), this final clamp no longer needs to single-handedly absorb
#: acutance's overshoot, so a small epsilon margin can be restored here:
#: measured externally, eps=0.012 recovers meaningful fine-texture gain while
#: a hard step-edge's overshoot stays ~0.011 — bounded, and far below the
#: ~0.05 legacy (unclamped) halo level the regression test guards against.
_SHARPEN_CLAMP_EPSILON: float = 0.012

#: acutance()'s local min/max clamp window, in pixels (forced odd) — same
#: role and mechanism as _SHARPEN_CLAMP_WINDOW (see there for the full
#: rationale), applied at acutance's own source instead of only at the
#: pipeline's final sharpen step. acutance runs immediately before
#: sharpen_detail() in the develop pipeline, so an unclamped acutance halo is
#: already baked into the array sharpen_detail()'s own clamp measures
#: against — clamping here is what actually prevents that.
_ACUTANCE_CLAMP_WINDOW: int = 5

#: apply_depth_of_field()'s default cap on Gaussian blur radius (pixels) at
#: the most out-of-focus depth. Large enough to read as a genuine "creamy"
#: background blur on typical develop-pipeline image sizes, small enough
#: that _DOF_NUM_LEVELS discrete Gaussian passes stay fast (PIL's
#: GaussianBlur cost does not blow up with radius the way a naive
#: convolution would, but very large radii still cost more).
_DOF_MAX_BLUR_PX_DEFAULT: int = 24

#: Number of discrete Gaussian blur levels apply_depth_of_field() precomputes
#: (radii linearly spaced from 0 .. max_blur_px) before interpolating
#: per-pixel between the two bracketing levels. More levels -> smoother
#: blur-magnitude gradation at the cost of one extra Gaussian pass (x4
#: planes: the background-weight normalizer plus 3 colour channels) per
#: level; 6 was plenty smooth in practice against a synthetic depth ramp.
_DOF_NUM_LEVELS: int = 6

#: Floor added to the background-weight normalizer in
#: _depth_extended_blur — guards the weighted-blur division against a
#: near-zero denominator (deep inside a uniformly in-focus foreground region,
#: far from any background pixel within the kernel radius) without ever
#: producing NaN/inf; see _depth_extended_blur's docstring for why the
#: resulting (semantically meaningless) value there is always suppressed to
#: negligible influence in the final per-pixel blend regardless.
_DOF_WEIGHT_EPSILON: float = 1e-6


def _to_uint8_plane(plane: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """Scale a single-channel float32 [0, 1] plane to a uint8 [0, 255] array.

    Why: Pillow's MinFilter/BoxBlur/UnsharpMask filters operate on integer
         pixel modes ("L"/"RGB"), not float arrays — this is the shared
         conversion point for every Pillow-backed helper below.
    What: Clips to [0, 1], multiplies by 255, and casts to uint8.
    Test: _to_uint8_plane(np.array([[0.0, 0.5, 1.0]], np.float32)) equals
          [[0, 128 or 127, 255]] (rounding-dependent, always in-range).
    """
    plane_uint8: npt.NDArray[np.uint8] = np.clip(plane * 255.0, 0.0, 255.0).astype(np.uint8)
    return plane_uint8


def _rank_extreme_filter(
    plane: npt.NDArray[np.float32], size: int, *, use_min: bool
) -> npt.NDArray[np.float32]:
    """Shared O(H*W*size) separable local min/max filter (see callers below).

    Why: Pillow's ImageFilter.MinFilter/MaxFilter is implemented as a generic
         RankFilter that, per output pixel, gathers all size*size window
         values and SORTS them to pick out the extreme (rank 0 or rank
         size*size - 1) — O(H*W*size^2*log(size^2)) overall. For dehaze()'s
         two full-resolution MinFilter passes (dark channel + transmission),
         this dominates total runtime and scales catastrophically with patch
         size and image resolution: measured ~9s per pass at 12MP/size=15,
         and worse than quadratic growth in size (~15s at size=41 on the same
         image) — the P0 hang. A local min or max does not need a sort: this
         computes the exact same value via a separable two-pass sliding-
         window reduction (horizontal pass, then vertical pass on the
         horizontal result — mathematically exact for min/max over a
         rectangular window, unlike a box/mean filter) using
         numpy.lib.stride_tricks.sliding_window_view, which is O(size) per
         pixel per pass instead of O(size^2*log(size^2)) — measured ~90x
         faster (9.18s -> 0.10s) at 12MP/size=15, and verified bit-identical
         to the old PIL-backed output (same uint8 quantisation, same
         edge-replicate padding) across randomised shapes/sizes.
    What: Forces size odd, quantises plane to uint8 exactly as the old
          PIL-backed implementation did (_to_uint8_plane), edge-pads by
          size//2, takes a sliding min/max along axis=1 then axis=0, and
          rescales back to float32 [0, 1].
    Test: See _min_filter/_max_filter's own Test notes — both are thin
          wrappers over this function. tests/test_develop_ops.py additionally
          verifies _min_filter/_max_filter output is bit-identical to a
          reference PIL ImageFilter.MinFilter/MaxFilter computation.
    """
    odd_size = size if size % 2 == 1 else size + 1
    half = odd_size // 2
    padded = np.pad(_to_uint8_plane(plane), half, mode="edge")
    reduce_fn = np.min if use_min else np.max
    horizontal = reduce_fn(sliding_window_view(padded, odd_size, axis=1), axis=-1)
    vertical = reduce_fn(sliding_window_view(horizontal, odd_size, axis=0), axis=-1)
    result: npt.NDArray[np.float32] = vertical.astype(np.float32) / 255.0
    return result


def _min_filter(plane: npt.NDArray[np.float32], size: int) -> npt.NDArray[np.float32]:
    """Apply a local-minimum filter to a single-channel float32 [0, 1] plane.

    Why: The dark-channel prior (Xu, He et al.) requires the minimum pixel
         value within a local patch. See _rank_extreme_filter's Why for why
         this is a separable numpy sliding-window reduction rather than
         Pillow's ImageFilter.MinFilter (a sort-based RankFilter that is
         catastrophically slow at real photo resolutions).
    What: Delegates to _rank_extreme_filter(plane, size, use_min=True) (size
          forced odd, as the old Pillow-backed behaviour required).
    Test: A plane of all 1.0 stays all 1.0. A plane with a single 0.0 pixel
          in the centre produces a filtered plane where a size-3 neighbourhood
          around that pixel drops toward 0.0. Bit-identical to
          PIL ImageFilter.MinFilter's output (regression test).
    """
    return _rank_extreme_filter(plane, size, use_min=True)


def _max_filter(plane: npt.NDArray[np.float32], size: int) -> npt.NDArray[np.float32]:
    """Apply a local-maximum filter to a single-channel float32 [0, 1] plane.

    Why: sharpen_detail()'s halo clamp needs the local *maximum* of the
         ORIGINAL (pre-sharpen) image around each pixel — paired with
         _min_filter's local minimum — to bound the sharpened result to the
         original image's own local envelope, which is what actually
         eliminates unsharp-mask overshoot ("halo") at a strong edge. See
         _rank_extreme_filter's Why for why this is a separable numpy
         sliding-window reduction rather than Pillow's ImageFilter.MaxFilter.
    What: Delegates to _rank_extreme_filter(plane, size, use_min=False) (size
          forced odd, as the old Pillow-backed behaviour required).
    Test: A plane of all 0.0 stays all 0.0. A plane with a single 1.0 pixel
          in the centre produces a filtered plane where a size-3 neighbourhood
          around that pixel rises toward 1.0. Bit-identical to
          PIL ImageFilter.MaxFilter's output (regression test).
    """
    return _rank_extreme_filter(plane, size, use_min=False)


def _box_filter_unbounded(plane: npt.NDArray[np.float32], radius: int) -> npt.NDArray[np.float32]:
    """Box-blur a float32 plane of ARBITRARY range (no [0, 1] assumption).

    Why: _guided_filter_plane's internal statistics (covariance, variance,
         and the resulting regression coefficients `a`/`b`) are not bounded
         to [0, 1] in general — in particular, in the cross-guided case
         (guide != plane), the covariance can be negative and the slope `a`
         can be negative or exceed 1.0. Every other Pillow-backed filter in
         this module (_min_filter, _max_filter, _gaussian_blur_plane) round-
         trips through an 8-bit "L" PIL image via _to_uint8_plane, which
         CLIPS to [0, 1] before scaling to uint8 — silently zeroing out
         negative values (and flattening anything above 1.0). Reusing that
         approach for `a`/`b` would corrupt exactly the regression
         coefficients the guided filter depends on. This is a pure-numpy
         integral-image (summed-area-table) box filter with no such range
         assumption, dependency-free (no scipy/OpenCV), used only for
         _guided_filter_plane's internal, possibly-unbounded intermediate
         planes.
    What: Pads `plane` by `radius` on each side using edge replication
          (matching PIL's BoxBlur edge behaviour), builds a summed-area table
          via a double cumulative sum, and reads off each pixel's
          (2*radius+1)^2-window mean via four integral-image lookups — O(H*W)
          regardless of radius. radius <= 0 returns a copy of `plane`.
    Test: A constant plane is returned unchanged (exactly, no quantisation).
          A plane containing negative values is box-filtered without those
          values being clipped to zero (mean of [-1.0, 1.0, -1.0, 1.0, ...]
          over a window stays near 0.0, not near 0.5 as a clip-to-[0,1]
          filter would produce).
    """
    if radius <= 0:
        return plane.copy()

    padded = np.pad(plane.astype(np.float64), radius, mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")

    height, width = plane.shape
    window = 2 * radius + 1
    total = (
        integral[window : window + height, window : window + width]
        - integral[0:height, window : window + width]
        - integral[window : window + height, 0:width]
        + integral[0:height, 0:width]
    )
    result: npt.NDArray[np.float32] = (total / float(window * window)).astype(np.float32)
    return result


def _gaussian_blur_plane(plane: npt.NDArray[np.float32], radius: float) -> npt.NDArray[np.float32]:
    """Apply a Gaussian blur to a single-channel float32 [0, 1] plane.

    Why: local_contrast()'s "clarity" effect needs a large-radius low-pass of
         the luminance channel to isolate midtone detail from fine texture —
         Pillow's GaussianBlur provides this without pulling in scipy/OpenCV.
    What: Round-trips the plane through an 8-bit "L" PIL image, applies
          ImageFilter.GaussianBlur(radius) (radius floored to 0.5 to avoid a
          degenerate no-op blur), and returns the result as float32 in [0, 1].
    Test: A constant plane is unchanged (within uint8 rounding) after
          blurring. A single bright pixel on a dark plane spreads to its
          neighbours.
    """
    safe_radius = max(radius, 0.5)
    pil_img = Image.fromarray(_to_uint8_plane(plane), mode="L")
    filtered = pil_img.filter(ImageFilter.GaussianBlur(safe_radius))
    return np.asarray(filtered, dtype=np.float32) / 255.0


def _guided_filter_plane(
    plane: npt.NDArray[np.float32],
    radius: float,
    eps: float,
    guide: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float32]:
    """Edge-preserving low-pass via the guided filter (He et al.).

    Why: local_contrast()'s "clarity" low-pass used to be a plain large-radius
         Gaussian blur, and detail = luminance - blur(luminance) is exactly an
         unsharp mask — which overshoots at strong edges by construction,
         producing visible bright/dark halos. A guided filter with the plane
         as its own guide ("self-guided", the default when `guide` is None)
         is an edge-aware low-pass instead: where local variance is high (a
         real edge), it reproduces the input almost exactly (so the resulting
         detail is ~0 there -> no halo); where local variance is low
         (flat/gently-textured regions), it behaves like an ordinary box
         low-pass (so detail is still present -> midtone/texture contrast is
         still boosted). dehaze()'s transmission refinement needs the general,
         CROSS-guided case instead: the plane being filtered (the raw
         transmission estimate) is not itself a reliable edge signal (it is
         derived from a MinFilter over the dark channel, which is noisy and
         patch-quantised), so it is guided by the image's own luminance
         instead — an independent, sharper edge signal. Passing `guide`
         explicitly selects this cross-guided mode; omitting it preserves the
         exact original self-guided behaviour.
    What: Implements the general closed-form guided filter:
              mean_I = box(guide, r); mean_p = box(plane, r)
              cov_Ip = box(guide*plane, r) - mean_I*mean_p
              var_I  = box(guide*guide, r) - mean_I^2
              a = cov_Ip / (var_I + eps); b = mean_p - a*mean_I
              q = box(a, r)*guide + box(b, r)
          When `guide` is None, it defaults to `plane`, which makes
          cov_Ip == var_I and collapses this to exactly the original
          self-guided closed form:
              mean_I = box(I, r); mean_II = box(I*I, r); var_I = mean_II - mean_I^2
              a = var_I / (var_I + eps); b = mean_I - a * mean_I
              q = box(a, r) * I + box(b, r)
          All internal box filters use _box_filter_unbounded (O(N), pure
          numpy, no OpenCV/scipy) rather than an 8-bit-quantised,
          image-domain box filter: `a`/`b`/the covariance/variance terms are
          not bounded to [0, 1] in general (the cross-guided covariance can
          be negative, and `a` can be negative or exceed 1.0), so a
          clip-to-[0,1] box filter would silently corrupt them. `radius` is
          a float (as
          local_contrast already computes it, a fraction of image size) and
          is rounded to the nearest integer box radius (minimum 1px). `eps`
          sets the edge/texture split point on the variance scale — see
          _CLARITY_GUIDED_EPS (self-guided, local_contrast) and
          _DEHAZE_GUIDED_EPS (cross-guided, dehaze).
    Test: On a synthetic step-edge plane, the self-guided result (guide=None)
          stays far closer to the input's two plateaus near the edge (little
          to no overshoot) than _gaussian_blur_plane at the same radius. A
          constant plane is unchanged (exactly). A noisy/textured plane's
          output variance is measurably lower than its input variance
          (texture is smoothed). Passing guide=plane explicitly reproduces
          the guide=None result exactly (verifies the general closed form
          reduces correctly).
    """
    if guide is None:
        guide = plane

    box_radius = max(1, round(radius))
    mean_i = _box_filter_unbounded(guide, box_radius)
    mean_p = _box_filter_unbounded(plane, box_radius)
    cov_ip = _box_filter_unbounded(guide * plane, box_radius) - mean_i * mean_p
    var_i = np.clip(_box_filter_unbounded(guide * guide, box_radius) - mean_i * mean_i, 0.0, None)

    a = (cov_ip / (var_i + eps)).astype(np.float32)
    b = (mean_p - a * mean_i).astype(np.float32)

    mean_a = _box_filter_unbounded(a, box_radius)
    mean_b = _box_filter_unbounded(b, box_radius)

    q = mean_a * guide + mean_b
    result: npt.NDArray[np.float32] = np.clip(q, 0.0, 1.0).astype(np.float32)
    return result


def _luminance(img: RGBArray) -> npt.NDArray[np.float32]:
    """Compute the Rec.709 luma plane of an RGB image.

    Why: reduce_chromatic_aberration() and local_contrast() both need to
         split img into a luminance plane (the channel they operate on) and a
         chroma residual (img - luminance) that is recombined unchanged.
    What: Weighted sum of the R, G, B channels using _LUMA_WEIGHTS. Returns an
          (H, W) float32 plane in [0, 1] (bounded because img and the weights
          — which sum to 1.0 — are both bounded).
    Test: A pure-gray image's luminance equals any one of its channels. A
          pure-white image's luminance is 1.0 everywhere.
    """
    wr, wg, wb = _LUMA_WEIGHTS
    luminance: npt.NDArray[np.float32] = (
        img[..., 0] * wr + img[..., 1] * wg + img[..., 2] * wb
    ).astype(np.float32)
    return luminance


def _sharpen_luma(
    img: RGBArray,
    *,
    amount: float,
    radius: float,
    threshold: float,
    clamp_window: int,
    clamp_epsilon: float,
) -> RGBArray:
    """Detail-masked, envelope-clamped unsharp applied to LUMINANCE ONLY.

    Why: Sharpening in the RGB domain runs an independent unsharp mask on each
         channel, so at a high-contrast edge the three channels are pushed by
         DIFFERENT amounts — whichever channel has the larger local contrast
         across that edge overshoots further. The residual is a chroma
         excursion that did not exist in the source: complementary colour
         fringing (magenta on one side of the edge, cyan on the other) along
         exactly the high-contrast boundaries sharpening targets. On a dark
         subject against bright blue sky this is worst of all, because the
         blue channel's step across the silhouette is far larger than the red
         channel's, so the two diverge maximally.

         Measured on a 2400x1600 dark-subject-on-bright-sky fixture, peak
         |chroma change| in a +/-25px band straddling the silhouette, where
         chroma = (R-G, B-G) — RGB-domain sharpening vs this luminance-only
         path:
             amount 0.20:  RGB |dR-G| 0.0177  |dB-G| 0.0095   luma 0.0000 / 0.0000
             amount 0.35:  RGB |dR-G| 0.0217  |dB-G| 0.0143   luma 0.0000 / 0.0000
             amount 0.50:  RGB |dR-G| 0.0295  |dB-G| 0.0182   luma 0.0000 / 0.0000
         Note the asymmetry in the RGB rows (R-G moves roughly twice as far as
         B-G) — that imbalance IS the visible colour fringe. Operating on
         luminance and carrying the chroma residual through untouched makes
         the artifact structurally impossible rather than merely small:
         sharpening cannot change a colour it never touches. This mirrors what
         local_contrast() and reduce_chromatic_aberration() already do, and
         costs nothing in apparent sharpness — acuity is a luminance percept.
    What: Splits img into luminance (_luminance) and a chroma residual (img -
          luminance). Runs unsharp_mask() on the luminance plane (broadcast to
          3 identical channels, so the existing, tested Pillow wrapper and its
          `threshold` semantics are reused verbatim), blends the result in
          only where _detail_mask() finds genuine in-focus detail, clamps the
          blended luminance to the ORIGINAL luminance's own local
          [min - clamp_epsilon, max + clamp_epsilon] envelope over
          clamp_window, then recombines with the untouched chroma and clips to
          [0, 1]. Callers supply the radius/threshold/window/epsilon that
          define their own effect (see acutance() and sharpen_detail()).
    Test: See tests/test_develop_ops.py — a realistic-resolution silhouette
          fixture asserts the chroma residual is preserved exactly (no
          fringing) while the luminance edge gradient still rises.
    """
    luminance = _luminance(img)
    chroma = img - luminance[..., np.newaxis]

    gray = np.repeat(luminance[..., np.newaxis], 3, axis=2).astype(np.float32)
    sharpened = unsharp_mask(gray, amount=amount, radius=radius, threshold=threshold)[..., 0]

    mask = _detail_mask(luminance)
    blended = luminance * (1.0 - mask) + sharpened * mask

    local_min = _min_filter(luminance, clamp_window)
    local_max = _max_filter(luminance, clamp_window)
    clamped = np.clip(blended, local_min - clamp_epsilon, local_max + clamp_epsilon)

    result: RGBArray = np.clip(clamped[..., np.newaxis] + chroma, 0.0, 1.0).astype(np.float32)
    return result


def _detail_mask(luminance: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Build an in-focus "detail-presence" map (1 = sharp detail, 0 = smooth).

    Why: The "expensive lens" look is defined as much by *smooth* out-of-focus
         bokeh as by crisp in-focus detail. Applying clarity/acutance globally
         does the opposite — it amplifies sensor/generation noise in the smooth
         regions into grungy banding. Gating those ops by a detail map confines
         the enhancement to genuinely-sharp areas (the in-focus subject) and
         leaves the bokeh untouched, which is what a fast prime lens actually
         produces.
    What: Measures local high-frequency energy as |L - blur(L, small radius)|,
          smooths that energy into a soft region mask (a second, wider blur so
          the mask covers whole sharp regions rather than individual edges),
          and normalises by its 95th percentile (robust to a few very-strong
          edges) into [0, 1]. Smooth bokeh -> ~0; textured in-focus detail
          -> ~1.
    Test: On an image that is sharp on one half and Gaussian-blurred on the
          other, the mask's mean over the sharp half is markedly greater than
          over the blurred half.
    """
    height, width = luminance.shape[0], luminance.shape[1]
    fine_radius = max(_DETAIL_MASK_FINE_FRACTION * min(height, width), 0.5)
    energy = np.abs(luminance - _gaussian_blur_plane(luminance, fine_radius))
    energy = _gaussian_blur_plane(energy, fine_radius * _DETAIL_MASK_SPREAD)
    peak = float(np.percentile(energy, 95))
    if peak <= 1e-8:
        return np.zeros_like(energy)
    mask: npt.NDArray[np.float32] = np.clip(energy / peak, 0.0, 1.0).astype(np.float32)
    return mask


def _rgb_to_hsv(
    img: RGBArray,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Vectorised RGB -> HSV conversion (no colorsys/matplotlib dependency).

    Why: vibrance() needs to work in HSV space, but colorsys operates on one
         pixel at a time and matplotlib is not a project dependency — a small
         vectorised numpy implementation of the standard RGB<->HSV formulas
         keeps this fully numpy/Pillow with no new dependency.
    What: Returns (h, s, v), each an (H, W) float32 plane in [0, 1] (h is the
          hue fraction of a full 0-360 degree turn). Degenerate cases (zero
          saturation, i.e. gray pixels) return h=0.0.
    Test: A pure-red pixel (1, 0, 0) maps to h≈0.0, s=1.0, v=1.0. A gray
          pixel (0.5, 0.5, 0.5) maps to s=0.0, v=0.5.
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    maxc = np.max(img, axis=2)
    minc = np.min(img, axis=2)
    v = maxc
    delta = maxc - minc

    delta_safe = np.where(delta > 1e-8, delta, 1.0)
    s = np.where(maxc > 1e-8, delta / np.where(maxc > 1e-8, maxc, 1.0), 0.0)

    rc = (maxc - r) / delta_safe
    gc = (maxc - g) / delta_safe
    bc = (maxc - b) / delta_safe

    hue = np.zeros_like(maxc)
    hue = np.where(maxc == r, bc - gc, hue)
    hue = np.where(maxc == g, 2.0 + rc - bc, hue)
    hue = np.where(maxc == b, 4.0 + gc - rc, hue)
    hue = np.where(delta > 1e-8, (hue / 6.0) % 1.0, 0.0)

    return (
        hue.astype(np.float32),
        s.astype(np.float32),
        v.astype(np.float32),
    )


def _hsv_to_rgb(
    h: npt.NDArray[np.float32], s: npt.NDArray[np.float32], v: npt.NDArray[np.float32]
) -> RGBArray:
    """Vectorised HSV -> RGB conversion, the inverse of _rgb_to_hsv().

    Why: vibrance() recombines its adjusted (h, s, v) planes back into an RGB
         image; kept alongside _rgb_to_hsv() as the matching inverse.
    What: Standard six-sector HSV-to-RGB formula, vectorised with np.select.
          h, s, v are (H, W) float32 planes in [0, 1]; returns an (H, W, 3)
          RGBArray (not yet clipped — callers clip after recombination).
    Test: Round-tripping an arbitrary RGBArray through
          _hsv_to_rgb(*_rgb_to_hsv(img)) reproduces img within float32
          tolerance.
    """
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i_mod = i.astype(np.int64) % 6

    conditions = [i_mod == k for k in range(6)]
    r = np.select(conditions, [v, q, p, p, t, v])
    g = np.select(conditions, [t, v, v, q, p, p])
    b = np.select(conditions, [p, p, t, v, v, q])

    rgb: RGBArray = np.stack([r, g, b], axis=-1).astype(np.float32)
    return rgb


def crop(img: RGBArray, box: tuple[int, int, int, int]) -> RGBArray:
    """Crop img to the pixel rectangle (left, top, right, bottom).

    Why: The most basic develop operation — every other crop helper
         (crop_to_aspect) is built on top of this one.
    What: Validates the box lies within img's bounds and is non-degenerate,
          then returns a copy of img[top:bottom, left:right, :].
    Test: crop(img_10x20, (0, 0, 5, 4)).shape == (4, 5, 3). Invalid boxes
          (out of bounds, or left >= right / top >= bottom) raise ValueError.
    """
    height, width = img.shape[0], img.shape[1]
    left, top, right, bottom = box
    if left < 0 or top < 0 or right > width or bottom > height or left >= right or top >= bottom:
        raise ValueError(f"Invalid crop box {box} for image of shape {img.shape}")
    return img[top:bottom, left:right, :].copy()


def crop_to_aspect(img: RGBArray, ratio: tuple[int, int]) -> RGBArray:
    """Centre-crop img to the target aspect ratio (width:height).

    Why: Common develop workflow step — reframing a RAW capture to a fixed
         output aspect (e.g. 4:5 for print, 16:9 for video) without distorting
         pixel scale.
    What: Compares img's current aspect (width / height) to the target
          (ratio[0] / ratio[1]). If img is relatively too wide, crops width
          down (centred horizontally); if too tall, crops height down
          (centred vertically). Delegates the actual slicing to crop().
    Test: A 100x50 (w x h) image cropped to ratio (1, 1) becomes 50x50,
          centred (left offset == 25). A 50x100 image cropped to (1, 1)
          becomes 50x50, centred (top offset == 25). ratio with a
          non-positive component raises ValueError.
    """
    if ratio[0] <= 0 or ratio[1] <= 0:
        raise ValueError(f"Invalid aspect ratio {ratio}: both components must be positive")

    height, width = img.shape[0], img.shape[1]
    target_ratio = ratio[0] / ratio[1]
    current_ratio = width / height

    if current_ratio > target_ratio:
        # Image is relatively too wide — crop width, keep full height.
        new_width = max(1, round(height * target_ratio))
        left = (width - new_width) // 2
        box = (left, 0, left + new_width, height)
    else:
        # Image is relatively too tall (or already correct) — crop height.
        new_height = max(1, round(width / target_ratio))
        top = (height - new_height) // 2
        box = (0, top, width, top + new_height)

    return crop(img, box)


def white_balance(
    img: RGBArray,
    *,
    temp: float = 0.0,
    tint: float = 0.0,
    auto: bool = False,
) -> RGBArray:
    """Adjust per-channel white balance via manual temp/tint or gray-world auto.

    Why: RAW captures carry the camera's as-shot white balance, which is often
         wrong under mixed lighting — this is the standard first corrective
         develop step.

         auto mode estimates the illuminant with GRAY-EDGE (van de Weijer et
         al.) rather than plain gray-world, because gray-world has no scene
         guard: it assumes the whole frame averages to neutral, so ANY large
         single-hue region simply becomes the definition of "neutral" and is
         corrected away — dragging the entire image the opposite direction.
         A photograph that is mostly bright blue sky (or snow, or foliage) is
         the canonical violation, and it is a common photograph. Measured on a
         2400x1600 frame that is ~88% blue sky containing a subject with a
         NATURALLY WHITE head, gray-world derived gains [1.369, 0.994, 0.791]
         and drove that white head to R-B = +0.264 (a strong yellow-orange
         cast, the reported symptom) while collapsing the sky's own saturation
         from 0.460 to 0.030. The sky was never the illuminant; it was the
         subject of the photograph.

         Gray-Edge assumes instead that the average of the scene's spatial
         DERIVATIVES is achromatic. A large flat region contributes almost no
         gradient, so it cannot dominate the estimate no matter how much of
         the frame it covers, while a true illuminant cast — which multiplies
         every edge in the scene, not just the flat areas — still shows up in
         full. On the same sky-dominated frame it derives gains
         [1.006, 0.998, 0.996] (a near-no-op: nothing to correct), leaving the
         white head at R-B = +0.019 against a source value of +0.010 and the
         sky's saturation at 0.458. On a genuinely cast scene it still
         corrects: a red-cast fixture's channel-mean spread goes 0.274 ->
         0.009 (gray-world reaches 0.000 — marginally tighter, on a scene
         where gray-world's own assumption happens to hold).

         Note this is deliberately the CONSERVATIVE direction: where the scene
         carries little edge evidence, Gray-Edge under-corrects toward a no-op
         rather than inventing a cast. Gain damping was evaluated as an
         alternative guard and rejected — bounding gray-world's gains to 1.25x
         still left the white head at R-B = +0.256 (the cast is not caused by
         gains being large, but by their being in the wrong DIRECTION) while
         measurably degrading the legitimate red-cast correction (spread 0.000
         -> 0.039).
    What: When auto=True, estimates per-channel illuminant strength as the
          mean absolute spatial gradient of each channel (Gray-Edge,
          Minkowski order 1), then scales each channel so those estimates
          equalise — ignoring temp/tint. Falls back to the classic gray-world
          channel-mean estimate when the frame carries essentially no edge
          signal at all (see _AWB_EDGE_FLOOR). Otherwise applies manual gains:
          temp > 0 warms (boosts red, cuts blue), temp < 0 cools; tint > 0
          boosts green (cuts magenta), tint < 0 boosts magenta. Result is
          clipped to [0, 1].
    Test: auto=True on an image with a strong red cast reduces the red
          channel's mean relative to green/blue (all three means converge) —
          both on a flat fixture (gray-world fallback) and on a textured one
          (Gray-Edge proper). auto=True on a sky-dominated frame leaves a
          white subject neutral instead of casting it orange (see
          TestWhiteBalance's realistic-resolution sky-dominance regression
          test). temp=1.0 (manual) increases the red-channel mean and
          decreases the blue-channel mean relative to the input.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")

    if auto:
        # Gray-Edge: mean |d/dy| + |d/dx| per channel. np.gradient needs at
        # least 2 samples along an axis, which every real image has; the
        # _AWB_EDGE_FLOOR fallback below also covers any degenerate case.
        edge_means = np.array(
            [
                float(
                    np.abs(np.gradient(img[..., c], axis=0)).mean()
                    + np.abs(np.gradient(img[..., c], axis=1)).mean()
                )
                for c in range(3)
            ],
            dtype=np.float32,
        )
        if float(edge_means.max()) < _AWB_EDGE_FLOOR:
            # No edge evidence at all (a flat colour field) — the Gray-Edge
            # ratio would be noise. Gray-world is the only estimator left, and
            # on a single-region frame it has no competing region to distort.
            estimate = np.clip(img.reshape(-1, 3).mean(axis=0), 1e-6, None)
        else:
            estimate = np.clip(edge_means, 1e-6, None)
        gains = float(estimate.mean()) / estimate
    else:
        gains = np.array(
            [1.0 + temp * 0.3, 1.0 + tint * 0.3, 1.0 - temp * 0.3],
            dtype=np.float32,
        )

    result = img * gains.astype(np.float32)
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def dehaze(
    img: RGBArray,
    strength: float,
    *,
    patch: int = 15,
    omega: float = 0.95,
) -> RGBArray:
    """Reduce atmospheric haze using the dark-channel prior (He et al. 2009).

    Why: Long-exposure and landscape RAW captures often carry a low-contrast
         haze veil; dark-channel-prior dehazing estimates and removes it
         without requiring depth information.
    What: Estimates the per-pixel dark channel (minimum over RGB, then a local
          MinFilter), derives atmospheric light from the brightest fraction of
          dark-channel pixels, then estimates the raw transmission map and
          refines it with an edge-aware GUIDED FILTER (_guided_filter_plane,
          cross-guided by the input image's own luminance — see
          _DEHAZE_GUIDED_EPS) before recovering the haze-free image. The
          result is blended with the original by `strength` (0.0 = no-op
          passthrough, 1.0 = fully recovered), then clipped to [0, 1]. patch
          controls the MinFilter neighbourhood size (forced odd); omega
          controls how aggressively haze is assumed present (higher =
          stronger removal).

          This guided-filter refinement replaces an earlier fix (a wide
          local min/max clamp on the final result) that killed a
          dark-channel-prior "ringing" halo at strong silhouette edges but
          introduced a new, worse artifact: MinFilter/MaxFilter over a large
          window produce a stair-stepped morphological envelope, and clamping
          a smooth gradient (e.g. sky) to that envelope quilts/blocks it.
          dehaze is a smooth, GLOBAL veil-lift operation, so a hard min/max
          clamp is the wrong mechanism regardless of window width. A guided
          filter is edge-aware in the same spirit but stays continuous: where
          image luminance varies strongly (a real scene edge), the refined
          transmission tracks the raw per-pixel estimate closely instead of
          being smeared across the edge by the old box filter — this is what
          removes the DCP ringing. Where luminance is flat (uniform hazy sky/
          background), it behaves like an ordinary box low-pass, so the
          transmission map — and therefore the recovered image — stays
          smooth there, with no blocking.

          That refinement's RADIUS is a fraction of min(H, W)
          (_DEHAZE_GUIDED_RADIUS_FRACTION), following local_contrast()'s
          existing resolution-relative convention, not a fixed pixel count.
          A fixed count made the refinement window shrink in relative terms
          as resolution rose, which is what let a narrow, crisply-bounded
          band of mis-estimated transmission survive right at a silhouette
          and read as a bright rim on a real photo — while being invisible
          on a small test fixture, where the same pixel count covered most
          of the frame. See that constant for the measured sweep.
    Test: strength=0.0 returns img unchanged (bit-for-bit copy). On a
          synthetic hazy image (a sharp scene blended with a constant
          atmosphere-coloured veil), strength=1.0 lowers the mean dark channel
          and raises the standard deviation (contrast) relative to the input.
          On a hard step-edge fixture (with a distinct atmosphere-estimation
          target so a transmission-map error is actually observable — see
          TestDehaze._make_step_edge_image), strength=0.35 (the configured
          default) does not ring at the edge beyond either plateau's own
          far-field recovered value by more than a small tolerance (measured:
          0.007-0.009; the un-refined, small-radius mechanism this replaces
          measures ~0.065 on the same fixture). On a smooth synthetic
          gradient, dehaze() at strength=0.35 does not introduce
          blocking/banding (measured via a flat-horizontal-gradient fraction
          metric — see the "no blocking" regression test).
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if strength <= 0.0:
        return img.copy()

    odd_patch = patch if patch % 2 == 1 else patch + 1

    min_over_channels = img.min(axis=2)
    dark_channel = _min_filter(min_over_channels, odd_patch)

    # Atmospheric light: mean colour, in the ORIGINAL image, of the pixels
    # with the highest dark-channel values (classic dark-channel-prior estimate).
    flat_dark = dark_channel.reshape(-1)
    flat_img = img.reshape(-1, 3)
    num_candidates = max(1, int(flat_dark.size * _DEHAZE_ATMOSPHERE_FRACTION))
    brightest_idx = np.argpartition(flat_dark, -num_candidates)[-num_candidates:]
    atmosphere = np.clip(flat_img[brightest_idx].mean(axis=0), 1e-3, 1.0).astype(np.float32)

    normalised = img / atmosphere
    transmission_raw = 1.0 - omega * _min_filter(normalised.min(axis=2), odd_patch)
    # Edge-aware refinement: guide by the input image's own luminance (not
    # transmission_raw itself, which is a noisy, patch-quantised estimate) so
    # the refined transmission tracks real scene edges closely (killing DCP
    # ringing there) while staying smooth in flat, uniformly hazy regions (no
    # blocking) — see _DEHAZE_GUIDED_EPS and dehaze()'s docstring.
    # Radius scales with frame size (a constant FRACTION of min(H, W), bounded
    # by _DEHAZE_GUIDED_RADIUS_MIN/MAX) rather than being a fixed pixel count —
    # this is what keeps the transmission transition band a constant relative
    # width, so it never sharpens into a discrete rim at photo resolution. See
    # _DEHAZE_GUIDED_RADIUS_FRACTION for the measured radius-vs-rim sweep.
    height, width = img.shape[0], img.shape[1]
    guided_radius = max(
        5 * odd_patch,  # floor: several MinFilter patch widths (see the constant)
        min(
            round(_DEHAZE_GUIDED_RADIUS_FRACTION * min(height, width)),
            _DEHAZE_GUIDED_RADIUS_MAX,
        ),
    )
    transmission = _guided_filter_plane(
        transmission_raw,
        radius=guided_radius,
        eps=_DEHAZE_GUIDED_EPS,
        guide=_luminance(img),
    )
    transmission_clipped = np.clip(transmission, _DEHAZE_T0, 1.0)[..., np.newaxis]

    recovered = (img - atmosphere) / transmission_clipped + atmosphere
    recovered = np.clip(recovered, 0.0, 1.0).astype(np.float32)

    blended = img * (1.0 - strength) + recovered * strength
    result: RGBArray = np.clip(blended, 0.0, 1.0).astype(np.float32)
    return result


def unsharp_mask(
    img: RGBArray,
    amount: float,
    radius: float = 2.0,
    threshold: float = 0.0,
) -> RGBArray:
    """Sharpen img via PIL.ImageFilter.UnsharpMask.

    Why: Unsharp masking is the standard final develop step for perceived
         detail/acuity; wrapping Pillow's implementation avoids reinventing a
         well-tested Gaussian-difference filter.
    What: Converts img to an 8-bit RGB PIL image, maps `amount` to Pillow's
          0-500 percent scale (amount=1.0 -> percent=150, Pillow's own
          default) and `threshold` (a normalised [0, 1] value here) to
          Pillow's 0-255 scale, applies UnsharpMask, and returns float32 [0, 1].
    Test: On a synthetic step-edge image, unsharp_mask with amount=1.0
          increases the local gradient magnitude at the edge relative to the
          input. amount=0.0 leaves the image effectively unchanged.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")

    pil_img = Image.fromarray(_to_uint8_plane(img), mode="RGB")
    percent = max(0, round(amount * 150))
    threshold_255 = max(0, min(255, round(threshold * 255)))

    filtered = pil_img.filter(
        ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold_255)
    )
    return (np.asarray(filtered, dtype=np.float32) / 255.0).astype(np.float32)


def reduce_chromatic_aberration(img: RGBArray, strength: float) -> RGBArray:
    """Reduce colour fringing ("de-fringe") at high-contrast edges.

    Why: RAW captures from fast/wide lenses commonly show purple/green
         fringing along high-contrast edges (longitudinal/lateral chromatic
         aberration); this is a purely local artefact, so correcting it only
         where a strong luminance edge is present avoids touching flat areas
         (skies, skin, out-of-focus backgrounds) where "colour" is signal, not
         fringing.
    What: Splits img into luminance (_luminance) and chroma (img - luminance).
          Builds an edge mask from the luminance gradient magnitude
          (np.gradient), normalised by its own max so it self-scales to each
          image's contrast range. Desaturates the chroma residual by
          `strength * edge_mask` (clamped to [0, 1]) and recombines with the
          untouched luminance. strength <= 0.0 is a no-op.
    Test: strength=0.0 returns img unchanged (bit-for-bit copy). On a
          synthetic image with a sharp luminance edge carrying a colour
          fringe (R/B offset from the neutral luminance near the edge),
          strength=1.0 measurably reduces the chroma magnitude in the edge
          region while leaving a flat, no-edge region unchanged.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if strength <= 0.0:
        return img.copy()

    luminance = _luminance(img)
    grad_y, grad_x = np.gradient(luminance)
    magnitude = np.sqrt(grad_y**2 + grad_x**2)
    peak = float(magnitude.max())
    edge_mask = magnitude / peak if peak > 1e-8 else np.zeros_like(magnitude)
    edge_mask = np.clip(edge_mask, 0.0, 1.0)

    chroma = img - luminance[..., np.newaxis]
    desaturation = np.clip(1.0 - strength * edge_mask, 0.0, 1.0)[..., np.newaxis]
    result = luminance[..., np.newaxis] + chroma * desaturation
    result_clipped: RGBArray = np.clip(result, 0.0, 1.0).astype(np.float32)
    return result_clipped


def local_contrast(img: RGBArray, strength: float) -> RGBArray:
    """Boost midtone "clarity" via edge-aware local contrast on luminance.

    Why: A large-radius unsharp pass on luminance alone (rather than the
         small-radius per-pixel sharpen()) boosts midtone contour/texture
         contrast — the "clarity" slider photographers use for punch without
         haloing fine detail or shifting colour. A *plain* large-radius
         Gaussian low-pass makes detail = luminance - blur(luminance) an
         unsharp mask, which overshoots (haloes) at strong edges by
         construction — so the low-pass here is edge-aware instead.
    What: Splits img into luminance (_luminance) and chroma (img -
          luminance). Low-passes luminance with an edge-preserving guided
          filter (_guided_filter_plane, radius =
          _LOCAL_CONTRAST_SIGMA_FRACTION * min(H, W), eps =
          _CLARITY_GUIDED_EPS) rather than a plain Gaussian — strong edges
          are reproduced almost exactly by the low-pass (detail ~ 0 there ->
          no halo), while genuine midtone/texture detail still comes through.
          Computes detail = luminance - blurred, and adds back
          strength * _LOCAL_CONTRAST_GAIN * detail to luminance (clipped).
          Recombines with the untouched chroma residual. strength <= 0.0 is a
          no-op.
    Test: strength=0.0 returns img unchanged (bit-for-bit copy). On a
          textured synthetic image, strength=1.0 raises the local variance of
          a mid-sized window relative to the input (more midtone contrast).
          On a synthetic high-contrast step edge, the boosted result
          overshoots the original edge's [min, max] range far less than an
          inline Gaussian-low-pass reference (halo suppressed).
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if strength <= 0.0:
        return img.copy()

    height, width = img.shape[0], img.shape[1]
    radius = _LOCAL_CONTRAST_SIGMA_FRACTION * min(height, width)

    luminance = _luminance(img)
    blurred = _guided_filter_plane(luminance, radius, _CLARITY_GUIDED_EPS)
    detail = luminance - blurred
    # Confine the boost to in-focus detail so smooth bokeh is not amplified
    # into noise/banding (see _detail_mask).
    mask = _detail_mask(luminance)
    boosted_luminance = np.clip(
        luminance + strength * _LOCAL_CONTRAST_GAIN * detail * mask, 0.0, 1.0
    )

    chroma = img - luminance[..., np.newaxis]
    result = boosted_luminance[..., np.newaxis] + chroma
    result_clipped: RGBArray = np.clip(result, 0.0, 1.0).astype(np.float32)
    return result_clipped


def tone_curve(img: RGBArray, strength: float) -> RGBArray:
    """Apply a gentle, endpoint-preserving S-curve for contrast/pop.

    Why: A classic tone-curve "S" adds contrast/pop (deeper shadows,
         brighter highlights) without the flat clipping a naive contrast
         multiplier would cause — and must never crush black or blow out
         white, since those are meant to stay fixed reference points.
    What: Builds a fixed-steepness sigmoid (_TONE_CURVE_STEEPNESS), rescaled
          so it maps exactly 0 -> 0 and 1 -> 1 (dividing out the sigmoid's own
          endpoint values), then blends `strength` of that S-curve with
          `1 - strength` of the identity curve. Applied per-channel to RGB.
          Because both the identity curve and the rescaled S-curve fix the
          endpoints, so does every blend of the two — strength <= 0.0 is a
          no-op (pure identity).
    Test: strength=0.0 returns img unchanged. At any strength in [0, 1], a
          pixel value of exactly 0.0 stays 0.0 and 1.0 stays 1.0 (endpoints
          preserved, no clipping/crushing). A midtone value strictly between
          0 and 1 is measurably pushed away from 0.5 (steepened) as strength
          increases.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if strength <= 0.0:
        return img.copy()

    k = _TONE_CURVE_STEEPNESS

    def _sigmoid(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        result: npt.NDArray[np.float32] = (1.0 / (1.0 + np.exp(-k * (x - 0.5)))).astype(np.float32)
        return result

    s0 = float(_sigmoid(np.array(0.0, dtype=np.float32)))
    s1 = float(_sigmoid(np.array(1.0, dtype=np.float32)))
    scurve = (_sigmoid(img) - s0) / (s1 - s0)

    blended = (1.0 - strength) * img + strength * scurve
    blended_clipped: RGBArray = np.clip(blended, 0.0, 1.0).astype(np.float32)
    return blended_clipped


def vibrance(img: RGBArray, strength: float) -> RGBArray:
    """Boost saturation selectively ("vibrance"), protecting skin tones.

    Why: A flat saturation boost over-saturates already-vivid colours first
         (often clipping them) and turns skin tones garish; vibrance instead
         concentrates the boost on already-muted colours and pulls back near
         skin-tone hues, giving a natural "more colourful" look rather than a
         cartoonish one.
    What: Converts img to HSV (_rgb_to_hsv). Computes an unattenuated boost
          of `strength * (1 - s)` (inversely proportional to existing
          saturation, so low-saturation pixels gain more than already-vivid
          ones), then attenuates that boost by up to
          _VIBRANCE_SKIN_ATTENUATION inside a Gaussian hue band centred at
          _VIBRANCE_SKIN_HUE_CENTER (~35 degrees, the skin-tone/orange
          region). Adds the attenuated boost to s (clipped to [0, 1]),
          recombines via _hsv_to_rgb, and clips to [0, 1]. strength <= 0.0
          is a no-op.
    Test: strength=0.0 returns img unchanged (within float32 round-trip
          tolerance). On a synthetic image with varied non-skin hues at
          partial saturation, strength=1.0 raises the mean saturation
          relative to the input. A pixel at the skin-tone hue centre gains
          measurably less saturation than a pixel at a hue far from that
          band, for the same starting saturation.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if strength <= 0.0:
        return img.copy()

    hue, sat, val = _rgb_to_hsv(img)

    boost = strength * (1.0 - sat)
    skin_distance = (hue - _VIBRANCE_SKIN_HUE_CENTER) / _VIBRANCE_SKIN_HUE_SIGMA
    skin_mask = np.exp(-0.5 * skin_distance**2)
    attenuated_boost = boost * (1.0 - _VIBRANCE_SKIN_ATTENUATION * skin_mask)
    # Neutral floor: leave near-grey pixels (pale sky/snow) alone so the boost
    # does not amplify faint colour noise into visible casts.
    neutral_ramp = np.clip((sat - _VIBRANCE_NEUTRAL_FLOOR) / _VIBRANCE_NEUTRAL_RAMP, 0.0, 1.0)
    attenuated_boost = attenuated_boost * neutral_ramp

    new_sat = np.clip(sat + attenuated_boost, 0.0, 1.0).astype(np.float32)
    rgb = _hsv_to_rgb(hue, new_sat, val)
    rgb_clipped: RGBArray = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return rgb_clipped


def acutance(img: RGBArray, strength: float) -> RGBArray:
    """Apply fine micro-contrast ("the sharp lens cue"), distinct from sharpen.

    Why: A small-radius, conservatively-scaled unsharp pass reads as
         lens/sensor "acutance" (crisp micro-detail/edge snap) rather than
         the more aggressive, larger-radius sharpen() users dial in
         separately — the two must remain independently controllable and
         visually distinct.
    What: A thin wrapper over unsharp_mask() with a small fixed radius
          (_ACUTANCE_RADIUS), amount = strength * _ACUTANCE_AMOUNT_SCALE, and
          a small fixed threshold (_ACUTANCE_THRESHOLD) that leaves
          flat/low-amplitude regions alone — cutting residual fine haloing
          and noise grain that a zero-threshold unsharp pass would otherwise
          amplify. Neither the threshold nor _detail_mask() bounds the
          overshoot *at* a strong edge itself (a large-amplitude step is both
          above the threshold and squarely inside the detail mask, exactly
          where "detail" is measured) — so, mirroring sharpen_detail()'s own
          halo fix, the blended result is finally clamped per-pixel,
          per-channel to [_min_filter(img, _ACUTANCE_CLAMP_WINDOW),
          _max_filter(img, _ACUTANCE_CLAMP_WINDOW)], acutance's OWN INPUT
          image's local min/max envelope. This makes acutance halo-safe even
          at strong silhouette edges, and matters beyond acutance's own
          output: acutance runs immediately before sharpen_detail() in the
          develop pipeline, so an unclamped acutance halo would already be
          baked into the array sharpen_detail()'s clamp measures against.
          strength <= 0.0 is a no-op (returns a copy, rather than delegating
          to unsharp_mask's own near-no-op at amount=0.0, so the identity
          contract is exact).
    Test: strength=0.0 returns img unchanged (bit-for-bit copy). On a
          synthetic soft-edge image, strength=1.0 increases the local edge
          gradient relative to the input. On a perfectly flat region,
          strength=1.0 leaves it unchanged (below the threshold). On a hard
          step-edge silhouette fixture, strength=0.4 no longer produces
          meaningful overshoot beyond the input's own local envelope.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if strength <= 0.0:
        return img.copy()

    return _sharpen_luma(
        img,
        amount=strength * _ACUTANCE_AMOUNT_SCALE,
        radius=_ACUTANCE_RADIUS,
        threshold=_ACUTANCE_THRESHOLD,
        clamp_window=_ACUTANCE_CLAMP_WINDOW,
        clamp_epsilon=0.0,
    )


def sharpen_detail(img: RGBArray, amount: float) -> RGBArray:
    """Halo-safe final sharpen — the pipeline's last develop step.

    Why: A bare unsharp_mask(arr, amount) call (Pillow's own threshold=0.0
         default) sharpens every edge, including extreme-contrast silhouette
         boundaries (e.g. a dark subject against a bright sky), where classic
         unsharp-mask overshoot reads as a visible bright/dark "halo" outline
         around the subject. acutance() already solves the *fine*-detail
         version of this (small-radius micro-contrast) via a nonzero
         unsharp threshold plus _detail_mask() gating — this follows the same
         pattern for the *final*, user-facing sharpen amount. Neither the
         threshold nor the detail mask alone bounds the overshoot *at* a
         strong edge itself, though: a large-amplitude step is both well
         above the threshold and squarely inside the detail mask (that is
         exactly where "detail" is measured), so — unlike acutance's
         fine-grain use case — a hard silhouette edge would still halo
         through threshold+mask alone. The additional local min/max clamp
         below is what actually removes the halo: it bounds the sharpened
         result to the range the ORIGINAL image already had in each pixel's
         immediate neighbourhood, and a halo is by definition a value that
         range never contained. The clamp is widened by a small fixed
         epsilon margin (_SHARPEN_CLAMP_EPSILON) on both sides: a zero-margin
         clamp also flattens genuine fine-texture micro-contrast wherever a
         _SHARPEN_CLAMP_WINDOW-px window already spans nearly its full local
         range, which is common for fine texture and not just silhouette
         edges — this read as an unwanted "hazy/soft" look. The epsilon
         margin remains halo-safe because it is small and bounded, and
         because acutance() (this pipeline's immediately-preceding stage) is
         now itself clamped at its own source (_ACUTANCE_CLAMP_WINDOW) — the
         upstream array this function's own clamp measures against is no
         longer pre-poisoned by an acutance halo. Kept as a separate function
         (rather than changing unsharp_mask()'s or sharpen()'s own public
         default) so other callers of unsharp_mask() are unaffected.
    What: Runs unsharp_mask() with a narrower radius (_SHARPEN_RADIUS) and a
          nonzero threshold (_SHARPEN_THRESHOLD) — trims fine halo grain and
          confines any residual overshoot ring to fewer pixels — then blends
          it in only where _detail_mask() indicates genuine in-focus detail,
          exactly as acutance() does. Finally, clamps the blended result
          per-pixel, per-channel to [_min_filter(img, _SHARPEN_CLAMP_WINDOW)
          - _SHARPEN_CLAMP_EPSILON, _max_filter(img, _SHARPEN_CLAMP_WINDOW)
          + _SHARPEN_CLAMP_EPSILON] — the ORIGINAL image's own local min/max
          envelope, widened by the epsilon margin — which bounds overshoot
          to (approximately) that margin regardless of edge contrast.
          amount <= 0.0 is a no-op (returns a copy, matching acutance()'s
          exact-identity contract rather than delegating to unsharp_mask's
          own near-no-op).
    Test: amount=0.0 returns img unchanged (bit-for-bit copy). On a synthetic
          hard step edge between two mid-range plateaus (headroom on both
          sides), sharpen_detail() does not push any pixel beyond the input's
          own [min, max] by more than the epsilon margin plus a tiny
          (uint8-round-trip) tolerance — far below the legacy unclamped halo
          level — whereas plain unsharp_mask() at the same amount measurably
          overshoots far more. On a low-contrast synthetic texture region,
          sharpen_detail() still measurably raises the local gradient
          magnitude relative to the input.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if amount <= 0.0:
        return img.copy()

    return _sharpen_luma(
        img,
        amount=amount,
        radius=_SHARPEN_RADIUS,
        threshold=_SHARPEN_THRESHOLD,
        clamp_window=_SHARPEN_CLAMP_WINDOW,
        clamp_epsilon=_SHARPEN_CLAMP_EPSILON,
    )


def _depth_extended_blur(
    img: RGBArray, exclude_mask: npt.NDArray[np.float32], radius: float
) -> RGBArray:
    """Gaussian-blur img at `radius`, extending background colour THROUGH
    pixels flagged by exclude_mask instead of letting them bleed in.

    Why: A plain Gaussian blur of the whole image at a background-level
         radius pulls sharp FOREGROUND pixel colour into the blur kernel
         footprint near every foreground/background boundary — the classic
         depth-of-field halo/glow ringing the subject. The fix used here is
         normalized/weighted convolution (a standard "background extension"
         technique): pixels in exclude_mask (== 1) contribute ZERO weight to
         every output pixel's blur, so a background pixel near the boundary
         is reconstructed purely from its actual background neighbours,
         never from the sharp foreground sitting right next to it. This is
         apply_depth_of_field's anti-halo mechanism — see its docstring for
         how exclude_mask is chosen per blur level and why the compositing
         is effectively back-to-front (sharper/nearer layers always
         overwrite this function's output at those same pixels afterward).
    What: weight = 1.0 - exclude_mask (background=1, excluded-foreground=0).
          Blurs `img * weight` and `weight` itself (each channel, plus the
          weight plane) via _gaussian_blur_plane(radius), then divides the
          blurred numerator by the blurred weight (floored by
          _DOF_WEIGHT_EPSILON to avoid NaN/inf when a kernel footprint has
          no background pixels at all — a case that only arises deep inside
          a uniformly-excluded region, where the caller never actually uses
          this output — see apply_depth_of_field). Returns an (H, W, 3)
          float32 array clipped to [0, 1].
    Test: See tests/test_develop_ops.py — a synthetic image with a solid
          foreground block (exclude_mask=1) beside a textured background
          (exclude_mask=0): the blurred background pixels adjacent to the
          foreground boundary do NOT take on the foreground's colour (unlike
          a plain _gaussian_blur_plane call on the same image, which does).
          A fully-zero exclude_mask reproduces an ordinary per-channel
          Gaussian blur (weight is uniformly 1, so the normalization is a
          no-op numerically).
    """
    weight = (1.0 - exclude_mask).astype(np.float32)
    blurred_weight = _gaussian_blur_plane(weight, radius)
    safe_weight = np.maximum(blurred_weight, _DOF_WEIGHT_EPSILON)

    channels = []
    for c in range(3):
        weighted = (img[..., c] * weight).astype(np.float32)
        blurred_weighted = _gaussian_blur_plane(weighted, radius)
        channels.append(blurred_weighted / safe_weight)

    result: RGBArray = np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)
    return result


def apply_depth_of_field(
    img: RGBArray,
    depth: npt.NDArray[np.float32],
    focus_depth: float,
    aperture: float,
    *,
    max_blur_px: int = _DOF_MAX_BLUR_PX_DEFAULT,
) -> RGBArray:
    """Synthetic depth-of-field: progressively blur img by distance from focus_depth.

    Why: Simulates a wide-aperture lens's optical background blur from a
         precomputed per-pixel depth map (see xgen.develop.refocus.
         compute_depth_map for how that map is produced — this function
         takes it as a plain array so it stays a PURE numpy/Pillow op with
         no model dependency, fully unit-testable offline against a
         synthetic depth array). The classic failure mode of a naive
         "blur the whole image, then alpha-composite by depth" approach is a
         halo: the blurred background picks up sharp foreground colour
         bleeding across the focus boundary. This implementation avoids that
         via _depth_extended_blur's weighted/normalized convolution (the
         background layer at every blur level is reconstructed from
         background pixels ONLY, never from pixels sharper than that level)
         combined with a back-to-front composite order: level 0 (the
         perfectly sharp original image, used verbatim — not even a
         radius-0 Gaussian pass, which would still soften it slightly) is
         the LAST thing blended in, at full weight, over every in-focus
         pixel, so the sharp subject is never itself touched by any
         blurred/extended layer beneath it.
    What: img is (H, W, 3) float32 [0, 1]; depth is (H, W) float32 [0, 1]
          (0 = nearest, 1 = farthest — see xgen.develop.refocus's documented
          convention). aperture <= 0.0 is an exact no-op: returns img.copy()
          without touching depth at all. Otherwise:
            1. Validates img is (H, W, 3) and depth.shape == img.shape[:2]
               (raises ValueError on mismatch).
            2. target_radius = clip(aperture * abs(depth - focus_depth) *
               max_blur_px, 0.0, max_blur_px) — the per-pixel circle-of-
               confusion magnitude in pixels. aperture in [0, 1] and depth in
               [0, 1] already bound this to at most max_blur_px, the clip is
               a defensive belt-and-braces guard.
            3. Precomputes _DOF_NUM_LEVELS blurred layers at radii linearly
               spaced from 0 to max_blur_px: level 0 is img itself (exact,
               unblurred); each level k >= 1 is
               _depth_extended_blur(img, exclude_mask=(target_radius <
               radii[k]), radii[k]) — excluding exactly the pixels that are
               SHARPER than this level (they belong to a nearer/sharper
               layer that will be composited on top later, so their colour
               must not leak into this level's background reconstruction).
            4. For every pixel, linearly interpolates between the two
               levels bracketing its own target_radius (idx_lo, idx_hi =
               floor/ceil of target_radius's position on the radii scale,
               t = fractional position) via vectorized gather — smooth
               blur-magnitude gradation, not a banded/quantized look, despite
               only _DOF_NUM_LEVELS actual Gaussian passes.
          Returns an (H, W, 3) float32 array clipped to [0, 1]. Deterministic
          (no randomness) and reasonably fast: _DOF_NUM_LEVELS - 1 calls to
          _depth_extended_blur, each 4 separable-Gaussian passes (PIL
          GaussianBlur, O(H*W) per pass).
    Test: See tests/test_develop_ops.py — a synthetic (H, W, 3) image with a
          solid, uniformly-coloured foreground box (depth ~= 0.0) against a
          high-frequency checker/noise background (depth ~= 1.0):
          aperture=0.0 returns img bit-for-bit unchanged; with aperture > 0
          and focus_depth ~= 0.0 (focused on the foreground), the
          background region's local variance drops measurably after
          apply_depth_of_field while the foreground box's pixels stay
          within a tight tolerance of their original values; the output has
          no NaN, the input's exact (H, W, 3) shape, and dtype float32.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB array, got shape {img.shape}")
    if depth.shape != img.shape[:2]:
        raise ValueError(f"depth shape {depth.shape} does not match img's (H, W) {img.shape[:2]}")
    if aperture <= 0.0:
        return img.copy()

    target_radius = np.clip(
        aperture * np.abs(depth.astype(np.float32) - np.float32(focus_depth)) * max_blur_px,
        0.0,
        float(max_blur_px),
    ).astype(np.float32)

    radii = np.linspace(0.0, float(max_blur_px), _DOF_NUM_LEVELS, dtype=np.float32)
    levels: list[RGBArray] = [img.astype(np.float32, copy=True)]
    for k in range(1, _DOF_NUM_LEVELS):
        exclude_mask = (target_radius < radii[k]).astype(np.float32)
        levels.append(_depth_extended_blur(img, exclude_mask, float(radii[k])))
    levels_arr = np.stack(levels, axis=0)  # (N, H, W, 3)

    if max_blur_px > 0:
        idx_float = target_radius / float(max_blur_px) * (_DOF_NUM_LEVELS - 1)
    else:
        idx_float = np.zeros_like(target_radius)
    idx_float = np.clip(idx_float, 0.0, float(_DOF_NUM_LEVELS - 1))
    idx_lo = np.clip(np.floor(idx_float).astype(np.int64), 0, _DOF_NUM_LEVELS - 2)
    idx_hi = idx_lo + 1
    t = (idx_float - idx_lo).astype(np.float32)

    height, width = img.shape[:2]
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    blurred_lo = levels_arr[idx_lo, rows, cols]
    blurred_hi = levels_arr[idx_hi, rows, cols]

    blended = (1.0 - t)[..., np.newaxis] * blurred_lo + t[..., np.newaxis] * blurred_hi
    result: RGBArray = np.clip(blended, 0.0, 1.0).astype(np.float32)
    return result
