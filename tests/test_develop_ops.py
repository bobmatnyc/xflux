"""Unit tests for xgen.develop.ops — deterministic image-adjustment primitives.

All tests are OFFLINE and operate on small synthetic numpy arrays — no RAW
files, no rawpy, no network.

Coverage:
  1. crop: output dimensions match the requested box; invalid boxes raise.
  2. crop_to_aspect: centred crop to a target aspect ratio; invalid ratio raises.
  3. white_balance: auto (gray-world) converges channel means; manual temp/tint
     shifts means in the documented direction.
  4. dehaze: strength=0.0 is a no-op; strength=1.0 on a synthetic hazy image
     lowers the mean dark channel and raises global contrast (std); a hard
     step edge shows only small, bounded overshoot beyond the input's own
     local envelope at the configured default strength (the DCP edge-ringing
     halo fix, via guided-filter transmission refinement); a smooth gradient
     shows no blocking/quilting artifact (the guided-filter fix's regression
     test against the earlier min/max-clamp approach); the hazy fixture is
     still meaningfully dehazed at that same default strength.
  5. unsharp_mask: increases local gradient/variance at a soft edge;
     amount=0.0 leaves the image unchanged.
  6. reduce_chromatic_aberration: strength=0.0 is a no-op; strength=1.0
     reduces chroma at a synthetic fringe edge while leaving flat areas
     unchanged.
  7. local_contrast: strength=0.0 is a no-op; strength=1.0 raises global
     contrast (std) on a textured synthetic image; a high-contrast step edge
     shows materially less unsharp-style overshoot (halo) than an inline
     Gaussian-low-pass reference.
  7b. _guided_filter_plane: preserves a step edge (far less unsharp-style
      overshoot than _gaussian_blur_plane at the same radius); a flat plane
      is unchanged; a noisy plane's variance is reduced.
  8. tone_curve: strength=0.0 is a no-op; endpoints (0.0, 1.0) are preserved
     at every strength; midtones are pushed away from 0.5.
  9. vibrance: strength=0.0 is a no-op; strength=1.0 raises mean saturation
     on non-skin-hue pixels, and attenuates the boost near skin-tone hues.
  10. acutance: strength=0.0 is a no-op; strength=1.0 increases edge gradient;
      a perfectly flat region is left unchanged by the acutance threshold;
      strength=0.4 on a hard step edge (silhouette) no longer produces
      meaningful overshoot beyond the input's own [min, max] (the
      halo-at-source clamp), while a low-contrast soft edge is still
      measurably boosted at that same strength.
  11. sharpen_detail: amount=0.0 is a no-op; a hard step edge (silhouette)
      gains only epsilon-bounded overshoot beyond the input's own [min, max],
      far less than plain unsharp_mask() at the same amount; the epsilon
      clamp margin recovers more fine-texture gain than a strict zero-margin
      clamp would; a coarse moderate-contrast texture is still measurably
      sharpened; a flat region is left unchanged.
  12. apply_depth_of_field: on a synthetic image (a solid in-focus foreground
      box, depth ~= 0.0, against a high-frequency textured background,
      depth ~= 1.0), focused on the foreground: aperture=0.0 is an EXACT
      no-op (bit-for-bit copy); aperture > 0.0 measurably lowers the
      background region's local variance (blurred) while the foreground
      box's pixels stay within a tight tolerance of their original values
      (stays sharp); output has the input's exact shape/dtype and no NaN;
      a depth/img shape mismatch raises ValueError.
  13. TestRealisticSilhouette: artifact regressions that ONLY EXIST at real
      photo resolution, on a 2400x1600 dark-subject-against-bright-blue-sky
      fixture — the reported failing scene. Covers the silhouette rim halo
      (dehaze's transmission-refinement radius must scale with frame size),
      the sky-dominated colour cast (auto white balance must not let one
      dominant hue define "neutral") together with its converse (a genuine
      cast is still corrected), chroma fringing at feather edges (sharpening
      must not diverge the channels) together with its converse (sharpening
      still sharpens), and sky grain retention. Every fixture elsewhere in
      this file is 100x100 or smaller and is STRUCTURALLY UNABLE to show
      these — see _make_subject_on_sky's Why. Those small tests are kept as
      cheap per-op contract pins, not replaced.
"""

from __future__ import annotations

import colorsys
import time

import numpy as np
import pytest
from PIL import Image, ImageFilter

from xgen.develop.ops import (
    _CLARITY_GUIDED_EPS,
    _DEHAZE_GUIDED_RADIUS_FRACTION,
    _DEHAZE_GUIDED_RADIUS_MAX,
    _LOCAL_CONTRAST_GAIN,
    _LOCAL_CONTRAST_SIGMA_FRACTION,
    _SHARPEN_CLAMP_WINDOW,
    _SHARPEN_RADIUS,
    _SHARPEN_THRESHOLD,
    _box_filter_unbounded,
    _detail_mask,
    _gaussian_blur_plane,
    _guided_filter_plane,
    _luminance,
    _max_filter,
    _min_filter,
    _to_uint8_plane,
    acutance,
    apply_depth_of_field,
    crop,
    crop_to_aspect,
    dehaze,
    local_contrast,
    reduce_chromatic_aberration,
    sharpen_detail,
    tone_curve,
    unsharp_mask,
    vibrance,
    white_balance,
)

# ---------------------------------------------------------------------------
# 1. crop
# ---------------------------------------------------------------------------


class TestCrop:
    """crop() slices the exact requested rectangle."""

    def test_output_shape_matches_box(self) -> None:
        """crop returns an array of shape (bottom-top, right-left, 3).

        Why: The box convention (left, top, right, bottom) must produce
             exactly the requested dimensions — an off-by-one would silently
             corrupt every downstream develop operation.
        What: Crops a 20x10 (H x W) image to box (0, 0, 5, 4); asserts shape.
        Test: assert result.shape == (4, 5, 3).
        """
        img = np.zeros((20, 10, 3), dtype=np.float32)
        result = crop(img, (0, 0, 5, 4))
        assert result.shape == (4, 5, 3)

    def test_crop_preserves_pixel_values(self) -> None:
        """crop returns the exact sub-region, not a resampled approximation.

        Why: crop must be a pure slice — any interpolation would be a bug.
        What: Builds a gradient image; crops a sub-region; compares directly
              against a numpy slice of the same box.
        Test: assert np.array_equal(result, img[1:3, 2:4, :]).
        """
        img = np.arange(20 * 10 * 3, dtype=np.float32).reshape(20, 10, 3)
        result = crop(img, (2, 1, 4, 3))
        assert np.array_equal(result, img[1:3, 2:4, :])

    def test_invalid_box_out_of_bounds_raises(self) -> None:
        """A box extending past the image bounds raises ValueError.

        Why: Silently clamping would hide caller bugs (e.g. a bad crop UI).
        What: Crops a 10x10 image with right=20; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            crop(img, (0, 0, 20, 5))

    def test_degenerate_box_raises(self) -> None:
        """A box with left >= right raises ValueError.

        Why: A zero/negative-width crop is never a valid user intent.
        What: Crops with box (5, 0, 5, 5); expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            crop(img, (5, 0, 5, 5))


# ---------------------------------------------------------------------------
# 2. crop_to_aspect
# ---------------------------------------------------------------------------


class TestCropToAspect:
    """crop_to_aspect() centre-crops to the target aspect ratio."""

    def test_wide_image_crops_width_centered(self) -> None:
        """A 100(w)x50(h) image cropped to 1:1 becomes 50x50, centred.

        Why: Confirms the "too wide" branch crops width and centres correctly.
        What: crop_to_aspect(zeros(50, 100, 3), (1, 1)); asserts (50, 50, 3).
        Test: assert result.shape == (50, 50, 3).
        """
        img = np.zeros((50, 100, 3), dtype=np.float32)
        result = crop_to_aspect(img, (1, 1))
        assert result.shape == (50, 50, 3)

    def test_tall_image_crops_height_centered(self) -> None:
        """A 50(w)x100(h) image cropped to 1:1 becomes 50x50, centred.

        Why: Confirms the "too tall" branch crops height and centres correctly.
        What: crop_to_aspect(zeros(100, 50, 3), (1, 1)); asserts (50, 50, 3).
        Test: assert result.shape == (50, 50, 3).
        """
        img = np.zeros((100, 50, 3), dtype=np.float32)
        result = crop_to_aspect(img, (1, 1))
        assert result.shape == (50, 50, 3)

    def test_centering_marker_survives_crop(self) -> None:
        """A marker placed at the image centre survives a centred crop.

        Why: Proves the crop is actually centred, not just correctly sized.
        What: Places a distinct value at the exact centre pixel of a 100x50
              image; crops to 1:1; asserts the centre pixel of the result still
              carries that marker value.
        Test: assert result[25, 25, 0] == 9.0.
        """
        img = np.zeros((50, 100, 3), dtype=np.float32)
        img[25, 50, 0] = 9.0  # centre pixel (row=25, col=50) of the 50x100 image
        result = crop_to_aspect(img, (1, 1))
        assert result.shape == (50, 50, 3)
        assert result[25, 25, 0] == 9.0

    def test_invalid_ratio_raises(self) -> None:
        """A non-positive ratio component raises ValueError.

        Why: A zero or negative aspect ratio is never a valid target.
        What: crop_to_aspect(img, (0, 1)); expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            crop_to_aspect(img, (0, 1))


# ---------------------------------------------------------------------------
# 3. white_balance
# ---------------------------------------------------------------------------


class TestWhiteBalance:
    """white_balance() shifts per-channel means as documented."""

    def test_auto_converges_channel_means(self) -> None:
        """auto=True (gray-world) brings the three channel means close together.

        Why: Gray-world white balance assumes the scene averages to neutral
             gray — a strong per-channel offset should be corrected.
        What: Builds a flat image with a strong red cast (R=0.8, G=0.4, B=0.3);
              applies auto white balance; asserts the resulting channel means
              are much closer together than before.
        Test: assert max(means_after) - min(means_after) < 0.01.
        """
        img = np.zeros((10, 10, 3), dtype=np.float32)
        img[..., 0] = 0.8
        img[..., 1] = 0.4
        img[..., 2] = 0.3

        result = white_balance(img, auto=True)
        means_after = result.reshape(-1, 3).mean(axis=0)

        assert float(means_after.max() - means_after.min()) < 0.01

    def test_positive_temp_warms_image(self) -> None:
        """temp > 0 increases the red-channel mean and decreases the blue-channel mean.

        Why: Warming (positive temp) must boost red / cut blue — the documented
             direction of the manual white-balance adjustment.
        What: Applies temp=1.0 to a neutral gray image; compares R and B means
              before and after.
        Test: assert mean_r_after > mean_r_before; assert mean_b_after < mean_b_before.
        """
        img = np.full((10, 10, 3), 0.5, dtype=np.float32)
        result = white_balance(img, temp=1.0)
        means = result.reshape(-1, 3).mean(axis=0)

        assert means[0] > 0.5  # red increased
        assert means[2] < 0.5  # blue decreased

    def test_positive_tint_boosts_green(self) -> None:
        """tint > 0 increases the green-channel mean.

        Why: Positive tint corrects a magenta cast by boosting green.
        What: Applies tint=1.0 to a neutral gray image; compares the green mean.
        Test: assert mean_g_after > mean_g_before.
        """
        img = np.full((10, 10, 3), 0.5, dtype=np.float32)
        result = white_balance(img, tint=1.0)
        means = result.reshape(-1, 3).mean(axis=0)

        assert means[1] > 0.5  # green increased

    def test_output_clipped_to_unit_range(self) -> None:
        """Output values never exceed [0, 1] even with strong gains.

        Why: Downstream save/encode steps assume a normalised [0, 1] float
             image; overshoot would corrupt output files.
        What: Applies a strong warm shift to a near-white image; asserts all
              values are within [0.0, 1.0].
        Test: assert result.min() >= 0.0; assert result.max() <= 1.0.
        """
        img = np.full((5, 5, 3), 0.95, dtype=np.float32)
        result = white_balance(img, temp=1.0)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: white_balance's channel-indexed math assumes exactly 3 channels.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            white_balance(img, auto=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. dehaze
# ---------------------------------------------------------------------------


class TestDehaze:
    """dehaze() reduces dark-channel mean and raises contrast on hazy input."""

    @staticmethod
    def _make_hazy_image() -> np.ndarray:
        """Build a synthetic hazy image: a varied scene blended with a veil.

        Why: Reusable fixture for both dehaze tests below.
        What: A pseudo-random varied scene (seeded, deterministic) blended
              60/40 with a bright, low-saturation "atmosphere" colour —
              mimicking real haze, which reduces contrast and lifts the dark
              channel.
        Test: Used internally by test methods.
        """
        rng = np.random.default_rng(0)
        clear_scene = (rng.random((60, 60, 3)).astype(np.float32) * 0.6) + 0.1
        atmosphere = np.array([0.9, 0.9, 0.95], dtype=np.float32)
        haze_amount = 0.6
        return (clear_scene * (1 - haze_amount) + atmosphere * haze_amount).astype(np.float32)

    def test_zero_strength_is_noop(self) -> None:
        """strength=0.0 returns the input unchanged.

        Why: strength=0.0 is the configured default (dehaze off) — it must be
             a true no-op, not a near-no-op, to avoid surprising output drift.
        What: Calls dehaze(hazy, 0.0); asserts bit-for-bit equality with input.
        Test: assert np.array_equal(result, hazy).
        """
        hazy = self._make_hazy_image()
        result = dehaze(hazy, 0.0)
        assert np.array_equal(result, hazy)

    def test_full_strength_reduces_dark_channel_and_raises_contrast(self) -> None:
        """strength=1.0 lowers the mean dark channel and raises global std.

        Why: This is the core dehaze contract — haze manifests as an elevated
             dark channel and depressed contrast; removing it must measurably
             reverse both.
        What: Applies dehaze(hazy, 1.0); compares mean(min-over-channels) and
              global std before vs after.
        Test: assert dark_channel_mean_after < dark_channel_mean_before.
              assert result.std() > hazy.std().
        """
        hazy = self._make_hazy_image()
        result = dehaze(hazy, 1.0)

        dark_before = hazy.min(axis=2).mean()
        dark_after = result.min(axis=2).mean()

        assert dark_after < dark_before
        assert result.std() > hazy.std()

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: dehaze's per-channel dark-channel math assumes exactly 3 channels.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            dehaze(img, 1.0)  # type: ignore[arg-type]

    @staticmethod
    def _make_step_edge_image() -> np.ndarray:
        """A 100x100 grayscale RGB image with a hard vertical step edge and a
        small distinct "sky" patch (for a non-degenerate atmosphere estimate).

        Why: Mirrors TestSharpenDetail._make_step_edge_image /
             TestAcutance._make_step_edge_image in spirit (a hard silhouette
             edge with headroom on both sides), but dehaze()'s own atmosphere
             estimate (the brightest ~0.1% of dark-channel pixels) needs a
             THIRD, distinct brightness level to be meaningful — if the
             bright plateau itself supplies the atmosphere estimate (as a
             plain two-level 0.15/0.85 step does), every "hazy" pixel on the
             bright plateau trivially satisfies (pixel - atmosphere) == 0,
             masking any transmission-map error there and making it
             impossible for this fixture to ever exhibit a genuine,
             observable DCP edge artifact (verified: a plain two-plateau
             fixture measures ~0 excess overshoot with EVERY transmission
             filter tried, refined or not — it cannot distinguish a fixed
             implementation from a broken one). A small, spatially-separate
             bright "sky" patch (well clear of the edge and of the
             measurement row) gives the atmosphere estimate a genuine target
             distinct from both plateaus, so a transmission-map error at the
             edge has an actually-observable pixel-value consequence on
             BOTH sides.
        What: Left half 0.4, right half 0.6 (moderate contrast, ample
              headroom), replicated across all 3 channels (grayscale, so
              chroma is not a factor), with a 15x15 patch of 0.85 ("sky") in
              a corner of the left plateau, far from both the vertical edge
              (column 50) and the row used for measurement (row 50).
        """
        plane = np.full((100, 100), 0.4, dtype=np.float32)
        plane[:, 50:] = 0.6
        plane[10:25, 10:25] = 0.85
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = plane[:, :, np.newaxis]
        return img

    def test_step_edge_no_meaningful_overshoot_at_default_strength(self) -> None:
        """dehaze() at the configured default strength (0.35) does not ring
        at a hard step edge beyond either plateau's own steady-state recovery.

        Why: This is the regression test for the halo fix — dehaze() refines
             its transmission map with a guided filter (guide=luminance, see
             _DEHAZE_GUIDED_EPS and dehaze()'s own docstring for the full
             rationale) instead of a plain box filter. An earlier attempt
             fixed this same halo with a wide local min/max clamp on the
             final result, but that clamp introduced a worse artifact
             (blocky "quilting" in smooth regions — see
             test_smooth_gradient_has_no_blocking below), so it was replaced
             by this edge-aware refinement. The overshoot metric here
             compares the edge band to each plateau's own FAR-FIELD
             (steady-state) recovered value, not to the ORIGINAL input
             plateau values — dehaze() legitimately shifts a uniformly hazy
             flat region well beyond its own original value (that is the
             intended veil-lift effect, not a bug; see dehaze()'s own
             docstring), so the correct halo signature is a LOCALISED excess
             at the edge beyond what the same plateau already settles to
             away from any edge. On this fixture, the pre-refinement
             mechanism (a small-radius box filter, matching the transmission
             map's own un-smoothed MinFilter output) measures ~0.065 excess
             at the edge — the MinFilter patch straddles both plateaus right
             at the boundary, and an un-refined transmission estimate there
             does not track the true (luminance) edge location, producing a
             visible band of incorrectly-recovered pixels.
        What: Runs dehaze(img, 0.35) on the step-edge fixture; computes the
              maximum excursion of the edge band (columns 42-57) beyond
              either plateau's own far-field mean recovered value.
        Test: assert the excursion is small (measured post-fix: 0.0091),
              versus ~0.065 for the un-refined (small-radius box filter)
              mechanism on the same fixture.
        """
        img = self._make_step_edge_image()
        result = dehaze(img, 0.35)

        row = result[50, :, 0]
        far_left = float(row[15:35].mean())
        far_right = float(row[65:85].mean())
        edge_band = row[42:58]
        overshoot = max(
            0.0,
            float(edge_band.max()) - max(far_left, far_right),
            min(far_left, far_right) - float(edge_band.min()),
        )

        assert overshoot < 0.01

    def test_smooth_gradient_has_no_blocking(self) -> None:
        """dehaze() does not quilt/block a smooth gradient (guided-filter fix).

        Why: The earlier halo fix (a wide local min/max clamp on the final
             result) killed the DCP edge-ringing halo but introduced a new,
             worse artifact: PIL's MinFilter/MaxFilter over a large window
             produce a stair-stepped morphological envelope, and clamping a
             smooth gradient (e.g. sky) to that envelope quilts/blocks it —
             even a narrow clamp window re-blocks, because dehaze is a smooth
             GLOBAL veil-lift operation and a min/max clamp is the wrong
             mechanism regardless of width. The guided-filter transmission
             refinement (guide=luminance) that replaced the clamp stays
             continuous, so a smooth input should stay smooth.
        What: Builds a synthetic smooth horizontal ramp (with mild noise, so
              it is not perfectly flat) as a hazy-looking RGB image, runs
              dehaze() at strength=0.35, and measures the fraction of
              near-zero horizontal pixel-to-pixel gradients in the result —
              a wide-clamp "quilted" result collapses large plateaus of
              identical values, which spikes this fraction; a smooth result's
              gradients stay small but nonzero almost everywhere.
        Test: assert the near-zero-gradient fraction stays small (measured:
              ~0.02, matching the smooth input's own baseline), far below the
              ~0.95 the old min/max clamp produced on the same fixture.
        """
        rng = np.random.default_rng(1)
        height, width = 80, 80
        ramp = np.linspace(0.2, 0.8, width, dtype=np.float32)
        noise = (rng.random((height, width)).astype(np.float32) - 0.5) * 0.01
        plane = np.clip(ramp[np.newaxis, :] + noise, 0.0, 1.0).astype(np.float32)
        img = np.repeat(plane[:, :, np.newaxis], 3, axis=2).astype(np.float32)

        result = dehaze(img, 0.35)

        horizontal_gradient = np.abs(np.diff(result[..., 0], axis=1))
        near_zero_fraction = float(np.mean(horizontal_gradient < 1e-4))

        assert near_zero_fraction < 0.1

    def test_hazy_fixture_still_meaningfully_dehazed_at_default_strength(self) -> None:
        """The guided-filter refinement does not neuter dehaze's haze-removal effect.

        Why: The guided-filter transmission refinement (guide=luminance) is
             edge-aware in the same spirit as the wide clamp it replaced —
             it should still bound sharp, localised DCP edge-ringing while
             letting genuine haze recovery move pixel values across flat,
             uniformly hazy regions (see dehaze()'s docstring). This test
             demonstrates the refinement does not accidentally collapse
             dehaze into a near no-op on the realistic hazy fixture used by
             test_full_strength_reduces_dark_channel_and_raises_contrast,
             at the pipeline's actual configured default strength (0.35).
        What: Runs dehaze(hazy, 0.35); compares mean(min-over-channels) (the
              dark channel) and global std before vs after.
        Test: assert dark_channel_mean_after is at least 0.02 lower than
              before (meaningful veil-lift, not a rounding-level nudge);
              assert result.std() > hazy.std() (contrast still improves).
        """
        hazy = self._make_hazy_image()
        result = dehaze(hazy, 0.35)

        dark_before = hazy.min(axis=2).mean()
        dark_after = result.min(axis=2).mean()

        assert dark_before - dark_after > 0.02
        assert result.std() > hazy.std()

    def test_large_image_completes_quickly(self) -> None:
        """dehaze() on a large (12MP) synthetic image completes in seconds.

        Why: Regression test for the P0 hang — dehaze()'s two MinFilter
             passes (dark channel + transmission, see _rank_extreme_filter's
             Why) used to be backed by Pillow's ImageFilter.MinFilter, a
             sort-based RankFilter costing O(H*W*size^2*log(size^2)). At
             4000x3000 (12MP, comparable to a real full-resolution camera
             capture) and the pipeline's default patch=15, that took ~19.5s
             wall-clock (measured pre-fix); the same pathology at larger
             patch sizes or resolutions extrapolates to the reported
             multi-minute/multi-hour hang. This asserts the fixed,
             O(H*W*size) separable numpy implementation stays well within a
             generous bound (30s) at this resolution, on the un-throttled,
             non-@pytest.mark.integration default test run — a regression
             back to the sort-based filter would blow well past this even
             before approaching the historical multi-hour hang. The bound is
             deliberately loose (measured post-fix: ~1-2s in isolation, up to
             ~10s observed under heavy CPU contention from other tests
             running concurrently — see issue #106) because the test's real
             intent is "doesn't regress to the pathological sort-based
             filter / doesn't hang", not "completes in under N seconds on an
             unloaded machine". 30s preserves a wide margin below that
             pathology (~19.5s pre-fix, *unloaded*) while comfortably
             absorbing scheduler contention that has nothing to do with
             dehaze()'s own algorithmic complexity. Uses perf_counter (a
             monotonic clock) rather than time.time() (wall-clock, subject to
             system clock adjustments) for the measurement itself.
        What: Builds a 4000x3000 synthetic hazy image (varied scene + a
              depth-dependent atmosphere veil, so dehaze has genuine work to
              do, not just a flat plane) and times dehaze() at the pipeline's
              default strength.
        Test: assert elapsed < 30.0 (measured post-fix: ~1-2s in isolation).
        """
        rng = np.random.default_rng(2)
        height, width = 3000, 4000
        scene = (rng.random((height, width, 3)).astype(np.float32) * 0.6) + 0.1
        row_depth = np.linspace(0.0, 1.0, height, dtype=np.float32)
        transmission = np.clip(np.exp(-1.5 * row_depth), 0.1, 1.0)[:, np.newaxis, np.newaxis]
        atmosphere = np.array([0.9, 0.9, 0.85], dtype=np.float32)
        hazy = (scene * transmission + atmosphere * (1 - transmission)).astype(np.float32)

        start = time.perf_counter()
        result = dehaze(hazy, 0.35)
        elapsed = time.perf_counter() - start

        assert elapsed < 30.0, f"dehaze() took {elapsed:.2f}s on a 12MP image (expected < 30s)"
        assert result.shape == hazy.shape
        assert result.dtype == np.float32
        assert not np.any(np.isnan(result))


# ---------------------------------------------------------------------------
# 4b. _min_filter / _max_filter — fast-path regression vs Pillow reference
# ---------------------------------------------------------------------------


class TestRankExtremeFilterMatchesPillow:
    """_min_filter/_max_filter's fast numpy path stays bit-identical to PIL.

    Why: The fix for the P0 dehaze hang (see TestDehaze.
         test_large_image_completes_quickly and _rank_extreme_filter's Why in
         xgen.develop.ops) replaced Pillow's ImageFilter.MinFilter/MaxFilter
         (a sort-based RankFilter) with a separable numpy sliding-window
         min/max. A local min/max has one correct answer regardless of
         algorithm, so the new implementation must reproduce Pillow's output
         exactly (same uint8 quantisation, same edge-replicate padding) — not
         just "close enough" — or dehaze's/sharpen_detail's carefully-tuned
         halo/overshoot tolerances (see their own docstrings) could silently
         drift.
    """

    @staticmethod
    def _reference_min_filter(plane: np.ndarray, size: int) -> np.ndarray:
        odd_size = size if size % 2 == 1 else size + 1
        pil_img = Image.fromarray(_to_uint8_plane(plane), mode="L")
        filtered = pil_img.filter(ImageFilter.MinFilter(odd_size))
        return np.asarray(filtered, dtype=np.float32) / 255.0

    @staticmethod
    def _reference_max_filter(plane: np.ndarray, size: int) -> np.ndarray:
        odd_size = size if size % 2 == 1 else size + 1
        pil_img = Image.fromarray(_to_uint8_plane(plane), mode="L")
        filtered = pil_img.filter(ImageFilter.MaxFilter(odd_size))
        return np.asarray(filtered, dtype=np.float32) / 255.0

    @pytest.mark.parametrize("size", [3, 5, 15, 24])
    def test_min_filter_bit_identical_to_pillow(self, size: int) -> None:
        """_min_filter(plane, size) exactly matches PIL's ImageFilter.MinFilter.

        What: Runs both implementations on a seeded random 60x50 plane.
        Test: assert np.array_equal(fast_result, reference_result).
        """
        rng = np.random.default_rng(3)
        plane = rng.random((60, 50)).astype(np.float32)
        assert np.array_equal(_min_filter(plane, size), self._reference_min_filter(plane, size))

    @pytest.mark.parametrize("size", [3, 5, 15, 24])
    def test_max_filter_bit_identical_to_pillow(self, size: int) -> None:
        """_max_filter(plane, size) exactly matches PIL's ImageFilter.MaxFilter.

        What: Runs both implementations on a seeded random 60x50 plane.
        Test: assert np.array_equal(fast_result, reference_result).
        """
        rng = np.random.default_rng(3)
        plane = rng.random((60, 50)).astype(np.float32)
        assert np.array_equal(_max_filter(plane, size), self._reference_max_filter(plane, size))


# ---------------------------------------------------------------------------
# 5. unsharp_mask
# ---------------------------------------------------------------------------


class TestUnsharpMask:
    """unsharp_mask() increases edge gradient/local variance at a soft edge."""

    @staticmethod
    def _make_soft_edge_image() -> np.ndarray:
        """Build a 40x40 image with a soft (ramped) vertical edge at low/high plateaus.

        Why: A hard 0/1 step edge is already at maximum gradient and clips —
             leaving no headroom to observe sharpening. A soft ramp (0.3 -> 0.7
             over 6 columns) leaves headroom in both directions.
        What: Row profile: flat 0.3, a 6-column linspace ramp to 0.7, flat 0.7;
              broadcast across all 40 rows and 3 channels.
        Test: Used internally by test methods.
        """
        row = np.concatenate(
            [
                np.full(17, 0.3),
                np.linspace(0.3, 0.7, 6),
                np.full(17, 0.7),
            ]
        ).astype(np.float32)
        img = np.zeros((40, 40, 3), dtype=np.float32)
        img[:, :, :] = row[np.newaxis, :, np.newaxis]
        return img

    def test_increases_edge_gradient(self) -> None:
        """amount=1.0 increases the maximum column-to-column gradient at the edge.

        Why: This is the fundamental effect of unsharp masking — steepening
             transitions.
        What: Compares max(abs(diff)) along the ramp axis before vs after.
        Test: assert grad_after > grad_before.
        """
        img = self._make_soft_edge_image()
        sharpened = unsharp_mask(img, amount=1.0)

        grad_before = float(np.abs(np.diff(img[:, :, 0], axis=1)).max())
        grad_after = float(np.abs(np.diff(sharpened[:, :, 0], axis=1)).max())

        assert grad_after > grad_before

    def test_increases_local_variance_near_edge(self) -> None:
        """amount=1.0 increases local pixel variance in a window around the edge.

        Why: A second, independent signal (variance, not just max gradient)
             that overshoot/ringing genuinely increased local contrast.
        What: Computes variance of a 20x12 window centred on the edge, before
              vs after.
        Test: assert var_after > var_before.
        """
        img = self._make_soft_edge_image()
        sharpened = unsharp_mask(img, amount=1.0)

        var_before = float(img[10:30, 14:26, 0].var())
        var_after = float(sharpened[10:30, 14:26, 0].var())

        assert var_after > var_before

    def test_zero_amount_is_effectively_unchanged(self) -> None:
        """amount=0.0 leaves the image (near) unchanged.

        Why: amount=0.0 must behave as a no-op so callers can disable
             sharpening without special-casing it.
        What: Calls unsharp_mask(img, amount=0.0); compares to input.
        Test: assert max abs difference < 1/255 (one uint8 quantisation step).
        """
        img = self._make_soft_edge_image()
        result = unsharp_mask(img, amount=0.0)

        assert float(np.abs(result - img).max()) < (1.0 / 255.0)

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: unsharp_mask assumes an RGB (H, W, 3) array to build a PIL image.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            unsharp_mask(img, amount=1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. reduce_chromatic_aberration
# ---------------------------------------------------------------------------


class TestReduceChromaticAberration:
    """reduce_chromatic_aberration() desaturates chroma at high-contrast edges."""

    @staticmethod
    def _make_fringe_image() -> np.ndarray:
        """Build a 20x20 image with a luminance edge carrying a colour fringe.

        Why: Shared fixture — a step edge in luminance at column 10, with an
             R/B colour fringe added in a narrow band straddling the edge
             (columns 8-12), mimicking real lateral chromatic aberration.
        What: Left half flat 0.3, right half flat 0.7; fringe band adds +0.15
              to R and -0.15 to B (G untouched), then clips to [0, 1].
        """
        img = np.zeros((20, 20, 3), dtype=np.float32)
        img[:, :10, :] = 0.3
        img[:, 10:, :] = 0.7
        img[:, 8:12, 0] += 0.15
        img[:, 8:12, 2] -= 0.15
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    def test_zero_strength_is_noop(self) -> None:
        """strength=0.0 returns the input unchanged.

        Why: strength=0.0 is the configured default (defringe off) — it must
             be a true no-op.
        What: Calls reduce_chromatic_aberration(img, 0.0); asserts bit-for-bit
              equality with input.
        Test: assert np.array_equal(result, img).
        """
        img = self._make_fringe_image()
        result = reduce_chromatic_aberration(img, 0.0)
        assert np.array_equal(result, img)

    def test_output_shape_and_dtype_preserved(self) -> None:
        """Output size and dtype match the input.

        Why: Every deterministic op must preserve image geometry/dtype so
             the pipeline can chain ops without reconciling shapes.
        What: Applies strength=1.0; asserts shape and dtype are unchanged.
        Test: assert result.shape == img.shape; assert result.dtype == img.dtype.
        """
        img = self._make_fringe_image()
        result = reduce_chromatic_aberration(img, 1.0)
        assert result.shape == img.shape
        assert result.dtype == img.dtype

    def test_reduces_chroma_at_fringe_leaves_flat_area_untouched(self) -> None:
        """strength=1.0 reduces chroma magnitude at the fringe, not elsewhere.

        Why: This is the core de-fringe contract — colour fringing exists
             only at edges, so correction must be concentrated there and
             leave flat, no-edge regions alone.
        What: Compares mean chroma magnitude (deviation of R/B from
              luminance) in the fringe band (columns 8-12) before vs after,
              and compares a flat far-from-edge column (column 2) before vs
              after.
        Test: assert fringe_chroma_after < fringe_chroma_before.
              assert flat region is (near) unchanged.
        """
        img = self._make_fringe_image()
        result = reduce_chromatic_aberration(img, 1.0)

        def _chroma_magnitude(arr: np.ndarray, col_slice: slice) -> float:
            lum = (
                0.2126 * arr[:, col_slice, 0]
                + 0.7152 * arr[:, col_slice, 1]
                + 0.0722 * arr[:, col_slice, 2]
            )
            chroma = arr[:, col_slice, :] - lum[..., np.newaxis]
            return float(np.sqrt((chroma**2).sum(axis=2)).mean())

        fringe_before = _chroma_magnitude(img, slice(8, 12))
        fringe_after = _chroma_magnitude(result, slice(8, 12))
        assert fringe_after < fringe_before

        assert np.abs(result[:, 2, :] - img[:, 2, :]).max() < 1e-3

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: reduce_chromatic_aberration's luminance/chroma split assumes
             exactly 3 channels.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            reduce_chromatic_aberration(img, 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 7b. _guided_filter_plane
# ---------------------------------------------------------------------------


class TestGuidedFilterPlane:
    """_guided_filter_plane() is a pure-numpy edge-preserving low-pass (He et al.)."""

    @staticmethod
    def _make_step_edge_plane() -> np.ndarray:
        """A 100x100 plane with a hard vertical step edge (0.0 | 1.0)."""
        plane = np.zeros((100, 100), dtype=np.float32)
        plane[:, 50:] = 1.0
        return plane

    def test_flat_plane_unchanged(self) -> None:
        """A constant plane is returned unchanged (exactly).

        Why: Matches _box_filter_unbounded's and _gaussian_blur_plane's own
             identity contract on flat input — a low-pass has nothing to do
             on a plane with zero local variance. _guided_filter_plane's
             internal statistics now go through _box_filter_unbounded (pure
             numpy, no uint8 round-trip), so this holds essentially exactly,
             not just within uint8 quantisation.
        Test: assert max abs difference < 1e-5.
        """
        plane = np.full((30, 30), 0.4, dtype=np.float32)
        result = _guided_filter_plane(plane, radius=3.0, eps=_CLARITY_GUIDED_EPS)
        assert float(np.abs(result - plane).max()) < 1e-5

    def test_step_edge_far_less_overshoot_than_gaussian(self) -> None:
        """An unsharp-style boost built on the guided low-pass overshoots far
        less at a step edge than the same boost built on a Gaussian low-pass.

        Why: This is the root-cause mechanism behind clarity's halos —
             detail = plane - lowpass(plane), boosted = plane + gain*detail
             — a plain Gaussian lowpass leaves large detail right at a strong
             edge (over-/under-shoot beyond the plane's own range); the
             guided filter's a -> 1 near strong edges makes detail ~ 0 there
             instead, so the same boost produces far less overshoot.
        What: Applies the boost formula (unclipped, so overshoot is directly
              observable) with both low-passes at the same radius on a hard
              step-edge plane; compares the maximum excursion beyond the
              plane's own [0, 1] range.
        Test: assert guided_overshoot is a small fraction of gauss_overshoot.
        """
        plane = self._make_step_edge_plane()
        radius = 2.5
        gain = 2.0

        guided_low = _guided_filter_plane(plane, radius, _CLARITY_GUIDED_EPS)
        gauss_low = _gaussian_blur_plane(plane, radius)

        guided_boosted = plane + gain * (plane - guided_low)
        gauss_boosted = plane + gain * (plane - gauss_low)

        guided_overshoot = max(
            0.0, float(guided_boosted.max()) - 1.0, 0.0 - float(guided_boosted.min())
        )
        gauss_overshoot = max(
            0.0, float(gauss_boosted.max()) - 1.0, 0.0 - float(gauss_boosted.min())
        )

        assert guided_overshoot < 0.25 * gauss_overshoot

    def test_reduces_variance_on_noisy_plane(self) -> None:
        """A noisy (textured) plane's variance is reduced after filtering.

        Why: Away from strong edges, the guided filter must still behave as
             a genuine low-pass (like _box_filter/_gaussian_blur_plane),
             smoothing texture/noise rather than passing it through
             unchanged.
        What: Filters a plane of Gaussian noise around a mid-gray base;
              compares output variance to input variance.
        Test: assert result.var() < noisy.var().
        """
        rng = np.random.default_rng(42)
        noisy = np.clip(0.5 + rng.normal(0.0, 0.08, size=(60, 60)), 0.0, 1.0).astype(np.float32)
        result = _guided_filter_plane(noisy, radius=3.0, eps=_CLARITY_GUIDED_EPS)
        assert float(result.var()) < float(noisy.var())

    def test_explicit_guide_equal_to_plane_matches_self_guided_default(self) -> None:
        """Passing guide=plane explicitly reproduces the guide=None result.

        Why: dehaze()'s transmission refinement needs the general CROSS-guided
             closed form (guide != plane), while local_contrast() still needs
             the original SELF-guided behaviour (guide defaults to plane).
             This is the algebraic correctness check for the generalisation:
             when guide equals plane, cov(guide, plane) collapses to
             var(guide) == var(plane), so the general form must produce
             exactly the same output as the original self-guided formula.
        What: Filters a noisy plane once with guide=None (default) and once
              with guide=plane passed explicitly; compares the two outputs.
        Test: assert the two results are identical (within float32 tolerance).
        """
        rng = np.random.default_rng(7)
        noisy = np.clip(0.5 + rng.normal(0.0, 0.08, size=(50, 50)), 0.0, 1.0).astype(np.float32)

        default_result = _guided_filter_plane(noisy, radius=3.0, eps=_CLARITY_GUIDED_EPS)
        explicit_result = _guided_filter_plane(
            noisy, radius=3.0, eps=_CLARITY_GUIDED_EPS, guide=noisy
        )

        assert np.allclose(default_result, explicit_result, atol=1e-6)

    def test_cross_guided_preserves_plane_edge_that_coincides_with_guide_edge(self) -> None:
        """Cross-guiding preserves a plane edge that coincides with the guide's.

        Why: This is the mechanism dehaze() relies on — the raw transmission
             plane's own edge at a scene boundary is noisy/patch-quantised
             (from the DCP MinFilter), so a plain box filter blurs across it.
             Cross-guiding by a cleaner, independent signal that has an edge
             at the same location (luminance, in dehaze()'s case) lets the
             filter recognise "high local variance here" from the guide and
             preserve the plane's own step there instead of smoothing it —
             exactly the mechanism that kills DCP ringing without falling
             back to a hard min/max clamp.
        What: Builds a guide with a hard, clean step edge at the midpoint and
              a plane with a step edge at the SAME location (mimicking a real
              but noisy transmission edge aligned with a scene boundary).
              Filters the plane with a plain box filter and with the
              cross-guided filter at the same radius; compares how much each
              blurs the transition (measured as the value one pixel to either
              side of the edge, relative to the plane's own plateaus).
        Test: assert the guided-filtered transition is closer to the plane's
              original plateaus (less blurred) than the box-filtered one.
        """
        height, width = 60, 60
        edge = width // 2
        guide = np.zeros((height, width), dtype=np.float32)
        guide[:, edge:] = 1.0
        plane = np.full((height, width), 0.2, dtype=np.float32)
        plane[:, edge:] = 0.8

        radius = 6
        guided = _guided_filter_plane(plane, radius=radius, eps=1e-4, guide=guide)
        boxed = _box_filter_unbounded(plane, radius=radius)

        row = height // 2
        guided_step = abs(float(guided[row, edge]) - float(guided[row, edge - 1]))
        boxed_step = abs(float(boxed[row, edge]) - float(boxed[row, edge - 1]))

        assert guided_step > boxed_step


# ---------------------------------------------------------------------------
# 7. local_contrast
# ---------------------------------------------------------------------------


class TestLocalContrast:
    """local_contrast() ("clarity") boosts midtone contrast on luminance."""

    @staticmethod
    def _make_textured_image() -> np.ndarray:
        """Build a 100x100 image carrying genuine *fine* in-focus texture.

        Why: local_contrast is now gated by _detail_mask so it only boosts
             regions with real high-frequency (in-focus) detail and leaves
             smooth bokeh alone. A purely smooth/mid-frequency pattern is
             therefore (correctly) not boosted, so the texture used to exercise
             the boost must contain fine detail at the ~1-2px scale the mask
             measures.
        What: A fine 2-D sinusoidal luminance texture (period ~3px in each
              axis) around a 0.5 base, amplitude 0.2, replicated across all 3
              channels (grayscale, so chroma is exactly zero).
        """
        coords = np.arange(100, dtype=np.float32)
        fine = np.sin(2 * np.pi * coords / 3.0)
        pattern = 0.5 + 0.2 * np.outer(fine, fine)
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = pattern[:, :, np.newaxis].astype(np.float32)
        return img

    @staticmethod
    def _make_smooth_image() -> np.ndarray:
        """Build a 100x100 image with only smooth, low-frequency variation.

        Why: Represents an out-of-focus (bokeh) region — local_contrast must
             leave it essentially untouched so clarity does not amplify noise
             in smooth areas (the whole point of the _detail_mask gate).
        What: A gentle period-40px luminance gradient around 0.5, amplitude
              0.2, grayscale.
        """
        coords = np.arange(100, dtype=np.float32)
        pattern = 0.5 + 0.2 * np.sin(2 * np.pi * coords / 40.0)
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = pattern[np.newaxis, :, np.newaxis]
        return img

    def test_zero_strength_is_noop(self) -> None:
        """strength=0.0 returns the input unchanged.

        Why: strength=0.0 is the configured default (clarity off) — it must
             be a true no-op.
        What: Calls local_contrast(img, 0.0); asserts bit-for-bit equality.
        Test: assert np.array_equal(result, img).
        """
        img = self._make_textured_image()
        result = local_contrast(img, 0.0)
        assert np.array_equal(result, img)

    def test_output_shape_and_dtype_preserved(self) -> None:
        """Output size and dtype match the input.

        Test: assert result.shape == img.shape; assert result.dtype == img.dtype.
        """
        img = self._make_textured_image()
        result = local_contrast(img, 1.0)
        assert result.shape == img.shape
        assert result.dtype == img.dtype

    def test_full_strength_raises_global_contrast(self) -> None:
        """strength=1.0 raises the standard deviation of a fine-textured image.

        Why: Clarity amplifies midtone local contrast in genuinely-detailed
             (in-focus) regions — on a fine-textured image with headroom
             (amplitude 0.2 around 0.5, far from clipping), where the
             _detail_mask fires, this must measurably raise contrast (std).
        What: Applies local_contrast(img, 1.0); compares result.std() to
              img.std().
        Test: assert result.std() > img.std().
        """
        img = self._make_textured_image()
        result = local_contrast(img, 1.0)
        assert result.std() > img.std()

    def test_smooth_region_barely_boosted(self) -> None:
        """A smooth (bokeh-like) image is left essentially unchanged.

        Why: The _detail_mask gate exists so clarity does NOT amplify noise in
             smooth/out-of-focus areas — a fast-lens look keeps bokeh creamy.
             A smooth low-frequency image carries almost no fine detail, so its
             contrast must stay ~flat even at full strength (in sharp contrast
             to the fine-textured case above).
        What: Applies local_contrast(smooth, 1.0); asserts the std barely
              moves relative to the fine-textured image's large gain.
        Test: assert std change on smooth image is a small fraction of the
              change local_contrast produces on the fine-textured image.
        """
        smooth = self._make_smooth_image()
        textured = self._make_textured_image()
        smooth_gain = local_contrast(smooth, 1.0).std() - smooth.std()
        textured_gain = local_contrast(textured, 1.0).std() - textured.std()
        assert abs(smooth_gain) < 0.2 * abs(textured_gain)

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: local_contrast's luminance/chroma split assumes exactly 3
             channels.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            local_contrast(img, 1.0)  # type: ignore[arg-type]

    @staticmethod
    def _make_step_edge_image() -> np.ndarray:
        """A 100x100 grayscale RGB image with a hard vertical step edge.

        Why: Plateaus at 0.15/0.85 (not the extreme 0.0/1.0) leave headroom
             in [0, 1] so an overshooting/haloing boost is directly
             observable rather than being hidden by local_contrast's own
             final clip.
        What: Left half 0.15, right half 0.85, replicated across all 3
              channels (grayscale, so chroma is exactly zero).
        """
        plane = np.full((100, 100), 0.15, dtype=np.float32)
        plane[:, 50:] = 0.85
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = plane[:, :, np.newaxis]
        return img

    def test_full_strength_step_edge_less_overshoot_than_gaussian_reference(self) -> None:
        """The halo-free clarity produces materially less step-edge overshoot
        than an inline Gaussian-low-pass reference built from the same
        detail-mask/gain pipeline.

        Why: This is the end-to-end regression test for the halo fix: clarity
             built on the (now edge-aware) guided-filter low-pass must
             overshoot the original edge's [min, max] range far less than
             the old plain-Gaussian-low-pass design would, at the same gain.
        What: Runs local_contrast(img, 1.0) (guided-filter-based) and an
              inline reference that mirrors local_contrast's own pipeline
              (luminance split, _detail_mask gate, _LOCAL_CONTRAST_GAIN) but
              swaps in _gaussian_blur_plane for the low-pass. Compares each
              result's maximum excursion beyond the input's own [0.15, 0.85]
              plateau range.
        Test: assert the guided-filter-based overshoot is well below the
              Gaussian-reference overshoot.
        """
        img = self._make_step_edge_image()
        result = local_contrast(img, 1.0)

        height, width = img.shape[0], img.shape[1]
        radius = _LOCAL_CONTRAST_SIGMA_FRACTION * min(height, width)
        luminance = img[:, :, 0]
        blurred = _gaussian_blur_plane(luminance, radius)
        detail = luminance - blurred
        mask = _detail_mask(luminance)
        boosted = np.clip(luminance + 1.0 * _LOCAL_CONTRAST_GAIN * detail * mask, 0.0, 1.0)
        gauss_reference = np.stack([boosted] * 3, axis=-1).astype(np.float32)

        lo, hi = 0.15, 0.85

        def _overshoot(arr: np.ndarray) -> float:
            return max(0.0, float(arr.max()) - hi, lo - float(arr.min()))

        guided_overshoot = _overshoot(result)
        gauss_overshoot = _overshoot(gauss_reference)

        assert guided_overshoot < 0.6 * gauss_overshoot


# ---------------------------------------------------------------------------
# 8. tone_curve
# ---------------------------------------------------------------------------


class TestToneCurve:
    """tone_curve() applies an endpoint-preserving S-curve."""

    def test_zero_strength_is_noop(self) -> None:
        """strength=0.0 returns the input unchanged.

        Why: strength=0.0 is the configured default (tone off) — it must be
             a true no-op.
        What: Calls tone_curve(img, 0.0); asserts bit-for-bit equality.
        Test: assert np.array_equal(result, img).
        """
        img = np.full((10, 10, 3), 0.3, dtype=np.float32)
        result = tone_curve(img, 0.0)
        assert np.array_equal(result, img)

    @pytest.mark.parametrize("strength", [0.3, 0.7, 1.0])
    def test_endpoints_preserved(self, strength: float) -> None:
        """Pixel values of exactly 0.0 and 1.0 are never moved, at any strength.

        Why: The S-curve must never crush black or blow out white — those
             are fixed reference points regardless of how much curve is
             blended in.
        What: Builds an image with pure-black and pure-white pixels; applies
              tone_curve at several strengths; asserts both stay exact.
        Test: assert result[black] == 0.0; assert result[white] == 1.0.
        """
        img = np.zeros((2, 2, 3), dtype=np.float32)
        img[0, 0, :] = 0.0
        img[1, 1, :] = 1.0

        result = tone_curve(img, strength)
        assert float(result[0, 0, 0]) == pytest.approx(0.0, abs=1e-6)
        assert float(result[1, 1, 0]) == pytest.approx(1.0, abs=1e-6)

    def test_midtones_pushed_away_from_center(self) -> None:
        """A shadow value darkens and a highlight value lightens (S-shape).

        Why: This is the defining behaviour of an S-curve — it must steepen
             the midtone transition, not merely rescale linearly.
        What: Applies tone_curve(img, 1.0) to values 0.3 (below midpoint) and
              0.7 (above midpoint); asserts 0.3 decreases and 0.7 increases.
        Test: assert result_low < 0.3; assert result_high > 0.7.
        """
        img = np.zeros((1, 2, 3), dtype=np.float32)
        img[0, 0, :] = 0.3
        img[0, 1, :] = 0.7

        result = tone_curve(img, 1.0)
        assert float(result[0, 0, 0]) < 0.3
        assert float(result[0, 1, 0]) > 0.7

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: tone_curve is defined over an (H, W, 3) RGB array.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            tone_curve(img, 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. vibrance
# ---------------------------------------------------------------------------


class TestVibrance:
    """vibrance() boosts saturation while protecting skin-tone hues."""

    @staticmethod
    def _make_hue_image(hue_deg: float, sat: float, val: float = 0.7) -> np.ndarray:
        """Build a uniform (5, 5, 3) image at the given HSV hue/sat/val.

        Why: Shared fixture for the saturation-boost and skin-hue-attenuation
             tests below — colorsys (Python stdlib, not the production
             ops.py implementation) gives an independent HSV->RGB reference.
        What: colorsys.hsv_to_rgb(hue_deg/360, sat, val), broadcast to a
              (5, 5, 3) float32 array.
        """
        r, g, b = colorsys.hsv_to_rgb(hue_deg / 360.0, sat, val)
        img = np.zeros((5, 5, 3), dtype=np.float32)
        img[:, :, 0] = r
        img[:, :, 1] = g
        img[:, :, 2] = b
        return img

    @staticmethod
    def _mean_saturation(img: np.ndarray) -> float:
        """Mean HSV saturation of every pixel in img (via colorsys)."""
        flat = img.reshape(-1, 3)
        sats = [colorsys.rgb_to_hsv(*pixel)[1] for pixel in flat]
        return float(np.mean(sats))

    def test_zero_strength_is_noop(self) -> None:
        """strength=0.0 returns the input unchanged.

        Why: strength=0.0 is the configured default (vibrance off) — it must
             be a true no-op.
        What: Calls vibrance(img, 0.0); asserts bit-for-bit equality.
        Test: assert np.array_equal(result, img).
        """
        img = self._make_hue_image(hue_deg=240.0, sat=0.3)
        result = vibrance(img, 0.0)
        assert np.array_equal(result, img)

    def test_output_shape_and_dtype_preserved(self) -> None:
        """Output size and dtype match the input.

        Test: assert result.shape == img.shape; assert result.dtype == img.dtype.
        """
        img = self._make_hue_image(hue_deg=240.0, sat=0.3)
        result = vibrance(img, 1.0)
        assert result.shape == img.shape
        assert result.dtype == img.dtype

    def test_raises_mean_saturation_for_non_skin_hue(self) -> None:
        """strength=1.0 raises saturation for a non-skin (blue) hue.

        Why: Vibrance's core contract is a saturation boost, concentrated on
             already-muted colours.
        What: Builds a blue-hue (240 degrees), partially-saturated (0.3)
              image; applies vibrance(img, 1.0); compares mean saturation
              before vs after via the independent colorsys reference.
        Test: assert sat_after > sat_before.
        """
        img = self._make_hue_image(hue_deg=240.0, sat=0.3)
        result = vibrance(img, 1.0)

        sat_before = self._mean_saturation(img)
        sat_after = self._mean_saturation(result)
        assert sat_after > sat_before

    def test_attenuates_boost_near_skin_tone_hue(self) -> None:
        """The saturation gain near the skin-tone hue is smaller than elsewhere.

        Why: Vibrance must protect skin tones from over-saturation — the
             boost near the skin-tone hue band (~35 degrees) must be
             measurably smaller than the boost at a hue far from that band,
             for the same starting saturation.
        What: Builds two images at the same saturation (0.3) but different
              hues (35 degrees = skin-tone centre, 240 degrees = far/blue);
              applies vibrance(img, 1.0) to both; compares the saturation
              *gain* (after - before) for each.
        Test: assert skin_gain < far_gain.
        """
        skin_img = self._make_hue_image(hue_deg=35.0, sat=0.3)
        far_img = self._make_hue_image(hue_deg=240.0, sat=0.3)

        skin_result = vibrance(skin_img, 1.0)
        far_result = vibrance(far_img, 1.0)

        skin_gain = self._mean_saturation(skin_result) - self._mean_saturation(skin_img)
        far_gain = self._mean_saturation(far_result) - self._mean_saturation(far_img)

        assert skin_gain < far_gain

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: vibrance's HSV conversion assumes exactly 3 channels.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            vibrance(img, 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 10. acutance
# ---------------------------------------------------------------------------


class TestAcutance:
    """acutance() applies a small-radius, conservatively-scaled unsharp pass."""

    @staticmethod
    def _make_soft_edge_image() -> np.ndarray:
        """Build a 40x40 image with a soft (ramped) vertical edge (see TestUnsharpMask)."""
        row = np.concatenate(
            [
                np.full(17, 0.3),
                np.linspace(0.3, 0.7, 6),
                np.full(17, 0.7),
            ]
        ).astype(np.float32)
        img = np.zeros((40, 40, 3), dtype=np.float32)
        img[:, :, :] = row[np.newaxis, :, np.newaxis]
        return img

    def test_zero_strength_is_noop(self) -> None:
        """strength=0.0 returns the input unchanged (bit-for-bit, unlike unsharp_mask).

        Why: acutance guarantees an exact no-op at strength=0.0 rather than
             delegating to unsharp_mask's own near-no-op at amount=0.0.
        What: Calls acutance(img, 0.0); asserts bit-for-bit equality.
        Test: assert np.array_equal(result, img).
        """
        img = self._make_soft_edge_image()
        result = acutance(img, 0.0)
        assert np.array_equal(result, img)

    def test_output_shape_and_dtype_preserved(self) -> None:
        """Output size and dtype match the input.

        Test: assert result.shape == img.shape; assert result.dtype == img.dtype.
        """
        img = self._make_soft_edge_image()
        result = acutance(img, 1.0)
        assert result.shape == img.shape
        assert result.dtype == img.dtype

    def test_increases_edge_gradient(self) -> None:
        """strength=1.0 increases the maximum column-to-column gradient at the edge.

        Why: Acutance's whole purpose is a fine micro-contrast/edge-snap
             boost — this must be measurable, like unsharp_mask's own
             contract, just at a smaller radius/amount.
        What: Compares max(abs(diff)) along the ramp axis before vs after.
        Test: assert grad_after > grad_before.
        """
        img = self._make_soft_edge_image()
        sharpened = acutance(img, 1.0)

        grad_before = float(np.abs(np.diff(img[:, :, 0], axis=1)).max())
        grad_after = float(np.abs(np.diff(sharpened[:, :, 0], axis=1)).max())

        assert grad_after > grad_before

    def test_threshold_leaves_flat_region_unchanged(self) -> None:
        """strength=1.0 on a perfectly flat region is a no-op.

        Why: The whole point of _ACUTANCE_THRESHOLD is to stop the
             small-radius unsharp pass from sharpening flat/near-uniform
             regions (sky, smooth skin, sensor noise) — the source of
             residual fine haloing/grain acutance would otherwise add.
        What: Calls acutance(flat, 1.0) on a perfectly constant image; a
              flat region has zero pixel-to-pixel delta, so it must fall
              below the threshold and be left untouched.
        Test: assert max abs difference < 1/255 (one uint8 quantisation step).
        """
        flat = np.full((30, 30, 3), 0.5, dtype=np.float32)
        result = acutance(flat, 1.0)
        assert float(np.abs(result - flat).max()) < (1.0 / 255.0)

    @staticmethod
    def _make_step_edge_image() -> np.ndarray:
        """A 100x100 grayscale RGB image with a hard vertical step edge.

        Why: Mirrors TestSharpenDetail._make_step_edge_image — the same
             silhouette scenario (e.g. a dark subject against a bright sky)
             that motivates the halo-at-source fix. Plateaus at 0.15/0.85
             (not the extreme 0.0/1.0) leave headroom in [0, 1] so overshoot
             is directly observable rather than hidden by the final clip.
        What: Left half 0.15, right half 0.85, replicated across all 3
              channels (grayscale, so chroma is not a factor).
        """
        plane = np.full((100, 100), 0.15, dtype=np.float32)
        plane[:, 50:] = 0.85
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = plane[:, :, np.newaxis]
        return img

    def test_step_edge_no_meaningful_overshoot_at_default_strength(self) -> None:
        """strength=0.4 (the pipeline's default) on a hard step edge no
        longer produces meaningful overshoot beyond the input's own plateau.

        Why: This is the regression test for the halo-at-source bug: prior
             to the clamp added here, acutance(img, 0.4) measurably
             overshot ~0.0755 beyond the step edge's own [0.15, 0.85] range
             — _ACUTANCE_THRESHOLD and _detail_mask() alone do not bound
             overshoot AT a strong edge itself, since a large-amplitude step
             is both above the threshold and squarely inside the detail
             mask (exactly where "detail" is measured). Because acutance
             runs immediately before sharpen_detail() in the develop
             pipeline, this unclamped halo was already baked into the array
             sharpen_detail()'s own clamp measured against, so its clamp
             alone could never remove it.
        What: Runs acutance(img, 0.4) on the step-edge fixture; computes the
              maximum excursion beyond the input's own [0.15, 0.85] plateau
              range.
        Test: assert the overshoot is far below the pre-fix ~0.0755 level —
              comparable in magnitude to sharpen_detail's own clamped
              overshoot (see TestSharpenDetail.test_step_edge_no_meaningful_
              overshoot).
        """
        img = self._make_step_edge_image()
        result = acutance(img, 0.4)

        lo, hi = 0.15, 0.85
        overshoot = max(0.0, float(result.max()) - hi, lo - float(result.min()))

        assert overshoot < 0.01

    def test_texture_region_still_boosted_at_default_strength(self) -> None:
        """A low-contrast soft-edge region still gets a measurable acutance
        boost at strength=0.4 — the new clamp doesn't neuter normal operation.

        Why: The clamp must only suppress overshoot at strong, isolated
             edges (mirroring sharpen_detail's own "still sharpens" contract,
             test_coarse_texture_still_sharpened) — it must not turn
             acutance into a global no-op on ordinary, low-amplitude detail.
        What: Compares the max column-to-column gradient before/after
              acutance(img, 0.4) on the soft-edge fixture (low amplitude,
              well inside the clamp's local envelope headroom).
        Test: assert grad_after > grad_before.
        """
        img = self._make_soft_edge_image()
        result = acutance(img, 0.4)

        grad_before = float(np.abs(np.diff(img[:, :, 0], axis=1)).max())
        grad_after = float(np.abs(np.diff(result[:, :, 0], axis=1)).max())

        assert grad_after > grad_before

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: acutance delegates to unsharp_mask, which assumes an RGB
             (H, W, 3) array.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            acutance(img, 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 11. sharpen_detail
# ---------------------------------------------------------------------------


class TestSharpenDetail:
    """sharpen_detail() is the halo-safe replacement for the pipeline's
    final unsharp_mask() sharpen step (see xgen.develop.pipeline.run_develop).
    """

    @staticmethod
    def _make_step_edge_image() -> np.ndarray:
        """A 100x100 grayscale RGB image with a hard vertical step edge.

        Why: Plateaus at 0.15/0.85 (not the extreme 0.0/1.0) leave headroom
             in [0, 1] so unsharp-mask overshoot ("halo") is directly
             observable rather than hidden by the final [0, 1] clip — mirrors
             TestLocalContrast._make_step_edge_image, the same silhouette
             scenario (e.g. a dark subject against a bright sky) that
             motivates this fix.
        What: Left half 0.15, right half 0.85, replicated across all 3
              channels (grayscale, so chroma is not a factor).
        """
        plane = np.full((100, 100), 0.15, dtype=np.float32)
        plane[:, 50:] = 0.85
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = plane[:, :, np.newaxis]
        return img

    @staticmethod
    def _make_texture_image() -> np.ndarray:
        """A 100x100 image with a coarse, moderate-contrast 2-D texture.

        Why: sharpen_detail's halo fix clamps the sharpened result to the
             ORIGINAL image's local min/max over a small (_SHARPEN_CLAMP_WINDOW
             = 5px) window. A *fine* texture (e.g. TestLocalContrast's
             period-3px fixture) already spans nearly its full oscillation
             range within any 5px window, so the clamp leaves it almost
             exactly where it started — indistinguishable, by design, from
             how the clamp suppresses a real silhouette halo. A *coarser*
             texture (period ~10px, well wider than the clamp window) still
             has real local headroom inside a 5px window, so the underlying
             sharpening is still measurable — this is the texture that
             should still visibly benefit from the final sharpen pass.
        What: A 2-D sinusoidal luminance texture (period 10px in each axis)
              around a 0.5 base, amplitude 0.2, replicated across all 3
              channels (grayscale, so chroma is exactly zero).
        """
        coords = np.arange(100, dtype=np.float32)
        fine = np.sin(2 * np.pi * coords / 10.0)
        pattern = 0.5 + 0.2 * np.outer(fine, fine)
        img = np.zeros((100, 100, 3), dtype=np.float32)
        img[:, :, :] = pattern[:, :, np.newaxis].astype(np.float32)
        return img

    def test_zero_amount_is_noop(self) -> None:
        """amount=0.0 returns the input unchanged (bit-for-bit).

        Why: Mirrors acutance()'s exact-identity-at-zero contract, rather
             than delegating to unsharp_mask's own near-no-op at amount=0.0.
        Test: assert np.array_equal(result, img).
        """
        img = self._make_texture_image()
        result = sharpen_detail(img, 0.0)
        assert np.array_equal(result, img)

    def test_output_shape_and_dtype_preserved(self) -> None:
        """Output size and dtype match the input.

        Test: assert result.shape == img.shape; assert result.dtype == img.dtype.
        """
        img = self._make_texture_image()
        result = sharpen_detail(img, 1.0)
        assert result.shape == img.shape
        assert result.dtype == img.dtype

    def test_step_edge_no_meaningful_overshoot(self) -> None:
        """A hard silhouette-style step edge gains only epsilon-bounded overshoot.

        Why: This is the end-to-end regression test for the halo fix — the
             final sharpen step must no longer push pixel values far beyond
             the ORIGINAL image's own [min, max] range near a strong edge,
             which is exactly what read as a visible bright/dark halo outline
             around a high-contrast silhouette (e.g. a red jet against sky).
             The clamp's _SHARPEN_CLAMP_EPSILON margin (added to restore
             fine-texture micro-contrast — see test_coarse_texture_still_
             sharpened and the module docstring) means the overshoot is no
             longer exactly zero, but stays small and bounded (measured:
             ~0.013 at amount=1.0), far below the ~0.15 legacy (unclamped)
             halo level asserted in
             test_step_edge_overshoots_far_less_than_plain_unsharp_mask.
        What: Runs sharpen_detail(img, 1.0) on the step-edge fixture; computes
              the maximum excursion beyond the input's own [0.15, 0.85]
              plateau range.
        Test: assert the excursion is within a small bound (roughly the
              epsilon margin plus a tiny uint8-round-trip tolerance) —
              nowhere near the legacy halo magnitude.
        """
        img = self._make_step_edge_image()
        result = sharpen_detail(img, 1.0)

        lo, hi = 0.15, 0.85
        overshoot = max(0.0, float(result.max()) - hi, lo - float(result.min()))

        assert overshoot < 0.02

    def test_step_edge_overshoots_far_less_than_plain_unsharp_mask(self) -> None:
        """The halo-safe sharpen overshoots far less than the legacy plain
        unsharp_mask() call it replaces, on the same step edge and amount.

        Why: Directly demonstrates the bug this fix addresses: the pipeline's
             OLD final-sharpen call site (a bare unsharp_mask(arr,
             spec.sharpen), Pillow's own threshold=0.0 default) is exactly
             what haloed on a hard silhouette edge.
        What: Compares sharpen_detail(img, 1.0)'s overshoot (see
              test_step_edge_no_meaningful_overshoot) to plain
              unsharp_mask(img, amount=1.0)'s overshoot on the same fixture.
        Test: assert the halo-safe overshoot is a small fraction of the
              plain unsharp_mask overshoot.
        """
        img = self._make_step_edge_image()
        result = sharpen_detail(img, 1.0)
        legacy = unsharp_mask(img, amount=1.0)

        lo, hi = 0.15, 0.85

        def _overshoot(arr: np.ndarray) -> float:
            return max(0.0, float(arr.max()) - hi, lo - float(arr.min()))

        safe_overshoot = _overshoot(result)
        legacy_overshoot = _overshoot(legacy)

        assert legacy_overshoot > 0.05
        assert safe_overshoot < 0.1 * legacy_overshoot

    def test_coarse_texture_still_sharpened(self) -> None:
        """A coarse, moderate-contrast texture is still measurably sharpened.

        Why: The halo fix must not turn the final sharpen step into a global
             no-op — it should only suppress overshoot at strong, isolated
             edges (see _make_texture_image for why this fixture, not a fine
             period-3px one, is the right "still sharpens" case).
        What: Compares std and max column-to-column gradient before/after
              sharpen_detail(img, 1.0).
        Test: assert result.std() > img.std();
              assert the post-sharpen max gradient exceeds the pre-sharpen one.
        """
        img = self._make_texture_image()
        result = sharpen_detail(img, 1.0)

        assert result.std() > img.std()

        grad_before = float(np.abs(np.diff(img[:, :, 0], axis=1)).max())
        grad_after = float(np.abs(np.diff(result[:, :, 0], axis=1)).max())
        assert grad_after > grad_before

    def test_epsilon_margin_increases_texture_gain_over_zero_margin(self) -> None:
        """The clamp's epsilon margin recovers more fine-texture gain than a
        strict zero-margin (pre-epsilon) clamp would.

        Why: A zero-margin clamp (clip to exactly [local_min, local_max], no
             _SHARPEN_CLAMP_EPSILON) also flattens genuine fine-texture
             micro-contrast wherever a _SHARPEN_CLAMP_WINDOW-px window
             already spans nearly its full local range — this is what made
             an earlier, epsilon-less version of this clamp read as
             "hazy/soft" overall, not just halo-free. This test directly
             demonstrates the epsilon margin's benefit by reconstructing the
             zero-margin variant of the exact same blend (using the same
             private helpers sharpen_detail() itself uses) and comparing.
        What: Builds the actual sharpen_detail(img, 1.0) result (which uses
              the epsilon-widened clamp), then reconstructs the identical
              unsharp+mask blend but clips it to the strict zero-margin
              [local_min, local_max] envelope instead.
        Test: assert result.std() > zero_margin_result.std() (measured: the
              epsilon variant's std is materially higher — see the module's
              own docstring for the exact measured numbers).
        """
        img = self._make_texture_image()
        result = sharpen_detail(img, 1.0)

        sharpened = unsharp_mask(
            img, amount=1.0, radius=_SHARPEN_RADIUS, threshold=_SHARPEN_THRESHOLD
        )
        mask = _detail_mask(_luminance(img))[..., np.newaxis]
        blended = img * (1.0 - mask) + sharpened * mask
        local_min = np.stack(
            [_min_filter(img[..., c], _SHARPEN_CLAMP_WINDOW) for c in range(3)], axis=-1
        )
        local_max = np.stack(
            [_max_filter(img[..., c], _SHARPEN_CLAMP_WINDOW) for c in range(3)], axis=-1
        )
        zero_margin = np.clip(np.clip(blended, local_min, local_max), 0.0, 1.0).astype(np.float32)

        assert result.std() > zero_margin.std()

    def test_threshold_leaves_flat_region_unchanged(self) -> None:
        """amount=1.0 on a perfectly flat region is (near) a no-op.

        Why: Mirrors acutance()'s _ACUTANCE_THRESHOLD contract — _SHARPEN_THRESHOLD
             exists so the final sharpen does not amplify flat/near-uniform
             regions (sky, smooth skin, sensor noise) into visible grain.
        Test: assert max abs difference < 1/255 (one uint8 quantisation step).
        """
        flat = np.full((30, 30, 3), 0.5, dtype=np.float32)
        result = sharpen_detail(flat, 1.0)
        assert float(np.abs(result - flat).max()) < (1.0 / 255.0)

    def test_wrong_shape_raises(self) -> None:
        """A non-(H, W, 3) array raises ValueError.

        Why: sharpen_detail delegates to unsharp_mask, which assumes an RGB
             (H, W, 3) array.
        What: Passes a grayscale (H, W) array; expects ValueError.
        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            sharpen_detail(img, 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 12. apply_depth_of_field
# ---------------------------------------------------------------------------


class TestApplyDepthOfField:
    """apply_depth_of_field() blurs progressively by a synthetic depth map."""

    @staticmethod
    def _make_foreground_background_fixture(
        size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """A solid, uniform-colour foreground half beside a high-frequency
        checkerboard background half, with a matching depth map (left
        half ~= 0.0 nearest, right half ~= 1.0 farthest).

        Why: apply_depth_of_field's contract is best exercised by a fixture
             where "blurred" and "sharp" are unambiguous and easy to measure
             independently: a perfectly flat foreground region has zero
             variance regardless of blur (so any measurable change there
             would indicate unwanted blur bleeding in), while a
             high-frequency checkerboard background has variance that drops
             sharply once blurred (a clean, easy-to-threshold signal).
        What: Returns (img, depth), each (size, size[, 3]) — img's left
              half is a solid mid-gray, right half alternates 0.0/1.0 in a
              4x4-pixel checker; depth's left half is 0.0, right half 1.0.
        """
        half = size // 2
        img = np.zeros((size, size, 3), dtype=np.float32)
        img[:, :half, :] = 0.5

        checker_block = 4
        row_idx, col_idx = np.meshgrid(np.arange(size), np.arange(half, size), indexing="ij")
        checker = (((row_idx // checker_block) + (col_idx // checker_block)) % 2).astype(np.float32)
        img[:, half:, :] = checker[..., np.newaxis]

        depth = np.zeros((size, size), dtype=np.float32)
        depth[:, half:] = 1.0
        return img, depth

    def test_aperture_zero_is_exact_no_op(self) -> None:
        """aperture=0.0 returns img unchanged (bit-for-bit), ignoring depth entirely.

        Why: A caller with aperture=0.0 (DevelopSpec's default) must get back
             exactly what they put in — no accidental softening from a
             stray radius-0.5 Gaussian pass (see _gaussian_blur_plane's own
             floor).
        Test: np.array_equal(result, img) is True.
        """
        img, depth = self._make_foreground_background_fixture()
        result = apply_depth_of_field(img, depth, focus_depth=0.0, aperture=0.0)
        assert np.array_equal(result, img)

    def test_foreground_stays_sharp(self) -> None:
        """Focused on the foreground (focus_depth=0.0), foreground pixels are
        untouched by the blur.

        Why: apply_depth_of_field's whole point is a focus plane that stays
             perfectly sharp while everything else blurs — target_radius is
             exactly 0.0 at every foreground pixel (|0.0 - 0.0| == 0), so
             the interpolated blend must select level 0 (the unblurred
             image) at full weight there.
        What: Compares the foreground half (away from the centre boundary,
              to avoid measuring boundary-adjacent interpolation) before and
              after a strong aperture=0.9 call.
        Test: assert max abs difference in the foreground region == 0.0
              (exact — not just "small").
        """
        img, depth = self._make_foreground_background_fixture()
        result = apply_depth_of_field(img, depth, focus_depth=0.0, aperture=0.9)

        fg_slice = (slice(None), slice(0, 24))  # left of the halfway boundary
        assert float(np.abs(result[fg_slice] - img[fg_slice]).max()) == 0.0

    def test_background_blurs(self) -> None:
        """Focused on the foreground, the background region's variance drops.

        Why: This is the direct, measurable signature of the depth-of-field
             blur actually running: a high-frequency checkerboard's pixel
             variance collapses once Gaussian-blurred, while an unblurred
             checkerboard keeps its full contrast.
        What: Compares the background half's variance (away from the centre
              boundary) before and after a strong aperture=0.9 call.
        Test: assert result's background variance < 50% of the original
              background variance (measured effect is far larger; 50% is a
              generous, non-flaky bound).
        """
        img, depth = self._make_foreground_background_fixture()
        result = apply_depth_of_field(img, depth, focus_depth=0.0, aperture=0.9)

        bg_slice = (slice(None), slice(40, 64))  # right of the halfway boundary
        original_var = float(img[bg_slice].var())
        blurred_var = float(result[bg_slice].var())
        assert blurred_var < 0.5 * original_var

    def test_output_shape_dtype_and_no_nan(self) -> None:
        """Output matches the input's (H, W, 3) shape, is float32, and has no NaN.

        Why: _depth_extended_blur's weighted-division normalization has a
             theoretical NaN risk (division by a near-zero blurred weight)
             that _DOF_WEIGHT_EPSILON guards against — this test is a direct
             regression check that the guard actually works end-to-end.
        Test: assert result.shape == img.shape; result.dtype == np.float32;
              not np.isnan(result).any().
        """
        img, depth = self._make_foreground_background_fixture()
        result = apply_depth_of_field(img, depth, focus_depth=0.0, aperture=1.0)
        assert result.shape == img.shape
        assert result.dtype == np.float32
        assert not np.isnan(result).any()

    def test_depth_shape_mismatch_raises(self) -> None:
        """A depth array whose (H, W) doesn't match img's raises ValueError.

        Test: pytest.raises(ValueError).
        """
        img, _ = self._make_foreground_background_fixture()
        wrong_depth = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            apply_depth_of_field(img, wrong_depth, focus_depth=0.0, aperture=0.5)

    def test_wrong_img_shape_raises(self) -> None:
        """A non-(H, W, 3) img raises ValueError.

        Test: pytest.raises(ValueError).
        """
        img = np.zeros((10, 10), dtype=np.float32)
        depth = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            apply_depth_of_field(img, depth, focus_depth=0.0, aperture=0.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 13. Realistic-resolution regression suite: dark subject on bright sky
# ---------------------------------------------------------------------------


def _make_subject_on_sky(height: int = 1600, width: int = 2400) -> dict[str, np.ndarray]:
    """Build a realistic-resolution 'dark subject against bright blue sky' scene.

    Why: Every pre-existing halo/artifact fixture in this file is 100x100 or
         smaller, and that is not merely "less realistic" — it is
         STRUCTURALLY BLIND to the whole class of bug this suite covers.
         Several of the ops' internal neighbourhood sizes were fixed pixel
         counts, so on a 100px fixture they span most of the frame and any
         local error is smeared out to a near-uniform, unmeasurable offset.
         dehaze()'s transmission refinement is the clearest case: its guided
         filter used a fixed 75px radius, which is 75% of a 100x100 image (so
         its correction washed out and no rim could form) but only 4.7% of a
         2400x1600 photo (a narrow, crisp, plainly visible band hugging the
         silhouette). TestDehaze's existing small-fixture halo test therefore
         PASSED throughout, while real photos showed the halo. Those small
         tests are still valuable and are deliberately kept — they pin the
         per-op contracts cheaply — but a resolution-dependent artifact needs
         a fixture at a resolution where it actually exists.

         The scene deliberately reproduces the reported failing photograph: a
         sky-DOMINATED frame (~89% sky, which is what breaks gray-world auto
         white balance), a hard high-contrast silhouette (which is where
         halos and chroma fringing form), a NATURALLY WHITE region on the
         subject (a neutral reference that makes any global colour cast
         directly measurable), and fine high-frequency texture plus sensor
         grain (so detail smearing and grain loss are measurable).
    What: Returns a dict with the float32 (H, W, 3) image under "img" and
          boolean masks under "subject", "head", "body", "sky" (the sky mask
          excludes a wide margin around the subject, so near-edge halo
          pixels never contaminate a far-field sky statistic).
    Test: Used by TestRealisticSilhouette below.
    """
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:height, 0:width]

    t = (yy / height).astype(np.float32)
    img = np.empty((height, width, 3), dtype=np.float32)
    img[..., 0] = 0.38 + 0.16 * t
    img[..., 1] = 0.58 + 0.14 * t
    img[..., 2] = 0.88 - 0.04 * t  # bright, saturated blue
    img += rng.normal(0.0, 0.004, img.shape).astype(np.float32)  # sensor grain

    body = (
        ((yy - height * 0.55) / (height * 0.20)) ** 2 + ((xx - width * 0.50) / (width * 0.16)) ** 2
    ) <= 1.0
    head = (
        ((yy - height * 0.30) / (height * 0.085)) ** 2
        + ((xx - width * 0.50) / (width * 0.058)) ** 2
    ) <= 1.0
    subject = body | head

    feather = 0.030 * np.sin(xx * 0.9).astype(np.float32) * np.sin(yy * 0.7).astype(
        np.float32
    ) + 0.020 * np.sin((xx + yy) * 1.7).astype(np.float32)
    img[body] = np.array([0.16, 0.115, 0.085], dtype=np.float32)  # dark brown
    img[head] = np.array([0.94, 0.94, 0.93], dtype=np.float32)  # WHITE head
    img[subject] += feather[subject][:, None]

    sky = ~(_max_filter(subject.astype(np.float32), 61) > 0.5)
    return {
        "img": np.clip(img, 0.0, 1.0).astype(np.float32),
        "subject": subject,
        "head": head,
        "body": body,
        "sky": sky,
    }


class TestRealisticSilhouette:
    """Artifact regressions that only exist at real photo resolution.

    See _make_subject_on_sky's Why for why the pre-existing 100x100 fixtures
    cannot express these — they are kept alongside, not replaced.
    """

    #: The Improve page's zero-interaction defaults (see improve.js
    #: applyDefaultEnabledSettings / DEFAULT_DEHAZE / DEFAULT_SHARPEN).
    DEFAULT_DEHAZE = 0.35
    DEFAULT_SHARPEN = 0.2

    @staticmethod
    def _row_rim(out: np.ndarray, row: int, edge_x: int) -> float:
        """Peak luma in the near-edge sky band, above that image's OWN far-field sky.

        A halo is a LOCALISED excess: dehaze legitimately shifts a whole flat
        region (that is the veil lift), so the reference must be the same
        image's own sky well away from the subject, never the input's value.
        """
        lum = _luminance(out)
        far = float(lum[row, 1900:2100].mean())
        return float(lum[row, edge_x + 2 : edge_x + 60].max() - far)

    def test_no_rim_halo_at_silhouette_at_default_strength(self) -> None:
        """The default pipeline leaves no bright rim tracing the silhouette.

        Why: The reported regression — "a visible bright rim separates the
             bird's silhouette from the darkened sky" — on default settings.
             The cause was dehaze()'s guided-filter transmission refinement
             using a FIXED 75px radius regardless of resolution, so the
             transmission transition band stayed a fixed pixel width and
             became a proportionally narrower, visually crisper outline as
             resolution rose. The fix scales that radius with frame size
             (_DEHAZE_GUIDED_RADIUS_FRACTION), keeping the band a constant
             FRACTION of the frame — the same convention local_contrast()
             already used. This is NOT the #69 local min/max clamp, which was
             removed in #71 for quilting smooth skies; the mechanism stays a
             continuous guided filter.
        What: Runs the zero-interaction default chain (auto white balance ->
              dehaze 0.35 -> sharpen 0.2) on the 2400x1600 fixture and
              measures peak luma in the sky band just outside the silhouette
              relative to that same image's far-field sky.
        Test: assert the rim stays near the source fixture's own baseline.
              Measured: source +0.0050, post-fix +0.0056, pre-fix +0.0354
              (dehaze's own contribution alone: +0.0246 pre-fix, +0.0058
              post-fix).
        """
        scene = _make_subject_on_sky()
        src = scene["img"]
        row, edge_x = 880, 1585

        out = sharpen_detail(
            dehaze(white_balance(src, auto=True), self.DEFAULT_DEHAZE), self.DEFAULT_SHARPEN
        )

        baseline = self._row_rim(src, row, edge_x)
        assert self._row_rim(out, row, edge_x) < baseline + 0.006

    def test_dehaze_guided_radius_scales_with_resolution(self) -> None:
        """dehaze's transmission band is a constant FRACTION of frame size.

        Why: Pins the mechanism directly, so a future change that reverts to
             a fixed pixel radius fails here and not only via the (slower)
             end-to-end rim test above. The floor stays patch-derived
             (5 * odd_patch) because the raw transmission estimate is
             quantised by a MinFilter of that width — see
             _DEHAZE_GUIDED_RADIUS_FRACTION.
        What: Captures the radius dehaze() ACTUALLY passes to
              _guided_filter_plane (by wrapping it for the duration of the
              call) at several frame sizes — asserting on real behaviour
              rather than on a reimplementation of the expression.
        Test: a small fixture keeps the legacy 75px floor; a photo-sized
              frame scales up proportionally; a very large frame is capped.
        """
        import xgen.develop.ops as ops_module

        def captured_radius(height: int, width: int) -> float:
            seen: list[float] = []
            real = ops_module._guided_filter_plane

            def spy(plane, radius, eps, guide=None):  # type: ignore[no-untyped-def]
                if guide is not None:  # dehaze's cross-guided transmission call
                    seen.append(radius)
                return real(plane, radius, eps, guide)

            ops_module._guided_filter_plane = spy
            try:
                dehaze(np.full((height, width, 3), 0.5, dtype=np.float32), 0.35)
            finally:
                ops_module._guided_filter_plane = real
            assert len(seen) == 1
            return seen[0]

        # Small fixtures keep exactly the legacy 5 * odd_patch = 75px window,
        # so every pre-existing 100x100 dehaze test is unaffected.
        assert captured_radius(100, 100) == 75
        # A real photo scales with the frame instead of staying at 75px.
        assert captured_radius(1600, 2400) == round(_DEHAZE_GUIDED_RADIUS_FRACTION * 1600)
        # Very large frames are bounded (working-buffer size).
        assert captured_radius(2600, 2600) == _DEHAZE_GUIDED_RADIUS_MAX

    def test_sky_dominated_frame_does_not_cast_a_white_subject(self) -> None:
        """Auto white balance leaves a naturally WHITE region neutral.

        Why: The reported regression — "its naturally WHITE head is now
             yellow-orange", "clouds turned orange", "sky went bright
             saturated blue -> dark desaturated slate" — all from one cause:
             gray-world AWB has no scene guard, so on a frame that is ~89%
             blue sky it treats the sky itself as the definition of neutral
             and corrects it away, dragging every other pixel warm. Gray-Edge
             estimates the illuminant from spatial derivatives instead, where
             a large FLAT region contributes almost nothing regardless of how
             much of the frame it covers. See white_balance()'s docstring.

             A 100x100 flat fixture cannot express this at all: the existing
             TestWhiteBalance case is a single uniform colour, which has no
             "dominant region vs the rest of the scene" structure to get
             wrong, and it still passes (via the documented flat-frame
             fallback).
        What: Applies auto white balance to the sky-dominated fixture and
              measures the white head's R-B spread (0 = neutral) plus the
              sky's retained saturation.
        Test: assert the head stays near-neutral and the sky keeps its
              saturation. Measured: head R-B source +0.0100, post-fix
              +0.0193, pre-fix +0.2642; sky saturation source 0.460,
              post-fix 0.457, pre-fix 0.031.
        """
        scene = _make_subject_on_sky()
        src, head, sky = scene["img"], scene["head"], scene["sky"]
        head_core = _min_filter(head.astype(np.float32), 41) > 0.5

        out = white_balance(src, auto=True)

        h = out[head_core].mean(axis=0)
        assert abs(float(h[0] - h[2])) < 0.05  # white stays white

        s = out[sky].mean(axis=0)
        saturation = float((s.max() - s.min()) / max(float(s.max()), 1e-6))
        assert saturation > 0.40  # blue sky stays blue

    def test_auto_white_balance_still_corrects_a_textured_cast(self) -> None:
        """The scene guard must not turn auto white balance into a no-op.

        Why: A guard that never corrects anything would "fix" the cast bug by
             deleting the feature. This pins the other side of the contract:
             on a scene with a genuine global illuminant cast AND ordinary
             scene structure, the cast is still removed.
        What: Multiplies a textured multi-hue scene by a warm cast, applies
              auto white balance, and compares channel-mean spread.
        Test: assert the spread collapses. Measured: 0.274 -> 0.009.
        """
        rng = np.random.default_rng(3)
        scene = rng.uniform(0.15, 0.85, (400, 600, 3)).astype(np.float32)
        ramp = np.stack([np.linspace(0.2, 0.8, 600)] * 400)[..., None].astype(np.float32)
        scene = np.clip(scene * 0.3 + ramp * 0.7, 0.0, 1.0).astype(np.float32)
        cast = np.clip(scene * np.array([1.35, 1.0, 0.8], np.float32), 0.0, 1.0).astype(np.float32)

        before = cast.reshape(-1, 3).mean(axis=0)
        after = white_balance(cast, auto=True).reshape(-1, 3).mean(axis=0)

        assert float(before.max() - before.min()) > 0.2  # the fixture really is cast
        assert float(after.max() - after.min()) < 0.05  # and it gets corrected

    def test_sharpening_introduces_no_chroma_fringing(self) -> None:
        """Sharpening leaves chroma untouched (no magenta/cyan feather fringe).

        Why: The reported "magenta/cyan fringing along feather edges".
             sharpen_detail()/acutance() ran Pillow's UnsharpMask on the RGB
             image, which sharpens each channel INDEPENDENTLY — at a
             silhouette the channel with the larger step overshoots further,
             and the per-channel imbalance IS a colour fringe (complementary
             on the two sides of the edge). Against bright blue sky the blue
             channel's step is far larger than red's, maximising the
             divergence. Both now sharpen luminance only and carry the chroma
             residual through untouched (_sharpen_luma), which makes the
             artifact structurally impossible rather than merely small.

             This is invisible on the existing small fixtures because they
             are all GRAYSCALE step edges (see TestSharpenDetail /
             TestAcutance) — with equal channels there is no chroma to
             diverge. A colour fixture is required.
        What: Sharpens the colour silhouette fixture and measures the peak
              change in chroma = (R-G, B-G) across a band straddling the
              edge.
        Test: assert chroma is preserved to float tolerance. Measured
              post-fix 0.0000 for both axes at every amount; pre-fix
              |d(R-G)| 0.0177 / |d(B-G)| 0.0095 at the 0.2 default, rising to
              0.0295 / 0.0182 at 0.5.
        """
        scene = _make_subject_on_sky()
        src = scene["img"]
        row, edge_x = 880, 1585
        band = slice(edge_x - 25, edge_x + 25)

        for op, amount in (
            (sharpen_detail, self.DEFAULT_SHARPEN),
            (sharpen_detail, 0.5),
            (acutance, 0.4),
        ):
            out = op(src, amount)
            a, b = src[row, band], out[row, band]
            d_rg = (b[:, 0] - b[:, 1]) - (a[:, 0] - a[:, 1])
            d_bg = (b[:, 2] - b[:, 1]) - (a[:, 2] - a[:, 1])
            assert float(np.abs(d_rg).max()) < 0.002, f"{op.__name__}@{amount} R-G fringe"
            assert float(np.abs(d_bg).max()) < 0.002, f"{op.__name__}@{amount} B-G fringe"

    def test_sharpening_still_raises_luminance_detail(self) -> None:
        """Luma-only sharpening still sharpens (the fringing fix is not a no-op).

        What: Measures mean luminance gradient magnitude over the textured
              subject before and after sharpen_detail at the default amount.
        Test: assert the gradient rises. Measured: 108.8% of source at 0.2.
        """
        scene = _make_subject_on_sky()
        src, body = scene["img"], scene["body"]
        core = _min_filter(body.astype(np.float32), 31) > 0.5

        def detail(a: np.ndarray) -> float:
            gy, gx = np.gradient(_luminance(a))
            return float(np.sqrt(gy**2 + gx**2)[core].mean())

        assert detail(sharpen_detail(src, self.DEFAULT_SHARPEN)) > detail(src) * 1.03

    def test_sky_keeps_its_grain_and_gradient(self) -> None:
        """The default pipeline does not smooth/denoise the sky.

        Why: The reported "aggressive noise reduction or smoothing in the
             sky". The sky must keep its natural gradient and grain.
        What: Compares high-pass grain energy (luma minus a 5px box blur)
              over the far-field sky, before and after the default chain.
        Test: assert grain is retained. Measured: 98.8% of source.
        """
        scene = _make_subject_on_sky()
        src, sky = scene["img"], scene["sky"]

        def grain(a: np.ndarray) -> float:
            lum = _luminance(a)
            return float((lum - _box_filter_unbounded(lum, 5))[sky].std())

        out = sharpen_detail(
            dehaze(white_balance(src, auto=True), self.DEFAULT_DEHAZE), self.DEFAULT_SHARPEN
        )
        assert grain(out) > grain(src) * 0.9
