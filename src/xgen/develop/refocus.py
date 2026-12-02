"""Apple Depth Pro bridge: monocular depth estimation for synthetic aperture.

Why: The synthetic-aperture (depth-of-field blur) develop step needs a
     per-pixel depth estimate to decide how much to blur each pixel — Apple's
     Depth Pro (vendored inside mflux, zero new dependency) is a single-image
     monocular depth model that produces exactly that from an ordinary RGB
     photo, with no extra camera/LiDAR input required. Isolating the model
     call in its own bridge module (mirroring xgen.develop.upscale's
     apply_seedvr2_upscale) keeps xgen.develop.ops's apply_depth_of_field()
     pure numpy/Pillow and fully unit-testable offline with a synthetic depth
     array, and keeps xgen.develop.pipeline free of any mflux import.
What: compute_depth_map() lazily imports mflux's DepthPro
      (mflux.models.depth_pro.model.depth_pro.DepthPro, quantize=None),
      constructs it and calls create_depth_map(image_path) under the
      machine-global render lock (the same render_lock(config) pattern
      apply_seedvr2_upscale uses — Depth Pro loads real MLX weights into
      unified memory just like every other model, so it must never run
      concurrently with another render), and returns a NORMALIZED depth map:
      float32, values in [0.0, 1.0], 0.0 = NEAREST to the camera, 1.0 =
      FARTHEST, at the SAME (height, width) as image_path — this 0=near/
      1=far convention is what xgen.develop.ops.apply_depth_of_field's
      focus_depth/aperture math is built against, so it is documented here
      explicitly as the contract every caller of this module relies on.

      Real-API discrepancy from the naive assumption (verified by reading
      the installed mflux.models.depth_pro.model.depth_pro module): the
      DepthResult.depth_array field is the model's RAW, UN-normalized,
      UN-resized output (whatever internal resolution the decoder head
      produces) — NOT already scaled to [0, 1] and NOT already the source
      image's (width, height), unlike DepthResult.depth_image (a resized,
      normalized-but-8-bit-quantized PIL preview the mflux CLI's
      save_depth.py script writes to disk). To get a full-float-precision,
      correctly-sized map instead of depth_image's lossy 8-bit one, this
      function normalizes depth_array itself using DepthResult.min_depth/
      max_depth (which were computed FROM depth_array by mflux's own
      _post_process, so they are exactly depth_array's own value range) and
      then resizes the *normalized float32 plane* — via a PIL "F"-mode
      (32-bit float pixel) round-trip, which does NOT quantize to 8 bits —
      to image_path's actual (width, height).

      Depth Pro's own convention (per Apple's published metric-depth model
      and mirrored by mflux's DepthProUtil pipeline) is that the raw
      network output is metric-ish depth where a SMALLER value is NEARER to
      the camera and a LARGER value is FARTHER — normalizing via
      (depth_array - min_depth) / (max_depth - min_depth) therefore already
      maps nearest -> 0.0 and farthest -> 1.0 with no sign flip needed. This
      convention could not be independently confirmed against a real
      inference run in this offline sandbox (no network, no weights
      downloaded); it is the documented Depth Pro/mflux behavior and is
      exactly the contract apply_depth_of_field's docstring also states.

      Graceful failure: any exception raised while constructing DepthPro or
      calling create_depth_map (weights unavailable, download disabled,
      interrupted network fetch from Apple's CDN, corrupt cache, etc.) is
      caught and re-raised as a single actionable RuntimeError naming the
      image, the ~1.9 GB one-time download, and the Apple non-commercial
      license — mirroring xgen.generators.video._check_i2v_preflight's
      "clear RuntimeError instead of cryptic crash" style — rather than
      letting a raw urllib/torch/mlx traceback propagate to the CLI/API
      caller. A missing `mflux` install itself raises ImportError (same
      convention as apply_seedvr2_upscale), not RuntimeError.
Test: See tests/test_develop_refocus.py — a real Depth Pro run (no mocking)
      is @pytest.mark.integration and SKIPPED by default (no model download
      in the offline test run). compute_depth_map's ImportError path (mflux
      not installed) and its RuntimeError-wrapping path (DepthPro raising
      inside the render lock) are both exercised offline via sys.modules
      patching, mirroring tests/test_develop_upscale.py's established
      pattern.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from xgen.config import AppConfig, _ensure_mlx_configured
from xgen.render_lock import render_lock

#: Normalized epsilon guarding against a degenerate (min_depth == max_depth)
#: Depth Pro result — e.g. a perfectly flat/uniform-depth synthetic input —
#: which would otherwise divide by zero.
_DEPTH_RANGE_EPSILON: float = 1e-6


def _resize_depth_plane(
    plane: npt.NDArray[np.float32], width: int, height: int
) -> npt.NDArray[np.float32]:
    """Resize a normalized [0, 1] float32 depth plane without 8-bit quantization.

    Why: compute_depth_map's normalized depth plane generally does not
         already match the source image's (width, height) — see the module
         docstring's discrepancy note — and depth values must stay
         continuous (not snapped to 256 uint8 levels) so downstream
         circle-of-confusion blur selection in apply_depth_of_field is
         smooth rather than banded. PIL's "F" mode holds 32-bit float pixels
         per channel, so a resize through it (unlike the project's usual
         uint8 image round-trips) loses no precision beyond the resampling
         filter itself.
    What: Wraps plane in a single-channel PIL "F"-mode image, resizes to
          (width, height) via BILINEAR (a depth map has no sharp text/line
          content to preserve — BILINEAR is smooth and cheap; LANCZOS ringing
          on a depth map would create fake little depth cliffs at edges),
          and returns a float32 array of shape (height, width).
    Test: A (4, 4) constant plane resized to (8, 8) stays constant
          (within float rounding). A (4, 4) plane resized to its own exact
          (4, 4) size returns values equal to the input (identity resize).
    """
    pil_img = Image.fromarray(plane.astype(np.float32), mode="F")
    resized = pil_img.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def compute_depth_map(image_path: Path, config: AppConfig) -> npt.NDArray[np.float32]:
    """Compute a normalized [0, 1] depth map for image_path via Apple Depth Pro.

    Why: apply_depth_of_field (xgen.develop.ops) needs a per-pixel depth
         estimate to drive its circle-of-confusion blur, and Depth Pro
         (vendored in mflux) is the only model in this project's stack that
         can produce one from a single ordinary photo. See the module
         docstring for the full normalization/resize rationale and the
         real-API discrepancy this function works around.
    What: Lazily imports mflux.models.depth_pro.model.depth_pro.DepthPro
          (never at module import time — keeps `xflux photo develop --help`
          and offline unit tests fast and mflux-free). Applies MLX memory
          limits via _ensure_mlx_configured (idempotent, once per process,
          same as every other generative bridge) and acquires config's
          render_lock for BOTH the model construction and the
          create_depth_map call — Depth Pro loads real weights into unified
          memory exactly like SeedVR2/Fill/Kontext, so it must never run
          concurrently with another render.

          On success, normalizes DepthResult.depth_array (mx.array -> numpy)
          via (depth_array - min_depth) / (max_depth - min_depth), clips to
          [0, 1] (guards float rounding at the exact min/max endpoints), and
          — when the normalized plane's shape does not already match
          image_path's own (height, width) (the common case; see the module
          docstring) — resizes it via _resize_depth_plane. Returns a float32
          (height, width) array: 0.0 = nearest, 1.0 = farthest (see module
          docstring's convention note).

          Any exception raised constructing DepthPro or calling
          create_depth_map (missing/interrupted weight download, corrupt
          cache, etc.) is caught and re-raised as a single actionable
          RuntimeError; a missing `mflux` install raises ImportError instead
          (not caught by that handler — the lazy import happens first).
    Test: See module docstring.
    """
    try:
        from mflux.models.depth_pro.model.depth_pro import DepthPro  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "mflux is required for Apple Depth Pro depth estimation "
            "(synthetic aperture / --aperture). Install it with: uv sync "
            "(needs Apple Silicon / MLX)"
        ) from exc

    _ensure_mlx_configured(config)

    try:
        with render_lock(config):
            model = DepthPro(quantize=None)
            result = model.create_depth_map(str(image_path))
    except Exception as exc:
        raise RuntimeError(
            f"Apple Depth Pro failed to compute a depth map for {image_path}. "
            "This usually means its weights (~1.9 GB, downloaded once from "
            "Apple's CDN on first use, under the Apple non-commercial "
            "license — see docs/develop.md) are unavailable, the download "
            "was interrupted, or the local weight cache is corrupt. Check "
            "network connectivity and retry, or pre-download the weights "
            f"before running offline. Underlying error: {exc}"
        ) from exc

    # #115: mflux ships no type information, so DepthResult's scalar fields are
    # Any. Coerce them to float here, at the boundary, so the normalization
    # arithmetic below stays typed instead of silently degrading to Any.
    min_depth = float(result.min_depth)
    depth_range = float(result.max_depth) - min_depth
    if depth_range < _DEPTH_RANGE_EPSILON:
        # A degenerate (perfectly flat) depth result — treat every pixel as
        # equidistant (mid-depth) rather than dividing by ~0.
        depth_raw = np.array(result.depth_array)
        return np.full(depth_raw.squeeze().shape, 0.5, dtype=np.float32)

    depth_raw = np.asarray(np.array(result.depth_array).squeeze(), dtype=np.float32)
    normalized = np.clip((depth_raw - min_depth) / depth_range, 0.0, 1.0).astype(np.float32)

    with Image.open(image_path) as img:
        width, height = img.size

    if normalized.shape != (height, width):
        normalized = _resize_depth_plane(normalized, width, height)

    return normalized
