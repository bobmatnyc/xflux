"""Runtime patch for a pathological O(N log N) permutation-inverse in mflux's SeedVR2 code.

Why: mflux's SeedVR2Util._hist_match (mflux/models/seedvr2/variants/upscale/
     seedvr2_util.py, ~lines 224-235, third-party — NOT xflux code) inverts a
     permutation by running a SECOND full `np.argsort` over an int64 index
     array:
         src_idx = np.argsort(src, kind="stable")
         inv = np.argsort(src_idx, kind="stable")   # <- the wedge
     Inverting a permutation via argsort is correct but wasteful — the
     inverse of a permutation array can be computed in O(N) with a single
     scatter (`inv[src_idx] = arange(N)`), which is mathematically IDENTICAL
     to `np.argsort(src_idx)` for any permutation array (every element is
     unique by construction, so there is no tie-breaking ambiguity between
     the two methods). apply_color_correction -> _lab_color_transfer_exact
     calls _hist_match 3x per SeedVR2 upscale (L/a/b channels), on the full
     2x-upscaled image (tens of millions of pixels each) — with `kind="stable"`
     timsort on int64 arrays that size, this measured as a 16+ minute hang
     for a single "AI-enhance" (xgen.develop.upscale.apply_seedvr2_upscale)
     call. This module is a targeted, defensive monkeypatch applied from
     xflux's own SeedVR2 bridge (xgen.develop.upscale) rather than a fork of
     mflux — it should be deleted once mflux fixes this upstream (an
     upstream issue/PR is a tracked follow-up).
What: patch_mflux_seedvr2_hist_match() lazily imports
      mflux.models.seedvr2.variants.upscale.seedvr2_util, verifies
      SeedVR2Util._hist_match exists as a plain staticmethod (best-effort
      shape check against what this patch expects), and replaces it with
      _fast_hist_match — byte-for-byte the same algorithm except the final
      permutation-inverse (`inv`) is computed via an O(N) scatter instead of
      a second argsort. The forward `argsort`/`sort` calls (mapping src's
      rank to ref's sorted values) are left untouched, including
      `kind="stable"`, so the only behavioural change is HOW the inverse
      permutation is computed — not what value it produces. Idempotent (a
      module-level flag ensures the patch is attempted at most once per
      process) and fully defensive: any failure (mflux not installed, the
      symbol missing, an unexpected shape) is caught, logged as a warning,
      and skipped — AI-enhance must keep working against the slow upstream
      implementation rather than crash if mflux's internals change.
Test: See tests/test_mflux_patches.py — _fast_hist_match vs a local copy of
      the ORIGINAL double-argsort algorithm produce numerically identical
      output on random arrays of several shapes/batch sizes (proves output
      preservation); a large-array timing assertion (well under a second);
      patch_mflux_seedvr2_hist_match() actually replaces the bound method on
      a real (or mocked) SeedVR2Util, is idempotent across two calls, and
      degrades to a no-op (no raise) when the target module/symbol is
      missing.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

#: Idempotency guard — patch_mflux_seedvr2_hist_match() only ever acts once
#: per process, whether it succeeds, fails, or is skipped.
_attempted: bool = False


def _fast_hist_match(
    source: npt.NDArray[np.float32], reference: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Drop-in replacement for mflux SeedVR2Util._hist_match with an O(N) inverse.

    Why: See module docstring — the only change from mflux's original is
         replacing the second `np.argsort(src_idx)` (O(N log N)) with the
         O(N) scatter `inv[src_idx] = arange(N)`, which computes the exact
         same inverse permutation for any array of unique indices.
    What: For each batch element i: sorts source[i] (stable) to get the
          permutation src_idx that would sort it; sorts reference[i]
          (stable); computes the inverse of src_idx via scatter; and writes
          ref_sorted[inv] (source[i]'s per-pixel rank re-mapped to
          reference's sorted value at that rank) into out[i]. Matches
          upstream's reshape/astype/dtype behaviour exactly.
    Test: See module Test note — asserted numerically identical to the
          original double-argsort implementation.
    """
    out = np.empty_like(source, dtype=np.float32)
    batch_size = source.shape[0]
    for i in range(batch_size):
        src = source[i].reshape(-1).astype(np.float32)
        ref = reference[i].reshape(-1).astype(np.float32)
        src_idx = np.argsort(src, kind="stable")
        ref_sorted = np.sort(ref, kind="stable")
        inv = np.empty_like(src_idx)
        inv[src_idx] = np.arange(src_idx.size, dtype=src_idx.dtype)
        out[i] = ref_sorted[inv].reshape(source.shape[1:]).astype(np.float32)
    return out


def patch_mflux_seedvr2_hist_match() -> None:
    """Best-effort, idempotent, one-time patch of mflux's SeedVR2Util._hist_match.

    Why: Called lazily from xgen.develop.upscale.apply_seedvr2_upscale, right
         alongside its own lazy mflux import, so importing xgen never touches
         mflux and a broken/absent mflux never prevents `--help` or offline
         tests from running. See module docstring for the perf rationale.
    What: No-ops immediately on the second and later calls (module-level
          `_attempted` flag, set before any work — a failed attempt is not
          retried either, since the failure mode is expected to be stable
          for the life of the process). On the first call, imports mflux's
          seedvr2_util module, confirms `SeedVR2Util._hist_match` is present
          as a plain staticmethod (mflux's actual shape as of this writing),
          and replaces it with `_fast_hist_match`. Any exception (mflux not
          installed, import path changed, symbol missing/renamed, unexpected
          type) is caught and logged at warning level — AI-enhance then
          simply runs mflux's own (slow) implementation instead of crashing.
    Test: See tests/test_mflux_patches.py — patch application, idempotency,
          and graceful no-op-on-missing-symbol are all exercised directly.
    """
    global _attempted
    if _attempted:
        return
    _attempted = True

    try:
        from mflux.models.seedvr2.variants.upscale import (  # noqa: PLC0415
            seedvr2_util as _seedvr2_util_module,
        )

        target_cls = _seedvr2_util_module.SeedVR2Util
        original = target_cls.__dict__.get("_hist_match")
        if not isinstance(original, staticmethod):
            logger.warning(
                "mflux SeedVR2Util._hist_match not found as the expected "
                "staticmethod (upstream mflux may have changed) — skipping "
                "the O(N)-inverse perf patch; AI-enhance may be slow."
            )
            return

        target_cls._hist_match = staticmethod(_fast_hist_match)
        logger.info(
            "Patched mflux SeedVR2Util._hist_match with an O(N)-inverse "
            "implementation (upstream perf fix pending; see "
            "xgen.develop._mflux_patches)."
        )
    except Exception:
        logger.warning(
            "Failed to patch mflux SeedVR2Util._hist_match — AI-enhance will "
            "use mflux's own (potentially slow) implementation.",
            exc_info=True,
        )
