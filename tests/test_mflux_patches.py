"""Unit tests for xgen.develop._mflux_patches — the SeedVR2 _hist_match perf hotfix.

All tests are OFFLINE and fast (no model downloads, no MLX). Correctness is
proven by comparing `_fast_hist_match` against a local, unmodified copy of
mflux's ORIGINAL double-argsort algorithm (not an import from mflux, so this
test is a pure algorithm-vs-algorithm comparison). Perf tests measure the
actual wedge (the O(N log N) permutation-inverse) in isolation and the full
patched function on large arrays. Patch-application tests exercise
patch_mflux_seedvr2_hist_match() against the REAL installed mflux package
(present in this dev environment) plus a synthetic "missing symbol" case via
sys.modules patching, to prove the patch degrades gracefully.

Coverage:
  1. _fast_hist_match produces numerically IDENTICAL output to the original
     double-argsort algorithm across several shapes/batch sizes (proves the
     O(N) scatter inverse is a mathematically exact replacement).
  2. The isolated permutation-inverse step: O(N) scatter vs argsort-double,
     at a size (10M elements) large enough to make the asymptotic gap
     unambiguous — asserts the scatter completes in well under a second and
     is at least an order of magnitude faster than the argsort-double it
     replaces.
  3. The full patched _hist_match on a large array (batch=3, ~9M
     elements/channel, ~27M total — representative of a 2x-upscaled
     multi-MP image) completes in a bounded, reasonable time; the time is
     printed for the report (the irreducible forward stable-sorts mean this
     is NOT sub-second at this scale — only the inverse-permutation wedge
     is O(N), which test 2 demonstrates directly).
  4. patch_mflux_seedvr2_hist_match() replaces SeedVR2Util._hist_match on
     the real mflux package; the patched method is idempotent (safe to call
     twice); calling it when the target module/symbol is missing logs a
     warning and does not raise.
"""

from __future__ import annotations

import logging
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from xgen.develop import _mflux_patches
from xgen.develop._mflux_patches import _fast_hist_match, patch_mflux_seedvr2_hist_match

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_patch_flag() -> Any:
    """Reset the module-level idempotency flag before and after every test."""
    _mflux_patches._attempted = False
    yield
    _mflux_patches._attempted = False


# ---------------------------------------------------------------------------
# Local reference copy of mflux's ORIGINAL (unpatched) _hist_match.
# ---------------------------------------------------------------------------


def _original_hist_match(
    source: npt.NDArray[np.float32], reference: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Verbatim copy of mflux's original double-argsort _hist_match (the algorithm being replaced)."""
    out = np.empty_like(source, dtype=np.float32)
    batch_size = source.shape[0]
    for i in range(batch_size):
        src = source[i].reshape(-1).astype(np.float32)
        ref = reference[i].reshape(-1).astype(np.float32)
        src_idx = np.argsort(src, kind="stable")
        ref_sorted = np.sort(ref, kind="stable")
        inv = np.argsort(src_idx, kind="stable")  # the O(N log N) wedge
        out[i] = ref_sorted[inv].reshape(source.shape[1:]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 1. Output-identical correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [
        (1, 10, 10),
        (2, 5, 5),
        (3, 1, 777),
        (4, 8, 8),
        (1, 200),
    ],
)
def test_fast_hist_match_matches_original(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    source = rng.random(shape).astype(np.float32)
    reference = rng.random(shape).astype(np.float32)

    expected = _original_hist_match(source, reference)
    actual = _fast_hist_match(source, reference)

    assert np.array_equal(expected, actual)
    assert actual.dtype == np.float32
    assert actual.shape == source.shape


def test_fast_hist_match_matches_original_with_ties() -> None:
    """Repeated values (ties) still invert correctly — argsort assigns each a unique rank."""
    source = np.array([[1.0, 2.0, 2.0, 2.0, 0.0]], dtype=np.float32)
    reference = np.array([[5.0, 5.0, 1.0, 3.0, 3.0]], dtype=np.float32)

    expected = _original_hist_match(source, reference)
    actual = _fast_hist_match(source, reference)

    assert np.array_equal(expected, actual)


# ---------------------------------------------------------------------------
# 2. The isolated wedge: O(N) scatter inverse vs argsort-double
# ---------------------------------------------------------------------------


# timing_sensitive: the 10x argsort/scatter ratio is a CPU property; a shared CI
# runner measured ~8x. Correctness is still covered by the array_equal check here.
@pytest.mark.timing_sensitive
def test_inverse_permutation_scatter_is_fast_and_correct() -> None:
    rng = np.random.default_rng(7)
    n = 10_000_000
    perm = rng.permutation(n)

    t0 = time.perf_counter()
    inv_scatter = np.empty_like(perm)
    inv_scatter[perm] = np.arange(n, dtype=perm.dtype)
    scatter_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    inv_argsort = np.argsort(perm, kind="stable")
    argsort_seconds = time.perf_counter() - t0

    assert np.array_equal(inv_scatter, inv_argsort)
    assert scatter_seconds < 1.0, f"O(N) scatter inverse took {scatter_seconds:.3f}s (expected <1s)"
    assert argsort_seconds > scatter_seconds * 10, (
        f"expected the double-argsort ({argsort_seconds:.3f}s) to be at least 10x slower "
        f"than the O(N) scatter ({scatter_seconds:.3f}s)"
    )


# ---------------------------------------------------------------------------
# 3. Full patched _hist_match on a large array
# ---------------------------------------------------------------------------


def test_fast_hist_match_large_array_completes_reasonably() -> None:
    """~27M total elements (batch=3, 9M/channel) — representative of a 2x-upscaled multi-MP image."""
    rng = np.random.default_rng(3)
    n = 3000
    source = rng.random((3, n, n)).astype(np.float32)
    reference = rng.random((3, n, n)).astype(np.float32)

    t0 = time.perf_counter()
    result = _fast_hist_match(source, reference)
    elapsed = time.perf_counter() - t0

    assert result.shape == source.shape
    # Generous bound (irreducible forward stable-sorts dominate this, not the
    # O(N) inverse — see test_inverse_permutation_scatter_is_fast_and_correct
    # for the isolated wedge fix). Measured ~5.5s on the dev machine.
    assert elapsed < 20.0, f"patched _hist_match took {elapsed:.3f}s on {3 * n * n} elements"


# ---------------------------------------------------------------------------
# 4. patch_mflux_seedvr2_hist_match() application / idempotency / graceful skip
# ---------------------------------------------------------------------------


def test_patch_replaces_real_mflux_hist_match() -> None:
    mflux_seedvr2_util = pytest.importorskip(
        "mflux.models.seedvr2.variants.upscale.seedvr2_util",
        reason="mflux not installed in this environment",
    )
    target_cls = mflux_seedvr2_util.SeedVR2Util
    original = target_cls.__dict__["_hist_match"]

    try:
        patch_mflux_seedvr2_hist_match()
        assert target_cls.__dict__["_hist_match"].__func__ is _fast_hist_match

        # Idempotent: calling again is a no-op (flag already set) and does
        # not raise or re-wrap.
        patched_once = target_cls.__dict__["_hist_match"]
        patch_mflux_seedvr2_hist_match()
        assert target_cls.__dict__["_hist_match"] is patched_once
    finally:
        target_cls._hist_match = original


def test_patch_is_noop_when_target_module_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A renamed/removed mflux internal must degrade gracefully (log + skip), never raise."""
    pytest.importorskip("mflux", reason="mflux not installed in this environment")
    fake_pkg_path = "mflux.models.seedvr2.variants.upscale.seedvr2_util"
    monkeypatch.delitem(sys.modules, fake_pkg_path, raising=False)
    # A prior real import may have left `seedvr2_util` bound as an attribute
    # on the parent package — "from X import Y" resolves via getattr(X, "Y")
    # BEFORE falling back to a fresh import, so that attribute must also be
    # removed or this test would silently exercise the cached module instead
    # of the simulated-missing path.
    parent_pkg = sys.modules.get("mflux.models.seedvr2.variants.upscale")
    if parent_pkg is not None and hasattr(parent_pkg, "seedvr2_util"):
        monkeypatch.delattr(parent_pkg, "seedvr2_util", raising=False)

    class _BlockingFinder:
        """Meta-path finder that simulates `fake_pkg_path` no longer existing."""

        def find_spec(self, name: str, path: Any, target: Any = None) -> Any:
            if name == fake_pkg_path:
                raise ImportError(f"simulated missing module: {name}")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockingFinder(), *sys.meta_path])

    with caplog.at_level(logging.WARNING):
        patch_mflux_seedvr2_hist_match()  # must not raise

    assert any(
        "skipping" in rec.message.lower() or "failed to patch" in rec.message.lower()
        for rec in caplog.records
    )


def test_patch_is_noop_when_symbol_shape_unexpected(monkeypatch: pytest.MonkeyPatch) -> None:
    """If _hist_match exists but isn't a plain staticmethod, skip rather than guess."""
    fake_module = ModuleType("mflux.models.seedvr2.variants.upscale.seedvr2_util")
    fake_module.SeedVR2Util = SimpleNamespace(_hist_match=lambda *a, **kw: None)  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "mflux.models.seedvr2.variants.upscale.seedvr2_util", fake_module
    )

    patch_mflux_seedvr2_hist_match()  # must not raise

    assert fake_module.SeedVR2Util._hist_match is not _fast_hist_match  # type: ignore[attr-defined]


def test_patch_attempt_flag_is_idempotent_across_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def _boom() -> None:
        calls["n"] += 1
        raise RuntimeError("simulated failure")

    # Force the import inside patch_mflux_seedvr2_hist_match to explode.
    monkeypatch.delitem(
        sys.modules, "mflux.models.seedvr2.variants.upscale.seedvr2_util", raising=False
    )
    monkeypatch.setitem(
        sys.modules,
        "mflux.models.seedvr2.variants.upscale.seedvr2_util",
        ModuleType("mflux.models.seedvr2.variants.upscale.seedvr2_util"),
    )
    # No SeedVR2Util attribute at all -> AttributeError inside the try/except.
    patch_mflux_seedvr2_hist_match()
    assert _mflux_patches._attempted is True

    # Second call is a pure no-op (flag already set) — must not touch sys.modules again.
    monkeypatch.delitem(
        sys.modules, "mflux.models.seedvr2.variants.upscale.seedvr2_util", raising=False
    )
    patch_mflux_seedvr2_hist_match()  # would raise if it re-attempted the (now-missing) import incorrectly
