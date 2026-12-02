"""Unit tests for xgen.warm_manager — GeneratorCache and WarmModelManager.

All tests are offline: no real model weights are loaded. GeneratorCache.get()
constructs REAL (but never-.generate()-called) generator instances — their
__init__ does not import mflux (see xgen.generators.image's module docstring:
"mflux imports are lazy" — inside generate(), never at construction). SeedVR2
uses an injectable `factory` (see GeneratorCache.get_seedvr2) so tests never
construct the real mflux SeedVR2 model. render_lock is exercised for REAL
(not mocked) against a tmp_path lock file — never ~/.xgen/render.lock — so
the invariant ("while warm, a second acquire blocks") is verified directly
rather than via a mock.

IMPORTANT: xgen.render_lock's re-entrancy depth counter is a process-wide
module global (see its own module docstring) — every test that acquires the
lock via WarmModelManager MUST fully release it before the test ends, or
later tests (in this file or any other) would silently inherit a non-zero
depth. The `warm_manager` fixture's teardown (evict_now() if still warm)
enforces this for every test in this module.
"""

from __future__ import annotations

import fcntl
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.config import AppConfig
from xgen.generators.image import MFluxImageGenerator
from xgen.settings_store import SettingsStore
from xgen.warm_manager import GeneratorCache, WarmModelManager


@pytest.fixture()
def lock_path(tmp_path: Path) -> Path:
    """A per-test lock file path — never the machine's real ~/.xgen/render.lock."""
    return tmp_path / "warm-test-render.lock"


@pytest.fixture()
def config(lock_path: Path) -> AppConfig:
    """A real AppConfig pointed at the tmp lock file, with dotenv loading suppressed."""
    return AppConfig(_env_file=None, render_lock_path=lock_path, render_lock_enabled=True)


@pytest.fixture()
def warm_manager(config: AppConfig) -> Iterator[WarmModelManager]:
    """A WarmModelManager bound to THIS thread, guaranteed to be evicted on teardown.

    Why: See module docstring — leaving the process-wide render_lock depth
         counter non-zero would corrupt every subsequent test in the session.
    """
    store = SettingsStore(path=config.render_lock_path.parent / "settings.json")
    wm = WarmModelManager(config, store)
    wm.bind_worker_thread()
    yield wm
    if wm.warm_active:
        wm.evict_now()


def _assert_lock_is_held(lock_path: Path) -> None:
    """Assert a second, independent fd cannot take LOCK_EX|LOCK_NB on lock_path."""
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def _assert_lock_is_free(lock_path: Path) -> None:
    """Assert a second, independent fd CAN take LOCK_EX|LOCK_NB on lock_path."""
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# GeneratorCache
# ---------------------------------------------------------------------------


class TestGeneratorCache:
    """GeneratorCache.get()/get_seedvr2()/unload_all()/resident_models()."""

    def test_get_builds_once_and_reuses(self, config: AppConfig) -> None:
        cache = GeneratorCache()
        first = cache.get("plain", config)
        second = cache.get("plain", config)
        assert first is second
        assert isinstance(first, MFluxImageGenerator)

    def test_different_modes_get_different_instances(self, config: AppConfig) -> None:
        cache = GeneratorCache()
        plain = cache.get("plain", config)
        kontext = cache.get("kontext", config)
        assert plain is not kontext

    def test_get_seedvr2_uses_injected_factory_and_caches(self, config: AppConfig) -> None:
        cache = GeneratorCache()
        fake_model = object()
        factory = MagicMock(return_value=fake_model)
        first = cache.get_seedvr2(config, factory=factory)
        second = cache.get_seedvr2(config, factory=factory)
        assert first is fake_model
        assert second is fake_model
        factory.assert_called_once()

    def test_resident_models_reflects_cache_contents(self, config: AppConfig) -> None:
        cache = GeneratorCache()
        assert cache.resident_models() == []
        cache.get("plain", config)
        cache.get_seedvr2(config, factory=lambda _c: object())
        assert sorted(cache.resident_models()) == ["plain", "seedvr2"]

    def test_unload_all_calls_unload_and_clears(self, config: AppConfig) -> None:
        cache = GeneratorCache()
        fake_gen = MagicMock()
        cache._generators["plain"] = fake_gen  # white-box: seed the cache directly
        cache._seedvr2_model = object()
        cache.unload_all()
        fake_gen.unload.assert_called_once()
        assert cache.resident_models() == []

    def test_unload_all_survives_a_generator_that_raises(self, config: AppConfig) -> None:
        cache = GeneratorCache()
        raising_gen = MagicMock()
        raising_gen.unload.side_effect = RuntimeError("boom")
        cache._generators["plain"] = raising_gen
        cache.unload_all()  # must not raise
        assert cache.resident_models() == []


# ---------------------------------------------------------------------------
# WarmModelManager — thread binding
# ---------------------------------------------------------------------------


class TestWorkerThreadBinding:
    """Every lock/model-lifecycle method requires bind_worker_thread() to have run
    on the CALLING thread."""

    def test_unbound_manager_raises(self, config: AppConfig) -> None:
        settings_path = config.render_lock_path.parent / "s.json"
        wm = WarmModelManager(config, SettingsStore(path=settings_path))
        with pytest.raises(RuntimeError, match="worker thread"):
            wm.note_activity(generative=True)

    def test_call_from_a_different_thread_raises(self, warm_manager: WarmModelManager) -> None:
        errors: list[BaseException] = []

        def _call_from_other_thread() -> None:
            try:
                warm_manager.note_activity(generative=True)
            except BaseException as exc:  # noqa: BLE001 - captured for the assertion below
                errors.append(exc)

        t = threading.Thread(target=_call_from_other_thread)
        t.start()
        t.join(timeout=5.0)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)


# ---------------------------------------------------------------------------
# WarmModelManager — keep_warm=True holds the lock across jobs
# ---------------------------------------------------------------------------


class TestWarmHoldAcrossJobs:
    def test_note_activity_holds_lock_and_is_idempotent(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        assert warm_manager.warm_active is False
        warm_manager.note_activity(generative=True)
        assert warm_manager.warm_active is True
        _assert_lock_is_held(lock_path)  # the outer render_lock IS held (invariant)

        # A second job's note_activity() must NOT re-acquire (no-op fast path).
        warm_manager.note_activity(generative=True)
        assert warm_manager.warm_active is True
        _assert_lock_is_held(lock_path)

    def test_second_job_reuses_same_cached_generator(self, warm_manager: WarmModelManager) -> None:
        cache = warm_manager.generator_cache()
        first = cache.get("plain", warm_manager._config)  # white-box: config access for test
        warm_manager.note_activity(generative=True)
        second = cache.get("plain", warm_manager._config)
        assert first is second

    def test_evict_now_releases_lock_and_clears_cache(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        warm_manager.note_activity(generative=True)
        warm_manager.generator_cache().get("plain", warm_manager._config)
        assert warm_manager.warm_active is True

        with patch("xgen.render_lock._mlx_shim") as mock_shim:
            warm_manager.evict_now()
            assert mock_shim.clear_cache.call_count == 1

        assert warm_manager.warm_active is False
        assert warm_manager.resident_models() == []
        _assert_lock_is_free(lock_path)


# ---------------------------------------------------------------------------
# WarmModelManager — idle auto-eviction
# ---------------------------------------------------------------------------


class TestIdleEviction:
    def test_not_warm_is_a_no_op(self, warm_manager: WarmModelManager) -> None:
        assert warm_manager.maybe_idle_evict() is False

    def test_warm_but_not_yet_idle_stays_warm(self, warm_manager: WarmModelManager) -> None:
        warm_manager.note_activity(generative=True)
        assert warm_manager.maybe_idle_evict() is False
        assert warm_manager.warm_active is True

    def test_warm_and_past_ttl_evicts(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        warm_manager.note_activity(generative=True)
        # White-box: simulate a long idle gap without sleeping in the test.
        with warm_manager._state_lock:
            warm_manager._last_activity = time.monotonic() - 100_000.0

        with patch("xgen.render_lock._mlx_shim") as mock_shim:
            evicted = warm_manager.maybe_idle_evict()
            assert evicted is True
            assert mock_shim.clear_cache.call_count == 1

        assert warm_manager.warm_active is False
        _assert_lock_is_free(lock_path)


# ---------------------------------------------------------------------------
# WarmModelManager — warm_now() / evict_now() control actions
# ---------------------------------------------------------------------------


class TestControlActions:
    def test_warm_now_preloads_kontext_and_seedvr2(
        self, warm_manager: WarmModelManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Avoid downloading real models from HuggingFace in CI.
        # Replace get_seedvr2 entirely with a stub that stores a fake model.
        fake_seedvr2 = object()
        cache = warm_manager._cache

        def mock_get_seedvr2(config: Any, *, factory: Any = None) -> Any:
            with cache._lock:
                if cache._seedvr2_model is None:
                    cache._seedvr2_model = fake_seedvr2
                return cache._seedvr2_model

        monkeypatch.setattr(cache, "get_seedvr2", mock_get_seedvr2)
        warm_manager.warm_now()
        assert warm_manager.warm_active is True
        assert sorted(warm_manager.resident_models()) == ["kontext", "seedvr2"]

    def test_evict_now_on_a_cold_manager_is_a_safe_no_op(
        self, warm_manager: WarmModelManager
    ) -> None:
        assert warm_manager.warm_active is False
        warm_manager.evict_now()  # must not raise
        assert warm_manager.warm_active is False


# ---------------------------------------------------------------------------
# WarmModelManager — keep_warm=False never holds across jobs
# ---------------------------------------------------------------------------


class TestKeepWarmDisabled:
    def test_note_activity_evicts_every_job_when_keep_warm_false(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        store: SettingsStore = warm_manager._settings_store  # white-box access
        store.update({"keep_warm": False})

        warm_manager.note_activity(generative=True)
        assert warm_manager.warm_active is False
        _assert_lock_is_free(lock_path)


# ---------------------------------------------------------------------------
# WarmModelManager — note_activity(generative=False) is a total no-op
# (Part 3 of the P0 deadlock hotfix)
# ---------------------------------------------------------------------------


class TestNoteActivityGenerativeGating:
    """note_activity(generative=False) must never touch settings, last_activity,
    or the render lock — a purely deterministic develop job has nothing to
    warm and nothing to evict."""

    def test_generative_false_never_touches_the_lock(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        """Why: The Part 3 correctness requirement — even though Part 1/2 make
             a warm attempt non-blocking-safe, a deterministic-only job must
             not attempt it AT ALL (avoids needless lock churn/log noise, and
             is the literal fix for jobs.py's old unconditional call).
        What: Calls note_activity(generative=False) on a cold manager with
             keep_warm=True (settings_store default from the fixture's own
             store — set explicitly here). Asserts warm_active stays False
             and a fresh fd can still take the lock (nothing was acquired).
        Test: warm_active is False after the call; lock_path is free.
        """
        store: SettingsStore = warm_manager._settings_store  # white-box access
        store.update({"keep_warm": True})

        warm_manager.note_activity(generative=False)

        assert warm_manager.warm_active is False
        _assert_lock_is_free(lock_path)

    def test_generative_false_does_not_update_last_activity(
        self, warm_manager: WarmModelManager
    ) -> None:
        """Why: The idle clock must reflect actual generative-model use, not
             incidental deterministic job completions — otherwise a stream of
             deterministic-only jobs would keep resetting the idle timer for
             a model that was never touched during them.
        What: Warms via a generative note_activity() call, records
             _last_activity, then calls note_activity(generative=False) and
             asserts _last_activity is unchanged.
        Test: _last_activity before == _last_activity after the
             generative=False call.
        """
        warm_manager.note_activity(generative=True)
        with warm_manager._state_lock:
            before = warm_manager._last_activity

        warm_manager.note_activity(generative=False)
        with warm_manager._state_lock:
            after = warm_manager._last_activity

        assert before == after

    def test_generative_false_does_not_call_render_lock(
        self, warm_manager: WarmModelManager
    ) -> None:
        """Why: A stronger, mechanistic check than "warm_active stays False" —
             proves render_lock's module-level entry point is never even
             called for a generative=False job, not merely that it happened
             to fail/no-op.
        What: Patches xgen.warm_manager.render_lock with a MagicMock; calls
             note_activity(generative=False); asserts the mock was never
             called.
        Test: mock.call_count == 0.
        """
        from unittest.mock import MagicMock, patch

        store: SettingsStore = warm_manager._settings_store  # white-box access
        store.update({"keep_warm": True})

        with patch("xgen.warm_manager.render_lock", MagicMock()) as mock_render_lock:
            warm_manager.note_activity(generative=False)
            assert mock_render_lock.call_count == 0


# ---------------------------------------------------------------------------
# WarmModelManager — non-blocking acquire in _ensure_warm_locked
# (Part 2 of the P0 deadlock hotfix)
# ---------------------------------------------------------------------------


class TestEnsureWarmLockedNonBlocking:
    """_ensure_warm_locked() must use the non-blocking render_lock acquire and
    never propagate RenderLockBusy or block the calling (worker) thread."""

    def test_contended_lock_skips_warming_without_raising(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        """Why: The Part 2 correctness requirement — if another process holds
             the machine-global render lock, warming must be skipped for this
             cycle, not raise (which would corrupt a job's SUCCEEDED status
             into FAILED — see xgen.api.jobs._worker_loop's note_activity
             call, wrapped in its own except Exception) and never block.
        What: A separate fd holds LOCK_EX on lock_path (simulating another
             process). Calls note_activity(generative=True) (which routes
             through _ensure_warm_locked with keep_warm=True). Asserts no
             exception propagates, warm_active stays False, and the call
             returns promptly.
        Test: No exception raised; warm_active is False after the call;
             elapsed well under a hypothetical hang.
        """
        store: SettingsStore = warm_manager._settings_store  # white-box access
        store.update({"keep_warm": True})

        holder_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        try:
            t0 = time.monotonic()
            warm_manager.note_activity(generative=True)  # must not raise
            elapsed = time.monotonic() - t0
        finally:
            fcntl.flock(holder_fd, fcntl.LOCK_UN)
            os.close(holder_fd)

        assert elapsed < 1.0, f"_ensure_warm_locked took {elapsed:.3f}s — it blocked"
        assert warm_manager.warm_active is False

    def test_free_lock_still_warms_normally(
        self, warm_manager: WarmModelManager, lock_path: Path
    ) -> None:
        """Why: Regression guard — switching to a non-blocking acquire must
             not accidentally break the common (uncontended) case.
        What: No external holder. Calls note_activity(generative=True) with
             keep_warm=True. Asserts warm_active becomes True and the OS
             lock is genuinely held.
        Test: warm_active is True; a fresh fd cannot take LOCK_NB on lock_path.
        """
        store: SettingsStore = warm_manager._settings_store  # white-box access
        store.update({"keep_warm": True})

        warm_manager.note_activity(generative=True)

        assert warm_manager.warm_active is True
        _assert_lock_is_held(lock_path)
