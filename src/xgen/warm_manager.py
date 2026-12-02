"""Worker-thread-owned warm-model lifecycle: lock hold, generator cache, idle eviction.

Why: `xgen serve` pays the full model-load cost (multi-GB weight read from
     disk into unified memory) on EVERY job, even when the very next job uses
     the same model — because xgen.dispatch._dispatch_image builds a fresh
     generator inside its own render_lock() acquire/release per call (see its
     module docstring). For a desktop app driving many Improve renders in a
     row, that is minutes of wasted reload time. This module lets the server
     opt in to keeping a model resident (and the machine-global render lock
     held) BETWEEN jobs, while still guaranteeing the same "exactly one
     resident model machine-wide" invariant the lock exists to enforce, and
     auto-freeing after a configurable idle period so the machine is not
     permanently pinned at ~30 GB RSS.

     ALL render_lock acquire/release and ALL model load/unload happen on the
     JobManager's single worker thread — never the FastAPI request thread.
     This sidesteps a real hazard: render_lock's re-entrancy depth counter is
     process-wide (any thread may re-enter while another thread holds it —
     see xgen.render_lock's module docstring), so a second thread COULD
     technically enter without deadlocking, but doing the outer acquire/
     release from a request thread would race the worker thread's own nested
     acquires with no ordering guarantee, and a request thread evicting mid-job
     would call clear_cache() while the worker thread is still generating.
     Confining the outer hold + eviction to the worker thread — the same
     thread that performs every nested `with render_lock(config)` inside
     _dispatch_image/apply_removal/apply_seedvr2_upscale/compute_depth_map —
     makes the ordering trivially correct: everything that touches the lock
     happens strictly sequentially on one thread. WarmModelManager enforces
     this with a runtime check (_assert_worker_thread) rather than relying on
     caller discipline alone.
What: GeneratorCache is a process-lifetime cache of generator instances keyed
      by dispatch mode ("plain"/"fill"/"kontext"/"controlnet"/"redux"), plus a
      dedicated slot for the raw SeedVR2 upscaler model (not a BaseGenerator
      subclass — see xgen.develop.upscale). Each dispatch-mode generator
      already owns its OWN internal per-(model,quantize,lora) cache (see
      MFluxImageGenerator._model_cache and its siblings), so caching ONE
      generator instance per mode is sufficient to keep every model that mode
      has ever loaded resident — no finer keying is needed. get()/
      get_seedvr2() build lazily on first use; unload_all() drops every
      reference and calls each generator's own .unload() (which itself calls
      mlx.core.clear_cache() — see xgen.generators.image.MFluxImageGenerator.
      unload) before the outer render_lock is released.

      WarmModelManager owns one GeneratorCache plus the warm/idle state
      machine: note_activity() (called after every job) holds the lock warm
      when settings.keep_warm is True (first call acquires it; later calls
      are a fast no-op) or evicts immediately when keep_warm is False (today's
      per-job behaviour, unchanged). maybe_idle_evict() is called by the
      worker loop when its timed queue.get() times out with no job pending —
      if warm and idle past settings.idle_ttl_seconds, it evicts. warm_now()/
      evict_now() back POST /v1/models/warm and /v1/models/evict — see their
      docstrings for exactly which models warm_now() preloads.

      Concurrency: _state_lock (a plain threading.Lock, NOT the fcntl render
      lock) guards warm_active/last_activity/the GeneratorCache's own dict so
      the status endpoint (GET /v1/settings, read from the FastAPI request
      thread) can safely read warm_active/resident_models while the worker
      thread is concurrently updating them. It is held only for simple
      dict/flag reads-and-writes, never across a render_lock acquire/release
      or a model load (those happen outside _state_lock, guarded instead by
      _assert_worker_thread's single-thread confinement).

      Invariant: while WarmModelManager holds the outer render_lock (warm_active
      is True), the OS-level fcntl flock in xgen.render_lock is held by this
      process — a second xgen process (another `xflux` CLI invocation, or a
      second `xflux serve`) attempting to acquire it blocks/queues exactly as
      it would for an ordinary in-flight render (see render_lock's own
      docstring). So "at most one process holds a rendering model resident at
      a time" continues to hold even while idle between jobs — the whole
      point of this module is to trade that machine-wide exclusivity for
      warm-start latency, not to weaken it.
Test: See tests/test_warm_manager.py — a fake render_lock/clear_cache
      boundary (module-level counters, no real fcntl/MLX) and fake generator
      objects (recording .generate()/.unload() calls) verify: a job holds the
      lock and populates the cache; a second job reuses the SAME cached
      generator (not rebuilt); an idle tick past TTL unloads + releases
      (clear_cache called exactly once, cache emptied); warm_now()/evict_now()
      control actions; keep_warm=False evicts every job and never holds
      across jobs; calling any lock-touching method off the bound worker
      thread raises RuntimeError; while warm, warm_active is True (the
      invariant helper contract).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

from xgen.render_lock import RenderLockBusy, render_lock
from xgen.settings_store import SettingsStore

if TYPE_CHECKING:
    from xgen.config import AppConfig
    from xgen.request_builder import GenerationMode

logger = logging.getLogger(__name__)

#: GeneratorCache key for the SeedVR2 upscale model slot — distinct namespace
#: from the GenerationMode string keys used for dispatch-routed generators.
SEEDVR2_CACHE_KEY: str = "seedvr2"

#: Dispatch modes preloaded by WarmModelManager.warm_now() — chosen as the
#: two generative stages a typical Improve run actually exercises: dev-kontext
#: for generative removal (mode="kontext") and SeedVR2 for the default
#: "faithful" ai_enhance pass (see get_seedvr2). aperture's DepthPro model
#: is deliberately NOT preloaded — aperture defaults to off (0.0) and is a
#: less common request than removal/ai_enhance.
_WARM_PRELOAD_MODES: tuple[GenerationMode, ...] = ("kontext",)


def _build_dispatch_generator(mode: GenerationMode, config: AppConfig) -> Any:
    """Construct a fresh generator instance for `mode` (mirrors dispatch._dispatch_image).

    Why: The exact same mode -> class mapping xgen.dispatch._dispatch_image
         uses for its per-call fresh instance — kept as a free function
         (rather than importing dispatch.py, which would create a dispatch
         <-> warm_manager import cycle since dispatch.py types against this
         module's cache structurally) so GeneratorCache can build the SAME
         generator classes lazily on first cache miss.
    What: Lazily imports each generator class (mirrors every generator
          module's own lazy-mflux-import discipline) and returns a fresh
          instance configured with `config`.
    Test: See tests/test_warm_manager.py — mode="plain" returns an
         MFluxImageGenerator instance; each of the five modes maps to its
         documented class.
    """
    from xgen.generators.controlnet import ControlnetImageGenerator
    from xgen.generators.fill import FillImageGenerator
    from xgen.generators.image import MFluxImageGenerator
    from xgen.generators.kontext import KontextImageGenerator
    from xgen.generators.redux import ReduxImageGenerator

    if mode == "redux":
        return ReduxImageGenerator(config=config)
    if mode == "fill":
        return FillImageGenerator(config=config)
    if mode == "kontext":
        return KontextImageGenerator(config=config)
    if mode == "controlnet":
        return ControlnetImageGenerator(config=config)
    return MFluxImageGenerator(config=config)


def _build_seedvr2_model(config: AppConfig) -> Any:  # noqa: ARG001 - config kept for signature parity/future use
    """Lazily import mflux and construct a fresh SeedVR2 model instance.

    Why: Mirrors xgen.develop.upscale.apply_seedvr2_upscale's own model
         construction exactly (same class, same quantize=None/model_path=None/
         ModelConfig.seedvr2_3b() kwargs) so a cached instance behaves
         identically to a freshly-built one.
    What: Imports mflux's SeedVR2 + ModelConfig lazily (keeps this module's
          import light for tests/CLI startup) and returns
          SeedVR2(quantize=None, model_path=None, model_config=ModelConfig.seedvr2_3b()).
    Test: See tests/test_warm_manager.py — mflux is monkeypatched via
         sys.modules; asserts the constructed model matches the stub class.
    """
    from mflux.models.common.config.model_config import ModelConfig  # noqa: PLC0415
    from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: PLC0415

    return SeedVR2(quantize=None, model_path=None, model_config=ModelConfig.seedvr2_3b())


class GeneratorCache:
    """Process-lifetime cache of generator instances, keyed by dispatch mode.

    Why: A single generator instance per mode is sufficient — each generator
         class already owns its own internal per-(model,quantize,lora) cache
         (see MFluxImageGenerator._model_cache), so this cache does not need
         to be keyed by model name too.
    What: get(mode, config) returns the cached generator for `mode`,
          constructing it via _build_dispatch_generator on first miss.
          get_seedvr2(config) mirrors this for the one non-BaseGenerator
          model slot. resident_models() lists the cache keys currently
          populated (for the settings-status endpoint). unload_all() calls
          .unload() on every cached dispatch generator (dropping the raw
          SeedVR2 reference directly — it has no .unload() method of its
          own; its buffers are freed by the render_lock's own
          clear_cache() on outermost release) and empties the cache.
    Test: get("plain", cfg) called twice returns the SAME object (identity).
         get_seedvr2(cfg) called twice returns the same object. unload_all()
         calls .unload() on each dispatch generator exactly once and leaves
         resident_models() == [].
    """

    def __init__(self) -> None:
        """Initialise with empty generator and SeedVR2 slots.

        Test: A fresh GeneratorCache has resident_models() == [].
        """
        self._generators: dict[str, Any] = {}
        self._seedvr2_model: Any = None
        self._lock = threading.Lock()

    def get(self, mode: GenerationMode, config: AppConfig) -> Any:
        """Return the cached generator for `mode`, building it on first use.

        Test: See class docstring.
        """
        key = str(mode)
        with self._lock:
            generator = self._generators.get(key)
            if generator is None:
                generator = _build_dispatch_generator(mode, config)
                self._generators[key] = generator
            return generator

    def get_seedvr2(
        self, config: AppConfig, *, factory: Callable[[AppConfig], Any] = _build_seedvr2_model
    ) -> Any:
        """Return the cached SeedVR2 model, building it via `factory` on first use.

        Why: `factory` is injectable so tests can supply a stub instead of
             importing real mflux.
        Test: See class docstring.
        """
        with self._lock:
            if self._seedvr2_model is None:
                self._seedvr2_model = factory(config)
            return self._seedvr2_model

    def resident_models(self) -> list[str]:
        """Return the cache keys currently populated, for status reporting.

        Test: Empty cache -> []. After get("plain", cfg) and get_seedvr2(cfg):
             sorted result == ["plain", "seedvr2"].
        """
        with self._lock:
            names = list(self._generators.keys())
            if self._seedvr2_model is not None:
                names.append(SEEDVR2_CACHE_KEY)
            return names

    def unload_all(self) -> None:
        """Unload every cached dispatch generator and drop the SeedVR2 reference.

        Why: Called on eviction (idle timeout, explicit /v1/models/evict, or
             keep_warm turned off) immediately BEFORE the outer render_lock is
             released, so each generator's own unload() (clearing ITS
             internal _model_cache) runs while the lock is still held —
             mirroring the non-warm per-job unload() call sites elsewhere in
             the codebase (e.g. MFluxImageGenerator.generate()'s low_ram path).
        Test: See class docstring.
        """
        with self._lock:
            for key, generator in self._generators.items():
                try:
                    generator.unload()
                except Exception:  # noqa: BLE001 - eviction must never fail the caller
                    logger.warning("GeneratorCache: unload() failed for %r", key, exc_info=True)
            self._generators.clear()
            self._seedvr2_model = None


class WarmModelManager:
    """Worker-thread-owned warm hold + idle-eviction state machine.

    Why: See module docstring — centralises "should the lock stay held after
         this job?" so JobManager's worker loop only needs to call
         note_activity() after each job and maybe_idle_evict() on each timed
         queue.get() timeout, without knowing render_lock's re-entrancy
         details itself.
    What: Wraps one GeneratorCache plus warm_active/last_activity state.
          bind_worker_thread() MUST be called once, from the JobManager
          worker thread, before any other method — every method that touches
          the render lock or a model asserts it is running on that same
          thread. note_activity()/maybe_idle_evict()/warm_now()/evict_now()
          are documented individually below.
    Test: See module docstring.
    """

    def __init__(self, config: AppConfig, settings_store: SettingsStore | None = None) -> None:
        """Store config/settings and initialise cold (not warm) state.

        Why: settings_store defaults to a fresh SettingsStore() (reading the
             real Application Support settings.json) so production wiring
             (xgen.api.app.create_app) needs no extra plumbing; tests inject
             an isolated store pointed at a tmp_path file.
        Test: A fresh WarmModelManager has warm_active is False and
             resident_models() == [].
        """
        self._config: AppConfig = config
        self._settings_store: SettingsStore = settings_store or SettingsStore()
        self._cache: GeneratorCache = GeneratorCache()
        self._state_lock = threading.Lock()
        self._warm_active: bool = False
        self._last_activity: float = 0.0
        self._lock_cm: AbstractContextManager[None] | None = None
        self._worker_thread_id: int | None = None

    # --- setup (worker thread) ------------------------------------------- #

    def bind_worker_thread(self) -> None:
        """Record the calling thread as the sole thread allowed to touch the lock.

        Why: Must be called from inside JobManager._worker_loop, once, before
             the loop starts processing jobs — every other method below
             checks against the thread id recorded here.
        Test: Call from thread A; call note_activity() from thread B; assert
             RuntimeError.
        """
        self._worker_thread_id = threading.get_ident()

    def _assert_worker_thread(self) -> None:
        """Raise RuntimeError unless called from the bound worker thread.

        Why: The single hard safety rule this whole module exists to enforce
             — see module docstring's "Why" for the cross-thread hazard this
             prevents.
        Test: See bind_worker_thread's test note.
        """
        if self._worker_thread_id is None or threading.get_ident() != self._worker_thread_id:
            raise RuntimeError(
                "WarmModelManager: render-lock/model lifecycle operations must run "
                "on the JobManager worker thread (call bind_worker_thread() first)."
            )

    # --- status (any thread) ----------------------------------------------- #

    @property
    def warm_active(self) -> bool:
        """Whether the outer render lock is currently held warm.

        Why: Read by the settings-status endpoint from the FastAPI request
             thread — guarded by _state_lock, never touches the fcntl lock
             itself.
        Test: False on a fresh manager; True after note_activity() with
             keep_warm=True has run once on the bound worker thread.
        """
        with self._state_lock:
            return self._warm_active

    def resident_models(self) -> list[str]:
        """Delegate to the underlying GeneratorCache (safe from any thread).

        Test: See GeneratorCache.resident_models.
        """
        return self._cache.resident_models()

    def generator_cache(self) -> GeneratorCache:
        """Return the underlying GeneratorCache for injection into dispatch/pipeline calls.

        Why: JobManager's seams pass this into _generate_image_seam/
             _develop_seam/_style_seam so generation calls route through the
             SAME cache this manager warms/evicts, rather than each seam
             building its own.
        Test: Returns the same object across repeated calls (identity).
        """
        return self._cache

    # --- worker-thread-only lifecycle -------------------------------------- #

    def note_activity(self, generative: bool) -> None:
        """Record job completion; hold the lock warm (keep_warm=True) or evict now.

        Why: Called by the worker loop after every job (generate/develop/
             style) reaches a terminal state. This is the ONE place that
             decides "keep the model resident for next time?" — everything
             else (idle timeout, manual free) only ever tears down what this
             method set up. `generative` gates this entirely: a job that
             never actually loaded/used a generative model (a purely
             deterministic develop job — crop/white-balance/dehaze/sharpen
             only, no removal/ai_enhance/aperture) has nothing to warm and
             nothing to evict, so it must not touch the render lock at all —
             not even the non-blocking probe Part 1/2 made safe. This is a
             correctness/cleanliness gate, not merely an optimisation: it
             keeps warm/evict churn tied to actual model use. GENERATE and
             STYLE jobs are always generative — callers pass generative=True
             unconditionally for those (see xgen.api.jobs._worker_loop).
        What: When generative is False: returns immediately — no settings
              read, no last_activity update, no render_lock touch. When
              generative is True: reads the current Settings, updates
              last_activity, then acquires the outer render_lock ONCE (a
              no-op if already warm — see _ensure_warm_locked, which is now
              non-blocking-safe: if another process holds the machine-global
              lock, it simply skips warming this cycle rather than blocking
              or raising). When keep_warm is False: evicts immediately
              (today's per-job behaviour — the model never survives past
              this job).
        Test: See module docstring's coverage list. generative=False is a
             total no-op (asserted via a spy on render_lock / _ensure_warm_locked
             never being invoked); generative=True preserves all prior
             behaviour under both keep_warm=True and keep_warm=False.
        """
        self._assert_worker_thread()
        if not generative:
            return
        settings = self._settings_store.get()
        with self._state_lock:
            self._last_activity = time.monotonic()
        if settings.keep_warm:
            self._ensure_warm_locked()
        else:
            self._evict_locked()

    def maybe_idle_evict(self) -> bool:
        """Evict if warm and idle past idle_ttl_seconds; return True if it did.

        Why: Called by the worker loop each time its timed queue.get() times
             out with no job pending — this IS the idle-eviction mechanism;
             there is no separate timer thread (see module docstring).
        What: No-ops (returns False) when not currently warm. Otherwise
              compares elapsed idle time against the CURRENT
              settings.idle_ttl_seconds (re-read every call, so a live
              settings change takes effect on the next tick) and evicts when
              exceeded.
        Test: warm + elapsed < ttl -> False, still warm. warm + elapsed >= ttl
             -> True, evicted (cache empty, warm_active False).
        """
        self._assert_worker_thread()
        with self._state_lock:
            active = self._warm_active
            last = self._last_activity
        if not active:
            return False
        settings = self._settings_store.get()
        if time.monotonic() - last < settings.idle_ttl_seconds:
            return False
        self._evict_locked()
        return True

    def warm_now(self) -> None:
        """Control action backing POST /v1/models/warm: hold the lock + preload.

        Why: Lets a user proactively warm up before a burst of Improve renders
             (rather than eating the cold-start cost on the first one).
        What: Acquires the outer render_lock (no-op if already warm), then
              preloads _WARM_PRELOAD_MODES ("kontext" — dev-kontext, used by
              generative removal) into the GeneratorCache plus the SeedVR2
              upscale model (the default "faithful" ai_enhance backend) via
              get_seedvr2(). Updates last_activity so the idle clock starts
              fresh from this call.
        Test: After warm_now(), warm_active is True and
             resident_models() >= {"kontext", "seedvr2"}.
        """
        self._assert_worker_thread()
        self._ensure_warm_locked()
        for mode in _WARM_PRELOAD_MODES:
            self._cache.get(mode, self._config)
        self._cache.get_seedvr2(self._config)
        with self._state_lock:
            self._last_activity = time.monotonic()

    def evict_now(self) -> None:
        """Control action backing POST /v1/models/evict ("Free now").

        Test: After evict_now(), warm_active is False and
             resident_models() == [].
        """
        self._assert_worker_thread()
        self._evict_locked()

    # --- internal (worker-thread-only; NOT re-entrant-safe from other threads) - #

    def _ensure_warm_locked(self) -> None:
        """Attempt a NON-BLOCKING render_lock acquire; a no-op if already warm OR contended.

        Why: Split out of note_activity/warm_now so both share the exact same
             "already warm? no-op" guard. MUST NEVER BLOCK the worker thread
             (see xgen.api.jobs._worker_loop — this is the sole caller path
             that runs on the single worker thread standing between the job
             queue and every future job): if another xgen process already
             holds the machine-global render lock (e.g. a wedged/long-running
             process, or an ordinary in-flight render elsewhere), warming is
             simply skipped for this cycle rather than parking the worker
             thread in a blocking flock() forever — the deadlock this whole
             module's non-blocking-acquire machinery exists to prevent. The
             next note_activity()/warm_now() call gets another chance.
        What: When not already warm, attempts render_lock(config,
              blocking=False).__enter__() (rather than a `with` block, since
              it must stay entered across many subsequent worker-loop
              iterations) and records it so _evict_locked can __exit__() it
              later. Every nested `with render_lock(config)` performed inside
              _dispatch_image/apply_removal/apply_seedvr2_upscale/
              compute_depth_map during this warm window re-enters this SAME
              outer lock (render_lock's process-wide depth counter — see
              xgen.render_lock) rather than opening a second OS lock, so
              clear_cache() does NOT fire between jobs while warm. When the
              non-blocking acquire raises RenderLockBusy (another process
              holds it), catches it, logs at debug level, and returns with
              warm_active left False — no exception propagates to the caller.
        Test: Calling twice in a row only enters the lock once (assert the
             underlying fake render_lock's enter-count == 1). When the lock
             is externally held (a second fd holds it in the test), this
             returns without raising and warm_active stays False.
        """
        with self._state_lock:
            if self._warm_active:
                return
        cm = render_lock(self._config, blocking=False)
        try:
            cm.__enter__()
        except RenderLockBusy:
            logger.debug(
                "WarmModelManager: render lock is held by another process; skipping warm this cycle"
            )
            return
        with self._state_lock:
            self._lock_cm = cm
            self._warm_active = True

    def _evict_locked(self) -> None:
        """Unload every cached model and release the outer render_lock, if held.

        Why: Order matters: models must be unloaded (dropping every
             generator's _model_cache reference) BEFORE the lock's __exit__
             calls clear_cache() on outermost release — otherwise clear_cache
             would run while the weight tensors are still referenced by a
             live generator, achieving nothing.
        What: No-ops when not currently warm. Otherwise calls
              self._cache.unload_all(), then __exit__()s the held render_lock
              context manager (its outermost release triggers
              _mlx_shim.clear_cache() — see xgen.render_lock's module
              docstring), then clears warm_active/_lock_cm.
        Test: See module docstring's coverage list.
        """
        with self._state_lock:
            active = self._warm_active
            cm = self._lock_cm
        if not active:
            return
        self._cache.unload_all()
        if cm is not None:
            cm.__exit__(None, None, None)
        with self._state_lock:
            self._warm_active = False
            self._lock_cm = None
