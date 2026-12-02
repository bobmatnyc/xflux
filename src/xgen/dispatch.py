"""Framework-free image dispatch: maps GenerationMode to the correct generator.

Why: Extracted from cli.py so that both cli.py and _api.py share identical
     dispatch logic without either importing the other. Keeping this module
     free of typer/click/rich lets _api.py import it safely.
What: _dispatch_image() acquires the machine-global render lock, selects the
     generator based on the GenerationMode discriminator, calls generate(req),
     and returns the ImageResult. Order: redux → fill → kontext → controlnet →
     plain (mirrors the original cli.py dispatch chain). An optional
     generator_cache (structurally typed via GeneratorCacheProtocol — see
     xgen.warm_manager.GeneratorCache, the only production implementation)
     lets the server process reuse a persistent generator instance instead of
     building a fresh one every call; the CLI never passes it, so its
     build-fresh-every-call behaviour is completely unchanged.
     Never directly imports typer or click. (rich is a first-party package
     dependency and may appear transitively via generator modules; that is
     acceptable — the hard guarantee is no CLI framework in the API import graph.)
     Never imports xgen.warm_manager — that module is server-only; coupling
     is one-directional (warm_manager's generator cache satisfies this
     module's Protocol structurally, with zero import from here).
Test: Pass mode='redux' with a mocked ReduxImageGenerator; assert generate()
     was called once. Pass mode='plain'; assert MFluxImageGenerator.generate()
     was called. Pass each mode and assert the correct generator is invoked.
     Pass a fake generator_cache; assert its .get(mode, config) is used
     instead of constructing a fresh generator, and that a second call with
     the same cache reuses the same generator instance.
"""

from __future__ import annotations

from typing import Any, Protocol, cast

from xgen.config import AppConfig
from xgen.generators.controlnet import ControlnetImageGenerator
from xgen.generators.fill import FillImageGenerator
from xgen.generators.image import MFluxImageGenerator, StepProgressCallback
from xgen.generators.kontext import KontextImageGenerator
from xgen.generators.redux import ReduxImageGenerator
from xgen.model_registry import ensure_model_enabled
from xgen.models import GenerationRequest, ImageResult
from xgen.output_guard import ensure_output_dir_writable
from xgen.render_lock import render_lock
from xgen.request_builder import GenerationMode

#: Dispatch modes whose generate() signature does NOT accept progress_cb.
_NO_PROGRESS_MODES: frozenset[str] = frozenset({"redux", "controlnet"})


class GeneratorCacheProtocol(Protocol):
    """Structural type for a process-lifetime generator cache (see xgen.warm_manager).

    Why: dispatch.py must stay free of any import from xgen.warm_manager (the
         server-only warm-cache module) so the CLI's plain per-call dispatch
         path never pulls in warm-manager machinery. A Protocol lets
         _dispatch_image accept xgen.warm_manager.GeneratorCache purely
         structurally, with zero import-time coupling in this direction.
    What: get(mode, config) returns a generator instance implementing the
          same .generate(...)/.unload() shape _dispatch_image would otherwise
          construct fresh, for the given dispatch mode — constructing and
          caching it on first use.
    Test: xgen.warm_manager.GeneratorCache.get() satisfies this Protocol
         structurally (no explicit inheritance declared) — see
         tests/test_warm_manager.py.
    """

    def get(self, mode: GenerationMode, config: AppConfig) -> Any: ...


def _select_generator(
    mode: GenerationMode,
    config: AppConfig,
    generator_cache: GeneratorCacheProtocol | None,
) -> Any:
    """Return the generator instance to use for `mode` — cached or freshly built.

    Why: Isolates the one "cached vs fresh" branch so the mode->class mapping
         itself is written exactly once, whether or not a cache is injected.
    What: When generator_cache is not None, delegates to its get(mode, config)
          (see GeneratorCacheProtocol). Otherwise constructs a fresh instance
          of the mode's generator class — byte-for-byte the pre-warm-cache
          behaviour, so a caller that never passes generator_cache (every CLI
          path) sees zero change.
    Test: generator_cache=None, mode='plain' -> a fresh MFluxImageGenerator.
         A fake generator_cache -> its .get() return value, used verbatim.
    """
    if generator_cache is not None:
        return generator_cache.get(mode, config)
    if mode == "redux":
        return ReduxImageGenerator(config=config)
    if mode == "fill":
        return FillImageGenerator(config=config)
    if mode == "kontext":
        return KontextImageGenerator(config=config)
    if mode == "controlnet":
        return ControlnetImageGenerator(config=config)
    return MFluxImageGenerator(config=config)


def _dispatch_image(
    req: GenerationRequest,
    mode: GenerationMode,
    config: AppConfig,
    progress_cb: StepProgressCallback | None = None,
    generator_cache: GeneratorCacheProtocol | None = None,
) -> ImageResult:
    """Dispatch a validated GenerationRequest to the correct image generator.

    Why: Centralises the mode-dispatch chain so both cli.py and _api.py call
         identical logic without duplication or risk of drift. progress_cb
         lets the RAW-develop pipeline (the only current caller that passes
         it — see xgen.develop.removal) report real per-step generation
         progress on a running job; ordinary CLI/API text-to-image callers
         never pass it and see no behavioural change. generator_cache is the
         server-only warm-model opt-in (see module docstring); omitting it
         (every CLI call site) preserves the original build-fresh-every-call
         behaviour exactly.
    What: First runs the opt-in gate (ensure_model_enabled) so an opt-in-only
         model raises UnverifiedModelError before any lock/native load. Then
         acquires the machine-global render lock, selects the generator via
         _select_generator, calls generate(req), and returns the ImageResult.
         Dispatch order: redux → fill → kontext → controlnet → plain
         (t2i/img2img/edit). progress_cb is forwarded to fill/kontext/plain
         (the three modes the develop pipeline's generative bridges use)
         since MFluxImageGenerator, FillImageGenerator, and
         KontextImageGenerator all accept it; redux and controlnet generators
         are out of the develop pipeline's scope and keep their original
         generate(req) signature (see _NO_PROGRESS_MODES).
    Test: Pass mode='redux' with a mocked ReduxImageGenerator; assert generate
         called. Pass mode='plain'; assert MFluxImageGenerator.generate called.
         Verify render_lock is acquired for every mode. Pass progress_cb with
         mode='fill'/'kontext'/'plain'; assert the mocked generator's generate()
         received progress_cb. Pass generator_cache twice with the same mode;
         assert the SAME generator instance received two generate() calls.
    """
    # Fail fast (issue #111) if the output directory is unmounted or read-only,
    # BEFORE the model-enable gate, the warm-cache/generator selection, the
    # render lock, or loading multi-GB model weights — a silent no-op on an
    # unmounted volume is worse than a clear up-front error, and this is the
    # cheapest possible check.
    ensure_output_dir_writable(req.output_dir)

    # Pre-flight gate: refuse an opt-in-only model (e.g. qwen-2512) BEFORE
    # acquiring the render lock or loading any native weights, so a model known
    # to natively crash the in-process app fails as a clean, catchable exception
    # (→ FAILED job) instead of aborting the whole process. No-op for every
    # ordinary model. See xgen.model_registry.ensure_model_enabled.
    ensure_model_enabled(req.model, unverified_enabled=config.enable_unverified_models)

    with render_lock(config):
        generator = _select_generator(mode, config, generator_cache)
        if mode in _NO_PROGRESS_MODES:
            return cast(ImageResult, generator.generate(req))
        return cast(ImageResult, generator.generate(req, progress_cb=progress_cb))
