"""Multi-model MFLUX image generator backed by the model registry.

Why: Wraps the mflux Python API directly (no subprocess) for minimum overhead on
     Apple Silicon — MLX stays in-process, Metal GPU acceleration applies
     throughout, and we retain full control over model lifecycle.
What: MFluxImageGenerator.generate() resolves the model spec from the registry,
      loads the correct mflux class (or reuses a cached instance), builds the
      right generate_image kwargs for that model, saves the PNG (+ optional JSON
      sidecar), and returns an ImageResult.  Supports all models registered in
      MODEL_REGISTRY.  All mflux imports are lazy.
Test: Mock the lazy mflux imports; call generate() with model="dev"; assert the
      returned ImageResult.path exists and model fields are correct.
      Assert the model constructor is invoked exactly once across multiple calls
      with the same (model_name, quantize, lora_paths) parameters.
      Assert an edit model called without req.image_path raises ValueError.
      Assert an unknown model name raises ValueError with a helpful message.
      (Mark as @pytest.mark.integration to skip without mflux installed.)
"""

from __future__ import annotations

import importlib
import json
import logging
import random
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from PIL import Image as PILImage
from slugify import slugify

from xgen._mlx_shim import shim as _mlx_shim
from xgen.anatomy_guard import AnatomyDetector, AnatomyGuard
from xgen.config import AppConfig, _ensure_mlx_configured
from xgen.controls import merge_prompt
from xgen.generators.base import BaseGenerator
from xgen.model_registry import MODEL_REGISTRY, ModelSpec
from xgen.models import GenerationRequest, ImageResult
from xgen.prompt_formatter import dispatch_prompt_text, format_prompt
from xgen.prompt_limits import check_prompt_length, prompt_length_fields

logger = logging.getLogger(__name__)


def _default_now_tag() -> str:
    """Return a compact local-time string for embedding in output filenames.

    Why: Provides a human-readable uniqueness component so successive calls
         with the same (prompt, model, seed) produce distinct filenames and
         never silently overwrite a previous result.
    What: Formats datetime.now() as "YYYYmmddTHHMMSS" (15 chars, no spaces
          or separators that are problematic on any major filesystem).
    Test: Assert len(_default_now_tag()) == 15.
          Assert _default_now_tag() contains only digits and one "T".
    """
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def _build_output_stem(
    prompt: str,
    model: str,
    seed: int,
    now_tag_fn: Callable[[], str],
) -> str:
    """Build a unique, filesystem-safe output filename stem (no extension).

    Why: Encoding model, prompt, seed, and a timestamp in the stem prevents
         outputs from different models, prompts, or successive runs of identical
         parameters from silently overwriting each other.  The old slug+seed
         scheme collides when the same (prompt, seed) is run with two different
         model names (e.g. "dev" vs "qwen").
    What: Returns ``"{prompt_slug}_{model_slug}_{seed}_{now_tag}"`` where
          prompt_slug = slugify(prompt)[:48] (or "img" if the slug is empty
          after slugification), model_slug = slugify(model), and
          now_tag = now_tag_fn().  All components are filesystem-safe by
          construction (slugify strips problematic characters; the timestamp
          contains only digits and one "T").
    Test: Call with model="qwen", seed=42, now_tag_fn=lambda: "T1";
          assert "qwen" in stem and "42" in stem and stem.endswith("T1").
          Call with a very long prompt; assert len(stem) <= 85.
          Call with prompt containing "/"; assert "/" not in stem.
    """
    prompt_slug = slugify(prompt)[:48] or "img"
    model_slug = slugify(model)
    now_tag = now_tag_fn()
    return f"{prompt_slug}_{model_slug}_{seed}_{now_tag}"


def _resolve_guidance(spec: ModelSpec, req_guidance: float) -> float | None:
    """Return the guidance value to pass to generate_image for this model.

    Why: Some models (ZImage, Ideogram4) accept guidance=None to signal
         guidance-free inference.  Others (Flux1, QwenImage) require a float.
         Passing None to the wrong model raises a TypeError at runtime.
    What: When spec.nullable_guidance is True and spec.default_guidance is None
          (i.e. the model is inherently guidance-free), returns None regardless of
          the float stored in req_guidance.  Otherwise returns req_guidance as-is.
    Test: Call with a spec where nullable_guidance=True, default_guidance=None;
          assert result is None.  Call with nullable_guidance=False; assert
          result == req_guidance.
    """
    if spec.nullable_guidance and spec.default_guidance is None:
        return None
    return req_guidance


def _get_pil_image(result: Any, spec: ModelSpec) -> PILImage.Image:
    """Extract the PIL image from a generate_image return value.

    Why: Most mflux models return a GeneratedImage wrapper with a .image attribute,
         but ZImage returns PIL.Image directly.  This helper normalises both shapes.
    What: If spec.returns_pil_directly is True, casts result to PILImage.Image and
          returns it.  Otherwise accesses result.image (the GeneratedImage contract).
    Test: Call with returns_pil_directly=True and a mock PIL image; assert the
          return value IS the input (no .image lookup).  Call with False and a mock
          GeneratedImage; assert result.image is accessed.
    """
    if spec.returns_pil_directly:
        return cast(PILImage.Image, result)
    pil: PILImage.Image = result.image
    return pil


#: Generic per-diffusion-step progress callback shared by every mflux-backed
#: generator (MFluxImageGenerator, FillImageGenerator, KontextImageGenerator)
#: and forwarded, unmodified, through xgen.dispatch._dispatch_image and
#: xgen.develop.removal's two bridges. Kept generic (no develop-specific
#: types) so plain generate jobs can use it too:
#:   fraction: 0.0-1.0 complete for the CURRENT diffusion run.
#:   step: 1-based current diffusion step, or None if unknown.
#:   total_steps: total diffusion steps for the current run, or None if unknown.
StepProgressCallback = Callable[[float, int | None, int | None], None]


class _StepProgressCallback:
    """mflux InLoopCallback that forwards per-diffusion-step progress to a callable.

    Why: mflux exposes per-step progress only via its InLoopCallback Protocol
         (mflux.callbacks.callback.InLoopCallback), registered on a model
         through model.callbacks.register(...) and invoked once per diffusion
         step with the current step index and a tqdm `time_steps` instance
         (mflux.callbacks.callback_registry.CallbackRegistry.register duck-types
         on the presence of call_in_loop). Wrapping that Protocol here keeps
         every other layer (run_develop, apply_removal/apply_img2img_enhance,
         JobManager) working with a plain StepProgressCallback instead of
         depending on mflux's callback types at all.
    What: call_in_loop computes the fraction complete for the current step
          from time_steps.n / time_steps.total (the tqdm progress bar mflux
          passes in) when both are usable, falling back to
          (t + 1) / config.num_inference_steps when time_steps.total is falsy
          (e.g. a stub in tests). The fraction is clamped to [0.0, 1.0]. The
          1-based step is time_steps.n + 1 when time_steps.n is usable, else
          t + 1; total_steps is time_steps.total when truthy, else
          config.num_inference_steps (either may end up None). All three are
          forwarded to the wrapped progress_cb. Any exception raised by
          progress_cb is caught and logged — a caller's progress reporting
          must never abort generation.
    Test: See tests/test_generators.py — a stub time_steps with n=3, total=10
          forwards (0.3, 4, 10). A time_steps with total=0/None falls back to
          fraction=(t + 1) / config.num_inference_steps and total_steps=
          config.num_inference_steps. A raising progress_cb does not
          propagate.
    """

    def __init__(self, progress_cb: StepProgressCallback) -> None:
        self._progress_cb = progress_cb

    def call_in_loop(
        self,
        t: int,
        seed: int,
        prompt: str,
        latents: Any,
        config: Any,
        time_steps: Any,
    ) -> None:
        total = getattr(time_steps, "total", None)
        current = getattr(time_steps, "n", None)
        num_inference_steps = getattr(config, "num_inference_steps", None)
        if total:
            fraction = (current / total) if current is not None else (t + 1) / total
        else:
            fraction = (t + 1) / num_inference_steps if num_inference_steps else 0.0
        fraction = max(0.0, min(1.0, float(fraction)))

        step: int | None = (current + 1) if current is not None else (t + 1)
        total_steps: int | None = total if total else num_inference_steps

        try:
            self._progress_cb(fraction, step, total_steps)
        except Exception:  # noqa: BLE001 — progress reporting must never abort generation
            logger.warning("develop progress_cb raised; ignoring", exc_info=True)


def _register_progress_callback(model: Any, progress_cb: StepProgressCallback | None) -> None:
    """Register a per-step progress reporter on model.callbacks when requested.

    Why: mflux's CallbackRegistry.register() has no unregister and simply
         appends to an in_loop list, so this helper is called exactly once per
         generate() invocation (never per anatomy-guard retry) — retries reuse
         the same cached model and the single handler registered here already
         covers every model.generate_image() call made during that one
         generate() invocation. A caller that keeps ONE generator instance
         alive across MULTIPLE top-level generate(..., progress_cb=...) calls
         would accumulate one handler per call; this is not a concern for the
         develop-job worker, which always constructs a fresh generator per
         dispatch (see xgen.dispatch._dispatch_image).
    What: No-op when progress_cb is None (the default — callers that never
          asked for progress reporting see zero behavioural change). Otherwise
          wraps progress_cb in _StepProgressCallback and registers it via
          model.callbacks.register(...).
    Test: See tests/test_generators.py — progress_cb=None registers nothing;
          progress_cb=<callable> registers exactly one handler that forwards
          simulated in-loop calls to it.
    """
    if progress_cb is None:
        return
    model.callbacks.register(_StepProgressCallback(progress_cb))


def build_effective_prompt(req: GenerationRequest) -> str:
    """Compute the effective plain-text prompt by merging controls into the base prompt.

    Why: Pure seam so tests can verify the merge-before-format_prompt ordering
         without loading mflux. Extracting this helper ensures the pipeline
         always merges controls into PLAIN TEXT before any model-specific
         formatting (e.g. ideogram JSON wrapping), satisfying merge_prompt's
         PRECONDITION that base_prompt is never already-formatted JSON.
         When req.raw_prompt is True the function short-circuits and returns
         req.prompt verbatim — no controls merge, no formatting. This keeps
         the sidecar honest: it records exactly what reached generate_image.
    What: Returns req.prompt immediately when req.raw_prompt is True.
         Returns merge_prompt(req.prompt, req.controls) when controls are
         non-None and non-empty; returns req.prompt unchanged when controls is
         None or empty. Always returns plain text — format_prompt() must be
         called AFTER this function.
    Test: raw_prompt=True + non-empty controls → returns req.prompt unchanged
         (controls NOT merged). Example:
         build_effective_prompt(req with raw_prompt=True, controls=WS) == "a fox".
         build_effective_prompt(GenerationRequest(prompt="a fox", model="dev",
         controls=GenerationControls(shot_size=CameraSize.WS))) == "a fox, wide shot".
         build_effective_prompt(GenerationRequest(prompt="a fox", model="dev",
         controls=None)) == "a fox".
         build_effective_prompt(GenerationRequest(prompt="a fox", model="dev",
         controls=GenerationControls())) == "a fox" (empty controls → unchanged).
    """
    if req.raw_prompt:
        return req.prompt
    if req.controls is not None and not req.controls.is_empty():
        return merge_prompt(req.prompt, req.controls)
    return req.prompt


def build_prompts(req: GenerationRequest, spec: ModelSpec) -> tuple[str, str | dict[str, Any]]:
    """Return (effective_prompt, dispatch_prompt) for this request and model.

    Why: Two different strings matter and they are easy to confuse. The
         EFFECTIVE prompt is the plain text the user asked for once controls
         are merged — that is what the sidecar records under "prompt". The
         DISPATCH prompt is what generate_image actually receives, after
         per-model formatting (ideogram wraps it in a JSON caption). The
         token-limit check (#114) must measure the dispatch prompt, because
         that is the string the text encoder tokenizes. Deriving both from one
         pure function means generate() can compute the dispatch prompt for the
         pre-flight check without risking divergence from _generate_one.
    What: raw_prompt=True short-circuits to (req.prompt, req.prompt) — verbatim,
          no controls merge, no model formatting. Otherwise merges controls into
          plain text first (build_effective_prompt), then applies
          format_prompt() for the model's prompt style. The ordering satisfies
          merge_prompt's PRECONDITION that its base_prompt is never
          already-formatted JSON.
          The dispatch prompt is a str for every model except ideogram, whose
          formatter emits the JSON-caption DICT that mflux's Ideogram4 accepts
          directly — hence the union return. Callers that dispatch pass it to
          generate_image unchanged; callers that MEASURE it must first run it
          through prompt_formatter.dispatch_prompt_text (#115).
    Test: build_prompts(req with raw_prompt=True, controls set) returns
          (req.prompt, req.prompt).
          With spec.prompt_style="passthrough" both elements are equal.
          With spec.prompt_style="ideogram" the second element is the JSON
          caption dict and the first stays plain text.
    """
    if req.raw_prompt:
        return req.prompt, req.prompt
    effective_prompt = build_effective_prompt(req)
    return effective_prompt, format_prompt(effective_prompt, spec.prompt_style)


def _build_generate_kwargs(
    spec: ModelSpec,
    req: GenerationRequest,
    seed: int,
) -> dict[str, Any]:
    """Build the keyword-argument dict for model.generate_image(**kwargs).

    Why: Each mflux model class has a slightly different generate_image signature —
         edit models need image_paths (list), Ideogram4 lacks negative_prompt,
         guidance-free models want None rather than a float, and t2i models support
         img2img via image_path + image_strength.  Centralising the mapping here
         keeps the main generate() method model-agnostic.
    What: Builds a base dict of universal kwargs (seed, prompt, steps, dimensions),
          then applies per-spec rules:
            - guidance: None for nullable guidance-free specs, float otherwise.
            - negative_prompt: omitted entirely when spec.supports_negative_prompt=False.
            - image_paths: list wrapping req.image_path for edit-kind models.
            - image_path + image_strength: added for t2i models when both are set
              (img2img mode); allows partial denoising of a source image.
          Raises ValueError when an edit model is called without an image path.
    Test: Call with an edit spec and req.image_path=None; assert ValueError.
          Call with a non-negative-prompt spec; assert "negative_prompt" not in
          the returned dict.  Call with nullable_guidance=True, default_guidance=None;
          assert kwargs["guidance"] is None.
          Call with a t2i spec and req.image_path + req.image_strength set; assert
          kwargs["image_path"] and kwargs["image_strength"] are present.
    """
    # Note: "prompt" is NOT set here. _generate_one sets it after applying
    # controls merging and per-model formatting (or verbatim for raw_prompt).
    # Setting a stale req.prompt here and overwriting it in _generate_one
    # was the root of Finding 3 (dead value) and masked Finding 1's bug.
    kwargs: dict[str, Any] = {
        "seed": seed,
        "num_inference_steps": req.steps,
        "height": req.height,
        "width": req.width,
        "guidance": _resolve_guidance(spec, req.guidance),
    }

    if spec.supports_negative_prompt:
        kwargs["negative_prompt"] = req.negative_prompt

    if spec.kind == "edit":
        if req.image_path is None:
            raise ValueError(
                f"Model {req.model!r} is an image-editing model and requires an "
                "input image.  Pass --image / -i <path> to provide one."
            )
        kwargs["image_paths"] = [req.image_path]

    # Img2img mode: t2i models accept image_path + image_strength natively.
    # The CLI ensures strength is always provided when image_path is set for t2i.
    if spec.kind == "t2i" and req.image_path is not None and req.image_strength is not None:
        kwargs["image_path"] = req.image_path
        kwargs["image_strength"] = req.image_strength

    return kwargs


class MFluxImageGenerator(BaseGenerator[ImageResult]):
    """Multi-model image generator dispatched through the model registry.

    Why: Direct API use (not subprocess) keeps MLX tensors on the Metal GPU
         through the full pipeline — faster, less memory copying, simpler code.
         Registry dispatch keeps model-specific logic in model_registry.py, not
         scattered across if/elif chains in the generator.
    What: On generate() the spec is looked up from MODEL_REGISTRY by req.model.
          The correct mflux class is imported lazily, stored in the instance-level
          cache keyed by (model_name, quantize, lora_paths), and reused across
          calls.  generate_image is called with kwargs built per the ModelSpec.
          The result is saved as PNG (+ JSON sidecar when req.metadata is True).
    Test: Patch mflux.models.* imports inside generate(); call generate() twice
          with identical params; assert the model constructor was called exactly
          once.  Pass an unknown model name; assert ValueError.
          Pass model="qwen-edit" without image_path; assert ValueError.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        _now_tag_fn: Callable[[], str] | None = None,
        _anatomy_detector: AnatomyDetector | None = None,
    ) -> None:
        """Initialise with an empty model cache, optional config, and timestamp factory.

        Why: Model weights are multi-GB; loading them once per unique
             (model_name, quantize, lora_paths) combination avoids reloading on
             every generate() call — critical when generating many images in batch.
             Config enables memory limits and low-RAM mode without globals.
             _now_tag_fn is injected in tests to produce deterministic filenames;
             production code uses _default_now_tag (current local time).
             _anatomy_detector is injected in tests to mock the anatomy detector
             without touching Ollama; production code uses the Ollama backend.
        What: Stores config (defaults to AppConfig() if None), creates an
              empty _model_cache keyed by (model_name, quantize, frozenset(lora_paths)),
              stores the timestamp factory (defaults to _default_now_tag), and
              builds an AnatomyGuard using config values and the injected detector.
        Test: Instantiate MFluxImageGenerator(); assert _model_cache == {}.
              Pass config with low_ram=True; assert self._config.low_ram is True.
              Pass _now_tag_fn=lambda: "T0"; assert self._now_tag_fn() == "T0".
        """
        self._config: AppConfig = config if config is not None else AppConfig()
        self._model_cache: dict[tuple[str, int | None, frozenset[str]], Any] = {}
        self._now_tag_fn: Callable[[], str] = (
            _now_tag_fn if _now_tag_fn is not None else _default_now_tag
        )
        # Build the guard with config values. The detector is injected only in
        # tests; production uses OllamaAnatomyDetector (lazy-initialised inside
        # AnatomyGuard._get_detector the first time Layer 2 fires).
        self._anatomy_guard = AnatomyGuard(
            anatomy_retries=self._config.anatomy_retries,
            anatomy_negatives_extra=list(self._config.anatomy_negatives_extra),
            detector=_anatomy_detector,
            detector_timeout=self._config.anatomy_detector_timeout,
        )

    def unload(self) -> None:
        """Drop cached model references and evict the MLX buffer cache.

        Why: In low-RAM mode (or after the final generation in a batch), releasing
             the model weights and cached buffers returns memory to the system
             immediately — critical on machines where xgen shares GPU memory with
             other apps.
        What: Clears _model_cache (dropping all model references so the GC can
              collect the weight tensors), then calls mlx.core.clear_cache() via
              the shim to evict freed MLX buffers.
        Test: Populate _model_cache with a fake entry; call unload(); assert
              _model_cache == {} and shim.clear_cache was called once.
        """
        self._model_cache.clear()
        _mlx_shim.clear_cache()

    def _generate_one(
        self,
        req: GenerationRequest,
        spec: ModelSpec,
        seed: int,
        model: Any,
        augmented_negative: str | None,
    ) -> tuple[Any, Path, str]:
        """Generate a single image, save it, and return (pil_img, out_path, effective_prompt).

        Why: Extracted so that anatomy-guard retries can call this helper
             with a new seed without re-resolving the spec or reloading the
             model (the cached model is passed in directly). Returning the
             effective_prompt used here is the single authoritative source for
             what was actually sent to generate_image — generate() MUST use this
             returned value for the sidecar and ImageResult.prompt rather than
             calling build_effective_prompt a second time (which would create a
             divergence risk when raw_prompt=True or future edits touch this path).
        What: Builds generate_image kwargs from spec/req/seed, sets gen_kwargs["prompt"]
              from build_prompts() (which covers both the raw and the normal
              branch and applies per-model formatting), calls model.generate_image(),
              extracts the PIL image, saves it to req.output_dir, and returns
              (pil_img, out_path, effective_prompt). The augmented_negative overrides
              req.negative_prompt when the caller has pre-augmented it (Layer 1).
              When raw_prompt=True: effective_prompt = req.prompt (verbatim, no merge
              or model-format applied). When raw_prompt=False: effective_prompt is the
              merged plain text (controls appended); format_prompt is applied to
              gen_kwargs["prompt"] but effective_prompt remains plain text for sidecar.
        Test: This is an internal helper exercised via generate() tests and by
              TestGenerateOneIdeogramControls in test_controls_pipeline.py.
        """
        gen_kwargs = _build_generate_kwargs(spec, req, seed)

        # Apply anatomy negative augmentation for Layer 1 (guidance models).
        # _build_generate_kwargs already inserted req.negative_prompt; override
        # with the augmented value when the guard is active.
        if augmented_negative is not None and spec.supports_negative_prompt:
            gen_kwargs["negative_prompt"] = augmented_negative

        # Both branches (raw and normal) live in build_prompts, so this is the
        # only place gen_kwargs["prompt"] is set and generate() can derive the
        # same dispatch prompt for its pre-flight token check (#114).
        effective_prompt, gen_kwargs["prompt"] = build_prompts(req, spec)

        raw_result = model.generate_image(**gen_kwargs)
        pil_img = _get_pil_image(raw_result, spec)

        out_dir = req.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = _build_output_stem(req.prompt, req.model, seed, self._now_tag_fn)
        out_path: Path = out_dir / f"{stem}.png"
        pil_img.save(out_path)
        return pil_img, out_path, effective_prompt

    def generate(
        self,
        req: GenerationRequest,
        progress_cb: StepProgressCallback | None = None,
    ) -> ImageResult:
        """Generate one image from req, apply the anatomy guard, and return the result.

        Why: Defers model loading until generate() is called so the CLI starts
             instantly and --help never triggers a multi-GB model load.  The
             instance-level cache means the model is loaded only once per unique
             set of model parameters across multiple generate() calls.
             When config.anatomy_guard is True, the anatomy guard is applied:
               Layer 1 — anatomy negative prompts are appended for guidance-capable
               models before the first generation call.
               Layer 2 — the saved PNG is inspected by the detector; if a defect
               is found the model is called again (from cache) up to
               config.anatomy_retries times with deterministic seed offsets.
             progress_cb, when provided, is called once per diffusion step (see
             _register_progress_callback) with (fraction, step, total_steps) —
             used by the RAW-develop pipeline to report real generation
             progress on a running job instead of a fake time estimate. None
             (the default) is a complete no-op — nothing else about generate()
             changes.
        What: Resolves the ModelSpec from MODEL_REGISTRY; raises ValueError for
              unknown model names.  Imports the mflux class lazily via importlib
              (interceptable by sys.modules patches in tests).  Builds model
              constructor kwargs, generate_image kwargs, saves output, and returns
              ImageResult.  req is never mutated; seed is computed into a local var.
              The returned ImageResult.anatomy_guard carries the guard outcome dict
              when the guard ran; None when guard is disabled.
        Test: See module docstring. Integration tests require mflux installed.
              Progress-callback behaviour is covered in
              tests/test_generators.py::TestProgressCallback.
        """
        # Apply MLX memory limits (idempotent — runs at most once per process).
        _ensure_mlx_configured(self._config)

        spec = MODEL_REGISTRY.get(req.model)
        if spec is None:
            raise ValueError(
                f"Unknown model {req.model!r}. "
                f"Supported models: {', '.join(sorted(MODEL_REGISTRY))}"
            )

        # Advisory 3: warn when --strength is passed for a non-t2i model.
        # image_strength is only consumed by img2img mode (kind="t2i").  Edit
        # models (e.g. qwen-edit, fill, kontext) use a different mechanism and
        # silently discard this parameter — emit a clear warning so the user
        # knows their flag had no effect.
        if req.image_strength is not None and spec.kind != "t2i":
            logger.warning(
                "--strength / image_strength (%.2f) is ignored for model %r "
                "(kind=%r).  This parameter is only applied in t2i img2img mode.",
                req.image_strength,
                req.model,
                spec.kind,
            )

        # Lazy mflux import — keeps CLI startup fast and tests light.
        try:
            from mflux.models.common.config.model_config import (  # noqa: PLC0415
                ModelConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "mflux is required for image generation. "
                "Install it with: uv sync  (needs Apple Silicon / MLX)"
            ) from exc

        # Preserve seed=0 — `req.seed or random...` would treat 0 as falsy.
        seed: int = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)

        # Cache key covers every parameter that affects the loaded weights.
        cache_key: tuple[str, int | None, frozenset[str]] = (
            req.model,
            req.quantize,
            frozenset(req.lora_paths or []),
        )
        if cache_key not in self._model_cache:
            # Import the correct mflux class lazily via the registry path.
            # importlib.import_module checks sys.modules first, so patch.dict
            # in tests can intercept these imports without real mflux installed.
            cls_module = importlib.import_module(spec.class_module)
            model_cls: type[Any] = getattr(cls_module, spec.class_name)
            config_factory = getattr(ModelConfig, spec.config_method)
            model_config = config_factory()

            # Build constructor kwargs; include model_path only when an override
            # is specified — passing model_path=None is functionally identical to
            # omitting it, but we avoid it to keep the call site unambiguous.
            ctor_kwargs: dict[str, Any] = {
                "quantize": req.quantize,
                "model_config": model_config,
                "lora_paths": req.lora_paths or None,
                "lora_scales": req.lora_scales or None,
            }
            if spec.model_path_override is not None:
                ctor_kwargs["model_path"] = spec.model_path_override

            self._model_cache[cache_key] = model_cls(**ctor_kwargs)
        model: Any = self._model_cache[cache_key]

        # Registered once per generate() call (covers the initial generation
        # AND any anatomy-guard retries below, which reuse this same model) —
        # see _register_progress_callback for why it must not be called again
        # per retry.
        _register_progress_callback(model, progress_cb)

        # --- Pre-flight prompt-length check (#114) ---------------------------- #
        # Runs after the model is loaded (its tokenizers are already in memory —
        # no extra download, no network) but BEFORE generate_image, so an
        # over-long prompt is reported ahead of a multi-minute generation rather
        # than discovered afterwards. Measures the DISPATCH prompt, which is what
        # the text encoder actually tokenizes. Retries reuse this one report:
        # the prompt does not change between them, so the user is warned once.
        # #115: build_prompts' dispatch element is a dict for ideogram, and
        # check_prompt_length tokenizes a str — normalize it the way mflux does
        # internally so the count reflects the caption the encoder really sees.
        _dispatch_prompt = dispatch_prompt_text(build_prompts(req, spec)[1])
        prompt_length = check_prompt_length(model, _dispatch_prompt, req.model)

        # --- Layer 1: anatomy negative prompt augmentation -------------------- #
        guard_active = self._config.anatomy_guard
        augmented_negative: str | None = None
        if guard_active:
            augmented_negative = self._anatomy_guard.augment_request_negatives(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                supports_negative_prompt=spec.supports_negative_prompt,
                default_guidance=spec.default_guidance,
            )

        # --- Initial generation ---------------------------------------------- #
        # Capture effective_prompt from _generate_one — it is the single source of
        # truth for what was actually sent to generate_image. Used for both the
        # sidecar and ImageResult.prompt below (no second build_effective_prompt call).
        _pil_img, out_path, effective_prompt = self._generate_one(
            req, spec, seed, model, augmented_negative
        )

        # --- Layer 2: detection + retry -------------------------------------- #
        # Advisory 2: track the seed actually used for the final image so that
        # the filename stem and the JSON sidecar always agree.  On anatomy-retry
        # runs the closure updates final_seed with the retry seed each time
        # _retry_generate is called; if no retries occur it stays equal to seed.
        final_seed: int = seed
        guard_outcome_dict: dict[str, object] | None = None
        if guard_active:
            detector_model = self._config.anatomy_detector_model

            def _retry_generate(new_seed: int) -> Path:
                """Generate with new_seed, reusing the cached model.

                Why: Anatomy guard retries need a fresh image with a different
                     seed; reusing the cached model avoids reloading weights.
                What: Calls _generate_one FIRST; only updates final_seed after
                      generation succeeds so that an exception mid-retry (disk
                      full, OOM, PIL error) cannot poison final_seed with a seed
                      that was never committed to disk.
                Test: Exercised via TestImageGeneratorAnatomyGuardIntegration
                      and TestAnatomyRetrySeedConsistency (failure-path test).
                """
                nonlocal final_seed
                # Discard the retry's effective_prompt (_): controls/raw_prompt don't
                # change between retries, so effective_prompt from the initial call
                # (captured in the outer scope) already reflects what was used.
                _p, path, _ = self._generate_one(req, spec, new_seed, model, augmented_negative)
                # Update only after generation succeeds — if _generate_one raises
                # the original final_seed is preserved and the sidecar will
                # record the seed that actually produced the accepted file.
                final_seed = new_seed
                return path

            guard_result = self._anatomy_guard.apply_guard(
                initial_image_path=out_path,
                base_seed=seed,
                detector_model=detector_model,
                generate_fn=_retry_generate,
            )
            out_path = guard_result.final_path
            guard_outcome_dict = guard_result.outcome.to_dict()
        else:
            guard_outcome_dict = None

        # --- Metadata sidecar ------------------------------------------------ #
        # effective_prompt was returned by _generate_one above — it is the single
        # authoritative value for what was SUBMITTED to generate_image.
        # When controls are set, effective_prompt includes the assembled control
        # fragment. When raw_prompt=True, effective_prompt == req.prompt verbatim.
        # No second build_effective_prompt call here — that would risk divergence
        # on any future edit that changes one site but not the other.
        # Submitted is not the same as ENCODED: the text encoder truncates at its
        # own token limit, so prompt_length (above) carries what survived (#114).
        if req.metadata:
            meta: dict[str, object] = {
                # The EFFECTIVE prompt — controls merged, model formatting not
                # applied. This is what the user asked for; it is NOT a claim
                # that every token of it reached the text encoder. The
                # prompt_truncated / prompt_tokens / prompt_encoded keys below
                # record what was actually encoded (#114).
                "prompt": effective_prompt,
                **prompt_length_fields(prompt_length),
                # Advisory 2: use final_seed (= seed of the accepted image) so
                # the sidecar matches the seed embedded in the output filename.
                "seed": final_seed,
                "model": req.model,
                "steps": req.steps,
                "guidance": req.guidance,
                "width": req.width,
                "height": req.height,
                "quantize": req.quantize,
                "loras": list(zip(req.lora_paths, req.lora_scales)) if req.lora_paths else [],
                "anatomy_guard": guard_outcome_dict,
                # Controls provenance: serialised GenerationControls dict so QA
                # can see exactly which controls were active for this generation.
                # Null when no controls were provided.
                "controls": req.controls.model_dump() if req.controls is not None else None,
                # Img2img provenance: null when not in img2img mode.
                "img2img": {
                    "source_image": req.image_path,
                    "strength": req.image_strength,
                }
                if req.image_strength is not None
                else None,
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

        result = ImageResult(
            path=out_path,
            prompt=effective_prompt,
            seed=final_seed,
            model=req.model,
            steps=req.steps,
            guidance=req.guidance,
            width=req.width,
            height=req.height,
            anatomy_guard=guard_outcome_dict,
        )

        # In low-RAM mode evict the model and cache after every generation so
        # the next call starts with a clean memory slate. Normal mode retains
        # the cache for speed (avoids re-loading multi-GB weights).
        if self._config.low_ram:
            self.unload()

        return result
