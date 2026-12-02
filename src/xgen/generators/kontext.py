"""FLUX Kontext instruction-edit image generator.

Why: Implements instruction-based image editing as a first-class mode alongside
     text-to-image, img2img, Redux, ControlNet, and Fill.  Flux1Kontext accepts
     a source image and an instruction prompt; the model edits the source image
     according to the instruction (e.g. "make the sky purple") without requiring
     a mask.  This separates Kontext concerns from MFluxImageGenerator (which
     handles standard img2img via image_strength) and mirrors the other generator
     patterns for codebase consistency.
What: KontextImageGenerator.generate() accepts a GenerationRequest with
      image_path set (required at CLI even though optional in the mflux API),
      lazily imports Flux1Kontext (mflux 0.18.0), caches the loaded model per
      (model_name, quantize, lora_paths) triple, calls generate_image with the
      confirmed Kontext kwargs, saves the PNG, writes a JSON sidecar that records
      Kontext provenance (image_path, image_strength), and returns an ImageResult.
      No negative_prompt is passed — Flux1Kontext.generate_image does not accept
      that parameter.
Test: Mock Flux1Kontext and ModelConfig via patch.dict("sys.modules"); call
      generate() with image_path="src.png"; assert the mock was called with
      image_path="src.png"; assert ImageResult.path exists; assert sidecar
      contains "kontext" provenance.  Assert ValueError when image_path is None.
"""

from __future__ import annotations

import importlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from xgen._mlx_shim import shim as _mlx_shim
from xgen.config import AppConfig, _ensure_mlx_configured
from xgen.generators.base import BaseGenerator
from xgen.generators.image import (
    StepProgressCallback,
    _build_output_stem,
    _default_now_tag,
    _get_pil_image,
    _register_progress_callback,
)
from xgen.model_registry import MODEL_REGISTRY
from xgen.models import GenerationRequest, ImageResult
from xgen.prompt_limits import check_prompt_length, prompt_length_fields

# ModelConfig import path — lazy-imported inside generate() for fast CLI startup
# and test interception via sys.modules.  The model class itself is loaded via
# spec.class_module / spec.class_name from MODEL_REGISTRY (registry-driven, not
# hardcoded) so that adding a new Kontext variant only requires a registry entry.
_MODEL_CONFIG_MODULE: str = "mflux.models.common.config.model_config"


class KontextImageGenerator(BaseGenerator[ImageResult]):
    """Instruction-edit image generator backed by Flux1Kontext (mflux 0.18.0).

    Why: Separating Kontext into its own generator class keeps MFluxImageGenerator
         free of Kontext-specific branching and mirrors the Redux/ControlNet/Fill
         separation for consistency.  The model cache, now-tag, and sidecar
         patterns are identical to the other generators so the codebase stays
         uniform.
    What: On generate(), lazily imports Flux1Kontext from mflux, caches the model
          per (model_name, quantize, lora_paths) key, calls generate_image with
          the confirmed Kontext kwargs (seed, prompt, num_inference_steps, height,
          width, guidance, image_path, image_strength, scheduler="linear"),
          saves the PNG, and optionally writes a JSON sidecar that records Kontext
          provenance.  req is never mutated.
    Test: See module docstring.  Integration tests require mflux + Kontext weights.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        _now_tag_fn: Callable[[], str] | None = None,
    ) -> None:
        """Initialise with optional config override and timestamp factory.

        Why: config enables memory limits and low-RAM mode without globals.
             _now_tag_fn is injected in tests to produce deterministic filenames;
             production code uses _default_now_tag (current local time).
        What: Stores config (defaults to AppConfig() if None), creates an empty
              _model_cache keyed by (model_name, quantize, frozenset(lora_paths)),
              and stores the timestamp factory.
        Test: Instantiate KontextImageGenerator(); assert _model_cache == {}.
              Pass _now_tag_fn=lambda: "T0"; assert self._now_tag_fn() == "T0".
        """
        self._config: AppConfig = config if config is not None else AppConfig()
        self._model_cache: dict[tuple[str, int | None, frozenset[str], tuple[float, ...]], Any] = {}
        self._now_tag_fn: Callable[[], str] = (
            _now_tag_fn if _now_tag_fn is not None else _default_now_tag
        )

    def unload(self) -> None:
        """Drop cached model references and evict the MLX buffer cache.

        Why: In low-RAM mode, releasing Flux1Kontext weights (~34 GB) returns memory
             to the system — critical when other apps share unified GPU memory on
             Apple Silicon.
        What: Clears _model_cache (allowing GC to collect weight tensors) and
              calls mlx.core.clear_cache() via the shim to evict freed buffers.
        Test: Populate _model_cache with a fake entry; call unload();
              assert _model_cache == {} and shim.clear_cache was called.
        """
        self._model_cache.clear()
        _mlx_shim.clear_cache()

    def generate(
        self,
        req: GenerationRequest,
        progress_cb: StepProgressCallback | None = None,
    ) -> ImageResult:
        """Generate one Kontext-edited image and return the result.

        Why: Defers model loading until generate() so --help stays instant.
             Instance-level cache avoids reloading multi-GB weights across multiple
             calls with the same (model_name, quantize, lora_paths) parameters.
             No negative_prompt is passed — Flux1Kontext.generate_image does not
             accept that parameter.  image_path is required at the CLI even though
             the mflux API marks it optional (passing None produces an identity
             generation rather than an instruction edit). progress_cb, when
             provided, is called once per diffusion step (see
             xgen.generators.image._register_progress_callback) with
             (fraction, step, total_steps) — used by the RAW-develop
             pipeline's generative-removal step to report real progress on a
             running job. None (the default) is a no-op.
        What: Validates that req.image_path is non-None/empty; applies MLX memory
              limits; lazily imports Flux1Kontext and ModelConfig; builds
              ctor_kwargs; loads/caches the model; registers progress_cb (once
              per generate() call, when provided); calls generate_image() with the
              confirmed kwargs including image_path and scheduler="linear"; saves
              the PNG; writes a JSON sidecar with a "kontext" provenance sub-dict;
              returns ImageResult. req is never mutated.
        Test: Mock Flux1Kontext and ModelConfig; call generate() with
              image_path="src.png"; assert mock received image_path="src.png".
              Call with image_path=None; assert ValueError.
        """
        if not req.image_path:
            raise ValueError(
                "KontextImageGenerator requires a source image in req.image_path. "
                "Pass --image <path> from the CLI."
            )

        # Apply MLX memory limits (idempotent — runs at most once per process).
        _ensure_mlx_configured(self._config)

        # Resolve spec BEFORE the lazy import so we can drive the import from
        # spec.class_module / spec.class_name (registry-driven, not hardcoded).
        spec = MODEL_REGISTRY.get(req.model)
        if spec is None:
            raise ValueError(f"Unknown model {req.model!r}. Supported kontext models: dev-kontext")

        # Lazy import — keeps CLI startup fast; interceptable via sys.modules patches
        # in tests (no mflux installation required).  Class loaded via registry path.
        try:
            kontext_module = importlib.import_module(spec.class_module)
            flux1_kontext_cls: type[Any] = getattr(kontext_module, spec.class_name)
            config_module = importlib.import_module(_MODEL_CONFIG_MODULE)
            model_config_cls: Any = getattr(config_module, "ModelConfig")
        except ImportError as exc:
            raise ImportError(
                "mflux is required for Kontext generation. "
                "Install it with: uv sync  (needs Apple Silicon / MLX)"
            ) from exc

        # Preserve seed=0 — `req.seed or random...` would treat 0 as falsy.
        seed: int = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)

        # Cache key covers every parameter that affects loaded weights, including
        # lora_scales so different scales with same paths never return a stale model.
        cache_key: tuple[str, int | None, frozenset[str], tuple[float, ...]] = (
            req.model,
            req.quantize,
            frozenset(req.lora_paths or []),
            tuple(req.lora_scales or []),
        )
        if cache_key not in self._model_cache:
            # Resolve the ModelConfig factory via the registry config_method name.
            config_factory = getattr(model_config_cls, spec.config_method)
            model_config = config_factory()

            ctor_kwargs: dict[str, Any] = {
                "quantize": req.quantize,
                "model_config": model_config,
                "lora_paths": req.lora_paths or None,
                "lora_scales": req.lora_scales or None,
            }
            self._model_cache[cache_key] = flux1_kontext_cls(**ctor_kwargs)
        model: Any = self._model_cache[cache_key]

        _register_progress_callback(model, progress_cb)

        # Pre-flight prompt-length check (#114): the text encoder truncates
        # at its own token limit, so warn on stderr before generating and
        # record what was actually encoded in the sidecar below.
        prompt_length = check_prompt_length(model, req.prompt, req.model)

        # Build generate_image kwargs.  Flux1Kontext.generate_image confirmed sig:
        # (seed, prompt, num_inference_steps, height, width, guidance, image_path,
        #  image_strength, scheduler) — NO negative_prompt, NO mask.
        # image_strength is optional — only added when set to avoid overriding the
        # mflux default and prevent a TypeError on models typed as float (not float|None).
        gen_kwargs: dict[str, Any] = {
            "seed": seed,
            "prompt": req.prompt,
            "num_inference_steps": req.steps,
            "height": req.height,
            "width": req.width,
            "guidance": req.guidance,
            "image_path": req.image_path,
            "scheduler": "linear",
        }
        if req.image_strength is not None:
            gen_kwargs["image_strength"] = req.image_strength

        raw_result = model.generate_image(**gen_kwargs)
        # _get_pil_image normalises GeneratedImage wrapper vs direct PIL return
        # (spec.returns_pil_directly) so future Kontext variants are handled correctly.
        pil_img = _get_pil_image(raw_result, spec)

        out_dir = req.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = _build_output_stem(req.prompt, req.model, seed, self._now_tag_fn)
        out_path: Path = out_dir / f"{stem}.png"
        pil_img.save(out_path)

        # JSON sidecar with Kontext provenance.
        if req.metadata:
            meta: dict[str, object] = {
                "prompt": req.prompt,
                **prompt_length_fields(prompt_length),
                "seed": seed,
                "model": req.model,
                "steps": req.steps,
                "guidance": req.guidance,
                "width": req.width,
                "height": req.height,
                "quantize": req.quantize,
                "loras": list(zip(req.lora_paths, req.lora_scales)) if req.lora_paths else [],
                # Kontext provenance — always present when Kontext is active.
                "kontext": {
                    "image_path": req.image_path,
                    "image_strength": req.image_strength,
                },
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

        result = ImageResult(
            path=out_path,
            prompt=req.prompt,
            seed=seed,
            model=req.model,
            steps=req.steps,
            guidance=req.guidance,
            width=req.width,
            height=req.height,
        )

        # In low-RAM mode evict the model and cache after every generation so the
        # next call starts with a clean memory slate.
        if self._config.low_ram:
            self.unload()

        return result
