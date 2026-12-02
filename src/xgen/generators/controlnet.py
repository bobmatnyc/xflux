"""FLUX ControlNet (Canny edge / upscaler) image generator.

Why: Implements ControlNet conditioning as a first-class mode alongside text-to-image,
     img2img, and Redux.  ControlNet (Flux1Controlnet) accepts a control image whose
     edge structure (Canny) or detail (upscaler) guides the diffusion process, producing
     outputs that structurally match the control image.  Canny preprocessing is internal
     to mflux (cv2.Canny 100/200); no extra dependencies are needed.
What: ControlnetImageGenerator.generate() accepts a GenerationRequest with control_image
      set, lazily imports Flux1Controlnet (mflux 0.18.0), caches the loaded model per
      (model_name, quantize, lora_paths) triple, calls generate_image with the confirmed
      ControlNet kwargs, saves the PNG, writes a JSON sidecar that records ControlNet
      provenance (model, control_image, controlnet_strength, seed, steps, guidance),
      and returns an ImageResult.  No negative_prompt is passed — Flux1Controlnet's
      generate_image does not accept that parameter.
Test: Mock Flux1Controlnet and ModelConfig via patch.dict("sys.modules"); call
      generate() with control_image="edge.png"; assert the mock was called with
      controlnet_image_path="edge.png" and controlnet_strength matching the input;
      assert ImageResult.path exists; assert sidecar contains "controlnet" provenance.
      Assert ValueError when control_image is None.
"""

from __future__ import annotations

import importlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich import print as rprint

from xgen._mlx_shim import shim as _mlx_shim
from xgen.config import AppConfig, _ensure_mlx_configured
from xgen.generators.base import BaseGenerator
from xgen.generators.image import _build_output_stem, _default_now_tag
from xgen.model_registry import MODEL_REGISTRY
from xgen.models import GenerationRequest, ImageResult
from xgen.prompt_limits import check_prompt_length, prompt_length_fields

# Confirmed mflux 0.18.0 import paths for Flux1Controlnet — lazy-imported inside
# generate() so the CLI starts instantly and tests can intercept via sys.modules.
_CONTROLNET_MODULE: str = "mflux.models.flux.variants.controlnet.flux_controlnet"
_CONTROLNET_CLASS: str = "Flux1Controlnet"
_MODEL_CONFIG_MODULE: str = "mflux.models.common.config.model_config"


class ControlnetImageGenerator(BaseGenerator[ImageResult]):
    """ControlNet image generator backed by Flux1Controlnet (mflux 0.18.0).

    Why: Separating ControlNet into its own generator class keeps MFluxImageGenerator
         free of ControlNet-specific branching and mirrors the Redux/img2img separation
         for consistency.  The model cache, now-tag, and sidecar patterns are identical
         to the other generators so the codebase stays uniform.
    What: On generate(), lazily imports Flux1Controlnet from mflux, caches the model
          per (model_name, quantize, lora_paths) key, calls generate_image with the
          confirmed ControlNet kwargs (controlnet_image_path, controlnet_strength,
          seed, prompt, steps, width, height, guidance, scheduler="linear"), saves
          the PNG, and optionally writes a JSON sidecar that records ControlNet
          provenance.  req is never mutated.
    Test: See module docstring.  Integration tests require mflux + Canny weights.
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
        Test: Instantiate ControlnetImageGenerator(); assert _model_cache == {}.
              Pass _now_tag_fn=lambda: "T0"; assert self._now_tag_fn() == "T0".
        """
        self._config: AppConfig = config if config is not None else AppConfig()
        self._model_cache: dict[tuple[str, int | None, frozenset[str]], Any] = {}
        self._now_tag_fn: Callable[[], str] = (
            _now_tag_fn if _now_tag_fn is not None else _default_now_tag
        )

    def unload(self) -> None:
        """Drop cached model references and evict the MLX buffer cache.

        Why: In low-RAM mode, releasing Flux1Controlnet weights (~3.6 GB adapter
             + ~20 GB Flux dev base) returns memory to the system — critical when
             other apps share unified GPU memory on Apple Silicon.
        What: Clears _model_cache (allowing GC to collect weight tensors) and
              calls mlx.core.clear_cache() via the shim to evict freed buffers.
        Test: Populate _model_cache with a fake entry; call unload();
              assert _model_cache == {} and shim.clear_cache was called.
        """
        self._model_cache.clear()
        _mlx_shim.clear_cache()

    def generate(self, req: GenerationRequest) -> ImageResult:
        """Generate one ControlNet-conditioned image and return the result.

        Why: Defers model loading until generate() so --help stays instant.
             Instance-level cache avoids reloading multi-GB weights across multiple
             calls with the same (model_name, quantize, lora_paths) parameters.
             No negative_prompt is passed — Flux1Controlnet.generate_image does not
             accept that parameter (same limitation as Ideogram4 and Flux2Klein).
        What: Validates that req.control_image is non-empty; applies MLX memory
              limits; lazily imports Flux1Controlnet and ModelConfig; builds ctor_kwargs
              (no controlnet_path — let mflux download/cache the adapter); loads/caches
              the model; calls generate_image() with the confirmed kwargs including
              scheduler="linear"; saves the PNG; writes a JSON sidecar with a
              "controlnet" provenance sub-dict; returns ImageResult. req is never mutated.
              When spec.nullable_guidance is True (schnell-controlnet-canny), guidance
              is omitted from the generate_image call because the model is guidance-free.
        Test: Mock Flux1Controlnet and ModelConfig; call generate() with
              control_image="edge.png"; assert controlnet_image_path="edge.png" in call
              kwargs; assert sidecar contains controlnet provenance.
              Call with control_image=None; assert ValueError.
        """
        if not req.control_image:
            raise ValueError(
                "ControlnetImageGenerator requires a control image in req.control_image. "
                "Pass --control-image <path> from the CLI."
            )

        # Apply MLX memory limits (idempotent — runs at most once per process).
        _ensure_mlx_configured(self._config)

        # Lazy import of Flux1Controlnet — keeps CLI startup fast; interceptable
        # via sys.modules patches in tests (no mflux installation required).
        try:
            controlnet_module = importlib.import_module(_CONTROLNET_MODULE)
            flux1_controlnet_cls: type[Any] = getattr(controlnet_module, _CONTROLNET_CLASS)
            config_module = importlib.import_module(_MODEL_CONFIG_MODULE)
            model_config_cls: Any = getattr(config_module, "ModelConfig")
        except ImportError as exc:
            raise ImportError(
                "mflux is required for ControlNet generation. "
                "Install it with: uv sync  (needs Apple Silicon / MLX)"
            ) from exc

        # Preserve seed=0 — `req.seed or random...` would treat 0 as falsy.
        seed: int = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)

        # Look up the spec to resolve config_method and nullable_guidance.
        spec = MODEL_REGISTRY.get(req.model)
        if spec is None:
            raise ValueError(
                f"Unknown model {req.model!r}. "
                f"Supported controlnet models: dev-controlnet-canny, "
                "schnell-controlnet-canny, dev-controlnet-upscaler"
            )

        # Cache key covers every parameter that affects loaded weights.
        cache_key: tuple[str, int | None, frozenset[str]] = (
            req.model,
            req.quantize,
            frozenset(req.lora_paths or []),
        )
        if cache_key not in self._model_cache:
            # Resolve the ModelConfig factory via the registry config_method name.
            config_factory = getattr(model_config_cls, spec.config_method)
            model_config = config_factory()

            # Build constructor kwargs.  No controlnet_path — let mflux
            # resolve and cache the adapter weights from HuggingFace.
            ctor_kwargs: dict[str, Any] = {
                "quantize": req.quantize,
                "model_config": model_config,
                "lora_paths": req.lora_paths or None,
                "lora_scales": req.lora_scales or None,
            }
            self._model_cache[cache_key] = flux1_controlnet_cls(**ctor_kwargs)
        model: Any = self._model_cache[cache_key]

        # Pre-flight prompt-length check (#114): the text encoder truncates
        # at its own token limit, so warn on stderr before generating and
        # record what was actually encoded in the sidecar below.
        prompt_length = check_prompt_length(model, req.prompt, req.model)

        # Resolve guidance: guidance-free models (schnell-controlnet-canny) are
        # nullable_guidance=True with default_guidance=None; for those we omit
        # guidance from the call by passing the spec default (None stored as float
        # fallback, but the model ignores it when nullable_guidance is True).
        effective_guidance: float | None = (
            None if (spec.nullable_guidance and spec.default_guidance is None) else req.guidance
        )

        # Warn if the user explicitly passed --guidance to a guidance-free model.
        # The value is silently dropped; without this warning the user has no idea
        # their flag had no effect.
        if spec.nullable_guidance and spec.default_guidance is None and req.guidance is not None:
            rprint(
                f"[yellow]Warning: --guidance is ignored for guidance-free model "
                f"{req.model!r}. The value will not be passed to generate_image.[/yellow]"
            )

        # Build generate_image kwargs.  Flux1Controlnet.generate_image confirmed sig:
        # (seed, prompt, controlnet_image_path, num_inference_steps, height, width,
        #  guidance, controlnet_strength, scheduler) — NO negative_prompt.
        strength: float = req.controlnet_strength if req.controlnet_strength is not None else 1.0

        gen_kwargs: dict[str, Any] = {
            "seed": seed,
            "prompt": req.prompt,
            "controlnet_image_path": req.control_image,
            "num_inference_steps": req.steps,
            "height": req.height,
            "width": req.width,
            "controlnet_strength": strength,
            "scheduler": "linear",
        }
        # Only pass guidance when the model accepts a float (not guidance-free).
        if effective_guidance is not None:
            gen_kwargs["guidance"] = effective_guidance

        raw_result = model.generate_image(**gen_kwargs)
        # Flux1Controlnet.generate_image returns GeneratedImage (has .image PIL attr).
        pil_img = raw_result.image

        out_dir = req.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = _build_output_stem(req.prompt, req.model, seed, self._now_tag_fn)
        out_path: Path = out_dir / f"{stem}.png"
        pil_img.save(out_path)

        # JSON sidecar with ControlNet provenance.
        if req.metadata:
            meta: dict[str, object] = {
                "prompt": req.prompt,
                **prompt_length_fields(prompt_length),
                "seed": seed,
                "model": req.model,
                "steps": req.steps,
                "guidance": effective_guidance,
                "width": req.width,
                "height": req.height,
                "quantize": req.quantize,
                "loras": list(zip(req.lora_paths, req.lora_scales)) if req.lora_paths else [],
                # ControlNet provenance — always present when ControlNet is active.
                "controlnet": {
                    "control_image": req.control_image,
                    "controlnet_strength": strength,
                    "model": req.model,
                    "seed": seed,
                    "steps": req.steps,
                    "guidance": effective_guidance,
                },
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

        result = ImageResult(
            path=out_path,
            prompt=req.prompt,
            seed=seed,
            model=req.model,
            steps=req.steps,
            guidance=effective_guidance if effective_guidance is not None else req.guidance,
            width=req.width,
            height=req.height,
        )

        # In low-RAM mode evict the model and cache after every generation so the
        # next call starts with a clean memory slate.
        if self._config.low_ram:
            self.unload()

        return result
