"""FLUX Redux style-reference image generator.

Why: Implements SigLIP-based style conditioning (FLUX Redux) as a first-class
     mode alongside text-to-image and img2img.  Redux loads a dedicated
     Flux1Redux model (dev base + SigLIP encoder + ReduxEncoder) and injects
     reference-image embeddings as joint conditioning alongside the text prompt,
     allowing fine-grained style transfer without fine-tuning.
What: ReduxImageGenerator.generate() accepts a GenerationRequest with
      style_ref_images set, lazily imports Flux1Redux (mflux 0.18.0),
      caches the loaded model per (quantize, lora_paths) tuple, calls
      generate_image with the confirmed Redux kwargs, saves the PNG, writes
      a JSON sidecar that records Redux provenance (reference paths + strength),
      and returns an ImageResult.
Test: Mock Flux1Redux and ModelConfig; call generate() with style_ref_images
      set; assert the mock was called with redux_image_paths matching the
      input paths and redux_image_strengths matching the converted strength;
      assert ImageResult.path exists; assert sidecar contains "redux" provenance.
      Assert ValueError when style_ref_images is empty or None.
"""

from __future__ import annotations

import importlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from xgen.config import AppConfig, _ensure_mlx_configured
from xgen.generators.base import BaseGenerator
from xgen.generators.image import _build_output_stem, _default_now_tag
from xgen.models import GenerationRequest, ImageResult
from xgen.prompt_limits import check_prompt_length, prompt_length_fields

# Confirmed mflux import paths for lazy import.
_REDUX_MODULE: str = "mflux.models.flux.variants.redux.flux_redux"
_REDUX_CLASS: str = "Flux1Redux"
_MODEL_CONFIG_MODULE: str = "mflux.models.common.config.model_config"


class ReduxImageGenerator(BaseGenerator[ImageResult]):
    """Style-reference image generator backed by FLUX Redux (Flux1Redux).

    Why: Separating Redux into its own generator class keeps MFluxImageGenerator
         free of Redux-specific branching while mirroring its model-cache and
         sidecar patterns for consistency.
    What: On generate(), lazily imports Flux1Redux from mflux, caches the model
          per (quantize, lora_paths) key, calls generate_image with the confirmed
          Redux kwargs (redux_image_paths, redux_image_strengths, seed, prompt,
          steps, width, height, guidance), saves the PNG, and optionally writes
          a JSON sidecar that records the Redux reference-image provenance.
    Test: See module docstring. Integration tests require mflux + model weights.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        _now_tag_fn: Callable[[], str] | None = None,
    ) -> None:
        """Initialise with optional config override and timestamp factory.

        Why: config enables memory limits and low-RAM mode without globals.
             _now_tag_fn is injected in tests to produce deterministic filenames.
        What: Stores config (defaults to AppConfig() if None), creates an
              empty _model_cache keyed by (quantize, frozenset(lora_paths)),
              and stores the timestamp factory.
        Test: Instantiate ReduxImageGenerator(); assert _model_cache == {}.
              Pass _now_tag_fn=lambda: "T0"; assert self._now_tag_fn() == "T0".
        """
        self._config: AppConfig = config if config is not None else AppConfig()
        self._model_cache: dict[tuple[int | None, frozenset[str]], Any] = {}
        self._now_tag_fn: Callable[[], str] = (
            _now_tag_fn if _now_tag_fn is not None else _default_now_tag
        )

    def unload(self) -> None:
        """Drop cached model references (low-RAM mode support).

        Why: Releasing Flux1Redux weights returns ~20 GB to the system after
             generation — critical when other apps share unified GPU memory.
        What: Clears _model_cache so the GC can collect the weight tensors.
        Test: Populate _model_cache with a fake entry; call unload();
              assert _model_cache == {}.
        """
        self._model_cache.clear()

    def generate(self, req: GenerationRequest) -> ImageResult:
        """Generate one image with Redux style conditioning and return the result.

        Why: Defers model loading until generate() so --help stays instant.
             Instance-level cache avoids reloading ~20 GB weights across multiple
             calls with the same quantize/lora configuration.
        What: Validates that style_ref_images is non-empty; applies MLX memory
              limits; lazily imports Flux1Redux and ModelConfig.dev_redux();
              caches the model; builds redux kwargs from req; calls
              generate_image(); saves the PNG; writes a JSON sidecar recording
              Redux provenance; returns ImageResult. req is never mutated.
        Test: Mock Flux1Redux and ModelConfig; call generate() with
              style_ref_images=["ref.png"]; assert mock receive redux_image_paths;
              assert sidecar contains redux provenance.
              Call with style_ref_images=None or []; assert ValueError.
        """
        if not req.style_ref_images:
            raise ValueError(
                "ReduxImageGenerator requires at least one reference image in "
                "req.style_ref_images.  Pass --style-ref <path> from the CLI."
            )

        # Apply MLX memory limits (idempotent — runs at most once per process).
        _ensure_mlx_configured(self._config)

        # Lazy import of Flux1Redux — keeps CLI startup fast; interceptable via
        # sys.modules patches in tests (no mflux installation required).
        try:
            redux_module = importlib.import_module(_REDUX_MODULE)
            flux1_redux_cls: type[Any] = getattr(redux_module, _REDUX_CLASS)
            config_module = importlib.import_module(_MODEL_CONFIG_MODULE)
            model_config_cls: Any = getattr(config_module, "ModelConfig")
        except ImportError as exc:
            raise ImportError(
                "mflux is required for Redux generation. "
                "Install it with: uv sync  (needs Apple Silicon / MLX)"
            ) from exc

        seed: int = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)

        # Cache key: Redux always uses dev-redux config, but quantize and LoRA
        # paths affect loaded weights.
        cache_key: tuple[int | None, frozenset[str]] = (
            req.quantize,
            frozenset(req.lora_paths or []),
        )
        if cache_key not in self._model_cache:
            ctor_kwargs: dict[str, Any] = {
                "quantize": req.quantize,
                "model_config": model_config_cls.dev_redux(),
                "lora_paths": req.lora_paths or None,
                "lora_scales": req.lora_scales or None,
            }
            self._model_cache[cache_key] = flux1_redux_cls(**ctor_kwargs)
        model: Any = self._model_cache[cache_key]

        # Pre-flight prompt-length check (#114): the text encoder truncates
        # at its own token limit, so warn on stderr before generating and
        # record what was actually encoded in the sidecar below.
        prompt_length = check_prompt_length(model, req.prompt, req.model)

        # Build redux_image_strengths: apply the uniform strength to every ref.
        # None → mflux defaults each to 1.0 (full style influence).
        strengths: list[float] | None = None
        if req.redux_strength is not None:
            strengths = [req.redux_strength] * len(req.style_ref_images)

        # Generate the image (Flux1Redux.generate_image confirmed signature).
        raw_result = model.generate_image(
            seed=seed,
            prompt=req.prompt,
            redux_image_paths=[Path(p) for p in req.style_ref_images],
            num_inference_steps=req.steps,
            height=req.height,
            width=req.width,
            guidance=req.guidance,
            redux_image_strengths=strengths,
        )
        # Flux1Redux returns GeneratedImage (has .image PIL attribute).
        pil_img = raw_result.image

        out_dir = req.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = _build_output_stem(req.prompt, "dev-redux", seed, self._now_tag_fn)
        out_path: Path = out_dir / f"{stem}.png"
        pil_img.save(out_path)

        # JSON sidecar with Redux provenance.
        if req.metadata:
            meta: dict[str, object] = {
                "prompt": req.prompt,
                **prompt_length_fields(prompt_length),
                "seed": seed,
                "model": "dev-redux",
                "steps": req.steps,
                "guidance": req.guidance,
                "width": req.width,
                "height": req.height,
                "quantize": req.quantize,
                "loras": list(zip(req.lora_paths, req.lora_scales)) if req.lora_paths else [],
                # Redux provenance — always present when Redux is active.
                "redux": {
                    "style_ref_images": list(req.style_ref_images),
                    "redux_strength": req.redux_strength,
                    "redux_image_strengths": strengths,
                },
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

        result = ImageResult(
            path=out_path,
            prompt=req.prompt,
            seed=seed,
            model="dev-redux",
            steps=req.steps,
            guidance=req.guidance,
            width=req.width,
            height=req.height,
        )

        if self._config.low_ram:
            self.unload()

        return result
