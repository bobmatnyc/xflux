"""MlxProvider — the on-device MLX/mflux adapter (the default provider).

Why: Wraps the EXISTING local generation path (generate_image() ->
     build_image_request() -> dispatch._dispatch_image()) behind the
     ImageProvider interface WITHOUT changing that path. Extracting the exact
     GenerateRequest -> generate_image() translation that used to live inline in
     the generate seam into this adapter is the whole change: the seam now
     resolves a provider and calls generate(); this provider reproduces the old
     behaviour byte-for-byte, plus the new img2img source forwarding.
What: generate() translates the API GenerateRequest into generate_image()
     kwargs — prompt/model/seed/steps/width/height/guidance/controls and,
     when a source image was uploaded (req.image_path set by the multipart
     route), image/strength for img2img. generator_cache is forwarded so a warm
     generator instance is reused when the server wires one in. GenerationMode
     stays entirely internal to generate_image()/build_image_request(); this
     adapter never touches it. mflux is imported lazily inside generate_image(),
     so importing this module is safe without mflux installed.
Test: With generate_image monkeypatched, MlxProvider.generate forwards
     prompt/model/seed/steps/width/height/guidance/controls unchanged; when
     req.image_path is set it also forwards image=... and strength=...; when
     unset it forwards neither. supports_img2img is True.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from xgen.config import AppConfig
from xgen.generate_request import GenerateRequest
from xgen.models import ImageResult
from xgen.providers.base import ImageProvider

if TYPE_CHECKING:
    from xgen.generators.image import StepProgressCallback


class MlxProvider(ImageProvider):
    """Local MLX/mflux provider — forwards into the existing dispatch chain."""

    name = "local"
    supports_img2img = True

    def generate(
        self,
        req: GenerateRequest,
        config: AppConfig,
        generator_cache: Any = None,
        progress_cb: StepProgressCallback | None = None,
    ) -> ImageResult:
        """Run local generation via generate_image() and return its ImageResult.

        Why: Preserves the pre-adapter seam behaviour exactly — the same
             generate_image() call with the same kwargs — while adding the
             img2img source forwarding this milestone introduces.
        What: Passes the request's t2i knobs to generate_image(), including the
             per-request image-system-prompt overrides (system_prompt /
             system_negative_prompt; None inherits the persisted Settings
             default). When req.image_path is set (an uploaded img2img source),
             also passes image= and strength= so build_image_request routes to
             img2img. generator_cache is forwarded only when non-None (keeps the
             call shape identical to before for the no-warm-manager path).
             progress_cb, when provided, is forwarded to generate_image() so the
             in-process mflux denoising loop reports real per-step progress on a
             running generate job (see xgen.api.jobs); None (the CLI/offline
             path) is a complete no-op.
        Test: See module docstring.
        """
        from xgen._api import generate_image  # noqa: PLC0415 — lazy; keeps mflux out of import path

        kwargs: dict[str, Any] = {
            "model": req.model,
            "seed": req.seed,
            "steps": req.steps,
            "width": req.width,
            "height": req.height,
            "guidance": req.guidance,
            "controls": req.controls,
            "system_prompt": req.system_prompt,
            "system_negative_prompt": req.system_negative_prompt,
            "config": config,
        }
        if req.image_path is not None:
            kwargs["image"] = req.image_path
            kwargs["strength"] = req.image_strength
        if generator_cache is not None:
            kwargs["generator_cache"] = generator_cache
        if progress_cb is not None:
            kwargs["progress_cb"] = progress_cb
        return generate_image(req.prompt, **kwargs)
