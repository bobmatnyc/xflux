"""GET /v1/models — the unified local + cloud model catalogue.

Why: Clients (the Generate UI) need valid model names AND which provider serves
     each one so a provider toggle can filter the list.
What: Defines the providers router. Behaviour is byte-identical to the original
     inline route in create_app.
Test: tests/test_rest_api.py.
"""

from __future__ import annotations

from fastapi import APIRouter

from xgen.api.deps import BoundedBodyRoute
from xgen.api.schemas import ModelInfo
from xgen.model_registry import MODEL_REGISTRY
from xgen.providers.registry import PROVIDERS

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)


@router.get("/v1/models", response_model=list[ModelInfo])  # type: ignore[misc, unused-ignore]
def list_models() -> list[ModelInfo]:
    """List all models available for image generation, across providers.

    Why: Clients (the Generate UI) need to know valid model names AND which
         provider serves each one, so a provider toggle can filter the list.
    What: Returns a unified list: one ModelInfo per MODEL_REGISTRY entry
         (provider="local", supports_img2img=True), then one ModelInfo per
         entry in each cloud provider's own CATALOGUE (#97) — Fireworks
         ("fireworks"), Together ("together"), AtlasCloud ("atlascloud"),
         each with that provider's supports_img2img flag. Cloud model
         catalogues live on the provider classes (ProviderModelSpec via
         ImageProvider.CATALOGUE), NOT in MODEL_REGISTRY (which is the
         local MLX registry only) and NOT duplicated here — this is the
         single source of truth those provider modules also use for their
         runtime step defaults. Sorted local-first, then cloud in
         PROVIDERS registration order (fireworks, together, atlascloud).
    Test: GET /v1/models returns entries with a `provider` field; the list
         contains at least "dev"/"zimage-turbo" (provider="local"),
         "flux-1-schnell-fp8"/"flux-1-dev" (provider="fireworks"),
         "black-forest-labs/FLUX.1-schnell" (provider="together"), and
         "black-forest-labs/flux-schnell" (provider="atlascloud").
    """
    local = [
        ModelInfo(
            name=name,
            kind=spec.kind,
            default_steps=spec.default_steps,
            default_guidance=spec.default_guidance,
            provider="local",
            supports_img2img=True,
        )
        for name, spec in sorted(MODEL_REGISTRY.items())
    ]
    cloud = [
        ModelInfo(
            name=model_spec.name,
            kind=model_spec.kind,
            default_steps=model_spec.default_steps,
            default_guidance=model_spec.default_guidance,
            provider=provider_name,
            supports_img2img=provider_cls.supports_img2img,
            moderated=model_spec.moderated,
            max_images=model_spec.max_images,
        )
        for provider_name, provider_cls in PROVIDERS.items()
        if provider_name != "local"
        for model_spec in provider_cls.CATALOGUE
    ]
    return local + cloud
