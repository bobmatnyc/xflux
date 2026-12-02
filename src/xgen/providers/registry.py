"""Provider registry — maps a provider name to its ImageProvider class.

Why: The generate seam resolves which backend runs from a single dict. Adding a
     provider is exactly one class plus one entry here — nothing else in the job
     queue, routes, or dispatch chain changes.
What: PROVIDERS maps the provider key
     ("local"/"fireworks"/"together"/"atlascloud") to the concrete
     ImageProvider subclass. resolve_provider(name) instantiates and returns the
     matching provider, raising a clear ValueError listing the known names for an
     unknown key. Providers are cheap to construct (no model load at
     construction), so a fresh instance per call is fine.
Test: resolve_provider("local") is an MlxProvider; resolve_provider("fireworks")
     is a FireworksProvider; resolve_provider("together") is a TogetherProvider;
     resolve_provider("atlascloud") is an AtlasCloudProvider;
     resolve_provider("bogus") raises ValueError listing the valid names.
     PROVIDERS keys == {"local", "fireworks", "together", "atlascloud"}.
"""

from __future__ import annotations

from xgen.providers.atlascloud import AtlasCloudProvider
from xgen.providers.base import ImageProvider
from xgen.providers.fireworks import FireworksProvider
from xgen.providers.mlx import MlxProvider
from xgen.providers.together import TogetherProvider

#: The complete provider catalogue. One entry per backend.
PROVIDERS: dict[str, type[ImageProvider]] = {
    "local": MlxProvider,
    "fireworks": FireworksProvider,
    "together": TogetherProvider,
    "atlascloud": AtlasCloudProvider,
}


def provider_supports_edit_model(provider_name: str, model: str) -> bool:
    """Return True if `model` is an image-EDIT model served by `provider_name`.

    Why: The POST /v1/generate route must decide, BEFORE queueing a job, whether
         a non-local provider may accept an uploaded source image. Cloud edit
         models (kind="edit" in the provider's CATALOGUE) may; cloud t2i models
         may not. Reading the provider's own CATALOGUE keeps the route
         provider-agnostic — it never hard-codes which cloud models are edit.
    What: Looks the provider class up in PROVIDERS and returns True iff its
         CATALOGUE has a ProviderModelSpec named `model` with kind == "edit".
         Returns False for an unknown provider, an unknown model, or a t2i
         model. The local provider (empty CATALOGUE) always returns False — its
         img2img path is handled separately (any local model accepts a source).
    Test: See tests/test_generate_api.py — a cloud edit model returns True; a
         cloud t2i model and an unknown model return False.
    """
    provider_cls = PROVIDERS.get(provider_name)
    if provider_cls is None:
        return False
    return any(spec.name == model and spec.kind == "edit" for spec in provider_cls.CATALOGUE)


def provider_model_max_images(provider_name: str, model: str) -> int:
    """Return the maximum source images `model` accepts on `provider_name` (#108).

    Why: The POST /v1/generate route must reject an over-limit multi-image
         submission BEFORE queueing a job (a 422, not a worker crash). Reading
         the provider's own CATALOGUE keeps the route provider-agnostic — it
         never hard-codes per-model caps.
    What: For a cloud provider, looks the model up in its CATALOGUE and returns
         that spec's max_images (1 for t2i / single-image edit; 3 or 6 for the
         AtlasCloud multi-image edit models). For the LOCAL provider (empty
         CATALOGUE), returns 1 — local img2img takes a single source image. An
         unknown provider or model returns 1 (the safe default).
    Test: See tests/test_generate_api.py — an AtlasCloud multi-image edit model
         returns its cap; a single-image edit model and a t2i model return 1;
         local returns 1.
    """
    if provider_name == "local":
        return 1
    provider_cls = PROVIDERS.get(provider_name)
    if provider_cls is None:
        return 1
    for spec in provider_cls.CATALOGUE:
        if spec.name == model:
            return spec.max_images
    return 1


def resolve_provider(name: str) -> ImageProvider:
    """Return a fresh ImageProvider instance for `name`.

    Why: One resolution point keeps the seam free of any provider-specific
         branching — it hands over a name and gets back something it can call
         generate() on.
    What: Looks `name` up in PROVIDERS and instantiates it. Raises ValueError
         (not KeyError) with the valid names for an unknown key so the caller
         can surface an actionable message.
    Test: See module docstring.
    """
    provider_cls = PROVIDERS.get(name)
    if provider_cls is None:
        valid = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"Unknown image provider {name!r}. Valid providers: {valid}.")
    return provider_cls()
