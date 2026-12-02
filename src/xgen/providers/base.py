"""ImageProvider — the uniform interface every generate backend implements.

Why: The generate seam must dispatch one GenerateRequest to whichever backend
     the request names (local MLX or a cloud REST provider) without knowing the
     backend's internals. A tiny ABC captures the exact contract — a name, an
     img2img capability flag, and a single generate() call returning the same
     ImageResult the local path already returns — so the queue, the routes, and
     the result-download endpoints stay provider-agnostic.
What: ImageProvider is an abstract base class. Concrete providers set the
     class attributes `name` and `supports_img2img` and implement generate().
     generate() takes the GenerateRequest (the type the seam holds, carrying the
     provider selector plus every t2i/img2img knob — defined in the
     API-independent xgen.generate_request so this layer never imports xgen.api),
     the AppConfig (for keys, output dirs, memory limits), and a generator_cache
     used ONLY by the local provider (cloud providers ignore it). It returns an
     ImageResult identical in shape to the local generators' output, so every
     downstream consumer (sidecar, gallery, /v1/jobs/{id}/result) works
     unchanged regardless of which provider ran.

     ProviderModelSpec/CATALOGUE (#97): each cloud provider also owns the
     single source of truth for the model names it advertises via
     GET /v1/models — a class-level CATALOGUE tuple of ProviderModelSpec. This
     replaces inline model+step tuples that used to be re-typed separately in
     api/app.py::list_models() (and risked drifting from the provider's own
     `_MODEL_DEFAULT_STEPS`). The local provider leaves CATALOGUE empty — its
     models still come from MODEL_REGISTRY, which was already the single
     source of truth for local models.
Test: A dummy ImageProvider subclass with name/supports_img2img set and a
     generate() returning a fake ImageResult satisfies the ABC. Instantiating
     ImageProvider directly raises TypeError (abstract). ImageProvider.CATALOGUE
     defaults to an empty tuple.
"""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING, Any, ClassVar

from xgen.config import AppConfig
from xgen.generate_request import GenerateRequest
from xgen.models import ImageResult

if TYPE_CHECKING:
    from xgen.generators.image import StepProgressCallback


def encode_image_as_png_data_uri(path: str) -> str:
    """Read a local image and return a `data:image/png;base64,...` data-URI.

    Why: The AtlasCloud and Together image-EDIT endpoints accept the source
         image INLINE as a base64 data-URI — no public hosting step is needed
         (proven by a live probe on 2026-07-15). Both providers want a FULL
         data-URI WITH the mime prefix (AtlasCloud's `image` field and
         Together's `image_url` field both reject bare base64), so a single
         shared encoder keeps the two adapters byte-identical on this seam.
    What: Opens `path` with Pillow and re-encodes to PNG (so the mime prefix
         always honestly matches the bytes, regardless of the uploaded source
         format — jpg/webp/etc.), base64-encodes it, and returns the
         `data:image/png;base64,<b64>` string. Pillow is imported lazily so
         importing this module stays cheap for the import-light paths.
    Test: A small on-disk JPEG round-trips to a `data:image/png;base64,` string
         whose decoded bytes reopen as a PNG (see tests/test_providers.py).
    """
    from PIL import Image as PILImage  # noqa: PLC0415 — lazy; keeps PIL out of import-light paths

    buf = BytesIO()
    with PILImage.open(path) as opened:
        opened.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@dataclass(frozen=True)
class ProviderModelSpec:
    """One model a cloud provider advertises via GET /v1/models / MCP list_models.

    Why: Fireworks/Together/AtlasCloud each already own `_MODEL_DEFAULT_STEPS`
         for runtime step defaults; before #97 that same data was re-typed as
         inline tuples in api/app.py, creating a second (and, counting the MCP
         list_models tool, potential third/fourth) source of truth that could
         silently drift. A shared, frozen spec type lets each provider module
         publish its catalogue once.
    What: name is the provider-facing model slug (e.g. "flux-1-schnell-fp8").
         default_steps/default_guidance mirror the ModelInfo fields of the
         same name. kind is "t2i" for every current cloud provider (v1 is
         text-to-image only) but is kept explicit rather than assumed by
         callers. supports_img2img is NOT a per-model field — every current
         cloud provider is uniformly non-img2img, so callers read that off the
         owning ImageProvider's `supports_img2img` class attribute instead.
         moderated flags a model whose PROVIDER enforces a non-bypassable
         content policy (today: OpenAI- and Google-vendored cloud models —
         model ids starting "openai/" or "google/" on Together/AtlasCloud).
         It defaults to False for back-compat and is purely informational —
         it is surfaced to the Generate UI as a badge and never blocks
         selection or generation. See providers/together.py and
         providers/atlascloud.py for the per-catalogue moderated sets.
         max_images is the maximum number of source images an image-EDIT model
         accepts (#108): 1 for every t2i model and every single-image edit model
         (the default), and >1 (3 or 6) for the AtlasCloud multi-image edit
         models that genuinely compose several inputs via the `images` array
         field. Surfaced via GET /v1/models so the Generate UI can offer up to
         N uploads and reject an over-limit submission before it is sent.
    Test: See tests/test_providers.py — each provider's CATALOGUE round-trips
         into a ModelInfo without loss, including moderated and max_images.
    """

    name: str
    default_steps: int
    default_guidance: float | None
    kind: str = "t2i"
    moderated: bool = False
    max_images: int = 1


class ImageProvider(ABC):
    """Abstract backend that turns a GenerateRequest into an ImageResult.

    Why: One interface for every provider means the generate seam resolves a
         provider and calls generate() without branching on backend type.
    What: Subclasses declare `name` (the registry key) and `supports_img2img`
         (whether a source image + strength is honoured), and implement
         generate(). generator_cache is the server-only warm-model cache the
         local provider forwards into the dispatch chain; cloud providers
         accept and ignore it so the seam can pass it uniformly. CATALOGUE is
         the provider's advertised model list (see ProviderModelSpec); it is
         empty for providers (like local) that are sourced elsewhere.
    Test: See module docstring.
    """

    #: Registry key / human-facing provider name (e.g. "local", "fireworks").
    name: str = "base"
    #: Whether this provider honours an img2img source image + strength.
    supports_img2img: bool = False
    #: Models this provider advertises via GET /v1/models / MCP list_models.
    #: Empty for the local provider (sourced from MODEL_REGISTRY instead).
    CATALOGUE: ClassVar[tuple[ProviderModelSpec, ...]] = ()

    @abstractmethod
    def generate(
        self,
        req: GenerateRequest,
        config: AppConfig,
        generator_cache: Any = None,
        progress_cb: StepProgressCallback | None = None,
    ) -> ImageResult:
        """Generate an image for `req` and return an ImageResult.

        Why: The single dispatch point the seam calls. Returning the same
             ImageResult shape as the local generators keeps every downstream
             consumer provider-agnostic.
        What: Implementations read the provider-relevant fields off `req`,
             produce a PNG on disk under config.get_output_dir("images") with
             the standard filename stem and JSON sidecar, and return an
             ImageResult pointing at it. generator_cache is honoured only by
             the local provider. progress_cb, when provided, is called once per
             diffusion step with (fraction, step, total_steps) — honoured only
             by the local (MLX) provider, whose in-process denoising loop can
             emit per-step progress. Cloud providers make a single opaque HTTP
             call with no observable steps and therefore accept and ignore it,
             so the generate seam can pass it uniformly.
        Test: Provider-specific — see tests/test_providers.py.
        """
        raise NotImplementedError
