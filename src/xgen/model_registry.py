"""Model registry: maps short CLI names to mflux classes, configs, and per-model defaults.

Why: Single source of truth for all supported models — adding a new model only requires
     a new entry here, not scattered changes across the generator and CLI.
What: MODEL_REGISTRY is an immutable dict mapping short name → ModelSpec.  ModelSpec
      holds the mflux class location (module + name), the ModelConfig factory method,
      generation kind (t2i vs edit), per-model defaults, and behaviour flags that
      control how generate_image is called.
Test: Import MODEL_REGISTRY; assert all six expected short names are present.
      Assert each ModelSpec has positive default_steps and a non-empty class_name.
      Assert kind is "t2i" or "edit" for each entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from xgen.prompt_formatter import PromptStyle

# "t2i" = text-to-image; "edit" = image editing (requires an input image path).
ModelKind = Literal["t2i", "edit"]


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for one supported model variant.

    Why: Collocates the mflux class path, ModelConfig factory, generation kind,
         and defaults so the generator can load and call any supported model from
         a single registry lookup — no model-specific branches anywhere else.
    What: class_module + class_name identify the Python class to import lazily via
          importlib.  config_method names the ModelConfig classmethod that returns
          the matching config (e.g. "dev" → ModelConfig.dev()).
          kind determines whether --image is required ("edit") or forbidden ("t2i").
          The three defaults feed into requests when the user omits the flag.
          returns_pil_directly is True when generate_image returns PIL.Image directly
          (not a GeneratedImage wrapper) — ZImage and ErnieImage.
          supports_negative_prompt is False for models that lack that parameter
          (Ideogram4, Flux2Klein); the generator then omits it from kwargs entirely.
          nullable_guidance is True for models whose generate_image accepts
          guidance=None — ZImage and Ideogram4; when True and default_guidance is
          None the generator passes None rather than a float.
          model_path_override when set is passed to the mflux model constructor as
          model_path=, overriding the HF repo id embedded in the ModelConfig.  Use
          it to point at a community-quantised build (e.g. mlx-community/...) or a
          local directory.  When None (the default) the constructor receives no
          model_path argument and mflux resolves the repo from the ModelConfig.
    Test: Instantiate a ModelSpec; assert all string fields non-empty; assert kind
          in {"t2i", "edit"}; assert default_steps > 0.
          Instantiate with model_path_override="a/repo"; assert the field is set.
    """

    class_module: str  # e.g. "mflux.models.flux.variants.txt2img.flux"
    class_name: str  # e.g. "Flux1"
    config_method: str  # ModelConfig.<config_method>()
    kind: ModelKind
    default_steps: int
    default_guidance: float | None  # None = model is guidance-free
    default_quantize: int | None
    # True when generate_image returns PIL.Image directly (not GeneratedImage wrapper).
    returns_pil_directly: bool = False
    # False for models that do not accept a negative_prompt parameter (Ideogram4).
    supports_negative_prompt: bool = True
    # True when generate_image accepts guidance=None (ZImage, Ideogram4).
    # When True and default_guidance is None, the generator passes guidance=None.
    nullable_guidance: bool = False
    # Prompt style: how the raw user prompt is transformed before generation.
    # "passthrough" leaves the prompt unchanged; "ideogram" wraps it in the
    # structured JSON-caption dict that Ideogram-4 was trained on.
    prompt_style: PromptStyle = "passthrough"
    # Optional override for the HF repo id / local path passed to the mflux
    # model constructor as model_path=.  None means "let mflux use the default
    # from ModelConfig.model_name".  Set this to point at a community-quantised
    # build (e.g. "mlx-community/Qwen-Image-2512-8bit") without needing a
    # separate ModelConfig entry.
    model_path_override: str | None = None
    # True when the model supports FLUX Redux style-reference conditioning.
    # Redux adapts the dev base via a dedicated SigLIP encoder + ReduxEncoder;
    # the generator routes to Flux1Redux with ModelConfig.dev_redux() config.
    # Only "dev" is True — other models lack the redux adapter weights.
    supports_redux: bool = False
    # True when the model is a ControlNet variant (Canny edge or upscaler).
    # ControlNet models route to ControlnetImageGenerator and require --control-image.
    # Supported configs: dev_controlnet_canny(), schnell_controlnet_canny(),
    # dev_controlnet_upscaler(). Canny preprocessing is internal to mflux (cv2.Canny).
    supports_controlnet: bool = False
    # True when the model is a FLUX Fill inpainting variant (Flux1Fill, mflux 0.18.0).
    # Fill models route to FillImageGenerator and require both --image (source) and
    # --mask (mask image; white=regenerate, black=preserve).
    # ModelConfig factory: dev_fill(). Weights: black-forest-labs/FLUX.1-Fill-dev (~34 GB).
    supports_fill: bool = False
    # True when the model is a FLUX Kontext instruction-edit variant (Flux1Kontext, mflux 0.18.0).
    # Kontext models route to KontextImageGenerator and require --image (source image).
    # No mask required; edits are guided by the instruction prompt applied to the source image.
    # ModelConfig factory: dev_kontext(). Weights: black-forest-labs/FLUX.1-Kontext-dev (~34 GB).
    supports_kontext: bool = False
    # True when the model is gated behind AppConfig.enable_unverified_models.
    # A requires_opt_in model has been observed to trigger a NATIVE MLX crash
    # (SIGSEGV in libmlx during eval) that aborts the whole process — which, in
    # the single-process desktop app (API server + generation worker + GUI in
    # one process), takes the entire app down.  A native abort CANNOT be caught
    # as a failed job the way an ordinary Python exception can, so the only way
    # to keep the app alive is to refuse the model BEFORE any native weight load
    # unless the user has explicitly opted in.  ensure_model_enabled() enforces
    # this at dispatch time (see xgen.dispatch._dispatch_image), surfacing a
    # clear, actionable FAILED job instead of a whole-app crash.
    requires_opt_in: bool = False


# ---------------------------------------------------------------------------
# Registry — all supported CLI model names
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, ModelSpec] = {
    "dev": ModelSpec(
        class_module="mflux.models.flux.variants.txt2img.flux",
        class_name="Flux1",
        config_method="dev",
        kind="t2i",
        default_steps=20,
        default_guidance=3.5,
        default_quantize=8,
        supports_redux=True,
    ),
    "schnell": ModelSpec(
        class_module="mflux.models.flux.variants.txt2img.flux",
        class_name="Flux1",
        config_method="schnell",
        kind="t2i",
        default_steps=4,
        default_guidance=None,  # guidance-free distilled model
        default_quantize=8,
    ),
    "zimage-turbo": ModelSpec(
        class_module="mflux.models.z_image.variants.z_image",
        class_name="ZImage",
        config_method="z_image_turbo",
        kind="t2i",
        default_steps=4,
        default_guidance=None,  # guidance-free distilled model
        default_quantize=8,
        returns_pil_directly=True,
        nullable_guidance=True,
    ),
    "qwen": ModelSpec(
        class_module="mflux.models.qwen.variants.txt2img.qwen_image",
        class_name="QwenImage",
        config_method="qwen_image",
        kind="t2i",
        default_steps=4,
        default_guidance=4.0,
        default_quantize=8,
    ),
    "ideogram": ModelSpec(
        class_module="mflux.models.ideogram4",
        class_name="Ideogram4",
        config_method="ideogram4_fp8",
        kind="t2i",
        default_steps=28,
        default_guidance=None,  # Ideogram4 manages its own guidance internally
        default_quantize=8,
        supports_negative_prompt=False,
        nullable_guidance=True,
        prompt_style="ideogram",
    ),
    "qwen-edit": ModelSpec(
        class_module="mflux.models.qwen.variants.edit.qwen_image_edit",
        class_name="QwenImageEdit",
        config_method="qwen_image_edit",
        kind="edit",
        default_steps=4,
        default_guidance=4.0,
        default_quantize=8,
    ),
    # FLUX.2 Klein models (Apache-2.0) — black-forest-labs/FLUX.2-klein-{4,9}B.
    # mflux class: Flux2Klein (mflux.models.flux2.variants.txt2img.flux2_klein).
    # generate_image has no negative_prompt parameter — CFG is applied internally
    # with a hardcoded empty string; supports_negative_prompt=False prevents xgen
    # from passing the kwarg.  guidance=3.5 enables CFG (guidance > 1.0 triggers it).
    # mflux 0.18.0 added KV-cache for 9B (flux2-klein-9b-kv); the plain 9B entry
    # here uses the standard config without KV-cache.
    "flux2-klein-4b": ModelSpec(
        class_module="mflux.models.flux2.variants.txt2img.flux2_klein",
        class_name="Flux2Klein",
        config_method="flux2_klein_4b",
        kind="t2i",
        default_steps=20,
        default_guidance=3.5,
        default_quantize=8,
        supports_negative_prompt=False,  # Flux2Klein.generate_image has no negative_prompt arg
    ),
    "flux2-klein-9b": ModelSpec(
        class_module="mflux.models.flux2.variants.txt2img.flux2_klein",
        class_name="Flux2Klein",
        config_method="flux2_klein_9b",
        kind="t2i",
        default_steps=20,
        default_guidance=3.5,
        default_quantize=8,
        supports_negative_prompt=False,  # same as 4b — no negative_prompt in generate_image
    ),
    # ERNIE Image models (Apache-2.0) — baidu/ERNIE-Image(-Turbo).
    # mflux class: ErnieImage (mflux.models.ernie_image.variants.txt2img.ernie_image).
    # ErnieImage.generate_image returns PIL.Image directly (not GeneratedImage
    # wrapper), so returns_pil_directly=True.  negative_prompt is accepted.
    # guidance <= 1.0 → single-pass mode (no CFG); guidance > 1.0 → CFG enabled.
    # ernie-image-turbo: distilled ~8-step model; uses guidance=1.0 (no CFG) by
    # default, matching the training recipe (lora_training_guidance=1.0 in mflux).
    # ernie-image: full model; guidance=4.0 enables CFG for higher fidelity.
    "ernie-image": ModelSpec(
        class_module="mflux.models.ernie_image.variants.txt2img.ernie_image",
        class_name="ErnieImage",
        config_method="ernie_image",
        kind="t2i",
        default_steps=20,
        default_guidance=4.0,
        default_quantize=8,
        returns_pil_directly=True,  # ErnieImage.generate_image returns PIL.Image
    ),
    "ernie-image-turbo": ModelSpec(
        class_module="mflux.models.ernie_image.variants.txt2img.ernie_image",
        class_name="ErnieImage",
        config_method="ernie_image_turbo",
        kind="t2i",
        default_steps=8,  # turbo: fast ~8-step inference
        default_guidance=1.0,  # no CFG — matches training recipe (guidance=1.0)
        default_quantize=8,
        returns_pil_directly=True,  # ErnieImage.generate_image returns PIL.Image
    ),
    # ControlNet Canny / Upscaler models (Flux1Controlnet, mflux 0.18.0).
    # All three route to ControlnetImageGenerator and require --control-image.
    # Canny preprocessing is internal to mflux (cv2.Canny 100/200 thresholds);
    # do NOT add opencv to pyproject.toml — it is already a transitive dep.
    # generate_image has NO negative_prompt parameter — supports_negative_prompt=False.
    # dev-controlnet-canny and dev-controlnet-upscaler use dev base + 20 steps;
    # schnell-controlnet-canny uses distilled schnell base + 4 steps (guidance-free).
    # Estimated download: ~3.6 GB for the Canny/upscaler ControlNet adapter weights.
    "dev-controlnet-canny": ModelSpec(
        class_module="mflux.models.flux.variants.controlnet.flux_controlnet",
        class_name="Flux1Controlnet",
        config_method="dev_controlnet_canny",
        kind="t2i",
        default_steps=20,
        default_guidance=4.0,
        default_quantize=8,
        supports_negative_prompt=False,
        supports_controlnet=True,
    ),
    "schnell-controlnet-canny": ModelSpec(
        class_module="mflux.models.flux.variants.controlnet.flux_controlnet",
        class_name="Flux1Controlnet",
        config_method="schnell_controlnet_canny",
        kind="t2i",
        default_steps=4,
        default_guidance=None,  # guidance-free distilled base
        default_quantize=8,
        supports_negative_prompt=False,
        nullable_guidance=True,
        supports_controlnet=True,
    ),
    "dev-controlnet-upscaler": ModelSpec(
        class_module="mflux.models.flux.variants.controlnet.flux_controlnet",
        class_name="Flux1Controlnet",
        config_method="dev_controlnet_upscaler",
        kind="t2i",
        default_steps=20,
        default_guidance=4.0,
        default_quantize=8,
        supports_negative_prompt=False,
        supports_controlnet=True,
    ),
    # FLUX Fill inpainting model (Flux1Fill, mflux 0.18.0).
    # Requires both --image (source) and --mask (inpaint mask; white=regenerate, black=preserve).
    # generate_image kwargs: image_path, masked_image_path, guidance, image_strength, scheduler.
    # NO negative_prompt parameter — supports_negative_prompt=False.
    # Mask convention: white pixels (1.0) are regenerated; black pixels are preserved.
    # Default guidance=30.0 (high CFG gives sharper fill boundaries).
    # Estimated download: ~34 GB (FLUX.1-Fill-dev weights from black-forest-labs).
    "dev-fill": ModelSpec(
        class_module="mflux.models.flux.variants.fill.flux_fill",
        class_name="Flux1Fill",
        config_method="dev_fill",
        kind="edit",
        default_steps=50,
        default_guidance=30.0,
        default_quantize=8,
        supports_negative_prompt=False,
        nullable_guidance=False,
        prompt_style="passthrough",
        supports_fill=True,
    ),
    # FLUX Kontext instruction-edit model (Flux1Kontext, mflux 0.18.0).
    # Requires --image (source image); no mask required. Edits guided by text instruction.
    # generate_image kwargs: image_path, image_strength, guidance, scheduler. NO mask.
    # NO negative_prompt parameter — supports_negative_prompt=False.
    # Default guidance=2.5 (lower CFG suits instruction-following edits).
    # Estimated download: ~34 GB (FLUX.1-Kontext-dev weights from black-forest-labs).
    "dev-kontext": ModelSpec(
        class_module="mflux.models.flux.variants.kontext.flux_kontext",
        class_name="Flux1Kontext",
        config_method="dev_kontext",
        kind="edit",
        default_steps=28,
        default_guidance=2.5,
        default_quantize=8,
        supports_negative_prompt=False,
        nullable_guidance=False,
        prompt_style="passthrough",
        supports_kontext=True,
    ),
    # qwen-2512: Qwen-Image-2512 text-to-image model.
    # Uses the same QwenImage class and qwen_image ModelConfig as the base qwen
    # model, but points at the 8-bit community-quantised build on Hugging Face
    # to keep the initial download reasonable (~39 GB).
    # NOTE: "mlx-community/Qwen-Image-2512-8bit" is the preferred repo id per
    # research confirmation; verify availability on HF before downloading.
    # Fallback to official "Qwen/Qwen-Image-2512" if the community build is
    # unavailable.
    "qwen-2512": ModelSpec(
        class_module="mflux.models.qwen.variants.txt2img.qwen_image",
        class_name="QwenImage",
        config_method="qwen_image",
        kind="t2i",
        default_steps=4,
        default_guidance=4.0,
        default_quantize=8,
        model_path_override="mlx-community/Qwen-Image-2512-8bit",
        # Gated: observed to trigger a native MLX crash (SIGSEGV in libmlx
        # during eval) that aborts the whole in-process desktop app. Requires
        # XGEN_ENABLE_UNVERIFIED_MODELS=1 to attempt — see requires_opt_in and
        # ensure_model_enabled().
        requires_opt_in=True,
    ),
}

#: Sorted list of supported model short names for use in help text / error messages.
SUPPORTED_MODELS: list[str] = sorted(MODEL_REGISTRY.keys())


class UnverifiedModelError(RuntimeError):
    """Raised when an opt-in-gated model is requested without opting in.

    Why: A ModelSpec.requires_opt_in model can natively crash MLX and take down
         the whole in-process desktop app (see requires_opt_in). Refusing it up
         front with a dedicated, catchable exception lets the job worker turn a
         would-be whole-app crash into a clean FAILED job with a clear message.
    What: A RuntimeError subclass so existing broad `except Exception` handlers
         (e.g. the job worker's) already catch it, while callers/tests that want
         to assert this specific gate can match the exact type.
    Test: ensure_model_enabled("qwen-2512", unverified_enabled=False) raises this;
         str(exc) names the model and XGEN_ENABLE_UNVERIFIED_MODELS.
    """


def ensure_model_enabled(model: str, *, unverified_enabled: bool) -> None:
    """Refuse an opt-in-gated model unless the caller has opted in.

    Why: Models flagged ModelSpec.requires_opt_in have been observed to trigger
         a NATIVE MLX crash that aborts the whole process (not a catchable Python
         exception). The single-process desktop app therefore dies entirely. This
         guard runs BEFORE any native weight load so the failure is a clean,
         catchable exception (→ FAILED job) instead of a whole-app crash.
    What: Looks up `model` in MODEL_REGISTRY. Raises UnverifiedModelError when the
         spec exists, is requires_opt_in=True, and unverified_enabled is False.
         Unknown models and non-gated models are a no-op here (an unknown model is
         validated/rejected later by the generator). unverified_enabled is passed
         explicitly (rather than an AppConfig) to keep this module free of a
         config import cycle.
    Test: gated model + unverified_enabled=False raises; + True is a no-op; a
         normal model never raises; an unknown model never raises.
    """
    spec = MODEL_REGISTRY.get(model)
    if spec is not None and spec.requires_opt_in and not unverified_enabled:
        raise UnverifiedModelError(
            f"Model {model!r} is disabled by default: it can trigger a native MLX "
            "crash that takes down the whole app (this cannot be reported as a "
            "failed job the way an ordinary error can). To attempt it anyway, set "
            "XGEN_ENABLE_UNVERIFIED_MODELS=1 (or enable_unverified_models in "
            "config). See docs/models.md."
        )
