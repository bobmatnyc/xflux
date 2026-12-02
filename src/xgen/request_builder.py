"""Shared resolution core: converts raw CLI/API args into (GenerationRequest, GenerationMode).

Why: Both the CLI image() command and the Python API generate_image() need identical
     resolution semantics (theme, preset, mode guards, parameter resolution). Centralising
     here prevents them from drifting apart and enables direct unit tests without CliRunner.
What: build_image_request() is the single entry point. It returns a fully validated
     GenerationRequest and a GenerationMode literal.
     Raises ImageRequestError for invalid combinations (unknown model, mutual exclusions,
     bad ranges). Never imports typer, click, or rich — callers handle presentation.
Test: Call build_image_request with valid params; assert returned GenerationRequest fields.
     Pass unknown model; assert ImageRequestError. Pass explicit_steps=False with a preset
     that has steps; assert preset steps appear in the returned request.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from xgen.config import AppConfig
from xgen.controls import GenerationControls
from xgen.model_registry import MODEL_REGISTRY, SUPPORTED_MODELS
from xgen.models import GenerationRequest

if TYPE_CHECKING:
    from xgen.themes.schema import ResolvedTheme

# Human-readable list of supported model names (for error messages).
_MODEL_CHOICES_HELP: str = ", ".join(SUPPORTED_MODELS)

# Discriminator for the dispatch branch chosen by build_image_request().
GenerationMode = Literal["redux", "fill", "kontext", "controlnet", "plain"]


def preprocess_input_image(path: str | None, config: AppConfig) -> str | None:
    """Transparently decode a RAW source path to an 8-bit PNG for mflux consumption.

    Why: mflux (and every downstream generator) opens image/mask/control-image
         paths directly via Pillow, which cannot read camera RAW containers
         (CR2, NEF, ARW, DNG, RAF, ORF). Routing every --image/--mask/
         --control-image path through this helper lets `xflux image --image
         photo.CR2` work transparently, without requiring users to run
         `xgen develop` first. Non-RAW paths are returned unchanged (no copy,
         no re-encode) so existing behaviour is bit-for-bit identical.
    What: Returns path unchanged when it is None or not a RAW file
          (xgen.develop.raw.is_raw_path). For RAW paths, decodes via
          xgen.develop.raw.decode_raw (8-bit, camera white balance, no
          auto-brightness — deterministic) and writes the result as an 8-bit
          PNG into config.get_develop_scratch_dir(), returning that PNG path
          as a string. The develop.raw module is imported lazily so rawpy
          stays off the hot import path for ordinary (non-RAW) generations.

          KNOWN LIMITATION: the written PNG is never deleted by this
          function. build_image_request() (the only caller) has no natural
          hook to know when every downstream consumer (mflux's generator,
          possibly re-entered for retries) has finished reading the path, and
          this helper is shared by --image/--mask/--control-image across
          every CLI/API generation mode, not just `xgen develop` — so a
          request-scoped cleanup would need threading a cleanup-paths list
          through build_image_request/_dispatch_image/every generator, which
          is out of scope for a single fix. At minimum, the file always lands
          under config.get_develop_scratch_dir() (a single, known, prunable
          location) rather than a scattered temp path. A tracked follow-up:
          extend build_image_request() with an optional `raw_temp_paths:
          list[str]` output parameter (populated here) that cli.py/_api.py
          can delete in a `finally` block right after `_dispatch_image`
          returns, mirroring the pattern used by
          xgen.develop.pipeline.run_develop for its own scratch files.
    Test: See tests/test_request_builder_raw.py — a .cr2/.dng path is rewritten
          to a PNG under the scratch dir (decode_raw monkeypatched, no real
          rawpy); a .png/.jpg path is returned unchanged (identity, no I/O).
    """
    if path is None:
        return None

    from xgen.develop.raw import is_raw_path  # noqa: PLC0415 — lazy: keep rawpy off hot path

    if not is_raw_path(path):
        return path

    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from xgen.develop.raw import decode_raw  # noqa: PLC0415 — lazy: keep rawpy off hot path

    src = Path(path)
    arr = decode_raw(src, output_bps=8)

    scratch_dir = config.get_develop_scratch_dir()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_path = scratch_dir / f"{src.stem}_raw2png.png"
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(out_path)
    return str(out_path)


class ImageRequestError(Exception):
    """Raised by build_image_request() for invalid inputs.

    Why: Allows cli.py to catch and convert to rprint + typer.Exit without
         requiring typer/click/rich imports in this module.
    What: Carries the pre-formatted Rich markup message string (ready to pass
          directly to rprint) and an integer exit code so the CLI wrapper
          can reproduce the exact original user-facing output.
    Test: Raise ImageRequestError("msg", exit_code=1); assert e.rich_message == "msg"
          and e.exit_code == 1. Catch as Exception to verify it is a subclass.
    """

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.rich_message = message
        self.exit_code = exit_code


# ---------------------------------------------------------------------------
# Internal theme-override helper (framework-free variant of cli._apply_theme_overrides)
# ---------------------------------------------------------------------------


class _ThemeOverrideResult(NamedTuple):
    """Return value of _apply_theme_overrides_impl.

    Why: Bundles all mutable image-command state that a theme can affect so
         the helper can be called from both the explicit --theme path and the
         preset embedded-theme path without duplicating logic or risking drift.
    What: Nine-field NamedTuple; callers destructure via attribute access.
         theme_lora_paths / theme_lora_scales are EXTENDED (not replaced) so
         consecutive calls (explicit theme then embedded theme) accumulate correctly.
    """

    model: str
    steps: int | None
    guidance: float | None
    prompt: str
    style_ref: list[str] | None
    redux_strength: float | None
    theme_negative_fragment: str
    theme_lora_paths: list[str]
    theme_lora_scales: list[float]


def _apply_theme_overrides_impl(
    resolved_theme: ResolvedTheme,
    explicit_model: bool,
    model: str,
    steps: int | None,
    guidance: float | None,
    prompt: str,
    style_ref: list[str] | None,
    redux_strength: float | None,
    theme_negative_fragment: str,
    theme_lora_paths: list[str],
    theme_lora_scales: list[float],
    theme_display_name: str,
    preset_display_name: str | None = None,
) -> _ThemeOverrideResult:
    """Apply a resolved theme's overrides to the current image-generation state.

    Why: Both the explicit --theme path and the preset embedded-theme path need
         identical override semantics (model, steps, guidance, prompt fragment,
         negative fragment, LoRAs, redux refs). A single helper prevents the two
         paths from drifting apart and ensures the redux/model guard runs in both.
    What: Applies theme overrides with the following precedence rules:
         model — theme wins only when explicit_model is False (user did not pass --model).
         steps — theme wins only when steps is None (user omitted --steps).
         guidance — same rule as steps.
         style_prompt_fragment — appended after any existing prompt content.
         negative_prompt_fragment — replaces the accumulated negative fragment.
         lora_paths / lora_scales — EXTENDED (appended to the caller's lists).
         redux_reference_images — applied only when style_ref was not given.
         redux/model guard — raises ImageRequestError if the theme sets
         redux_reference_images alongside a non-Redux-capable model override.
    Test: Call with explicit_model=False and resolved_theme.spec.model='ideogram';
         assert returned model == 'ideogram'. Call with explicit_model=True; assert
         model unchanged. Theme with redux_reference_images + non-redux model → raises.
    """
    # model: theme wins only when user did NOT explicitly pass --model.
    new_model = model
    if resolved_theme.spec.model is not None and not explicit_model:
        new_model = resolved_theme.spec.model

    # steps/guidance: theme wins only when the user omitted the flag (None default).
    new_steps = steps
    if resolved_theme.spec.steps is not None and steps is None:
        new_steps = resolved_theme.spec.steps

    new_guidance = guidance
    if resolved_theme.spec.guidance is not None and guidance is None:
        new_guidance = resolved_theme.spec.guidance

    # Style fragment: append after user prompt and any previously accumulated fragments.
    new_prompt = prompt
    if resolved_theme.spec.style_prompt_fragment.strip():
        new_prompt = prompt.rstrip(", ") + ", " + resolved_theme.spec.style_prompt_fragment.strip()

    # Negative fragment: collect for later merging with preset negative fragment.
    new_negative = theme_negative_fragment
    if resolved_theme.spec.negative_prompt_fragment.strip():
        new_negative = resolved_theme.spec.negative_prompt_fragment.strip()

    # LoRAs: extend the caller's accumulated lists (consecutive calls accumulate).
    new_lora_paths = list(theme_lora_paths) + [str(p) for p in resolved_theme.lora_paths]
    new_lora_scales = list(theme_lora_scales) + list(resolved_theme.spec.lora_scales)

    # Redux refs: apply only when --style-ref was not explicitly given.
    new_style_ref = style_ref
    new_redux_strength = redux_strength
    if resolved_theme.redux_reference_images and not style_ref:
        new_style_ref = [str(p) for p in resolved_theme.redux_reference_images]
        if resolved_theme.spec.redux_strength is not None and redux_strength is None:
            new_redux_strength = resolved_theme.spec.redux_strength

        # Guard: theme sets redux_reference_images AND a non-Redux model override
        # → the theme is internally inconsistent; reject before reaching generation.
        _redux_model = resolved_theme.spec.model
        if _redux_model is not None and not MODEL_REGISTRY[_redux_model].supports_redux:
            _src = (
                f"preset {preset_display_name!r} via embedded "
                if preset_display_name is not None
                else ""
            )
            raise ImageRequestError(
                f"[red]Error: {_src}theme {theme_display_name!r} defines "
                f"redux_reference_images but also overrides model to {_redux_model!r}, "
                "which does not support Redux conditioning.[/red]\n"
                "Only model 'dev' is Redux-capable. "
                "Remove 'model:' from the theme or remove 'redux_reference_images:'."
            )

    return _ThemeOverrideResult(
        model=new_model,
        steps=new_steps,
        guidance=new_guidance,
        prompt=new_prompt,
        style_ref=new_style_ref,
        redux_strength=new_redux_strength,
        theme_negative_fragment=new_negative,
        theme_lora_paths=new_lora_paths,
        theme_lora_scales=new_lora_scales,
    )


# ---------------------------------------------------------------------------
# Internal parameter resolver (avoids circular import from cli._resolve_image_params)
# ---------------------------------------------------------------------------


def _resolve_params(
    model: str,
    steps: int | None,
    guidance: float | None,
    quantize: int | None,
    default_guidance: float,
) -> tuple[int, float, int | None]:
    """Resolve effective steps/guidance/quantize from args and model registry.

    Why: Each model has sensible per-model defaults (e.g. zimage-turbo uses 4
         steps, qwen uses guidance=4.0). When the user omits --steps or --guidance,
         the registry default takes precedence over the global config default.
    What: For each parameter, the resolution order is:
            1. Explicit value (non-None) — user's intent wins.
            2. Registry default for the model.
            3. Global config default (for guidance-free models needing a float).
         Returns (effective_steps, effective_guidance, effective_quantize).
         Assumes model is already validated (in MODEL_REGISTRY).
    Test: Call with model='zimage-turbo', steps=None; assert returned steps == 4.
          Call with steps=10; assert returned steps == 10 (explicit wins).
    """
    spec = MODEL_REGISTRY[model]

    effective_steps: int = steps if steps is not None else spec.default_steps

    if guidance is not None:
        effective_guidance: float = guidance
    elif spec.default_guidance is not None:
        effective_guidance = spec.default_guidance
    else:
        effective_guidance = default_guidance

    effective_quantize: int | None = quantize if quantize is not None else spec.default_quantize

    return effective_steps, effective_guidance, effective_quantize


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_image_request(  # noqa: PLR0912, PLR0913, PLR0915
    *,
    prompt: str,
    model: str,
    input_image: str | None,
    strength: float | None,
    steps: int | None,
    guidance: float | None,
    width: int,
    height: int,
    quantize: int | None,
    seed: int | None,
    output_dir: Path,
    raw_prompt: bool,
    style_ref: list[str] | None,
    redux_strength: float | None,
    control_image: str | None,
    controlnet_strength: float | None,
    mask: Path | None,
    theme_name: str | None,
    preset_name: str | None,
    config: AppConfig,
    project_root: Path | None = None,
    # Explicit-flag booleans bridging CLI ParameterSource semantics.
    # True  → user explicitly passed the flag on the command line.
    # False → Typer/API used the default value.
    explicit_model: bool = False,
    explicit_steps: bool = False,
    explicit_guidance: bool = False,
    explicit_theme: bool = False,
    explicit_width: bool = False,
    explicit_height: bool = False,
    # Optional callback for non-fatal warnings (e.g. embedded theme not found).
    # The message string uses Rich markup so the CLI can pass rprint directly.
    # None = silently ignore warnings (default for the Python API).
    on_warning: Callable[[str], None] | None = None,
    # Structured visual-style controls built from CLI flags or Python API kwargs.
    # Threaded through to GenerationRequest.controls unchanged; the image
    # generator applies assemble_controls_fragment() before format_prompt().
    controls: GenerationControls | None = None,
    # Per-request image-system-prompt override (tri-state, see docstring):
    #   None      → inherit the persisted Settings default (if enabled).
    #   ""        → explicitly disable the system prompt for THIS request only.
    #   non-empty → use this text for THIS request only.
    system_prompt: str | None = None,
    system_negative_prompt: str | None = None,
) -> tuple[GenerationRequest, GenerationMode]:
    """Resolve all image-generation inputs into a (GenerationRequest, GenerationMode).

    Why: Centralises the theme/preset/guard/parameter resolution that was previously
         embedded in cli.py image() so both the CLI and the Python API share identical
         semantics without duplicating or drifting.
    What: Runs theme resolution, preset resolution, all six validation guards, negative
         prompt merging, parameter resolution, and GenerationRequest construction.
         Returns the request and a GenerationMode discriminator for dispatch.
         Raises ImageRequestError (subclass of Exception) on any invalid input;
         callers must catch it and handle presentation (rprint + exit code for CLI).
         Never imports or calls typer, click, or rich.

         Image system prompt: a persisted, editable POSITIVE directive (appended
         to the prompt for ALL models) plus a NEGATIVE list (merged into the
         negative prompt only for models that use classifier-free guidance) is
         injected here — the single GENERATE choke point (develop's internal
         generative stages are out of scope). The persisted defaults live in
         Settings.image_system_prompt / image_negative_prompt /
         image_system_prompt_enabled and are read via a throwaway SettingsStore
         (offline-safe). Precedence is tri-state per field: a non-None
         system_prompt / system_negative_prompt argument wins (including "" to
         disable for this request); otherwise the persisted default is used only
         when image_system_prompt_enabled is True, else "" (nothing injected).
         The NEGATIVE is additionally gated on
         spec.supports_negative_prompt AND spec.default_guidance is not None, so
         it is never sent to guidance-free models (schnell/zimage-turbo) or
         models lacking a negative_prompt kwarg (ideogram, etc.) where it would
         be a silent no-op. The anatomy guard's own Layer-1 negative still runs
         downstream in generators/image.py; harmless redundancy is fine.
    Test: Call with model='dev', prompt='a fox'; assert result is GenerationRequest.
         Pass unknown model; assert ImageRequestError raised with 'Supported' in message.
         Pass style_ref with non-redux model; assert ImageRequestError.
         Pass explicit_steps=True with preset that has steps; assert explicit steps win.
         Pass system_prompt='X'; assert ', X' appended to req.prompt for any model.
         Pass system_negative_prompt='n' with model='dev'; assert 'n' in
         req.negative_prompt, but with model='schnell' assert it is absent.
         Pass system_prompt=''; assert nothing appended (explicit disable).
    """
    from xgen.project.loader import find_project_root as _find_project_root  # noqa: PLC0415
    from xgen.themes.loader import ThemeLoadError, find_theme  # noqa: PLC0415

    if project_root is None:
        project_root = _find_project_root(Path.cwd())

    # RAW hook: transparently decode camera-RAW inputs to PNGs before they reach
    # any theme/preset/guard logic or the GenerationRequest. Non-RAW paths are
    # returned unchanged. See preprocess_input_image docstring.
    input_image = preprocess_input_image(input_image, config)
    control_image = preprocess_input_image(control_image, config)
    if mask is not None:
        _preprocessed_mask = preprocess_input_image(str(mask), config)
        mask = Path(_preprocessed_mask) if _preprocessed_mask is not None else None

    _theme_lora_paths: list[str] = []
    _theme_lora_scales: list[float] = []
    _theme_negative_fragment: str = ""

    # --- Resolve theme ------------------------------------------------------ #
    if theme_name is not None:
        _resolved_theme = None
        try:
            _resolved_theme = find_theme(theme_name, project_root=project_root)
        except ThemeLoadError as _te:
            raise ImageRequestError(
                f"[red]Error loading theme {theme_name!r}:[/red] {_te}"
            ) from _te
        if _resolved_theme is None:
            raise ImageRequestError(
                f"[red]Theme {theme_name!r} not found.[/red]\n"
                "Run 'xgen theme list' to see available themes."
            )

        _tr = _apply_theme_overrides_impl(
            _resolved_theme,
            explicit_model,
            model,
            steps,
            guidance,
            prompt,
            style_ref,
            redux_strength,
            _theme_negative_fragment,
            _theme_lora_paths,
            _theme_lora_scales,
            theme_display_name=theme_name,
        )
        model = _tr.model
        steps = _tr.steps
        guidance = _tr.guidance
        prompt = _tr.prompt
        style_ref = _tr.style_ref
        redux_strength = _tr.redux_strength
        _theme_negative_fragment = _tr.theme_negative_fragment
        _theme_lora_paths = _tr.theme_lora_paths
        _theme_lora_scales = _tr.theme_lora_scales

    # --- Resolve preset ----------------------------------------------------- #
    _preset_lora_paths: list[str] = []
    _preset_lora_scales: list[float] = []
    _preset_negative_fragment: str = ""

    if preset_name is not None:
        from xgen.presets.loader import PresetLoadError, find_preset  # noqa: PLC0415

        try:
            _resolved_preset = find_preset(preset_name, project_root=project_root)
        except PresetLoadError as _pe:
            raise ImageRequestError(
                f"[red]Error loading preset {preset_name!r}:[/red] {_pe}"
            ) from _pe
        if _resolved_preset is None:
            raise ImageRequestError(
                f"[red]Preset {preset_name!r} not found.[/red]\n"
                "Run 'xgen preset list' to see available presets."
            )

        _ps = _resolved_preset.spec

        # Auto-apply preset's embedded theme when --theme was NOT explicitly passed.
        if _ps.theme is not None and not explicit_theme:
            try:
                _embedded_resolved = find_theme(_ps.theme, project_root=project_root)
            except ThemeLoadError as _ete:
                raise ImageRequestError(
                    f"[red]Error loading embedded theme {_ps.theme!r} "
                    f"from preset {preset_name!r}:[/red] {_ete}"
                ) from _ete
            if _embedded_resolved is not None:
                _etr = _apply_theme_overrides_impl(
                    _embedded_resolved,
                    explicit_model,
                    model,
                    steps,
                    guidance,
                    prompt,
                    style_ref,
                    redux_strength,
                    _theme_negative_fragment,
                    _theme_lora_paths,
                    _theme_lora_scales,
                    theme_display_name=_ps.theme,
                    preset_display_name=preset_name,
                )
                model = _etr.model
                steps = _etr.steps
                guidance = _etr.guidance
                prompt = _etr.prompt
                style_ref = _etr.style_ref
                redux_strength = _etr.redux_strength
                _theme_negative_fragment = _etr.theme_negative_fragment
                _theme_lora_paths = _etr.theme_lora_paths
                _theme_lora_scales = _etr.theme_lora_scales
            else:
                # Embedded theme not found — warn instead of silently ignoring.
                # The original code did rprint(yellow warning) then continued (no exit).
                # We surface this via the on_warning callback so request_builder.py stays
                # free of rprint/rich imports. CLI passes rprint; API passes None.
                if on_warning is not None:
                    on_warning(
                        f"[yellow]Warning: theme {_ps.theme!r} referenced by preset "
                        f"{preset_name!r} could not be found; skipping.[/yellow]"
                    )

        # Numeric overrides: preset wins over theme/embedded-theme, explicit CLI wins over preset.
        if _ps.model is not None and not explicit_model:
            model = _ps.model
        if _ps.steps is not None and not explicit_steps:
            steps = _ps.steps
        if _ps.guidance is not None and not explicit_guidance:
            guidance = _ps.guidance
        if _ps.width is not None and not explicit_width:
            width = _ps.width
        if _ps.height is not None and not explicit_height:
            height = _ps.height

        # Style fragment: append after theme/embedded-theme fragment.
        if _ps.style_prompt_fragment.strip():
            prompt = prompt.rstrip(", ") + ", " + _ps.style_prompt_fragment.strip()

        # Negative fragment.
        if _ps.negative_prompt_fragment.strip():
            _preset_negative_fragment = _ps.negative_prompt_fragment.strip()

        # LoRAs.
        _preset_lora_paths = [str(p) for p in _resolved_preset.lora_paths]
        _preset_lora_scales = list(_ps.lora_scales)

        # Redux refs: preset refs apply only when --style-ref not explicit
        # AND neither the explicit theme block nor the embedded theme set them.
        if _resolved_preset.redux_reference_images and not style_ref:
            style_ref = [str(p) for p in _resolved_preset.redux_reference_images]
            if _ps.redux_strength is not None and redux_strength is None:
                redux_strength = _ps.redux_strength

    # --- Redux mode guard --------------------------------------------------- #
    is_redux = bool(style_ref)

    if is_redux:
        if input_image is not None:
            raise ImageRequestError(
                "[red]Error: --style-ref and --image cannot be used together.[/red]\n"
                "Redux (--style-ref) guides style via SigLIP embeddings; "
                "img2img (--image + --strength) guides via latent denoising. "
                "Pick one mode."
            )

        if control_image is not None:
            raise ImageRequestError(
                "[red]Error: --style-ref and --control-image cannot be used together.[/red]\n"
                "Redux (--style-ref) and ControlNet (--control-image) are separate modes. "
                "Pick one."
            )

        if redux_strength is not None and not (0.0 <= redux_strength <= 1.0):
            raise ImageRequestError(
                "[red]Error: --redux-strength must be between 0.0 and 1.0.[/red]"
            )

        if model not in MODEL_REGISTRY:
            raise ImageRequestError(
                f"[red]Error: unknown --model {model!r}.[/red]\n"
                f"Supported models: {_MODEL_CHOICES_HELP}"
            )
        if not MODEL_REGISTRY[model].supports_redux:
            redux_models = [k for k, v in MODEL_REGISTRY.items() if v.supports_redux]
            raise ImageRequestError(
                f"[red]Error: --model {model!r} does not support Redux style-reference "
                f"conditioning.[/red]\n"
                f"Redux-capable models: {', '.join(sorted(redux_models))}\n"
                "Use --model dev with --style-ref."
            )

    if redux_strength is not None and not is_redux:
        raise ImageRequestError("[red]Error: --redux-strength requires --style-ref.[/red]")

    # --- Fill mode guard ---------------------------------------------------- #
    is_fill: bool = (
        mask is not None and model in MODEL_REGISTRY and MODEL_REGISTRY[model].supports_fill
    )

    if mask is not None:
        if model not in MODEL_REGISTRY:
            raise ImageRequestError(
                f"[red]Error: unknown --model {model!r}.[/red]\n"
                f"Supported models: {_MODEL_CHOICES_HELP}"
            )
        if not MODEL_REGISTRY[model].supports_fill:
            fill_models = [k for k, v in MODEL_REGISTRY.items() if v.supports_fill]
            raise ImageRequestError(
                f"[red]Error: --mask is only valid with Fill-capable models.[/red]\n"
                f"Fill-capable models: {', '.join(sorted(fill_models))}\n"
                "Use --model dev-fill with --image <source> and --mask <mask>."
            )
        if style_ref:
            raise ImageRequestError(
                "[red]Error: --mask and --style-ref cannot be used together.[/red]\n"
                "Fill (--mask) and Redux (--style-ref) are separate modes. Pick one."
            )
        if control_image is not None:
            raise ImageRequestError(
                "[red]Error: --mask and --control-image cannot be used together.[/red]\n"
                "Fill (--mask) and ControlNet (--control-image) are separate modes. "
                "Pick one."
            )

    if model in MODEL_REGISTRY and MODEL_REGISTRY[model].supports_fill and input_image is None:
        raise ImageRequestError(
            f"[red]Error: --model {model!r} requires --image (source image for inpainting).[/red]"
        )

    if model in MODEL_REGISTRY and MODEL_REGISTRY[model].supports_fill and mask is None:
        raise ImageRequestError(
            f"[red]Error: --model {model!r} requires --mask (inpainting mask).[/red]\n"
            "Mask convention: white (1.0) = regenerate, black (0.0) = preserve."
        )

    # --- Kontext mode guard ------------------------------------------------- #
    is_kontext: bool = (
        input_image is not None
        and model in MODEL_REGISTRY
        and MODEL_REGISTRY[model].supports_kontext
    )

    if model in MODEL_REGISTRY and MODEL_REGISTRY[model].supports_kontext:
        if input_image is None:
            raise ImageRequestError(
                f"[red]Error: --model {model!r} requires --image (source image to edit).[/red]\n"
                "Kontext edit requires a source image. "
                "Provide --image <source> with your instruction prompt."
            )
        if mask is not None:
            raise ImageRequestError(
                "[red]Error: --model dev-kontext does not use --mask.[/red]\n"
                "Use --model dev-fill for masked inpainting."
            )
        if style_ref:
            raise ImageRequestError(
                "[red]Error: --model dev-kontext and --style-ref cannot be used together.[/red]\n"
                "Kontext (--model dev-kontext) and Redux (--style-ref) are separate modes. "
                "Pick one."
            )
        if control_image is not None:
            raise ImageRequestError(
                "[red]Error: --model dev-kontext and --control-image cannot be used together.[/red]\n"
                "Kontext (--model dev-kontext) and ControlNet (--control-image) are separate modes. "
                "Pick one."
            )

    # --- ControlNet mode guard --------------------------------------------- #
    is_controlnet = (
        control_image is not None
        and model in MODEL_REGISTRY
        and MODEL_REGISTRY[model].supports_controlnet
    )

    if control_image is not None:
        if model not in MODEL_REGISTRY:
            raise ImageRequestError(
                f"[red]Error: unknown --model {model!r}.[/red]\n"
                f"Supported models: {_MODEL_CHOICES_HELP}"
            )
        if not MODEL_REGISTRY[model].supports_controlnet:
            controlnet_models = [k for k, v in MODEL_REGISTRY.items() if v.supports_controlnet]
            raise ImageRequestError(
                f"[red]Error: --model {model!r} does not support ControlNet conditioning.[/red]\n"
                f"ControlNet-capable models: {', '.join(sorted(controlnet_models))}\n"
                "Use --model dev-controlnet-canny, schnell-controlnet-canny, "
                "or dev-controlnet-upscaler with --control-image."
            )

    if controlnet_strength is not None and control_image is None:
        raise ImageRequestError("[red]Error: --controlnet-strength requires --control-image.[/red]")

    if controlnet_strength is not None and not (0.0 <= controlnet_strength <= 1.0):
        raise ImageRequestError(
            "[red]Error: --controlnet-strength must be between 0.0 and 1.0.[/red]"
        )

    if model in MODEL_REGISTRY and MODEL_REGISTRY[model].supports_controlnet and not control_image:
        raise ImageRequestError(f"[red]Error: --model {model!r} requires --control-image.[/red]")

    # --- Validate model name ------------------------------------------------ #
    if model not in MODEL_REGISTRY:
        raise ImageRequestError(
            f"[red]Error: unknown --model {model!r}.[/red]\nSupported models: {_MODEL_CHOICES_HELP}"
        )

    spec = MODEL_REGISTRY[model]

    # --- Image system prompt (persisted default + per-request override) ------ #
    # Resolve the effective positive directive and negative list with tri-state
    # precedence per field: a non-None argument wins (incl. "" to disable for
    # this request); otherwise the persisted Settings default is used only when
    # image_system_prompt_enabled is True. The persisted store is read via the
    # established throwaway-store idiom (offline-safe: a missing/corrupt
    # settings.json falls back to defaults) — and only when at least one field
    # needs the persisted value.
    if system_prompt is None or system_negative_prompt is None:
        from xgen.settings_store import SettingsStore  # noqa: PLC0415 - avoids a module cycle

        _settings = SettingsStore(path=config.get_settings_path()).get()
        _persisted_positive = (
            _settings.image_system_prompt if _settings.image_system_prompt_enabled else ""
        )
        _persisted_negative = (
            _settings.image_negative_prompt if _settings.image_system_prompt_enabled else ""
        )
    else:
        _persisted_positive = ""
        _persisted_negative = ""

    _system_positive = system_prompt if system_prompt is not None else _persisted_positive
    _system_negative = (
        system_negative_prompt if system_negative_prompt is not None else _persisted_negative
    )

    # POSITIVE: append to the prompt for ALL models (like the theme/preset
    # fragment), only when non-empty.
    if _system_positive.strip():
        prompt = prompt.rstrip(", ") + ", " + _system_positive.strip()

    # NEGATIVE: gate on a model that BOTH accepts a negative_prompt kwarg AND
    # uses classifier-free guidance (default_guidance is not None) — a negative
    # sent to a guidance-free model (schnell/zimage-turbo) never runs CFG and
    # would be a silent no-op. This intentionally diverges from the theme/preset
    # precedent below, which lacks the guidance gate.
    _system_negative_fragment = (
        _system_negative.strip()
        if (spec.supports_negative_prompt and spec.default_guidance is not None)
        else ""
    )

    # Merge theme, preset, and system-prompt negative fragments; apply only for
    # models that accept a negative_prompt kwarg.
    _combined_negative = " ".join(
        filter(
            None, [_theme_negative_fragment, _preset_negative_fragment, _system_negative_fragment]
        )
    )
    _effective_negative: str | None = (
        _combined_negative if _combined_negative and spec.supports_negative_prompt else None
    )

    # --- Validate --strength flags ------------------------------------------ #
    if strength is not None and not (0.0 <= strength <= 1.0):
        raise ImageRequestError("[red]Error: --strength must be between 0.0 and 1.0.[/red]")

    if strength is not None and input_image is None:
        raise ImageRequestError("[red]Error: --strength requires --image / -i <path>.[/red]")

    # --- Validate --image / kind contract ----------------------------------- #
    if spec.kind == "edit" and input_image is None and not is_redux:
        raise ImageRequestError(
            f"[red]Error: --model {model!r} is an image-editing model and requires "
            "--image / -i <path>.[/red]"
        )
    if spec.kind == "t2i" and input_image is not None and strength is None:
        raise ImageRequestError(
            f"[red]Error: --image on text-to-image model {model!r} requires --strength "
            "(img2img mode). Provide --strength 0.0–1.0, or use --model qwen-edit for "
            "full image editing.[/red]"
        )

    # --- Resolve effective generation parameters ---------------------------- #
    effective_steps, effective_guidance, effective_quantize = _resolve_params(
        model, steps, guidance, quantize, config.default_guidance
    )

    req = GenerationRequest(
        prompt=prompt,
        negative_prompt=_effective_negative,
        model=model,
        steps=effective_steps,
        guidance=effective_guidance,
        width=width,
        height=height,
        quantize=effective_quantize,
        seed=seed,
        output_dir=output_dir,
        image_path=input_image,
        image_strength=strength,
        raw_prompt=raw_prompt,
        style_ref_images=list(style_ref) if style_ref else None,
        redux_strength=redux_strength,
        mask_path=str(mask) if mask is not None else None,
        control_image=control_image,
        controlnet_strength=controlnet_strength,
        lora_paths=_theme_lora_paths + _preset_lora_paths,
        lora_scales=_theme_lora_scales + _preset_lora_scales,
        controls=controls,
    )

    # Determine dispatch mode (order mirrors the dispatch chain in cli.py).
    mode: GenerationMode
    if is_redux:
        mode = "redux"
    elif is_fill:
        mode = "fill"
    elif is_kontext:
        mode = "kontext"
    elif is_controlnet:
        mode = "controlnet"
    else:
        mode = "plain"

    return req, mode
