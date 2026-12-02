"""Typer CLI entry point for xgen.

Why: Single entry point keeps the public interface minimal — one command (xgen)
     with sub-commands covering all use cases.
What: Defines the Typer app with image, video, batch, and run sub-commands.
      Each command instantiates the appropriate generator and delegates to it.
      Rich panels render structured output on success.
Test: Use typer.testing.CliRunner to invoke each sub-command's --help; assert
      exit_code == 0 and expected sub-command names appear in the output.
      No model download or real generation is triggered by --help tests.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import click
import typer
from pydantic import ValidationError
from rich import print as rprint
from rich.panel import Panel
from typer.main import get_command

from xgen._mlx_shim import shim as _mlx_shim
from xgen.cli_config import resolve_config, use_config_default
from xgen.config import AppConfig, apply_model_env
from xgen.controls import (
    Aperture,
    CameraAngle,
    CameraComposition,
    CameraLens,
    CameraSize,
    ColorGrade,
    ExposureStyle,
    FilmStock,
    GenerationControls,
    LightingStyle,
    Medium,
    NaturalLight,
    RenderingStyle,
)
from xgen.develop.cli import photo_app
from xgen.dispatch import _dispatch_image
from xgen.generators.image import MFluxImageGenerator
from xgen.generators.video import SimpleFrameVideoGenerator, WanVideoGenerator
from xgen.infographic.cli import infographic_app
from xgen.model_registry import MODEL_REGISTRY, SUPPORTED_MODELS
from xgen.models import GenerationRequest, VideoResult
from xgen.output_guard import OutputDirError, ensure_output_dir_writable
from xgen.personas.cli import personas_app
from xgen.presets.cli import preset_app
from xgen.project.cli import project_app
from xgen.render_lock import render_lock
from xgen.request_builder import ImageRequestError, _resolve_params, build_image_request
from xgen.run_command import (
    DEFAULT_WAN_MAX_RSS,
    CommandResult,
    inject_max_rss,
    needs_max_rss_injection,
    parse_line,
)
from xgen.signal_guard import sigterm_as_keyboard_interrupt
from xgen.styles.cli import style_app
from xgen.themes.cli import theme_app
from xgen.vision.cli import TAG_EPILOG, tag

app = typer.Typer(
    name="xgen",
    help=(
        "Fast image and video generation on Apple Silicon via MFLUX/MLX, run locally. "
        "Optional cloud providers are called only when their API key is set. "
        "No telemetry."
    ),
    epilog=(
        "Full documentation: docs/ (usage.md, models.md, memory.md, video.md, pipeline.md, …)."
    ),
    add_completion=False,
)


def _package_version() -> str:
    """Installed package version; falls back to ``xgen.__version__`` when not installed."""
    from importlib import metadata

    try:
        return metadata.version("xgen")
    except metadata.PackageNotFoundError:
        from xgen import __version__

        return __version__


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(_package_version())
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Top-level options (``--version``); subcommands are registered below."""


# Register the narrative pipeline sub-app (no MLX import; offline-safe).
app.add_typer(project_app, name="project")
# Register the themes sub-app (no MLX import; offline-safe).
app.add_typer(theme_app, name="theme")
# Register the presets sub-app (no MLX import; offline-safe).
app.add_typer(preset_app, name="preset")
# Register the style-template sub-app (no MLX import at --help time).
app.add_typer(style_app, name="style")
# Register the personas sub-app (no MLX import; offline-safe).
app.add_typer(personas_app, name="personas")
# Register the photo develop sub-app (no MLX/rawpy import at --help time).
app.add_typer(photo_app, name="photo")
# Register the infographic sub-app (no httpx/resvg import at --help time;
# content via OpenRouter, rendering local).
app.add_typer(infographic_app, name="infographic")
# Register `tag` (local Lemonade vision model; no httpx/Pillow import at --help time).
app.command("tag", epilog=TAG_EPILOG)(tag)

# Module-level config: reads XGEN_* env vars and optional .env on import.
# NOTE: this instance provides ONLY the Typer parameter DEFAULTS baked into the
# command signatures below — i.e. the values shown in `--help` and used as the
# parse-time placeholder. It is deliberately NOT the config used to *run* a
# command: each command body re-resolves a fresh AppConfig via resolve_config()
# so that XGEN_* env vars set AFTER this module is imported still affect the
# effective defaults (see use_config_default). Keeping the baked defaults here
# preserves `--help` text and offline `--help` speed unchanged.
# apply_model_env exports HF_HOME before any generation call lazily imports
# mflux or huggingface_hub, ensuring cache and auth are resolved from the
# shared path rather than whatever the ambient shell has set.
_config = AppConfig()
apply_model_env(_config)

# Human-readable list of supported model names for use in --help strings.
_MODEL_CHOICES_HELP: str = ", ".join(SUPPORTED_MODELS)


# ---------------------------------------------------------------------------
# Depth-of-field CLI enum (Literal["shallow","deep"] ↔ CLI choice)
# ---------------------------------------------------------------------------


class _DepthOfFieldChoice(StrEnum):
    """CLI-level enum for the depth_of_field option (avoids Literal in Typer).

    Why: Typer cannot directly represent Literal["shallow","deep"] as a CLI
         enum; using StrEnum gives a proper --depth-of-field choice in --help
         while matching the GenerationControls Literal field.
    What: Two members: shallow and deep. Values match the Literal strings.
    Test: _DepthOfFieldChoice.shallow.value == "shallow".
    """

    shallow = "shallow"
    deep = "deep"


def _as_dof_literal(v: _DepthOfFieldChoice | None) -> Literal["shallow", "deep"] | None:
    """Narrow a _DepthOfFieldChoice to the Literal type expected by GenerationControls.

    Why: mypy --strict cannot infer that a StrEnum value is a Literal type.
         This narrow function gives mypy a typed path from _DepthOfFieldChoice
         to Literal["shallow","deep"] with zero runtime overhead.
    What: Returns "shallow" or "deep" string literals, or None.
    Test: _as_dof_literal(_DepthOfFieldChoice.shallow) == "shallow".
         _as_dof_literal(None) is None.
    """
    if v is None:
        return None
    if v is _DepthOfFieldChoice.shallow:
        return "shallow"
    return "deep"


def _build_controls(  # noqa: PLR0913
    shot_size: CameraSize | None,
    camera_angle: CameraAngle | None,
    composition: CameraComposition | None,
    lens: CameraLens | None,
    focal_length_mm: int | None,
    aperture: Aperture | None,
    depth_of_field: _DepthOfFieldChoice | None,
    bokeh: bool | None,
    lighting_style: LightingStyle | None,
    natural_light: NaturalLight | None,
    exposure_style: ExposureStyle | None,
    color_grade: ColorGrade | None,
    film_stock: FilmStock | None,
    medium: Medium | None,
    rendering_style: RenderingStyle | None,
    color_palette: str | None,
) -> GenerationControls | None:
    """Build a GenerationControls from CLI flag values, or return None when empty.

    Why: Centralises controls construction so the image command stays readable —
         all sixteen fields are assembled here and the result is None when no
         controls flags were provided (avoiding an empty is_empty() object).
    What: Constructs GenerationControls with all provided fields. Returns None
         when every field is None (is_empty() == True), otherwise returns the
         populated controls so the generator applies the controls fragment.
    Test: _build_controls with all None returns None.
         _build_controls(shot_size=CameraSize.WS, ...) returns GenerationControls
         with shot_size=CameraSize.WS and is_empty()==False.
    """
    controls = GenerationControls(
        shot_size=shot_size,
        camera_angle=camera_angle,
        composition=composition,
        lens=lens,
        focal_length_mm=focal_length_mm,
        aperture=aperture,
        depth_of_field=_as_dof_literal(depth_of_field),
        bokeh=bokeh,
        lighting_style=lighting_style,
        natural_light=natural_light,
        exposure_style=exposure_style,
        color_grade=color_grade,
        film_stock=film_stock,
        medium=medium,
        rendering_style=rendering_style,
        color_palette=color_palette,
    )
    return None if controls.is_empty() else controls


def _build_effective_config(
    base: AppConfig,
    max_memory: float | None,
    mlx_cache_limit: float | None,
    low_ram: bool,
    max_rss: float | None = None,
    anatomy_guard: bool | None = None,
    anatomy_retries: int | None = None,
) -> AppConfig:
    """Merge CLI flags into a copy of the invocation-time base config.

    Why: CLI flags must override XGEN_* env defaults without mutating the
         base config — model_copy produces an isolated snapshot. The base is the
         freshly resolved AppConfig (resolve_config()) passed by the command
         body, so env vars set after module import are honored.
    What: Builds an update dict with only the provided overrides (max_memory,
          mlx_cache_limit, and max_rss only when not None), always writes
          low_ram, and returns a new AppConfig via base.model_copy(update=...).
          anatomy_guard and anatomy_retries override the env-var defaults when
          provided (non-None).
    Test: Call with max_memory=12, mlx_cache_limit=None, low_ram=True; assert
          returned config has max_memory_gb==12.0, mlx_cache_limit_gb unchanged,
          low_ram==True.  Call with max_rss=20.0; assert max_rss_gb==20.0.
          Call with anatomy_guard=False; assert config.anatomy_guard is False.
    """
    overrides: dict[str, object] = {"low_ram": low_ram}
    if max_memory is not None:
        overrides["max_memory_gb"] = max_memory
    if mlx_cache_limit is not None:
        overrides["mlx_cache_limit_gb"] = mlx_cache_limit
    if max_rss is not None:
        overrides["max_rss_gb"] = max_rss
    if anatomy_guard is not None:
        overrides["anatomy_guard"] = anatomy_guard
    if anatomy_retries is not None:
        overrides["anatomy_retries"] = anatomy_retries
    return base.model_copy(update=overrides)


def _print_mem_report() -> None:
    """Print a Rich summary of MLX peak and active memory after generation.

    Why: Gives users visibility into how much GPU memory the run consumed —
         useful for tuning max_memory_gb and mlx_cache_limit_gb.
    What: Calls shim getters (no-op safely when MLX absent); formats bytes as
          MiB; prints via Rich. Silently skips if getters return None.
    Test: Patch shim getters to return known byte values; call _print_mem_report();
          assert output contains the expected MiB strings.
    """
    try:
        active_raw = _mlx_shim.get_active_memory()
        peak_raw = _mlx_shim.get_peak_memory()
        cache_raw = _mlx_shim.get_cache_memory()
        if active_raw is None:
            rprint("[dim]Memory report unavailable (MLX not present)[/dim]")
            return
        active_mib = int(active_raw) // (1024 * 1024)
        peak_mib = int(peak_raw) // (1024 * 1024)
        cache_mib = int(cache_raw) // (1024 * 1024)
        rprint(
            f"[dim]Memory: active={active_mib} MiB  peak={peak_mib} MiB"
            f"  cache={cache_mib} MiB[/dim]"
        )
    except Exception:  # noqa: BLE001
        rprint("[dim]Memory report unavailable[/dim]")


def _build_video_json_output(
    result: VideoResult,
    *,
    seed: int | None,
    model: str,
    backend: str,
    width: int,
    height: int,
) -> dict[str, object]:
    """Build the JSON output dict for a successful video generation.

    Why: Centralises the JSON schema so both the wan and mflux branches emit
         identical structure under --json, and so tests can verify the schema
         without duplicating field names.
    What: Returns a dict with video_path, prompt, seed, model, backend, frames,
          fps, width, height, and frame_paths (empty list for the wan backend).
    Test: Call with a fake VideoResult; assert all documented keys present and
          frame_paths is a list of strings.
    """
    return {
        "video_path": str(result.path),
        "prompt": result.prompt,
        "seed": seed,
        "model": model,
        "backend": backend,
        "frames": result.num_frames,
        "fps": result.fps,
        "width": width,
        "height": height,
        "frame_paths": [str(p) for p in result.frame_paths],
    }


_IMAGE_EPILOG = """\
Examples:
  xflux image "a red fox in snow" --model zimage-turbo --json
  xflux image "golden hour portrait" --model dev --shot-size MCU --lighting-style three_point --json
  xflux image "poster with large text" --model ideogram --json
"""


@app.command(epilog=_IMAGE_EPILOG)
def image(
    ctx: typer.Context,
    prompt: Annotated[str, typer.Argument(help="Text prompt for the image")],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help=f"Model to use. Supported: {_MODEL_CHOICES_HELP}",
        ),
    ] = _config.default_model,
    input_image: Annotated[
        str | None,
        typer.Option(
            "--image",
            "-i",
            help="Input image path. Required for edit models (qwen-edit). "
            "For text-to-image models, combine with --strength to enable img2img mode.",
        ),
    ] = None,
    strength: Annotated[
        float | None,
        typer.Option(
            "--strength",
            help=(
                "Img2img denoising strength (0.0–1.0). "
                "0.0 = keep source image entirely; 1.0 = full re-render from noise. "
                "Requires --image. Values ≥0.7 produce the most visible change on Flux models. "
                "Only valid for text-to-image models (dev, schnell, zimage-turbo, qwen)."
            ),
        ),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option(
            "--steps",
            "-s",
            help=(
                "Number of diffusion inference steps. More steps = higher quality but slower. "
                "Default: model-specific (e.g. 4 for zimage-turbo, 20 for dev, 28 for ideogram)."
            ),
        ),
    ] = None,
    guidance: Annotated[
        float | None,
        typer.Option(
            "--guidance",
            "-g",
            help=(
                "Classifier-free guidance scale — how strongly the model follows the prompt. "
                "Higher = more faithful but less creative. Default: model-specific "
                "(e.g. 3.5 for dev, 4.0 for qwen; omitted for guidance-free models)."
            ),
        ),
    ] = None,
    width: Annotated[int, typer.Option(help="Output width in pixels")] = _config.default_width,
    height: Annotated[int, typer.Option(help="Output height in pixels")] = _config.default_height,
    quantize: Annotated[
        int | None,
        typer.Option(
            "--quantize", "-q", help="Quantisation bits (4 or 8; default: model-specific)"
        ),
    ] = None,
    seed: Annotated[int | None, typer.Option(help="RNG seed (omit for random)")] = None,
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory")
    ] = _config.get_output_dir("images"),
    max_memory: Annotated[
        float | None,
        typer.Option("--max-memory", help="Hard cap on total MLX memory usage (GB)"),
    ] = None,
    mlx_cache_limit: Annotated[
        float | None,
        typer.Option("--mlx-cache-limit", help="MLX buffer-cache limit (GB)"),
    ] = None,
    low_ram: Annotated[
        bool,
        typer.Option("--low-ram/--no-low-ram", help="Evict model after each generation"),
    ] = _config.low_ram,
    max_rss: Annotated[
        float | None,
        typer.Option("--max-rss", help="Hard cap on process RSS memory (GB); overrides config"),
    ] = None,
    mem_report: Annotated[
        bool, typer.Option("--mem-report", help="Print MLX peak/active memory after generation")
    ] = False,
    raw_prompt: Annotated[
        bool,
        typer.Option(
            "--raw-prompt/--no-raw-prompt",
            help="Bypass per-model prompt formatting and send the prompt verbatim. "
            "By default, Ideogram prompts are wrapped in a structured JSON caption.",
        ),
    ] = False,
    anatomy_guard: Annotated[
        bool,
        typer.Option(
            "--anatomy-guard/--no-anatomy-guard",
            help=(
                "Enable anatomy/quality guard (default: on). "
                "Layer 1: anatomy negative prompts auto-appended for guidance models. "
                "Layer 2: detect anatomical defects and auto-retry with a new seed. "
                "Requires Ollama running locally with a VLM (default: moondream). "
                "Disable for speed when anatomy is not a concern."
            ),
        ),
    ] = _config.anatomy_guard,
    anatomy_retries: Annotated[
        int,
        typer.Option(
            "--anatomy-retries",
            help="Maximum number of extra generation attempts when a defect is detected (default: 3).",
        ),
    ] = _config.anatomy_retries,
    style_ref: Annotated[
        list[str] | None,
        typer.Option(
            "--style-ref",
            help=(
                "Style-reference image path for FLUX Redux conditioning. "
                "Repeat to pass multiple references: --style-ref a.png --style-ref b.png. "
                "Requires --model dev (the only Redux-capable model). "
                "Mutually exclusive with --image / --strength (img2img) — Redux is a "
                "separate mode: the reference guides style/appearance, not denoising."
            ),
        ),
    ] = None,
    redux_strength: Annotated[
        float | None,
        typer.Option(
            "--redux-strength",
            help=(
                "Style-reference embedding strength for FLUX Redux (0.0–1.0). "
                "1.0 = full style influence (default); 0.0 = ignore the reference. "
                "Maps to mflux redux_image_strengths (applied uniformly to every ref). "
                "Only valid with --style-ref. "
                "Note: higher value = stronger style influence (opposite of 'downsampling')."
            ),
        ),
    ] = None,
    control_image: Annotated[
        str | None,
        typer.Option(
            "--control-image",
            help=(
                "Control image path for ControlNet conditioning. "
                "Requires a ControlNet-capable model: dev-controlnet-canny, "
                "schnell-controlnet-canny, or dev-controlnet-upscaler. "
                "Canny edge preprocessing is internal to mflux — no extra setup needed. "
                "Mutually exclusive with --style-ref (Redux)."
            ),
        ),
    ] = None,
    controlnet_strength: Annotated[
        float | None,
        typer.Option(
            "--controlnet-strength",
            help=(
                "ControlNet conditioning strength (0.0–1.0). "
                "1.0 = fully follow the control image edges (default); "
                "0.0 = ignore the control image entirely. "
                "Only valid with --control-image."
            ),
        ),
    ] = None,
    mask: Annotated[
        Path | None,
        typer.Option(
            "--mask",
            help=(
                "Mask image path for FLUX Fill inpainting. "
                "White pixels (1.0) are regenerated; black pixels (0.0) are preserved. "
                "Requires --model dev-fill and --image <source>. "
                "Mutually exclusive with --style-ref (Redux) and --control-image (ControlNet)."
            ),
        ),
    ] = None,
    theme_name: Annotated[
        str | None,
        typer.Option(
            "--theme",
            help=(
                "Apply a named style theme. Resolved from ./themes/<name>/theme.yaml "
                "(project-local) then ~/Library/Application Support/xflux/themes/<name>/"
                "theme.yaml (global). "
                "Precedence: explicit CLI flags WIN over theme overrides (steps, guidance, model). "
                "LoRA paths defined in the theme are applied to generation. "
                "Redux: explicit --style-ref wins; theme redux_reference_images used only "
                "when --style-ref is absent. Style prompt fragment APPENDED to user prompt."
            ),
        ),
    ] = None,
    preset_name: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help=(
                "Apply a named generation preset. Resolved from ./presets/<name>/preset.yaml "
                "(project-local), ~/Library/Application Support/xflux/presets/<name>/"
                "preset.yaml (global), then the package built-in presets. "
                "Precedence: explicit CLI flags WIN over preset overrides (model, steps, guidance, "
                "width, height). Preset beats --theme for numeric params; style fragments "
                "accumulate. A preset may embed a theme name via the 'theme:' field; an explicit "
                "--theme flag beats the preset's embedded theme. "
                "Run 'xgen preset list' to see available presets."
            ),
        ),
    ] = None,
    # ------------------------------------------------------------------
    # Structured visual-style controls (camera / framing)
    # ------------------------------------------------------------------
    shot_size: Annotated[
        CameraSize | None,
        typer.Option(
            "--shot-size",
            metavar="SIZE",
            help="Shot size: EWS WS LS MLS MS MCU CU ECU",
        ),
    ] = None,
    camera_angle: Annotated[
        CameraAngle | None,
        typer.Option(
            "--camera-angle",
            metavar="ANGLE",
            help="Camera angle: eye_level low high dutch birds_eye worms_eye ots",
        ),
    ] = None,
    composition: Annotated[
        CameraComposition | None,
        typer.Option(
            "--composition",
            metavar="COMP",
            help="Composition: rule_of_thirds centered golden frame_in_frame leading_lines",
        ),
    ] = None,
    lens: Annotated[
        CameraLens | None,
        typer.Option(
            "--lens",
            metavar="LENS",
            help="Lens family: ultrawide wide normal short_tele telephoto",
        ),
    ] = None,
    focal_length_mm: Annotated[
        int | None,
        typer.Option(
            "--focal-length-mm",
            help="Explicit focal length in mm (8–1200); overrides --lens family hint",
        ),
    ] = None,
    aperture: Annotated[
        Aperture | None,
        typer.Option(
            "--aperture",
            metavar="FSTOP",
            help="Aperture f-stop: f_1_4 f_2 f_2_8 f_4 f_5_6 f_8 f_11 f_16 f_22",
        ),
    ] = None,
    depth_of_field: Annotated[
        _DepthOfFieldChoice | None,
        typer.Option(
            "--depth-of-field",
            metavar="DOF",
            help="Depth-of-field intent: shallow or deep",
        ),
    ] = None,
    bokeh: Annotated[
        bool | None,
        typer.Option("--bokeh/--no-bokeh", help="Request bokeh background blur"),
    ] = None,
    # ------------------------------------------------------------------
    # Structured visual-style controls (lighting / tone)
    # ------------------------------------------------------------------
    lighting_style: Annotated[
        LightingStyle | None,
        typer.Option(
            "--lighting-style",
            metavar="LIGHT",
            help=(
                "Studio lighting: three_point rembrandt butterfly split "
                "high_key low_key beauty_dish"
            ),
        ),
    ] = None,
    natural_light: Annotated[
        NaturalLight | None,
        typer.Option(
            "--natural-light",
            metavar="NATLIGHT",
            help=(
                "Natural light: golden_hour_backlight golden_hour_frontfill "
                "window_soft overcast harsh_midday blue_hour"
            ),
        ),
    ] = None,
    exposure_style: Annotated[
        ExposureStyle | None,
        typer.Option(
            "--exposure-style",
            metavar="EXPOSURE",
            help=(
                "Exposure intent: high_key low_key overexposed_film "
                "underexposed_noir high_contrast_editorial soft_matte hdr silhouette"
            ),
        ),
    ] = None,
    color_grade: Annotated[
        ColorGrade | None,
        typer.Option(
            "--color-grade",
            metavar="GRADE",
            help=(
                "Color grade: teal_orange faded_matte cross_processed sepia "
                "black_and_white warm cool desaturated vibrant"
            ),
        ),
    ] = None,
    film_stock: Annotated[
        FilmStock | None,
        typer.Option(
            "--film-stock",
            metavar="FILM",
            help=(
                "Film stock: kodak_portra_400 fujifilm_velvia kodak_tri_x "
                "ilford_hp5 kodachrome ektachrome"
            ),
        ),
    ] = None,
    # ------------------------------------------------------------------
    # Structured visual-style controls (illustration)
    # ------------------------------------------------------------------
    medium: Annotated[
        Medium | None,
        typer.Option(
            "--medium",
            metavar="MEDIUM",
            help=("Illustration medium: watercolor oil ink gouache digital vector pastel charcoal"),
        ),
    ] = None,
    rendering_style: Annotated[
        RenderingStyle | None,
        typer.Option(
            "--rendering-style",
            metavar="STYLE",
            help="Rendering style: painterly cel_shaded flat cross_hatched stippled line_art",
        ),
    ] = None,
    color_palette: Annotated[
        str | None,
        typer.Option(
            "--color-palette",
            help=(
                "Free-form color palette description or hex list "
                "(e.g. 'muted earth tones' or '#8B0000, #A0522D'). Passed verbatim."
            ),
        ),
    ] = None,
    # ------------------------------------------------------------------
    # Image system prompt (per-request override of the persisted Settings default)
    # ------------------------------------------------------------------
    system_prompt: Annotated[
        str | None,
        typer.Option(
            "--system-prompt",
            help=(
                "Per-request POSITIVE system-prompt override, appended to the prompt "
                "for any model. Omit to use the persisted Settings default (when "
                "enabled); pass an empty string to disable it for this run."
            ),
        ),
    ] = None,
    system_negative_prompt: Annotated[
        str | None,
        typer.Option(
            "--system-negative-prompt",
            help=(
                "Per-request NEGATIVE system-prompt override, merged into the negative "
                "prompt for guidance models only. Omit to use the persisted Settings "
                "default (when enabled); pass an empty string to disable it for this run."
            ),
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit machine-readable JSON with path, seed, and anatomy guard outcome.",
        ),
    ] = False,
) -> None:
    """Generate a high-quality image using MFLUX. Run `xflux image --help` for all supported models.

    Why: Most generation sessions are single images; this sub-command handles
         the common case with sensible per-model defaults and a clean one-liner UX.
         Img2img mode (--image + --strength) enables partial denoising of a source
         image guided by the prompt — useful for style transfer and iterative edits.
         Redux mode (--style-ref) injects SigLIP image embeddings as joint
         conditioning alongside the text prompt, guiding the style/appearance of
         the output without touching latent denoising (a distinct mode from img2img).
         ControlNet mode (--control-image) conditions generation on edge structure
         (Canny) or upscaler detail via Flux1Controlnet — requires a controlnet model.
    What: Validates --model and the --image / kind combination, resolves effective
          generation parameters from the registry, builds a GenerationRequest,
          delegates to MFluxImageGenerator (or ReduxImageGenerator for --style-ref,
          or ControlnetImageGenerator for --control-image), and prints a Rich panel.
         Flag precedence: --style-ref activates Redux mode exclusively.
         --control-image activates ControlNet mode exclusively.
         --image/--strength is the img2img mode.
         --style-ref and --control-image together → error (mutually exclusive).
    Test: Invoke via CliRunner with a mock generator; assert panel text contains
          "Image generated" and the expected path.  Invoke with unknown --model;
          assert exit_code == 1 and "Supported" appears in output.
          Invoke with --model qwen-edit and no --image; assert exit_code == 1.
          Invoke with --model dev and --image (no --strength); assert exit_code == 1.
          Invoke with --model dev --image <path> --strength 0.8; assert exit_code == 0.
          Invoke with --json; assert output is valid JSON with anatomy_guard key.
          Invoke with --style-ref ref.png --model dev; assert exit_code == 0 (Redux).
          Invoke with --style-ref ref.png --model schnell; assert exit_code == 1.
          Invoke with --style-ref ref.png --image src.png; assert exit_code == 1.
          Invoke with --control-image edge.png --model dev-controlnet-canny; exit 0.
          Invoke with --control-image edge.png --model dev; exit 1 (not controlnet).
          Invoke with --controlnet-strength 0.8 (no --control-image); exit 1.
          Invoke with --style-ref ref.png --control-image edge.png; exit 1.
    """
    # --- Bridge CLI ParameterSource to explicit_* booleans ------------------ #
    # build_image_request() uses plain booleans for precedence decisions.
    # cli.py is the only place that has access to Click's ParameterSource.
    explicit_model = ctx.get_parameter_source("model") != click.core.ParameterSource.DEFAULT
    explicit_steps = ctx.get_parameter_source("steps") != click.core.ParameterSource.DEFAULT
    explicit_guidance = ctx.get_parameter_source("guidance") != click.core.ParameterSource.DEFAULT
    explicit_theme = ctx.get_parameter_source("theme_name") != click.core.ParameterSource.DEFAULT
    explicit_width = ctx.get_parameter_source("width") != click.core.ParameterSource.DEFAULT
    explicit_height = ctx.get_parameter_source("height") != click.core.ParameterSource.DEFAULT

    # Resolve config at invocation time so XGEN_* env vars set after this module
    # was imported affect the effective defaults. For every parameter whose baked
    # default came from config, substitute the freshly-resolved value ONLY when
    # the user did not pass the flag (use_config_default). With env unchanged
    # from import, these are identical to the baked defaults.
    cfg = resolve_config()
    model = use_config_default(ctx, "model", model, cfg.default_model)
    width = use_config_default(ctx, "width", width, cfg.default_width)
    height = use_config_default(ctx, "height", height, cfg.default_height)
    output_dir = use_config_default(ctx, "output_dir", output_dir, cfg.get_output_dir("images"))
    low_ram = use_config_default(ctx, "low_ram", low_ram, cfg.low_ram)
    anatomy_guard = use_config_default(ctx, "anatomy_guard", anatomy_guard, cfg.anatomy_guard)
    anatomy_retries = use_config_default(
        ctx, "anatomy_retries", anatomy_retries, cfg.anatomy_retries
    )

    effective_config = _build_effective_config(
        cfg,
        max_memory,
        mlx_cache_limit,
        low_ram,
        max_rss,
        anatomy_guard=anatomy_guard,
        anatomy_retries=anatomy_retries,
    )

    # Assemble structured controls from the control flags (None when none provided).
    controls = _build_controls(
        shot_size=shot_size,
        camera_angle=camera_angle,
        composition=composition,
        lens=lens,
        focal_length_mm=focal_length_mm,
        aperture=aperture,
        depth_of_field=depth_of_field,
        bokeh=bokeh,
        lighting_style=lighting_style,
        natural_light=natural_light,
        exposure_style=exposure_style,
        color_grade=color_grade,
        film_stock=film_stock,
        medium=medium,
        rendering_style=rendering_style,
        color_palette=color_palette,
    )

    try:
        req, mode = build_image_request(
            prompt=prompt,
            model=model,
            input_image=input_image,
            strength=strength,
            steps=steps,
            guidance=guidance,
            width=width,
            height=height,
            quantize=quantize,
            seed=seed,
            output_dir=output_dir,
            raw_prompt=raw_prompt,
            style_ref=style_ref,
            redux_strength=redux_strength,
            control_image=control_image,
            controlnet_strength=controlnet_strength,
            mask=mask,
            theme_name=theme_name,
            preset_name=preset_name,
            config=effective_config,
            explicit_model=explicit_model,
            explicit_steps=explicit_steps,
            explicit_guidance=explicit_guidance,
            explicit_theme=explicit_theme,
            explicit_width=explicit_width,
            explicit_height=explicit_height,
            on_warning=rprint,
            controls=controls,
            system_prompt=system_prompt,
            system_negative_prompt=system_negative_prompt,
        )
    except ImageRequestError as e:
        rprint(e.rich_message)
        raise typer.Exit(code=e.exit_code)

    try:
        result = _dispatch_image(req, mode, effective_config)
    except OutputDirError as e:
        rprint(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1)

    if json_output:
        out: dict[str, object] = {
            "path": str(result.path),
            "prompt": result.prompt,
            "seed": result.seed,
            "model": result.model,
            "steps": result.steps,
            "guidance": result.guidance,
            "width": result.width,
            "height": result.height,
            "anatomy_guard": result.anatomy_guard,
        }
        print(json.dumps(out, indent=2))
    else:
        guard_note = ""
        if result.anatomy_guard:
            verdict = result.anatomy_guard.get("verdict", "")
            retries = result.anatomy_guard.get("retries_used", 0)
            if verdict == "clean" and retries:
                guard_note = f"\nGuard: clean after {retries} retr{'y' if retries == 1 else 'ies'}"
            elif verdict == "flagged":
                guard_note = f"\nGuard: [yellow]flagged[/yellow] after {retries} retries"
            elif verdict == "skipped-no-detector":
                guard_note = "\nGuard: [dim]detector unavailable (skipped)[/dim]"
            elif verdict == "clean":
                guard_note = "\nGuard: [green]clean[/green]"
        rprint(
            Panel.fit(
                f"[green]Image generated[/green]\n"
                f"Path:  {result.path}\n"
                f"Seed:  {result.seed} | {result.width}x{result.height} | {result.steps} steps"
                f"{guard_note}",
                title="xgen image",
            )
        )

    if mem_report:
        _print_mem_report()


_VIDEO_EPILOG = """\
Examples:
  xflux video "aurora borealis time-lapse" --model zimage-turbo --frames 16 --fps 12 --json
  xflux video "ocean waves at sunset" --backend wan --width 832 --height 480 --tiling --json
  xflux video "scene comes alive" --backend wan --image /path/to/photo.jpg --json
"""


@app.command(epilog=_VIDEO_EPILOG)
def video(
    ctx: typer.Context,
    prompt: Annotated[str, typer.Argument(help="Text prompt for the video")],
    backend: Annotated[
        str, typer.Option("--backend", "-b", help="mflux (keyframes) or wan (Wan2.1 1.3B)")
    ] = "mflux",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help=f"Image model for keyframes (mflux backend). Supported: {_MODEL_CHOICES_HELP}. "
            "Default: zimage-turbo (fast, guidance-free).",
        ),
    ] = "zimage-turbo",
    steps: Annotated[
        int | None,
        typer.Option(
            "--steps",
            "-s",
            help=(
                "Inference steps. mflux: per-keyframe steps (model-specific default). "
                "Wan: diffusion denoising steps passed as --steps to mlx-video "
                "(omit to use model config.json default, typically 50)."
            ),
        ),
    ] = None,
    frames: Annotated[
        int | None,
        typer.Option(
            "--frames",
            help=(
                "Number of frames to generate. "
                "mflux: keyframe count (default 16). "
                "Wan: passed as --num-frames; must be 4n+1 (default 81, e.g. 41, 21, 17, 9)."
            ),
        ),
    ] = None,
    fps: Annotated[
        int,
        typer.Option("--fps", help="Frames per second for the assembled MP4 (mflux backend)"),
    ] = _config.video_fps,
    width: Annotated[
        int | None,
        typer.Option(
            help=(
                "Frame width in pixels. "
                "mflux default: 1152. "
                "Wan default: 480 (safe; >=832 can hit Metal GPU timeout)."
            )
        ),
    ] = None,
    height: Annotated[
        int | None,
        typer.Option(
            help=(
                "Frame height in pixels. "
                "mflux default: 1536. "
                "Wan default: 272 (safe; >=480 at width>=832 can hit Metal GPU timeout)."
            )
        ),
    ] = None,
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory")
    ] = _config.get_output_dir("videos"),
    image_path: Annotated[
        str | None,
        typer.Option(
            "--image",
            "-i",
            help=(
                "Source image for image-to-video (I2V). wan backend only: forwards "
                "--image to mlx_video. Raises an error with --backend mflux (keyframe "
                "backend has no I2V path)."
            ),
        ),
    ] = None,
    tiling: Annotated[
        bool,
        typer.Option(
            "--tiling/--no-tiling",
            help=(
                "Enable VAE spatial tiling (--tiling spatial) for the Wan backend. "
                "Reduces peak memory during VAE decode — recommended for resolutions "
                "≥832×480. Combine with --no-compile to avoid the Metal GPU "
                "command-buffer timeout at high resolution. Default: off (Wan uses "
                "its own auto-tiling heuristic)."
            ),
        ),
    ] = False,
    no_compile: Annotated[
        bool,
        typer.Option(
            "--no-compile/--compile",
            help=(
                "Disable mx.compile on the Wan denoiser models (--no-compile). "
                "Smaller uncompiled kernels avoid the Metal GPU command-buffer "
                "timeout that occurs at ≥832×480 under compiled kernels. "
                "Combine with --tiling for reliable high-res Wan generation. "
                "Default: compile ON (keep full speed at safe resolutions)."
            ),
        ),
    ] = False,
    max_memory: Annotated[
        float | None,
        typer.Option("--max-memory", help="Hard cap on total MLX memory usage (GB)"),
    ] = None,
    mlx_cache_limit: Annotated[
        float | None,
        typer.Option("--mlx-cache-limit", help="MLX buffer-cache limit (GB)"),
    ] = None,
    low_ram: Annotated[
        bool,
        typer.Option("--low-ram/--no-low-ram", help="Evict model after each generation"),
    ] = _config.low_ram,
    max_rss: Annotated[
        float | None,
        typer.Option("--max-rss", help="Hard cap on process RSS memory (GB); overrides config"),
    ] = None,
    mem_report: Annotated[
        bool, typer.Option("--mem-report", help="Print MLX peak/active memory after generation")
    ] = False,
    seed: Annotated[
        int | None,
        typer.Option(
            help=(
                "Base seed for the mflux keyframe backend. Per-keyframe seeds are derived from "
                "this value (base + i*11) to create subtle motion variety. "
                "Omit for a random base seed."
            ),
        ),
    ] = None,
    raw_prompt: Annotated[
        bool,
        typer.Option(
            "--raw-prompt/--no-raw-prompt",
            help="Bypass per-model prompt formatting for keyframes and send the prompt verbatim.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "Emit machine-readable JSON with video_path, seed, model, backend, "
                "prompt, frames, fps, width, height, and frame_paths."
            ),
        ),
    ] = False,
) -> None:
    """Generate video via keyframe assembly (mflux) or Wan2.1 1.3B (wan backend).

    Why: Two backends cover the common scenarios: quick keyframe video from the
         image model (mflux) and high-quality text/image-to-video (wan).
    What: Routes to SimpleFrameVideoGenerator (mflux) or WanVideoGenerator (wan)
          based on --backend, then prints a Rich panel with path and frame info.
          The mflux backend generates --frames keyframes at --fps and assembles
          them with ffmpeg into an MP4.  The default model (zimage-turbo) is fast
          and guidance-free, making it efficient for 16-frame keyframe sequences.
          --seed sets the base seed from which per-keyframe seeds are derived
          (base + i*11); omit for a random base seed.
          The Wan backend produces 16 fps output.  Use --frames (default 81,
          must be 4n+1) and --steps to control cost.  NOTE: --mem-report does
          not apply to the Wan subprocess backend.
          Safe Wan resolution: 480x272 (default).  Resolutions >=832x480 can
          hit a Metal GPU command-buffer timeout on M-series chips; use
          --tiling --no-compile together as the recommended recipe to work around
          this at higher resolutions (PENDING live-test confirmation).
          --image / -i enables image-to-video (I2V) for the wan backend; raises
          a clear error with --backend mflux (no I2V path in keyframe backend).
    Test: Invoke via CliRunner with --help; assert --backend, --seed, --tiling,
          --no-compile, and --image appear in output.
          Full generation test is @pytest.mark.integration.
    """
    # Resolve config at invocation time so XGEN_* env vars set after this module
    # was imported affect the effective defaults (fps, output dir, low_ram, and
    # the in-body width/height/frame/guidance fallbacks below).
    cfg = resolve_config()
    fps = use_config_default(ctx, "fps", fps, cfg.video_fps)
    output_dir = use_config_default(ctx, "output_dir", output_dir, cfg.get_output_dir("videos"))
    low_ram = use_config_default(ctx, "low_ram", low_ram, cfg.low_ram)

    effective_config = _build_effective_config(cfg, max_memory, mlx_cache_limit, low_ram, max_rss)

    # Fail fast (issue #111) if the output volume is unmounted or read-only, before
    # loading any model or launching the Wan subprocess.
    try:
        ensure_output_dir_writable(output_dir)
    except OutputDirError as e:
        rprint(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1)

    # Resolve backend-specific width/height defaults, then enforce even dimensions.
    # libx264 (mflux) requires even dimensions; Wan also benefits from this guard.
    _is_wan = backend.lower() == "wan"
    resolved_width: int = width if width is not None else (480 if _is_wan else cfg.default_width)
    resolved_height: int = (
        height if height is not None else (272 if _is_wan else cfg.default_height)
    )
    resolved_width = (resolved_width // 2) * 2
    resolved_height = (resolved_height // 2) * 2

    # Resolve frame count: mflux default 16; Wan default 81 (must be 4n+1).
    effective_frames: int = (
        frames if frames is not None else (81 if _is_wan else cfg.video_num_frames)
    )

    # Acquire the machine-global render lock BEFORE loading the model (or
    # launching the Wan subprocess) so a concurrent second invocation blocks
    # at startup and never loads its own model weights into GPU memory.
    # sigterm_as_keyboard_interrupt() ensures a SIGTERM (e.g. from a process
    # supervisor or `kill`) raises KeyboardInterrupt instead of terminating
    # immediately, so the Wan subprocess's finally-based teardown (see
    # generators/video.py generate()) always gets a chance to run.
    with sigterm_as_keyboard_interrupt(), render_lock(effective_config):
        if _is_wan:
            # Fast-fail: check that the mlx-video venv is configured before doing
            # anything else.  Attempting to run a non-existent venv Python would
            # either hang waiting for a module import or fail with an opaque error.
            wan_python = effective_config.wan_python_venv
            if not os.path.exists(wan_python):
                raise RuntimeError(
                    f"--backend wan: the mlx-video venv Python was not found at {wan_python!r}.\n"
                    "Set XGEN_WAN_PYTHON_VENV to an existing Python 3.12 interpreter that\n"
                    "has mlx-video installed, or set up the wan venv:\n"
                    "  1. uv venv /path/to/.venv-wan --python 3.12\n"
                    "  2. /path/to/.venv-wan/bin/pip install git+https://github.com/Blaizzy/mlx-video.git\n"
                    "  3. Download Wan MLX weights to XGEN_WAN_MODEL_DIR.\n"
                    "See docs/video.md for full setup instructions."
                )
            video_gen: SimpleFrameVideoGenerator | WanVideoGenerator = WanVideoGenerator(
                model_dir=effective_config.wan_model_dir,
                i2v_model_dir=effective_config.wan_i2v_model_dir,
                wan_python=wan_python,
                num_frames=effective_frames,
                steps=steps,
                tiling=tiling,
                no_compile=no_compile,
                config=effective_config,  # for subprocess RSS watchdog (--max-rss)
            )

            # Wan backend path (model / step resolution is Wan-internal).
            # Width and height ARE forwarded so --width / --height take effect; the Wan
            # subprocess aligns them to the model's patch×stride grid automatically.
            wan_req = GenerationRequest(
                prompt=prompt,
                model=model,
                seed=seed,
                output_dir=output_dir,
                image_path=image_path,
                width=resolved_width,
                height=resolved_height,
            )
            wan_result = video_gen.generate(wan_req)

            if json_output:
                print(
                    json.dumps(
                        _build_video_json_output(
                            wan_result,
                            seed=seed,
                            model=model,
                            backend=backend,
                            width=resolved_width,
                            height=resolved_height,
                        ),
                        indent=2,
                    )
                )
            else:
                rprint(
                    Panel.fit(
                        f"[green]Video generated[/green]\n"
                        f"Path:   {wan_result.path}\n"
                        f"Frames: {wan_result.num_frames} @ {wan_result.fps}fps",
                        title="xgen video (Wan2.1 1.3B)",
                    )
                )
                if mem_report:
                    rprint(
                        "[dim]Note: MLX memory telemetry is not available "
                        "for the Wan subprocess backend.[/dim]"
                    )

        else:
            # mflux keyframe backend — validate model and resolve per-model defaults.
            # I2V is not supported by the keyframe backend; raise a clear error rather
            # than silently ignoring --image or producing a confusing mflux error.
            if image_path is not None:
                rprint(
                    "[red]Error: --image / -i is only supported with --backend wan.[/red]\n"
                    "The mflux keyframe backend has no image-to-video (I2V) path.\n"
                    "Use --backend wan --image <path> for image-to-video generation."
                )
                raise typer.Exit(code=1)
            if model not in MODEL_REGISTRY:
                rprint(
                    f"[red]Error: unknown --model {model!r}.[/red]\n"
                    f"Supported models: {_MODEL_CHOICES_HELP}"
                )
                raise typer.Exit(code=1)
            effective_steps, effective_guidance, effective_quantize = _resolve_params(
                model,
                steps,
                guidance=None,
                quantize=None,
                default_guidance=cfg.default_guidance,
            )
            video_gen = SimpleFrameVideoGenerator(
                num_frames=effective_frames,
                fps=fps,
                config=effective_config,
            )
            mflux_req = GenerationRequest(
                prompt=prompt,
                model=model,
                steps=effective_steps,
                guidance=effective_guidance,
                quantize=effective_quantize,
                width=resolved_width,
                height=resolved_height,
                seed=seed,
                output_dir=output_dir,
                image_path=image_path,
                raw_prompt=raw_prompt,
            )
            mflux_result = video_gen.generate(mflux_req)
            if json_output:
                print(
                    json.dumps(
                        _build_video_json_output(
                            mflux_result,
                            seed=seed,
                            model=model,
                            backend=backend,
                            width=resolved_width,
                            height=resolved_height,
                        ),
                        indent=2,
                    )
                )
            else:
                rprint(
                    Panel.fit(
                        f"[green]Video generated[/green]\n"
                        f"Path:   {mflux_result.path}\n"
                        f"Frames: {mflux_result.num_frames} @ {mflux_result.fps}fps",
                        title="xgen video (mflux keyframes)",
                    )
                )
                if mem_report:
                    _print_mem_report()


_VIDEO_EXTEND_EPILOG = """\
Examples:
  xflux video-extend clip.mp4 --json
  xflux video-extend clip.mp4 --prompt "the camera slowly pushes in" --frames 41
  xflux video-extend clip.mp4 --seed 7 --width 832 --height 480 -o ./out
"""


@app.command("video-extend", epilog=_VIDEO_EXTEND_EPILOG)
def video_extend(
    source: Annotated[
        Path,
        typer.Argument(help="Path to the video (MP4/MOV/…) to extend"),
    ],
    prompt: Annotated[
        str | None,
        typer.Option(
            "--prompt",
            "-p",
            help=(
                "Continuation prompt for the new clip. When given, skips the "
                "OpenRouter vision captioning step. Omit to auto-describe the "
                "last frame with a vision model (requires OPENROUTER_API_KEY)."
            ),
        ),
    ] = None,
    frames: Annotated[
        int | None,
        typer.Option("--frames", help="Wan I2V frame count for the new clip (default 81; 4n+1)."),
    ] = None,
    fps: Annotated[
        int | None,
        typer.Option("--fps", help="Output FPS override (Wan uses 16 natively)."),
    ] = None,
    width: Annotated[
        int | None,
        typer.Option("--width", help="New-clip width in px (default: source dimensions)."),
    ] = None,
    height: Annotated[
        int | None,
        typer.Option("--height", help="New-clip height in px (default: source dimensions)."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Base seed for the continuation clip (omit for random)."),
    ] = None,
    vision_model: Annotated[
        str | None,
        typer.Option(
            "--vision-model",
            help=(
                "OpenRouter vision model slug for last-frame captioning "
                "(default: config.video_extend_vision_model). Ignored with --prompt."
            ),
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--output",
            help="Output directory (default: dated videos dir under XGEN_OUTPUT_DIR).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "Emit machine-readable JSON: path, source, description, "
                "prompt_provided, vision_model, seed, num_frames, fps, width, height."
            ),
        ),
    ] = False,
) -> None:
    """Extend a video with one AI-generated I2V clip that continues from its last frame.

    Why: Wraps run_video_extend() — the single typed entry point for the
         video-extend pipeline (extract last frame → describe → Wan I2V clip →
         concatenate) — behind a CLI ergonomic for humans and agents. Running it
         again on the produced file extends the video further. Heavy imports
         (ffmpeg subprocess, OpenRouter/httpx, Wan/mlx) stay lazy — this
         command's body imports the pipeline only when actually invoked, so
         `--help` works offline.
    What: Validates `source` exists up front (a missing file fails in
          milliseconds, not after a model load), builds a VideoExtendSpec from
          the flags, calls run_video_extend(spec, config), then prints a Rich
          panel or, with --json, the VideoExtendResult's JSON. --prompt supplies
          the continuation prompt directly and skips vision captioning; omitting
          it captions the last frame via OpenRouter (needs OPENROUTER_API_KEY).
          Continuation-clip generation needs the Wan venv configured (see
          docs/video.md); its errors surface as a red message and exit code 1,
          never a raw traceback.
    Test: See tests/test_video_extend_cli.py — `--help` works offline; flag
          parsing produces the expected VideoExtendSpec (run_video_extend
          monkeypatched); --json emits the stable JSON shape; a missing source
          exits 1.
    """
    from xgen.infographic.client import OpenRouterError  # noqa: PLC0415 — lazy; offline-safe
    from xgen.video_extend.pipeline import (  # noqa: PLC0415 — lazy; keeps ffmpeg/Wan out of --help
        VideoExtendSpec,
        run_video_extend,
    )

    if not source.exists():
        rprint(f"[red]File not found:[/red] {source}")
        raise typer.Exit(code=1)

    try:
        spec = VideoExtendSpec(
            source=source,
            prompt=prompt,
            frames=frames,
            fps=fps,
            seed=seed,
            width=width,
            height=height,
            vision_model=vision_model,
            output_dir=output_dir,
        )
    except (ValueError, ValidationError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        result = run_video_extend(spec, resolve_config())
    except (OpenRouterError, RuntimeError, OSError, ValueError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
        return

    lines = [
        "[green]Video extended[/green]",
        f"Source:      {result.source}",
        f"Prompt:      {result.description}",
        f"Vision model: {result.vision_model or '(prompt supplied)'}",
        f"Clip:        {result.num_frames} frames @ {result.fps}fps",
        f"Path:        {result.path}",
    ]
    rprint(Panel.fit("\n".join(lines), title="xgen video-extend"))


_BATCH_EPILOG = """\
Examples:
  xflux batch prompts.txt --json
  xflux batch prompts.txt --model dev --output /path/to/dir --json
"""


@app.command(epilog=_BATCH_EPILOG)
def batch(
    ctx: typer.Context,
    prompts_file: Annotated[
        Path,
        typer.Argument(help="Text file with one prompt per line"),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help=f"Model to use for all prompts. Supported: {_MODEL_CHOICES_HELP}",
        ),
    ] = _config.default_model,
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory")
    ] = _config.get_output_dir("batch"),
    max_memory: Annotated[
        float | None,
        typer.Option("--max-memory", help="Hard cap on total MLX memory usage (GB)"),
    ] = None,
    mlx_cache_limit: Annotated[
        float | None,
        typer.Option("--mlx-cache-limit", help="MLX buffer-cache limit (GB)"),
    ] = None,
    low_ram: Annotated[
        bool,
        typer.Option("--low-ram/--no-low-ram", help="Evict model after each generation"),
    ] = _config.low_ram,
    max_rss: Annotated[
        float | None,
        typer.Option("--max-rss", help="Hard cap on process RSS memory (GB); overrides config"),
    ] = None,
    mem_report: Annotated[
        bool, typer.Option("--mem-report", help="Print MLX peak/active memory after batch")
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "Emit a JSON array of per-prompt results: "
                "[{prompt, path, seed, model}, ...]. One entry per successful generation."
            ),
        ),
    ] = False,
) -> None:
    """Batch-generate images from a file of prompts (one per line).

    Why: Iterating over many prompt variations is a core workflow; batch handles
         it in one command rather than requiring a shell loop.
    What: Reads prompts_file, strips blank lines, and generates one image per
          prompt using MFluxImageGenerator, printing a progress counter.
    Test: Write a temp file with two prompts; invoke via CliRunner with mocked
          generator; assert output contains "2/2" and "Batch complete".
    """
    if not prompts_file.exists():
        rprint(f"[red]File not found:[/red] {prompts_file}")
        raise typer.Exit(code=1)

    prompts = [p.strip() for p in prompts_file.read_text().splitlines() if p.strip()]

    if not prompts:
        rprint("[yellow]No prompts found in file.[/yellow]")
        raise typer.Exit(code=0)

    # Resolve config at invocation time so XGEN_* env vars set after this module
    # was imported affect the effective model / output dir / low_ram defaults.
    cfg = resolve_config()
    model = use_config_default(ctx, "model", model, cfg.default_model)
    output_dir = use_config_default(ctx, "output_dir", output_dir, cfg.get_output_dir("batch"))
    low_ram = use_config_default(ctx, "low_ram", low_ram, cfg.low_ram)

    effective_config = _build_effective_config(cfg, max_memory, mlx_cache_limit, low_ram, max_rss)

    # Fail fast (issue #111) if the output volume is unmounted or read-only, before
    # loading the model — otherwise every prompt in the batch silently no-ops.
    try:
        ensure_output_dir_writable(output_dir)
    except OutputDirError as e:
        rprint(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1)

    # Acquire the machine-global render lock BEFORE loading the model so a
    # concurrent second invocation blocks at startup (never loads its own model).
    # Hold the lock for the entire batch — all prompts share one model session.
    batch_results: list[dict[str, object]] = []
    with render_lock(effective_config):
        gen = MFluxImageGenerator(config=effective_config)

        for i, p in enumerate(prompts, 1):
            if not json_output:
                rprint(f"[cyan]{i}/{len(prompts)}[/cyan] {p[:80]}…")
            req = GenerationRequest(prompt=p, model=model, output_dir=output_dir)
            res = gen.generate(req)
            batch_results.append(
                {
                    "prompt": res.prompt,
                    "path": str(res.path),
                    "seed": res.seed,
                    "model": res.model,
                }
            )
            if not json_output:
                rprint(f"  -> {res.path}")

    if json_output:
        print(json.dumps(batch_results, indent=2))
    else:
        rprint("[bold green]Batch complete.[/bold green]")
        if mem_report:
            _print_mem_report()


# ---------------------------------------------------------------------------
# run — command-file executor
# ---------------------------------------------------------------------------


def _invoke_in_process(args: list[str]) -> int:
    """Invoke the xgen Click app in-process and return the exit code.

    Why: In-process invocation preserves the MLX model cache between commands,
         avoiding repeated model loads that cost tens of seconds each. It also
         keeps memory guards active for the whole session.
    What: Retrieves the underlying Click command from the Typer app, calls it
         with standalone_mode=False (so Click does not call sys.exit), and
         normalises any exception to an integer exit code. 0 == success.
    Test: Mock this function in tests to avoid any real model generation.
         To test the in-process path directly, pass ["--help"] and assert 0.
    """
    click_app = get_command(app)
    try:
        click_app.main(args=args, standalone_mode=False, prog_name="xgen")
        return 0
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code)
    except click.exceptions.Exit as exc:
        return int(exc.exit_code)
    except click.exceptions.Abort:
        return 130
    except Exception as exc:
        rprint(f"[red]Unexpected error:[/red] {exc}")
        return 1


_RUN_EPILOG = """\
Examples:
  xflux run commands.txt --dry-run
  xflux run commands.txt --json
  xflux run commands.txt --continue-on-error
"""


@app.command(epilog=_RUN_EPILOG)
def run(
    command_file: Annotated[
        Path,
        typer.Argument(help="Text file of xgen/xflux command lines (one per line)"),
    ],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Parse and print normalised commands without executing anything",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit a machine-readable JSON array of per-line results"),
    ] = False,
    continue_on_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-error/--stop-on-error",
            help="Continue executing commands after a failure (default: stop on first failure)",
        ),
    ] = False,
    max_rss: Annotated[
        float,
        typer.Option(
            "--max-rss",
            help=(
                "Default --max-rss (GB) auto-injected into wan commands that omit it. "
                f"Default: {DEFAULT_WAN_MAX_RSS}"
            ),
        ),
    ] = DEFAULT_WAN_MAX_RSS,
) -> None:
    """Execute a file of xgen/xflux command lines sequentially.

    Why: Users (and LLMs like Grok) generate text files of generation commands
         that need to run in sequence while reusing the in-process MLX model
         cache across lines — a major speedup vs separate subprocesses.
    What: Reads COMMAND_FILE; skips blank lines and '#' comments. Each command
         line is normalised (prefix-stripped from xflux/uv/python invocation
         forms) and executed in-process via the existing Typer app. For any
         wan-backend line missing --max-rss, the flag is auto-injected (default
         70 GB) and logged. Always sequential — never concurrent.
         Exit code is non-zero if any command failed (unless --continue-on-error).
    Test: Invoke via CliRunner with a temp file and a mock _invoke_in_process;
         assert dry_run prints commands without calling the invoker; assert
         --json output is valid JSON with the expected shape; assert stop-on-error
         behaviour halts after the first failure.
    """
    if not command_file.exists():
        rprint(f"[red]File not found:[/red] {command_file}")
        raise typer.Exit(code=1)

    raw_lines = command_file.read_text(encoding="utf-8").splitlines()

    results: list[CommandResult] = []
    any_failed = False

    # Acquire the machine-global render lock BEFORE executing any command in
    # this batch file and hold it for the ENTIRE batch. In-process invocations
    # share the MLX model cache, so the whole file is one GPU session. A second
    # `xgen run` invocation will queue here and never load its own model until
    # this entire batch finishes.
    with render_lock(resolve_config()):
        for line_no, raw in enumerate(raw_lines, start=1):
            stripped = raw.strip()

            # --- Skip blank / comment lines -------------------------------- #
            if not stripped or stripped.startswith("#"):
                continue

            # --- Parse and normalise --------------------------------------- #
            normalised = parse_line(raw)
            if normalised is None:
                # Unparseable (e.g. malformed quoting) — log and skip.
                if not json_output:
                    rprint(
                        f"[yellow]Line {line_no}: could not parse — skipping[/yellow]  {stripped}"
                    )
                results.append(
                    CommandResult(
                        line_no=line_no,
                        raw=raw,
                        normalised_args=[],
                        status="skipped",
                        error="could not parse line",
                    )
                )
                continue

            # --- Auto-inject --max-rss for wan commands ------------------- #
            injected = False
            if needs_max_rss_injection(normalised):
                normalised = inject_max_rss(normalised, max_rss)
                injected = True
                if not json_output:
                    rprint(
                        f"[dim]Line {line_no}: --backend wan without --max-rss; "
                        f"injecting --max-rss {max_rss}[/dim]"
                    )

            # --- Dry-run mode --------------------------------------------- #
            if dry_run:
                display = " ".join(normalised)
                inj_note = f"  [injected --max-rss {max_rss}]" if injected else ""
                if not json_output:
                    rprint(f"[cyan]Line {line_no}[/cyan] (dry-run){inj_note}: {display}")
                results.append(
                    CommandResult(
                        line_no=line_no,
                        raw=raw,
                        normalised_args=normalised,
                        status="dry-run",
                    )
                )
                continue

            # --- Execute in-process --------------------------------------- #
            if not json_output:
                rprint(f"[cyan]>> Line {line_no}:[/cyan] {' '.join(normalised)}")

            t0 = time.monotonic()

            # Capture stdout so we can attempt to extract output paths for --json.
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                exit_code = _invoke_in_process(normalised)

            elapsed = time.monotonic() - t0
            captured = stdout_buf.getvalue()

            # Print captured output to real stdout (Rich already went there via
            # its own console; only plain print() text lands in the buffer).
            if captured and not json_output:
                print(captured, end="")

            # Best-effort extraction of output paths from Rich panel text.
            output_paths: list[str] = []
            for out_line in captured.splitlines():
                for prefix in ("Path:", "Path: "):
                    if prefix in out_line:
                        candidate = out_line.split(prefix, 1)[-1].strip()
                        if candidate:
                            output_paths.append(candidate)
                        break

            if exit_code == 0:
                status = "ok"
                error: str | None = None
                if not json_output:
                    rprint(f"  [green]ok[/green] ({elapsed:.1f}s)")
            else:
                status = "failed"
                error = f"exit code {exit_code}"
                any_failed = True
                if not json_output:
                    rprint(f"  [red]FAILED[/red] (exit {exit_code}, {elapsed:.1f}s)")

            results.append(
                CommandResult(
                    line_no=line_no,
                    raw=raw,
                    normalised_args=normalised,
                    status=status,
                    output_paths=output_paths,
                    error=error,
                    elapsed_s=elapsed,
                )
            )

            if status == "failed" and not continue_on_error:
                if not json_output:
                    rprint(
                        "[red]Stopping on first failure "
                        "(use --continue-on-error to keep going).[/red]"
                    )
                break

    # --- Final output (outside lock — just printing) ----------------------- #
    if json_output:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    elif not dry_run:
        n_ok = sum(1 for r in results if r.status == "ok")
        n_fail = sum(1 for r in results if r.status == "failed")
        n_skip = sum(1 for r in results if r.status == "skipped")
        rprint(f"\n[bold]Run complete:[/bold] {n_ok} ok, {n_fail} failed, {n_skip} skipped")

    if any_failed:
        raise typer.Exit(code=1)


@app.command()
def serve(
    ctx: typer.Context,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for the REST API server"),
    ] = _config.api_host,
    port: Annotated[
        int,
        typer.Option("--port", help="Bind port for the REST API server"),
    ] = _config.api_port,
    reload: Annotated[
        bool,
        typer.Option(
            "--reload/--no-reload",
            help="Enable auto-reload on code changes (for development only)",
        ),
    ] = False,
    lightbox: Annotated[
        bool,
        typer.Option(
            "--lightbox/--no-lightbox",
            help=(
                "Mount the Lightbox image-review UI at / alongside the REST API. "
                "Rooted at --lightbox-root (or XGEN_OUTPUT_DIR when not set). "
                "Disable with --no-lightbox."
            ),
        ),
    ] = True,
    lightbox_root: Annotated[
        Path | None,
        typer.Option(
            "--lightbox-root",
            help=(
                "Override the browse root for the mounted Lightbox UI. "
                "Defaults to XGEN_OUTPUT_DIR when not set."
            ),
        ),
    ] = None,
    low_ram: Annotated[
        bool,
        typer.Option(
            "--low-ram/--no-low-ram",
            help=(
                "Cap the MLX buffer cache (~2 GB) during generation and explicitly "
                "drop the per-job generator's cache afterward (default: on). NOTE: "
                "the render lock always clears the MLX/GPU cache when a job's lock "
                "releases, regardless of this flag — model weights never stay "
                "resident between requests either way. A 'warm' server that keeps "
                "weights loaded between jobs is intentionally NOT offered (it would "
                "break the single-resident-model guarantee). --no-low-ram only "
                "skips the proactive cache cap, it does not make the server warm."
            ),
        ),
    ] = True,
) -> None:
    """Start the xgen local REST API server (+ Lightbox UI by default).

    Why: Provides an HTTP interface to xgen image generation so external tools,
         scripts, and UIs can submit jobs without importing xgen directly.
         The Lightbox UI is co-served at / by default so generated images are
         immediately browseable at the same address. low_ram defaults to True
         (unlike the CLI one-shot/batch commands, which default to
         config.low_ram / False) for a conservative default MLX cache cap
         during generation. This flag is NOT what keeps `serve` from holding a
         model resident between jobs — that guarantee comes unconditionally
         from render_lock's clear-on-release (see render_lock.py), which fires
         every job regardless of low_ram, and from `serve` building a fresh
         generator per job (no cross-request _model_cache to begin with). A
         fully warm server that retains model weights between requests is
         intentionally not offered, since it would let a resident model
         coexist with another process's render and violate "at most one
         process holds a rendering model resident at a time".
    What: Lazily imports uvicorn and the FastAPI app factory; starts the server
         on the given host:port. Sets XGEN_API_SERVE_LIGHTBOX, XGEN_API_LIGHTBOX_ROOT,
         and XGEN_LOW_RAM in the process environment before calling uvicorn so the
         factory-reimported create_app()'s AppConfig() picks them up (including
         under --reload, which inherits the parent env). Prints a friendly
         Rich error and exits non-zero if fastapi or uvicorn are not installed
         (needs `uv sync --extra api`).
    Test: Invoke --help via CliRunner; assert exit_code==0 and '--lightbox' and
         '--low-ram' appear. Assert the default (no flag) sets
         os.environ["XGEN_LOW_RAM"] == "1"; assert --no-low-ram sets it to "0".
         Real server start requires fastapi/uvicorn installed — covered by
         test_rest_api.py and test_serve_lightbox.py.
    """
    # Resolve config at invocation time so XGEN_API_HOST / XGEN_API_PORT set after
    # this module was imported affect the effective bind defaults (and the browse
    # root shown in the startup panel below).
    cfg = resolve_config()
    host = use_config_default(ctx, "host", host, cfg.api_host)
    port = use_config_default(ctx, "port", port, cfg.api_port)

    try:
        import uvicorn  # noqa: PLC0415

        from xgen.api import (
            create_app,  # noqa: PLC0415, F401 — verifies api extra installed; factory string used below
        )
    except ImportError:
        rprint(
            "[red]REST API extra not installed.[/red]\n"
            "Install with:  [bold]uv sync --extra api[/bold]\n"
            "or:            [bold]pip install 'xgen[api]'[/bold]"
        )
        raise typer.Exit(code=1)

    # Propagate the --lightbox toggle and optional root via env vars so that
    # the factory import string used by uvicorn ("xgen.api.app:create_app")
    # picks them up when it reconstructs AppConfig.  Both --reload (subprocess)
    # and the initial uvicorn process inherit the parent environment, so this
    # approach is safe for all cases.
    os.environ["XGEN_API_SERVE_LIGHTBOX"] = "1" if lightbox else "0"
    if lightbox_root is not None:
        os.environ["XGEN_API_LIGHTBOX_ROOT"] = str(lightbox_root)

    # Apply the conservative MLX cache cap + per-job generator eviction by
    # default (see docstring Why) — NOT the mechanism that keeps `serve` from
    # holding a model resident between jobs; that is render_lock's
    # unconditional clear-on-release. Propagated the same way as the lightbox
    # toggle above: an env var that the factory-reimported create_app()'s
    # AppConfig() picks up, so it also survives --reload (subprocess inherits
    # the parent environment).
    os.environ["XGEN_LOW_RAM"] = "1" if low_ram else "0"

    # Build the effective browse root for display in the startup panel.
    effective_root = lightbox_root or cfg.output_dir

    panel_lines = [
        f"REST API:  [bold]http://{host}:{port}/v1[/bold]",
        "Endpoints: POST /v1/generate · GET /v1/jobs/{{id}} · GET /v1/models · GET /v1/health",
    ]
    if lightbox:
        panel_lines += [
            f"Lightbox:  [bold]http://{host}:{port}/[/bold]",
            f"Browse root: {effective_root}",
        ]
    panel_lines.append("Docs:      [dim]docs/rest-api.md[/dim]")

    rprint(
        Panel.fit(
            "\n".join(panel_lines),
            title="xgen serve",
        )
    )

    # Pass the factory import string so --reload actually works.
    # uvicorn.run(app_instance, reload=True) silently disables reload when given
    # an object; factory=True lets uvicorn reimport create_app() on each reload.
    uvicorn.run("xgen.api.app:create_app", host=host, port=port, reload=reload, factory=True)


@app.command(name="mcp")
def mcp_serve() -> None:
    """Start the xgen MCP server over stdio.

    Why: Exposes xgen image generation to MCP-compatible AI clients (Claude
         Desktop, Cursor, etc.) so they can call generate_image and list_models
         as native tools without the REST server.
    What: Lazily imports the mcp SDK and create_mcp_server; runs the server over
         stdio (FastMCP default transport).  Prints a startup notice to stderr
         so stdout stays clean for the MCP stdio protocol.  Exits non-zero with
         a friendly hint if the `mcp` extra is not installed.
    Test: Invoke --help via CliRunner; assert exit_code==0.  Real server start
         requires the mcp extra — covered by test_mcp.py.
    """
    import sys  # noqa: PLC0415

    try:
        from mcp.server.fastmcp import FastMCP  # noqa: PLC0415, F401

        from xgen.mcp import create_mcp_server  # noqa: PLC0415
    except ImportError:
        # Route to stderr — stdout is reserved for the MCP stdio JSON-RPC protocol.
        rprint(
            "[red]MCP extra not installed.[/red]\n"
            "Install with:  [bold]uv sync --extra mcp[/bold]\n"
            "or:            [bold]pip install 'xgen[mcp]'[/bold]",
            file=sys.stderr,
        )
        raise typer.Exit(code=1)

    # Print startup notice to stderr — stdout is reserved for the MCP stdio protocol.
    rprint(
        Panel.fit(
            "Starting xgen MCP server over stdio\n"
            "Tools: generate_image · list_models\n"
            "Docs:  [dim]docs/mcp.md[/dim]",
            title="xgen mcp",
        ),
        file=sys.stderr,
    )

    mcp = create_mcp_server(resolve_config())
    mcp.run(transport="stdio")


@app.command()
def lightbox(
    ctx: typer.Context,
    root: Annotated[
        Path,
        typer.Option(
            "--root",
            help=(
                "Browse root directory (browsing is read-only; deleting/clearing "
                "images moves them to the Trash)"
            ),
        ),
    ] = _config.lightbox_root,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for the Lightbox server"),
    ] = _config.lightbox_host,
    port: Annotated[
        int,
        typer.Option("--port", help="Bind port for the Lightbox server"),
    ] = _config.lightbox_port,
    reload: Annotated[
        bool,
        typer.Option(
            "--reload/--no-reload",
            help=(
                "Enable auto-reload on code changes (for development only). "
                "Note: --reload is not supported for lightbox because the browse root "
                "is bound at runtime; it will be ignored if given."
            ),
        ),
    ] = False,
) -> None:
    """Start the xgen Lightbox image-review web service.

    Why: Provides a no-build SPA browser UI to browse and review generated images,
         reachable from other devices on your network at host:port. Browsing/serving is read-only;
         deleting a single image or clearing a folder moves files to the OS
         Trash (recoverable) — no file under the browse directory is ever
         hard-deleted.
    What: Lazily imports uvicorn and create_lightbox_app; starts the server on
         host:port rooted at root. --reload is unsupported for lightbox (the
         browse root is bound at runtime and cannot be serialised to a factory
         import string) — a warning is printed and the server runs without reload.
         Prints a friendly Rich error and exits non-zero if the api extra is absent.
    Test: Invoke --help via CliRunner; assert exit_code==0 and '--root' appears.
         Real server start requires fastapi/uvicorn installed.
    """
    # Resolve config at invocation time so XGEN_LIGHTBOX_ROOT / _HOST / _PORT set
    # after this module was imported affect the effective defaults.
    cfg = resolve_config()
    root = use_config_default(ctx, "root", root, cfg.lightbox_root)
    host = use_config_default(ctx, "host", host, cfg.lightbox_host)
    port = use_config_default(ctx, "port", port, cfg.lightbox_port)

    try:
        import uvicorn  # noqa: PLC0415

        from xgen.lightbox import create_lightbox_app  # noqa: PLC0415
    except ImportError:
        rprint(
            "[red]Lightbox extra not installed.[/red]\n"
            "Install with:  [bold]uv sync --extra api[/bold]\n"
            "or:            [bold]pip install 'xgen[api]'[/bold]"
        )
        raise typer.Exit(code=1)

    if reload:
        rprint(
            "[yellow]Warning: --reload is not supported for lightbox "
            "(browse root is bound at runtime). Running without reload.[/yellow]"
        )

    rprint(
        Panel.fit(
            f"Starting xgen Lightbox at [bold]http://{host}:{port}[/bold]\n"
            f"Browse root: {root}\n"
            "API: GET /api/list · GET /api/image · GET /api/thumb\n"
            "Docs: [dim]docs/lightbox.md[/dim]",
            title="xgen lightbox",
        )
    )

    lb_app = create_lightbox_app(root=root)
    uvicorn.run(lb_app, host=host, port=port)


_APP_EPILOG = """\
Examples:
  xflux app

Build a double-clickable .app bundle instead: `make app` (see docs/desktop.md).
"""


@app.command(name="app", epilog=_APP_EPILOG)
def desktop_app() -> None:
    """Launch the xflux desktop app — a native window wrapping the Lightbox UI.

    Why: Wraps `xflux serve`'s REST API + Lightbox UI in a native pywebview
         window that owns the server's lifecycle (starts on launch, stops on
         quit) — no Terminal window or manual server management needed.
    What: Lazily imports pywebview to keep `xflux --help` fast and to avoid
         requiring the `desktop` extra for users who never launch the app.
         Delegates to xgen.desktop.launcher.main(), which picks a free port,
         starts an in-process uvicorn server for xgen.api.create_app(), waits
         for /v1/health, then opens the native window. Prints a friendly
         Rich error and exits non-zero if pywebview is not installed (needs
         `uv sync --extra desktop`).
    Test: Invoke --help via CliRunner; assert exit_code==0. Real launch opens
         a GUI window and is verified interactively — see docs/desktop.md.
    """
    try:
        import webview  # noqa: PLC0415, F401
    except ImportError:
        rprint(
            "[red]Desktop extra not installed.[/red]\n"
            "Install with:  [bold]uv sync --extra desktop[/bold]\n"
            "or:            [bold]pip install 'xgen[desktop]'[/bold]"
        )
        raise typer.Exit(code=1)

    from xgen.desktop.launcher import main as _desktop_main  # noqa: PLC0415

    _desktop_main()


if __name__ == "__main__":
    app()
