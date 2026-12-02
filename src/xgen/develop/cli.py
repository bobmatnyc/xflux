"""Typer CLI sub-app for `xflux photo develop` — RAW develop & retouch.

Why: Mirrors how `xgen.project.cli` and `xgen.themes.cli` keep their commands
     in a dedicated module and register a Typer sub-app in `xgen.cli`, so the
     top-level `image`/`video`/`batch` commands stay uncluttered. run_develop()
     already encapsulates the entire pipeline (crop, white balance, dehaze,
     generative removal, sharpen, encode) behind one typed DevelopSpec — this
     module's only job is translating CLI flags into a DevelopSpec and
     rendering the DevelopResult (Rich panel or --json).
What: Defines photo_app (Typer) with a single `develop` command. `--crop` and
      `--crop-aspect` are parsed from compact CLI strings ("L,T,R,B" / "W:H")
      into the typed tuples DevelopSpec expects; `--remove-mask` (Fill) and
      `--remove` (Kontext instruction) map to DevelopSpec's two removal knobs.
      All cross-field validation (crop XOR crop_aspect, remove_mask XOR
      remove, tiff16 XOR removal) is enforced by DevelopSpec itself — this
      module only catches the resulting ValueError/ValidationError and turns
      it into a clean `typer.Exit(code=1)`, matching how `cli.image()` handles
      `ImageRequestError`.
Test: See tests/test_develop_cli.py — `--help` works offline (no rawpy/mflux
      import); flag parsing produces the expected DevelopSpec (run_develop
      monkeypatched); --json emits the DevelopResult's stable JSON shape;
      invalid flag combinations exit 1 with a red error message.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich import print as rprint
from rich.panel import Panel

from xgen.cli_config import resolve_config, use_config_default
from xgen.config import AppConfig
from xgen.develop.pipeline import DevelopSpec, run_develop

photo_app = typer.Typer(
    name="photo",
    help=(
        "RAW develop & retouch: crop, white balance, dehaze, sharpen, "
        "generative object removal (FLUX Fill/Kontext), faithful AI detail "
        "enhancement (SeedVR2), and synthetic depth-of-field (Apple Depth "
        "Pro). Decodes RAW (CR2/NEF/ARW/DNG/RAF/ORF) or opens a standard "
        "raster, applies deterministic ops in a fixed order, then encodes "
        "to png/jpeg/tiff16. Runs locally. See docs/develop.md."
    ),
    no_args_is_help=True,
    add_completion=False,
)

# Module-level config: provides ONLY the Typer parameter DEFAULT shown in
# `--help` (the --format default). The develop() body re-resolves a fresh
# AppConfig via resolve_config() so XGEN_* env vars set after this module was
# imported affect the effective default (mirrors xgen.cli's _config). No
# rawpy/mflux side effects on instantiation — see config.py.
_config = AppConfig()


class _FormatChoice(StrEnum):
    """CLI-level enum mirroring xgen.develop.pipeline.DevelopFormat.

    Why: Typer renders a StrEnum as a discrete --format choice list in
         --help; DevelopFormat is a bare Literal, which Typer cannot present
         directly as a CLI option type (see cli.py's _DepthOfFieldChoice for
         the same pattern).
    What: Three members whose values match the DevelopFormat Literal strings
          exactly: png, tiff16, jpeg.
    Test: _FormatChoice.png.value == "png".
    """

    png = "png"
    tiff16 = "tiff16"
    jpeg = "jpeg"


def _parse_crop_box(value: str) -> tuple[int, int, int, int]:
    """Parse a "L,T,R,B" string into the 4-tuple DevelopSpec.crop expects.

    Why: --crop accepts a compact, shell-friendly string; DevelopSpec wants a
         typed tuple[int, int, int, int]. Parsing here (rather than a custom
         Click param type) keeps the error message under our control and
         routes into the same try/except as every other develop() input error.
    What: Splits on ",", requires exactly 4 parts, converts each to int.
          Raises ValueError with a clear message on wrong arity or a
          non-integer part.
    Test: _parse_crop_box("10,20,300,400") == (10, 20, 300, 400).
         _parse_crop_box("1,2,3") raises ValueError (wrong arity).
         _parse_crop_box("a,b,c,d") raises ValueError (non-integer).
    """
    parts = value.split(",")
    if len(parts) != 4:
        raise ValueError(f"--crop expects 4 comma-separated integers L,T,R,B — got {value!r}")
    try:
        left, top, right, bottom = (int(p.strip()) for p in parts)
    except ValueError as exc:
        raise ValueError(f"--crop values must be integers — got {value!r}") from exc
    return (left, top, right, bottom)


def _parse_crop_aspect(value: str) -> tuple[int, int]:
    """Parse a "W:H" string into the 2-tuple DevelopSpec.crop_aspect expects.

    Why: --crop-aspect accepts a compact "16:9"-style string; DevelopSpec
         wants a typed tuple[int, int].
    What: Splits on ":", requires exactly 2 parts, converts each to int.
          Raises ValueError with a clear message on wrong arity or a
          non-integer part.
    Test: _parse_crop_aspect("16:9") == (16, 9).
         _parse_crop_aspect("16") raises ValueError (wrong arity).
         _parse_crop_aspect("w:h") raises ValueError (non-integer).
    """
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError(f"--crop-aspect expects W:H — got {value!r}")
    try:
        width, height = (int(p.strip()) for p in parts)
    except ValueError as exc:
        raise ValueError(f"--crop-aspect values must be integers — got {value!r}") from exc
    return (width, height)


_DEVELOP_EPILOG = """\
Examples:
  xflux photo develop photo.CR2 --wb-auto --dehaze 0.3 --json
  xflux photo develop photo.CR2 --crop-aspect 16:9 --sharpen 1.0 -o ./out
  xflux photo develop photo.png --remove "remove the trash can" --format jpeg
  xflux photo develop photo.png --remove-mask mask.png --remove-prompt "clean pavement"
  xflux photo develop photo.png --enhance --upscale 2x --softness 0.2
  xflux photo develop photo.png --aperture 0.6
"""


@photo_app.command("develop", epilog=_DEVELOP_EPILOG)
def develop(
    ctx: typer.Context,
    source: Annotated[
        Path,
        typer.Argument(
            help="Path to a RAW (CR2/NEF/ARW/DNG/RAF/ORF) or standard image (PNG/JPEG/TIFF) file"
        ),
    ],
    crop: Annotated[
        str | None,
        typer.Option(
            "--crop",
            help="Crop box as L,T,R,B pixel coordinates. Mutually exclusive with --crop-aspect.",
        ),
    ] = None,
    crop_aspect: Annotated[
        str | None,
        typer.Option(
            "--crop-aspect",
            help=("Centre-crop to a W:H aspect ratio (e.g. 16:9). Mutually exclusive with --crop."),
        ),
    ] = None,
    wb_temp: Annotated[
        float,
        typer.Option("--wb-temp", help="White balance temperature shift (0.0 = no change)"),
    ] = 0.0,
    wb_tint: Annotated[
        float,
        typer.Option("--wb-tint", help="White balance tint shift (0.0 = no change)"),
    ] = 0.0,
    wb_auto: Annotated[
        bool,
        typer.Option("--wb-auto/--no-wb-auto", help="Auto white balance (gray-world estimate)"),
    ] = False,
    dehaze: Annotated[
        float | None,
        typer.Option("--dehaze", help="Dehaze strength (0.0-1.0). Omitted/0.0 = no-op."),
    ] = None,
    sharpen: Annotated[
        float | None,
        typer.Option("--sharpen", help="Unsharp-mask amount. Omitted/0.0 = no-op."),
    ] = None,
    remove_mask: Annotated[
        Path | None,
        typer.Option(
            "--remove-mask",
            help=(
                "Mask image path for FLUX Fill removal (white=regenerate, "
                "black=preserve). Mutually exclusive with --remove."
            ),
        ),
    ] = None,
    remove: Annotated[
        str | None,
        typer.Option(
            "--remove",
            help=(
                "Free-text instruction for FLUX Kontext removal/replacement "
                "(e.g. 'remove the trash can'). Mutually exclusive with --remove-mask."
            ),
        ),
    ] = None,
    remove_prompt: Annotated[
        str | None,
        typer.Option(
            "--remove-prompt",
            help=(
                "Custom fill prompt used with --remove-mask "
                "(default: a neutral background-fill prompt)."
            ),
        ),
    ] = None,
    enhance: Annotated[
        bool,
        typer.Option(
            "--enhance/--no-enhance",
            help=(
                "Enhance detail via SeedVR2 (faithful AI upscale — adds real "
                "resolution, preserves faces/hands/text). Slow model download "
                "on first use. See --upscale/--softness."
            ),
        ),
    ] = False,
    upscale: Annotated[
        str,
        typer.Option(
            "--upscale",
            help=(
                "SeedVR2 target resolution: a scale factor (e.g. '2x') or a "
                "bare pixel count (e.g. '768'). Only used with --enhance."
            ),
        ),
    ] = "2x",
    softness: Annotated[
        float,
        typer.Option(
            "--softness",
            help=(
                "SeedVR2 input pre-downsample (0.0-1.0, mapped to a 1x-8x "
                "bicubic down/up round-trip BEFORE the model sees the photo). "
                "Defaults to 0.0 — raise it only for a soft or noisy source "
                "that --enhance over-sharpens; every step costs real "
                "resolution. Only used with --enhance."
            ),
        ),
    ] = 0.0,
    text_guard: Annotated[
        bool,
        typer.Option(
            "--text-guard/--no-text-guard",
            help=(
                "Preserve text & fine detail: composites a faithful upscale "
                "back into regions where SeedVR2 diverged (text/fine lines "
                "get mangled by AI upscalers). Only used with --enhance. "
                "On by default."
            ),
        ),
    ] = True,
    enhance_blend: Annotated[
        float,
        typer.Option(
            "--enhance-blend",
            help=(
                "How far to pull the AI-enhanced result back toward a plain "
                "upscale of the source (0.0-1.0). SeedVR2 strips flat-region "
                "grain and over-sharpens edges; 0.5 (default) restores much "
                "of that at almost no cost in resolved detail. 0.0 = raw "
                "SeedVR2. Only used with --enhance."
            ),
        ),
    ] = 0.5,
    aperture: Annotated[
        float,
        typer.Option(
            "--aperture",
            help=(
                "Synthetic depth-of-field: blur background by depth, keeping "
                "the nearest subject in focus. 0 = off."
            ),
        ),
    ] = 0.0,
    output_format: Annotated[
        _FormatChoice,
        typer.Option(
            "--format",
            help="Output container format. tiff16 is incompatible with removal.",
        ),
    ] = _FormatChoice(_config.develop_default_format),
    jpeg_quality: Annotated[
        int | None,
        typer.Option(
            "--jpeg-quality",
            help="JPEG quality 0-100 (only used with --format jpeg; default: config)",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--output",
            help="Output directory (default: dated output dir under XGEN_OUTPUT_DIR)",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=("Emit machine-readable JSON: path, source, ops_applied, output_format, removal."),
        ),
    ] = False,
) -> None:
    """Develop a RAW or standard image: crop, white balance, dehaze, removal, sharpen.

    Why: Wraps run_develop() — the single typed entry point for the RAW-develop
         pipeline — behind a CLI ergonomic enough for both humans and agents.
         Validating `source` and `--remove-mask` exist up front (before any
         DevelopSpec/model work) avoids surfacing a raw traceback after FLUX
         Fill/Kontext (~34 GB) has already loaded — a nonexistent mask should
         fail in milliseconds, not after a multi-minute model load.
    What: Parses --crop/--crop-aspect into typed tuples, builds a DevelopSpec
          from every flag, calls run_develop(spec, config), then prints a Rich
          panel (source, ops_applied, output path, removal sub-result) or, with
          --json, the DevelopResult's JSON representation. --enhance sets
          ai_enhance=True (DevelopSpec's ai_enhance_mode defaults to
          "faithful" — mflux's SeedVR2 upscaler); --upscale/--softness map
          directly to DevelopSpec.upscale_resolution/softness and are only
          meaningful when --enhance is passed. --text-guard/--no-text-guard
          maps to DevelopSpec.text_guard (default on) — SeedVR2's text/
          fine-detail-preservation guard (see xgen.develop.upscale.
          blend_preserve_detail); also only meaningful when --enhance is
          passed. --aperture maps directly to DevelopSpec.aperture
          (0.0-1.0, default 0.0/off) — synthetic depth-of-field: runs Apple
          Depth Pro (xgen.develop.refocus) to auto-focus on the nearest
          subject and progressively blurs everything farther away (see
          xgen.develop.ops.apply_depth_of_field); slow model download on
          first use, same as --enhance. DevelopSpec's own
          model_validator enforces crop/crop_aspect, remove_mask/remove, and
          tiff16/removal mutual exclusion; violations here surface as a red
          error message and exit code 1 — never a raw traceback. run_develop's
          own ValueError/RuntimeError/OSError are likewise caught and reported
          the same way.
    Test: See tests/test_develop_cli.py.
    """
    if not source.exists():
        rprint(f"[red]File not found:[/red] {source}")
        raise typer.Exit(code=1)

    if remove_mask is not None and not remove_mask.exists():
        rprint(f"[red]File not found:[/red] {remove_mask}")
        raise typer.Exit(code=1)

    # Resolve config at invocation time so XGEN_DEVELOP_DEFAULT_FORMAT (and every
    # other XGEN_* knob run_develop reads) set after this module was imported
    # takes effect. The --format default is substituted only when the user did
    # not pass --format.
    cfg = resolve_config()
    output_format = use_config_default(
        ctx, "output_format", output_format, _FormatChoice(cfg.develop_default_format)
    )

    try:
        parsed_crop = _parse_crop_box(crop) if crop is not None else None
        parsed_crop_aspect = _parse_crop_aspect(crop_aspect) if crop_aspect is not None else None
        spec = DevelopSpec(
            source=source,
            crop=parsed_crop,
            crop_aspect=parsed_crop_aspect,
            wb_temp=wb_temp,
            wb_tint=wb_tint,
            wb_auto=wb_auto,
            dehaze=dehaze,
            sharpen=sharpen,
            remove_mask=remove_mask,
            remove_instruction=remove,
            remove_prompt=remove_prompt,
            ai_enhance=enhance,
            upscale_resolution=upscale,
            softness=softness,
            text_guard=text_guard,
            ai_enhance_blend=enhance_blend,
            aperture=aperture,
            output_format=output_format.value,
            jpeg_quality=jpeg_quality,
            output_dir=output_dir,
        )
    except (ValueError, ValidationError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        result = run_develop(spec, cfg)
    except (ValueError, RuntimeError, OSError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    lines = [
        "[green]Photo developed[/green]",
        f"Source: {result.source}",
        f"Ops:    {', '.join(result.ops_applied) if result.ops_applied else '(none)'}",
        f"Format: {result.output_format}",
        f"Path:   {result.path}",
    ]
    if result.removal is not None:
        lines.append(f"Removal: model={result.removal.model} seed={result.removal.seed}")
    rprint(Panel.fit("\n".join(lines), title="xgen photo develop"))
