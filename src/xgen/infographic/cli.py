"""Typer CLI sub-app for `xflux infographic` — prompt → infographic.

Why: Mirrors how xgen.develop.cli / xgen.project.cli keep their commands in a
     dedicated module and register a Typer sub-app in xgen.cli, so the top-level
     commands stay uncluttered. No heavy imports at module top-level (no httpx,
     no resvg-py, no pipeline) so `xflux infographic --help` is fast and works
     OFFLINE and WITHOUT an OpenRouter key.
What: infographic_app (Typer) with a single `generate` command (the default).
     Flags map to InfographicSpec: --format, --width/--height (png only),
     --model. --json emits the machine-readable InfographicResult; otherwise a
     Rich panel. The OpenRouter/content/render pipeline is imported lazily inside
     the command body. Errors (missing key, HTTP failure, invalid model output)
     are caught and rendered as a red message + exit code 1 — never a traceback.
Test: See tests/test_infographic_cli.py — `--help` works offline (no pipeline
     import); the missing-key path prints the actionable OPENROUTER_API_KEY
     message and exits 1; run_infographic is monkeypatched for the success path.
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

infographic_app = typer.Typer(
    name="infographic",
    help=(
        "Generate an infographic from a prompt: markdown, mermaid, svg, or png. "
        "Content is drafted via the OpenRouter API (set OPENROUTER_API_KEY "
        "in the environment or .env.local); all rendering is local. "
        "See docs/infographic.md."
    ),
    no_args_is_help=True,
    add_completion=False,
)


class _FormatChoice(StrEnum):
    """CLI-level enum mirroring xgen.infographic.generate.InfographicFormat.

    Why: Typer renders a StrEnum as a discrete --format choice list; the
         pipeline's InfographicFormat is a bare Literal, which Typer cannot
         present directly (same pattern as develop.cli._FormatChoice).
    What: Four members whose values match the Literal strings exactly.
    Test: _FormatChoice.svg.value == "svg".
    """

    markdown = "markdown"
    mermaid = "mermaid"
    svg = "svg"
    png = "png"


_INFOGRAPHIC_EPILOG = """\
Examples:
  xflux infographic "history of the internet" --format markdown
  xflux infographic "how photosynthesis works" --format mermaid
  xflux infographic "the water cycle" --format svg -o ./out
  xflux infographic "AI milestones 2015-2026" --format png --width 1600 --json
  xflux infographic "org chart" --format svg --model openai/gpt-4o
"""


@infographic_app.command("generate", epilog=_INFOGRAPHIC_EPILOG)
def generate(
    prompt: Annotated[
        str,
        typer.Argument(help="Topic/prompt for the infographic (3+ characters)"),
    ],
    output_format: Annotated[
        _FormatChoice,
        typer.Option("--format", "-f", help="Output format: markdown, mermaid, svg, or png"),
    ] = _FormatChoice.markdown,
    width: Annotated[
        int | None,
        typer.Option("--width", help="Raster width in px (png only; default 1200)"),
    ] = None,
    height: Annotated[
        int | None,
        typer.Option("--height", help="Raster height in px (png only; default: auto from SVG)"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model", help="OpenRouter model slug override (default: XGEN_INFOGRAPHIC_MODEL)"
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Output directory (default: dated infographic dir)"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON: path, format, model, prompt."),
    ] = False,
) -> None:
    """Generate an infographic from a prompt via OpenRouter; render locally.

    Why: Wraps run_infographic() — the single typed pipeline entry point —
         behind an ergonomic CLI for humans and agents. The pipeline (and its
         httpx/resvg-py deps) is imported lazily so this command's --help stays
         fast and offline.
    What: Builds an InfographicSpec from the flags, calls run_infographic(spec,
          config), then prints a Rich panel (format, model, output path) or, with
          --json, the InfographicResult JSON. A missing OpenRouter key, an HTTP
          failure, invalid model output, or a rasterisation error all surface as
          a red message and exit code 1 — never a raw traceback.
    Test: See tests/test_infographic_cli.py.
    """
    # Lazy imports: keep --help free of httpx/resvg-py/pipeline (and network).
    from xgen.config import AppConfig  # noqa: PLC0415
    from xgen.infographic.client import OpenRouterError  # noqa: PLC0415
    from xgen.infographic.generate import ContentGenerationError  # noqa: PLC0415
    from xgen.infographic.pipeline import (  # noqa: PLC0415
        InfographicSpec,
        run_infographic,
    )
    from xgen.infographic.render import RasterizeError  # noqa: PLC0415

    config = AppConfig()

    try:
        spec = InfographicSpec(
            prompt=prompt,
            format=output_format.value,
            width=width,
            height=height,
            model=model,
            output_dir=output_dir,
        )
    except (ValueError, ValidationError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        result = run_infographic(spec, config)
    except OpenRouterError as exc:
        rprint(f"[red]OpenRouter error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except (ContentGenerationError, RasterizeError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    lines = [
        "[green]Infographic generated[/green]",
        f"Prompt: {result.prompt}",
        f"Format: {result.format}",
        f"Model:  {result.model}",
        f"Path:   {result.path}",
    ]
    rprint(Panel.fit("\n".join(lines), title="xgen infographic"))
