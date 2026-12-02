"""Typer sub-app for 'xgen preset' commands.

Why: Preset management commands live under 'xgen preset ...' to keep the
     top-level CLI clean. No MLX/mflux imports — every command is offline-safe.
What: Defines preset_app (Typer) with list, show, and validate sub-commands.
     All commands support --json for machine-readable output. Mirrors the
     theme sub-app conventions (no_args_is_help=True, Rich tables/panels).
Test: Invoke 'preset list --help', 'preset show --help', 'preset validate --help'
     via CliRunner; assert exit_code == 0. Invoke 'preset list'; assert at least
     the 12 built-in presets appear in the output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from xgen.presets.loader import PresetLoadError, find_preset, list_presets
from xgen.project.loader import find_project_root

preset_app = typer.Typer(
    name="preset",
    help=(
        "Manage named generation presets — persona-aware bundles of model settings, "
        "style fragments, dimensions, and optional embedded theme references. "
        "Search path (first match wins): ./presets/<name>/preset.yaml (project-local), "
        "~/Library/Application Support/xflux/presets/<name>/preset.yaml (global), "
        "then package built-ins. "
        "Run 'xgen preset list' to see all available presets."
    ),
    no_args_is_help=True,
)


@preset_app.command("list")
def list_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON array"),
    ] = False,
) -> None:
    """List all discovered presets across project-local, global, and built-in roots.

    Why: Users need to know which presets are available and whether they come
         from the current project, global store, or the built-in package set.
    What: Calls list_presets() and renders a Rich table (or JSON array).
         Each row shows name, source root, persona tag, model override, and
         a brief description.
    Test: Invoke via CliRunner; assert output contains at least one of the 12
         built-in preset names. Invoke with --json; assert valid JSON array
         with "name" key.
    """
    presets = list_presets(project_root=find_project_root(Path.cwd()))

    if json_output:
        out = [
            {
                "name": p.spec.name,
                "source_root": p.source_root,
                "source_dir": str(p.source_dir),
                "persona": p.spec.persona,
                "model": p.spec.model,
                "steps": p.spec.steps,
                "guidance": p.spec.guidance,
                "width": p.spec.width,
                "height": p.spec.height,
                "description": p.spec.description,
                "has_style_prompt": bool(p.spec.style_prompt_fragment.strip()),
                "has_loras": bool(p.spec.lora_paths),
                "has_redux": bool(p.spec.redux_reference_images),
                "embedded_theme": p.spec.theme,
            }
            for p in presets
        ]
        print(json.dumps(out, indent=2))
        return

    if not presets:
        rprint(
            "[yellow]No presets found.[/yellow]\n"
            "Add presets to ./presets/<name>/preset.yaml or "
            "~/Library/Application Support/xflux/presets/<name>/preset.yaml"
        )
        return

    table = Table(title="Discovered Presets", show_header=True, header_style="bold cyan")
    table.add_column("Name", style="green")
    table.add_column("Root", style="dim")
    table.add_column("Persona", style="yellow")
    table.add_column("Model")
    table.add_column("Dims")
    table.add_column("Description")
    for p in presets:
        dims = ""
        if p.spec.width is not None and p.spec.height is not None:
            dims = f"{p.spec.width}×{p.spec.height}"
        elif p.spec.width is not None:
            dims = f"{p.spec.width}×—"
        elif p.spec.height is not None:
            dims = f"—×{p.spec.height}"
        table.add_row(
            p.spec.name,
            p.source_root,
            p.spec.persona or "[dim]—[/dim]",
            p.spec.model or "[dim]—[/dim]",
            dims or "[dim]—[/dim]",
            p.spec.description.strip().split("\n")[0] if p.spec.description else "[dim]—[/dim]",
        )
    rprint(table)


@preset_app.command("show")
def show_cmd(
    name: Annotated[str, typer.Argument(help="Preset name to show")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
) -> None:
    """Show resolved details of a named preset.

    Why: Before using a preset, users and agents need to inspect its full
         configuration including resolved absolute asset paths.
    What: Calls find_preset(name) and renders a Rich panel or JSON with all
         spec fields and the resolved asset paths.
    Test: Invoke via CliRunner with "photographer-golden-hour"; assert output
         contains "dev" (model). Invoke with unknown name; assert
         exit_code == 1. Invoke with --json; assert valid JSON with "spec" key.
    """
    try:
        preset = find_preset(name, project_root=find_project_root(Path.cwd()))
    except PresetLoadError as exc:
        rprint(f"[red]Error loading preset {name!r}:[/red] {exc}")
        raise typer.Exit(code=1)

    if preset is None:
        rprint(
            f"[red]Preset {name!r} not found.[/red]\n"
            "Run 'xgen preset list' to see available presets."
        )
        raise typer.Exit(code=1)

    if json_output:
        out: dict[str, object] = {
            "name": preset.spec.name,
            "source_root": preset.source_root,
            "source_dir": str(preset.source_dir),
            "spec": preset.spec.model_dump(),
            "resolved_lora_paths": [str(p) for p in preset.lora_paths],
            "resolved_redux_images": [str(p) for p in preset.redux_reference_images],
        }
        print(json.dumps(out, indent=2))
        return

    lora_lines: list[str] = (
        [f"  {p}" for p in preset.lora_paths] if preset.lora_paths else ["  [dim]none[/dim]"]
    )
    redux_lines: list[str]
    if preset.redux_reference_images:
        redux_lines = [f"  {p}" for p in preset.redux_reference_images]
        strength_display = (
            str(preset.spec.redux_strength)
            if preset.spec.redux_strength is not None
            else "(model default)"
        )
        redux_lines.append(f"  strength: {strength_display}")
    else:
        redux_lines = ["  [dim]none[/dim]"]

    lines: list[str] = [
        f"[bold]Name:[/bold]        {preset.spec.name}",
        f"[bold]Source:[/bold]      {preset.source_root} ({preset.source_dir})",
        f"[bold]Persona:[/bold]     {preset.spec.persona or '[dim]—[/dim]'}",
        f"[bold]Description:[/bold] {preset.spec.description.strip() or '[dim]—[/dim]'}",
        "",
        f"[bold]Model override:[/bold]    {preset.spec.model or '[dim]none[/dim]'}",
        f"[bold]Steps override:[/bold]    "
        f"{preset.spec.steps if preset.spec.steps is not None else '[dim]none[/dim]'}",
        f"[bold]Guidance override:[/bold] "
        f"{preset.spec.guidance if preset.spec.guidance is not None else '[dim]none[/dim]'}",
        f"[bold]Width override:[/bold]    "
        f"{preset.spec.width if preset.spec.width is not None else '[dim]none[/dim]'}",
        f"[bold]Height override:[/bold]   "
        f"{preset.spec.height if preset.spec.height is not None else '[dim]none[/dim]'}",
        f"[bold]Embedded theme:[/bold]    {preset.spec.theme or '[dim]none[/dim]'}",
        "",
        f"[bold]Style prompt:[/bold] {preset.spec.style_prompt_fragment.strip() or '[dim]—[/dim]'}",
        f"[bold]Neg. prompt:[/bold]  "
        f"{preset.spec.negative_prompt_fragment.strip() or '[dim]—[/dim]'}",
        "",
        "[bold]LoRA paths (resolved):[/bold]",
        *lora_lines,
        "",
        "[bold]Redux refs (resolved):[/bold]",
        *redux_lines,
    ]
    rprint(Panel.fit("\n".join(lines), title=f"Preset: {preset.spec.name}"))


@preset_app.command("validate")
def validate_cmd(
    name: Annotated[str, typer.Argument(help="Preset name to validate")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
) -> None:
    """Validate a preset — schema, asset file existence, and consistency checks.

    Why: Agents and users need a fast pre-flight check before referencing a
         preset in a generation run (missing LoRA files fail at generation time).
    What: Loads the preset (which validates schema), then checks that all
         resolved lora_paths and redux_reference_images actually exist on disk.
         Reports all issues found. Exits 0 if valid, 1 if any issues found.
    Test: Invoke with "photographer-golden-hour" → valid, exit 0.
         Invoke with a preset whose lora_path points to a missing file → exit 1,
         output contains "not found". Invoke with unknown name → exit 1.
    """
    try:
        preset = find_preset(name, project_root=find_project_root(Path.cwd()))
    except PresetLoadError as exc:
        if json_output:
            print(json.dumps({"valid": False, "errors": [str(exc)]}, indent=2))
        else:
            rprint(f"[red]Error loading preset {name!r}:[/red] {exc}")
        raise typer.Exit(code=1)

    if preset is None:
        msg = f"Preset {name!r} not found."
        if json_output:
            print(json.dumps({"valid": False, "errors": [msg]}, indent=2))
        else:
            rprint(f"[red]{msg}[/red]")
        raise typer.Exit(code=1)

    errors: list[str] = []
    for p in preset.lora_paths:
        if not p.exists():
            errors.append(f"LoRA file not found: {p}")
    for p in preset.redux_reference_images:
        if not p.exists():
            errors.append(f"Redux reference image not found: {p}")

    if json_output:
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
    elif errors:
        rprint(f"[red]Preset {name!r} has {len(errors)} issue(s):[/red]")
        for e in errors:
            rprint(f"  [red]•[/red] {e}")
    else:
        rprint(f"[green]Preset {name!r} is valid.[/green]")

    if errors:
        raise typer.Exit(code=1)


__all__ = ["preset_app"]
