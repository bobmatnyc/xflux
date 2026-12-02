"""Typer sub-app for 'xgen theme' commands.

Why: Theme management commands live under 'xgen theme ...' to keep the
     top-level CLI clean. No MLX/mflux imports — every command is offline-safe.
What: Defines theme_app (Typer) with list, show, and validate sub-commands.
     All commands support --json for machine-readable output. Mirrors the
     project sub-app conventions (no_args_is_help=True, Rich tables/panels).
Test: Invoke 'theme list --help', 'theme show --help', 'theme validate --help'
     via CliRunner; assert exit_code == 0. Invoke 'theme list' with the
     example-noir fixture in place; assert output contains "example-noir".
"""

from __future__ import annotations

import json
from typing import Annotated

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from xgen.themes.loader import ThemeLoadError, find_theme, list_themes

theme_app = typer.Typer(
    name="theme",
    help=(
        "Manage named style themes — reusable bundles of prompt fragments, "
        "LoRA paths, Redux references, and model overrides. "
        "Themes live in ./themes/<name>/theme.yaml (project-local) or "
        "~/Library/Application Support/xflux/themes/<name>/theme.yaml (global). "
        "Project-local themes take precedence over global ones."
    ),
    no_args_is_help=True,
)


@theme_app.command("list")
def list_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON array"),
    ] = False,
) -> None:
    """List all discovered themes across project-local and global roots.

    Why: Users need to know which themes are available and whether they come
         from the current project or the global store.
    What: Calls list_themes() and renders a Rich table (or JSON array).
         Each row shows name, source root, description, and what the theme
         provides (prompt/LoRA/Redux flags).
    Test: Invoke via CliRunner with example-noir in ./themes/; assert output
         contains "example-noir" and "project". Invoke with --json; assert
         valid JSON array with "name" key.
    """
    themes = list_themes()

    if json_output:
        out = [
            {
                "name": t.spec.name,
                "source_root": t.source_root,
                "source_dir": str(t.source_dir),
                "description": t.spec.description,
                "has_style_prompt": bool(t.spec.style_prompt_fragment.strip()),
                "has_loras": bool(t.spec.lora_paths),
                "has_redux": bool(t.spec.redux_reference_images),
                "model_override": t.spec.model,
            }
            for t in themes
        ]
        print(json.dumps(out, indent=2))
        return

    if not themes:
        rprint(
            "[yellow]No themes found.[/yellow]\n"
            "Add themes to ./themes/<name>/theme.yaml or "
            "~/Library/Application Support/xflux/themes/<name>/theme.yaml"
        )
        return

    table = Table(title="Discovered Themes", show_header=True, header_style="bold cyan")
    table.add_column("Name", style="green")
    table.add_column("Root", style="dim")
    table.add_column("Provides")
    table.add_column("Description")
    for t in themes:
        provides_parts: list[str] = []
        if t.spec.style_prompt_fragment.strip():
            provides_parts.append("prompt")
        if t.spec.lora_paths:
            provides_parts.append(f"LoRA×{len(t.spec.lora_paths)}")
        if t.spec.redux_reference_images:
            provides_parts.append(f"Redux×{len(t.spec.redux_reference_images)}")
        if t.spec.model:
            provides_parts.append(f"model={t.spec.model}")
        table.add_row(
            t.spec.name,
            t.source_root,
            ", ".join(provides_parts),
            t.spec.description or "[dim]—[/dim]",
        )
    rprint(table)


@theme_app.command("show")
def show_cmd(
    name: Annotated[str, typer.Argument(help="Theme name to show")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
) -> None:
    """Show resolved details of a named theme.

    Why: Before using a theme, users and agents need to inspect its full
         configuration including resolved absolute asset paths.
    What: Calls find_theme(name) and renders a Rich panel or JSON with all
         spec fields and the resolved asset paths.
    Test: Invoke via CliRunner with "example-noir"; assert output contains
         "style_prompt_fragment" text. Invoke with unknown name; assert
         exit_code == 1. Invoke with --json; assert valid JSON with "spec" key.
    """
    try:
        theme = find_theme(name)
    except ThemeLoadError as exc:
        rprint(f"[red]Error loading theme {name!r}:[/red] {exc}")
        raise typer.Exit(code=1)

    if theme is None:
        rprint(
            f"[red]Theme {name!r} not found.[/red]\nRun 'xgen theme list' to see available themes."
        )
        raise typer.Exit(code=1)

    if json_output:
        out: dict[str, object] = {
            "name": theme.spec.name,
            "source_root": theme.source_root,
            "source_dir": str(theme.source_dir),
            "spec": theme.spec.model_dump(),
            "resolved_lora_paths": [str(p) for p in theme.lora_paths],
            "resolved_redux_images": [str(p) for p in theme.redux_reference_images],
        }
        print(json.dumps(out, indent=2))
        return

    lora_lines: list[str] = (
        [f"  {p}" for p in theme.lora_paths] if theme.lora_paths else ["  [dim]none[/dim]"]
    )
    redux_lines: list[str]
    if theme.redux_reference_images:
        redux_lines = [f"  {p}" for p in theme.redux_reference_images]
        redux_lines.append(f"  strength: {theme.spec.redux_strength}")
    else:
        redux_lines = ["  [dim]none[/dim]"]

    lines: list[str] = [
        f"[bold]Name:[/bold]        {theme.spec.name}",
        f"[bold]Source:[/bold]      {theme.source_root} ({theme.source_dir})",
        f"[bold]Description:[/bold] {theme.spec.description or '[dim]—[/dim]'}",
        "",
        f"[bold]Style prompt:[/bold] {theme.spec.style_prompt_fragment.strip() or '[dim]—[/dim]'}",
        f"[bold]Neg. prompt:[/bold]  "
        f"{theme.spec.negative_prompt_fragment.strip() or '[dim]—[/dim]'}",
        "",
        f"[bold]Model override:[/bold]    {theme.spec.model or '[dim]none[/dim]'}",
        f"[bold]Steps override:[/bold]    "
        f"{theme.spec.steps if theme.spec.steps is not None else '[dim]none[/dim]'}",
        f"[bold]Guidance override:[/bold] "
        f"{theme.spec.guidance if theme.spec.guidance is not None else '[dim]none[/dim]'}",
        "",
        "[bold]LoRA paths (resolved):[/bold]",
        *lora_lines,
        "",
        "[bold]Redux refs (resolved):[/bold]",
        *redux_lines,
    ]
    rprint(Panel.fit("\n".join(lines), title=f"Theme: {theme.spec.name}"))


@theme_app.command("validate")
def validate_cmd(
    name: Annotated[str, typer.Argument(help="Theme name to validate")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
) -> None:
    """Validate a theme — schema, asset file existence, and consistency checks.

    Why: Agents and users need a fast pre-flight check before referencing a
         theme in a generation run (missing LoRA files fail at generation time).
    What: Loads the theme (which validates schema), then checks that all
         resolved lora_paths and redux_reference_images actually exist on disk.
         Reports all issues found. Exits 0 if valid, 1 if any issues found.
    Test: Invoke with "example-noir" (no heavy assets) → valid, exit 0.
         Invoke with a theme whose lora_path points to a missing file → exit 1,
         output contains "not found". Invoke with unknown name → exit 1.
    """
    try:
        theme = find_theme(name)
    except ThemeLoadError as exc:
        if json_output:
            print(json.dumps({"valid": False, "errors": [str(exc)]}, indent=2))
        else:
            rprint(f"[red]Error loading theme {name!r}:[/red] {exc}")
        raise typer.Exit(code=1)

    if theme is None:
        msg = f"Theme {name!r} not found."
        if json_output:
            print(json.dumps({"valid": False, "errors": [msg]}, indent=2))
        else:
            rprint(f"[red]{msg}[/red]")
        raise typer.Exit(code=1)

    errors: list[str] = []
    for p in theme.lora_paths:
        if not p.exists():
            errors.append(f"LoRA file not found: {p}")
    for p in theme.redux_reference_images:
        if not p.exists():
            errors.append(f"Redux reference image not found: {p}")

    if json_output:
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
    elif errors:
        rprint(f"[red]Theme {name!r} has {len(errors)} issue(s):[/red]")
        for e in errors:
            rprint(f"  [red]•[/red] {e}")
    else:
        rprint(f"[green]Theme {name!r} is valid.[/green]")

    if errors:
        raise typer.Exit(code=1)


__all__ = ["theme_app"]
