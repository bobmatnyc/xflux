"""Typer sub-app for 'xgen style' commands.

Why: Style-template management and application live under 'xgen style ...'
     to keep the top-level CLI clean, mirroring 'xgen preset ...'. Template
     list/show/validate are offline-safe (no MLX/mflux import); only `apply`
     triggers a real Kontext generation.
What: Defines style_app (Typer) with an `apply` command and a `template`
     sub-app (list, show, validate). All commands support --json for
     machine-readable output.
Test: See tests/test_styles_cli.py — 'style apply --help', 'style template
     list/show/validate --help' via CliRunner; assert exit_code == 0.
     'style template list' shows at least the 3 built-in templates.
     apply_style is monkeypatched so no model ever loads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from xgen.cli_config import resolve_config
from xgen.project.loader import find_project_root
from xgen.styles.loader import StyleTemplateLoadError, find_style_template, list_style_templates

style_app = typer.Typer(
    name="style",
    help=(
        "Apply reusable style templates (FLUX Kontext instruction bundles) to an "
        "image, and manage the template library. Search path (first match wins): "
        "./style-templates/<name>/template.yaml (project-local), "
        "~/Library/Application Support/xflux/style-templates/<name>/template.yaml "
        "(global), then package built-ins. Run 'xgen style template list' to see "
        "all available templates."
    ),
    no_args_is_help=True,
)

template_app = typer.Typer(
    name="template",
    help="Manage style templates: list, show, and validate.",
    no_args_is_help=True,
)
style_app.add_typer(template_app, name="template")


@style_app.command("apply")
def apply_cmd(
    template_name: Annotated[str, typer.Argument(help="Style template name to apply")],
    image: Annotated[
        Path,
        typer.Option("--image", "-i", help="Source image to stylize", exists=True),
    ],
    instruction_override: Annotated[
        str | None,
        typer.Option(
            "--instruction-override",
            help="Replace the template's instruction with this text for this run only",
        ),
    ] = None,
    guidance: Annotated[
        float | None,
        typer.Option("--guidance", help="Override the template's guidance scale"),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option("--steps", help="Override the template's inference steps"),
    ] = None,
    long_edge: Annotated[
        int | None,
        typer.Option(
            "--long-edge",
            "--size",
            min=256,
            max=2048,
            help=(
                "Override the render-canvas long-edge (px) for this run only. "
                "A source smaller than this is upscaled (Lanczos) before dispatch — "
                "dev-kontext preserves the source canvas, so this is the lever for "
                "enough resolution to render fine detail (e.g. dense pen-and-ink "
                "linework). Precedence: this flag > the template's own "
                "target_long_edge > the built-in default (1024)."
            ),
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON result"),
    ] = False,
) -> None:
    """Apply a named style template to an image via FLUX Kontext.

    Why: The CLI entry point for the "Apply Style" feature — calls
         apply_style() directly (in-process, not via HTTP), the same way
         `xflux photo develop` calls run_develop() directly.
    What: Resolves template_name via find_style_template (project -> global
         -> builtin), then calls xgen.styles.apply.apply_style with the
         resolved template and any overrides (including --long-edge, which
         maps to apply_style's target_long_edge keyword argument). Prints the
         output path (Rich panel) or, with --json, the ImageResult's JSON
         representation.
    Test: See tests/test_styles_cli.py — apply_style is monkeypatched so no
         model ever loads; asserts exit_code == 0 and the printed/JSON path
         matches the stub's returned ImageResult.path. Unknown template name
         -> exit_code == 1. --long-edge is forwarded as target_long_edge.
    """
    try:
        template = find_style_template(template_name, project_root=find_project_root(Path.cwd()))
    except StyleTemplateLoadError as exc:
        rprint(f"[red]Error loading style template {template_name!r}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if template is None:
        rprint(
            f"[red]Style template {template_name!r} not found.[/red]\n"
            "Run 'xgen style template list' to see available templates."
        )
        raise typer.Exit(code=1)

    from xgen.styles.apply import apply_style  # noqa: PLC0415 — lazy; keeps mflux out of --help

    try:
        result = apply_style(
            image,
            template=template,
            instruction_override=instruction_override,
            guidance=guidance,
            steps=steps,
            target_long_edge=long_edge,
            config=resolve_config(),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        rprint(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    lines = [
        "[green]Style applied[/green]",
        f"Template: {template.spec.name}",
        f"Model:    {result.model}",
        f"Seed:     {result.seed}",
        f"Size:     {result.width}x{result.height}",
        f"Path:     {result.path}",
    ]
    rprint(Panel.fit("\n".join(lines), title="xgen style apply"))


@template_app.command("list")
def list_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON array"),
    ] = False,
) -> None:
    """List all discovered style templates across project-local, global, and built-in roots.

    Why: Users need to know which style templates are available and whether
         they come from the current project, global store, or the built-in
         package set.
    What: Calls list_style_templates() and renders a Rich table (or JSON
         array). Each row shows name, source root, model, and a brief
         description.
    Test: Invoke via CliRunner; assert output contains at least one of the
         3 built-in template names. Invoke with --json; assert valid JSON
         array with "name" key.
    """
    templates = list_style_templates(project_root=find_project_root(Path.cwd()))

    if json_output:
        out = [
            {
                "name": t.spec.name,
                "source_root": t.source_root,
                "source_dir": str(t.source_dir),
                "model": t.spec.model,
                "steps": t.spec.steps,
                "guidance": t.spec.guidance,
                "target_long_edge": t.spec.target_long_edge,
                "description": t.spec.description,
                "tags": t.spec.tags,
                "has_reference_thumbnail": t.reference_thumbnail is not None,
            }
            for t in templates
        ]
        print(json.dumps(out, indent=2))
        return

    if not templates:
        rprint(
            "[yellow]No style templates found.[/yellow]\n"
            "Add templates to ./style-templates/<name>/template.yaml or "
            "~/Library/Application Support/xflux/style-templates/<name>/template.yaml"
        )
        return

    table = Table(title="Discovered Style Templates", show_header=True, header_style="bold cyan")
    table.add_column("Name", style="green")
    table.add_column("Root", style="dim")
    table.add_column("Model")
    table.add_column("Tags")
    table.add_column("Description")
    for t in templates:
        table.add_row(
            t.spec.name,
            t.source_root,
            t.spec.model,
            ", ".join(t.spec.tags) if t.spec.tags else "[dim]—[/dim]",
            t.spec.description.strip().split("\n")[0] if t.spec.description else "[dim]—[/dim]",
        )
    rprint(table)


@template_app.command("show")
def show_cmd(
    name: Annotated[str, typer.Argument(help="Style template name to show")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
) -> None:
    """Show resolved details of a named style template.

    Why: Before applying a template, users and agents need to inspect its
         full configuration including the resolved instruction and any
         resolved asset paths.
    What: Calls find_style_template(name) and renders a Rich panel or JSON
         with all spec fields and the resolved asset paths.
    Test: Invoke via CliRunner with "pen-ink-crosshatch-portrait"; assert
         output contains "dev-kontext" (model). Invoke with unknown name;
         assert exit_code == 1. Invoke with --json; assert valid JSON with
         "spec" key.
    """
    try:
        template = find_style_template(name, project_root=find_project_root(Path.cwd()))
    except StyleTemplateLoadError as exc:
        rprint(f"[red]Error loading style template {name!r}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if template is None:
        rprint(
            f"[red]Style template {name!r} not found.[/red]\n"
            "Run 'xgen style template list' to see available templates."
        )
        raise typer.Exit(code=1)

    if json_output:
        out: dict[str, object] = {
            "name": template.spec.name,
            "source_root": template.source_root,
            "source_dir": str(template.source_dir),
            "spec": template.spec.model_dump(),
            "resolved_reference_thumbnail": (
                str(template.reference_thumbnail) if template.reference_thumbnail else None
            ),
            "resolved_example_image": (
                str(template.example_image) if template.example_image else None
            ),
        }
        print(json.dumps(out, indent=2))
        return

    # Lazy import: keeps 'template show' (and --help) free of the
    # xgen.dispatch/generators import chain that xgen.styles.apply pulls in —
    # this is only a plain int constant, not a real generation trigger.
    from xgen.styles.apply import DEFAULT_TARGET_LONG_EDGE  # noqa: PLC0415

    target_long_edge_line = (
        f"{template.spec.target_long_edge}px"
        if template.spec.target_long_edge is not None
        else f"[dim]{DEFAULT_TARGET_LONG_EDGE}px (built-in default)[/dim]"
    )
    lines: list[str] = [
        f"[bold]Name:[/bold]        {template.spec.name}",
        f"[bold]Source:[/bold]      {template.source_root} ({template.source_dir})",
        f"[bold]Description:[/bold] {template.spec.description.strip() or '[dim]—[/dim]'}",
        "",
        f"[bold]Model:[/bold]       {template.spec.model}",
        f"[bold]Steps:[/bold]       "
        f"{template.spec.steps if template.spec.steps is not None else '[dim]model default[/dim]'}",
        f"[bold]Guidance:[/bold]    "
        f"{template.spec.guidance if template.spec.guidance is not None else '[dim]model default[/dim]'}",
        f"[bold]Long edge:[/bold]   {target_long_edge_line}",
        f"[bold]Tags:[/bold]        {', '.join(template.spec.tags) or '[dim]—[/dim]'}",
        "",
        f"[bold]Instruction:[/bold] {template.spec.instruction.strip()}",
        "",
        f"[bold]Reference thumbnail:[/bold] {template.reference_thumbnail or '[dim]none[/dim]'}",
        f"[bold]Example image:[/bold]       {template.example_image or '[dim]none[/dim]'}",
    ]
    rprint(Panel.fit("\n".join(lines), title=f"Style template: {template.spec.name}"))


@template_app.command("validate")
def validate_cmd(
    name: Annotated[str, typer.Argument(help="Style template name to validate")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
) -> None:
    """Validate a style template — schema, asset file existence, and consistency checks.

    Why: Agents and users need a fast pre-flight check before referencing a
         template in an apply run (a missing reference thumbnail fails at
         apply time otherwise).
    What: Loads the template (which validates schema), then checks that a
         resolved reference_thumbnail/example_image actually exists on disk
         when set. Reports all issues found. Exits 0 if valid, 1 if any
         issues found.
    Test: Invoke with "pen-ink-crosshatch-portrait" -> valid, exit 0.
         Invoke with a template whose reference_thumbnail points to a
         missing file -> exit 1, output contains "not found". Invoke with
         unknown name -> exit 1.
    """
    try:
        template = find_style_template(name, project_root=find_project_root(Path.cwd()))
    except StyleTemplateLoadError as exc:
        if json_output:
            print(json.dumps({"valid": False, "errors": [str(exc)]}, indent=2))
        else:
            rprint(f"[red]Error loading style template {name!r}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if template is None:
        msg = f"Style template {name!r} not found."
        if json_output:
            print(json.dumps({"valid": False, "errors": [msg]}, indent=2))
        else:
            rprint(f"[red]{msg}[/red]")
        raise typer.Exit(code=1)

    errors: list[str] = []
    if template.reference_thumbnail is not None and not template.reference_thumbnail.exists():
        errors.append(f"Reference thumbnail not found: {template.reference_thumbnail}")
    if template.example_image is not None and not template.example_image.exists():
        errors.append(f"Example image not found: {template.example_image}")

    if json_output:
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
    elif errors:
        rprint(f"[red]Style template {name!r} has {len(errors)} issue(s):[/red]")
        for e in errors:
            rprint(f"  [red]•[/red] {e}")
    else:
        rprint(f"[green]Style template {name!r} is valid.[/green]")

    if errors:
        raise typer.Exit(code=1)


__all__ = ["style_app"]
