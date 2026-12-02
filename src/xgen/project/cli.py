"""Typer sub-app for xgen project — narrative pipeline CRUD and planning.

Why: All project pipeline commands live under 'xgen project ...' to keep the
     top-level CLI clean. No MLX/mflux imports here — every command in this
     module is offline-safe and instant.
What: Defines project_app (Typer) and three nested sub-apps (character_app,
     scene_app, storyboard_app). Exports project_app for registration in
     xgen.cli. Every command supports --json for machine-readable output.
Test: Invoke each command via typer.testing.CliRunner with --help; assert
     exit_code == 0 and the expected flags appear.
     Invoke 'project init' in a tmp dir; assert xgen-project.yaml is created.
     Invoke 'project validate --json' on a valid manifest; assert {"valid": true}.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from xgen.project.errors import ErrorCode, ProjectError
from xgen.project.hashing import hash_resolved_shot, hash_short
from xgen.project.loader import (
    MANIFEST_FILENAME,
    load_manifest,
    require_project_root,
    save_manifest,
    scaffold_project,
    validate_semantics,
)
from xgen.project.lockfile import (
    ShotLockEntry,
    classify_shot,
    load_lockfile,
    save_lockfile,
    update_lockfile_from_plan,
)
from xgen.project.output import clip_path as _clip_path
from xgen.project.output import still_path as _still_path
from xgen.project.resolve import ResolvedShot, resolve_all
from xgen.project.schema import (
    CameraAngle,
    CameraComposition,
    CameraLens,
    CameraMove,
    CameraMoveType,
    CameraSize,
    CameraSpec,
    Character,
    CharacterVariant,
    CharacterVariantKind,
    MotionConfig,
    MotionMethod,
    Scene,
    Shot,
    ShotOverrides,
    VideoOverrides,
)
from xgen.signal_guard import sigterm_as_keyboard_interrupt

if TYPE_CHECKING:
    from xgen.project.orchestrator import RenderClipResult

# ---------------------------------------------------------------------------
# Sub-apps
# ---------------------------------------------------------------------------

project_app = typer.Typer(
    name="project",
    help=(
        "Narrative pipeline: turn a versioned project manifest (characters, scenes, "
        "storyboard) into consistent stills and per-shot video, then assemble a film. "
        "Reference-image character consistency via qwen-edit + Wan I2V. Runs locally. "
        "Designed for agent use: --json output and --dry-run on every sub-command."
    ),
    no_args_is_help=True,
    add_completion=False,
)

character_app = typer.Typer(
    name="character",
    help="Manage characters in the project manifest (add, list, show).",
    no_args_is_help=True,
    add_completion=False,
)

scene_app = typer.Typer(
    name="scene",
    help="Manage scenes in the project manifest (add, list, show).",
    no_args_is_help=True,
    add_completion=False,
)

storyboard_app = typer.Typer(
    name="storyboard",
    help="Manage storyboard shots (add, list, show).",
    no_args_is_help=True,
    add_completion=False,
)

variant_app = typer.Typer(
    name="variant",
    help="Manage character variants (wardrobe, age, mood, injury, lighting, other).",
    no_args_is_help=True,
    add_completion=False,
)

project_app.add_typer(character_app, name="character")
project_app.add_typer(scene_app, name="scene")
project_app.add_typer(storyboard_app, name="storyboard")
character_app.add_typer(variant_app, name="variant")


# ---------------------------------------------------------------------------
# JSON / Rich output helpers
# ---------------------------------------------------------------------------


def _emit_json(data: dict[str, Any]) -> None:
    """Print a JSON dict to stdout and flush.

    Why: All --json commands share the same serialisation so agents get
         a consistent content-type.
    What: json.dumps with 2-space indent; print to stdout.
    Test: Capture stdout after _emit_json({"ok": True}); assert "ok" in text.
    """
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _handle_project_error(
    err: ProjectError,
    json_output: bool,
    command: str = "project",
) -> None:
    """Emit a structured error and exit with the error's exit code.

    Why: Every command catches ProjectError and routes to this helper so
         --json error output is consistent.
    What: In --json mode emits {ok:false, ...}; in Rich mode prints a red panel.
         Always raises typer.Exit with the error's exit_code.
    Test: Call with json_output=True; assert stdout is valid JSON with ok==False.
    """
    if json_output:
        _emit_json({**err.to_dict(), "command": command})
    else:
        rprint(f"[red bold]Error [{err.code.value}]:[/red bold] {err.message}")
        for issue in err.issues:
            loc = f" (at {issue.path})" if issue.path else ""
            rprint(f"  [red]• [{issue.code.value}]{loc}[/red] {issue.message}")
    raise typer.Exit(code=err.exit_code)


# ---------------------------------------------------------------------------
# project init
# ---------------------------------------------------------------------------


@project_app.command("init")
def project_init(
    path: Annotated[
        Path,
        typer.Argument(
            help="Directory to create the project in.",
        ),
    ],
    name: Annotated[
        str,
        typer.Option("--name", help="Project name (slug-safe). Default: directory name."),
    ] = "",
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing manifest."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be created without writing files."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the created paths as JSON."),
    ] = False,
) -> None:
    """Scaffold a new narrative project directory.

    Why: Creates a valid starter xgen-project.yaml, refs/ directory, and
         .gitignore so users can immediately begin declaring characters.
    What: Writes PATH/xgen-project.yaml (starter manifest), PATH/refs/,
         and PATH/.gitignore. Idempotent: refuses to overwrite an existing
         manifest unless --force is given.
    Test: Run in a tmp dir; assert xgen-project.yaml and refs/ exist.
         Run again without --force; expect non-zero exit.
    """
    effective_name = name or path.name

    if dry_run:
        plan_data = {
            "ok": True,
            "command": "init",
            "dry_run": True,
            "would_create": [
                str(path / MANIFEST_FILENAME),
                str(path / "refs"),
                str(path / ".gitignore"),
            ],
        }
        if json_output:
            _emit_json(plan_data)
        else:
            rprint(f"[dim]dry-run: would scaffold project in {path}[/dim]")
            rprint(f"  {path / MANIFEST_FILENAME}")
            rprint(f"  {path / 'refs'}/")
            rprint(f"  {path / '.gitignore'}")
        return

    try:
        created = scaffold_project(path, effective_name, force=force)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="init")
        return

    result = {
        "ok": True,
        "command": "init",
        "project": effective_name,
        "paths": {k: str(v) for k, v in created.items()},
    }
    if json_output:
        _emit_json(result)
    else:
        rprint(
            Panel.fit(
                f"[green]Project created[/green]\n"
                f"Manifest: {created['manifest']}\n"
                f"Refs dir: {created['refs_dir']}\n\n"
                f"Next steps:\n"
                f"  xgen project character add --id <id> --name <name> "
                f"--ref refs/<image.png>\n"
                f"  xgen project validate",
                title="xgen project init",
            )
        )


# ---------------------------------------------------------------------------
# project validate
# ---------------------------------------------------------------------------


@project_app.command("validate")
def project_validate(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit {valid, errors:[{code,message,path}]} as JSON."),
    ] = False,
) -> None:
    """Parse and schema-check the manifest without rendering.

    Why: Lets agents (and humans) verify a manifest is correct before spending
         compute on rendering.
    What: Checks schema version, unique ids, every shot's scene/characters
         resolve, every character ref file exists, frames is 4n+1 for wan
         backend, dimensions are even. Exit 0 if valid; non-zero otherwise.
    Test: Invoke on a valid manifest; assert exit 0 and "valid" in output.
         Invoke on a manifest with a missing ref; assert E_REF_MISSING in JSON.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="validate")
        return

    issues = validate_semantics(manifest, root)

    if issues:
        if json_output:
            _emit_json(
                {
                    "ok": False,
                    "command": "validate",
                    "valid": False,
                    "project": manifest.project.name,
                    "errors": [i.to_dict() for i in issues],
                }
            )
        else:
            rprint(f"[red bold]Validation failed:[/red bold] {len(issues)} issue(s)")
            for issue in issues:
                loc = f" [dim](at {issue.path})[/dim]" if issue.path else ""
                rprint(f"  [red]• [{issue.code.value}]{loc}[/red] {issue.message}")
        raise typer.Exit(code=3)

    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "validate",
                "valid": True,
                "project": manifest.project.name,
                "characters": len(manifest.characters),
                "scenes": len(manifest.scenes),
                "shots": len(manifest.storyboard),
                "errors": [],
            }
        )
    else:
        rprint(
            Panel.fit(
                f"[green]Manifest valid[/green]\n"
                f"Project: {manifest.project.name}\n"
                f"Characters: {len(manifest.characters)}  "
                f"Scenes: {len(manifest.scenes)}  "
                f"Shots: {len(manifest.storyboard)}",
                title="xgen project validate",
            )
        )


# ---------------------------------------------------------------------------
# character sub-commands
# ---------------------------------------------------------------------------


@character_app.command("add")
def character_add(
    id_: Annotated[str, typer.Option("--id", help="Stable character id (required, unique).")],
    name: Annotated[str, typer.Option("--name", help="Display name.")] = "",
    description: Annotated[
        str, typer.Option("--description", help="Identity description used in prompts.")
    ] = "",
    refs: Annotated[
        list[str],
        typer.Option(
            "--ref",
            help="Reference image path (repeatable; first is the primary anchor).",
        ),
    ] = [],
    ref_strength: Annotated[
        float,
        typer.Option("--ref-strength", help="Identity-preservation strength 0..1 (default 0.75)."),
    ] = 0.75,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Per-character t2i model override."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Fixed identity seed override."),
    ] = None,
    style: Annotated[
        str | None,
        typer.Option("--style", help="Style tokens appended to every prompt for this character."),
    ] = None,
    prompt_template: Annotated[
        str | None,
        typer.Option("--prompt-template", help="Custom prompt template (str.format-style)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing character with the same id."),
    ] = False,
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the resulting character record as JSON."),
    ] = False,
) -> None:
    """Add or update a character in the manifest (non-interactive).

    Why: Lets agents declare characters with all their attributes in one
         idempotent call — no interactive prompts, safe to re-run.
    What: Creates or replaces the character entry with the given id. Saves
         the manifest. Exits non-zero if the id already exists and --force
         is not given.
    Test: Invoke with --id hero --name Hero; load manifest; assert character
         'hero' exists. Re-invoke with same id; expect non-zero without --force.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character add")
        return

    existing_ids = {c.id for c in manifest.characters}
    if id_ in existing_ids and not force:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_DUPLICATE_ID,
                f"Character {id_!r} already exists. Use --force to overwrite.",
            ),
            json_output,
            command="character add",
        )
        return

    char = Character(
        id=id_,
        name=name,
        description=description,
        refs=[Path(r) for r in refs],
        ref_strength=ref_strength,
        model=model,
        seed=seed,
        style_tokens=style,
        prompt_template=prompt_template,
    )

    # Replace existing or append.
    new_chars = [c for c in manifest.characters if c.id != id_]
    new_chars.append(char)
    manifest = manifest.model_copy(update={"characters": new_chars})
    save_manifest(manifest, manifest_path)

    char_dict = char.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json({"ok": True, "command": "character add", "character": char_dict})
    else:
        rprint(
            Panel.fit(
                f"[green]Character added[/green]\n"
                f"id: {char.id}  name: {char.name or '—'}\n"
                f"refs: {len(char.refs)}  ref_strength: {char.ref_strength}",
                title="xgen project character add",
            )
        )


@character_app.command("list")
def character_list(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the character list as JSON."),
    ] = False,
) -> None:
    """List all characters defined in the manifest.

    Why: Quick overview for agents and humans to see what characters exist.
    What: Reads the manifest and prints id, name, ref count, ref_strength.
    Test: Add a character; invoke list --json; assert character appears in output.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character list")
        return

    chars = manifest.characters
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "character list",
                "count": len(chars),
                "characters": [c.model_dump(mode="json", exclude_none=True) for c in chars],
            }
        )
        return

    if not chars:
        rprint("[dim]No characters defined. Use 'xgen project character add --id ...'[/dim]")
        return

    table = Table(title="Characters", show_lines=True)
    table.add_column("id", style="cyan")
    table.add_column("name")
    table.add_column("refs", justify="right")
    table.add_column("ref_strength", justify="right")
    table.add_column("model")
    for c in chars:
        table.add_row(
            c.id,
            c.name or "—",
            str(len(c.refs)),
            f"{c.ref_strength:.2f}",
            c.model or "—",
        )
    rprint(table)


@character_app.command("show")
def character_show(
    char_id: Annotated[str, typer.Argument(help="Character id to inspect.")],
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the character record as JSON."),
    ] = False,
) -> None:
    """Show the full record for a single character.

    Why: Agents need to inspect a character's refs and settings before deciding
         whether to add or update it.
    What: Finds the character by id and prints all fields.
    Test: Invoke show hero --json; assert result["character"]["id"] == "hero".
         Invoke show unknown; assert non-zero exit with E_NOT_FOUND.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character show")
        return

    char = next((c for c in manifest.characters if c.id == char_id), None)
    if char is None:
        _handle_project_error(
            ProjectError(ErrorCode.E_NOT_FOUND, f"Character {char_id!r} not found in manifest."),
            json_output,
            command="character show",
        )
        return

    char_dict = char.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json({"ok": True, "command": "character show", "character": char_dict})
    else:
        rprint(Panel.fit(json.dumps(char_dict, indent=2), title=f"character: {char.id}"))


# ---------------------------------------------------------------------------
# character variant sub-commands
# ---------------------------------------------------------------------------


@variant_app.command("add")
def variant_add(
    char_id: Annotated[
        str,
        typer.Argument(help="Character id to add the variant to."),
    ],
    variant_id: Annotated[
        str,
        typer.Option("--id", help="Stable variant id (unique within this character)."),
    ],
    kind: Annotated[
        CharacterVariantKind,
        typer.Option("--kind", help="Variant kind: wardrobe/age/mood/injury/lighting/other."),
    ] = CharacterVariantKind.other,
    description_delta: Annotated[
        str,
        typer.Option(
            "--description-delta",
            help="Additive description change appended to the base character description.",
        ),
    ] = "",
    refs: Annotated[
        list[str],
        typer.Option(
            "--ref",
            help="Reference image path(s) for this variant (repeatable). Overrides base refs.",
        ),
    ] = [],
    ref_strength: Annotated[
        float | None,
        typer.Option(
            "--ref-strength",
            help="Ref strength 0..1 for this variant. Inherits from base character if omitted.",
        ),
    ] = None,
    derived_from: Annotated[
        str | None,
        typer.Option(
            "--derived-from",
            help="Derive from another variant id (inherits its delta/refs, then applies this one).",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Fixed seed for variant generation."),
    ] = None,
    instruction: Annotated[
        str | None,
        typer.Option(
            "--instruction",
            help="Edit instruction for qwen-edit image-conditioning mode.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite if variant id already exists on this character."),
    ] = False,
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the resulting variant record as JSON."),
    ] = False,
) -> None:
    """Add or update a visual variant on an existing character.

    Why: A single character may appear in multiple costumes / ages / moods.
         Variants allow 'char@variant' shorthand in shot.characters so the
         correct description delta and refs are used automatically.
    What: Appends (or replaces with --force) a CharacterVariant on the
         character's variants list and saves the manifest.
    Test: variant add ada --id winter_coat --kind wardrobe --description-delta
         "wearing a heavy winter coat"; character show ada --json; assert
         variants list contains {id: "winter_coat"}.
    """
    from xgen.project.errors import ErrorCode, ProjectError

    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character variant add")
        return

    char = next((c for c in manifest.characters if c.id == char_id), None)
    if char is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_NOT_FOUND,
                f"Character {char_id!r} not found in manifest.",
            ),
            json_output,
            command="character variant add",
        )
        return

    existing_variant_ids = {v.id for v in char.variants}
    if variant_id in existing_variant_ids and not force:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_VARIANT_EXISTS,
                f"Variant {variant_id!r} already exists on character {char_id!r}. "
                "Use --force to overwrite.",
            ),
            json_output,
            command="character variant add",
        )
        return

    # Cycle check: derived_from must not be this variant_id or create a cycle.
    if derived_from is not None:
        if derived_from == variant_id:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_VARIANT_CYCLE,
                    f"Variant {variant_id!r} cannot derive from itself.",
                ),
                json_output,
                command="character variant add",
            )
            return
        if derived_from not in existing_variant_ids:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_VARIANT_UNKNOWN,
                    f"derived-from variant {derived_from!r} does not exist on "
                    f"character {char_id!r}.",
                ),
                json_output,
                command="character variant add",
            )
            return

    # derived_from defaults to "base" in the schema; only override when explicitly set.
    variant_kwargs: dict[str, object] = {
        "id": variant_id,
        "kind": kind,
        "description_delta": description_delta,
        "refs": [Path(r) for r in refs],
        "seed": seed,
        "instruction": instruction,
    }
    if ref_strength is not None:
        variant_kwargs["ref_strength"] = ref_strength
    if derived_from is not None:
        variant_kwargs["derived_from"] = derived_from
    variant = CharacterVariant(**variant_kwargs)

    new_variants = [v for v in char.variants if v.id != variant_id]
    new_variants.append(variant)
    new_char = char.model_copy(update={"variants": new_variants})
    new_chars = [c if c.id != char_id else new_char for c in manifest.characters]
    manifest = manifest.model_copy(update={"characters": new_chars})
    save_manifest(manifest, manifest_path)

    variant_dict = variant.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "character variant add",
                "char_id": char_id,
                "variant": variant_dict,
            }
        )
    else:
        rprint(
            Panel.fit(
                f"[green]Variant added[/green]\n"
                f"char: {char_id}  variant: {variant_id}  kind: {kind.value}\n"
                f"description_delta: {description_delta[:60] or '—'}",
                title="xgen project character variant add",
            )
        )


@variant_app.command("list")
def variant_list(
    char_id: Annotated[
        str,
        typer.Argument(help="Character id whose variants to list."),
    ],
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the variant list as JSON."),
    ] = False,
) -> None:
    """List all variants defined on a character.

    Why: Agents need to see what variants exist before adding 'char@variant'
         references in shot.characters.
    What: Prints id, kind, description_delta (truncated), derived_from for
         each variant on the given character.
    Test: Add a variant; variant list ada --json; assert count == 1.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character variant list")
        return

    char = next((c for c in manifest.characters if c.id == char_id), None)
    if char is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_NOT_FOUND,
                f"Character {char_id!r} not found in manifest.",
            ),
            json_output,
            command="character variant list",
        )
        return

    variants = char.variants
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "character variant list",
                "char_id": char_id,
                "count": len(variants),
                "variants": [v.model_dump(mode="json", exclude_none=True) for v in variants],
            }
        )
        return

    if not variants:
        rprint(
            f"[dim]No variants on {char_id!r}. Use 'xgen project character variant add ...'[/dim]"
        )
        return

    table = Table(title=f"Variants: {char_id}", show_lines=True)
    table.add_column("id", style="cyan")
    table.add_column("kind")
    table.add_column("delta")
    table.add_column("derived_from")
    for v in variants:
        delta = v.description_delta or "—"
        table.add_row(
            v.id,
            v.kind.value,
            (delta[:50] + "…") if len(delta) > 50 else delta,
            v.derived_from or "—",
        )
    rprint(table)


@variant_app.command("show")
def variant_show(
    char_id: Annotated[
        str,
        typer.Argument(help="Character id."),
    ],
    variant_id: Annotated[
        str,
        typer.Argument(help="Variant id to inspect."),
    ],
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the variant record as JSON."),
    ] = False,
) -> None:
    """Show the full record for a single character variant.

    Why: Agents inspect a variant's full settings before referencing it in shots.
    What: Finds the variant by char_id/variant_id and prints all fields.
    Test: variant show ada winter_coat --json; assert result["variant"]["id"] == "winter_coat".
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character variant show")
        return

    char = next((c for c in manifest.characters if c.id == char_id), None)
    if char is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_NOT_FOUND,
                f"Character {char_id!r} not found.",
            ),
            json_output,
            command="character variant show",
        )
        return

    variant = next((v for v in char.variants if v.id == variant_id), None)
    if variant is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_VARIANT_UNKNOWN,
                f"Variant {variant_id!r} not found on character {char_id!r}.",
            ),
            json_output,
            command="character variant show",
        )
        return

    variant_dict = variant.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "character variant show",
                "char_id": char_id,
                "variant": variant_dict,
            }
        )
    else:
        rprint(
            Panel.fit(
                json.dumps(variant_dict, indent=2),
                title=f"variant: {char_id}@{variant_id}",
            )
        )


# ---------------------------------------------------------------------------
# variant approve — promote a candidate to a versioned CharacterVariant ref
# ---------------------------------------------------------------------------


@variant_app.command("approve")
def variant_approve(
    char_id: Annotated[
        str,
        typer.Argument(help="Character id whose variant to create or update."),
    ],
    as_variant_id: Annotated[
        str,
        typer.Option("--as", help="Variant id to create or update (slug-safe)."),
    ],
    candidate: Annotated[
        str | None,
        typer.Option(
            "--candidate",
            help="Absolute path to the candidate image to approve.",
        ),
    ] = None,
    index: Annotated[
        int | None,
        typer.Option(
            "--index",
            help=(
                "Index of the candidate from the last 'character adjust' run "
                "(reads candidates.json sidecar)."
            ),
        ),
    ] = None,
    instruction: Annotated[
        str | None,
        typer.Option("--instruction", help="Lineage note: what this variant represents."),
    ] = None,
    derived_from: Annotated[
        str | None,
        typer.Option(
            "--derived-from",
            help="Lineage: parent variant id ('base' or a variant id).  "
            "Read from candidates.json when using --index; defaults to 'base'.",
        ),
    ] = None,
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the approved variant record as JSON."),
    ] = False,
) -> None:
    """Promote a candidate image to a versioned CharacterVariant ref.

    Why: After 'character adjust' generates candidates, the human picks the best
         and 'variant approve' copies it into refs/ with a versioned name, records
         lineage (parent, seed, instruction), and updates the manifest.
    What: Copies the candidate PNG to refs/{char_id}__{variant_id}__v{N}.png
         (version = 1 for new variants, previous+1 for existing).  Adds or updates
         the CharacterVariant in the manifest with refs, lineage, and approved_at.
         Saves the manifest.
    Test: After adjust+approve, load manifest; assert variant exists with version=1
         and refs pointing to the versioned ref.  Second approve bumps to version=2.
         Unknown candidate path raises E_CANDIDATE_NOT_FOUND.
    """
    if candidate is None and index is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_NOT_FOUND,
                "Provide either --candidate <path> or --index <N> to select a candidate.",
            ),
            json_output,
            command="character variant approve",
        )
        return
    if candidate is not None and index is not None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_NOT_FOUND,
                "Use either --candidate or --index, not both.",
            ),
            json_output,
            command="character variant approve",
        )
        return

    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character variant approve")
        return

    # Locate the character.
    char = next((c for c in manifest.characters if c.id == char_id), None)
    if char is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_CHARACTER_UNKNOWN,
                f"Character {char_id!r} not found in manifest.",
            ),
            json_output,
            command="character variant approve",
        )
        return

    # Resolve the candidate path and lineage from sidecar when using --index.
    sidecar_seed: int | None = None
    sidecar_derived_from: str | None = None
    sidecar_instruction: str | None = None

    if index is not None:
        from xgen.project.output import character_candidates_dir as _cands_dir  # noqa: PLC0415

        sidecar_path = _cands_dir(char_id, root) / "candidates.json"
        if not sidecar_path.exists():
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_CANDIDATE_NOT_FOUND,
                    f"No candidates.json found for character {char_id!r}. "
                    "Run 'character adjust' first.",
                ),
                json_output,
                command="character variant approve",
            )
            return
        try:
            sidecar_data: dict[str, object] = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_CANDIDATE_NOT_FOUND,
                    f"Failed to read candidates.json for {char_id!r}: {exc}",
                ),
                json_output,
                command="character variant approve",
            )
            return

        cand_list = sidecar_data.get("candidates", [])
        if not isinstance(cand_list, list):
            cand_list = []
        matched = next(
            (c for c in cand_list if isinstance(c, dict) and c.get("index") == index),
            None,
        )
        if matched is None:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_CANDIDATE_NOT_FOUND,
                    f"Index {index} not found in candidates.json for character {char_id!r}. "
                    f"Available indices: {[c.get('index') for c in cand_list if isinstance(c, dict)]}",
                ),
                json_output,
                command="character variant approve",
            )
            return

        candidate = str(matched.get("path", ""))
        seed_val = matched.get("seed")
        sidecar_seed = int(seed_val) if isinstance(seed_val, int | float) else None
        sidecar_derived_from = str(sidecar_data.get("source", "base"))
        sidecar_instruction = str(sidecar_data.get("instruction", "")) or None

    # Verify candidate file exists.
    assert candidate is not None  # narrowed above
    candidate_path = Path(candidate)
    if not candidate_path.exists():
        _handle_project_error(
            ProjectError(
                ErrorCode.E_CANDIDATE_NOT_FOUND,
                f"Candidate image not found: {candidate_path}",
            ),
            json_output,
            command="character variant approve",
        )
        return

    # Determine version (1 for new; existing+1 for update).
    existing_variant = next((v for v in char.variants if v.id == as_variant_id), None)
    new_version = 1 if existing_variant is None else existing_variant.version + 1

    # Copy candidate to versioned ref path.
    import shutil  # noqa: PLC0415
    from datetime import UTC, datetime  # noqa: PLC0415

    from xgen.project.output import (  # noqa: PLC0415
        character_ref_versioned_path as _ref_versioned,
    )

    ref_dest = _ref_versioned(char_id, as_variant_id, new_version, root)
    ref_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(candidate_path), str(ref_dest))

    # Resolve lineage fields: explicit flags override sidecar values.
    effective_derived_from = derived_from or sidecar_derived_from or "base"
    effective_instruction = instruction or sidecar_instruction
    approved_at = datetime.now(UTC).replace(microsecond=0).isoformat()

    # Build the updated CharacterVariant.
    variant_kwargs: dict[str, object] = {
        "id": as_variant_id,
        "version": new_version,
        "refs": [ref_dest.relative_to(root)],
        "derived_from": effective_derived_from,
        "derived_via": "qwen-edit",
        "approved_at": approved_at,
    }
    if effective_instruction is not None:
        variant_kwargs["instruction"] = effective_instruction
    if sidecar_seed is not None:
        variant_kwargs["seed"] = sidecar_seed
    if existing_variant is not None:
        # Preserve kind and description_delta from the existing variant.
        variant_kwargs["kind"] = existing_variant.kind
        variant_kwargs["description_delta"] = existing_variant.description_delta
        if existing_variant.ref_strength is not None:
            variant_kwargs["ref_strength"] = existing_variant.ref_strength

    new_variant = CharacterVariant(**variant_kwargs)

    # Update manifest: replace or append the variant.
    new_variants = [v for v in char.variants if v.id != as_variant_id]
    new_variants.append(new_variant)
    new_char = char.model_copy(update={"variants": new_variants})
    new_chars = [c if c.id != char_id else new_char for c in manifest.characters]
    manifest = manifest.model_copy(update={"characters": new_chars})
    save_manifest(manifest, manifest_path)

    variant_dict = new_variant.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "character variant approve",
                "char_id": char_id,
                "variant_id": as_variant_id,
                "version": new_version,
                "ref_path": str(ref_dest),
                "variant": variant_dict,
            }
        )
    else:
        rprint(
            Panel.fit(
                f"[green]Variant approved (v{new_version})[/green]\n"
                f"char: {char_id}  variant: {as_variant_id}\n"
                f"ref: {ref_dest}\n"
                f"derived_from: {effective_derived_from}\n"
                f"approved_at: {approved_at}",
                title="xgen project character variant approve",
            )
        )


# ---------------------------------------------------------------------------
# character adjust — generate N candidate edits via qwen-edit
# ---------------------------------------------------------------------------

#: Seed spacing between candidates (matches project defaults.seed_step = 100).
_ADJUST_SEED_STEP: int = 100


@character_app.command("adjust")
def character_adjust(
    char_id: Annotated[
        str,
        typer.Argument(help="Character id to adjust."),
    ],
    instruction: Annotated[
        str,
        typer.Option("--instruction", help="Edit instruction for qwen-edit (what to change)."),
    ],
    from_source: Annotated[
        str,
        typer.Option(
            "--from",
            help=(
                "Source: 'base' uses character.refs[0]; a variant id uses that variant's first ref."
            ),
        ),
    ] = "base",
    count: Annotated[
        int,
        typer.Option("--count", help="Number of candidate images to generate (default 3)."),
    ] = 3,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Base seed; candidate i uses seed + i*100 for deterministic reproduction.",
        ),
    ] = 0,
    low_ram: Annotated[
        bool,
        typer.Option("--low-ram", help="Evict model + clear MLX cache after each generation."),
    ] = False,
    max_rss: Annotated[
        float | None,
        typer.Option("--max-rss", help="RSS watchdog ceiling in GB (os._exit(137) if exceeded)."),
    ] = None,
    max_memory: Annotated[
        float | None,
        typer.Option("--max-memory", help="MLX soft memory limit in GB."),
    ] = None,
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit candidate list as JSON."),
    ] = False,
) -> None:
    """Generate N candidate stills for a character via qwen-edit.

    Why: Human-in-the-loop character building — generate a set of edit candidates
         from the character's base ref (or a named variant's ref), then review and
         promote the best with 'xgen project character variant approve'.
    What: Resolves the source ref (base or variant), acquires the render lock,
         generates --count candidates with deterministic seeds (seed + i*100),
         writes each to output/character/{char_id}/candidates/ with a sidecar
         candidates.json, and emits the list.
    Test: Mock MFluxImageGenerator; invoke adjust; assert count calls with
         model=="qwen-edit" and image_path==source ref. Assert seeds differ by 100.
         Assert --json output is list of {index, seed, path} dicts.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="character adjust")
        return

    # Locate the character.
    char = next((c for c in manifest.characters if c.id == char_id), None)
    if char is None:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_CHARACTER_UNKNOWN,
                f"Character {char_id!r} not found in manifest.",
            ),
            json_output,
            command="character adjust",
        )
        return

    # Resolve the source reference image.
    source_label = from_source
    if from_source == "base":
        if not char.refs:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_REF_MISSING,
                    f"Character {char_id!r} has no base refs. "
                    "Add at least one ref with 'character add --ref ...'.",
                ),
                json_output,
                command="character adjust",
            )
            return
        source_ref = root / char.refs[0]
    else:
        src_variant = next((v for v in char.variants if v.id == from_source), None)
        if src_variant is None:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_VARIANT_UNKNOWN,
                    f"Variant {from_source!r} not found on character {char_id!r}.",
                ),
                json_output,
                command="character adjust",
            )
            return
        if not src_variant.refs:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_REF_MISSING,
                    f"Variant {from_source!r} on character {char_id!r} has no refs. "
                    "Approve a candidate first to attach a ref.",
                ),
                json_output,
                command="character adjust",
            )
            return
        source_ref = root / src_variant.refs[0]

    # Prepare candidates directory (lazy output import keeps --help fast).
    from xgen.project.output import (  # noqa: PLC0415
        character_candidate_path as _cand_path,
    )
    from xgen.project.output import (
        character_candidates_dir as _cands_dir,
    )

    cands_dir = _cands_dir(char_id, root)
    cands_dir.mkdir(parents=True, exist_ok=True)

    # Build AppConfig (lazy — keeps 'xgen project --help' fast).
    from xgen.config import AppConfig  # noqa: PLC0415

    config = AppConfig(
        _env_file=None,
        low_ram=low_ram,
        max_rss_gb=max_rss,
        max_memory_gb=max_memory,
    )

    from xgen.models import GenerationRequest  # noqa: PLC0415
    from xgen.render_lock import render_lock  # noqa: PLC0415

    candidates: list[dict[str, object]] = []
    errors: list[str] = []

    # Acquire render lock before loading the model.
    with render_lock(config):
        from xgen.generators.image import MFluxImageGenerator  # noqa: PLC0415

        gen = MFluxImageGenerator(config=config)

        for i in range(count):
            seed_i = seed + i * _ADJUST_SEED_STEP
            canon_path = _cand_path(char_id, i, seed_i, root)
            canon_path.parent.mkdir(parents=True, exist_ok=True)

            req = GenerationRequest(
                prompt=instruction,
                seed=seed_i,
                model="qwen-edit",
                image_path=str(source_ref.resolve()),
                output_dir=canon_path.parent,
                metadata=False,
            )

            try:
                result = gen.generate(req)
                # Move generated file to the canonical candidate path.
                if result.path.resolve() != canon_path.resolve():
                    result.path.rename(canon_path)
                candidates.append({"index": i, "seed": seed_i, "path": str(canon_path)})
            except Exception as exc:
                errors.append(f"candidate {i} (seed={seed_i}): {exc}")

    # Write sidecar JSON so 'variant approve --index N' can resolve by index.
    sidecar: dict[str, object] = {
        "char_id": char_id,
        "instruction": instruction,
        "source": source_label,
        "source_ref": str(source_ref.resolve()),
        "candidates": candidates,
    }
    sidecar_path = cands_dir / "candidates.json"
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    if json_output:
        _emit_json(
            {
                "ok": not bool(errors),
                "command": "character adjust",
                "char_id": char_id,
                "instruction": instruction,
                "source": source_label,
                "candidates": candidates,
                "errors": errors,
            }
        )
    else:
        if candidates:
            body = "\n".join(f"  [{c['index']}] seed={c['seed']}  {c['path']}" for c in candidates)
            if errors:
                body += "\n[red]" + "\n".join(f"  error: {e}" for e in errors) + "[/red]"
            rprint(
                Panel.fit(
                    f"[green]{len(candidates)} candidate(s) generated[/green]\n{body}",
                    title=f"xgen project character adjust: {char_id}",
                )
            )
        else:
            rprint(
                f"[red bold]All {count} candidates failed.[/red bold]\n"
                + "\n".join(f"  {e}" for e in errors)
            )
        if errors:
            raise typer.Exit(code=6)


# ---------------------------------------------------------------------------
# scene sub-commands
# ---------------------------------------------------------------------------


@scene_app.command("add")
def scene_add(
    id_: Annotated[str, typer.Option("--id", help="Stable scene id (required, unique).")],
    setting: Annotated[str, typer.Option("--setting", help="Setting / location description.")] = "",
    lighting: Annotated[str, typer.Option("--lighting", help="Lighting description.")] = "",
    composition: Annotated[
        str, typer.Option("--composition", help="Framing / composition notes.")
    ] = "",
    style: Annotated[str, typer.Option("--style", help="Visual style tokens for the scene.")] = "",
    style_ref: Annotated[
        str | None,
        typer.Option("--style-ref", help="Optional style-anchor image path."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing scene with the same id."),
    ] = False,
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the resulting scene record as JSON."),
    ] = False,
) -> None:
    """Add or update a scene in the manifest (non-interactive).

    Why: Agents declare scenes with all attributes in one call; --force makes
         the operation idempotent for re-runs.
    What: Creates or replaces the scene entry with the given id and saves.
    Test: Invoke scene add --id rooftop --setting "rooftop at night"; load
         manifest; assert scene 'rooftop' has correct setting.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="scene add")
        return

    if id_ in {s.id for s in manifest.scenes} and not force:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_DUPLICATE_ID,
                f"Scene {id_!r} already exists. Use --force to overwrite.",
            ),
            json_output,
            command="scene add",
        )
        return

    scene = Scene(
        id=id_,
        setting=setting,
        lighting=lighting,
        composition=composition,
        style=style,
        style_ref=Path(style_ref) if style_ref else None,
    )

    new_scenes = [s for s in manifest.scenes if s.id != id_]
    new_scenes.append(scene)
    manifest = manifest.model_copy(update={"scenes": new_scenes})
    save_manifest(manifest, manifest_path)

    scene_dict = scene.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json({"ok": True, "command": "scene add", "scene": scene_dict})
    else:
        rprint(
            Panel.fit(
                f"[green]Scene added[/green]\nid: {scene.id}\nsetting: {scene.setting or '—'}",
                title="xgen project scene add",
            )
        )


@scene_app.command("list")
def scene_list(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the scene list as JSON."),
    ] = False,
) -> None:
    """List all scenes defined in the manifest.

    Why: Quick overview of available scenes for agent decision-making.
    What: Prints id, setting (truncated), lighting, style for each scene.
    Test: Add a scene; invoke list --json; assert scene appears in output.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="scene list")
        return

    scenes = manifest.scenes
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "scene list",
                "count": len(scenes),
                "scenes": [s.model_dump(mode="json", exclude_none=True) for s in scenes],
            }
        )
        return

    if not scenes:
        rprint("[dim]No scenes defined. Use 'xgen project scene add --id ...'[/dim]")
        return

    table = Table(title="Scenes", show_lines=True)
    table.add_column("id", style="cyan")
    table.add_column("setting")
    table.add_column("lighting")
    table.add_column("style")
    for s in scenes:
        table.add_row(
            s.id,
            (s.setting[:50] + "…") if len(s.setting) > 50 else s.setting,
            s.lighting[:40] if s.lighting else "—",
            s.style[:40] if s.style else "—",
        )
    rprint(table)


@scene_app.command("show")
def scene_show(
    scene_id: Annotated[str, typer.Argument(help="Scene id to inspect.")],
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the scene record as JSON."),
    ] = False,
) -> None:
    """Show the full record for a single scene.

    Why: Agents need to inspect a scene's settings before assigning shots.
    What: Finds the scene by id and prints all fields.
    Test: show rooftop --json; assert result["scene"]["id"] == "rooftop".
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="scene show")
        return

    scene = next((s for s in manifest.scenes if s.id == scene_id), None)
    if scene is None:
        _handle_project_error(
            ProjectError(ErrorCode.E_NOT_FOUND, f"Scene {scene_id!r} not found."),
            json_output,
            command="scene show",
        )
        return

    scene_dict = scene.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json({"ok": True, "command": "scene show", "scene": scene_dict})
    else:
        rprint(Panel.fit(json.dumps(scene_dict, indent=2), title=f"scene: {scene.id}"))


# ---------------------------------------------------------------------------
# storyboard sub-commands
# ---------------------------------------------------------------------------


@storyboard_app.command("add")
def storyboard_add(
    id_: Annotated[str, typer.Option("--id", help="Stable shot id (required, unique).")],
    scene: Annotated[str, typer.Option("--scene", help="Scene id this shot belongs to.")],
    characters: Annotated[
        list[str],
        typer.Option(
            "--character",
            help=(
                "Character id (or 'char@variant') in this shot (repeatable). "
                "Example: --character ada@winter_coat"
            ),
        ),
    ] = [],
    action: Annotated[str, typer.Option("--action", help="What happens in the shot.")] = "",
    camera: Annotated[
        str,
        typer.Option("--camera", help="Free-text camera note (legacy / simple use)."),
    ] = "",
    camera_size: Annotated[
        CameraSize | None,
        typer.Option(
            "--camera-size",
            help="Shot size: EWS WS LS MLS MS MCU CU ECU. Overrides --camera for structured spec.",
        ),
    ] = None,
    camera_angle: Annotated[
        CameraAngle | None,
        typer.Option(
            "--camera-angle",
            help="Camera angle: eye_level low high dutch birds_eye worms_eye ots.",
        ),
    ] = None,
    camera_move: Annotated[
        CameraMoveType | None,
        typer.Option(
            "--camera-move",
            help=(
                "Camera move type: static pan tilt dolly push_in pull_out truck track "
                "pedestal zoom crane jib orbit arc handheld steadicam."
            ),
        ),
    ] = None,
    camera_composition: Annotated[
        CameraComposition | None,
        typer.Option(
            "--camera-composition",
            help="Composition: rule_of_thirds centered golden frame_in_frame leading_lines.",
        ),
    ] = None,
    camera_lens: Annotated[
        CameraLens | None,
        typer.Option(
            "--camera-lens",
            help="Lens character: ultrawide wide normal short_tele telephoto.",
        ),
    ] = None,
    camera_notes: Annotated[
        str | None,
        typer.Option("--camera-notes", help="Free-text notes added to a structured CameraSpec."),
    ] = None,
    motion_method: Annotated[
        MotionMethod | None,
        typer.Option(
            "--motion-method",
            help="Motion method: none kenburns interpolate wan.",
        ),
    ] = None,
    pose: Annotated[
        str | None,
        typer.Option("--pose", help="Character pose notes."),
    ] = None,
    frames: Annotated[
        int | None,
        typer.Option("--frames", help="Frame count (wan: 4n+1; mflux: keyframes)."),
    ] = None,
    duration: Annotated[
        float | None,
        typer.Option("--duration", help="Informational duration in seconds."),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="wan | mflux backend override for this shot."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Still model override."),
    ] = None,
    width: Annotated[
        int | None,
        typer.Option("--width", help="Width override (rounded to even)."),
    ] = None,
    height: Annotated[
        int | None,
        typer.Option("--height", help="Height override (rounded to even)."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Shot seed override."),
    ] = None,
    continuity_from: Annotated[
        str | None,
        typer.Option("--continuity-from", help="Reuse a prior shot's still as img2img base."),
    ] = None,
    after: Annotated[
        str | None,
        typer.Option("--after", help="Insert after shot ID (ordering). Default: append."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing shot with the same id."),
    ] = False,
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the resulting shot record as JSON."),
    ] = False,
) -> None:
    """Add or update a shot in the storyboard (non-interactive).

    Why: Agents add shots with all attributes in one atomic call; ordering is
         deterministic via --after or append-by-default.
    What: Creates a Shot with optional ShotOverrides (model, dimensions, seed,
         video config) and optional structured CameraSpec (--camera-size etc.).
         Characters may use 'char@variant' shorthand. Inserts after the shot
         named by --after, or appends.
    Test: Add shot s01; load manifest; assert storyboard[0].id == "s01".
         Add shot s02 --after s01; assert storyboard order [s01, s02].
         Add shot s03 --character ada@winter_coat; assert characters contains
         "ada@winter_coat".
         Add shot s04 --camera-size MS --camera-move push_in; load manifest;
         assert shot.camera is a CameraSpec with size==MS.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="storyboard add")
        return

    if id_ in {s.id for s in manifest.storyboard} and not force:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_DUPLICATE_ID,
                f"Shot {id_!r} already exists. Use --force to overwrite.",
            ),
            json_output,
            command="storyboard add",
        )
        return

    # Build optional overrides
    video_override = (
        VideoOverrides(backend=backend, frames=frames, fps=None) if backend is not None else None
    )
    overrides: ShotOverrides | None = None
    if any(v is not None for v in [model, width, height, seed, video_override]):
        overrides = ShotOverrides(
            model=model,
            width=width,
            height=height,
            seed=seed,
            video=video_override,
        )

    # Resolve camera: structured spec takes precedence over free-text --camera.
    camera_field: CameraSpec | str | None
    _has_structured = any(
        v is not None
        for v in [
            camera_size,
            camera_angle,
            camera_move,
            camera_composition,
            camera_lens,
            camera_notes,
        ]
    )
    if _has_structured:
        move_obj: CameraMove | None = (
            CameraMove(type=camera_move) if camera_move is not None else None
        )
        # Only pass kwargs that were explicitly set; rely on CameraSpec defaults for
        # anything left at None so pydantic doesn't reject unset enum fields.
        cam_kwargs: dict[str, object] = {}
        if camera_size is not None:
            cam_kwargs["size"] = camera_size
        if camera_angle is not None:
            cam_kwargs["angle"] = camera_angle
        if camera_composition is not None:
            cam_kwargs["composition"] = camera_composition
        if camera_lens is not None:
            cam_kwargs["lens"] = camera_lens
        if move_obj is not None:
            cam_kwargs["move"] = move_obj
        if camera_notes is not None:
            cam_kwargs["notes"] = camera_notes
        camera_field = CameraSpec(**cam_kwargs)
    elif camera:
        camera_field = camera
    else:
        camera_field = None

    # Build MotionConfig if --motion-method given.
    motion_obj: MotionConfig | None = (
        MotionConfig(method=motion_method) if motion_method is not None else None
    )

    shot = Shot(
        id=id_,
        scene=scene,
        characters=list(characters),
        action=action,
        camera=camera_field,
        pose=pose,
        frames=frames,
        duration_s=duration,
        overrides=overrides,
        continuity_from=continuity_from,
        motion=motion_obj,
    )

    # Remove existing entry with same id (for --force update).
    board = [s for s in manifest.storyboard if s.id != id_]

    if after is not None:
        after_idx = next((i for i, s in enumerate(board) if s.id == after), None)
        if after_idx is None:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_SHOT_UNKNOWN,
                    f"--after: shot {after!r} not found in storyboard.",
                ),
                json_output,
                command="storyboard add",
            )
            return
        board.insert(after_idx + 1, shot)
    else:
        board.append(shot)

    manifest = manifest.model_copy(update={"storyboard": board})
    save_manifest(manifest, manifest_path)

    shot_dict = shot.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json({"ok": True, "command": "storyboard add", "shot": shot_dict})
    else:
        rprint(
            Panel.fit(
                f"[green]Shot added[/green]\n"
                f"id: {shot.id}  scene: {shot.scene}  "
                f"characters: {shot.characters or '—'}",
                title="xgen project storyboard add",
            )
        )


@storyboard_app.command("list")
def storyboard_list(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the shot list as JSON."),
    ] = False,
) -> None:
    """List all shots in the storyboard (in order).

    Why: Agents need to see the ordered storyboard to verify shot IDs and
         ordering before planning or rendering.
    What: Prints index, id, scene, character count, frames for each shot.
    Test: Add two shots; list --json; assert count == 2 and order is preserved.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="storyboard list")
        return

    shots = manifest.storyboard
    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "storyboard list",
                "count": len(shots),
                "shots": [s.model_dump(mode="json", exclude_none=True) for s in shots],
            }
        )
        return

    if not shots:
        rprint("[dim]No shots defined. Use 'xgen project storyboard add --id ...'[/dim]")
        return

    table = Table(title="Storyboard", show_lines=True)
    table.add_column("#", justify="right", style="dim")
    table.add_column("id", style="cyan")
    table.add_column("scene")
    table.add_column("characters")
    table.add_column("frames", justify="right")
    table.add_column("action")
    for i, s in enumerate(shots):
        table.add_row(
            str(i),
            s.id,
            s.scene,
            ", ".join(s.characters) or "—",
            str(s.frames) if s.frames is not None else "—",
            (s.action[:40] + "…") if len(s.action) > 40 else s.action or "—",
        )
    rprint(table)


@storyboard_app.command("show")
def storyboard_show(
    shot_id: Annotated[str, typer.Argument(help="Shot id to inspect.")],
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the shot record as JSON."),
    ] = False,
) -> None:
    """Show the full record for a single shot.

    Why: Agents inspect a shot's settings before planning or rendering.
    What: Finds the shot by id and prints all fields including overrides.
    Test: storyboard show s01 --json; assert result["shot"]["id"] == "s01".
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="storyboard show")
        return

    shot = next((s for s in manifest.storyboard if s.id == shot_id), None)
    if shot is None:
        _handle_project_error(
            ProjectError(ErrorCode.E_NOT_FOUND, f"Shot {shot_id!r} not found."),
            json_output,
            command="storyboard show",
        )
        return

    shot_dict = shot.model_dump(mode="json", exclude_none=True)
    if json_output:
        _emit_json({"ok": True, "command": "storyboard show", "shot": shot_dict})
    else:
        rprint(Panel.fit(json.dumps(shot_dict, indent=2), title=f"shot: {shot.id}"))


# ---------------------------------------------------------------------------
# project plan
# ---------------------------------------------------------------------------

#: Rough per-shot time estimates (minutes) for the cost summary.
_ESTIMATE_WAN_MIN: int = 12
_ESTIMATE_STILL_MIN: int = 8


@project_app.command("plan")
def project_plan(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    shot_ids: Annotated[
        list[str],
        typer.Option("--shot", help="Specific shot id(s) to plan (repeatable)."),
    ] = [],
    all_shots: Annotated[
        bool,
        typer.Option("--all", help="Plan all shots (default when --shot not given)."),
    ] = False,
    preview: Annotated[
        bool,
        typer.Option(
            "--preview",
            help=(
                "Show preview-mode dimensions and model in the plan (lower res, "
                "fewer steps — fast proofing pass)."
            ),
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the full plan as JSON."),
    ] = False,
) -> None:
    """Resolve the pipeline DAG and print what would render — like terraform plan.

    Why: Lets agents observe the full resolved plan (seeds, models, dimensions,
         cost estimate) before committing compute to rendering.
    What: Resolves each shot's effective settings via the inheritance chain,
         computes the input hash, and emits a per-shot plan with a summary cost
         estimate (N stills × ~8 min, M wan clips × ~12 min). NO generation.
         Also writes the planned hashes to xgen-project.lock.json.
         --preview shows downscaled preview dimensions and preview model.
    Test: Invoke on a valid manifest; assert ok==true and "shots" in JSON.
         Assert each shot entry has seed, model, hash fields.
         Invoke with --preview; assert preview_width < width in each shot.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="plan")
        return

    all_resolved = resolve_all(manifest)

    # Filter to requested shots (or all if none specified).
    if shot_ids:
        id_set = set(shot_ids)
        selected = [r for r in all_resolved if r.shot_id in id_set]
        missing = id_set - {r.shot_id for r in selected}
        if missing:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_SHOT_UNKNOWN,
                    f"Shot(s) not found: {', '.join(sorted(missing))}",
                ),
                json_output,
                command="plan",
            )
            return
    else:
        selected = all_resolved

    # Motion cost classes: only wan is GPU-expensive; none/kenburns/interpolate
    # are CPU-cheap tweens (interpolate is ffmpeg minterpolate, no model).
    _WAN_EXPENSIVE = {MotionMethod.wan}

    # Build per-shot plan entries and update lockfile.
    lockfile = load_lockfile(root)
    plan_shots: list[dict[str, Any]] = []

    for resolved in selected:
        h = hash_resolved_shot(resolved, root)
        lockfile = update_lockfile_from_plan(lockfile, resolved.shot_id, h, resolved.seed)

        is_wan_motion = resolved.motion_method in _WAN_EXPENSIVE
        motion_cost_class = "wan_expensive" if is_wan_motion else "tween_cheap"
        est_min = _ESTIMATE_STILL_MIN + (
            _ESTIMATE_WAN_MIN if resolved.video_backend == "wan" or is_wan_motion else 2
        )

        # Preview dimensions: resolved shot carries preview_width/height/model/steps.
        eff_width = resolved.preview_width if preview else resolved.width
        eff_height = resolved.preview_height if preview else resolved.height
        eff_model = resolved.preview_model if preview else resolved.model
        eff_steps = resolved.preview_steps if preview else None

        entry: dict[str, Any] = {
            "id": resolved.shot_id,
            "index": resolved.shot_index,
            "scene": resolved.scene_id,
            "characters": resolved.character_ids,
            "character_variants": resolved.character_variants,
            "model": eff_model,
            "edit_model": resolved.edit_model,
            "width": eff_width,
            "height": eff_height,
            "seed": resolved.seed,
            "video_backend": resolved.video_backend,
            "video_frames": resolved.video_frames,
            "video_fps": resolved.video_fps,
            "ref_paths": [str(p) for p in resolved.ref_paths],
            "ref_strength": resolved.ref_strength,
            "continuity_from": resolved.continuity_from,
            "motion_method": str(resolved.motion_method),
            "motion_cost_class": motion_cost_class,
            "prompt_preview": resolved.prompt[:120] + ("…" if len(resolved.prompt) > 120 else ""),
            "input_hash": h,
            "hash_short": hash_short(h),
            "estimated_min": est_min,
            "preview_mode": preview,
        }
        if preview and eff_steps is not None:
            entry["preview_steps"] = eff_steps
        plan_shots.append(entry)

    save_lockfile(lockfile, root)

    wan_count = sum(1 for p in plan_shots if p["video_backend"] == "wan")
    wan_motion_count = sum(1 for p in plan_shots if p["motion_cost_class"] == "wan_expensive")
    mflux_count = len(plan_shots) - wan_count
    total_est = sum(p["estimated_min"] for p in plan_shots)

    summary: dict[str, Any] = {
        "total_shots": len(plan_shots),
        "wan_clips": wan_count,
        "wan_motion_shots": wan_motion_count,
        "mflux_clips": mflux_count,
        "estimated_total_min": total_est,
        "preview_mode": preview,
    }

    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "plan",
                "project": manifest.project.name,
                "shots": plan_shots,
                "summary": summary,
            }
        )
        return

    rprint(
        Panel.fit(
            f"[bold]Plan for {manifest.project.name}[/bold]"
            + (" [dim](preview mode)[/dim]" if preview else "")
            + f"\nShots: {len(plan_shots)}  "
            f"Wan clips: {wan_count}  mflux clips: {mflux_count}\n"
            f"Wan-motion shots: {wan_motion_count}  "
            f"Estimated total: ~{total_est} min",
            title="xgen project plan",
        )
    )
    for p in plan_shots:
        motion_tag = (
            f"[red]{p['motion_method']}[/red]"
            if p["motion_cost_class"] == "wan_expensive"
            else p["motion_method"]
        )
        rprint(
            f"  [cyan]{p['id']}[/cyan] "
            f"scene={p['scene']} model={p['model']} "
            f"seed={p['seed']} {p['width']}x{p['height']} "
            f"{p['video_backend']} {p['video_frames']}f "
            f"motion={motion_tag} "
            f"hash={p['hash_short']} "
            f"~{p['estimated_min']}min"
        )


# ---------------------------------------------------------------------------
# project status
# ---------------------------------------------------------------------------


@project_app.command("status")
def project_status(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    shot_ids: Annotated[
        list[str],
        typer.Option("--shot", help="Limit to specific shot id(s) (repeatable)."),
    ] = [],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the full state table as JSON."),
    ] = False,
) -> None:
    """Report pipeline state for the project (read-only; never renders).

    Why: Gives agents full observability of per-shot state (planned / stills-ready
         / video-ready / stale) without requiring a render.
    What: For each shot: resolves current hash, looks up the lockfile entry,
         classifies status and staleness reason. Reports resolved seed and
         intended output paths (if planned).
    Test: Invoke on a project with no lockfile; all shots should be "planned".
         Run plan first; re-run status; assert planned hashes appear.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="status")
        return

    all_resolved = resolve_all(manifest)
    lockfile = load_lockfile(root)

    if shot_ids:
        id_set = set(shot_ids)
        selected = [r for r in all_resolved if r.shot_id in id_set]
    else:
        selected = all_resolved

    status_rows: list[dict[str, Any]] = []
    for resolved in selected:
        h = hash_resolved_shot(resolved, root)
        lock_entry: ShotLockEntry | None = lockfile.shots.get(resolved.shot_id)
        shot_status, reason = classify_shot(h, lock_entry, root)

        hs = hash_short(h)
        out_cfg = manifest.project.defaults.output

        resolved_still = str(_still_path(resolved.shot_id, hs, root, out_cfg))
        resolved_clip = str(_clip_path(resolved.shot_id, hs, root, out_cfg))
        resolved_still_preview = str(_still_path(resolved.shot_id, hs, root, out_cfg, preview=True))

        actual_still: str | None = None
        actual_clip: str | None = None
        if lock_entry:
            if lock_entry.still:
                actual_still = str(root / lock_entry.still.path)
            if lock_entry.clip:
                actual_clip = str(root / lock_entry.clip.path)

        status_rows.append(
            {
                "id": resolved.shot_id,
                "status": shot_status,
                "reason": reason,
                "seed": resolved.seed,
                "model": resolved.model,
                "motion_method": str(resolved.motion_method),
                "character_variants": resolved.character_variants,
                "input_hash": h,
                "hash_short": hs,
                "planned_hash": lock_entry.planned_hash if lock_entry else None,
                "still": actual_still,
                "clip": actual_clip,
                "resolved_still_path": resolved_still,
                "resolved_clip_path": resolved_clip,
                "resolved_still_preview_path": resolved_still_preview,
            }
        )

    if json_output:
        _emit_json(
            {
                "ok": True,
                "command": "status",
                "project": manifest.project.name,
                "shots": status_rows,
            }
        )
        return

    if not status_rows:
        rprint("[dim]No shots in storyboard.[/dim]")
        return

    table = Table(title=f"Status: {manifest.project.name}", show_lines=True)
    table.add_column("id", style="cyan")
    table.add_column("status")
    table.add_column("seed", justify="right")
    table.add_column("hash", style="dim")
    table.add_column("motion")
    table.add_column("variants")
    table.add_column("reason")

    status_colours = {
        "planned": "yellow",
        "stills-ready": "blue",
        "video-ready": "green",
        "stale": "red",
        "error": "red bold",
    }
    for row in status_rows:
        col = status_colours.get(str(row["status"]), "white")
        variants_str = (
            ", ".join(f"{k}@{v}" for k, v in sorted(row["character_variants"].items())) or "—"
        )
        table.add_row(
            str(row["id"]),
            f"[{col}]{row['status']}[/{col}]",
            str(row["seed"]),
            str(row["hash_short"]),
            str(row["motion_method"]),
            variants_str[:30],
            str(row["reason"])[:50],
        )
    rprint(table)


# ---------------------------------------------------------------------------
# Stub commands: render and assemble (P2/P3)
# ---------------------------------------------------------------------------


@project_app.command("render")
def project_render(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    shot_ids: Annotated[
        list[str],
        typer.Option(
            "--shot", help="Shot id(s) to render (repeatable). Default: all planned/stale."
        ),
    ] = [],
    all_shots: Annotated[
        bool,
        typer.Option("--all", help="Render all shots regardless of status."),
    ] = False,
    stills_only: Annotated[
        bool,
        typer.Option("--stills-only", help="Render only still images (skip video)."),
    ] = False,
    video: Annotated[
        bool,
        typer.Option("--video/--no-video", help="Also render video clips after stills (P3)."),
    ] = False,
    motion_override: Annotated[
        str | None,
        typer.Option(
            "--motion",
            help="Override motion_method for selected shots (none|kenburns|interpolate|wan).",
        ),
    ] = None,
    tiling: Annotated[
        bool,
        typer.Option("--tiling/--no-tiling", help="Enable Wan VAE spatial tiling (high-res)."),
    ] = False,
    no_compile: Annotated[
        bool,
        typer.Option(
            "--no-compile/--compile",
            help="Disable mx.compile for Wan (WARNING: may OOM at high res). Default: compile on.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-render even if the shot is already fresh."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Resolve and plan without generating any images."),
    ] = False,
    preview: Annotated[
        bool,
        typer.Option("--preview", help="Render preview-res stills (fast proofing pass)."),
    ] = False,
    low_ram: Annotated[
        bool,
        typer.Option("--low-ram", help="Evict model + clear cache after each generation."),
    ] = False,
    max_rss: Annotated[
        float | None,
        typer.Option("--max-rss", help="RSS watchdog ceiling in GB (os._exit(137) if exceeded)."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit per-shot results as JSON."),
    ] = False,
) -> None:
    """Render still images (and optionally video clips) for pipeline shots.

    Why: This is the compute-intensive 'apply' step — resolves shots, checks the
         content-hash cache (skip-if-fresh), renders with qwen-edit (Strategy A,
         ref conditioning) or t2i (Strategy B), and records artifacts in the lockfile.
    What: Loads manifest + lockfile, resolves shot list (--shot / --all / default all
         planned/stale), acquires the render lock (before any model loads), calls the
         orchestrator, saves the lockfile, and emits a per-shot summary.
         --stills-only renders only stills (skips clip generation even if --video set).
         --video renders stills first, then clips for each shot.
         --dry-run resolves and prints the plan without loading any models.
    Test: Invoke render --dry-run; assert exit 0 and no model loaded.
         Invoke render --stills-only --json on a minimal project;
         assert "shots" in JSON output and lockfile updated.
         Invoke render --video --json; assert both still_path and clip_path in output.
    """
    # --stills-only is the backward-compat flag; default (no flags) = stills only.
    # --video explicitly adds clip generation after stills.
    render_video = video and not stills_only

    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="render")
        return

    # Resolve which shots to render.
    all_resolved = resolve_all(manifest)
    lockfile = load_lockfile(root)

    if shot_ids:
        id_set = set(shot_ids)
        missing = id_set - {r.shot_id for r in all_resolved}
        if missing:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_SHOT_UNKNOWN,
                    f"Shot(s) not found: {', '.join(sorted(missing))}",
                ),
                json_output,
                command="render",
            )
            return
        selected_ids = [r.shot_id for r in all_resolved if r.shot_id in id_set]
    elif all_shots or force:
        selected_ids = [r.shot_id for r in all_resolved]
    else:
        # Default: render only planned/stale shots (idempotent re-run).
        from xgen.project.hashing import hash_resolved_shot as _hrshot  # noqa: PLC0415

        selected_ids = []
        for r in all_resolved:
            h = _hrshot(r, root)
            e = lockfile.shots.get(r.shot_id)
            status, _ = classify_shot(h, e, root)
            if status in ("planned", "stale", "error"):
                selected_ids.append(r.shot_id)

    if not selected_ids:
        if json_output:
            import json as _json  # noqa: PLC0415

            rprint(
                _json.dumps({"ok": True, "shots": [], "message": "Nothing to render."}, indent=2)
            )
        else:
            rprint("[green]Nothing to render — all shots are fresh.[/green]")
        return

    # Apply --motion override if specified. Affects clip rendering (motion_method);
    # the still pass ignores motion_method but is passed the same list for consistency.
    overridden_shots: list[ResolvedShot] | None = None
    if motion_override is not None:
        try:
            override_method = MotionMethod(motion_override)
        except ValueError:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_MANIFEST_INVALID,
                    f"Unknown motion method: {motion_override!r}. "
                    "Valid: none, kenburns, interpolate, wan",
                ),
                json_output,
                command="render",
            )
            return
        import dataclasses as _dc  # noqa: PLC0415

        sel = set(selected_ids)
        overridden_shots = [
            _dc.replace(r, motion_method=override_method) for r in all_resolved if r.shot_id in sel
        ]

    # Build the AppConfig, forwarding CLI memory flags.
    from xgen.config import AppConfig  # noqa: PLC0415

    config = AppConfig(
        _env_file=None,
        low_ram=low_ram,
        max_rss_gb=max_rss,
    )

    # Lazy-import orchestrator (keeps 'xgen project --help' fast).
    from xgen.project.orchestrator import render_clips, render_stills  # noqa: PLC0415
    from xgen.render_lock import render_lock  # noqa: PLC0415

    # Phase 1: render stills.
    if dry_run:
        still_results = render_stills(
            manifest,
            root,
            selected_ids,
            config,
            force=force,
            preview=preview,
            dry_run=True,
            overridden_shots=overridden_shots,
        )
    else:
        # sigterm_as_keyboard_interrupt() ensures a SIGTERM (process supervisor,
        # `kill`) raises KeyboardInterrupt instead of terminating immediately, so
        # any Wan subprocess started under render_video below tears down via its
        # finally block (see generators/video.py WanVideoGenerator.generate())
        # instead of being orphaned.
        with sigterm_as_keyboard_interrupt(), render_lock(config):
            still_results = render_stills(
                manifest,
                root,
                selected_ids,
                config,
                force=force,
                preview=preview,
                dry_run=False,
                overridden_shots=overridden_shots,
            )

    # Phase 2 (optional): render clips. RenderClipResult is imported under
    # TYPE_CHECKING for the annotation below (no runtime model load).
    clip_results_by_id: dict[str, RenderClipResult] = {}
    if render_video:
        if dry_run:
            clip_results = render_clips(
                manifest,
                root,
                selected_ids,
                config,
                force=force,
                dry_run=True,
                tiling=tiling,
                no_compile=no_compile,
                overridden_shots=overridden_shots,
            )
        else:
            # See sigterm_as_keyboard_interrupt() note on the stills render_lock
            # above — this is the path that actually spawns the Wan subprocess
            # (via _dispatch_clip_strategy), so the guard matters most here.
            with sigterm_as_keyboard_interrupt(), render_lock(config):
                clip_results = render_clips(
                    manifest,
                    root,
                    selected_ids,
                    config,
                    force=force,
                    dry_run=False,
                    tiling=tiling,
                    no_compile=no_compile,
                    overridden_shots=overridden_shots,
                )
        clip_results_by_id = {r.shot_id: r for r in clip_results}

    # Emit output.
    still_ok = all(r.status != "error" for r in still_results)
    clip_ok = all(r.status != "error" for r in clip_results_by_id.values())
    ok = still_ok and clip_ok

    if json_output:
        import json as _json  # noqa: PLC0415

        shots_payload: list[dict[str, Any]] = []
        for res in still_results:
            clip_r = clip_results_by_id.get(res.shot_id)
            entry: dict[str, Any] = {
                "shot_id": res.shot_id,
                "status": res.status,
                "cached": res.cached,
                "still_path": str(res.still_path) if res.still_path else None,
                "clip_path": None,
                "elapsed_s": round(res.elapsed_s, 2),
                "error": res.error,
            }
            if clip_r is not None:
                entry["clip_path"] = str(clip_r.clip_path) if clip_r.clip_path else None
                entry["clip_status"] = clip_r.status
                if clip_r.error:
                    entry["clip_error"] = clip_r.error
            shots_payload.append(entry)

        payload: dict[str, Any] = {"ok": ok, "shots": shots_payload}
        rprint(_json.dumps(payload, indent=2))
    else:
        for res in still_results:
            clip_r = clip_results_by_id.get(res.shot_id)
            if res.status == "cached":
                rprint(f"[dim]  {res.shot_id}  still: cached ({res.still_path})[/dim]")
            elif res.status == "rendered":
                rprint(
                    f"[green]  {res.shot_id}  still: rendered → {res.still_path} "
                    f"({res.elapsed_s:.1f}s)[/green]"
                )
            elif res.status == "planned":
                rprint(f"[cyan]  {res.shot_id}  still: planned (dry-run)[/cyan]")
            else:
                rprint(f"[red]  {res.shot_id}  still ERROR: {res.error}[/red]")
            if clip_r is not None:
                if clip_r.status == "cached":
                    rprint(f"[dim]             clip: cached ({clip_r.clip_path})[/dim]")
                elif clip_r.status == "rendered":
                    rprint(
                        f"[green]             clip: rendered → {clip_r.clip_path} "
                        f"({clip_r.elapsed_s:.1f}s)[/green]"
                    )
                elif clip_r.status == "planned":
                    rprint("[cyan]             clip: planned (dry-run)[/cyan]")
                else:
                    rprint(f"[red]             clip ERROR: {clip_r.error}[/red]")

    if not ok:
        raise typer.Exit(code=6)


def _emit_clip_results(
    clip_results: list[RenderClipResult],
    json_output: bool,
    command: str,
) -> None:
    """Emit per-shot clip render results (shared by render --video and tween).

    Why: tween and render --video both produce clip results; one emitter keeps
         their JSON/Rich shapes consistent for agent consumption.
    What: In --json mode prints {ok, command, shots:[{shot_id, status, cached,
         clip_path, elapsed_s, error}]}. In Rich mode prints one line per shot.
         Raises typer.Exit(6) if any clip errored.
    Test: tween --all --dry-run --json → ok true and one planned entry per shot.
    """
    ok = all(r.status != "error" for r in clip_results)
    if json_output:
        shots_payload = [
            {
                "shot_id": r.shot_id,
                "status": r.status,
                "cached": r.cached,
                "clip_path": str(r.clip_path) if r.clip_path else None,
                "elapsed_s": round(r.elapsed_s, 2),
                "error": r.error,
            }
            for r in clip_results
        ]
        _emit_json({"ok": ok, "command": command, "shots": shots_payload})
    else:
        for r in clip_results:
            if r.status == "cached":
                rprint(f"[dim]  {r.shot_id}  clip: cached ({r.clip_path})[/dim]")
            elif r.status == "rendered":
                rprint(
                    f"[green]  {r.shot_id}  clip: rendered → {r.clip_path} "
                    f"({r.elapsed_s:.1f}s)[/green]"
                )
            elif r.status == "planned":
                rprint(f"[cyan]  {r.shot_id}  clip: planned (dry-run)[/cyan]")
            else:
                rprint(f"[red]  {r.shot_id}  clip ERROR: {r.error}[/red]")
    if not ok:
        raise typer.Exit(code=6)


@project_app.command("tween")
def cmd_tween(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", "-p", help="Project root."),
    ] = None,
    shot_ids: Annotated[
        list[str],
        typer.Option("--shot", help="Shot id(s) (repeatable)."),
    ] = [],
    all_shots: Annotated[
        bool,
        typer.Option("--all", help="Tween all shots."),
    ] = False,
    method: Annotated[
        str,
        typer.Option("--method", help="Tween method: kenburns|interpolate."),
    ] = "kenburns",
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-render even if clip is fresh."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Plan without generating."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit results as JSON."),
    ] = False,
) -> None:
    """Render cheap motion-tween clips (kenburns or interpolate) for selected shots.

    Why: Provides a focused entry-point for the tween-only workflow — assumes stills are
         already rendered and forces the motion_method to a CPU-cheap tier.
    What: Resolves shots, applies method override via dataclasses.replace on each
         ResolvedShot, calls render_clips with the overridden list.
    Test: tween --all --method kenburns --dry-run → exit 0, per-shot planned output.
         tween --shot <id> --method interpolate → dispatches interpolate strategy.
    """
    import dataclasses as _dc  # noqa: PLC0415

    try:
        override_method = MotionMethod(method)
    except ValueError:
        _handle_project_error(
            ProjectError(
                ErrorCode.E_MANIFEST_INVALID,
                f"Unknown tween method: {method!r}. Valid: kenburns, interpolate",
            ),
            json_output,
            command="tween",
        )
        return

    if override_method not in (MotionMethod.kenburns, MotionMethod.interpolate):
        _handle_project_error(
            ProjectError(
                ErrorCode.E_MANIFEST_INVALID,
                f"tween does not support --method {method!r} (Wan is GPU-expensive "
                f"and belongs in the 'clip' command); valid tween methods: kenburns, interpolate",
            ),
            json_output,
            command="tween",
        )
        return

    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="tween")
        return

    all_resolved = resolve_all(manifest)

    if shot_ids:
        id_set = set(shot_ids)
        missing = id_set - {r.shot_id for r in all_resolved}
        if missing:
            _handle_project_error(
                ProjectError(
                    ErrorCode.E_SHOT_UNKNOWN,
                    f"Shot(s) not found: {', '.join(sorted(missing))}",
                ),
                json_output,
                command="tween",
            )
            return
        selected_ids = [r.shot_id for r in all_resolved if r.shot_id in id_set]
    else:
        # --all (or neither flag): tween every shot.
        selected_ids = [r.shot_id for r in all_resolved]

    sel = set(selected_ids)
    overridden = [
        _dc.replace(r, motion_method=override_method) for r in all_resolved if r.shot_id in sel
    ]

    from xgen.config import AppConfig  # noqa: PLC0415

    config = AppConfig(_env_file=None)

    from xgen.project.orchestrator import render_clips  # noqa: PLC0415

    if dry_run:
        clip_results = render_clips(
            manifest,
            root,
            selected_ids,
            config,
            force=force,
            dry_run=True,
            overridden_shots=overridden,
        )
    else:
        from xgen.render_lock import render_lock  # noqa: PLC0415

        with render_lock(config):
            clip_results = render_clips(
                manifest,
                root,
                selected_ids,
                config,
                force=force,
                dry_run=False,
                overridden_shots=overridden,
            )

    _emit_clip_results(clip_results, json_output, command="tween")


@project_app.command("assemble")
def project_assemble(
    project_path: Annotated[
        Path | None,
        typer.Option("--project", help="Path to project directory or manifest file."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Plan assembly without running ffmpeg."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit result as JSON."),
    ] = False,
) -> None:
    """Assemble per-shot clips into the final film (storyboard order).

    Why: Final assembly is a deterministic ffmpeg concat; separating it from
         clip render lets the user re-assemble cheaply after any clip change
         without re-rendering stills.
    What: Loads manifest + lockfile, collects all shot clips in storyboard order,
         writes a concat list, runs ffmpeg -c copy, records the film artifact
         in the lockfile, and emits the film path.
         Requires all shots to have rendered clips (use 'render --video' first).
    Test: Invoke assemble --dry-run; assert exit 0 and film_path in output.
         Invoke assemble with missing clip; assert E_CLIP_MISSING in error.
         Invoke assemble --json; assert {"film_path": ..., "num_clips": N} in output.
    """
    try:
        root, manifest_path = require_project_root(project_path)
        manifest = load_manifest(manifest_path)
    except ProjectError as err:
        _handle_project_error(err, json_output, command="assemble")
        return

    from xgen.config import AppConfig  # noqa: PLC0415
    from xgen.project.orchestrator import assemble_film  # noqa: PLC0415

    config = AppConfig(_env_file=None)
    result = assemble_film(manifest, root, config, dry_run=dry_run)

    if result.error is not None:
        if json_output:
            import json as _json  # noqa: PLC0415

            rprint(
                _json.dumps(
                    {
                        "ok": False,
                        "error": result.error,
                        "num_clips": result.num_clips,
                        "elapsed_s": round(result.elapsed_s, 2),
                    },
                    indent=2,
                )
            )
        else:
            rprint(f"[red bold]Error:[/red bold] {result.error}")
        raise typer.Exit(code=5)

    if json_output:
        import json as _json  # noqa: PLC0415

        rprint(
            _json.dumps(
                {
                    "ok": True,
                    "film_path": str(result.film_path) if result.film_path else None,
                    "num_clips": result.num_clips,
                    "elapsed_s": round(result.elapsed_s, 2),
                },
                indent=2,
            )
        )
    else:
        if dry_run:
            rprint(
                f"[cyan]assemble: planned — {result.num_clips} clips → {result.film_path}[/cyan]"
            )
        else:
            rprint(
                f"[green]assemble: {result.num_clips} clips → {result.film_path} "
                f"({result.elapsed_s:.1f}s)[/green]"
            )
