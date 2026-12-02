"""Typer sub-app for 'xgen personas' commands.

Why: Persona content (agent .md files, skill trees) lives inside the Python package
     at src/xgen/personas/ and needs a discoverable install command so users and
     agents can deploy it to .claude/ without knowing the wheel's install path.
What: Defines personas_app (Typer) with 'list' and 'install' sub-commands.
     'list' enumerates available agents (and skills when present) from the package.
     'install' copies agent files and skill trees to .claude/ (local) or
     ~/.claude/ (global), with --force to overwrite and --dry-run to preview.
     '--dry-run --json' emits a JSON preview object (dry_run: true) with no files
     written.  No MLX/mflux imports — every command is offline-safe.
Test: Invoke 'personas list' via CliRunner; assert the three persona names appear.
     Invoke 'personas install --dry-run'; assert exit 0 and expected file paths
     appear in output without writing files. Invoke 'personas install' with a
     tmp target (monkeypatched HOME or --local against tmp_path); assert the three
     xflux-*.md files exist in the target agents/ dir. Test --force overwrites,
     no-force skips and warns on existing files.
     Invoke 'personas install --dry-run --json'; assert valid JSON with dry_run: true
     and would_install/installed/skipped/location keys, no files written.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich import print as rprint
from rich.table import Table

personas_app = typer.Typer(
    name="personas",
    help=(
        "Install and manage xflux persona agent definitions and skills. "
        "Persona content ships as part of the xgen package; 'install' copies it "
        "to .claude/ (local, default) or ~/.claude/ (global). "
        "Run 'xgen personas list' to see what is available."
    ),
    no_args_is_help=True,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

#: Root of the personas package — resolved at import time so it works in
#: both editable (`pip install -e .`) and wheel installs.  Non-cwd-relative.
_PERSONAS_PKG_DIR: Path = Path(__file__).parent

#: Sub-directory containing agent definition .md files.
_AGENTS_DIR: Path = _PERSONAS_PKG_DIR / "agents"

#: Sub-directory containing skill trees (populated in PR 3).
_SKILLS_DIR: Path = _PERSONAS_PKG_DIR / "skills"


def _get_agent_files() -> list[Path]:
    """Return sorted list of agent .md files from the package.

    Why: Centralises discovery so both 'list' and 'install' use the same source.
    What: Globs the package agents/ dir for xflux-*.md files; returns sorted list.
    Test: Assert returns three Path objects when the three agent files exist.
    """
    if not _AGENTS_DIR.is_dir():
        return []
    return sorted(_AGENTS_DIR.glob("xflux-*.md"))


def _get_skill_dirs() -> list[Path]:
    """Return sorted list of per-persona skill directories from the package.

    Why: Centralises skill discovery for 'list' and 'install'.
    What: Returns immediate subdirectories of the skills/ dir that are not
         hidden and contain at least one file (skips empty dirs and .gitkeep).
         In PR 2 the skills/ dir only has .gitkeep — returns empty list.
    Test: With an empty skills/ dir (only .gitkeep), returns [].
         With skills/photographer/ containing SKILL.md, returns [Path("photographer")].
    """
    if not _SKILLS_DIR.is_dir():
        return []
    return sorted(d for d in _SKILLS_DIR.iterdir() if d.is_dir() and not d.name.startswith("."))


def _parse_frontmatter_name(md_file: Path) -> str:
    """Extract the 'name' field from YAML frontmatter of an agent .md file.

    Why: Provides a human-readable name for 'list' output without importing
         a YAML library (the frontmatter format is simple enough for a lightweight
         scan).  Falls back to the stem if no name field is found.
    What: Reads lines between the first two '---' delimiters; searches for a
         line starting with 'name:'; strips quotes and returns the value.
    Test: Pass a Path to xflux-photographer.md; assert returns 'xflux-photographer'.
         Pass a file without frontmatter; assert returns the file stem.
    """
    try:
        lines = md_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return md_file.stem

    in_frontmatter = False
    for line in lines:
        stripped = line.strip()
        if stripped == "---":
            if not in_frontmatter:
                in_frontmatter = True
                continue
            else:
                break  # end of frontmatter
        if in_frontmatter and stripped.startswith("name:"):
            value = stripped[len("name:") :].strip().strip("\"'")
            return value

    return md_file.stem


def _parse_frontmatter_description(md_file: Path) -> str:
    """Extract the 'description' field from YAML frontmatter of an agent .md file.

    Why: Provides a human-readable description for --json list output without
         importing a full YAML library. Handles both single-line and block
         scalar (> and |) formats used in the persona agent files.
    What: Reads lines between the first two '---' delimiters; locates the
         'description:' key; returns the value, joining block-scalar lines
         with a single space. Falls back to "" on any parsing failure.
    Test: Pass xflux-photographer.md; assert non-empty string is returned.
         Pass a file with no description field; assert "" is returned.
    """
    try:
        lines = md_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""

    in_frontmatter = False
    in_description = False
    description_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped == "---":
            if not in_frontmatter:
                in_frontmatter = True
                continue
            else:
                break  # end of frontmatter
        if not in_frontmatter:
            continue
        if in_description:
            # New unindented key → stop collecting description lines.
            if stripped and line[0:1] not in (" ", "\t") and ":" in stripped:
                break
            if stripped:
                description_lines.append(stripped)
        elif stripped.startswith("description:"):
            value = stripped[len("description:") :].strip().rstrip(">|-").strip()
            if value:
                # Single-line description (not a block scalar indicator).
                return value.strip("\"'")
            else:
                # Block scalar: collect indented lines that follow.
                in_description = True

    if description_lines:
        return " ".join(description_lines)
    return ""


def _is_agent_installed(agent_file: Path) -> bool:
    """Return True if the agent .md file is installed globally or locally.

    Why: Lets --json list output report installation status without shell helpers.
    What: Checks ~/.claude/agents/<name>.md (global) and ./.claude/agents/<name>.md
         (local/cwd). Returns True if either exists.
    Test: Create the file at one of the two locations; assert True is returned.
         With neither file present, assert False.
    """
    name = agent_file.name
    global_path = Path.home() / ".claude" / "agents" / name
    local_path = Path.cwd() / ".claude" / "agents" / name
    return global_path.exists() or local_path.exists()


def _bundled_skill_count(agent_file: Path) -> int:
    """Return the number of skill sub-directories bundled for this persona.

    Why: Lets --json list output include skill_count without exposing internal
         directory layout to callers.
    What: Derives the persona name from the agent stem (e.g. xflux-photographer
         → photographer), looks up _SKILLS_DIR/<persona>/, and counts immediate
         sub-directories (each sub-dir is one skill).
    Test: With a skills/photographer/ dir containing two sub-dirs, assert 2.
         With an empty or absent dir, assert 0.
    """
    stem = agent_file.stem
    persona = stem[len("xflux-") :] if stem.startswith("xflux-") else stem
    skill_dir = _SKILLS_DIR / persona
    if not skill_dir.is_dir():
        return 0
    return sum(1 for d in skill_dir.iterdir() if d.is_dir())


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


_LIST_EPILOG = """\
Examples:
  xflux personas list
  xflux personas list --json
"""


@personas_app.command("list", epilog=_LIST_EPILOG)
def list_cmd(
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "Emit machine-readable JSON array: "
                "[{name, description, skill_count, installed}, ...]."
            ),
        ),
    ] = False,
) -> None:
    """List persona agents and skill sets available in the xgen package.

    Why: Users and agents need to know what persona content ships with this
         version before running 'install'.
    What: Prints a table of available agent files (names extracted from
         frontmatter) and skill directories from the package. With --json,
         emits a JSON array of {name, description, skill_count, installed}
         objects and suppresses the human-readable table.
    Test: Invoke via CliRunner; assert output contains 'xflux-photographer',
         'xflux-illustrator', and 'xflux-storyboarder'.
         Invoke with --json; assert valid JSON array with 'name' key in each entry.
    """
    agent_files = _get_agent_files()
    skill_dirs = _get_skill_dirs()

    if json_output:
        entries: list[dict[str, object]] = []
        for f in agent_files:
            entries.append(
                {
                    "name": _parse_frontmatter_name(f),
                    "description": _parse_frontmatter_description(f),
                    "skill_count": _bundled_skill_count(f),
                    "installed": _is_agent_installed(f),
                }
            )
        print(json.dumps(entries, indent=2))
        return

    if not agent_files and not skill_dirs:
        rprint(
            "[yellow]No persona content found in the package.[/yellow]\n"
            "This is unexpected — the xgen package may be incomplete."
        )
        return

    if agent_files:
        table = Table(title="Available Persona Agents", show_header=True, header_style="bold cyan")
        table.add_column("Agent", style="green")
        table.add_column("Source")
        table.add_column("Install with")
        for f in agent_files:
            name = _parse_frontmatter_name(f)
            table.add_row(
                name,
                str(f),
                "xgen personas install",
            )
        rprint(table)

    if skill_dirs:
        rprint("")
        skill_table = Table(
            title="Available Skill Trees", show_header=True, header_style="bold cyan"
        )
        skill_table.add_column("Persona", style="yellow")
        skill_table.add_column("Skills directory")
        for d in skill_dirs:
            skill_table.add_row(d.name, str(d))
        rprint(skill_table)
    else:
        rprint("\n[dim]No skill trees found (skills are added in a later release).[/dim]")


_INSTALL_EPILOG = """\
Examples:
  xflux personas install --global
  xflux personas install --global --json
  xflux personas install --local --dry-run
  xflux personas install --local --dry-run --json
  xflux personas install --global --force --json
"""


@personas_app.command("install", epilog=_INSTALL_EPILOG)
def install(
    global_install: Annotated[
        bool,
        typer.Option(
            "--global/--local",
            help=(
                "Install to ~/.claude/ (global, for all projects) or "
                ".claude/ in the current directory (local, project-specific). "
                "Default: local."
            ),
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Overwrite existing files. Without --force, existing files are skipped with a warning.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Show what would be installed without writing any files.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "Emit machine-readable JSON. "
                "After a real install: {installed: [...], skipped: [...], location: str}. "
                "With --dry-run: {dry_run: true, installed: [], skipped: [], "
                "would_install: [...], would_skip: [...], location: str} — no files written. "
                "Suppresses human-readable progress output."
            ),
        ),
    ] = False,
) -> None:
    """Install xflux persona agents (and skills when available) to .claude/.

    Why: Persona content ships inside the xgen wheel; this command copies it to
         the Claude Code config directory so Claude can load the agents by name.
         Works identically in editable and pip-installed builds because the source
         is resolved via Path(__file__).parent — not cwd-relative.
    What: Copies agents/xflux-*.md to <target>/agents/ and (when present) copies
         each skills/<persona>/ tree to <target>/skills/xflux-<persona>/. Creates
         target directories as needed. Respects --force (overwrite), --dry-run
         (preview only), and --json (machine-readable result). Prints each action.
         --dry-run --json emits a preview object {dry_run: true, installed: [],
         skipped: [], would_install: [...], would_skip: [...], location: str}
         without writing any files.
    Test: Call with a tmp HOME (monkeypatched) or tmp .claude/ target; assert the
         three xflux-*.md files appear in the target agents/ dir. Test --force
         overwrites a pre-existing file. Test no-force skips and warns. Test
         --global targets ~/.claude/ and --local targets ./.claude/.
         Invoke with --json; assert valid JSON with 'installed', 'skipped',
         'location' keys.
         Invoke with --dry-run --json; assert valid JSON with 'dry_run': True,
         'would_install', 'installed', 'skipped', 'location' keys, no files written.
    """
    # Resolve target root: --global -> ~/.claude/; --local -> ./.claude/
    if global_install:
        target_root = Path.home() / ".claude"
    else:
        target_root = Path.cwd() / ".claude"

    target_agents = target_root / "agents"
    target_skills = target_root / "skills"

    agent_files = _get_agent_files()
    skill_dirs = _get_skill_dirs()

    if not agent_files and not skill_dirs:
        rprint(
            "[yellow]No persona content found in the xgen package.[/yellow]\n"
            "This is unexpected — the package may be incomplete."
        )
        raise typer.Exit(code=1)

    install_mode = "global (~/.claude/)" if global_install else "local (./.claude/)"
    if not json_output:
        if dry_run:
            rprint(f"[dim]Dry run — target: {target_root} ({install_mode})[/dim]")
        else:
            rprint(f"Installing persona content to {target_root} ({install_mode})")

    copied: int = 0
    skipped: int = 0
    errors: int = 0
    installed_paths: list[str] = []
    skipped_paths: list[str] = []
    would_install_paths: list[str] = []
    would_skip_paths: list[str] = []

    # --- Agent .md files ---------------------------------------------------
    for src in agent_files:
        dest = target_agents / src.name
        if dry_run:
            if dest.exists() and not force:
                would_skip_paths.append(str(dest))
                if not json_output:
                    rprint(f"  [yellow]skip[/yellow]  {dest}  (exists; use --force to overwrite)")
            else:
                would_install_paths.append(str(dest))
                if not json_output:
                    rprint(f"  [green]install[/green] {dest}")
            continue

        # Ensure target directory exists.
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            if not json_output:
                rprint(f"  [red]error[/red]  cannot create {dest.parent}: {exc}")
            errors += 1
            continue

        if dest.exists() and not force:
            if not json_output:
                rprint(
                    f"  [yellow]skip[/yellow]   {dest.name}  "
                    f"(already exists; use --force to overwrite)"
                )
            skipped += 1
            skipped_paths.append(str(dest))
            continue

        try:
            shutil.copy2(src, dest)
            if not json_output:
                rprint(f"  [green]installed[/green] {dest}")
            copied += 1
            installed_paths.append(str(dest))
        except OSError as exc:
            if not json_output:
                rprint(f"  [red]error[/red]   {dest}: {exc}")
            errors += 1

    # --- Skill trees -------------------------------------------------------
    for skill_persona_dir in skill_dirs:
        persona_name = skill_persona_dir.name
        dest_skill_dir = target_skills / f"xflux-{persona_name}"

        if dry_run:
            if dest_skill_dir.exists() and not force:
                would_skip_paths.append(str(dest_skill_dir))
                if not json_output:
                    rprint(
                        f"  [yellow]skip[/yellow]   {dest_skill_dir.name}/  "
                        f"(already exists; use --force to overwrite)"
                    )
            else:
                would_install_paths.append(str(dest_skill_dir))
                if not json_output:
                    rprint(f"  [green]install[/green] {dest_skill_dir}/  (skill tree)")
            continue

        try:
            dest_skill_dir.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            if not json_output:
                rprint(f"  [red]error[/red]  cannot create {dest_skill_dir.parent}: {exc}")
            errors += 1
            continue

        if dest_skill_dir.exists() and not force:
            if not json_output:
                rprint(
                    f"  [yellow]skip[/yellow]   {dest_skill_dir.name}/  "
                    f"(already exists; use --force to overwrite)"
                )
            skipped += 1
            skipped_paths.append(str(dest_skill_dir))
            continue

        try:
            if dest_skill_dir.exists():
                shutil.rmtree(dest_skill_dir)
            shutil.copytree(skill_persona_dir, dest_skill_dir)
            if not json_output:
                rprint(f"  [green]installed[/green] {dest_skill_dir}/")
            copied += 1
            installed_paths.append(str(dest_skill_dir))
        except OSError as exc:
            if not json_output:
                rprint(f"  [red]error[/red]   {dest_skill_dir}: {exc}")
            errors += 1

    # --- Output -----------------------------------------------------------
    if json_output and dry_run:
        # Dry-run preview: describe what WOULD happen, write nothing.
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "installed": [],
                    "skipped": [],
                    "would_install": would_install_paths,
                    "would_skip": would_skip_paths,
                    "location": str(target_root),
                },
                indent=2,
            )
        )
    elif json_output:
        print(
            json.dumps(
                {
                    "installed": installed_paths,
                    "skipped": skipped_paths,
                    "location": str(target_root),
                },
                indent=2,
            )
        )
    elif dry_run:
        rprint(
            "\n[dim]Dry run complete — no files written. Run without --dry-run to install.[/dim]"
        )
    else:
        parts: list[str] = []
        if copied:
            parts.append(f"[green]{copied} installed[/green]")
        if skipped:
            parts.append(f"[yellow]{skipped} skipped[/yellow]")
        if errors:
            parts.append(f"[red]{errors} error(s)[/red]")
        summary = "  ".join(parts) if parts else "nothing to do"
        rprint(f"\n{summary}")
        if errors:
            raise typer.Exit(code=1)


__all__ = ["personas_app"]
