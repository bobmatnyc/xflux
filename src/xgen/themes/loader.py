"""Theme discovery, loading, and resolution across project, global, and builtin search paths.

Why: Isolates all filesystem I/O for themes so schema, CLI, and tests stay
     pure. Offline-safe — no MLX imports.
What: Discovers theme directories under ./themes/ (project-local, cwd-relative),
     ~/Library/Application Support/xflux/themes/ (global), and the
     package-bundled builtin tier at Path(__file__).parent / "builtin"
     (lowest priority). Each theme is a directory containing theme.yaml.
     find_theme returns the first match (project wins over global wins over
     builtin). list_themes returns all discovered themes across all three
     roots. A legacy ~/.xgen/themes directory (if present) is auto-migrated
     into the new location on first resolution — see
     xgen.paths.migrate_legacy_xgen_dirs.
Test: Create a temp theme dir; find_theme returns ResolvedTheme. Create two
     themes (one project, one global with same name); find_theme returns the
     project one. find_theme("example-noir") returns the builtin theme.
     Missing file / bad YAML → clear ThemeLoadError.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from xgen.model_registry import MODEL_REGISTRY
from xgen.paths import migrate_legacy_xgen_dirs, themes_dir
from xgen.themes.schema import ResolvedTheme, ThemeSpec

#: File name of the theme definition inside each theme directory.
THEME_FILENAME: str = "theme.yaml"


class ThemeLoadError(Exception):
    """Raised when a theme directory exists but cannot be loaded or validated.

    Why: Distinct from returning None so callers can distinguish "theme not
         found" (None from find_theme) from "theme found but broken" (exception).
    What: Carries a human-readable message with the theme name and reason.
    Test: Load a theme dir with missing theme.yaml → raises ThemeLoadError.
         Load a dir with bad YAML → raises ThemeLoadError.
    """


@dataclass(frozen=True)
class ThemeRoot:
    """Represents one root directory in the theme search path.

    Why: Wraps a search root with its label ('project' or 'global') so
         list_themes can report which root each theme came from.
    What: path is the absolute Path to the root; label is 'project' or 'global'.
    Test: ThemeRoot(path=Path("/tmp"), label="global"); assert .label == "global".
    """

    path: Path
    label: str


def _theme_search_roots(project_root: Path | None = None) -> list[ThemeRoot]:
    """Return the ordered list of theme search roots (project → global → builtin).

    Why: Centralises search path construction so find_theme and list_themes
         use identical resolution order (project local before global before builtin).
         The builtin tier ensures that preset.yaml files referencing built-in
         themes (e.g. example-noir) resolve correctly for installed users who
         have no repo-root themes/ directory.
    What: Returns [project/themes/, Application Support/themes/, package/builtin/]
         as ThemeRoot objects. project_root defaults to cwd when None. Non-existent
         roots are included (callers skip them when iterating). The builtin path
         is resolved from __file__ so it works in both editable and wheel installs.
         The global root lives under macOS Application Support (see xgen.paths);
         calling migrate_legacy_xgen_dirs() here ensures a pre-existing
         ~/.xgen/themes directory is moved into place before it is searched.
    Test: project_root=Path("/tmp"); assert result[0].path == Path("/tmp/themes")
         and result[0].label == "project". result[1] is the global root.
         result[2].label == "builtin"; result[2].path ends with "builtin".
         find_theme("example-noir") returns source_root="builtin" when no local
         themes/ directory shadows it.
    """
    base = (project_root or Path.cwd()).resolve()
    migrate_legacy_xgen_dirs()
    return [
        ThemeRoot(path=base / "themes", label="project"),
        ThemeRoot(path=themes_dir(), label="global"),
        ThemeRoot(path=Path(__file__).parent / "builtin", label="builtin"),
    ]


def _load_theme_from_dir(theme_dir: Path, source_root: str) -> ResolvedTheme:
    """Load and validate a single theme directory into a ResolvedTheme.

    Why: Encapsulates YAML parsing, pydantic validation, and asset path
         resolution so every caller gets a consistent, fully-resolved result.
    What: Reads theme_dir/theme.yaml, parses YAML, validates via ThemeSpec,
         then resolves all relative asset paths to absolute paths inside
         theme_dir. Raises ThemeLoadError on any error.
    Test: Write a valid theme.yaml to a temp dir; assert _load_theme_from_dir
         returns ResolvedTheme with source_dir == temp dir.
         Missing theme.yaml → ThemeLoadError. Bad YAML → ThemeLoadError.
         ValidationError → ThemeLoadError. Relative lora path → resolved abs.
    """
    theme_yaml = theme_dir / THEME_FILENAME
    if not theme_yaml.is_file():
        raise ThemeLoadError(
            f"Theme directory {theme_dir} has no {THEME_FILENAME!r}. "
            "Each theme must contain a theme.yaml file."
        )

    try:
        raw_text = theme_yaml.read_text(encoding="utf-8")
    except OSError as exc:
        raise ThemeLoadError(f"Cannot read {theme_yaml}: {exc}") from exc

    try:
        data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ThemeLoadError(f"YAML parse error in {theme_yaml}: {exc}") from exc

    if not isinstance(data, dict):
        raise ThemeLoadError(
            f"{theme_yaml} must be a YAML mapping at the top level, got {type(data).__name__}"
        )

    # Inject the theme name from the directory name if not provided in YAML.
    data.setdefault("name", theme_dir.name)

    try:
        spec = ThemeSpec.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        msg = errors[0]["msg"] if errors else str(exc)
        raise ThemeLoadError(f"Theme {theme_dir.name!r} validation failed: {msg}") from exc

    # MEDIUM-4: reject absolute asset paths — they bypass theme-dir scoping.
    # Path("themes") / "/abs/path" silently discards the theme dir on all platforms.
    for _asset_path in spec.lora_paths + spec.redux_reference_images:
        if Path(_asset_path).is_absolute():
            raise ThemeLoadError(
                f"Theme {theme_dir.name!r}: asset path {_asset_path!r} must be "
                "relative to the theme directory; absolute paths are not allowed."
            )

    # HIGH-3: validate model override against MODEL_REGISTRY so a typo in
    # theme.yaml fails at load/validate time rather than crashing at render time.
    if spec.model is not None and spec.model not in MODEL_REGISTRY:
        valid_models = ", ".join(sorted(MODEL_REGISTRY))
        raise ThemeLoadError(
            f"Theme {theme_dir.name!r}: model {spec.model!r} is not a recognised "
            f"model. Valid models: {valid_models}"
        )

    # Resolve relative asset paths to absolute paths inside the theme directory.
    resolved_loras = [theme_dir / p for p in spec.lora_paths]
    resolved_redux = [theme_dir / p for p in spec.redux_reference_images]

    return ResolvedTheme(
        spec=spec,
        source_dir=theme_dir,
        source_root=source_root,
        lora_paths=resolved_loras,
        redux_reference_images=resolved_redux,
    )


def find_theme(name: str, project_root: Path | None = None) -> ResolvedTheme | None:
    """Find a theme by name, searching project-local then global roots.

    Why: Project-local themes take precedence over global ones so projects
         can override or customise shared themes without affecting others.
    What: Iterates search roots in order; returns the first ResolvedTheme where
         theme_dir.name == name and theme_dir/theme.yaml exists and is valid.
         Returns None when no root contains a matching theme directory.
         Raises ThemeLoadError when the theme directory exists but is broken
         (missing/invalid YAML or validation failure).
    Test: Place theme "noir" in project root; find_theme("noir") returns it.
         Place "noir" in both roots; assert project root wins.
         Non-existent name → returns None.
         Broken theme.yaml → raises ThemeLoadError.
    """
    for root in _theme_search_roots(project_root):
        if not root.path.is_dir():
            continue
        candidate = root.path / name
        if candidate.is_dir():
            return _load_theme_from_dir(candidate, root.label)
    return None


def list_themes(project_root: Path | None = None) -> list[ResolvedTheme]:
    """Discover and return all valid themes across all search roots.

    Why: Powers 'xgen theme list' — the user needs to see all available themes
         and where each came from (project vs global vs builtin).
    What: Iterates all search roots (project, global, builtin); for each
         existing root, iterates subdirectories and attempts to load each as a
         theme. Broken themes are skipped silently in list (use 'theme validate'
         for error details). Returns themes in discovery order (project first,
         then global, then builtin). Duplicate names are included (both shown;
         find_theme picks the first match).
    Test: Create two theme dirs in project root; assert list_themes returns both.
         Mix valid and broken theme dirs; assert only valid ones are returned.
         All roots have themes; assert project themes appear before global before
         builtin. list_themes() always includes "example-noir" from the builtin tier.
    """
    themes: list[ResolvedTheme] = []
    for root in _theme_search_roots(project_root):
        if not root.path.is_dir():
            continue
        for candidate in sorted(root.path.iterdir()):
            if not candidate.is_dir():
                continue
            try:
                theme = _load_theme_from_dir(candidate, root.label)
                themes.append(theme)
            except ThemeLoadError:
                # Broken themes are silently skipped in list; the validate
                # command surfaces errors for individual themes on demand.
                pass
    return themes


__all__ = ["THEME_FILENAME", "ThemeLoadError", "ThemeRoot", "find_theme", "list_themes"]
