"""Preset discovery, loading, and resolution across project, global, and builtin search paths.

Why: Isolates all filesystem I/O for presets so schema, CLI, and tests stay
     pure. Offline-safe — no MLX imports. Mirrors themes/loader.py with a
     third 'builtin' tier for package-shipped presets.
What: Discovers preset directories under ./presets/<name> (project-local),
     ~/Library/Application Support/xflux/presets/<name> (global), and the
     package-level builtin directory at Path(__file__).parent / "builtin" /
     <name> (built-in). Each preset is a directory containing preset.yaml.
     find_preset returns the first match (project wins over global wins over
     builtin). list_presets returns all discovered presets across all three
     roots. A legacy ~/.xgen/presets directory (if present) is auto-migrated
     into the new location on first resolution — see
     xgen.paths.migrate_legacy_xgen_dirs.
Test: Create a temp preset dir; find_preset returns ResolvedPreset. Create two
     presets (one project, one global with same name); find_preset returns the
     project one. Built-in preset "photographer-golden-hour" loads without error.
     Missing file / bad YAML → clear PresetLoadError.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from xgen.model_registry import MODEL_REGISTRY
from xgen.paths import migrate_legacy_xgen_dirs, presets_dir
from xgen.presets.schema import PresetSpec, ResolvedPreset

#: File name of the preset definition inside each preset directory.
PRESET_FILENAME: str = "preset.yaml"


class PresetLoadError(Exception):
    """Raised when a preset directory exists but cannot be loaded or validated.

    Why: Distinct from returning None so callers can distinguish "preset not
         found" (None from find_preset) from "preset found but broken" (exception).
    What: Carries a human-readable message with the preset name and reason.
    Test: Load a preset dir with missing preset.yaml → raises PresetLoadError.
         Load a dir with bad YAML → raises PresetLoadError.
    """


@dataclass(frozen=True)
class PresetRoot:
    """Represents one root directory in the preset search path.

    Why: Wraps a search root with its label ('project', 'global', or 'builtin')
         so list_presets can report which root each preset came from.
    What: path is the absolute Path to the root; label is one of the three tiers.
    Test: PresetRoot(path=Path("/tmp"), label="builtin"); assert .label == "builtin".
    """

    path: Path
    label: str


def _preset_search_roots(project_root: Path | None = None) -> list[PresetRoot]:
    """Return the ordered list of preset search roots (project → global → builtin).

    Why: Centralises search path construction so find_preset and list_presets use
         identical resolution order. First match wins: project-local overrides
         global; global overrides built-in package presets. The global root
         lives under macOS Application Support (see xgen.paths); calling
         migrate_legacy_xgen_dirs() here ensures a pre-existing
         ~/.xgen/presets directory is moved into place before it is searched.
    What: Returns three PresetRoot objects. project_root defaults to cwd when None.
         Non-existent roots are included (callers skip them when iterating).
         The builtin root is resolved from __file__ so it works in editable and
         wheel installs without importlib.resources.
    Test: project_root=Path("/tmp"); assert result[0].path == Path("/tmp/presets")
         and result[0].label == "project". result[2].label == "builtin".
         result[2].path == Path(__file__).parent / "builtin".
    """
    base = (project_root or Path.cwd()).resolve()
    pkg_builtin = Path(__file__).parent / "builtin"
    migrate_legacy_xgen_dirs()
    return [
        PresetRoot(path=base / "presets", label="project"),
        PresetRoot(path=presets_dir(), label="global"),
        PresetRoot(path=pkg_builtin, label="builtin"),
    ]


def _load_preset_from_dir(preset_dir: Path, source_root: str) -> ResolvedPreset:
    """Load and validate a single preset directory into a ResolvedPreset.

    Why: Encapsulates YAML parsing, pydantic validation, and asset path
         resolution so every caller gets a consistent, fully-resolved result.
         Mirrors _load_theme_from_dir from themes/loader.py.
    What: Reads preset_dir/preset.yaml, parses YAML, validates via PresetSpec,
         then resolves all relative asset paths to absolute paths inside
         preset_dir. Raises PresetLoadError on any error.
    Test: Write a valid preset.yaml to a temp dir; assert _load_preset_from_dir
         returns ResolvedPreset with source_dir == temp dir.
         Missing preset.yaml → PresetLoadError. Bad YAML → PresetLoadError.
         ValidationError → PresetLoadError. Relative lora path → resolved abs.
    """
    preset_yaml = preset_dir / PRESET_FILENAME
    if not preset_yaml.is_file():
        raise PresetLoadError(
            f"Preset directory {preset_dir} has no {PRESET_FILENAME!r}. "
            "Each preset must contain a preset.yaml file."
        )

    try:
        raw_text = preset_yaml.read_text(encoding="utf-8")
    except OSError as exc:
        raise PresetLoadError(f"Cannot read {preset_yaml}: {exc}") from exc

    try:
        data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise PresetLoadError(f"YAML parse error in {preset_yaml}: {exc}") from exc

    if not isinstance(data, dict):
        raise PresetLoadError(
            f"{preset_yaml} must be a YAML mapping at the top level, got {type(data).__name__}"
        )

    # Inject the preset name from the directory name if not provided in YAML.
    data.setdefault("name", preset_dir.name)

    try:
        spec = PresetSpec.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        msg = errors[0]["msg"] if errors else str(exc)
        raise PresetLoadError(f"Preset {preset_dir.name!r} validation failed: {msg}") from exc

    # Reject absolute asset paths — they bypass preset-dir scoping.
    for _asset_path in spec.lora_paths + spec.redux_reference_images:
        if Path(_asset_path).is_absolute():
            raise PresetLoadError(
                f"Preset {preset_dir.name!r}: asset path {_asset_path!r} must be "
                "relative to the preset directory; absolute paths are not allowed."
            )

    # Validate model override against MODEL_REGISTRY so a typo in preset.yaml
    # fails at load/validate time rather than crashing at render time.
    if spec.model is not None and spec.model not in MODEL_REGISTRY:
        valid_models = ", ".join(sorted(MODEL_REGISTRY))
        raise PresetLoadError(
            f"Preset {preset_dir.name!r}: model {spec.model!r} is not a recognised "
            f"model. Valid models: {valid_models}"
        )

    # Resolve relative asset paths to absolute paths inside the preset directory.
    resolved_loras = [preset_dir / p for p in spec.lora_paths]
    resolved_redux = [preset_dir / p for p in spec.redux_reference_images]

    return ResolvedPreset(
        spec=spec,
        source_dir=preset_dir,
        source_root=source_root,
        lora_paths=resolved_loras,
        redux_reference_images=resolved_redux,
    )


def find_preset(name: str, project_root: Path | None = None) -> ResolvedPreset | None:
    """Find a preset by name, searching project → global → builtin roots.

    Why: Project-local presets take precedence over global, which take precedence
         over built-in package presets. This lets projects and users override
         built-in presets without changing the package.
    What: Iterates search roots in order; returns the first ResolvedPreset where
         preset_dir.name == name and preset_dir/preset.yaml exists and is valid.
         Returns None when no root contains a matching preset directory.
         Raises PresetLoadError when the preset directory exists but is broken
         (missing/invalid YAML or validation failure).
    Test: Place preset "golden-hour" in project root; find_preset("golden-hour")
         returns it. Place in both project and global; assert project wins.
         find_preset("photographer-golden-hour") returns the builtin preset.
         Non-existent name → returns None. Broken preset.yaml → raises PresetLoadError.
    """
    for root in _preset_search_roots(project_root):
        if not root.path.is_dir():
            continue
        candidate = root.path / name
        if candidate.is_dir():
            return _load_preset_from_dir(candidate, root.label)
    return None


def list_presets(project_root: Path | None = None) -> list[ResolvedPreset]:
    """Discover and return all valid presets across all three search roots.

    Why: Powers 'xgen preset list' — the user needs to see all available presets
         and where each came from (project / global / builtin).
    What: Iterates all search roots; for each existing root, iterates
         subdirectories and attempts to load each as a preset. Broken presets
         are skipped silently in list (use 'preset validate' for error details).
         Returns presets in discovery order (project first, then global, builtin).
         Duplicate names are included (both shown; find_preset picks the first).
    Test: Create two preset dirs in project root; assert list_presets returns both.
         Mix valid and broken preset dirs; assert only valid ones are returned.
         Project and builtin both have presets; assert project themes appear first.
         At minimum 12 presets appear from the builtin tier.
    """
    presets: list[ResolvedPreset] = []
    for root in _preset_search_roots(project_root):
        if not root.path.is_dir():
            continue
        for candidate in sorted(root.path.iterdir()):
            if not candidate.is_dir():
                continue
            try:
                preset = _load_preset_from_dir(candidate, root.label)
                presets.append(preset)
            except PresetLoadError:
                # Broken presets are silently skipped in list; the validate
                # command surfaces errors for individual presets on demand.
                pass
    return presets


__all__ = [
    "PRESET_FILENAME",
    "PresetLoadError",
    "PresetRoot",
    "find_preset",
    "list_presets",
]
