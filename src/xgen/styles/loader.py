"""Style-template discovery, loading, resolution, and user-tier CRUD writes.

Why: Isolates all filesystem I/O for style templates so schema, API, CLI,
     and tests stay pure. Offline-safe — no MLX imports. Mirrors
     xgen.presets.loader with a third 'builtin' tier for package-shipped
     templates.
What: Discovers template directories under ./style-templates/<name>
     (project-local), ~/Library/Application Support/xflux/style-templates/<name>
     (global), and the package-level builtin directory at
     Path(__file__).parent / "builtin" / <name> (built-in). Each template is
     a directory containing template.yaml. find_style_template returns the
     first match (project wins over global wins over builtin).
     list_style_templates returns all discovered templates across all three
     roots. save_style_template and delete_style_template write/remove ONLY
     the global (user) tier — the CRUD create/update/delete path (see
     xgen.api.app) must never touch project-local or package builtin
     templates. A legacy ~/.xgen/style-templates directory (if present) is
     auto-migrated into the new location on first resolution — see
     xgen.paths.migrate_legacy_xgen_dirs.
Test: Create a temp template dir; find_style_template returns a
     ResolvedStyleTemplate. Create two templates (one project, one global
     with same name); find_style_template returns the project one. Built-in
     template "pen-ink-crosshatch-portrait" loads without error. Missing
     file / bad YAML -> clear StyleTemplateLoadError. save_style_template
     writes under ~/Library/Application Support/xflux/style-templates/<name>/
     template.yaml.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from xgen.model_registry import MODEL_REGISTRY
from xgen.paths import migrate_legacy_xgen_dirs
from xgen.paths import style_templates_dir as _support_style_templates_dir
from xgen.styles.schema import ResolvedStyleTemplate, StyleTemplateSpec

#: File name of the style-template definition inside each template directory.
TEMPLATE_FILENAME: str = "template.yaml"


class StyleTemplateLoadError(Exception):
    """Raised when a template directory exists but cannot be loaded or validated.

    Why: Distinct from returning None so callers can distinguish "template
         not found" (None from find_style_template) from "template found but
         broken" (exception). Mirrors PresetLoadError.
    What: Carries a human-readable message with the template name and reason.
    Test: Load a template dir with missing template.yaml -> raises
         StyleTemplateLoadError. Load a dir with bad YAML -> raises
         StyleTemplateLoadError.
    """


@dataclass(frozen=True)
class StyleTemplateRoot:
    """Represents one root directory in the style-template search path.

    Why: Wraps a search root with its label ('project', 'global', or
         'builtin') so list_style_templates can report which root each
         template came from. Mirrors PresetRoot.
    What: path is the absolute Path to the root; label is one of the three
         tiers.
    Test: StyleTemplateRoot(path=Path("/tmp"), label="builtin");
         assert .label == "builtin".
    """

    path: Path
    label: str


def _style_template_search_roots(project_root: Path | None = None) -> list[StyleTemplateRoot]:
    """Return the ordered list of style-template search roots (project -> global -> builtin).

    Why: Centralises search path construction so find_style_template and
         list_style_templates use identical resolution order. First match
         wins: project-local overrides global; global overrides built-in
         package templates. Mirrors presets/loader.py's
         _preset_search_roots. The global root lives under macOS
         Application Support (see xgen.paths); calling
         migrate_legacy_xgen_dirs() here ensures a pre-existing
         ~/.xgen/style-templates directory is moved into place before it is
         searched.
    What: Returns three StyleTemplateRoot objects. project_root defaults to
         cwd when None. Non-existent roots are included (callers skip them
         when iterating). The builtin root is resolved from __file__ so it
         works in editable and wheel installs without importlib.resources.
    Test: project_root=Path("/tmp"); assert result[0].path ==
         Path("/tmp/style-templates") and result[0].label == "project".
         result[2].label == "builtin". result[2].path ==
         Path(__file__).parent / "builtin".
    """
    base = (project_root or Path.cwd()).resolve()
    pkg_builtin = Path(__file__).parent / "builtin"
    migrate_legacy_xgen_dirs()
    return [
        StyleTemplateRoot(path=base / "style-templates", label="project"),
        StyleTemplateRoot(path=_global_style_templates_root(), label="global"),
        StyleTemplateRoot(path=pkg_builtin, label="builtin"),
    ]


def _global_style_templates_root() -> Path:
    """Return the global (user-tier) style-templates root under Application Support.

    Why: Shared by _style_template_search_roots (read path) and
         save_style_template/delete_style_template (write path) so both
         agree on exactly one directory — the only tier CRUD writes are
         permitted to touch.
    What: Returns xgen.paths.style_templates_dir(), i.e.
         ~/Library/Application Support/xflux/style-templates (or
         XGEN_SUPPORT_DIR/style-templates when overridden). Does not create
         the directory.
    Test: assert _global_style_templates_root() == _support_style_templates_dir().
    """
    return _support_style_templates_dir()


def _load_style_template_from_dir(template_dir: Path, source_root: str) -> ResolvedStyleTemplate:
    """Load and validate a single style-template directory into a ResolvedStyleTemplate.

    Why: Encapsulates YAML parsing, pydantic validation, and asset path
         resolution so every caller gets a consistent, fully-resolved
         result. Mirrors presets/loader.py's _load_preset_from_dir.
    What: Reads template_dir/template.yaml, parses YAML, validates via
         StyleTemplateSpec, then resolves reference_thumbnail/example_image
         to absolute paths inside template_dir. Raises
         StyleTemplateLoadError on any error.
    Test: Write a valid template.yaml to a temp dir; assert
         _load_style_template_from_dir returns ResolvedStyleTemplate with
         source_dir == temp dir. Missing template.yaml ->
         StyleTemplateLoadError. Bad YAML -> StyleTemplateLoadError.
         ValidationError -> StyleTemplateLoadError. Relative
         reference_thumbnail -> resolved to an absolute Path.
    """
    template_yaml = template_dir / TEMPLATE_FILENAME
    if not template_yaml.is_file():
        raise StyleTemplateLoadError(
            f"Style template directory {template_dir} has no {TEMPLATE_FILENAME!r}. "
            "Each style template must contain a template.yaml file."
        )

    try:
        raw_text = template_yaml.read_text(encoding="utf-8")
    except OSError as exc:
        raise StyleTemplateLoadError(f"Cannot read {template_yaml}: {exc}") from exc

    try:
        data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise StyleTemplateLoadError(f"YAML parse error in {template_yaml}: {exc}") from exc

    if not isinstance(data, dict):
        raise StyleTemplateLoadError(
            f"{template_yaml} must be a YAML mapping at the top level, got {type(data).__name__}"
        )

    # Inject the template name from the directory name if not provided in YAML.
    data.setdefault("name", template_dir.name)

    try:
        spec = StyleTemplateSpec.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        msg = errors[0]["msg"] if errors else str(exc)
        raise StyleTemplateLoadError(
            f"Style template {template_dir.name!r} validation failed: {msg}"
        ) from exc

    # Validate model against MODEL_REGISTRY so a typo in template.yaml fails
    # at load/validate time rather than crashing at render time.
    if spec.model not in MODEL_REGISTRY:
        valid_models = ", ".join(sorted(MODEL_REGISTRY))
        raise StyleTemplateLoadError(
            f"Style template {template_dir.name!r}: model {spec.model!r} is not a "
            f"recognised model. Valid models: {valid_models}"
        )

    resolved_thumbnail = (
        template_dir / spec.reference_thumbnail if spec.reference_thumbnail is not None else None
    )
    resolved_example = template_dir / spec.example_image if spec.example_image is not None else None

    return ResolvedStyleTemplate(
        spec=spec,
        source_dir=template_dir,
        source_root=source_root,
        reference_thumbnail=resolved_thumbnail,
        example_image=resolved_example,
    )


def find_style_template(
    name: str, project_root: Path | None = None
) -> ResolvedStyleTemplate | None:
    """Find a style template by name, searching project -> global -> builtin roots.

    Why: Project-local templates take precedence over global, which take
         precedence over built-in package templates. This lets projects and
         users override built-in templates without changing the package.
         Mirrors find_preset.
    What: Iterates search roots in order; returns the first
         ResolvedStyleTemplate where template_dir.name == name and
         template_dir/template.yaml exists and is valid. Returns None when
         no root contains a matching template directory. Raises
         StyleTemplateLoadError when the template directory exists but is
         broken (missing/invalid YAML or validation failure).
    Test: Place template "mystyle" in project root; find_style_template
         ("mystyle") returns it. Place in both project and global; assert
         project wins. find_style_template("pen-ink-crosshatch-portrait")
         returns the builtin template. Non-existent name -> returns None.
         Broken template.yaml -> raises StyleTemplateLoadError.
    """
    for root in _style_template_search_roots(project_root):
        if not root.path.is_dir():
            continue
        candidate = root.path / name
        if candidate.is_dir():
            return _load_style_template_from_dir(candidate, root.label)
    return None


def list_style_templates(project_root: Path | None = None) -> list[ResolvedStyleTemplate]:
    """Discover and return all valid style templates across all three search roots.

    Why: Powers 'xgen style template list' and GET /v1/style/templates — users
         need to see all available templates and where each came from
         (project / global / builtin). Mirrors list_presets.
    What: Iterates all search roots; for each existing root, iterates
         subdirectories and attempts to load each as a template. Broken
         templates are skipped silently in list (use 'template validate' for
         error details). Returns templates in discovery order (project
         first, then global, builtin). Duplicate names are included (both
         shown; find_style_template picks the first).
    Test: Create two template dirs in project root; assert
         list_style_templates returns both. Mix valid and broken template
         dirs; assert only valid ones are returned. At minimum 3 templates
         appear from the builtin tier.
    """
    templates: list[ResolvedStyleTemplate] = []
    for root in _style_template_search_roots(project_root):
        if not root.path.is_dir():
            continue
        for candidate in sorted(root.path.iterdir()):
            if not candidate.is_dir():
                continue
            try:
                templates.append(_load_style_template_from_dir(candidate, root.label))
            except StyleTemplateLoadError:
                # Broken templates are silently skipped in list; the validate
                # command surfaces errors for individual templates on demand.
                pass
    return templates


def save_style_template(spec: StyleTemplateSpec) -> Path:
    """Write spec as YAML to the global (user) tier, creating or overwriting it.

    Why: Powers both the create and update CRUD paths (POST/PUT
         /v1/style/templates) — a single write helper that ALWAYS targets
         ~/Library/Application Support/xflux/style-templates/<name>/template.yaml,
         never the project or builtin tiers, so a client can never
         accidentally (or maliciously) overwrite a package-shipped template.
    What: Creates the directory
         ~/Library/Application Support/xflux/style-templates/<spec.name> if
         missing, serialises spec (excluding unset/None fields for a clean
         YAML file) to template.yaml, and returns the written path.
    Test: save_style_template(StyleTemplateSpec(name="x",
         instruction="draw as ink art")) writes
         ~/Library/Application Support/xflux/style-templates/x/template.yaml;
         re-loading via find_style_template("x") returns
         source_root == "global".
    """
    template_dir = _global_style_templates_root() / spec.name
    template_dir.mkdir(parents=True, exist_ok=True)
    template_path = template_dir / TEMPLATE_FILENAME
    data = spec.model_dump(exclude_none=True)
    template_path.write_text(yaml.dump(data, sort_keys=False), encoding="utf-8")
    return template_path


def delete_style_template(name: str) -> None:
    """Delete the user-tier (global) style template directory for `name`.

    Why: Powers DELETE /v1/style/templates/{name}. Only ever touches
         ~/Library/Application Support/xflux/style-templates/<name> —
         deleting a project-local or builtin template is never possible
         through this function; the caller (xgen.api.app) is responsible
         for checking find_style_template's source_root and returning 403
         BEFORE calling this, so a 404 here always means "no user-tier
         override exists", not "the name doesn't exist at all".
    What: Removes ~/Library/Application Support/xflux/style-templates/<name>
         (and its contents) recursively. Raises FileNotFoundError when that
         directory does not exist.
    Test: After save_style_template(spec), delete_style_template(spec.name)
         removes the directory; a second call raises FileNotFoundError.
    """
    template_dir = _global_style_templates_root() / name
    if not template_dir.is_dir():
        raise FileNotFoundError(f"No user-tier style template named {name!r} found.")
    shutil.rmtree(template_dir)


__all__ = [
    "TEMPLATE_FILENAME",
    "StyleTemplateLoadError",
    "StyleTemplateRoot",
    "delete_style_template",
    "find_style_template",
    "list_style_templates",
    "save_style_template",
]
