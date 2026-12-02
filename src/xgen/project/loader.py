"""Project root discovery, YAML manifest loading/saving, and semantic validation.

Why: Isolates all filesystem I/O and YAML parsing so the rest of the package
     stays pure (no I/O, no heavy deps). Semantic validation lives here because
     it needs both the parsed manifest and the project root path.
What: find_project_root searches upward from a directory for xgen-project.yaml.
     load_manifest reads + parses the YAML file into ProjectManifest.
     save_manifest serialises ProjectManifest back to YAML (round-trip via pyyaml).
     validate_semantics runs cross-reference and filesystem checks, returning
     a list of ValidationIssue with precise error codes for agent consumption.
Test: In a tmp_path with an xgen-project.yaml, find_project_root(tmp_path / "sub")
     returns tmp_path. load_manifest(path_to_yaml) returns a ProjectManifest.
     validate_semantics with a missing ref file yields E_REF_MISSING.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from xgen.project.errors import ErrorCode, ProjectError, ValidationIssue
from xgen.project.schema import ProjectManifest, parse_char_ref

#: Default manifest file name inside a project directory.
MANIFEST_FILENAME: str = "xgen-project.yaml"


# ---------------------------------------------------------------------------
# Root discovery
# ---------------------------------------------------------------------------


def find_project_root(
    start: Path,
    manifest_name: str = MANIFEST_FILENAME,
) -> Path | None:
    """Walk upward from start to locate the nearest xgen-project.yaml.

    Why: Allows running xgen project commands from any subdirectory of a
         project, matching the ergonomics of git/npm.
    What: Checks each directory from start up to the filesystem root for a
         file named manifest_name. Returns the directory that contains it,
         or None if not found.
    Test: Create tmp/project/xgen-project.yaml; find_project_root(tmp/project/sub)
         returns tmp/project. find_project_root(Path("/tmp")) without a manifest
         returns None.
    """
    current = start.resolve()
    while True:
        candidate = current / manifest_name
        if candidate.is_file():
            return current
        parent = current.parent
        if parent == current:
            # Reached the filesystem root without finding the manifest.
            return None
        current = parent


def require_project_root(
    project_arg: Path | None = None,
    manifest_name: str = MANIFEST_FILENAME,
) -> tuple[Path, Path]:
    """Resolve project root and manifest path, raising ProjectError if not found.

    Why: Every command that reads/writes the manifest calls this helper so
         the "no project found" error is consistent and carries E_NO_PROJECT.
    What: If project_arg points to an existing file, uses its parent as the
         root. If it is a directory, looks for manifest_name inside it.
         If None, searches upward from cwd. Raises ProjectError(E_NO_PROJECT)
         when no manifest is found.
    Test: Pass a tmp_path with an xgen-project.yaml; assert returns (tmp_path,
         tmp_path/MANIFEST_FILENAME). Pass None with no manifest in cwd tree;
         expect ProjectError with code E_NO_PROJECT.
    """
    if project_arg is not None:
        resolved = project_arg.resolve()
        if resolved.is_file():
            manifest_path = resolved
            root = resolved.parent
        elif resolved.is_dir():
            manifest_path = resolved / manifest_name
            root = resolved
            if not manifest_path.is_file():
                raise ProjectError(
                    ErrorCode.E_MANIFEST_NOT_FOUND,
                    f"No {manifest_name!r} found in {resolved}",
                )
        else:
            raise ProjectError(
                ErrorCode.E_MANIFEST_NOT_FOUND,
                f"Path does not exist: {resolved}",
            )
    else:
        found_root = find_project_root(Path.cwd())
        if found_root is None:
            raise ProjectError(
                ErrorCode.E_NO_PROJECT,
                f"No {manifest_name!r} found in the current directory or any parent. "
                "Run 'xgen project init <path>' to create a project.",
            )
        root = found_root
        manifest_path = root / manifest_name

    return root, manifest_path


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------


def load_manifest(path: Path) -> ProjectManifest:
    """Parse an xgen-project.yaml file into a ProjectManifest.

    Why: Centralises YAML parsing and pydantic validation in one place so
         callers get a typed manifest without dealing with raw dicts.
    What: Reads the file, parses YAML (safe_load), and validates via
         ProjectManifest.model_validate. Raises ProjectError on file-not-found,
         YAML syntax errors, or schema validation failures.
    Test: Write a valid YAML to a tmp file; load_manifest returns ProjectManifest.
         Write a YAML with version=2; expect ProjectError(E_SCHEMA_VERSION).
         Write a YAML with bad field types; expect ProjectError(E_MANIFEST_INVALID).
    """
    if not path.is_file():
        raise ProjectError(
            ErrorCode.E_MANIFEST_NOT_FOUND,
            f"Manifest not found: {path}",
        )
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProjectError(
            ErrorCode.E_MANIFEST_NOT_FOUND,
            f"Cannot read manifest {path}: {exc}",
        ) from exc

    try:
        data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ProjectError(
            ErrorCode.E_MANIFEST_INVALID,
            f"YAML parse error in {path}: {exc}",
        ) from exc

    if not isinstance(data, dict):
        raise ProjectError(
            ErrorCode.E_MANIFEST_INVALID,
            f"Manifest must be a YAML mapping at the top level, got {type(data).__name__}",
        )

    try:
        manifest = ProjectManifest.model_validate(data)
    except ValidationError as exc:
        # Surface the first error's message; full details in the ValidationError.
        errors = exc.errors()
        first_msg = str(exc)
        is_version_error = False
        if errors:
            first_err = errors[0]
            first_msg = first_err["msg"]
            loc = first_err["loc"]
            is_version_error = bool(loc) and loc[0] == "version"
        if is_version_error:
            raise ProjectError(
                ErrorCode.E_SCHEMA_VERSION,
                f"Schema version error: {first_msg}",
            ) from exc
        raise ProjectError(
            ErrorCode.E_MANIFEST_INVALID,
            f"Manifest validation failed: {first_msg}",
            details={"pydantic_errors": [str(e) for e in errors]},
        ) from exc

    return manifest


def save_manifest(manifest: ProjectManifest, path: Path) -> None:
    """Serialise a ProjectManifest back to xgen-project.yaml via pyyaml.

    Why: CRUD commands (character add, scene add, storyboard add) mutate the
         in-memory manifest and must persist changes to YAML.
    What: Converts to a JSON-mode dict (paths become strings, None values
         excluded for cleanliness), then dumps as YAML with block style.
         Creates the parent directory if needed.
    Test: save_manifest(manifest, tmp_path / "test.yaml"); reload with
         load_manifest; assert they are semantically equal.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = manifest.model_dump(mode="json", exclude_none=True)
    yaml_text = yaml.dump(
        data,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    )
    path.write_text(yaml_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Semantic validation (cross-reference + filesystem checks)
# ---------------------------------------------------------------------------


def validate_semantics(
    manifest: ProjectManifest,
    project_root: Path,
) -> list[ValidationIssue]:
    """Run semantic checks on a parsed manifest and return all issues found.

    Why: These checks require the project_root path (for ref file existence)
         or cross-manifest lookups that pydantic single-field validators cannot
         do; collecting ALL issues lets the agent fix everything in one pass.
    What: Checks (with precise error codes):
         - Unique character ids → E_DUPLICATE_ID
         - Unique scene ids → E_DUPLICATE_ID
         - Unique shot ids → E_DUPLICATE_ID
         - Shot .scene references existing scene → E_SCENE_UNKNOWN
         - Shot .characters references existing characters → E_CHARACTER_UNKNOWN
         - Shot .continuity_from references existing shot → E_SHOT_UNKNOWN
         - Character .refs files exist → E_REF_MISSING
         - wan backend frames are 4n+1 → E_FRAMES_INVALID
         - Project defaults width/height are even → E_DIM_INVALID
         - Per-shot override width/height are even → E_DIM_INVALID
    Test: Give a manifest with duplicate character ids; assert one E_DUPLICATE_ID
         issue. Give a shot referencing a non-existent scene; assert E_SCENE_UNKNOWN.
         Give a character with a missing ref file; assert E_REF_MISSING.
    """
    issues: list[ValidationIssue] = []

    # --- Collect id sets for reference checks -------------------------------- #
    char_ids = [c.id for c in manifest.characters]
    scene_ids = [s.id for s in manifest.scenes]
    shot_ids = [s.id for s in manifest.storyboard]

    # --- Duplicate id checks ------------------------------------------------ #
    for label, ids in (
        ("character", char_ids),
        ("scene", scene_ids),
        ("shot", shot_ids),
    ):
        seen: set[str] = set()
        for id_val in ids:
            if id_val in seen:
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.E_DUPLICATE_ID,
                        message=f"Duplicate {label} id: {id_val!r}",
                        path=label + "s",
                        details={"id": id_val},
                    )
                )
            seen.add(id_val)

    char_id_set: set[str] = set(char_ids)
    scene_id_set: set[str] = set(scene_ids)
    shot_id_set: set[str] = set(shot_ids)

    # --- Shot cross-reference checks ---------------------------------------- #
    for idx, shot in enumerate(manifest.storyboard):
        path_prefix = f"storyboard[{idx}]"

        if shot.scene not in scene_id_set:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.E_SCENE_UNKNOWN,
                    message=f"Shot {shot.id!r}: unknown scene {shot.scene!r}",
                    path=f"{path_prefix}.scene",
                    details={"shot": shot.id, "scene": shot.scene},
                )
            )

        # Characters may use "id@variant" shorthand — parse and validate both.
        for char_ref in shot.characters:
            char_id, variant_id = parse_char_ref(char_ref)
            if char_id not in char_id_set:
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.E_CHARACTER_UNKNOWN,
                        message=f"Shot {shot.id!r}: unknown character {char_id!r}",
                        path=f"{path_prefix}.characters",
                        details={"shot": shot.id, "character": char_id},
                    )
                )
            elif variant_id is not None:
                # Character exists; validate the variant id.
                char_obj = next((c for c in manifest.characters if c.id == char_id), None)
                if char_obj is not None:
                    variant_ids = {v.id for v in char_obj.variants}
                    if variant_id not in variant_ids:
                        issues.append(
                            ValidationIssue(
                                code=ErrorCode.E_VARIANT_UNKNOWN,
                                message=(
                                    f"Shot {shot.id!r}: character {char_id!r} has no "
                                    f"variant {variant_id!r}"
                                ),
                                path=f"{path_prefix}.characters",
                                details={
                                    "shot": shot.id,
                                    "character": char_id,
                                    "variant": variant_id,
                                },
                            )
                        )

        if shot.continuity_from is not None and shot.continuity_from not in shot_id_set:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.E_SHOT_UNKNOWN,
                    message=(
                        f"Shot {shot.id!r}: continuity_from references "
                        f"unknown shot {shot.continuity_from!r}"
                    ),
                    path=f"{path_prefix}.continuity_from",
                    details={"shot": shot.id, "continuity_from": shot.continuity_from},
                )
            )

    # --- Character ref file existence --------------------------------------- #
    for char_idx, char in enumerate(manifest.characters):
        for ref_idx, ref_path in enumerate(char.refs):
            # refs are relative to the project root
            abs_ref = project_root / ref_path
            if not abs_ref.exists():
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.E_REF_MISSING,
                        message=(
                            f"Character {char.id!r} ref not found: {ref_path} (looked in {abs_ref})"
                        ),
                        path=f"characters[{char_idx}].refs[{ref_idx}]",
                        details={"character": char.id, "ref": str(ref_path)},
                    )
                )

    # --- Variant lineage cycle check ----------------------------------------- #
    for char_idx, char in enumerate(manifest.characters):
        variant_ids = {v.id for v in char.variants}
        for v_idx, variant in enumerate(char.variants):
            # Detect cycle in derived_from chain.
            visited: set[str] = set()
            current = variant.derived_from
            path_str = f"characters[{char_idx}].variants[{v_idx}].derived_from"
            while current not in ("base", "", ""):
                if current in visited:
                    issues.append(
                        ValidationIssue(
                            code=ErrorCode.E_VARIANT_CYCLE,
                            message=(
                                f"Character {char.id!r} variant {variant.id!r}: "
                                f"derived_from cycle detected at {current!r}"
                            ),
                            path=path_str,
                            details={"character": char.id, "variant": variant.id},
                        )
                    )
                    break
                if current not in variant_ids:
                    # derived_from references a variant that doesn't exist.
                    # (E_VARIANT_UNKNOWN could be added here but is lower priority;
                    #  approve command validates lineage on write.)
                    break
                visited.add(current)
                # Follow the chain.
                parent_variant = next((v for v in char.variants if v.id == current), None)
                current = parent_variant.derived_from if parent_variant else "base"

    # --- Wan frames 4n+1 check ---------------------------------------------- #
    # The resolved backend is project.defaults.video.backend unless the shot
    # overrides it. We check both the default and per-shot overrides.
    default_backend = manifest.project.defaults.video.backend

    for s_idx, shot in enumerate(manifest.storyboard):
        # Determine effective backend
        eff_backend = default_backend
        if shot.overrides and shot.overrides.video and shot.overrides.video.backend:
            eff_backend = shot.overrides.video.backend

        # Determine effective frames
        eff_frames: int | None = None
        if shot.frames is not None:
            eff_frames = shot.frames
        elif shot.overrides and shot.overrides.video and shot.overrides.video.frames is not None:
            eff_frames = shot.overrides.video.frames
        else:
            eff_frames = manifest.project.defaults.video.frames

        if eff_backend == "wan" and eff_frames is not None and (eff_frames - 1) % 4 != 0:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.E_FRAMES_INVALID,
                    message=(
                        f"Shot {shot.id!r}: wan backend requires frames == 4n+1 "
                        f"(e.g. 5, 9, 17, 41, 81); got {eff_frames}"
                    ),
                    path=f"storyboard[{s_idx}].frames",
                    details={"shot": shot.id, "frames": eff_frames, "backend": eff_backend},
                )
            )

    # --- Even dimension checks ---------------------------------------------- #
    defaults = manifest.project.defaults
    for dim_name, dim_val in (("width", defaults.width), ("height", defaults.height)):
        if dim_val % 2 != 0:
            issues.append(
                ValidationIssue(
                    code=ErrorCode.E_DIM_INVALID,
                    message=(
                        f"project.defaults.{dim_name} must be even (libx264 requirement); "
                        f"got {dim_val}"
                    ),
                    path=f"project.defaults.{dim_name}",
                    details={dim_name: dim_val},
                )
            )

    for s_idx, shot in enumerate(manifest.storyboard):
        if shot.overrides is None:
            continue
        for dim_name in ("width", "height"):
            shot_dim_val: int | None = getattr(shot.overrides, dim_name)
            if shot_dim_val is not None and shot_dim_val % 2 != 0:
                issues.append(
                    ValidationIssue(
                        code=ErrorCode.E_DIM_INVALID,
                        message=(
                            f"Shot {shot.id!r}: overrides.{dim_name} must be even; "
                            f"got {shot_dim_val}"
                        ),
                        path=f"storyboard[{s_idx}].overrides.{dim_name}",
                        details={"shot": shot.id, dim_name: shot_dim_val},
                    )
                )

    return issues


# ---------------------------------------------------------------------------
# Starter manifest content
# ---------------------------------------------------------------------------

_GITIGNORE_CONTENT: str = """\
# xgen project: rendered output is reproducible — ignore it from version control.
renders/
# xgen: binary artifacts (stills, clips, film) — gitignored
output/
# xgen: candidate stills from character adjust (transient)
candidates/
"""

_STARTER_MANIFEST_TEMPLATE: str = """\
version: 1

project:
  name: {name}
  description: "Add a short description of your film project."
  defaults:
    model: zimage-turbo
    edit_model: qwen-edit
    width: 1152
    height: 1536
    seed_base: 1000
    seed_step: 100
    video:
      backend: mflux
      frames: 16
      fps: 12

characters: []
  # Example:
  # - id: hero
  #   name: "Hero"
  #   description: "A tall figure in a blue coat."
  #   refs:
  #     - refs/hero_face.png
  #   ref_strength: 0.75

scenes: []
  # Example:
  # - id: rooftop
  #   setting: "City rooftop at night, neon signs"
  #   lighting: "cool blue moonlight, neon spill"
  #   style: "cinematic, shallow depth of field"

storyboard: []
  # Example:
  # - id: s01
  #   scene: rooftop
  #   characters: [hero]
  #   action: "Hero strides forward, coat billowing"
  #   camera: "wide shot, slightly low angle"
  #   frames: 16
"""


def scaffold_project(
    project_dir: Path,
    name: str,
    force: bool = False,
) -> dict[str, Path]:
    """Create a starter project directory with manifest, refs/, and .gitignore.

    Why: Gives new users a valid, runnable starting point without having to
         author the YAML schema from scratch.
    What: Creates project_dir/, refs/, xgen-project.yaml (starter template),
         and .gitignore. Raises ProjectError(E_MANIFEST_INVALID) if the
         manifest already exists and force=False (idempotency guard).
    Test: scaffold_project(tmp_path / "myfilm", "my-film"); assert
         (tmp_path / "myfilm" / "xgen-project.yaml").exists().
         Call again without force=True; expect ProjectError.
    """
    manifest_path = project_dir / MANIFEST_FILENAME
    refs_dir = project_dir / "refs"

    if manifest_path.exists() and not force:
        raise ProjectError(
            ErrorCode.E_MANIFEST_INVALID,
            f"Manifest already exists: {manifest_path}. Use --force to overwrite.",
        )

    # Create directories
    project_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    # Write starter manifest
    safe_name = name or project_dir.name
    manifest_path.write_text(
        _STARTER_MANIFEST_TEMPLATE.format(name=_yaml_quote(safe_name)),
        encoding="utf-8",
    )

    # Write .gitignore
    gitignore_path = project_dir / ".gitignore"
    if not gitignore_path.exists():
        gitignore_path.write_text(_GITIGNORE_CONTENT, encoding="utf-8")

    return {
        "project_dir": project_dir,
        "manifest": manifest_path,
        "refs_dir": refs_dir,
        "gitignore": gitignore_path,
    }


def _yaml_quote(s: str) -> str:
    """Wrap a string in double quotes if it contains special YAML characters.

    Why: Project names with spaces or colons would break the YAML template
         if inserted verbatim.
    What: Returns '"s"' (double-quoted) unconditionally to be safe; pyyaml
         will re-parse correctly.
    Test: _yaml_quote("my film") == '"my film"'.
    """
    # Always quote: avoids any YAML special character issues in project names.
    escaped = s.replace('"', '\\"')
    return f'"{escaped}"'


def _manifest_path_for_root(root: Path) -> Path:
    """Return the canonical manifest path for a project root directory.

    Why: Single-source helper so callers never hard-code the filename.
    What: Returns root / MANIFEST_FILENAME.
    Test: _manifest_path_for_root(Path("/tmp/proj")) ==
         Path("/tmp/proj/xgen-project.yaml").
    """
    return root / MANIFEST_FILENAME
