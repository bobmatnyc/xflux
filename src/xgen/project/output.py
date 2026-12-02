"""Output path resolution: separates descriptor files from binary artifacts.

Why: Descriptors (manifest YAML, lockfile, per-shot JSON sidecars) are small,
     text, and version-controlled. Binaries (stills, previews, clips, film,
     imported refs) are large, gitignored, and RELOCATABLE to a different drive
     (e.g. /Volumes/ExampleModels/renders). Separating them keeps the project portable:
     the manifest + lockfile travel with the project; binaries can live anywhere
     the lockfile records their actual path.
What: Provides path-resolution functions for stills, previews, clips, and
     descriptors. Respects the project-level OutputConfig (binary_dir /
     descriptor_dir). Also provides generate_gitignore() and update_gitignore()
     so the binary dir is always gitignored.
Test: binary_dir_for(root, None) == root / "output".
     binary_dir_for(root, OutputConfig(binary_dir=Path("/ExampleModels"))) == Path("/ExampleModels").
     still_path("s01", "ab12cd34", root, None) == root / "output/stills/s01_ab12cd34.png".
     descriptor_dir_for(root, None) == root.
"""

from __future__ import annotations

from pathlib import Path

from xgen.project.schema import OutputConfig

# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------


def binary_dir_for(project_root: Path, cfg: OutputConfig | None) -> Path:
    """Return the binary output directory (stills, clips, film, previews).

    Why: Centralises the binary-dir resolution so all callers agree on the
         same path rather than each computing it independently.
    What: Returns cfg.binary_dir if explicitly set, otherwise project_root/output.
    Test: binary_dir_for(Path("/p"), None) == Path("/p/output").
         binary_dir_for(Path("/p"), OutputConfig(binary_dir=Path("/ssd"))) == Path("/ssd").
    """
    if cfg and cfg.binary_dir is not None:
        return cfg.binary_dir
    return project_root / "output"


def descriptor_dir_for(project_root: Path, cfg: OutputConfig | None) -> Path:
    """Return the descriptor output directory (per-shot JSON sidecars).

    Why: Descriptors are small text files that should live near the manifest
         (version-controlled), not in the binary dir (gitignored).
    What: Returns cfg.descriptor_dir if explicitly set, otherwise project_root.
    Test: descriptor_dir_for(Path("/p"), None) == Path("/p").
         descriptor_dir_for(Path("/p"), OutputConfig(descriptor_dir=Path("/d"))) == Path("/d").
    """
    if cfg and cfg.descriptor_dir is not None:
        return cfg.descriptor_dir
    return project_root


# ---------------------------------------------------------------------------
# Per-shot path helpers
# ---------------------------------------------------------------------------


def still_path(
    shot_id: str,
    hash_short: str,
    project_root: Path,
    cfg: OutputConfig | None = None,
    *,
    preview: bool = False,
) -> Path:
    """Return the canonical path for a shot's rendered still image.

    Why: Deterministic paths keyed by shot_id + hash_short prevent collisions
         and allow status to verify artifact existence without reading the lockfile.
    What: Returns binary_dir / ("previews" if preview else "stills") /
         f"{shot_id}_{hash_short}.png".
    Test: still_path("s01", "ab12", Path("/p")) == Path("/p/output/stills/s01_ab12.png").
         still_path("s01", "ab12", Path("/p"), preview=True) == Path("/p/output/previews/s01_ab12.png").
    """
    subdir = "previews" if preview else "stills"
    return binary_dir_for(project_root, cfg) / subdir / f"{shot_id}_{hash_short}.png"


def clip_path(
    shot_id: str,
    hash_short: str,
    project_root: Path,
    cfg: OutputConfig | None = None,
    *,
    preview: bool = False,
) -> Path:
    """Return the canonical path for a shot's video clip.

    Why: Same determinism rationale as still_path; clips live under clips/ or
         preview_clips/ so binary dir listing stays organised.
    What: Returns binary_dir / ("preview_clips" if preview else "clips") /
         f"{shot_id}_{hash_short}.mp4".
    Test: clip_path("s01", "ab12", Path("/p")) == Path("/p/output/clips/s01_ab12.mp4").
         clip_path("s01", "ab12", Path("/p"), preview=True) == Path("/p/output/preview_clips/s01_ab12.mp4").
    """
    subdir = "preview_clips" if preview else "clips"
    return binary_dir_for(project_root, cfg) / subdir / f"{shot_id}_{hash_short}.mp4"


def descriptor_path(
    shot_id: str,
    project_root: Path,
    cfg: OutputConfig | None = None,
) -> Path:
    """Return the canonical path for a shot's descriptor JSON sidecar.

    Why: Descriptor JSONs record seed/hash/prompt for each shot and are meant
         to be version-controlled alongside the manifest.
    What: Returns descriptor_dir / "descriptors" / f"{shot_id}.json".
    Test: descriptor_path("s01", Path("/p")) == Path("/p/descriptors/s01.json").
    """
    return descriptor_dir_for(project_root, cfg) / "descriptors" / f"{shot_id}.json"


def film_path(
    project_name: str,
    project_root: Path,
    cfg: OutputConfig | None = None,
) -> Path:
    """Return the canonical path for the assembled film.

    Why: Film is a binary artifact that belongs in binary_dir/film/.
    What: Returns binary_dir / "film" / f"{project_name}.mp4".
    Test: film_path("my-film", Path("/p")) == Path("/p/output/film/my-film.mp4").
    """
    return binary_dir_for(project_root, cfg) / "film" / f"{project_name}.mp4"


# ---------------------------------------------------------------------------
# .gitignore management
# ---------------------------------------------------------------------------

_GITIGNORE_BINARY_MARKER = "# xgen: binary artifacts (stills, clips, film) — gitignored"


def generate_gitignore_entries(project_root: Path, cfg: OutputConfig | None = None) -> str:
    """Return the gitignore block for the project's binary dir.

    Why: Binary artifacts are reproducible and must not be committed; automating
         the gitignore update prevents accidental large-file commits.
    What: Generates a block that ignores the binary_dir relative to project_root.
         If binary_dir is outside project_root (e.g. /Volumes/ExampleModels), it's an
         absolute path pattern — still gitignored locally but not portable.
    Test: generate_gitignore_entries(Path("/p"), None) contains "output/".
    """
    bdir = binary_dir_for(project_root, cfg)
    try:
        rel = bdir.relative_to(project_root)
        pattern = str(rel) + "/"
    except ValueError:
        # binary_dir is outside project_root — use absolute path.
        pattern = str(bdir) + "/"

    lines = [
        _GITIGNORE_BINARY_MARKER,
        pattern,
        "# xgen: candidate stills from character adjust (transient)",
        "candidates/",
        "",
    ]
    return "\n".join(lines)


def character_candidates_dir(
    char_id: str,
    project_root: Path,
    cfg: OutputConfig | None = None,
) -> Path:
    """Return the directory for candidate stills from 'character adjust'.

    Why: Centralises the candidates-dir path so adjust and approve agree on
         the same location without each computing it independently.
    What: Returns binary_dir / "character" / char_id / "candidates".
         Candidates are transient, gitignored, and live in the binary dir.
    Test: character_candidates_dir("ada", Path("/p")) ==
         Path("/p/output/character/ada/candidates").
    """
    return binary_dir_for(project_root, cfg) / "character" / char_id / "candidates"


def character_candidate_path(
    char_id: str,
    index: int,
    seed: int,
    project_root: Path,
    cfg: OutputConfig | None = None,
) -> Path:
    """Return the canonical path for one candidate still from 'character adjust'.

    Why: Deterministic name (index + seed) prevents collisions across runs and
         makes the filename self-documenting for the approve step.
    What: Returns character_candidates_dir(char_id, ...) / "cand{index}_{seed}.png".
    Test: character_candidate_path("ada", 0, 1000, Path("/p")) ==
         Path("/p/output/character/ada/candidates/cand0_1000.png").
    """
    return character_candidates_dir(char_id, project_root, cfg) / f"cand{index}_{seed}.png"


def character_ref_versioned_path(
    char_id: str,
    variant_id: str,
    version: int,
    project_root: Path,
) -> Path:
    """Return the canonical versioned path for an approved character-variant ref.

    Why: Approved refs are version-controlled (in refs/) so they travel with the
         manifest and are not gitignored.  The versioned name prevents overwriting
         earlier approved refs.
    What: Returns project_root / "refs" / "{char_id}__{variant_id}__v{version}.png".
         Note: this path is NOT under binary_dir (intentionally version-controlled).
    Test: character_ref_versioned_path("ada", "winter_coat", 1, Path("/p")) ==
         Path("/p/refs/ada__winter_coat__v1.png").
    """
    return project_root / "refs" / f"{char_id}__{variant_id}__v{version}.png"


def update_gitignore(project_root: Path, cfg: OutputConfig | None = None) -> None:
    """Write or update the project .gitignore to ignore the binary dir.

    Why: Ensures the binary dir is always gitignored so large artifacts are
         never accidentally committed.
    What: If .gitignore exists and already contains the marker line, replaces
         the block. Otherwise, appends the block at the end of the file.
         Idempotent: running twice produces the same result.
    Test: After update_gitignore(tmp_path), assert "output/" in
         (tmp_path / ".gitignore").read_text().
    """
    gitignore = project_root / ".gitignore"
    new_block = generate_gitignore_entries(project_root, cfg)

    if gitignore.exists():
        content = gitignore.read_text(encoding="utf-8")
        if _GITIGNORE_BINARY_MARKER in content:
            # Replace existing block (from marker to next blank-line section).
            lines = content.splitlines()
            new_lines: list[str] = []
            skip = False
            replaced = False
            for line in lines:
                if line == _GITIGNORE_BINARY_MARKER:
                    skip = True
                    if not replaced:
                        new_lines.append(new_block)
                        replaced = True
                    continue
                if skip and line == "":
                    # End of our block.
                    skip = False
                    continue
                if not skip:
                    new_lines.append(line)
            # Join parts; ensure exactly one trailing newline regardless of
            # whether new_block itself ends with \n.
            joined = "\n".join(new_lines)
            if not joined.endswith("\n"):
                joined += "\n"
            gitignore.write_text(joined, encoding="utf-8")
            return
        # Append to existing file.
        content_with_sep = content if content.endswith("\n") else content + "\n"
        gitignore.write_text(content_with_sep + "\n" + new_block, encoding="utf-8")
    else:
        gitignore.write_text(new_block, encoding="utf-8")
