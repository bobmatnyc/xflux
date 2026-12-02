"""Tests for the persona skill sets bundled in the xgen package.

Why: Verifies that every SKILL.md in the skill tree ships correctly as
     package data, has valid YAML frontmatter (name + description), and
     is non-empty. Also verifies that the expected per-persona skill
     directories exist and that the install command copies them correctly.
What: Offline tests — no MLX imports, no model downloads, no network.
     Uses tmp_path and monkeypatch to avoid touching the real .claude/.
Test scope:
  - Each SKILL.md has valid YAML frontmatter: name and description fields
  - Each SKILL.md body is non-empty (not just frontmatter)
  - Expected skill directories exist for each persona
  - 'personas install' copies the skill trees to the target directory
  - The skills/ directory has at least 3 persona subdirectories
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from xgen.personas.cli import (
    _SKILLS_DIR,
    _get_skill_dirs,
    personas_app,
)

runner = CliRunner()

# ---------------------------------------------------------------------------
# Package-level skill directory
# ---------------------------------------------------------------------------

# Expected persona names (sub-directory names under skills/)
_EXPECTED_PERSONAS = ["photographer", "illustrator", "storyboarder"]

# Minimum skills per persona (priority subset for this PR)
_MIN_SKILLS_PER_PERSONA = 4

# Expected skill directories per persona (subset shipped in this PR)
_EXPECTED_SKILLS: dict[str, list[str]] = {
    "photographer": [
        "style-ref-transfer",
        "controlnet-composition",
        "detail-upscale",
        "portrait-workflow",
        # Long-tail photographer skills (PR feat/photographer-skills-longtail)
        "natural-light",
        "studio-lighting",
        "dof-and-lens",
        "exposure-tones",
        "targeted-retouch",
        "batch-exploration",
        "preset-authoring",
        # Structured-controls skills (PR feat/37-structured-controls stage 3)
        "style",
        "shot-size",
        "composition",
        "color-grading",
    ],
    "illustrator": [
        "long-prompt-architecture",
        "text-and-layout",
        "kontext-editing",
        "fill-inpaint",
        # Long-tail illustrator skills (PR feat/illustrator-skills-longtail)
        "style-library",
        "style-transfer-redux",
        "img2img-iteration",
        "controlnet-sketch",
        "commercial-safe",
        "color-palette",
        "character-consistency",
        "preset-authoring",
        # Structured-controls skills (PR feat/37-structured-controls stage 3)
        "medium-and-rendering",
    ],
    "storyboarder": [
        "project-init",
        "character-development",
        "shot-composition",
        "tween-motion-preview",
        # Long-tail storyboarder skills (PR feat/storyboarder-skills-longtail)
        "camera-language",
        "wan-i2v-budgeting",
        "build-caching",
        "agentic-recipes",
        "character-variants",
        "assembly-workflow",
        "preset-theme-integration",
        "reference-management",
    ],
}


def test_skills_dir_exists() -> None:
    """The skills/ sub-directory must exist inside the personas package.

    Why: All skill trees live here; a missing dir means no content shipped.
    What: Asserts _SKILLS_DIR is a directory.
    Test: Assert _SKILLS_DIR.is_dir() is True.
    """
    assert _SKILLS_DIR.is_dir(), f"skills/ dir missing: {_SKILLS_DIR}"


def test_three_persona_skill_dirs_exist() -> None:
    """All three persona skill directories must exist under skills/.

    Why: Each persona has its own sub-directory; missing one means content
         did not ship.
    What: Asserts that photographer/, illustrator/, and storyboarder/
         all exist as sub-directories of _SKILLS_DIR.
    Test: Assert each Path.is_dir() is True.
    """
    for persona in _EXPECTED_PERSONAS:
        d = _SKILLS_DIR / persona
        assert d.is_dir(), f"Missing persona skill dir: {d}"


@pytest.mark.parametrize("persona", _EXPECTED_PERSONAS)
def test_persona_has_minimum_skills(persona: str) -> None:
    """Each persona must have at least 4 skill sub-directories.

    Why: The priority subset for this PR is 4 skills per persona (12 total).
    What: Counts immediate sub-directories under the persona skill dir.
    Test: Assert count >= 4 for each persona.
    """
    persona_dir = _SKILLS_DIR / persona
    if not persona_dir.is_dir():
        pytest.skip(f"Persona skill dir missing: {persona_dir}")

    skill_dirs = [d for d in persona_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    assert len(skill_dirs) >= _MIN_SKILLS_PER_PERSONA, (
        f"Persona '{persona}' has {len(skill_dirs)} skills; "
        f"expected at least {_MIN_SKILLS_PER_PERSONA}"
    )


@pytest.mark.parametrize(
    "persona,skill",
    [(persona, skill) for persona, skills in _EXPECTED_SKILLS.items() for skill in skills],
    ids=lambda x: x if isinstance(x, str) else x,
)
def test_expected_skill_directory_exists(persona: str, skill: str) -> None:
    """Each expected skill directory must exist with a SKILL.md file.

    Why: Ensures no skill was accidentally omitted from the package.
    What: Checks that <persona>/<skill>/SKILL.md exists.
    Test: Assert path.exists() is True for each expected skill.
    """
    skill_path = _SKILLS_DIR / persona / skill / "SKILL.md"
    assert skill_path.exists(), f"Missing skill file: {skill_path}"


# ---------------------------------------------------------------------------
# SKILL.md frontmatter validation
# ---------------------------------------------------------------------------


# Collect all SKILL.md files for parametrized tests.
def _all_skill_md_files() -> list[Path]:
    """Return all SKILL.md files in the skills/ tree."""
    if not _SKILLS_DIR.is_dir():
        return []
    return sorted(_SKILLS_DIR.rglob("SKILL.md"))


_ALL_SKILL_FILES = _all_skill_md_files()


def test_skill_tree_minimum_count() -> None:
    """The shipped skills tree must contain at least 40 SKILL.md files.

    Why: Guards against vacuous parametrize passes when the skills/ directory
         is absent or incomplete — if _ALL_SKILL_FILES is empty the parametrized
         tests above produce zero items and all "pass" without checking anything.
    What: Asserts len(_ALL_SKILL_FILES) >= 40:
         15 photographer skills (4 original + 7 long-tail + 4 structured-controls)
         + 13 illustrator skills (4 original + 8 long-tail + 1 structured-controls)
         + 12 storyboarder skills (4 original + 8 long-tail) = 40 minimum.
    Test: Assert count directly; failure message lists what was found.
    """
    assert len(_ALL_SKILL_FILES) >= 40, (
        f"Expected at least 40 SKILL.md files in the skills tree, "
        f"found {len(_ALL_SKILL_FILES)}: {[str(p) for p in _ALL_SKILL_FILES]}"
    )


@pytest.mark.parametrize(
    "skill_file",
    _ALL_SKILL_FILES,
    ids=lambda p: str(p.relative_to(_SKILLS_DIR)),
)
def test_skill_md_is_non_empty(skill_file: Path) -> None:
    """Each SKILL.md must be non-empty (not a placeholder).

    Why: An empty or whitespace-only file indicates accidental scaffolding.
    What: Reads the file and checks that stripped content is non-empty.
    Test: Assert len(content.strip()) > 50 (arbitrary minimum for meaningful content).
    """
    content = skill_file.read_text(encoding="utf-8")
    assert len(content.strip()) > 50, (
        f"SKILL.md is too short (likely empty placeholder): {skill_file}"
    )


@pytest.mark.parametrize(
    "skill_file",
    _ALL_SKILL_FILES,
    ids=lambda p: str(p.relative_to(_SKILLS_DIR)),
)
def test_skill_md_has_frontmatter_name(skill_file: Path) -> None:
    """Each SKILL.md must have a 'name' field in YAML frontmatter.

    Why: Claude Code uses the 'name' field to identify and describe the skill.
    What: Scans lines between the first two '---' delimiters for 'name:'.
    Test: Assert 'name:' key exists with a non-empty value.
    """
    content = skill_file.read_text(encoding="utf-8")
    lines = content.splitlines()

    in_fm = False
    name_value: str | None = None
    for line in lines:
        stripped = line.strip()
        if stripped == "---":
            if not in_fm:
                in_fm = True
                continue
            else:
                break
        if in_fm and stripped.startswith("name:"):
            name_value = stripped[len("name:") :].strip().strip("\"'")
            break

    assert name_value is not None, (
        f"{skill_file.relative_to(_SKILLS_DIR)}: no 'name:' in YAML frontmatter"
    )
    assert name_value, f"{skill_file.relative_to(_SKILLS_DIR)}: frontmatter 'name' is empty"


@pytest.mark.parametrize(
    "skill_file",
    _ALL_SKILL_FILES,
    ids=lambda p: str(p.relative_to(_SKILLS_DIR)),
)
def test_skill_md_has_frontmatter_description(skill_file: Path) -> None:
    """Each SKILL.md must have a 'description' field in YAML frontmatter.

    Why: The description tells the agent when to use this skill.
    What: Scans frontmatter for a line starting with 'description:'.
    Test: Assert 'description:' key exists in frontmatter.
    """
    content = skill_file.read_text(encoding="utf-8")
    lines = content.splitlines()

    in_fm = False
    has_description = False
    for line in lines:
        stripped = line.strip()
        if stripped == "---":
            if not in_fm:
                in_fm = True
                continue
            else:
                break
        if in_fm and (
            stripped.startswith("description:") or stripped.rstrip(":>|").strip() == "description"
        ):
            has_description = True
            break

    assert has_description, (
        f"{skill_file.relative_to(_SKILLS_DIR)}: no 'description' in YAML frontmatter"
    )


# ---------------------------------------------------------------------------
# _get_skill_dirs() reflects the installed skill tree
# ---------------------------------------------------------------------------


def test_get_skill_dirs_returns_three_personas() -> None:
    """_get_skill_dirs() must return exactly three persona directories.

    Why: Confirms discovery logic finds all three persona skill trees.
    What: Calls _get_skill_dirs() and checks count and names.
    Test: Assert len == 3; assert photographer, illustrator, storyboarder present.
    """
    dirs = _get_skill_dirs()
    assert len(dirs) == 3, f"Expected 3 persona skill dirs, got {len(dirs)}: {dirs}"
    names = {d.name for d in dirs}
    for expected in _EXPECTED_PERSONAS:
        assert expected in names, f"Persona '{expected}' not in skill dirs: {names}"


# ---------------------------------------------------------------------------
# Install copies the skills tree to the target
# ---------------------------------------------------------------------------


def test_personas_install_local_copies_skill_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'personas install' copies skill trees to .claude/skills/xflux-<persona>/.

    Why: The install command must deploy skill trees alongside agent files.
    What: Monkeypatches cwd to tmp_path (local install); asserts that
         three xflux-<persona>/ directories appear under tmp_path/.claude/skills/.
    Test: Assert exit_code == 0; assert each skill directory exists.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(personas_app, ["install", "--local"])
    assert result.exit_code == 0, f"personas install failed:\n{result.output}"

    target_skills = tmp_path / ".claude" / "skills"
    for persona in _EXPECTED_PERSONAS:
        skill_dir = target_skills / f"xflux-{persona}"
        assert skill_dir.is_dir(), (
            f"Expected skill dir {skill_dir} after install.\ninstall output:\n{result.output}"
        )


def test_personas_install_local_skill_dir_has_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed skill directories must contain the expected skill sub-dirs.

    Why: Verifies that copytree copies the full skill tree, not an empty dir.
    What: After install, checks that at least 4 skill sub-directories exist
         under the installed xflux-photographer/ dir.
    Test: Assert len(skill subdirs) >= 4.
    """
    monkeypatch.chdir(tmp_path)
    runner.invoke(personas_app, ["install", "--local"])

    installed_photographer = tmp_path / ".claude" / "skills" / "xflux-photographer"
    if not installed_photographer.is_dir():
        pytest.skip("photographer skills not installed — likely no skills bundled")

    skill_subdirs = [
        d for d in installed_photographer.iterdir() if d.is_dir() and not d.name.startswith(".")
    ]
    assert len(skill_subdirs) >= _MIN_SKILLS_PER_PERSONA, (
        f"Expected at least {_MIN_SKILLS_PER_PERSONA} skills in xflux-photographer/, "
        f"got {len(skill_subdirs)}: {[d.name for d in skill_subdirs]}"
    )


def test_personas_install_global_copies_skill_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'personas install --global' copies skill trees to ~/.claude/skills/xflux-<persona>/.

    Why: Global install makes skills available in all Claude Code projects.
    What: Sets HOME to tmp_path; asserts skill dirs appear under tmp_path/.claude/skills/.
    Test: Assert each xflux-<persona>/ exists after --global install.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    result = runner.invoke(personas_app, ["install", "--global"])
    assert result.exit_code == 0, f"install --global failed:\n{result.output}"

    target_skills = tmp_path / ".claude" / "skills"
    for persona in _EXPECTED_PERSONAS:
        skill_dir = target_skills / f"xflux-{persona}"
        assert skill_dir.is_dir(), (
            f"Expected global skill dir {skill_dir} after --global install.\n"
            f"install output:\n{result.output}"
        )


def test_personas_install_dry_run_mentions_skill_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry-run output must mention at least one skill tree directory.

    Why: Users need to see skill install targets before running the real install.
    What: Invokes install --dry-run; asserts 'skill' or 'xflux-' appears in output.
    Test: Assert 'skill' or 'xflux-' in output.lower().
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(personas_app, ["install", "--local", "--dry-run"])
    assert result.exit_code == 0, f"install --dry-run failed:\n{result.output}"

    combined = result.output.lower()
    assert "skill" in combined or "xflux-" in combined, (
        f"Expected dry-run output to mention skills or xflux- dirs:\n{result.output}"
    )


def test_personas_install_force_replaces_skill_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--force must replace an existing skill tree with the current package version.

    Why: After a package update, --force refreshes installed skills.
    What: Creates a stub skill dir; runs install --force; asserts the stub
         was replaced with actual content.
    Test: Assert the installed dir contains real skill subdirs (> stub count).
    """
    monkeypatch.chdir(tmp_path)

    # Pre-create a stub with one fake sub-dir
    stub_dir = tmp_path / ".claude" / "skills" / "xflux-photographer"
    stub_dir.mkdir(parents=True)
    (stub_dir / "fake-skill").mkdir()

    result = runner.invoke(personas_app, ["install", "--local", "--force"])
    assert result.exit_code == 0, f"install --force failed:\n{result.output}"

    # After --force, the stub should be replaced with the real skill tree
    skill_dirs = [d for d in stub_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    real_skill_names = {d.name for d in skill_dirs}
    # The stub "fake-skill" should be gone; real skills should be present
    assert "fake-skill" not in real_skill_names, (
        "Stub 'fake-skill' was not removed by --force install"
    )
    assert len(skill_dirs) >= _MIN_SKILLS_PER_PERSONA, (
        f"After --force, expected at least {_MIN_SKILLS_PER_PERSONA} real skills, "
        f"got {len(skill_dirs)}: {[d.name for d in skill_dirs]}"
    )


def test_personas_install_no_force_skips_existing_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-running install WITHOUT --force must skip existing dirs and exit 0.

    Why: Idempotent install (no --force) must not overwrite user-modified skill
         trees; the skip path in personas/cli.py (~line 291) emits a yellow
         'skip' message and increments the skipped counter but does not fail.
    What: Installs once (creates real tree), then installs again without --force.
         Asserts: exit 0, the tree is unchanged, and the output mentions 'skip'.
    Test: Compare skill-dir mtime before and after second install; assert
         'skip' appears in second-run output.

    Verified behavior (src/xgen/personas/cli.py ~line 291):
        if dest_skill_dir.exists() and not force:
            rprint("  skip   ...")
            skipped += 1
            continue
    """
    monkeypatch.chdir(tmp_path)

    # First install — creates the real skill trees
    first = runner.invoke(personas_app, ["install", "--local"])
    assert first.exit_code == 0, f"First install failed:\n{first.output}"

    installed_photographer = tmp_path / ".claude" / "skills" / "xflux-photographer"
    if not installed_photographer.is_dir():
        pytest.skip("photographer skill dir not created — skills may not be bundled")

    # Record state before second install
    mtime_before = installed_photographer.stat().st_mtime
    contents_before = {p.name for p in installed_photographer.iterdir()}

    # Second install WITHOUT --force
    second = runner.invoke(personas_app, ["install", "--local"])
    assert second.exit_code == 0, f"Second install (no --force) failed:\n{second.output}"

    # Directory must be unchanged
    mtime_after = installed_photographer.stat().st_mtime
    contents_after = {p.name for p in installed_photographer.iterdir()}
    assert mtime_after == mtime_before, (
        "xflux-photographer/ mtime changed on second install without --force"
    )
    assert contents_after == contents_before, (
        f"xflux-photographer/ contents changed on second install without --force: "
        f"before={contents_before} after={contents_after}"
    )

    # Output must mention 'skip'
    assert "skip" in second.output.lower(), (
        f"Expected 'skip' in second install output but got:\n{second.output}"
    )
