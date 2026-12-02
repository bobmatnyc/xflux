"""Tests for the xgen personas package and 'xgen personas' CLI sub-app.

Why: Verifies that persona agent .md files ship correctly as package data,
     have valid YAML frontmatter, and that the install/list commands behave
     correctly without touching the real .claude/ directory.
What: Offline tests — no MLX imports, no model downloads, no network access.
     Uses tmp_path and monkeypatch to avoid writing to the real filesystem.
     Mirrors the style of test_themes.py and test_presets.py.
Test scope:
  - Agent .md files exist in the package and have valid frontmatter (name, description)
  - 'personas list' returns all three agents
  - 'personas install' (local) writes xflux-*.md to tmp .claude/agents/
  - '--force' overwrites existing files
  - No-force skips existing files with a warning in output
  - '--global' writes to tmp HOME / .claude/agents/
  - '--dry-run' prints what would install without writing
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from xgen.personas.cli import (
    _AGENTS_DIR,
    _PERSONAS_PKG_DIR,
    _get_agent_files,
    _get_skill_dirs,
    _parse_frontmatter_name,
    personas_app,
)

runner = CliRunner()

# ---------------------------------------------------------------------------
# Package structure
# ---------------------------------------------------------------------------


def test_personas_pkg_dir_exists() -> None:
    """Package directory for personas must exist and be a directory.

    Why: Ensures the personas package is correctly installed / editable.
    What: Checks that _PERSONAS_PKG_DIR (Path(__file__).parent in cli.py) is
         a real directory.
    Test: Assert _PERSONAS_PKG_DIR.is_dir() is True.
    """
    assert _PERSONAS_PKG_DIR.is_dir(), f"Personas pkg dir missing: {_PERSONAS_PKG_DIR}"


def test_agents_dir_exists() -> None:
    """The agents/ sub-directory must exist inside the package.

    Why: All agent .md files live here; a missing dir means no content shipped.
    What: Asserts _AGENTS_DIR is a directory.
    Test: Assert _AGENTS_DIR.is_dir() is True.
    """
    assert _AGENTS_DIR.is_dir(), f"agents/ dir missing: {_AGENTS_DIR}"


def test_three_agent_files_exist() -> None:
    """All three persona agent .md files must be present in the package.

    Why: PR 2 deliverable — these files must ship with the wheel.
    What: Asserts that xflux-photographer.md, xflux-illustrator.md, and
         xflux-storyboarder.md all exist in _AGENTS_DIR.
    Test: Assert each Path.exists() is True.
    """
    expected = [
        "xflux-photographer.md",
        "xflux-illustrator.md",
        "xflux-storyboarder.md",
    ]
    for name in expected:
        path = _AGENTS_DIR / name
        assert path.exists(), f"Missing agent file: {path}"


# ---------------------------------------------------------------------------
# Frontmatter validation
# ---------------------------------------------------------------------------

_AGENT_FILES = [
    _AGENTS_DIR / "xflux-photographer.md",
    _AGENTS_DIR / "xflux-illustrator.md",
    _AGENTS_DIR / "xflux-storyboarder.md",
]


@pytest.mark.parametrize("agent_file", _AGENT_FILES, ids=lambda p: p.stem)
def test_agent_frontmatter_has_name(agent_file: Path) -> None:
    """Each agent .md file must have a 'name' field in YAML frontmatter.

    Why: Claude Code uses the 'name' field to identify and invoke the agent;
         without it the agent cannot be referenced by name.
    What: Parses frontmatter lines; asserts a 'name:' key exists with a non-empty value.
    Test: Read xflux-photographer.md; assert 'name:' appears in frontmatter with value
         'xflux-photographer'.
    """
    content = agent_file.read_text(encoding="utf-8")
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

    assert name_value is not None, f"{agent_file.name} has no 'name:' in YAML frontmatter"
    assert name_value, f"{agent_file.name} frontmatter 'name' is empty"
    assert name_value == agent_file.stem, (
        f"{agent_file.name}: frontmatter name={name_value!r} does not match file stem {agent_file.stem!r}"
    )


@pytest.mark.parametrize("agent_file", _AGENT_FILES, ids=lambda p: p.stem)
def test_agent_frontmatter_has_description(agent_file: Path) -> None:
    """Each agent .md file must have a 'description' field in YAML frontmatter.

    Why: Claude Code displays the description in agent selection UI; a missing
         description degrades discoverability.
    What: Scans frontmatter for a line starting with 'description:'; asserts
         the field exists with non-empty content.
    Test: Read xflux-illustrator.md; assert 'description:' appears in frontmatter.
    """
    content = agent_file.read_text(encoding="utf-8")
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
        if in_fm and (stripped.startswith("description:") or stripped.startswith("description >")):
            has_description = True
            break
        # Multi-line block scalar: the key is just 'description:' on its own line
        if in_fm and stripped.rstrip(":>|").strip() == "description":
            has_description = True
            break

    assert has_description, f"{agent_file.name} has no 'description' field in YAML frontmatter"


def test_parse_frontmatter_name_photographer() -> None:
    """_parse_frontmatter_name must return 'xflux-photographer' for that file.

    Why: The helper drives the 'list' command; if it misparses, list output is wrong.
    What: Calls _parse_frontmatter_name with the photographer agent file.
    Test: Assert return value == 'xflux-photographer'.
    """
    name = _parse_frontmatter_name(_AGENTS_DIR / "xflux-photographer.md")
    assert name == "xflux-photographer"


# ---------------------------------------------------------------------------
# _get_agent_files and _get_skill_dirs helpers
# ---------------------------------------------------------------------------


def test_get_agent_files_returns_three() -> None:
    """_get_agent_files() must return exactly three agent files.

    Why: Ensures discovery logic finds all three installed agents.
    What: Calls _get_agent_files() and checks the count and names.
    Test: Assert len == 3; assert all names start with 'xflux-'.
    """
    files = _get_agent_files()
    assert len(files) == 3, f"Expected 3 agent files, got {len(files)}: {files}"
    for f in files:
        assert f.name.startswith("xflux-"), f"Unexpected agent file name: {f.name}"
        assert f.suffix == ".md"


def test_get_skill_dirs_returns_list() -> None:
    """_get_skill_dirs() must return a list (empty or populated, never errors).

    Why: Skills dir may be empty in PR 2; the helper must not crash.
    What: Calls _get_skill_dirs(); asserts it is a list.
    Test: Assert isinstance(result, list) is True.
    """
    dirs = _get_skill_dirs()
    assert isinstance(dirs, list)


# ---------------------------------------------------------------------------
# CLI: 'personas list'
# ---------------------------------------------------------------------------


def test_personas_list_shows_all_three() -> None:
    """'personas list' must print all three persona agent names.

    Why: Users and agents rely on 'list' to discover what is available.
    What: Invokes 'personas list' via CliRunner; asserts each name appears
         in the output.
    Test: Assert exit_code == 0; assert 'xflux-photographer', 'xflux-illustrator',
         'xflux-storyboarder' all appear in the combined output.
    """
    result = runner.invoke(personas_app, ["list"])
    assert result.exit_code == 0, f"personas list failed: {result.output}"
    for name in ("xflux-photographer", "xflux-illustrator", "xflux-storyboarder"):
        assert name in result.output, f"'{name}' not in personas list output:\n{result.output}"


# ---------------------------------------------------------------------------
# CLI: 'personas install' — local (default)
# ---------------------------------------------------------------------------


def test_personas_install_local_writes_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'personas install' (local) writes the three xflux-*.md files to .claude/agents/.

    Why: The install command's core promise — agent files must land in the target dir.
    What: Monkeypatches Path.cwd() to tmp_path so '--local' resolves to
         tmp_path/.claude/. Invokes 'install'; asserts the three .md files exist.
    Test: Assert exit_code == 0; assert each xflux-*.md exists in the expected path.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(personas_app, ["install", "--local"])
    assert result.exit_code == 0, f"personas install failed:\n{result.output}"

    target_agents = tmp_path / ".claude" / "agents"
    for name in ("xflux-photographer.md", "xflux-illustrator.md", "xflux-storyboarder.md"):
        dest = target_agents / name
        assert dest.exists(), (
            f"Expected {dest} to exist after install.\ninstall output:\n{result.output}"
        )


def test_personas_install_local_content_matches_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed agent files must have identical content to the package source.

    Why: Ensures no corruption or truncation during copy.
    What: Installs locally, then compares the installed file byte-for-byte with
         the package source.
    Test: Assert installed content == source content for photographer.md.
    """
    monkeypatch.chdir(tmp_path)
    runner.invoke(personas_app, ["install", "--local"])

    src = _AGENTS_DIR / "xflux-photographer.md"
    dest = tmp_path / ".claude" / "agents" / "xflux-photographer.md"
    assert dest.read_bytes() == src.read_bytes()


# ---------------------------------------------------------------------------
# CLI: 'personas install' — --force and skip behaviour
# ---------------------------------------------------------------------------


def test_personas_install_no_force_skips_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --force, install skips files that already exist and warns.

    Why: Silent clobber would overwrite user customisations; explicit --force is required.
    What: Pre-creates one agent file with different content; runs install (no --force);
         asserts the file was NOT overwritten and the output mentions 'skip'.
    Test: Assert original content unchanged; assert 'skip' appears in output.
    """
    monkeypatch.chdir(tmp_path)
    target = tmp_path / ".claude" / "agents" / "xflux-photographer.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# existing content\n", encoding="utf-8")

    result = runner.invoke(personas_app, ["install", "--local"])
    assert result.exit_code == 0, f"install failed:\n{result.output}"
    assert "skip" in result.output.lower(), (
        f"Expected 'skip' in output when file exists without --force:\n{result.output}"
    )
    assert target.read_text(encoding="utf-8") == "# existing content\n", (
        "Existing file was overwritten without --force"
    )


def test_personas_install_force_overwrites_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With --force, install overwrites existing files.

    Why: Users updating to a newer version need --force to refresh installed agents.
    What: Pre-creates one agent file with placeholder content; runs install --force;
         asserts the file now contains the package source content.
    Test: Assert file content matches package source after --force install.
    """
    monkeypatch.chdir(tmp_path)
    target = tmp_path / ".claude" / "agents" / "xflux-photographer.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# old content\n", encoding="utf-8")

    result = runner.invoke(personas_app, ["install", "--local", "--force"])
    assert result.exit_code == 0, f"install --force failed:\n{result.output}"

    src = _AGENTS_DIR / "xflux-photographer.md"
    assert target.read_bytes() == src.read_bytes(), "File was not overwritten by --force"


# ---------------------------------------------------------------------------
# CLI: 'personas install' — --global
# ---------------------------------------------------------------------------


def test_personas_install_global_writes_to_home_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'personas install --global' writes agents to ~/.claude/agents/.

    Why: Global install is the common workflow (agents available in all projects).
    What: Monkeypatches Path.home() by monkeypatching os.path.expanduser and
         sets HOME env var to tmp_path so Path.home() resolves to tmp_path.
         Invokes 'install --global'; asserts agents appear in tmp_path/.claude/agents/.
    Test: Assert exit_code == 0; assert three .md files exist under tmp_path/.claude/agents/.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    result = runner.invoke(personas_app, ["install", "--global"])
    assert result.exit_code == 0, f"install --global failed:\n{result.output}"

    target_agents = tmp_path / ".claude" / "agents"
    for name in ("xflux-photographer.md", "xflux-illustrator.md", "xflux-storyboarder.md"):
        dest = target_agents / name
        assert dest.exists(), (
            f"Expected {dest} to exist after --global install.\ninstall output:\n{result.output}"
        )


# ---------------------------------------------------------------------------
# CLI: 'personas install' — --dry-run
# ---------------------------------------------------------------------------


def test_personas_install_dry_run_no_files_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'--dry-run' must print what would be installed but write no files.

    Why: Dry-run is critical for users to preview the install before committing.
    What: Runs install --dry-run --local; asserts exit 0, no files created,
         and output contains 'install' for at least one agent file.
    Test: Assert exit_code == 0; assert .claude/ does not exist in tmp_path;
         assert 'install' or 'dry run' appears in output.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(personas_app, ["install", "--local", "--dry-run"])
    assert result.exit_code == 0, f"install --dry-run failed:\n{result.output}"

    claude_dir = tmp_path / ".claude"
    assert not claude_dir.exists(), (
        f"--dry-run must not create .claude/; found: {list(claude_dir.iterdir()) if claude_dir.exists() else 'N/A'}"
    )
    # Output should mention dry run and at least hint at what would be installed
    combined = result.output.lower()
    assert "dry" in combined or "install" in combined, (
        f"Expected dry-run output to mention 'dry' or 'install':\n{result.output}"
    )


def test_personas_install_dry_run_mentions_agent_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry-run output must mention the agent file names that would be installed.

    Why: Users need to see exactly what files would be created.
    What: Invokes install --dry-run --local; asserts each xflux-*.md name
         appears in the output.
    Test: Assert 'xflux-photographer.md', 'xflux-illustrator.md',
         'xflux-storyboarder.md' all appear in dry-run output.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(personas_app, ["install", "--local", "--dry-run"])
    # Rich hard-wraps long paths at 80 columns with no indent, so a file name can
    # split across lines depending on tmp_path length; join lines before matching.
    unwrapped = "".join(result.output.splitlines())
    for name in ("xflux-photographer.md", "xflux-illustrator.md", "xflux-storyboarder.md"):
        assert name in unwrapped, f"'{name}' not mentioned in dry-run output:\n{result.output}"
