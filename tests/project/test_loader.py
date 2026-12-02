"""Tests for xgen.project.loader — root discovery, load/save, and semantic validation.

Why: Loader is the I/O gateway; correctness here prevents cascading failures
     in all commands that depend on manifest data.
What: Tests root discovery (upward search), load/save round-trip, YAML error
     handling, semantic validation (references, file existence, wan frames, dims).
Test: See individual test docstrings.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from xgen.project.errors import ErrorCode, ProjectError
from xgen.project.loader import (
    MANIFEST_FILENAME,
    find_project_root,
    load_manifest,
    require_project_root,
    save_manifest,
    scaffold_project,
    validate_semantics,
)
from xgen.project.schema import (
    Character,
    ProjectConfig,
    ProjectDefaults,
    ProjectManifest,
    Scene,
    Shot,
    ShotOverrides,
    VideoDefaults,
)

# ---------------------------------------------------------------------------
# find_project_root
# ---------------------------------------------------------------------------


class TestFindProjectRoot:
    def test_finds_root_from_exact_dir(self, tmp_path: Path) -> None:
        """find_project_root returns tmp_path when manifest is there."""
        (tmp_path / MANIFEST_FILENAME).write_text("version: 1\nproject:\n  name: x\n")
        assert find_project_root(tmp_path) == tmp_path

    def test_finds_root_from_subdirectory(self, tmp_path: Path) -> None:
        """Root found by searching upward from a nested subdirectory."""
        (tmp_path / MANIFEST_FILENAME).write_text("version: 1\nproject:\n  name: x\n")
        subdir = tmp_path / "a" / "b" / "c"
        subdir.mkdir(parents=True)
        assert find_project_root(subdir) == tmp_path

    def test_returns_none_when_not_found(self, tmp_path: Path) -> None:
        """Returns None when no manifest exists in the tree."""
        subdir = tmp_path / "deep"
        subdir.mkdir()
        # Don't write a manifest.
        assert find_project_root(subdir) is None

    def test_stops_at_closest_manifest(self, tmp_path: Path) -> None:
        """Returns the closest manifest, not a higher-level one."""
        (tmp_path / MANIFEST_FILENAME).write_text("version: 1\nproject:\n  name: outer\n")
        inner = tmp_path / "inner"
        inner.mkdir()
        (inner / MANIFEST_FILENAME).write_text("version: 1\nproject:\n  name: inner\n")
        sub = inner / "sub"
        sub.mkdir()
        assert find_project_root(sub) == inner


# ---------------------------------------------------------------------------
# require_project_root
# ---------------------------------------------------------------------------


class TestRequireProjectRoot:
    def test_from_directory(self, project_dir: Path) -> None:
        """require_project_root(project_dir) returns (root, manifest_path)."""
        root, mp = require_project_root(project_dir)
        assert root == project_dir
        assert mp == project_dir / MANIFEST_FILENAME

    def test_from_manifest_file(self, project_dir: Path) -> None:
        """require_project_root(manifest_file) resolves root as parent."""
        manifest = project_dir / MANIFEST_FILENAME
        root, mp = require_project_root(manifest)
        assert root == project_dir
        assert mp == manifest

    def test_raises_no_project_when_missing(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_NO_PROJECT) when no manifest found from cwd."""
        # We can't change cwd in tests easily, so pass a non-existent path.
        with pytest.raises(ProjectError) as exc_info:
            require_project_root(tmp_path / "nonexistent")
        assert exc_info.value.code == ErrorCode.E_MANIFEST_NOT_FOUND

    def test_raises_when_dir_has_no_manifest(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_MANIFEST_NOT_FOUND) when dir exists but no YAML."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ProjectError) as exc_info:
            require_project_root(empty_dir)
        assert exc_info.value.code == ErrorCode.E_MANIFEST_NOT_FOUND


# ---------------------------------------------------------------------------
# load_manifest / save_manifest
# ---------------------------------------------------------------------------


class TestLoadManifest:
    def test_loads_valid_manifest(self, project_dir: Path) -> None:
        """load_manifest returns a ProjectManifest for a valid YAML file."""
        manifest = load_manifest(project_dir / MANIFEST_FILENAME)
        assert manifest.project.name == "test-film"
        assert len(manifest.characters) == 1

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_MANIFEST_NOT_FOUND) for non-existent file."""
        with pytest.raises(ProjectError) as exc_info:
            load_manifest(tmp_path / "ghost.yaml")
        assert exc_info.value.code == ErrorCode.E_MANIFEST_NOT_FOUND

    def test_raises_on_yaml_syntax_error(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_MANIFEST_INVALID) on bad YAML syntax."""
        bad = tmp_path / "bad.yaml"
        bad.write_text("version: 1\nproject:\n  name: [\nbad indent", encoding="utf-8")
        with pytest.raises(ProjectError) as exc_info:
            load_manifest(bad)
        assert exc_info.value.code == ErrorCode.E_MANIFEST_INVALID

    def test_raises_on_non_mapping_yaml(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_MANIFEST_INVALID) when YAML root is a list."""
        bad = tmp_path / "list.yaml"
        bad.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ProjectError) as exc_info:
            load_manifest(bad)
        assert exc_info.value.code == ErrorCode.E_MANIFEST_INVALID

    def test_raises_on_wrong_version(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_SCHEMA_VERSION) for version != 1."""
        bad = tmp_path / "v2.yaml"
        bad.write_text("version: 2\nproject:\n  name: x\n", encoding="utf-8")
        with pytest.raises(ProjectError) as exc_info:
            load_manifest(bad)
        assert exc_info.value.code == ErrorCode.E_SCHEMA_VERSION

    def test_raises_on_schema_validation_error(self, tmp_path: Path) -> None:
        """Raises ProjectError(E_MANIFEST_INVALID) on pydantic ValidationError."""
        bad = tmp_path / "bad_schema.yaml"
        # ref_strength must be <= 1.0
        bad.write_text(
            "version: 1\nproject:\n  name: x\ncharacters:\n  - id: c\n    ref_strength: 2.0\n",
            encoding="utf-8",
        )
        with pytest.raises(ProjectError) as exc_info:
            load_manifest(bad)
        assert exc_info.value.code == ErrorCode.E_MANIFEST_INVALID


class TestSaveManifest:
    def test_round_trip(self, minimal_manifest: ProjectManifest, tmp_path: Path) -> None:
        """save_manifest → load_manifest preserves all data."""
        path = tmp_path / "out.yaml"
        save_manifest(minimal_manifest, path)
        restored = load_manifest(path)
        assert restored.project.name == minimal_manifest.project.name
        assert restored.project.defaults.seed_base == minimal_manifest.project.defaults.seed_base
        assert len(restored.characters) == len(minimal_manifest.characters)
        assert restored.characters[0].id == minimal_manifest.characters[0].id
        assert len(restored.storyboard) == len(minimal_manifest.storyboard)
        assert restored.storyboard[0].id == minimal_manifest.storyboard[0].id

    def test_creates_parent_directory(
        self, minimal_manifest: ProjectManifest, tmp_path: Path
    ) -> None:
        """save_manifest creates missing parent directories."""
        path = tmp_path / "nested" / "dir" / "manifest.yaml"
        save_manifest(minimal_manifest, path)
        assert path.exists()

    def test_refs_serialised_as_strings(
        self, minimal_manifest: ProjectManifest, tmp_path: Path
    ) -> None:
        """Path objects in refs are written as strings in the YAML."""
        path = tmp_path / "manifest.yaml"
        save_manifest(minimal_manifest, path)
        text = path.read_text()
        assert "refs/ada.png" in text


# ---------------------------------------------------------------------------
# validate_semantics
# ---------------------------------------------------------------------------


class TestValidateSemantics:
    def test_valid_manifest_has_no_issues(
        self, project_dir: Path, minimal_manifest: ProjectManifest
    ) -> None:
        """A fully valid manifest returns an empty issues list."""
        issues = validate_semantics(minimal_manifest, project_dir)
        assert issues == []

    def test_duplicate_character_ids(self, tmp_path: Path) -> None:
        """Duplicate character ids produce E_DUPLICATE_ID."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[Character(id="ada"), Character(id="ada")],
            scenes=[Scene(id="town")],
            storyboard=[],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_DUPLICATE_ID in codes

    def test_duplicate_scene_ids(self, tmp_path: Path) -> None:
        """Duplicate scene ids produce E_DUPLICATE_ID."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[],
            scenes=[Scene(id="town"), Scene(id="town")],
            storyboard=[],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_DUPLICATE_ID in codes

    def test_duplicate_shot_ids(self, tmp_path: Path) -> None:
        """Duplicate shot ids produce E_DUPLICATE_ID."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[],
            scenes=[Scene(id="town")],
            storyboard=[
                Shot(id="s01", scene="town"),
                Shot(id="s01", scene="town"),
            ],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_DUPLICATE_ID in codes

    def test_unknown_scene_in_shot(self, tmp_path: Path) -> None:
        """Shot referencing a non-existent scene produces E_SCENE_UNKNOWN."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[],
            scenes=[],
            storyboard=[Shot(id="s01", scene="ghost_scene")],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_SCENE_UNKNOWN in codes

    def test_unknown_character_in_shot(self, tmp_path: Path) -> None:
        """Shot referencing a non-existent character produces E_CHARACTER_UNKNOWN."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[],
            scenes=[Scene(id="town")],
            storyboard=[Shot(id="s01", scene="town", characters=["ghost"])],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_CHARACTER_UNKNOWN in codes

    def test_unknown_continuity_from(self, tmp_path: Path) -> None:
        """Shot with invalid continuity_from produces E_SHOT_UNKNOWN."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[],
            scenes=[Scene(id="town")],
            storyboard=[Shot(id="s01", scene="town", continuity_from="ghost_shot")],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_SHOT_UNKNOWN in codes

    def test_missing_ref_file(self, tmp_path: Path) -> None:
        """Character with a non-existent ref file produces E_REF_MISSING."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[Character(id="ada", refs=[Path("refs/nonexistent.png")])],
            scenes=[Scene(id="town")],
            storyboard=[],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_REF_MISSING in codes

    def test_ref_file_exists_no_issue(
        self, project_dir: Path, minimal_manifest: ProjectManifest
    ) -> None:
        """When the ref file exists, no E_REF_MISSING is produced."""
        issues = validate_semantics(minimal_manifest, project_dir)
        ref_issues = [i for i in issues if i.code == ErrorCode.E_REF_MISSING]
        assert ref_issues == []

    def test_wan_frames_4n_plus_1(self, tmp_path: Path) -> None:
        """Wan backend shot with frames not 4n+1 produces E_FRAMES_INVALID."""
        manifest = ProjectManifest(
            project=ProjectConfig(
                name="test",
                defaults=ProjectDefaults(video=VideoDefaults(backend="wan", frames=81, fps=16)),
            ),
            characters=[],
            scenes=[Scene(id="town")],
            storyboard=[Shot(id="s01", scene="town", frames=10)],  # 10 is not 4n+1
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_FRAMES_INVALID in codes

    def test_wan_frames_valid_4n_plus_1(self, tmp_path: Path) -> None:
        """Wan backend with frames=81 (4*20+1) is valid."""
        manifest = ProjectManifest(
            project=ProjectConfig(
                name="test",
                defaults=ProjectDefaults(video=VideoDefaults(backend="wan", frames=81, fps=16)),
            ),
            characters=[],
            scenes=[Scene(id="town")],
            storyboard=[Shot(id="s01", scene="town", frames=81)],
        )
        issues = validate_semantics(manifest, tmp_path)
        frames_issues = [i for i in issues if i.code == ErrorCode.E_FRAMES_INVALID]
        assert frames_issues == []

    def test_odd_dimension_produces_error(self, tmp_path: Path) -> None:
        """Odd width in project defaults produces E_DIM_INVALID."""
        manifest = ProjectManifest(
            project=ProjectConfig(
                name="test",
                defaults=ProjectDefaults(width=513, height=512),
            ),
            characters=[],
            scenes=[],
            storyboard=[],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_DIM_INVALID in codes

    def test_even_dimensions_valid(self, tmp_path: Path) -> None:
        """Even width and height in defaults produce no E_DIM_INVALID."""
        manifest = ProjectManifest(
            project=ProjectConfig(
                name="test",
                defaults=ProjectDefaults(width=512, height=512),
            ),
            characters=[],
            scenes=[],
            storyboard=[],
        )
        issues = validate_semantics(manifest, tmp_path)
        dim_issues = [i for i in issues if i.code == ErrorCode.E_DIM_INVALID]
        assert dim_issues == []

    def test_odd_shot_override_dimension(self, tmp_path: Path) -> None:
        """Odd dimension in shot overrides produces E_DIM_INVALID."""
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[],
            scenes=[Scene(id="town")],
            storyboard=[
                Shot(
                    id="s01",
                    scene="town",
                    overrides=ShotOverrides(width=513),
                )
            ],
        )
        issues = validate_semantics(manifest, tmp_path)
        codes = [i.code for i in issues]
        assert ErrorCode.E_DIM_INVALID in codes

    def test_multiple_issues_collected(self, tmp_path: Path) -> None:
        """All issues are collected (not short-circuited on first error)."""
        # Missing ref + unknown scene + duplicate char id
        manifest = ProjectManifest(
            project=ProjectConfig(name="test"),
            characters=[
                Character(id="ada", refs=[Path("refs/missing.png")]),
                Character(id="ada"),  # duplicate
            ],
            scenes=[],
            storyboard=[Shot(id="s01", scene="ghost")],  # unknown scene
        )
        issues = validate_semantics(manifest, tmp_path)
        assert len(issues) >= 3

    def test_validate_to_dict(self, project_dir: Path, minimal_manifest: ProjectManifest) -> None:
        """ValidationIssue.to_dict() contains expected keys."""
        from xgen.project.errors import ValidationIssue

        issue = ValidationIssue(
            code=ErrorCode.E_REF_MISSING,
            message="ref not found",
            path="characters[0].refs[0]",
        )
        d = issue.to_dict()
        assert d["code"] == "E_REF_MISSING"
        assert "message" in d
        assert "path" in d


# ---------------------------------------------------------------------------
# scaffold_project
# ---------------------------------------------------------------------------


class TestScaffoldProject:
    def test_creates_project_structure(self, tmp_path: Path) -> None:
        """scaffold_project creates manifest, refs/, and .gitignore."""
        project_dir = tmp_path / "myfilm"
        scaffold_project(project_dir, "my-film")
        assert (project_dir / MANIFEST_FILENAME).exists()
        assert (project_dir / "refs").is_dir()
        assert (project_dir / ".gitignore").exists()

    def test_manifest_is_loadable(self, tmp_path: Path) -> None:
        """The scaffolded manifest can be loaded without errors."""
        project_dir = tmp_path / "film"
        scaffold_project(project_dir, "test-film")
        manifest = load_manifest(project_dir / MANIFEST_FILENAME)
        assert manifest.project.name == "test-film"

    def test_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        """Second scaffold without --force raises ProjectError."""
        project_dir = tmp_path / "film"
        scaffold_project(project_dir, "film")
        with pytest.raises(ProjectError) as exc_info:
            scaffold_project(project_dir, "film")
        assert exc_info.value.code == ErrorCode.E_MANIFEST_INVALID

    def test_force_overwrites_manifest(self, tmp_path: Path) -> None:
        """--force=True overwrites an existing manifest."""
        project_dir = tmp_path / "film"
        scaffold_project(project_dir, "film-v1")
        scaffold_project(project_dir, "film-v2", force=True)
        manifest = load_manifest(project_dir / MANIFEST_FILENAME)
        assert manifest.project.name == "film-v2"
