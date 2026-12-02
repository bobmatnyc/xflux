"""Tests for xgen.project CLI sub-commands via CliRunner.

Why: CLI correctness underpins agent use — wrong exit codes or JSON shapes
     break agent loops.
What: Tests --help existence, init/validate/character/scene/storyboard CRUD,
     plan, status, and the E_NOT_IMPLEMENTED stubs. All offline, no MLX/mflux.
Test: See individual test docstrings.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from xgen.cli import app


@pytest.fixture()
def runner() -> CliRunner:
    """Provide a Typer CliRunner for CLI tests."""
    return CliRunner()


@pytest.fixture()
def init_dir(runner: CliRunner, tmp_path: Path) -> Path:
    """Scaffold a test project directory via the CLI and return its path."""
    result = runner.invoke(app, ["project", "init", str(tmp_path / "myfilm")])
    assert result.exit_code == 0, result.output
    return tmp_path / "myfilm"


# ---------------------------------------------------------------------------
# --help coverage
# ---------------------------------------------------------------------------


class TestHelpText:
    def test_project_help(self, runner: CliRunner) -> None:
        """xgen project --help exits 0 and documents key sub-commands."""
        result = runner.invoke(app, ["project", "--help"])
        assert result.exit_code == 0, result.output
        assert "init" in result.output
        assert "validate" in result.output
        assert "plan" in result.output
        assert "status" in result.output

    def test_project_init_help(self, runner: CliRunner) -> None:
        """xgen project init --help documents --name, --force, --json, --dry-run."""
        result = runner.invoke(app, ["project", "init", "--help"])
        assert result.exit_code == 0
        assert "--name" in result.output
        assert "--force" in result.output
        assert "--json" in result.output
        assert "--dry-run" in result.output

    def test_project_validate_help(self, runner: CliRunner) -> None:
        """xgen project validate --help documents --project and --json."""
        result = runner.invoke(app, ["project", "validate", "--help"])
        assert result.exit_code == 0
        assert "--json" in result.output
        assert "--project" in result.output

    def test_character_add_help(self, runner: CliRunner) -> None:
        """xgen project character add --help documents key flags."""
        result = runner.invoke(app, ["project", "character", "add", "--help"])
        assert result.exit_code == 0
        for flag in (
            "--id",
            "--name",
            "--description",
            "--ref",
            "--ref-strength",
            "--force",
            "--json",
        ):
            assert flag in result.output, f"Missing flag {flag}"

    def test_scene_add_help(self, runner: CliRunner) -> None:
        """xgen project scene add --help documents key flags."""
        result = runner.invoke(app, ["project", "scene", "add", "--help"])
        assert result.exit_code == 0
        for flag in ("--id", "--setting", "--lighting", "--style", "--force", "--json"):
            assert flag in result.output

    def test_storyboard_add_help(self, runner: CliRunner) -> None:
        """xgen project storyboard add --help documents key flags."""
        result = runner.invoke(app, ["project", "storyboard", "add", "--help"])
        assert result.exit_code == 0
        for flag in ("--id", "--scene", "--character", "--action", "--frames", "--json"):
            assert flag in result.output

    def test_plan_help(self, runner: CliRunner) -> None:
        """xgen project plan --help documents --shot, --all, --json."""
        result = runner.invoke(app, ["project", "plan", "--help"])
        assert result.exit_code == 0
        assert "--json" in result.output
        assert "--shot" in result.output

    def test_status_help(self, runner: CliRunner) -> None:
        """xgen project status --help documents --shot, --json."""
        result = runner.invoke(app, ["project", "status", "--help"])
        assert result.exit_code == 0
        assert "--json" in result.output
        assert "--shot" in result.output

    def test_render_help(self, runner: CliRunner) -> None:
        """xgen project render --help exits 0."""
        result = runner.invoke(app, ["project", "render", "--help"])
        assert result.exit_code == 0

    def test_assemble_help(self, runner: CliRunner) -> None:
        """xgen project assemble --help exits 0."""
        result = runner.invoke(app, ["project", "assemble", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# project init
# ---------------------------------------------------------------------------


class TestProjectInit:
    def test_init_creates_files(self, runner: CliRunner, tmp_path: Path) -> None:
        """xgen project init <path> creates manifest, refs/, .gitignore."""
        project = tmp_path / "myfilm"
        result = runner.invoke(app, ["project", "init", str(project)])
        assert result.exit_code == 0, result.output
        assert (project / "xgen-project.yaml").exists()
        assert (project / "refs").is_dir()
        assert (project / ".gitignore").exists()

    def test_init_json_output(self, runner: CliRunner, tmp_path: Path) -> None:
        """xgen project init --json returns {ok:true, paths:{...}}."""
        project = tmp_path / "film"
        result = runner.invoke(app, ["project", "init", str(project), "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["ok"] is True
        assert "manifest" in data["paths"]

    def test_init_with_name(self, runner: CliRunner, tmp_path: Path) -> None:
        """--name sets the project name in the manifest."""
        project = tmp_path / "film"
        result = runner.invoke(app, ["project", "init", str(project), "--name", "my-great-film"])
        assert result.exit_code == 0
        from xgen.project.loader import MANIFEST_FILENAME, load_manifest

        manifest = load_manifest(project / MANIFEST_FILENAME)
        assert manifest.project.name == "my-great-film"

    def test_init_refuses_overwrite_without_force(self, runner: CliRunner, init_dir: Path) -> None:
        """Second init without --force exits non-zero."""
        result = runner.invoke(app, ["project", "init", str(init_dir)])
        assert result.exit_code != 0

    def test_init_force_overwrites(self, runner: CliRunner, init_dir: Path) -> None:
        """--force allows overwriting an existing manifest."""
        result = runner.invoke(
            app, ["project", "init", str(init_dir), "--force", "--name", "new-name"]
        )
        assert result.exit_code == 0

    def test_init_dry_run(self, runner: CliRunner, tmp_path: Path) -> None:
        """--dry-run does not create any files."""
        project = tmp_path / "drydemo"
        result = runner.invoke(app, ["project", "init", str(project), "--dry-run"])
        assert result.exit_code == 0
        assert not project.exists()

    def test_init_dry_run_json(self, runner: CliRunner, tmp_path: Path) -> None:
        """--dry-run --json emits {dry_run:true, would_create:[...]}."""
        project = tmp_path / "drydemo"
        result = runner.invoke(app, ["project", "init", str(project), "--dry-run", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["dry_run"] is True
        assert "would_create" in data


# ---------------------------------------------------------------------------
# project validate
# ---------------------------------------------------------------------------


class TestProjectValidate:
    def test_validate_valid_manifest(self, runner: CliRunner, init_dir: Path) -> None:
        """Valid manifest exits 0."""
        result = runner.invoke(app, ["project", "validate", "--project", str(init_dir)])
        assert result.exit_code == 0, result.output

    def test_validate_json_valid(self, runner: CliRunner, init_dir: Path) -> None:
        """--json on valid manifest returns {valid:true, ok:true}."""
        result = runner.invoke(app, ["project", "validate", "--project", str(init_dir), "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["valid"] is True
        assert data["errors"] == []

    def test_validate_missing_project_exits_non_zero(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """validate with no manifest exits non-zero."""
        result = runner.invoke(app, ["project", "validate", "--project", str(tmp_path / "ghost")])
        assert result.exit_code != 0

    def test_validate_json_error_has_code(self, runner: CliRunner, tmp_path: Path) -> None:
        """--json error output includes 'code' field."""
        result = runner.invoke(
            app, ["project", "validate", "--project", str(tmp_path / "ghost"), "--json"]
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert "code" in data
        assert data["ok"] is False

    def test_validate_with_semantic_error(self, runner: CliRunner, tmp_path: Path) -> None:
        """Manifest with unknown scene reference exits non-zero with error code."""
        # Write a manifest with an invalid shot scene reference.
        import yaml

        bad_manifest = {
            "version": 1,
            "project": {"name": "bad"},
            "characters": [],
            "scenes": [],
            "storyboard": [{"id": "s01", "scene": "ghost_scene"}],
        }
        (tmp_path / "xgen-project.yaml").write_text(yaml.dump(bad_manifest), encoding="utf-8")
        result = runner.invoke(app, ["project", "validate", "--project", str(tmp_path), "--json"])
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["ok"] is False
        # Should have E_SCENE_UNKNOWN in one of the errors
        error_codes = [e["code"] for e in data.get("errors", [])]
        assert "E_SCENE_UNKNOWN" in error_codes


# ---------------------------------------------------------------------------
# character CRUD
# ---------------------------------------------------------------------------


class TestCharacterCRUD:
    def test_character_add(self, runner: CliRunner, init_dir: Path) -> None:
        """character add creates a character in the manifest."""
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "add",
                "--id",
                "hero",
                "--name",
                "Hero",
                "--description",
                "A tall hero",
                "--project",
                str(init_dir),
            ],
        )
        assert result.exit_code == 0, result.output

        from xgen.project.loader import MANIFEST_FILENAME, load_manifest

        manifest = load_manifest(init_dir / MANIFEST_FILENAME)
        char = next((c for c in manifest.characters if c.id == "hero"), None)
        assert char is not None
        assert char.name == "Hero"

    def test_character_add_json(self, runner: CliRunner, init_dir: Path) -> None:
        """character add --json returns {ok:true, character:{id,...}}."""
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "add",
                "--id",
                "ada",
                "--name",
                "Ada",
                "--project",
                str(init_dir),
                "--json",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["character"]["id"] == "ada"

    def test_character_add_duplicate_fails(self, runner: CliRunner, init_dir: Path) -> None:
        """Second add with same id (no --force) exits non-zero."""
        runner.invoke(
            app, ["project", "character", "add", "--id", "hero", "--project", str(init_dir)]
        )
        result = runner.invoke(
            app, ["project", "character", "add", "--id", "hero", "--project", str(init_dir)]
        )
        assert result.exit_code != 0

    def test_character_add_force_overwrites(self, runner: CliRunner, init_dir: Path) -> None:
        """--force allows re-adding the same id."""
        runner.invoke(
            app,
            [
                "project",
                "character",
                "add",
                "--id",
                "hero",
                "--name",
                "Old",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "add",
                "--id",
                "hero",
                "--name",
                "New",
                "--force",
                "--project",
                str(init_dir),
            ],
        )
        assert result.exit_code == 0
        from xgen.project.loader import MANIFEST_FILENAME, load_manifest

        manifest = load_manifest(init_dir / MANIFEST_FILENAME)
        char = next((c for c in manifest.characters if c.id == "hero"), None)
        assert char is not None
        assert char.name == "New"

    def test_character_list(self, runner: CliRunner, init_dir: Path) -> None:
        """character list exits 0."""
        runner.invoke(
            app, ["project", "character", "add", "--id", "ada", "--project", str(init_dir)]
        )
        result = runner.invoke(app, ["project", "character", "list", "--project", str(init_dir)])
        assert result.exit_code == 0

    def test_character_list_json(self, runner: CliRunner, init_dir: Path) -> None:
        """character list --json returns {ok:true, characters:[...]}."""
        runner.invoke(
            app, ["project", "character", "add", "--id", "ada", "--project", str(init_dir)]
        )
        result = runner.invoke(
            app, ["project", "character", "list", "--project", str(init_dir), "--json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert "characters" in data
        ids = [c["id"] for c in data["characters"]]
        assert "ada" in ids

    def test_character_show(self, runner: CliRunner, init_dir: Path) -> None:
        """character show <id> exits 0 for an existing character."""
        runner.invoke(
            app,
            [
                "project",
                "character",
                "add",
                "--id",
                "ada",
                "--name",
                "Ada",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(
            app, ["project", "character", "show", "ada", "--project", str(init_dir), "--json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["character"]["id"] == "ada"

    def test_character_show_unknown_exits_nonzero(self, runner: CliRunner, init_dir: Path) -> None:
        """character show <unknown_id> exits non-zero."""
        result = runner.invoke(
            app, ["project", "character", "show", "ghost", "--project", str(init_dir), "--json"]
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["ok"] is False
        assert data["code"] == "E_NOT_FOUND"


# ---------------------------------------------------------------------------
# scene CRUD
# ---------------------------------------------------------------------------


class TestSceneCRUD:
    def test_scene_add(self, runner: CliRunner, init_dir: Path) -> None:
        """scene add creates a scene in the manifest."""
        result = runner.invoke(
            app,
            [
                "project",
                "scene",
                "add",
                "--id",
                "rooftop",
                "--setting",
                "city rooftop at night",
                "--project",
                str(init_dir),
            ],
        )
        assert result.exit_code == 0, result.output
        from xgen.project.loader import MANIFEST_FILENAME, load_manifest

        manifest = load_manifest(init_dir / MANIFEST_FILENAME)
        scene = next((s for s in manifest.scenes if s.id == "rooftop"), None)
        assert scene is not None
        assert scene.setting == "city rooftop at night"

    def test_scene_add_json(self, runner: CliRunner, init_dir: Path) -> None:
        """scene add --json returns {ok:true, scene:{id,...}}."""
        result = runner.invoke(
            app,
            ["project", "scene", "add", "--id", "rooftop", "--project", str(init_dir), "--json"],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["scene"]["id"] == "rooftop"

    def test_scene_list_json(self, runner: CliRunner, init_dir: Path) -> None:
        """scene list --json returns {ok:true, scenes:[...]}."""
        runner.invoke(
            app, ["project", "scene", "add", "--id", "rooftop", "--project", str(init_dir)]
        )
        result = runner.invoke(
            app, ["project", "scene", "list", "--project", str(init_dir), "--json"]
        )
        data = json.loads(result.output)
        assert data["ok"] is True
        assert any(s["id"] == "rooftop" for s in data["scenes"])

    def test_scene_show_unknown(self, runner: CliRunner, init_dir: Path) -> None:
        """scene show with unknown id exits non-zero."""
        result = runner.invoke(
            app, ["project", "scene", "show", "ghost", "--project", str(init_dir), "--json"]
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_NOT_FOUND"


# ---------------------------------------------------------------------------
# storyboard CRUD
# ---------------------------------------------------------------------------


def _setup_project(runner: CliRunner, init_dir: Path) -> None:
    """Add a character and scene to an initialised project."""
    runner.invoke(
        app,
        ["project", "character", "add", "--id", "ada", "--name", "Ada", "--project", str(init_dir)],
    )
    runner.invoke(
        app,
        [
            "project",
            "scene",
            "add",
            "--id",
            "town",
            "--setting",
            "snowy square",
            "--project",
            str(init_dir),
        ],
    )


class TestStoryboardCRUD:
    def test_storyboard_add(self, runner: CliRunner, init_dir: Path) -> None:
        """storyboard add creates a shot in the manifest."""
        _setup_project(runner, init_dir)
        result = runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--character",
                "ada",
                "--action",
                "Ada walks forward",
                "--frames",
                "4",
                "--project",
                str(init_dir),
            ],
        )
        assert result.exit_code == 0, result.output
        from xgen.project.loader import MANIFEST_FILENAME, load_manifest

        manifest = load_manifest(init_dir / MANIFEST_FILENAME)
        shot = next((s for s in manifest.storyboard if s.id == "s01"), None)
        assert shot is not None
        assert "ada" in shot.characters

    def test_storyboard_add_json(self, runner: CliRunner, init_dir: Path) -> None:
        """storyboard add --json returns {ok:true, shot:{id,...}}."""
        _setup_project(runner, init_dir)
        result = runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
                "--json",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["shot"]["id"] == "s01"

    def test_storyboard_ordering_append(self, runner: CliRunner, init_dir: Path) -> None:
        """Shots appended without --after appear in insertion order."""
        _setup_project(runner, init_dir)
        for shot_id in ("s01", "s02", "s03"):
            runner.invoke(
                app,
                [
                    "project",
                    "storyboard",
                    "add",
                    "--id",
                    shot_id,
                    "--scene",
                    "town",
                    "--project",
                    str(init_dir),
                ],
            )
        result = runner.invoke(
            app, ["project", "storyboard", "list", "--project", str(init_dir), "--json"]
        )
        data = json.loads(result.output)
        ids = [s["id"] for s in data["shots"]]
        assert ids == ["s01", "s02", "s03"]

    def test_storyboard_after_insertion(self, runner: CliRunner, init_dir: Path) -> None:
        """--after inserts a shot after the named shot."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s03",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s02",
                "--scene",
                "town",
                "--after",
                "s01",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(
            app, ["project", "storyboard", "list", "--project", str(init_dir), "--json"]
        )
        data = json.loads(result.output)
        ids = [s["id"] for s in data["shots"]]
        assert ids == ["s01", "s02", "s03"]

    def test_storyboard_show(self, runner: CliRunner, init_dir: Path) -> None:
        """storyboard show <id> --json returns {ok:true, shot:{...}}."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(
            app, ["project", "storyboard", "show", "s01", "--project", str(init_dir), "--json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["shot"]["id"] == "s01"


# ---------------------------------------------------------------------------
# project plan
# ---------------------------------------------------------------------------


class TestProjectPlan:
    def test_plan_json_shape(self, runner: CliRunner, init_dir: Path) -> None:
        """plan --json returns {ok:true, shots:[...], summary:{...}}."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(app, ["project", "plan", "--project", str(init_dir), "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["ok"] is True
        assert "shots" in data
        assert "summary" in data

    def test_plan_shot_has_required_fields(self, runner: CliRunner, init_dir: Path) -> None:
        """Each shot in the plan has seed, model, input_hash, estimated_min."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(app, ["project", "plan", "--project", str(init_dir), "--json"])
        data = json.loads(result.output)
        shot = data["shots"][0]
        for field in ("id", "seed", "model", "input_hash", "estimated_min", "video_backend"):
            assert field in shot, f"Missing field {field!r}"

    def test_plan_writes_lockfile(self, runner: CliRunner, init_dir: Path) -> None:
        """plan writes xgen-project.lock.json to the project directory."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        runner.invoke(app, ["project", "plan", "--project", str(init_dir)])
        assert (init_dir / "xgen-project.lock.json").exists()

    def test_plan_specific_shot(self, runner: CliRunner, init_dir: Path) -> None:
        """plan --shot <id> plans only that shot."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s02",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(
            app, ["project", "plan", "--shot", "s01", "--project", str(init_dir), "--json"]
        )
        data = json.loads(result.output)
        assert len(data["shots"]) == 1
        assert data["shots"][0]["id"] == "s01"

    def test_plan_unknown_shot_fails(self, runner: CliRunner, init_dir: Path) -> None:
        """plan --shot <unknown> exits non-zero with E_SHOT_UNKNOWN."""
        result = runner.invoke(
            app, ["project", "plan", "--shot", "ghost", "--project", str(init_dir), "--json"]
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_SHOT_UNKNOWN"

    def test_plan_empty_storyboard(self, runner: CliRunner, init_dir: Path) -> None:
        """plan on a project with no shots returns empty shots list."""
        result = runner.invoke(app, ["project", "plan", "--project", str(init_dir), "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["shots"] == []


# ---------------------------------------------------------------------------
# project status
# ---------------------------------------------------------------------------


class TestProjectStatus:
    def test_status_all_planned_initially(self, runner: CliRunner, init_dir: Path) -> None:
        """Before any plan, all shots are 'planned'."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(app, ["project", "status", "--project", str(init_dir), "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert len(data["shots"]) == 1
        assert data["shots"][0]["status"] == "planned"

    def test_status_json_shape(self, runner: CliRunner, init_dir: Path) -> None:
        """status --json returns {ok:true, shots:[...]} with required fields."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(app, ["project", "status", "--project", str(init_dir), "--json"])
        data = json.loads(result.output)
        assert data["ok"] is True
        shot = data["shots"][0]
        for field in ("id", "status", "seed", "input_hash", "reason"):
            assert field in shot, f"Missing field {field!r}"

    def test_status_after_plan_shows_hash(self, runner: CliRunner, init_dir: Path) -> None:
        """After plan, status shows a non-empty planned_hash."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        runner.invoke(app, ["project", "plan", "--project", str(init_dir)])
        result = runner.invoke(app, ["project", "status", "--project", str(init_dir), "--json"])
        data = json.loads(result.output)
        planned_hash = data["shots"][0].get("planned_hash")
        assert planned_hash is not None and planned_hash != ""

    def test_status_shot_filter(self, runner: CliRunner, init_dir: Path) -> None:
        """status --shot <id> limits output to that shot."""
        _setup_project(runner, init_dir)
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s02",
                "--scene",
                "town",
                "--project",
                str(init_dir),
            ],
        )
        result = runner.invoke(
            app, ["project", "status", "--shot", "s01", "--project", str(init_dir), "--json"]
        )
        data = json.loads(result.output)
        assert len(data["shots"]) == 1
        assert data["shots"][0]["id"] == "s01"


# ---------------------------------------------------------------------------
# render and assemble commands (P3 — implemented)
# ---------------------------------------------------------------------------


class TestRenderAndAssembleCommands:
    """Verify render and assemble commands are wired up and behave correctly
    when invoked without a project directory.

    Why: These were formerly stubs (exit 10 / E_NOT_IMPLEMENTED). Now that P3
         is implemented they require a valid project root. Without one they
         must exit with E_NO_PROJECT (exit code 2), not silently succeed.
    What: Both commands run project-root discovery and fail gracefully with the
         standard error message when no xgen-project.yaml is found.
    Test: Invoke without --project in a tempdir; assert exit_code != 0 and
         the error output mentions the missing project file.
    """

    def test_render_requires_project(self, runner: CliRunner) -> None:
        """xgen project render exits non-zero when no project file is found."""
        result = runner.invoke(app, ["project", "render"])
        assert result.exit_code != 0

    def test_render_mentions_project_file(self, runner: CliRunner) -> None:
        """render error output mentions 'xgen-project.yaml' so users know what to fix."""
        result = runner.invoke(app, ["project", "render"])
        assert "xgen-project.yaml" in result.output or "xgen-project" in result.output

    def test_assemble_requires_project(self, runner: CliRunner) -> None:
        """xgen project assemble exits non-zero when no project file is found."""
        result = runner.invoke(app, ["project", "assemble"])
        assert result.exit_code != 0

    def test_assemble_mentions_project_file(self, runner: CliRunner) -> None:
        """assemble error output mentions 'xgen-project.yaml' so users know what to fix."""
        result = runner.invoke(app, ["project", "assemble"])
        assert "xgen-project.yaml" in result.output or "xgen-project" in result.output

    def test_render_help_shows_video_flag(self, runner: CliRunner) -> None:
        """render --help exposes --video flag (P3 feature)."""
        result = runner.invoke(app, ["project", "render", "--help"])
        assert result.exit_code == 0
        assert "--video" in result.output

    def test_assemble_help_shows_dry_run(self, runner: CliRunner) -> None:
        """assemble --help exposes --dry-run flag."""
        result = runner.invoke(app, ["project", "assemble", "--help"])
        assert result.exit_code == 0
        assert "--dry-run" in result.output


# ---------------------------------------------------------------------------
# tween command + --motion override + interpolate cost class (P3.5)
# ---------------------------------------------------------------------------


def _setup_shot_with_still(runner: CliRunner, init_dir: Path, *, motion: str | None = None) -> None:
    """Add a shot s01 and seed a stills-ready lockfile entry (file on disk)."""
    from xgen.project.lockfile import (
        LockFile,
        ShotArtifact,
        ShotLockEntry,
        save_lockfile,
    )

    _setup_project(runner, init_dir)
    args = [
        "project",
        "storyboard",
        "add",
        "--id",
        "s01",
        "--scene",
        "town",
        "--character",
        "ada",
        "--action",
        "walks",
        "--frames",
        "4",
        "--project",
        str(init_dir),
    ]
    if motion is not None:
        args += ["--motion-method", motion]
    runner.invoke(app, args)

    still_dir = init_dir / "output" / "stills"
    still_dir.mkdir(parents=True, exist_ok=True)
    still_file = still_dir / "s01.png"
    still_file.write_bytes(b"PNG")
    lf = LockFile(
        shots={
            "s01": ShotLockEntry(
                planned_hash="sha256:x",
                status="stills-ready",
                still=ShotArtifact(path=still_file.relative_to(init_dir), hash="sha256:x"),
            )
        }
    )
    save_lockfile(lf, init_dir)


class TestTweenAndMotionOverride:
    def test_tween_help(self, runner: CliRunner) -> None:
        """tween --help exits 0 and exposes --method."""
        result = runner.invoke(app, ["project", "tween", "--help"])
        assert result.exit_code == 0
        assert "--method" in result.output

    def test_tween_kenburns_dry_run(self, runner: CliRunner, init_dir: Path) -> None:
        """tween --all --method kenburns --dry-run → exit 0 with planned clip output."""
        _setup_shot_with_still(runner, init_dir)
        result = runner.invoke(
            app,
            [
                "project",
                "tween",
                "--all",
                "--method",
                "kenburns",
                "--dry-run",
                "--json",
                "--project",
                str(init_dir),
            ],
        )
        assert result.exit_code == 0, result.output
        import json as _json

        payload = _json.loads(result.output)
        assert payload["ok"] is True
        assert payload["shots"][0]["status"] == "planned"

    def test_tween_unknown_method_fails(self, runner: CliRunner, init_dir: Path) -> None:
        """tween --method <bogus> → non-zero exit (E_MANIFEST_INVALID)."""
        _setup_shot_with_still(runner, init_dir)
        result = runner.invoke(
            app,
            ["project", "tween", "--all", "--method", "bogus", "--project", str(init_dir)],
        )
        assert result.exit_code != 0

    def test_motion_override_interpolate_changes_method(
        self, runner: CliRunner, init_dir: Path
    ) -> None:
        """render --motion interpolate switches the dispatched tier to interpolate.

        Why: The shot has no keyframes.end, so once the override forces interpolate
             the clip render fails with E_STILL_MISSING ('interpolate requires
             keyframes.end') — proving the override was applied (wan/none would not
             produce that error).
        """
        _setup_shot_with_still(runner, init_dir)
        result = runner.invoke(
            app,
            [
                "project",
                "render",
                "--video",
                "--all",
                "--motion",
                "interpolate",
                "--dry-run",
                "--project",
                str(init_dir),
            ],
        )
        assert result.exit_code != 0
        assert "interpolate" in result.output or "keyframes" in result.output

    def test_plan_interpolate_cost_class_is_tween_cheap(
        self, runner: CliRunner, init_dir: Path
    ) -> None:
        """interpolate is a cheap tween, not wan-expensive (Step 8 fix)."""
        _setup_shot_with_still(runner, init_dir, motion="interpolate")
        result = runner.invoke(
            app, ["project", "plan", "--all", "--json", "--project", str(init_dir)]
        )
        assert result.exit_code == 0, result.output
        import json as _json

        payload = _json.loads(result.output)
        s01 = next(s for s in payload["shots"] if s["id"] == "s01")
        assert s01["motion_method"] == "interpolate"
        assert s01["motion_cost_class"] == "tween_cheap"


# ---------------------------------------------------------------------------
# Import isolation check
# ---------------------------------------------------------------------------


class TestNoMfluxImport:
    def test_project_import_does_not_pull_in_mflux(self) -> None:
        """Importing xgen.project.cli must not import mflux or MLX.

        Why: validate/plan/status must be instant and offline-safe.
        What: Checks that 'mflux' does not appear in sys.modules after import.
        Test: This test itself is the verification — if mflux were imported
             transitively, the test would fail (or CI would break on machines
             without mflux installed).
        """
        import sys

        # xgen.project.cli was already imported above; verify mflux not in modules.
        assert "mflux" not in sys.modules, (
            "xgen.project.cli imported mflux — offline commands would break!"
        )

    def test_mlx_not_imported_by_project(self) -> None:
        """Importing xgen.project.cli must not trigger an mlx.core import.

        Why: validate/plan/status must be instant and offline-safe; triggering
             Metal GPU initialisation on import would make these commands require
             a GPU and ~25 GB of model weights just to run --help.
        What: Spawns a fresh Python subprocess with a clean sys.modules, imports
             xgen.project.cli inside it, then asserts mlx.core was NOT loaded as
             a side effect. Subprocess isolation is required because other tests
             (or the session-scope preload fixture) may have already loaded mlx.core
             into the current process's sys.modules — checking sys.modules here
             would always see it and give a false failure.
        Test: subprocess exits 0 if xgen.project.cli can be imported without pulling
             in mlx.core; exits non-zero and reports the culprit if it does.
        """
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import xgen.project.cli; "
                    "assert 'mlx.core' not in sys.modules, "
                    "'xgen.project.cli imported mlx.core — offline commands would require GPU!'"
                ),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            "xgen.project.cli imported mlx.core — offline commands would require GPU!\n"
            f"stderr: {result.stderr}"
        )


# ---------------------------------------------------------------------------
# tween command — method validation (HIGH-3)
# ---------------------------------------------------------------------------


class TestCmdTweenMethodValidation:
    def test_tween_method_wan_is_rejected(self, runner: CliRunner, init_dir: Path) -> None:
        """tween --method wan → E_MANIFEST_INVALID error; Wan is not a cheap-tier method.

        Why: MotionMethod.wan is a valid enum value so MotionMethod('wan') succeeds,
             bypassing the ValueError guard. A second guard is needed to block it.
        What: Invoke tween with method='wan'; assert it exits with an error and
             does not dispatch any rendering.
        Test: exit_code != 0, JSON ok==False, and 'wan' is mentioned in the message.
        """
        result = runner.invoke(
            app,
            [
                "project",
                "tween",
                "--project",
                str(init_dir),
                "--all",
                "--method",
                "wan",
                "--json",
            ],
        )
        assert result.exit_code != 0
        payload = json.loads(result.output)
        assert payload["ok"] is False
        assert payload["code"] == "E_MANIFEST_INVALID"
        assert "wan" in payload["message"]

    def test_tween_unknown_method_is_rejected(self, runner: CliRunner, init_dir: Path) -> None:
        """tween --method bogus → E_MANIFEST_INVALID via the enum ValueError guard."""
        result = runner.invoke(
            app,
            [
                "project",
                "tween",
                "--project",
                str(init_dir),
                "--all",
                "--method",
                "bogus",
                "--json",
            ],
        )
        assert result.exit_code != 0
        payload = json.loads(result.output)
        assert payload["ok"] is False
        assert payload["code"] == "E_MANIFEST_INVALID"


# ---------------------------------------------------------------------------
# Top-level CLI includes 'project'
# ---------------------------------------------------------------------------


class TestTopLevelCLI:
    def test_xgen_help_includes_project(self, runner: CliRunner) -> None:
        """xgen --help lists 'project' as a sub-command."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "project" in result.output
