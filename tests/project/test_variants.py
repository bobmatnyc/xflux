"""Tests for Phase 1b character variant schema, CRUD, and parse_char_ref.

Why: Character variants are a new first-class concept; variant schema, parsing,
     CRUD operations, error codes, and inheritance must all be verified offline.
What: Tests CharacterVariant schema, parse_char_ref(), the variant sub-commands
     (add/list/show) via CliRunner, error codes (E_VARIANT_UNKNOWN, E_VARIANT_EXISTS,
     E_VARIANT_CYCLE), and the character adjust stub.
Test: Import CharacterVariant; build one; assert fields. Use runner to add/list/show
     variants; assert --json output. Test error paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.project.schema import (
    CharacterVariant,
    CharacterVariantKind,
    parse_char_ref,
)

# ---------------------------------------------------------------------------
# parse_char_ref unit tests
# ---------------------------------------------------------------------------


class TestParseCharRef:
    """parse_char_ref splits 'id@variant' or returns (id, None) for bare ids."""

    def test_bare_id_returns_none_variant(self) -> None:
        """Bare character id returns (id, None).

        Why: Shots without variant specifier use the base character.
        What: parse_char_ref("ada") == ("ada", None).
        Test: assert second element is None.
        """
        char_id, variant_id = parse_char_ref("ada")
        assert char_id == "ada"
        assert variant_id is None

    def test_at_variant_splits_correctly(self) -> None:
        """'ada@winter_coat' splits into ('ada', 'winter_coat').

        Why: The '@' is the delimiter; both parts must be clean strings.
        What: parse_char_ref("ada@winter_coat") == ("ada", "winter_coat").
        Test: assert char_id == "ada" and variant_id == "winter_coat".
        """
        char_id, variant_id = parse_char_ref("ada@winter_coat")
        assert char_id == "ada"
        assert variant_id == "winter_coat"

    def test_at_with_numeric_suffix(self) -> None:
        """Variant id may contain numbers.

        Why: IDs often include numbers (e.g. 'hero@v2').
        What: parse_char_ref("hero@v2") == ("hero", "v2").
        Test: assert variant_id == "v2".
        """
        char_id, variant_id = parse_char_ref("hero@v2")
        assert char_id == "hero"
        assert variant_id == "v2"

    def test_strips_whitespace(self) -> None:
        """Leading/trailing whitespace is stripped from both parts.

        Why: YAML scalar values may have incidental whitespace.
        What: parse_char_ref(" ada @ winter_coat ") == ("ada", "winter_coat").
        Test: assert no whitespace in either returned value.
        """
        char_id, variant_id = parse_char_ref(" ada @ winter_coat ")
        assert char_id == "ada"
        assert variant_id == "winter_coat"

    def test_first_at_only(self) -> None:
        """Only the first '@' is used as delimiter; rest stays in variant_id.

        Why: Variant ids could themselves contain unusual characters in future;
             splitting only on the first '@' keeps the interface stable.
        What: parse_char_ref("a@b@c") == ("a", "b@c").
        Test: assert variant_id == "b@c".
        """
        char_id, variant_id = parse_char_ref("a@b@c")
        assert char_id == "a"
        assert variant_id == "b@c"


# ---------------------------------------------------------------------------
# CharacterVariant schema
# ---------------------------------------------------------------------------


class TestCharacterVariantSchema:
    """CharacterVariant pydantic model validates correctly."""

    def test_minimal_variant(self) -> None:
        """CharacterVariant requires only id; all other fields optional.

        Why: Simple variants (just a description delta) need minimal boilerplate.
        What: CharacterVariant(id="winter_coat") succeeds; kind defaults to 'other'.
        Test: assert v.id == "winter_coat" and v.kind == CharacterVariantKind.other.
        """
        v = CharacterVariant(id="winter_coat")
        assert v.id == "winter_coat"
        assert v.kind == CharacterVariantKind.other

    def test_kind_enum_values(self) -> None:
        """All CharacterVariantKind values are accessible.

        Why: Each kind should be a valid StrEnum value.
        What: Check each enum member.
        Test: assert all members have expected string values.
        """
        assert CharacterVariantKind.wardrobe.value == "wardrobe"
        assert CharacterVariantKind.age.value == "age"
        assert CharacterVariantKind.mood.value == "mood"
        assert CharacterVariantKind.injury.value == "injury"
        assert CharacterVariantKind.lighting.value == "lighting"
        assert CharacterVariantKind.other.value == "other"

    def test_refs_stored_as_paths(self) -> None:
        """refs field stores Path objects.

        Why: Consistent path handling throughout the pipeline.
        What: CharacterVariant(id="x", refs=[Path("a.png")]) → refs[0] is Path.
        Test: assert isinstance(v.refs[0], Path).
        """
        v = CharacterVariant(id="x", refs=[Path("a.png")])
        assert isinstance(v.refs[0], Path)

    def test_derived_from_defaults_to_base(self) -> None:
        """derived_from defaults to 'base' (meaning: derived from base character).

        Why: Most variants derive from the base character, not another variant.
             'base' is the canonical sentinel for "no parent variant".
        What: CharacterVariant(id="x").derived_from == "base".
        Test: assert v.derived_from == "base".
        """
        v = CharacterVariant(id="x")
        assert v.derived_from == "base"

    def test_roundtrip_model_dump(self) -> None:
        """CharacterVariant round-trips through model_dump / model_validate.

        Why: Manifests are serialised to YAML and reloaded; schema must survive.
        What: Create variant; dump to dict; validate back; check equality.
        Test: assert reloaded.id == original.id.
        """
        original = CharacterVariant(
            id="winter_coat",
            kind=CharacterVariantKind.wardrobe,
            description_delta="wearing a heavy winter coat",
            refs=[Path("refs/ada_winter.png")],
        )
        data = original.model_dump(mode="json")
        reloaded = CharacterVariant.model_validate(data)
        assert reloaded.id == original.id
        assert reloaded.kind == original.kind
        assert reloaded.description_delta == original.description_delta


# ---------------------------------------------------------------------------
# CLI: variant add / list / show / error codes
# ---------------------------------------------------------------------------


def _init_project_with_char(runner: CliRunner, project_dir: Path) -> None:
    """Scaffold a project and add a character named 'ada'."""
    runner.invoke(
        app,
        ["project", "init", str(project_dir), "--name", "testfilm"],
    )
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
            str(project_dir),
        ],
    )


@pytest.fixture()
def runner() -> CliRunner:
    """Shared CliRunner instance."""
    return CliRunner()


@pytest.fixture()
def project_dir(tmp_path: Path, runner: CliRunner) -> Path:
    """Temporary project with 'ada' character."""
    d = tmp_path / "film"
    d.mkdir()
    _init_project_with_char(runner, d)
    return d


class TestVariantAdd:
    """variant add command — happy path and error paths."""

    def test_add_variant_json_output(self, runner: CliRunner, project_dir: Path) -> None:
        """variant add emits ok=true and variant record on success.

        Why: Agents parse --json output to confirm CRUD succeeded.
        What: Add winter_coat variant; assert ok, variant.id, variant.kind in JSON.
        Test: result.exit_code == 0; data["ok"] is True; data["variant"]["id"] == "winter_coat".
        """
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "add",
                "ada",
                "--id",
                "winter_coat",
                "--kind",
                "wardrobe",
                "--description-delta",
                "wearing a heavy winter coat",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["variant"]["id"] == "winter_coat"
        assert data["variant"]["kind"] == "wardrobe"

    def test_add_variant_persisted_to_manifest(self, runner: CliRunner, project_dir: Path) -> None:
        """Added variant appears in subsequent character show --json.

        Why: Persistence is the point of the CRUD command.
        What: Add variant; run character show; assert variants list non-empty.
        Test: show result["character"]["variants"] contains the variant.
        """
        runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "add",
                "ada",
                "--id",
                "summer_dress",
                "--kind",
                "wardrobe",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        show_result = runner.invoke(
            app,
            ["project", "character", "show", "ada", "--project", str(project_dir), "--json"],
        )
        data = json.loads(show_result.output)
        variant_ids = [v["id"] for v in data["character"]["variants"]]
        assert "summer_dress" in variant_ids

    def test_add_duplicate_variant_fails_without_force(
        self, runner: CliRunner, project_dir: Path
    ) -> None:
        """Adding a duplicate variant id without --force exits with E_VARIANT_EXISTS.

        Why: Prevents accidental overwrites of existing variants.
        What: Add same variant twice; second invocation exits non-zero with code.
        Test: exit_code != 0; data["code"] == "E_VARIANT_EXISTS".
        """
        args = [
            "project",
            "character",
            "variant",
            "add",
            "ada",
            "--id",
            "outfit_a",
            "--project",
            str(project_dir),
            "--json",
        ]
        runner.invoke(app, args)
        result = runner.invoke(app, args)
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_VARIANT_EXISTS"

    def test_add_duplicate_variant_succeeds_with_force(
        self, runner: CliRunner, project_dir: Path
    ) -> None:
        """Adding a duplicate variant with --force succeeds and updates record.

        Why: --force makes the command idempotent for re-run scenarios.
        What: Add variant; add again with --force and new description; assert updated.
        Test: second add exit_code == 0.
        """
        base_args = [
            "project",
            "character",
            "variant",
            "add",
            "ada",
            "--id",
            "outfit_b",
            "--project",
            str(project_dir),
            "--json",
        ]
        runner.invoke(app, base_args)
        result = runner.invoke(
            app,
            base_args + ["--force", "--description-delta", "updated description"],
        )
        assert result.exit_code == 0

    def test_add_variant_to_unknown_character_fails(
        self, runner: CliRunner, project_dir: Path
    ) -> None:
        """Adding a variant to a non-existent character exits with E_NOT_FOUND.

        Why: Character must exist before variants can be added.
        What: variant add ghost --id coat; assert E_NOT_FOUND.
        Test: exit_code != 0; data["code"] == "E_NOT_FOUND".
        """
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "add",
                "ghost",
                "--id",
                "coat",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_NOT_FOUND"

    def test_variant_self_cycle_fails(self, runner: CliRunner, project_dir: Path) -> None:
        """variant derived-from itself returns E_VARIANT_CYCLE.

        Why: A variant deriving from itself is a trivial cycle that would cause
             infinite recursion in the inheritance resolution.
        What: Add variant with --derived-from same id; assert E_VARIANT_CYCLE.
        Test: exit_code != 0; data["code"] == "E_VARIANT_CYCLE".
        """
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "add",
                "ada",
                "--id",
                "self_ref",
                "--derived-from",
                "self_ref",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_VARIANT_CYCLE"

    def test_derived_from_unknown_variant_fails(self, runner: CliRunner, project_dir: Path) -> None:
        """Deriving from a non-existent variant returns E_VARIANT_UNKNOWN.

        Why: The parent variant must exist for the inheritance chain to work.
        What: --derived-from nonexistent; assert E_VARIANT_UNKNOWN.
        Test: exit_code != 0; data["code"] == "E_VARIANT_UNKNOWN".
        """
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "add",
                "ada",
                "--id",
                "derived_v",
                "--derived-from",
                "nonexistent_parent",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_VARIANT_UNKNOWN"


class TestVariantList:
    """variant list command."""

    def test_list_empty_returns_count_zero(self, runner: CliRunner, project_dir: Path) -> None:
        """Listing variants on a character with no variants returns count 0.

        Why: A newly added character has no variants.
        What: variant list ada (no variants added); assert count == 0.
        Test: data["count"] == 0 and data["variants"] == [].
        """
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "list",
                "ada",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 0
        assert data["variants"] == []

    def test_list_shows_added_variants(self, runner: CliRunner, project_dir: Path) -> None:
        """All added variants appear in the list.

        Why: Agents need to enumerate available variants before writing shots.
        What: Add two variants; list; assert both IDs appear.
        Test: "outfit_a" and "outfit_b" in variant id list.
        """
        for vid in ["outfit_a", "outfit_b"]:
            runner.invoke(
                app,
                [
                    "project",
                    "character",
                    "variant",
                    "add",
                    "ada",
                    "--id",
                    vid,
                    "--project",
                    str(project_dir),
                    "--json",
                ],
            )
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "list",
                "ada",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        data = json.loads(result.output)
        ids = [v["id"] for v in data["variants"]]
        assert "outfit_a" in ids
        assert "outfit_b" in ids


class TestVariantShow:
    """variant show command."""

    def test_show_existing_variant(self, runner: CliRunner, project_dir: Path) -> None:
        """variant show returns the full variant record.

        Why: Agents inspect a variant's full settings before referencing in shots.
        What: Add variant; show it; assert id and kind in result.
        Test: data["variant"]["id"] == "trench_coat".
        """
        runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "add",
                "ada",
                "--id",
                "trench_coat",
                "--kind",
                "wardrobe",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "show",
                "ada",
                "trench_coat",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["variant"]["id"] == "trench_coat"
        assert data["variant"]["kind"] == "wardrobe"

    def test_show_unknown_variant_fails(self, runner: CliRunner, project_dir: Path) -> None:
        """Showing a non-existent variant returns E_VARIANT_UNKNOWN.

        Why: Agent must get a clear error when a variant id is wrong.
        What: show ada nonexistent --json; assert E_VARIANT_UNKNOWN.
        Test: exit_code != 0; data["code"] == "E_VARIANT_UNKNOWN".
        """
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "show",
                "ada",
                "nonexistent",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_VARIANT_UNKNOWN"


# ---------------------------------------------------------------------------
# character adjust stub
# ---------------------------------------------------------------------------


class TestCharacterAdjust:
    """character adjust requires --instruction; missing arg exits non-zero."""

    def test_adjust_missing_instruction_exits_nonzero(
        self, runner: CliRunner, project_dir: Path
    ) -> None:
        """character adjust exits non-zero when --instruction is missing.

        Why: --instruction is a required option; omitting it is a usage error.
        What: Invoke adjust ada without --instruction; assert non-zero exit.
        Test: exit_code != 0 (Typer usage error = 2).
        """
        result = runner.invoke(
            app,
            ["project", "character", "adjust", "ada", "--project", str(project_dir)],
        )
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# char@variant in storyboard add
# ---------------------------------------------------------------------------


class TestCharVariantInShots:
    """char@variant shorthand is accepted in storyboard add --character."""

    def test_char_at_variant_stored_in_manifest(self, runner: CliRunner, project_dir: Path) -> None:
        """--character ada@winter_coat stores the full ref string in the manifest.

        Why: The shot's characters list holds the @variant shorthand; resolve
             parses it later.  The CLI should not reject the syntax.
        What: Add scene and shot with --character ada@winter_coat; show shot;
             assert characters list contains "ada@winter_coat".
        Test: shot["characters"] contains "ada@winter_coat".
        """
        # Add prerequisite scene.
        runner.invoke(
            app,
            ["project", "scene", "add", "--id", "sc01", "--project", str(project_dir)],
        )
        result = runner.invoke(
            app,
            [
                "project",
                "storyboard",
                "add",
                "--id",
                "s01",
                "--scene",
                "sc01",
                "--character",
                "ada@winter_coat",
                "--project",
                str(project_dir),
                "--json",
            ],
        )
        assert result.exit_code == 0, result.output
        shot_data = json.loads(result.output)
        assert "ada@winter_coat" in shot_data["shot"]["characters"]
