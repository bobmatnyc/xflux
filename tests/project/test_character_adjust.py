"""Tests for 'character adjust' and 'variant approve' commands (offline, no GPU).

Why: The adjust + approve workflow is the human-in-the-loop character-building
     step; every branch (source resolution, seed determinism, candidate write,
     approve copy, version bump, lineage, error paths) must be proven correct
     without loading any model or touching a GPU.
What: Exercises character_adjust via CLI, variant_approve via CLI, and the
     new path helpers in output.py.  MFluxImageGenerator is patched at the
     lazy-import seam so tests are fully offline.
Test: See individual test docstrings.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.models import GenerationRequest, ImageResult
from xgen.project.output import (
    character_candidate_path,
    character_candidates_dir,
    character_ref_versioned_path,
)
from xgen.project.schema import (
    Character,
    CharacterVariant,
    CharacterVariantKind,
    ProjectConfig,
    ProjectDefaults,
    ProjectManifest,
    Scene,
    Shot,
    VideoDefaults,
)

# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def runner() -> CliRunner:
    """CliRunner for invoking CLI commands in tests.

    Why: Shared fixture avoids repeating CliRunner() in every test.
    What: Returns a default CliRunner (Typer's test harness).
    Test: Used by all CLI test methods in this module.
    """
    return CliRunner()


def _make_project(
    tmp_path: Path,
    *,
    char_id: str = "ada",
    char_refs: list[Path] | None = None,
    variants: list[CharacterVariant] | None = None,
) -> Path:
    """Scaffold a minimal project with one character and one scene.

    Why: Reusable helper to avoid boilerplate manifest construction in tests.
    What: Writes xgen-project.yaml + refs/ stub to tmp_path; returns root.
    Test: Used by other tests; verified indirectly via the returned path.
    """
    from xgen.project.loader import save_manifest

    refs = char_refs if char_refs is not None else [Path("refs/ada.png")]
    char = Character(
        id=char_id,
        name=char_id.capitalize(),
        description="A test character",
        refs=refs,
        ref_strength=0.75,
        variants=variants or [],
    )
    manifest = ProjectManifest(
        version=1,
        project=ProjectConfig(
            name="test-film",
            defaults=ProjectDefaults(
                model="zimage-turbo",
                edit_model="qwen-edit",
                width=512,
                height=512,
                seed_base=1000,
                seed_step=100,
                video=VideoDefaults(backend="mflux", frames=4, fps=8),
            ),
        ),
        characters=[char],
        scenes=[Scene(id="town", setting="snowy square")],
        storyboard=[Shot(id="s01", scene="town", characters=[char_id])],
    )

    refs_dir = tmp_path / "refs"
    refs_dir.mkdir(exist_ok=True)
    # Create a stub ref so file-existence checks pass.
    for ref in refs:
        stub = tmp_path / ref
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_bytes(b"PNG")

    manifest_path = tmp_path / "xgen-project.yaml"
    save_manifest(manifest, manifest_path)
    return tmp_path


def _make_image_result(path: Path) -> ImageResult:
    """Build a synthetic ImageResult for a mocked generator.

    Why: Tests need a real ImageResult without running an actual model.
    What: Returns a fully-populated ImageResult with the given path.
    Test: Used by mock side_effects in adjust tests.
    """
    return ImageResult(
        path=path,
        prompt="test instruction",
        seed=0,
        model="qwen-edit",
        steps=4,
        guidance=4.0,
        width=512,
        height=512,
    )


def _make_fake_generate(captured: list[GenerationRequest]):
    """Return a side_effect that records requests and writes stub PNGs.

    Why: Allows tests to verify what the generator was called with.
    What: Appends the request to captured[], writes a stub PNG to output_dir,
         and returns a synthetic ImageResult.
    Test: After calling adjust, assert captured has the expected requests.
    """

    def fake_generate(req: GenerationRequest) -> ImageResult:
        captured.append(req)
        # Write the stub PNG where the adjust command will rename it.
        out_path = req.output_dir / f"generated_{req.seed}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"PNG")
        return _make_image_result(out_path)

    return fake_generate


# ---------------------------------------------------------------------------
# Path helper tests
# ---------------------------------------------------------------------------


class TestCharacterPathHelpers:
    """Unit tests for character_candidates_dir, candidate_path, ref_versioned_path."""

    def test_candidates_dir_default_binary(self, tmp_path: Path) -> None:
        """character_candidates_dir uses binary_dir / character / id / candidates.

        Why: Candidates live in the binary (gitignored) dir; verifying the path
             ensures adjust writes to the right location.
        What: Default (no OutputConfig) → project_root/output/character/ada/candidates.
        Test: assert result == tmp_path / "output/character/ada/candidates".
        """
        result = character_candidates_dir("ada", tmp_path)
        assert result == tmp_path / "output" / "character" / "ada" / "candidates"

    def test_candidate_path_encodes_index_and_seed(self, tmp_path: Path) -> None:
        """character_candidate_path encodes index and seed in the filename.

        Why: Deterministic filenames let approve look up candidates by index.
        What: cand{i}_{seed}.png under the candidates dir.
        Test: assert filename == "cand2_200.png".
        """
        result = character_candidate_path("ada", 2, 200, tmp_path)
        assert result.name == "cand2_200.png"
        assert result.parent == character_candidates_dir("ada", tmp_path)

    def test_ref_versioned_path_under_refs(self, tmp_path: Path) -> None:
        """character_ref_versioned_path places refs in project_root/refs/.

        Why: Approved refs are version-controlled alongside the manifest.
        What: refs/{char}__{variant}__v{N}.png.
        Test: assert result == tmp_path / "refs/ada__winter_coat__v1.png".
        """
        result = character_ref_versioned_path("ada", "winter_coat", 1, tmp_path)
        assert result == tmp_path / "refs" / "ada__winter_coat__v1.png"


# ---------------------------------------------------------------------------
# character adjust — unit tests
# ---------------------------------------------------------------------------


class TestCharacterAdjust:
    """Tests for 'xgen project character adjust' command (offline)."""

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_generates_count_candidates(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """Adjust generates exactly --count candidates.

        Why: count controls how many options the human has to review.
        What: With --count 3, the generator is called 3 times.
        Test: assert len(captured) == 3.
        """
        root = _make_project(tmp_path)
        captured: list[GenerationRequest] = []
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate(captured)
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "add a winter coat",
                "--count",
                "3",
                "--seed",
                "0",
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        assert len(captured) == 3

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_uses_qwen_edit_model(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """Adjust builds requests with model=='qwen-edit'.

        Why: qwen-edit is the only supported image-editing model.
        What: Every GenerationRequest must have model == 'qwen-edit'.
        Test: assert all(req.model == 'qwen-edit' for req in captured).
        """
        root = _make_project(tmp_path)
        captured: list[GenerationRequest] = []
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate(captured)
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "add a winter coat",
                "--count",
                "2",
                "--seed",
                "1000",
                "--project",
                str(root),
            ],
        )

        assert all(req.model == "qwen-edit" for req in captured)

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_deterministic_distinct_seeds(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """Candidates use seed + i*100, so they have distinct deterministic seeds.

        Why: Deterministic seeds enable exact reproduction; distinct seeds give
             meaningful variety across candidates.
        What: For --seed 500 --count 3: seeds should be [500, 600, 700].
        Test: assert [req.seed for req in captured] == [500, 600, 700].
        """
        root = _make_project(tmp_path)
        captured: list[GenerationRequest] = []
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate(captured)
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "winter coat",
                "--count",
                "3",
                "--seed",
                "500",
                "--project",
                str(root),
            ],
        )

        seeds = [req.seed for req in captured]
        assert seeds == [500, 600, 700]

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_uses_base_ref_as_image_path(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """Default --from base uses character.refs[0] as image_path.

        Why: The edit is applied on top of the base reference image.
        What: GenerationRequest.image_path must equal the absolute path of ada.png.
        Test: assert req.image_path.endswith("refs/ada.png") for all reqs.
        """
        root = _make_project(tmp_path)
        captured: list[GenerationRequest] = []
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate(captured)
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "add coat",
                "--count",
                "1",
                "--project",
                str(root),
            ],
        )

        assert len(captured) == 1
        assert captured[0].image_path is not None
        assert captured[0].image_path.endswith("refs/ada.png")

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_from_variant_uses_variant_ref(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """--from <variant_id> uses that variant's ref as source.

        Why: Adjusting from a named variant builds on an existing approved look.
        What: GenerationRequest.image_path must equal the variant's ref path.
        Test: assert req.image_path ends with variant ref filename.
        """
        # Create a variant ref file.
        variant_ref = Path("refs/ada__v1__winter.png")
        root = _make_project(
            tmp_path,
            variants=[
                CharacterVariant(
                    id="winter_coat",
                    refs=[variant_ref],
                )
            ],
        )
        (root / variant_ref).write_bytes(b"PNG")

        captured: list[GenerationRequest] = []
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate(captured)
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "make older",
                "--from",
                "winter_coat",
                "--count",
                "1",
                "--project",
                str(root),
            ],
        )

        assert len(captured) == 1
        assert captured[0].image_path is not None
        assert "ada__v1__winter.png" in captured[0].image_path

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_json_output_shape(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """--json output has {ok, char_id, instruction, candidates:[{index,seed,path}]}.

        Why: Agents consume --json output to find candidate paths for approve.
        What: The output must be valid JSON with the documented keys.
        Test: Parse output; assert keys and candidate structure.
        """
        root = _make_project(tmp_path)
        captured: list[GenerationRequest] = []
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate(captured)
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "add coat",
                "--count",
                "2",
                "--seed",
                "100",
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["char_id"] == "ada"
        assert data["instruction"] == "add coat"
        assert len(data["candidates"]) == 2
        for cand in data["candidates"]:
            assert "index" in cand
            assert "seed" in cand
            assert "path" in cand

    @patch("xgen.render_lock.render_lock")
    @patch("xgen.generators.image.MFluxImageGenerator")
    def test_adjust_writes_candidates_json_sidecar(
        self,
        mock_generator_cls: MagicMock,
        mock_render_lock: MagicMock,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        """Adjust writes a candidates.json sidecar for the approve step.

        Why: The approve --index N command reads this sidecar to find candidate paths.
        What: sidecar must exist with char_id, instruction, source, and candidates list.
        Test: Load sidecar; assert candidates is a list of length count.
        """
        root = _make_project(tmp_path)
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = _make_fake_generate([])
        mock_generator_cls.return_value = mock_gen
        mock_render_lock.return_value.__enter__ = lambda _: None
        mock_render_lock.return_value.__exit__ = MagicMock(return_value=False)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "add coat",
                "--count",
                "2",
                "--project",
                str(root),
            ],
        )

        sidecar = character_candidates_dir("ada", root) / "candidates.json"
        assert sidecar.exists()
        data = json.loads(sidecar.read_text())
        assert data["char_id"] == "ada"
        assert data["instruction"] == "add coat"
        assert data["source"] == "base"
        assert len(data["candidates"]) == 2

    def test_adjust_unknown_character_exits_nonzero(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Adjust with unknown char_id exits non-zero with E_CHARACTER_UNKNOWN.

        Why: Prevents cryptic errors deep in generation when the character isn't found.
        What: E_CHARACTER_UNKNOWN code in --json output; non-zero exit code.
        Test: exit_code != 0; data["code"] == "E_CHARACTER_UNKNOWN".
        """
        root = _make_project(tmp_path)
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "nobody",
                "--instruction",
                "add coat",
                "--project",
                str(root),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_CHARACTER_UNKNOWN"

    def test_adjust_unknown_variant_source_exits_nonzero(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Adjust --from unknown_variant exits with E_VARIANT_UNKNOWN.

        Why: Using a non-existent variant as source is always a user error.
        What: E_VARIANT_UNKNOWN code in --json output; non-zero exit code.
        Test: exit_code != 0; data["code"] == "E_VARIANT_UNKNOWN".
        """
        root = _make_project(tmp_path)
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "adjust",
                "ada",
                "--instruction",
                "add coat",
                "--from",
                "no_such_variant",
                "--project",
                str(root),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_VARIANT_UNKNOWN"

    def test_adjust_missing_instruction_exits_nonzero(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Adjust without --instruction exits non-zero (required option).

        Why: --instruction drives the qwen-edit prompt and must always be provided.
        What: Typer exits with a usage error when a required option is missing.
        Test: exit_code != 0.
        """
        root = _make_project(tmp_path)
        result = runner.invoke(
            app,
            ["project", "character", "adjust", "ada", "--project", str(root)],
        )
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# variant approve — unit tests
# ---------------------------------------------------------------------------


class TestVariantApprove:
    """Tests for 'xgen project character variant approve' command (offline)."""

    def _write_candidate(self, root: Path, char_id: str = "ada") -> Path:
        """Write a stub candidate PNG and candidates.json sidecar.

        Why: approve requires a real candidate file to copy.
        What: Creates cands_dir, writes cand0_0.png, writes candidates.json.
        Test: Returns the candidate path for further assertions.
        """
        cands_dir = character_candidates_dir(char_id, root)
        cands_dir.mkdir(parents=True, exist_ok=True)

        cand_path = character_candidate_path(char_id, 0, 0, root)
        cand_path.write_bytes(b"PNG")

        sidecar = {
            "char_id": char_id,
            "instruction": "add winter coat",
            "source": "base",
            "source_ref": str(root / "refs" / f"{char_id}.png"),
            "candidates": [
                {"index": 0, "seed": 0, "path": str(cand_path)},
                {"index": 1, "seed": 100, "path": str(cand_path)},
            ],
        }
        (cands_dir / "candidates.json").write_text(json.dumps(sidecar), encoding="utf-8")
        return cand_path

    def test_approve_creates_variant_with_version_1(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Approving a candidate creates a new variant with version=1.

        Why: First approve of a variant should start the version counter at 1.
        What: variant show --json; assert version == 1.
        Test: variant["version"] == 1.
        """
        from xgen.project.loader import load_manifest

        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["version"] == 1
        assert data["variant_id"] == "winter_coat"

        # Verify manifest persisted.
        manifest = load_manifest(root / "xgen-project.yaml")
        char = next(c for c in manifest.characters if c.id == "ada")
        v = next(v for v in char.variants if v.id == "winter_coat")
        assert v.version == 1
        assert len(v.refs) == 1

    def test_approve_second_call_bumps_version(self, tmp_path: Path, runner: CliRunner) -> None:
        """A second approve of the same variant id bumps version to 2.

        Why: Each re-approval of a variant increments the version to preserve
             the lineage history and avoid overwriting earlier approved refs.
        What: After two approvals, version == 2.
        Test: data["version"] == 2 on second call.
        """
        from xgen.project.loader import load_manifest

        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        # First approve → version 1.
        runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
            ],
        )

        # Second approve → version 2.
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["version"] == 2

        manifest = load_manifest(root / "xgen-project.yaml")
        char = next(c for c in manifest.characters if c.id == "ada")
        v = next(v for v in char.variants if v.id == "winter_coat")
        assert v.version == 2

    def test_approve_copies_candidate_to_versioned_ref(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Approve copies the candidate PNG to refs/{char}__{variant}__v1.png.

        Why: The versioned ref must be reachable for future renders and edits.
        What: refs/ada__winter_coat__v1.png must exist after approve.
        Test: assert Path(data["ref_path"]).exists().
        """
        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        ref_path = Path(data["ref_path"])
        assert ref_path.exists()
        assert ref_path.name == "ada__winter_coat__v1.png"

    def test_approve_with_index_reads_sidecar(self, tmp_path: Path, runner: CliRunner) -> None:
        """--index N reads candidates.json to find the candidate path and seed.

        Why: Agents can approve by index without knowing the exact file path.
        What: --index 0 resolves to the cand0_0.png file and seed=0.
        Test: approved ref exists; variant.seed == 0 in manifest.
        """
        from xgen.project.loader import load_manifest

        root = _make_project(tmp_path)
        self._write_candidate(root)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--index",
                "0",
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["version"] == 1

        manifest = load_manifest(root / "xgen-project.yaml")
        char = next(c for c in manifest.characters if c.id == "ada")
        v = next(v for v in char.variants if v.id == "winter_coat")
        assert v.seed == 0
        assert v.derived_from == "base"
        assert v.instruction == "add winter coat"

    def test_approve_lineage_fields_populated(self, tmp_path: Path, runner: CliRunner) -> None:
        """Approve records derived_from, instruction, seed, and approved_at.

        Why: Lineage fields make every variant reproducible and auditable.
        What: Variant in manifest has derived_from, instruction, seed, approved_at.
        Test: assert all four fields are non-None/non-empty.
        """
        from xgen.project.loader import load_manifest

        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--instruction",
                "custom note",
                "--project",
                str(root),
            ],
        )

        manifest = load_manifest(root / "xgen-project.yaml")
        char = next(c for c in manifest.characters if c.id == "ada")
        v = next(v for v in char.variants if v.id == "winter_coat")
        assert v.derived_from == "base"
        assert v.derived_via == "qwen-edit"
        assert v.instruction == "custom note"
        assert v.approved_at is not None
        assert "T" in (v.approved_at or "")  # ISO 8601 datetime

    def test_approve_json_output_shape(self, tmp_path: Path, runner: CliRunner) -> None:
        """--json output has {ok, char_id, variant_id, version, ref_path, variant}.

        Why: Agents consume --json output to confirm the approval and record the ref.
        What: The output must be valid JSON with the documented keys.
        Test: Parse output; assert all expected keys present.
        """
        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
                "--json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["char_id"] == "ada"
        assert data["variant_id"] == "winter_coat"
        assert "version" in data
        assert "ref_path" in data
        assert "variant" in data

    def test_approve_unknown_candidate_path_exits_nonzero(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Approve with a non-existent --candidate exits with E_CANDIDATE_NOT_FOUND.

        Why: Using a missing candidate file must fail with a clear error.
        What: E_CANDIDATE_NOT_FOUND code in --json; non-zero exit.
        Test: exit_code != 0; data["code"] == "E_CANDIDATE_NOT_FOUND".
        """
        root = _make_project(tmp_path)
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(root / "no_such_file.png"),
                "--project",
                str(root),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_CANDIDATE_NOT_FOUND"

    def test_approve_unknown_index_exits_nonzero(self, tmp_path: Path, runner: CliRunner) -> None:
        """Approve --index 99 (not in sidecar) exits with E_CANDIDATE_NOT_FOUND.

        Why: A missing index reference is always a user error.
        What: E_CANDIDATE_NOT_FOUND code in --json; non-zero exit.
        Test: exit_code != 0; data["code"] == "E_CANDIDATE_NOT_FOUND".
        """
        root = _make_project(tmp_path)
        self._write_candidate(root)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--index",
                "99",
                "--project",
                str(root),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_CANDIDATE_NOT_FOUND"

    def test_approve_unknown_character_exits_nonzero(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Approve with unknown char_id exits with E_CHARACTER_UNKNOWN.

        Why: Prevents silent no-ops when the character id is misspelled.
        What: E_CHARACTER_UNKNOWN code in --json; non-zero exit.
        Test: exit_code != 0; data["code"] == "E_CHARACTER_UNKNOWN".
        """
        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "nobody",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
                "--json",
            ],
        )
        assert result.exit_code != 0
        data = json.loads(result.output)
        assert data["code"] == "E_CHARACTER_UNKNOWN"

    def test_approve_no_candidate_no_index_exits_nonzero(
        self, tmp_path: Path, runner: CliRunner
    ) -> None:
        """Approve without --candidate or --index exits non-zero.

        Why: One of the two selectors is mandatory.
        What: E_NOT_FOUND code; exit_code != 0.
        Test: exit_code != 0.
        """
        root = _make_project(tmp_path)
        result = runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--project",
                str(root),
                "--json",
            ],
        )
        assert result.exit_code != 0

    def test_approve_manifest_round_trips(self, tmp_path: Path, runner: CliRunner) -> None:
        """Manifest round-trips: load → approve → save → load preserves all fields.

        Why: Manifest serialisation must not corrupt existing characters or scenes.
        What: Load after approve; assert all existing fields intact.
        Test: char.description unchanged; scene count unchanged.
        """
        from xgen.project.loader import load_manifest

        root = _make_project(tmp_path)
        cand = self._write_candidate(root)

        runner.invoke(
            app,
            [
                "project",
                "character",
                "variant",
                "approve",
                "ada",
                "--as",
                "winter_coat",
                "--candidate",
                str(cand),
                "--project",
                str(root),
            ],
        )

        manifest = load_manifest(root / "xgen-project.yaml")
        # Check existing fields are preserved.
        char = next(c for c in manifest.characters if c.id == "ada")
        assert char.description == "A test character"
        assert len(manifest.scenes) == 1
        assert len(manifest.storyboard) == 1


# ---------------------------------------------------------------------------
# Backward compatibility: manifest with pre-lineage variants still loads
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """Schema with variants lacking lineage fields still loads correctly."""

    def test_variant_without_lineage_loads(self) -> None:
        """A CharacterVariant without lineage fields loads with defaults.

        Why: Older manifests written before the lineage fields were added must
             still load without ValidationError.
        What: Instantiate CharacterVariant with only id; assert defaults apply.
        Test: v.derived_from == 'base', v.seed is None, v.approved_at is None.
        """
        v = CharacterVariant(id="old_variant")
        assert v.derived_from == "base"
        assert v.derived_via == "qwen-edit"
        assert v.seed is None
        assert v.instruction is None
        assert v.approved_at is None
        assert v.version == 1

    def test_manifest_with_minimal_variant_round_trips(self, tmp_path: Path) -> None:
        """A manifest with a minimal variant round-trips through YAML.

        Why: The approve workflow saves manifests that must be loadable by older
             and newer xgen versions.
        What: Manifest with variant(id, kind, description_delta only); save → load.
        Test: Loaded variant has correct id and derived_from == 'base'.
        """
        from xgen.project.loader import load_manifest, save_manifest

        manifest = ProjectManifest(
            version=1,
            project=ProjectConfig(name="test"),
            characters=[
                Character(
                    id="ada",
                    refs=[Path("refs/ada.png")],
                    variants=[
                        CharacterVariant(
                            id="winter_coat",
                            kind=CharacterVariantKind.wardrobe,
                            description_delta="wearing a parka",
                        )
                    ],
                )
            ],
            scenes=[Scene(id="town", setting="square")],
        )

        manifest_path = tmp_path / "xgen-project.yaml"
        save_manifest(manifest, manifest_path)
        loaded = load_manifest(manifest_path)

        char = next(c for c in loaded.characters if c.id == "ada")
        v = next(v for v in char.variants if v.id == "winter_coat")
        assert v.id == "winter_coat"
        assert v.kind == CharacterVariantKind.wardrobe
        assert v.derived_from == "base"
        assert v.seed is None
