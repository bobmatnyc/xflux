"""Validate the example xgen-project.yaml manifests used in docs/llm-reference.md.

Why: The LLM reference doc instructs LLMs to emit project manifests matching
     these examples. If the examples silently drift from the real schema (e.g.
     a field renamed, an enum value changed) the doc becomes misleading. This
     test makes that drift a CI failure.
What: Loads each example fixture from tests/fixtures/ through the real Pydantic
     schema (ProjectManifest.model_validate) and asserts it parses without error.
     Offline, no MLX, no model downloads — pure schema validation.
Test: Run `pytest tests/test_llm_reference_examples.py -v`; all tests should pass
     in under 1 second. No GPU or network required.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from xgen.project.schema import ProjectManifest

# ---------------------------------------------------------------------------
# Fixture paths
# ---------------------------------------------------------------------------

_FIXTURES_DIR = Path(__file__).parent / "fixtures"

_MINIMAL = _FIXTURES_DIR / "manifest-minimal.yaml"
_CINEMATIC = _FIXTURES_DIR / "manifest-cinematic.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_and_validate(path: Path) -> ProjectManifest:
    """Parse a YAML fixture and validate it against the ProjectManifest schema.

    Why: Single helper keeps the two test functions identical in structure so
         a future fixture only needs one new parametrize entry.
    What: Reads the file, parses YAML, calls model_validate (raises ValidationError
         on schema mismatch). Returns the validated ProjectManifest.
    Test: Called by each test below; assert result is ProjectManifest instance.
    """
    raw = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    return ProjectManifest.model_validate(data)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestManifestMinimal:
    """Validate tests/fixtures/manifest-minimal.yaml (referenced in docs/llm-reference.md)."""

    def test_fixture_file_exists(self) -> None:
        """Why: Catch accidental fixture deletion early with a clear message.
        What: Assert the file exists on disk.
        Test: Pass normally; fails if file is deleted.
        """
        assert _MINIMAL.exists(), f"Fixture missing: {_MINIMAL}"

    def test_parses_without_error(self) -> None:
        """Why: Ensures the minimal example in the LLM reference doc is schema-valid.
        What: Loads YAML and validates through ProjectManifest; asserts no ValidationError.
        Test: Should pass; would fail if e.g. 'version' was renamed or a required field added.
        """
        manifest = _load_and_validate(_MINIMAL)
        assert manifest.version == 1
        assert manifest.project.name == "hello-xgen"

    def test_has_expected_structure(self) -> None:
        """Why: Guards against a fixture that parses but is missing key sections.
        What: Asserts scenes and storyboard lists are non-empty.
        Test: Pass normally; fails if fixture is accidentally emptied.
        """
        manifest = _load_and_validate(_MINIMAL)
        assert len(manifest.scenes) >= 1, "Minimal manifest must have at least one scene"
        assert len(manifest.storyboard) >= 1, "Minimal manifest must have at least one shot"

    def test_project_defaults_model_is_valid(self) -> None:
        """Why: The doc teaches LLMs to use specific model names; verify the fixture uses one.
        What: Asserts the defaults.model is a non-empty string.
        Test: Pass normally; fails if model field is removed from ProjectDefaults.
        """
        manifest = _load_and_validate(_MINIMAL)
        assert manifest.project.defaults.model != ""


class TestManifestCinematic:
    """Validate tests/fixtures/manifest-cinematic.yaml (referenced in docs/llm-reference.md)."""

    def test_fixture_file_exists(self) -> None:
        """Why: Catch accidental fixture deletion early.
        What: Assert the file exists on disk.
        Test: Pass normally; fails if file is deleted.
        """
        assert _CINEMATIC.exists(), f"Fixture missing: {_CINEMATIC}"

    def test_parses_without_error(self) -> None:
        """Why: Ensures the cinematic example in the LLM reference doc is schema-valid.
        What: Loads YAML and validates through ProjectManifest.
        Test: Should pass; would fail if a camera enum value or model field is changed.
        """
        manifest = _load_and_validate(_CINEMATIC)
        assert manifest.version == 1
        assert manifest.project.name == "snow-fox"

    def test_has_characters_with_variants(self) -> None:
        """Why: The cinematic example documents the char@variant shorthand; verify the variant exists.
        What: Asserts the 'fox' character has at least one variant.
        Test: Pass normally; fails if variants list is emptied in the fixture.
        """
        manifest = _load_and_validate(_CINEMATIC)
        fox = next((c for c in manifest.characters if c.id == "fox"), None)
        assert fox is not None, "Character 'fox' must be present"
        assert len(fox.variants) >= 1, "fox must have at least one variant (sleeping)"
        assert fox.variants[0].id == "sleeping"

    def test_has_camera_specs(self) -> None:
        """Why: The cinematic example demonstrates structured CameraSpec; verify it parsed.
        What: Asserts at least one shot has a structured camera (CameraSpec, not plain string).
        Test: Pass normally; fails if CameraSpec type is changed to plain string everywhere.
        """
        from xgen.project.schema import CameraSpec

        manifest = _load_and_validate(_CINEMATIC)
        structured = [s for s in manifest.storyboard if isinstance(s.camera, CameraSpec)]
        assert len(structured) >= 1, "At least one shot must have a structured CameraSpec"

    def test_char_at_variant_shorthand_preserved(self) -> None:
        """Why: 'fox@sleeping' shorthand in shot.characters is documented; verify it survives parsing.
        What: Asserts shot s02 has 'fox@sleeping' in its characters list.
        Test: Pass normally; fails if the shorthand is stripped or broken during load.
        """
        manifest = _load_and_validate(_CINEMATIC)
        s02 = next((s for s in manifest.storyboard if s.id == "s02"), None)
        assert s02 is not None, "Shot s02 must be present"
        assert "fox@sleeping" in s02.characters

    def test_keyframes_parsed(self) -> None:
        """Why: Shot s02 documents Keyframes; verify they survived the round-trip.
        What: Asserts s02.keyframes is not None and start.pose is set.
        Test: Pass normally; fails if Keyframes model is broken.
        """
        manifest = _load_and_validate(_CINEMATIC)
        s02 = next((s for s in manifest.storyboard if s.id == "s02"), None)
        assert s02 is not None
        assert s02.keyframes is not None
        assert s02.keyframes.start is not None
        assert s02.keyframes.start.pose is not None

    def test_motion_methods_parsed(self) -> None:
        """Why: The doc teaches the four MotionMethod values; verify all three used in the fixture parsed.
        What: Checks that s01 uses kenburns, s02 uses none, s03 uses wan.
        Test: Pass normally; fails if MotionMethod enum values change.
        """
        from xgen.project.schema import MotionMethod

        manifest = _load_and_validate(_CINEMATIC)
        shot_map = {s.id: s for s in manifest.storyboard}

        s01 = shot_map["s01"]
        assert s01.motion is not None
        assert s01.motion.method == MotionMethod.kenburns

        s02 = shot_map["s02"]
        assert s02.motion is not None
        assert s02.motion.method == MotionMethod.none

        s03 = shot_map["s03"]
        assert s03.motion is not None
        assert s03.motion.method == MotionMethod.wan

    def test_multiple_scenes(self) -> None:
        """Why: The cinematic fixture documents multi-scene manifests; verify count.
        What: Asserts at least two scenes are present.
        Test: Pass normally; fails if fixture is simplified to one scene.
        """
        manifest = _load_and_validate(_CINEMATIC)
        assert len(manifest.scenes) >= 2

    def test_seed_base_and_step_are_ints(self) -> None:
        """Why: seed_base/seed_step defaults are documented; verify they parsed as ints.
        What: Asserts both fields are positive integers.
        Test: Pass normally; fails if type changed to float.
        """
        manifest = _load_and_validate(_CINEMATIC)
        assert isinstance(manifest.project.defaults.seed_base, int)
        assert isinstance(manifest.project.defaults.seed_step, int)
