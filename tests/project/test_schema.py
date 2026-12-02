"""Tests for xgen.project.schema — pydantic models and validators.

Why: Schema validation is the first gate every manifest goes through; catching
     bad inputs early prevents confusing downstream errors.
What: Tests for each model's validation, the version check, ref_strength bounds,
     frames constraint, and round-trip serialisation.
Test: See individual test docstrings.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from xgen.project.schema import (
    Character,
    ProjectConfig,
    ProjectManifest,
    Scene,
    Shot,
    ShotOverrides,
    VideoDefaults,
)


class TestVideoDefaults:
    def test_defaults(self) -> None:
        """VideoDefaults has sensible defaults.

        Why: Ensures the default values are what the manifest reference documents.
        """
        vd = VideoDefaults()
        assert vd.backend == "mflux"
        assert vd.frames == 16
        assert vd.fps == 12

    def test_frames_must_be_positive(self) -> None:
        """frames=0 is rejected.

        Why: Generating zero frames is undefined behaviour in ffmpeg.
        """
        with pytest.raises(ValidationError):
            VideoDefaults(frames=0)

    def test_fps_must_be_positive(self) -> None:
        """fps=0 is rejected."""
        with pytest.raises(ValidationError):
            VideoDefaults(fps=0)


class TestCharacter:
    def test_minimal_character(self) -> None:
        """Character can be created with only an id."""
        c = Character(id="hero")
        assert c.id == "hero"
        assert c.refs == []
        assert c.ref_strength == 0.75

    def test_ref_strength_bounds(self) -> None:
        """ref_strength outside [0, 1] is rejected."""
        with pytest.raises(ValidationError):
            Character(id="x", ref_strength=-0.1)
        with pytest.raises(ValidationError):
            Character(id="x", ref_strength=1.01)

    def test_ref_strength_boundary_values(self) -> None:
        """ref_strength exactly 0.0 and 1.0 are accepted."""
        c0 = Character(id="x", ref_strength=0.0)
        c1 = Character(id="x", ref_strength=1.0)
        assert c0.ref_strength == 0.0
        assert c1.ref_strength == 1.0

    def test_seed_must_be_non_negative(self) -> None:
        """Negative seed is rejected."""
        with pytest.raises(ValidationError):
            Character(id="x", seed=-1)

    def test_seed_zero_accepted(self) -> None:
        """seed=0 is a valid seed value."""
        c = Character(id="x", seed=0)
        assert c.seed == 0

    def test_refs_coerced_from_strings(self) -> None:
        """String paths in refs are coerced to Path objects."""
        c = Character(id="x", refs=["refs/face.png"])
        assert c.refs == [Path("refs/face.png")]

    def test_empty_id_rejected(self) -> None:
        """Empty string id is rejected (min_length=1)."""
        with pytest.raises(ValidationError):
            Character(id="")


class TestScene:
    def test_minimal_scene(self) -> None:
        """Scene with only id is valid."""
        s = Scene(id="rooftop")
        assert s.setting == ""
        assert s.style_ref is None

    def test_empty_id_rejected(self) -> None:
        """Empty id rejected."""
        with pytest.raises(ValidationError):
            Scene(id="")


class TestShot:
    def test_minimal_shot(self) -> None:
        """Shot with only id and scene is valid."""
        s = Shot(id="s01", scene="town")
        assert s.characters == []
        assert s.overrides is None
        assert s.continuity_from is None

    def test_frames_must_be_positive(self) -> None:
        """frames=0 is rejected."""
        with pytest.raises(ValidationError):
            Shot(id="s01", scene="town", frames=0)

    def test_frames_negative_rejected(self) -> None:
        """frames=-1 is rejected."""
        with pytest.raises(ValidationError):
            Shot(id="s01", scene="town", frames=-1)

    def test_overrides_optional(self) -> None:
        """Shot with ShotOverrides is accepted."""
        s = Shot(
            id="s01",
            scene="town",
            overrides=ShotOverrides(width=512, height=512, seed=42),
        )
        assert s.overrides is not None
        assert s.overrides.width == 512

    def test_duration_must_be_positive(self) -> None:
        """duration_s=0 is rejected."""
        with pytest.raises(ValidationError):
            Shot(id="s01", scene="town", duration_s=0.0)


class TestShotOverrides:
    def test_all_none_by_default(self) -> None:
        """ShotOverrides() has all None fields."""
        o = ShotOverrides()
        assert o.model is None
        assert o.width is None
        assert o.seed is None
        assert o.video is None

    def test_width_must_be_positive(self) -> None:
        """width=0 rejected."""
        with pytest.raises(ValidationError):
            ShotOverrides(width=0)

    def test_seed_non_negative(self) -> None:
        """seed=-1 rejected in overrides."""
        with pytest.raises(ValidationError):
            ShotOverrides(seed=-1)


class TestProjectManifest:
    def test_version_1_accepted(self, minimal_manifest: ProjectManifest) -> None:
        """Version 1 is accepted."""
        assert minimal_manifest.version == 1

    def test_version_2_rejected(self) -> None:
        """Version 2 raises ValidationError (not supported)."""
        with pytest.raises(ValidationError, match="version"):
            ProjectManifest(
                version=2,
                project=ProjectConfig(name="test"),
            )

    def test_round_trip(self, minimal_manifest: ProjectManifest) -> None:
        """Manifest serialises and re-parses without data loss."""
        data = minimal_manifest.model_dump(mode="json")
        restored = ProjectManifest.model_validate(data)
        assert restored.project.name == minimal_manifest.project.name
        assert len(restored.characters) == len(minimal_manifest.characters)
        assert len(restored.storyboard) == len(minimal_manifest.storyboard)

    def test_empty_storyboard_valid(self) -> None:
        """A manifest with no shots is valid."""
        m = ProjectManifest(
            project=ProjectConfig(name="empty"),
            characters=[],
            scenes=[],
            storyboard=[],
        )
        assert m.storyboard == []

    def test_project_name_required(self) -> None:
        """Empty project name rejected."""
        with pytest.raises(ValidationError):
            ProjectManifest(
                project=ProjectConfig(name=""),
            )

    def test_project_defaults_are_nested(self) -> None:
        """Defaults include nested VideoDefaults."""
        m = ProjectManifest(project=ProjectConfig(name="x"))
        assert m.project.defaults.video.backend == "mflux"
