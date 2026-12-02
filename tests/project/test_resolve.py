"""Tests for xgen.project.resolve — inheritance chain and deterministic seed derivation.

Why: Resolution is the core of the pipeline's promise: every shot gets a fully
     specified, deterministic set of parameters derived from its manifest context.
What: Tests for seed derivation, model/dimension resolution at each priority
     level, prompt template expansion, and the resolve_all batch function.
Test: See individual test docstrings.
"""

from __future__ import annotations

from pathlib import Path

from xgen.project.resolve import (
    DEFAULT_PROMPT_TEMPLATE,
    TEMPLATE_VARIABLES,
    expand_prompt,
    resolve_all,
    resolve_shot,
)
from xgen.project.schema import (
    Character,
    CharacterVariant,
    ProjectConfig,
    ProjectDefaults,
    ProjectManifest,
    Scene,
    Shot,
    ShotOverrides,
    VideoDefaults,
    VideoOverrides,
)


def _make_manifest(
    seed_base: int = 1000,
    seed_step: int = 100,
    model: str = "zimage-turbo",
    width: int = 512,
    height: int = 512,
    backend: str = "mflux",
    frames: int = 16,
    fps: int = 12,
) -> ProjectManifest:
    """Build a manifest with one character, one scene, and no shots (caller adds shots)."""
    return ProjectManifest(
        project=ProjectConfig(
            name="test",
            defaults=ProjectDefaults(
                model=model,
                edit_model="qwen-edit",
                width=width,
                height=height,
                seed_base=seed_base,
                seed_step=seed_step,
                video=VideoDefaults(backend=backend, frames=frames, fps=fps),
            ),
        ),
        characters=[
            Character(
                id="ada",
                name="Ada",
                description="girl with red coat",
                refs=[Path("refs/ada.png")],
                ref_strength=0.8,
                style_tokens="cinematic",
            )
        ],
        scenes=[
            Scene(
                id="town",
                setting="snowy town square",
                lighting="warm dusk",
                composition="wide",
                style="muted tones",
            )
        ],
        storyboard=[],
    )


class TestSeedDerivation:
    def test_default_seed_derivation(self) -> None:
        """Seed = seed_base + shot_index * seed_step (no overrides)."""
        manifest = _make_manifest(seed_base=1000, seed_step=100)
        manifest = manifest.model_copy(update={"storyboard": [Shot(id="s01", scene="town")]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.seed == 1000

    def test_seed_step_applied_for_second_shot(self) -> None:
        """Second shot gets seed_base + 1 * seed_step."""
        manifest = _make_manifest(seed_base=1000, seed_step=100)
        manifest = manifest.model_copy(
            update={
                "storyboard": [
                    Shot(id="s01", scene="town"),
                    Shot(id="s02", scene="town"),
                ]
            }
        )
        r0 = resolve_shot(manifest.storyboard[0], 0, manifest)
        r1 = resolve_shot(manifest.storyboard[1], 1, manifest)
        assert r0.seed == 1000
        assert r1.seed == 1100

    def test_shot_seed_override_wins(self) -> None:
        """shot.overrides.seed overrides the derived seed."""
        manifest = _make_manifest(seed_base=1000, seed_step=100)
        shot = Shot(id="s01", scene="town", overrides=ShotOverrides(seed=7777))
        manifest = manifest.model_copy(update={"storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.seed == 7777

    def test_character_seed_override_wins_over_derived(self) -> None:
        """character.seed wins over derived seed when no shot override."""
        manifest = _make_manifest(seed_base=1000, seed_step=100)
        char_with_seed = Character(
            id="ada",
            name="Ada",
            description="desc",
            seed=4242,
            refs=[Path("refs/ada.png")],
        )
        manifest = manifest.model_copy(
            update={
                "characters": [char_with_seed],
                "storyboard": [Shot(id="s01", scene="town", characters=["ada"])],
            }
        )
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.seed == 4242

    def test_shot_seed_beats_character_seed(self) -> None:
        """shot.overrides.seed beats character.seed (highest priority)."""
        manifest = _make_manifest()
        char_with_seed = Character(id="ada", name="Ada", seed=4242)
        shot = Shot(id="s01", scene="town", characters=["ada"], overrides=ShotOverrides(seed=9999))
        manifest = manifest.model_copy(
            update={"characters": [char_with_seed], "storyboard": [shot]}
        )
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.seed == 9999


class TestModelResolution:
    def test_uses_project_default_model(self) -> None:
        """No overrides → model from project.defaults."""
        manifest = _make_manifest(model="zimage-turbo")
        manifest = manifest.model_copy(update={"storyboard": [Shot(id="s01", scene="town")]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.model == "zimage-turbo"

    def test_character_model_overrides_project(self) -> None:
        """character.model wins over project default."""
        manifest = _make_manifest(model="zimage-turbo")
        char = Character(id="ada", name="Ada", model="dev")
        shot = Shot(id="s01", scene="town", characters=["ada"])
        manifest = manifest.model_copy(update={"characters": [char], "storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.model == "dev"

    def test_shot_model_override_wins(self) -> None:
        """shot.overrides.model beats character and project default."""
        manifest = _make_manifest(model="zimage-turbo")
        char = Character(id="ada", name="Ada", model="dev")
        shot = Shot(
            id="s01",
            scene="town",
            characters=["ada"],
            overrides=ShotOverrides(model="ideogram"),
        )
        manifest = manifest.model_copy(update={"characters": [char], "storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.model == "ideogram"


class TestDimensionResolution:
    def test_even_dimensions_from_defaults(self) -> None:
        """Even dimensions from project defaults pass through unchanged."""
        manifest = _make_manifest(width=512, height=768)
        manifest = manifest.model_copy(update={"storyboard": [Shot(id="s01", scene="town")]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.width == 512
        assert r.height == 768

    def test_odd_dimension_rounded_down(self) -> None:
        """Odd dimension in override is rounded down to even."""
        manifest = _make_manifest(width=512, height=512)
        shot = Shot(id="s01", scene="town", overrides=ShotOverrides(width=513, height=511))
        manifest = manifest.model_copy(update={"storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.width == 512  # 513 → 512
        assert r.height == 510  # 511 → 510

    def test_shot_override_dimension_used(self) -> None:
        """shot.overrides.width wins over project default."""
        manifest = _make_manifest(width=512, height=512)
        shot = Shot(id="s01", scene="town", overrides=ShotOverrides(width=256, height=256))
        manifest = manifest.model_copy(update={"storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.width == 256
        assert r.height == 256


class TestVideoResolution:
    def test_project_default_backend(self) -> None:
        """No overrides → video_backend from project defaults."""
        manifest = _make_manifest(backend="mflux", frames=16, fps=12)
        manifest = manifest.model_copy(update={"storyboard": [Shot(id="s01", scene="town")]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.video_backend == "mflux"
        assert r.video_frames == 16
        assert r.video_fps == 12

    def test_shot_frames_field_overrides(self) -> None:
        """shot.frames takes priority over project default."""
        manifest = _make_manifest(frames=16)
        shot = Shot(id="s01", scene="town", frames=4)
        manifest = manifest.model_copy(update={"storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.video_frames == 4

    def test_shot_backend_override(self) -> None:
        """shot.overrides.video.backend wins over project default."""
        manifest = _make_manifest(backend="mflux")
        shot = Shot(
            id="s01",
            scene="town",
            overrides=ShotOverrides(video=VideoOverrides(backend="wan")),
        )
        manifest = manifest.model_copy(update={"storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.video_backend == "wan"

    def test_shot_fps_override(self) -> None:
        """shot.overrides.video.fps wins over project default."""
        manifest = _make_manifest(fps=12)
        shot = Shot(
            id="s01",
            scene="town",
            overrides=ShotOverrides(video=VideoOverrides(fps=24)),
        )
        manifest = manifest.model_copy(update={"storyboard": [shot]})
        r = resolve_shot(manifest.storyboard[0], 0, manifest)
        assert r.video_fps == 24


class TestPromptExpansion:
    def test_expand_prompt_basic(self) -> None:
        """expand_prompt substitutes all known variables."""
        result = expand_prompt(
            "{action}, {camera}",
            action="Ada walks",
            camera="wide shot",
        )
        assert result == "Ada walks, wide shot"

    def test_expand_prompt_default_template(self) -> None:
        """Default template expands with scene and character fields."""
        result = expand_prompt(
            DEFAULT_PROMPT_TEMPLATE,
            scene_setting="snowy square",
            scene_lighting="warm dusk",
            character_names="Ada",
            action="walks forward",
            camera="dolly-in",
            pose="mid-stride",
            scene_style="cinematic",
            style="soft rim light",
        )
        assert "snowy square" in result
        assert "Ada" in result
        assert "walks forward" in result

    def test_expand_prompt_partial_template(self) -> None:
        """Unused template vars are filled with empty strings (not left as {var})."""
        result = expand_prompt("{scene_setting}: {action}")
        # scene_setting and action default to "" → result is ": "
        assert result == ": "

    def test_expand_prompt_fallback_on_bad_template(self) -> None:
        """Invalid template syntax returns the raw template (no crash)."""
        result = expand_prompt("{unclosed", action="test")
        assert "{unclosed" in result  # raw template returned

    def test_character_names_in_prompt(self) -> None:
        """character_names appears in the default prompt when provided."""
        result = expand_prompt(
            DEFAULT_PROMPT_TEMPLATE,
            character_names="Ada, Rust",
            action="walk",
            camera="wide",
        )
        assert "Ada, Rust" in result

    def test_template_variables_constant(self) -> None:
        """TEMPLATE_VARIABLES lists all documented keys."""
        assert "action" in TEMPLATE_VARIABLES
        assert "scene_setting" in TEMPLATE_VARIABLES
        assert "character_names" in TEMPLATE_VARIABLES


class TestResolveAll:
    def test_all_shots_resolved_in_order(self) -> None:
        """resolve_all returns one ResolvedShot per storyboard entry, in order."""
        manifest = _make_manifest(seed_base=100, seed_step=10)
        manifest = manifest.model_copy(
            update={
                "storyboard": [
                    Shot(id="s01", scene="town"),
                    Shot(id="s02", scene="town"),
                    Shot(id="s03", scene="town"),
                ]
            }
        )
        resolved = resolve_all(manifest)
        assert len(resolved) == 3
        assert [r.shot_id for r in resolved] == ["s01", "s02", "s03"]

    def test_seeds_are_sequential(self) -> None:
        """Seeds follow seed_base + i * seed_step pattern for 3 shots."""
        manifest = _make_manifest(seed_base=1000, seed_step=100)
        manifest = manifest.model_copy(
            update={
                "storyboard": [
                    Shot(id="s01", scene="town"),
                    Shot(id="s02", scene="town"),
                    Shot(id="s03", scene="town"),
                ]
            }
        )
        resolved = resolve_all(manifest)
        assert resolved[0].seed == 1000
        assert resolved[1].seed == 1100
        assert resolved[2].seed == 1200

    def test_empty_storyboard_returns_empty(self) -> None:
        """resolve_all on empty storyboard returns []."""
        manifest = _make_manifest()
        assert resolve_all(manifest) == []

    def test_ref_paths_from_character(self) -> None:
        """Primary character's refs appear in resolved ref_paths."""
        manifest = _make_manifest()
        manifest = manifest.model_copy(
            update={"storyboard": [Shot(id="s01", scene="town", characters=["ada"])]}
        )
        r = resolve_all(manifest)[0]
        assert Path("refs/ada.png") in r.ref_paths

    def test_no_character_shot_empty_refs(self) -> None:
        """Shot with no characters resolves to empty ref_paths."""
        manifest = _make_manifest()
        manifest = manifest.model_copy(update={"storyboard": [Shot(id="s01", scene="town")]})
        r = resolve_all(manifest)[0]
        assert r.ref_paths == []

    def test_style_tokens_from_primary_character(self) -> None:
        """style_tokens comes from the primary character."""
        manifest = _make_manifest()
        manifest = manifest.model_copy(
            update={"storyboard": [Shot(id="s01", scene="town", characters=["ada"])]}
        )
        r = resolve_all(manifest)[0]
        assert r.style_tokens == "cinematic"


class TestCharacterVariantVersions:
    def test_variant_version_populated(self) -> None:
        """A shot using 'ada@v' records the variant's version in the resolved record."""
        manifest = _make_manifest()
        char = Character(
            id="ada",
            name="Ada",
            description="girl with red coat",
            refs=[Path("refs/ada.png")],
            variants=[CharacterVariant(id="winter_coat", version=3)],
        )
        manifest = manifest.model_copy(
            update={
                "characters": [char],
                "storyboard": [
                    Shot(id="s01", scene="town", characters=["ada@winter_coat"]),
                ],
            }
        )
        r = resolve_all(manifest)[0]
        assert r.character_variant_versions == {"ada": 3}

    def test_no_variant_empty_versions(self) -> None:
        """A shot referencing a bare character id records no variant versions."""
        manifest = _make_manifest()
        manifest = manifest.model_copy(
            update={"storyboard": [Shot(id="s01", scene="town", characters=["ada"])]}
        )
        r = resolve_all(manifest)[0]
        assert r.character_variant_versions == {}
