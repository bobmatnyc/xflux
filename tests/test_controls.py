"""Tests for xgen.controls — shared controls module and controls→prompt assembler.

Why: The controls module is the foundation for structured generation controls
     (issue #37, stage 1). These tests verify enum completeness, phrase-dict
     coverage, assembler determinism and ordering, merge_prompt edge cases,
     GenerationControls validation, and identity of the shared camera enums.
What: Parametrized coverage tests for every enum+phrase dict; assembler ordering
     tests; merge_prompt edge cases; focal_length_mm range validation; is_empty();
     and an identity assertion proving the camera enums have exactly ONE definition.
Test: Run with `pytest tests/test_controls.py -v`. Must pass fully offline with
     no mflux, no models, no network access.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from xgen.controls import (
    APERTURE_PHRASES,
    CAMERA_ANGLE_PHRASES,
    CAMERA_COMPOSITION_PHRASES,
    CAMERA_LENS_PHRASES,
    CAMERA_SIZE_PHRASES,
    COLOR_GRADE_PHRASES,
    EXPOSURE_STYLE_PHRASES,
    FILM_STOCK_PHRASES,
    LIGHTING_STYLE_PHRASES,
    MEDIUM_PHRASES,
    NATURAL_LIGHT_PHRASES,
    RENDERING_STYLE_PHRASES,
    Aperture,
    CameraAngle,
    CameraComposition,
    CameraLens,
    CameraSize,
    ColorGrade,
    ExposureStyle,
    FilmStock,
    GenerationControls,
    LightingStyle,
    Medium,
    NaturalLight,
    RenderingStyle,
    assemble_controls_fragment,
    merge_prompt,
)

# ---------------------------------------------------------------------------
# Enum phrase-coverage tests (parametrized — every member must have a phrase)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("member", list(CameraSize))
def test_camera_size_all_have_phrases(member: CameraSize) -> None:
    """Every CameraSize member maps to a non-empty phrase.

    Why: Ensures the assembler never hits a KeyError when processing a valid value.
    What: Looks up each member in CAMERA_SIZE_PHRASES; asserts non-empty string.
    Test: Parametrized over all CameraSize values; each must be in the dict.
    """
    phrase = CAMERA_SIZE_PHRASES[member]
    assert phrase, f"CameraSize.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(CameraAngle))
def test_camera_angle_all_have_phrases(member: CameraAngle) -> None:
    """Every CameraAngle member maps to a non-empty phrase."""
    phrase = CAMERA_ANGLE_PHRASES[member]
    assert phrase, f"CameraAngle.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(CameraComposition))
def test_camera_composition_all_have_phrases(member: CameraComposition) -> None:
    """Every CameraComposition member maps to a non-empty phrase."""
    phrase = CAMERA_COMPOSITION_PHRASES[member]
    assert phrase, f"CameraComposition.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(CameraLens))
def test_camera_lens_all_have_phrases(member: CameraLens) -> None:
    """Every CameraLens member maps to a non-empty phrase."""
    phrase = CAMERA_LENS_PHRASES[member]
    assert phrase, f"CameraLens.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(Aperture))
def test_aperture_all_have_phrases(member: Aperture) -> None:
    """Every Aperture member maps to a non-empty phrase containing 'f/'.

    Why: The f/N.N notation is canonical; absent or wrongly formatted phrases
         would produce misleading prompt text.
    What: Checks APERTURE_PHRASES coverage and verifies 'f/' appears in the phrase.
    Test: Parametrized over all Aperture values.
    """
    phrase = APERTURE_PHRASES[member]
    assert phrase, f"Aperture.{member} has an empty phrase"
    assert "f/" in phrase, f"Aperture.{member} phrase missing f/ notation: {phrase!r}"


@pytest.mark.parametrize("member", list(LightingStyle))
def test_lighting_style_all_have_phrases(member: LightingStyle) -> None:
    """Every LightingStyle member maps to a non-empty phrase."""
    phrase = LIGHTING_STYLE_PHRASES[member]
    assert phrase, f"LightingStyle.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(NaturalLight))
def test_natural_light_all_have_phrases(member: NaturalLight) -> None:
    """Every NaturalLight member maps to a non-empty phrase."""
    phrase = NATURAL_LIGHT_PHRASES[member]
    assert phrase, f"NaturalLight.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(ExposureStyle))
def test_exposure_style_all_have_phrases(member: ExposureStyle) -> None:
    """Every ExposureStyle member maps to a non-empty phrase."""
    phrase = EXPOSURE_STYLE_PHRASES[member]
    assert phrase, f"ExposureStyle.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(ColorGrade))
def test_color_grade_all_have_phrases(member: ColorGrade) -> None:
    """Every ColorGrade member maps to a non-empty phrase."""
    phrase = COLOR_GRADE_PHRASES[member]
    assert phrase, f"ColorGrade.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(FilmStock))
def test_film_stock_all_have_phrases(member: FilmStock) -> None:
    """Every FilmStock member maps to a non-empty phrase."""
    phrase = FILM_STOCK_PHRASES[member]
    assert phrase, f"FilmStock.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(Medium))
def test_medium_all_have_phrases(member: Medium) -> None:
    """Every Medium member maps to a non-empty phrase."""
    phrase = MEDIUM_PHRASES[member]
    assert phrase, f"Medium.{member} has an empty phrase"


@pytest.mark.parametrize("member", list(RenderingStyle))
def test_rendering_style_all_have_phrases(member: RenderingStyle) -> None:
    """Every RenderingStyle member maps to a non-empty phrase."""
    phrase = RENDERING_STYLE_PHRASES[member]
    assert phrase, f"RenderingStyle.{member} has an empty phrase"


# ---------------------------------------------------------------------------
# assemble_controls_fragment — empty controls
# ---------------------------------------------------------------------------


def test_assemble_empty_controls_returns_empty_string() -> None:
    """Empty GenerationControls produces an empty fragment.

    Why: When no controls are set the assembler must not inject any text into
         the prompt — the free-text prompt must pass through unchanged.
    What: Asserts assemble_controls_fragment(GenerationControls()) == "".
    Test: Direct equality check.
    """
    assert assemble_controls_fragment(GenerationControls()) == ""


# ---------------------------------------------------------------------------
# assemble_controls_fragment — single field
# ---------------------------------------------------------------------------


def test_assemble_single_shot_size() -> None:
    """A single shot_size field produces exactly that phrase and nothing else.

    Why: Validates the mapping from a single field to its phrase without
         contamination from other fields.
    What: Sets only shot_size=CameraSize.WS; asserts result equals the phrase.
    Test: equality check.
    """
    controls = GenerationControls(shot_size=CameraSize.WS)
    result = assemble_controls_fragment(controls)
    assert result == CAMERA_SIZE_PHRASES[CameraSize.WS]
    assert result == "wide shot"


def test_assemble_single_lighting_style() -> None:
    """A single lighting_style field produces the Rembrandt phrase."""
    controls = GenerationControls(lighting_style=LightingStyle.rembrandt)
    result = assemble_controls_fragment(controls)
    assert result == LIGHTING_STYLE_PHRASES[LightingStyle.rembrandt]
    assert "Rembrandt" in result


def test_assemble_single_film_stock() -> None:
    """A single film_stock field produces the Kodak Portra phrase."""
    controls = GenerationControls(film_stock=FilmStock.kodak_portra_400)
    result = assemble_controls_fragment(controls)
    assert result == FILM_STOCK_PHRASES[FilmStock.kodak_portra_400]
    assert "Portra" in result


def test_assemble_single_medium() -> None:
    """A single medium field (watercolor) produces the watercolour phrase."""
    controls = GenerationControls(medium=Medium.watercolor)
    result = assemble_controls_fragment(controls)
    assert result == MEDIUM_PHRASES[Medium.watercolor]
    assert "watercolour" in result


def test_assemble_bokeh_false_omitted() -> None:
    """bokeh=False is omitted from the fragment (only True adds the phrase).

    Why: bokeh is tri-state: None (not set), True (add phrase), False (explicit
         no bokeh — omitted from prompt rather than negated).
    What: Sets bokeh=False; asserts the fragment is empty.
    Test: assemble_controls_fragment produces "".
    """
    controls = GenerationControls(bokeh=False)
    # bokeh=False means not-requested, not a negation directive
    assert assemble_controls_fragment(controls) == ""


def test_assemble_bokeh_true_adds_phrase() -> None:
    """bokeh=True adds the bokeh background blur phrase."""
    controls = GenerationControls(bokeh=True)
    result = assemble_controls_fragment(controls)
    assert result == "bokeh background blur"


def test_assemble_focal_length_mm() -> None:
    """focal_length_mm produces a formatted mm phrase."""
    controls = GenerationControls(focal_length_mm=85)
    result = assemble_controls_fragment(controls)
    assert result == "85mm focal length"


def test_assemble_depth_of_field_shallow() -> None:
    """depth_of_field='shallow' renders the shallow DoF phrase."""
    controls = GenerationControls(depth_of_field="shallow")
    result = assemble_controls_fragment(controls)
    assert result == "shallow depth of field"


def test_assemble_depth_of_field_deep() -> None:
    """depth_of_field='deep' renders the deep focus phrase."""
    controls = GenerationControls(depth_of_field="deep")
    result = assemble_controls_fragment(controls)
    assert result == "deep focus"


def test_assemble_color_palette_passthrough() -> None:
    """color_palette passes its value verbatim into the fragment."""
    controls = GenerationControls(color_palette="muted earth tones, analogous blue-green")
    result = assemble_controls_fragment(controls)
    assert result == "muted earth tones, analogous blue-green"


def test_assemble_color_palette_whitespace_stripped() -> None:
    """color_palette value is stripped of leading/trailing whitespace."""
    controls = GenerationControls(color_palette="  warm amber  ")
    result = assemble_controls_fragment(controls)
    assert result == "warm amber"


def test_assemble_color_palette_blank_omitted() -> None:
    """A blank color_palette string is omitted from the fragment."""
    controls = GenerationControls(color_palette="   ")
    result = assemble_controls_fragment(controls)
    assert result == ""


# ---------------------------------------------------------------------------
# assemble_controls_fragment — ordering with multiple fields
# ---------------------------------------------------------------------------


def test_assemble_multiple_fields_correct_order() -> None:
    """Multiple fields are joined in the documented deterministic order.

    Why: If the order is not deterministic the same controls can produce different
         prompts, breaking reproducibility and making tests fragile.
    What: Sets shot_size + camera_angle + aperture; asserts the fragment has them
         in that order separated by ", ".
    Test: Split on ", " and check relative positions.
    """
    controls = GenerationControls(
        shot_size=CameraSize.MCU,
        camera_angle=CameraAngle.low,
        aperture=Aperture.f_1_4,
    )
    result = assemble_controls_fragment(controls)
    # Must contain all three phrases
    assert CAMERA_SIZE_PHRASES[CameraSize.MCU] in result
    assert CAMERA_ANGLE_PHRASES[CameraAngle.low] in result
    assert APERTURE_PHRASES[Aperture.f_1_4] in result
    # Ordering: shot_size appears before camera_angle, camera_angle before aperture
    pos_size = result.index(CAMERA_SIZE_PHRASES[CameraSize.MCU])
    pos_angle = result.index(CAMERA_ANGLE_PHRASES[CameraAngle.low])
    pos_aperture = result.index(APERTURE_PHRASES[Aperture.f_1_4])
    assert pos_size < pos_angle < pos_aperture


def test_assemble_lens_before_focal_length_before_aperture() -> None:
    """Lens family appears before focal_length_mm, which appears before aperture.

    Why: The ordering doc specifies: lens → focal_length_mm → aperture.
    What: Sets all three; checks position order in the output string.
    Test: Index comparison on the joined fragment.
    """
    controls = GenerationControls(
        lens=CameraLens.short_tele,
        focal_length_mm=85,
        aperture=Aperture.f_2_8,
    )
    result = assemble_controls_fragment(controls)
    pos_lens = result.index(CAMERA_LENS_PHRASES[CameraLens.short_tele])
    pos_mm = result.index("85mm focal length")
    pos_aperture = result.index(APERTURE_PHRASES[Aperture.f_2_8])
    assert pos_lens < pos_mm < pos_aperture


def test_assemble_medium_before_lighting() -> None:
    """Illustration medium appears before studio lighting (order position 9 < 11).

    Why: The assembler processes illustration controls before lighting controls
         so a mixed photographer+illustrator controls bag is deterministic.
    What: Sets medium + lighting_style; asserts medium comes first.
    Test: Index comparison.
    """
    controls = GenerationControls(
        medium=Medium.oil,
        lighting_style=LightingStyle.butterfly,
    )
    result = assemble_controls_fragment(controls)
    pos_medium = result.index(MEDIUM_PHRASES[Medium.oil])
    pos_lighting = result.index(LIGHTING_STYLE_PHRASES[LightingStyle.butterfly])
    assert pos_medium < pos_lighting


def test_assemble_exposure_before_color_grade_before_film_stock() -> None:
    """ExposureStyle appears before ColorGrade, which appears before FilmStock.

    Why: Ordering positions 13 < 14 < 15; validated here end-to-end.
    What: Sets all three; checks position order in result.
    Test: Index comparison.
    """
    controls = GenerationControls(
        exposure_style=ExposureStyle.soft_matte,
        color_grade=ColorGrade.warm,
        film_stock=FilmStock.kodachrome,
    )
    result = assemble_controls_fragment(controls)
    pos_exp = result.index(EXPOSURE_STYLE_PHRASES[ExposureStyle.soft_matte])
    pos_grade = result.index(COLOR_GRADE_PHRASES[ColorGrade.warm])
    pos_film = result.index(FILM_STOCK_PHRASES[FilmStock.kodachrome])
    assert pos_exp < pos_grade < pos_film


# ---------------------------------------------------------------------------
# Full photographer and illustrator control sets
# ---------------------------------------------------------------------------


def test_assemble_full_photographer_set() -> None:
    """A complete photographer control set produces all expected phrases in order.

    Why: Integration check that a realistic photographer workflow produces the
         correct, ordered fragment without any gaps or duplicates.
    What: Sets shot_size, camera_angle, lens, aperture, depth_of_field, bokeh,
         lighting_style, exposure_style, color_grade, film_stock; verifies each
         phrase appears in the output and in correct relative order.
    Test: Substring checks + ordering assertions.
    """
    controls = GenerationControls(
        shot_size=CameraSize.CU,
        camera_angle=CameraAngle.eye_level,
        lens=CameraLens.short_tele,
        aperture=Aperture.f_2,
        depth_of_field="shallow",
        bokeh=True,
        lighting_style=LightingStyle.rembrandt,
        exposure_style=ExposureStyle.high_contrast_editorial,
        color_grade=ColorGrade.teal_orange,
        film_stock=FilmStock.kodak_portra_400,
    )
    result = assemble_controls_fragment(controls)

    # All phrases present
    assert CAMERA_SIZE_PHRASES[CameraSize.CU] in result
    assert CAMERA_ANGLE_PHRASES[CameraAngle.eye_level] in result
    assert CAMERA_LENS_PHRASES[CameraLens.short_tele] in result
    assert APERTURE_PHRASES[Aperture.f_2] in result
    assert "shallow depth of field" in result
    assert "bokeh background blur" in result
    assert LIGHTING_STYLE_PHRASES[LightingStyle.rembrandt] in result
    assert EXPOSURE_STYLE_PHRASES[ExposureStyle.high_contrast_editorial] in result
    assert COLOR_GRADE_PHRASES[ColorGrade.teal_orange] in result
    assert FILM_STOCK_PHRASES[FilmStock.kodak_portra_400] in result

    # Ordered: shot_size < lens < aperture < depth_of_field < lighting < exposure < grade < film
    pos_size = result.index(CAMERA_SIZE_PHRASES[CameraSize.CU])
    pos_lens = result.index(CAMERA_LENS_PHRASES[CameraLens.short_tele])
    pos_aper = result.index(APERTURE_PHRASES[Aperture.f_2])
    pos_dof = result.index("shallow depth of field")
    pos_bokeh = result.index("bokeh background blur")
    pos_light = result.index(LIGHTING_STYLE_PHRASES[LightingStyle.rembrandt])
    pos_exp = result.index(EXPOSURE_STYLE_PHRASES[ExposureStyle.high_contrast_editorial])
    pos_grade = result.index(COLOR_GRADE_PHRASES[ColorGrade.teal_orange])
    pos_film = result.index(FILM_STOCK_PHRASES[FilmStock.kodak_portra_400])

    assert pos_size < pos_lens < pos_aper < pos_dof < pos_bokeh
    assert pos_bokeh < pos_light < pos_exp < pos_grade < pos_film


def test_assemble_full_illustrator_set() -> None:
    """A complete illustrator control set produces all expected phrases in order.

    Why: Validates the illustration fields render correctly and appear in the right
         position relative to camera controls (medium and rendering come before lighting).
    What: Sets composition, medium, rendering_style, color_palette; verifies presence
         and order.
    Test: Substring checks + ordering assertion.
    """
    controls = GenerationControls(
        composition=CameraComposition.rule_of_thirds,
        medium=Medium.watercolor,
        rendering_style=RenderingStyle.painterly,
        color_palette="muted earth tones, analogous blue-green palette",
    )
    result = assemble_controls_fragment(controls)

    assert CAMERA_COMPOSITION_PHRASES[CameraComposition.rule_of_thirds] in result
    assert MEDIUM_PHRASES[Medium.watercolor] in result
    assert RENDERING_STYLE_PHRASES[RenderingStyle.painterly] in result
    assert "muted earth tones, analogous blue-green palette" in result

    # Order: composition (3) < medium (9) < rendering (10) < palette (16)
    pos_comp = result.index(CAMERA_COMPOSITION_PHRASES[CameraComposition.rule_of_thirds])
    pos_med = result.index(MEDIUM_PHRASES[Medium.watercolor])
    pos_render = result.index(RENDERING_STYLE_PHRASES[RenderingStyle.painterly])
    pos_palette = result.index("muted earth tones, analogous blue-green palette")

    assert pos_comp < pos_med < pos_render < pos_palette


def test_assemble_natural_light_before_exposure_style() -> None:
    """natural_light (position 12) appears before exposure_style (position 13).

    Why: Validates the exact ordering between natural_light and exposure_style.
    Test: Index comparison.
    """
    controls = GenerationControls(
        natural_light=NaturalLight.golden_hour_backlight,
        exposure_style=ExposureStyle.high_key,
    )
    result = assemble_controls_fragment(controls)
    pos_nl = result.index(NATURAL_LIGHT_PHRASES[NaturalLight.golden_hour_backlight])
    pos_exp = result.index(EXPOSURE_STYLE_PHRASES[ExposureStyle.high_key])
    assert pos_nl < pos_exp


def test_assemble_deterministic_repeat_calls() -> None:
    """Two calls with identical controls produce identical output.

    Why: Determinism is a core guarantee; non-deterministic output would break
         reproducibility and make tests fragile.
    What: Calls assemble_controls_fragment twice with the same controls; asserts equality.
    Test: Direct equality check.
    """
    controls = GenerationControls(
        shot_size=CameraSize.MS,
        lighting_style=LightingStyle.split_key,
        film_stock=FilmStock.fujifilm_velvia,
    )
    assert assemble_controls_fragment(controls) == assemble_controls_fragment(controls)


# ---------------------------------------------------------------------------
# merge_prompt
# ---------------------------------------------------------------------------


def test_merge_base_and_fragment() -> None:
    """merge_prompt joins base and fragment with ', '.

    Why: The ", " separator is the correct prompt conjunction; space-only or
         no separator would produce malformed prompt text.
    Test: Exact string equality.
    """
    controls = GenerationControls(shot_size=CameraSize.WS)
    result = merge_prompt("fox in snow", controls)
    assert result == "fox in snow, wide shot"


def test_merge_empty_base_returns_fragment() -> None:
    """merge_prompt with empty base returns just the fragment.

    Why: Allows pure-controls prompts without a text prefix.
    Test: Exact equality to assembled fragment.
    """
    controls = GenerationControls(shot_size=CameraSize.EWS)
    result = merge_prompt("", controls)
    assert result == CAMERA_SIZE_PHRASES[CameraSize.EWS]


def test_merge_empty_controls_returns_base() -> None:
    """merge_prompt with empty controls returns the base unchanged.

    Why: Free-text prompt must pass through unchanged when no controls are set.
    Test: Exact equality to input base.
    """
    result = merge_prompt("a red fox running through snow", GenerationControls())
    assert result == "a red fox running through snow"


def test_merge_both_empty_returns_empty_string() -> None:
    """merge_prompt with empty base and empty controls returns ''.

    Why: Edge case; the caller should receive an empty string, not whitespace.
    Test: Exact equality to "".
    """
    result = merge_prompt("", GenerationControls())
    assert result == ""


def test_merge_strips_base_whitespace() -> None:
    """merge_prompt strips leading/trailing whitespace from the base prompt.

    Why: Prevents double-spacing when base prompts are passed with extra whitespace.
    Test: Checks that leading/trailing spaces are removed from the output.
    """
    controls = GenerationControls(shot_size=CameraSize.MS)
    result = merge_prompt("  a portrait  ", controls)
    assert result == "a portrait, medium shot"


# ---------------------------------------------------------------------------
# GenerationControls validation
# ---------------------------------------------------------------------------


def test_default_controls_all_none() -> None:
    """GenerationControls() has all fields None by default.

    Why: All fields are optional; a default-constructed model must not constrain
         generation in any way.
    Test: Checks each field individually.
    """
    c = GenerationControls()
    assert c.shot_size is None
    assert c.camera_angle is None
    assert c.composition is None
    assert c.lens is None
    assert c.focal_length_mm is None
    assert c.aperture is None
    assert c.depth_of_field is None
    assert c.bokeh is None
    assert c.lighting_style is None
    assert c.natural_light is None
    assert c.exposure_style is None
    assert c.color_grade is None
    assert c.film_stock is None
    assert c.medium is None
    assert c.rendering_style is None
    assert c.color_palette is None


def test_is_empty_true_for_default() -> None:
    """is_empty() returns True for a default-constructed GenerationControls.

    Why: is_empty() is the fast-path check for the assembler.
    Test: Direct boolean assertion.
    """
    assert GenerationControls().is_empty() is True


def test_is_empty_false_when_any_field_set() -> None:
    """is_empty() returns False as soon as any field is set.

    Why: Ensures the fast path is not triggered when there are controls to render.
    Test: Five spot-checks across different field groups.
    """
    assert GenerationControls(shot_size=CameraSize.MS).is_empty() is False
    assert GenerationControls(lighting_style=LightingStyle.high_key).is_empty() is False
    assert GenerationControls(medium=Medium.ink).is_empty() is False
    assert GenerationControls(bokeh=True).is_empty() is False
    assert GenerationControls(color_palette="warm amber").is_empty() is False
    assert GenerationControls(lighting_style=LightingStyle.split_key).is_empty() is False


def test_is_empty_false_for_bokeh_false() -> None:
    """is_empty() returns False even when bokeh is explicitly set to False.

    Why: bokeh=False is a deliberate setting (not the same as unset/None).
    Test: Direct boolean assertion.
    """
    assert GenerationControls(bokeh=False).is_empty() is False


def test_focal_length_mm_rejects_below_minimum() -> None:
    """focal_length_mm below 8mm raises ValidationError.

    Why: No photographic lens has a useful focal length below 8mm; accepting
         such values would produce nonsensical prompt text.
    Test: pytest.raises(ValidationError) for focal_length_mm=7.
    """
    with pytest.raises(ValidationError):
        GenerationControls(focal_length_mm=7)


def test_focal_length_mm_rejects_above_maximum() -> None:
    """focal_length_mm above 1200mm raises ValidationError.

    Why: Values above 1200mm are outside any plausible photographic context.
    Test: pytest.raises(ValidationError) for focal_length_mm=1201.
    """
    with pytest.raises(ValidationError):
        GenerationControls(focal_length_mm=1201)


def test_focal_length_mm_accepts_boundary_minimum() -> None:
    """focal_length_mm=8 is accepted (boundary ge=8).

    Why: Boundary values must be accepted; only values BELOW the boundary are invalid.
    Test: No exception raised; field equals 8.
    """
    c = GenerationControls(focal_length_mm=8)
    assert c.focal_length_mm == 8


def test_focal_length_mm_accepts_boundary_maximum() -> None:
    """focal_length_mm=1200 is accepted (boundary le=1200).

    Why: Boundary values must be accepted; only values ABOVE the boundary are invalid.
    Test: No exception raised; field equals 1200.
    """
    c = GenerationControls(focal_length_mm=1200)
    assert c.focal_length_mm == 1200


# ---------------------------------------------------------------------------
# Enum identity — single definition, shared between controls and project.schema
# ---------------------------------------------------------------------------


def test_camera_size_is_same_object_as_schema() -> None:
    """CameraSize from xgen.controls is the same object as from xgen.project.schema.

    Why: There must be exactly ONE definition of each camera enum. If schema.py
         had its own copy, `isinstance(x, CameraSize)` checks would fail across
         module boundaries, and the phrase dicts would have different key objects.
    What: Imports CameraSize from both paths; asserts `is` identity (same object).
    Test: `assert controls_CameraSize is schema_CameraSize`.
    """
    from xgen.controls import CameraSize as controls_CameraSize
    from xgen.project.schema import CameraSize as schema_CameraSize

    assert controls_CameraSize is schema_CameraSize


def test_camera_angle_is_same_object_as_schema() -> None:
    """CameraAngle from xgen.controls is the same object as from xgen.project.schema."""
    from xgen.controls import CameraAngle as controls_CameraAngle
    from xgen.project.schema import CameraAngle as schema_CameraAngle

    assert controls_CameraAngle is schema_CameraAngle


def test_camera_composition_is_same_object_as_schema() -> None:
    """CameraComposition from xgen.controls is the same object as from xgen.project.schema."""
    from xgen.controls import CameraComposition as controls_CC
    from xgen.project.schema import CameraComposition as schema_CC

    assert controls_CC is schema_CC


def test_camera_lens_is_same_object_as_schema() -> None:
    """CameraLens from xgen.controls is the same object as from xgen.project.schema."""
    from xgen.controls import CameraLens as controls_CL
    from xgen.project.schema import CameraLens as schema_CL

    assert controls_CL is schema_CL


def test_camera_spec_uses_shared_camera_size() -> None:
    """CameraSpec from schema uses the shared CameraSize (not an independent copy).

    Why: Verifies end-to-end that the project pipeline's CameraSpec continues to
         work with the moved enum definitions.
    What: Instantiates a CameraSpec with size=CameraSize.WS from xgen.controls;
         confirms CameraSpec.size is the shared enum value.
    Test: CameraSpec.size == CameraSize.WS; isinstance check passes.
    """
    from xgen.controls import CameraSize as ctrl_CameraSize
    from xgen.project.schema import CameraSpec

    spec = CameraSpec(size=ctrl_CameraSize.WS)
    assert spec.size == ctrl_CameraSize.WS
    assert isinstance(spec.size, ctrl_CameraSize)


# ---------------------------------------------------------------------------
# Finding 1: extra="forbid" — typo'd fields raise ValidationError
# ---------------------------------------------------------------------------


def test_generation_controls_rejects_unknown_field() -> None:
    """GenerationControls rejects unknown / typo'd field names.

    Why: Without extra="forbid", Pydantic silently drops unrecognised fields,
         so GenerationControls(shot_siz=CameraSize.WS) would succeed but
         is_empty() would return True — the control is lost with no error.
    What: Passes a bogus field name; asserts ValidationError is raised.
    Test: pytest.raises(ValidationError) for GenerationControls(shot_siz=...).
    """
    with pytest.raises(ValidationError):
        GenerationControls(shot_siz=CameraSize.WS)  # type: ignore[call-arg]


def test_generation_controls_rejects_completely_bogus_field() -> None:
    """Any unrecognised keyword argument to GenerationControls raises ValidationError."""
    with pytest.raises(ValidationError):
        GenerationControls(nonexistent_field="value")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Finding 2: phrase dict identity — camera.py uses the same dict objects
# ---------------------------------------------------------------------------


def test_camera_module_size_phrases_are_enums_object() -> None:
    """camera.py's _SIZE_PHRASES is the same object as CAMERA_SIZE_PHRASES.

    Why: After Finding-2 fix, camera.py imports the dict from _enums rather
         than redefining it. This test guarantees the two-source-of-truth issue
         cannot silently reappear.
    What: Imports _SIZE_PHRASES from the camera module; asserts identity with
         CAMERA_SIZE_PHRASES from xgen.controls._enums.
    Test: assert camera._SIZE_PHRASES is CAMERA_SIZE_PHRASES.
    """
    import xgen.project.camera as camera_module
    from xgen.controls._enums import CAMERA_SIZE_PHRASES

    assert camera_module._SIZE_PHRASES is CAMERA_SIZE_PHRASES


def test_camera_module_angle_phrases_are_enums_object() -> None:
    """camera.py's _ANGLE_PHRASES is the same object as CAMERA_ANGLE_PHRASES."""
    import xgen.project.camera as camera_module
    from xgen.controls._enums import CAMERA_ANGLE_PHRASES

    assert camera_module._ANGLE_PHRASES is CAMERA_ANGLE_PHRASES


def test_camera_module_composition_phrases_are_enums_object() -> None:
    """camera.py's _COMPOSITION_PHRASES is the same object as CAMERA_COMPOSITION_PHRASES."""
    import xgen.project.camera as camera_module
    from xgen.controls._enums import CAMERA_COMPOSITION_PHRASES

    assert camera_module._COMPOSITION_PHRASES is CAMERA_COMPOSITION_PHRASES


def test_camera_module_lens_phrases_are_enums_object() -> None:
    """camera.py's _LENS_PHRASES is the same object as CAMERA_LENS_PHRASES."""
    import xgen.project.camera as camera_module
    from xgen.controls._enums import CAMERA_LENS_PHRASES

    assert camera_module._LENS_PHRASES is CAMERA_LENS_PHRASES


# ---------------------------------------------------------------------------
# Finding 3: LightingStyle.split_key value is canonical "split"
# ---------------------------------------------------------------------------


def test_lighting_style_split_key_value_is_split() -> None:
    """str(LightingStyle.split_key) == 'split' (canonical serialized value).

    Why: The member name split_key avoids the str.split name collision in mypy
         --strict, but the externally visible value should be the canonical
         'split' term matching the vocabulary used in prompts and serialization.
    What: Checks the string value and round-trip construction from the value.
    Test: str(LightingStyle.split_key) == "split"; LightingStyle("split") works.
    """
    assert str(LightingStyle.split_key) == "split"
    assert LightingStyle("split") is LightingStyle.split_key


def test_lighting_style_split_key_phrase_present() -> None:
    """LIGHTING_STYLE_PHRASES[LightingStyle.split_key] returns the split lighting phrase."""
    phrase = LIGHTING_STYLE_PHRASES[LightingStyle.split_key]
    assert "split lighting" in phrase
