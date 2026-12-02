"""Shared visual-control enumerations for xgen generation controls.

Why: Centralises all camera, lighting, tone, and illustration enum definitions in one
     place so they can be imported by both the project storyboard pipeline (via
     xgen.project.schema) and the new GenerationControls model without duplication.
     The four camera enums (CameraSize, CameraAngle, CameraComposition, CameraLens)
     are moved here from xgen.project.schema; schema.py re-imports them so all
     existing code continues to work with the same objects.
What: Defines twelve StrEnum classes and a paired PHRASES dict per enum. Each dict
     maps every enum member to its canonical prompt fragment drawn from the SKILL.md
     vocabulary files and the cinematography design docs.
Test: Import any enum from xgen.controls; assert its members match the expected values.
     Assert the PHRASES dict covers every member (tested parametrically in
     tests/test_controls.py).
"""

from __future__ import annotations

from enum import StrEnum

# ---------------------------------------------------------------------------
# Moved from xgen.project.schema — camera / framing enums
# ---------------------------------------------------------------------------


class CameraSize(StrEnum):
    """Shot size enum from extreme wide to extreme close-up.

    Why: Standardises shot-size vocabulary so agents and humans use identical
         terms that map deterministically to prompt fragments and crop rects.
    What: EWS→ECU ordered from widest to tightest framing.
    Test: CameraSize("WS") == CameraSize.WS; str(CameraSize.MS) == "MS".
    """

    EWS = "EWS"  # extreme wide / establishing
    WS = "WS"  # wide / long shot
    LS = "LS"  # long shot (alias for WS)
    MLS = "MLS"  # medium long / cowboy shot
    MS = "MS"  # medium shot
    MCU = "MCU"  # medium close-up
    CU = "CU"  # close-up
    ECU = "ECU"  # extreme close-up


#: Prompt phrase for each CameraSize value.
#: Aligned with xgen.project.camera._SIZE_PHRASES for cross-pipeline consistency.
CAMERA_SIZE_PHRASES: dict[CameraSize, str] = {
    CameraSize.EWS: "extreme wide establishing shot",
    CameraSize.WS: "wide shot",
    CameraSize.LS: "long shot",
    CameraSize.MLS: "medium long shot",
    CameraSize.MS: "medium shot",
    CameraSize.MCU: "medium close-up",
    CameraSize.CU: "close-up",
    CameraSize.ECU: "extreme close-up",
}


class CameraAngle(StrEnum):
    """Camera angle from ground-up to top-down plus compositional angles.

    Why: Angle shapes mood (low = power, high = vulnerability) and must reach
         both the still-prompt and the Wan motion-cue prompt deterministically.
    What: Standard cinematography angle vocabulary.
    Test: CameraAngle("low") == CameraAngle.low.
    """

    eye_level = "eye_level"
    low = "low"
    high = "high"
    dutch = "dutch"  # canted / tilted; magnitude in dutch_deg
    birds_eye = "birds_eye"
    worms_eye = "worms_eye"
    ots = "ots"  # over-the-shoulder composition


#: Prompt phrase for each CameraAngle value.
#: Aligned with xgen.project.camera._ANGLE_PHRASES for cross-pipeline consistency.
CAMERA_ANGLE_PHRASES: dict[CameraAngle, str] = {
    CameraAngle.eye_level: "eye-level shot",
    CameraAngle.low: "low-angle shot, camera looking up",
    CameraAngle.high: "high-angle shot, camera looking down",
    CameraAngle.dutch: "dutch angle",
    CameraAngle.birds_eye: "bird's-eye view, top-down camera",
    CameraAngle.worms_eye: "worm's-eye view, extreme low camera",
    CameraAngle.ots: "over-the-shoulder framing, foreground shoulder soft",
}


class CameraComposition(StrEnum):
    """Compositional rule for framing the subject.

    Why: Consistent composition vocabulary steers t2i/edit prompts and biases
         the Ken-Burns pan direction in the tween tier.
    What: Standard visual-design composition names.
    Test: CameraComposition("centered") == CameraComposition.centered.
    """

    rule_of_thirds = "rule_of_thirds"
    centered = "centered"
    golden = "golden"
    frame_in_frame = "frame_in_frame"
    leading_lines = "leading_lines"


#: Prompt phrase for each CameraComposition value.
#: Aligned with xgen.project.camera._COMPOSITION_PHRASES.
CAMERA_COMPOSITION_PHRASES: dict[CameraComposition, str] = {
    CameraComposition.rule_of_thirds: "rule-of-thirds framing",
    CameraComposition.centered: "centered, symmetrical framing",
    CameraComposition.golden: "golden-ratio composition",
    CameraComposition.frame_in_frame: "frame-within-frame composition",
    CameraComposition.leading_lines: "leading-lines composition",
}


class CameraLens(StrEnum):
    """Focal-length family / lens character.

    Why: Lens choice affects perspective compression and depth-of-field; naming
         the family instead of exact mm allows the prompt to be more general.
    What: From ultrawide to telephoto; focal_mm overrides for exact hints.
    Test: CameraLens("wide") == CameraLens.wide.
    """

    ultrawide = "ultrawide"  # ~16 mm
    wide = "wide"  # ~24–35 mm
    normal = "normal"  # ~50 mm
    short_tele = "short_tele"  # ~85 mm
    telephoto = "telephoto"  # ~135 mm+


#: Prompt phrase for each CameraLens value.
#: Aligned with xgen.project.camera._LENS_PHRASES and dof-and-lens SKILL.md.
CAMERA_LENS_PHRASES: dict[CameraLens, str] = {
    CameraLens.ultrawide: "ultra-wide lens (~16mm)",
    CameraLens.wide: "wide lens (~24-35mm)",
    CameraLens.normal: "normal lens (~50mm)",
    CameraLens.short_tele: "short telephoto lens (~85mm)",
    CameraLens.telephoto: "telephoto lens (~135mm)",
}


# ---------------------------------------------------------------------------
# New — aperture (f-stop)
# ---------------------------------------------------------------------------


class Aperture(StrEnum):
    """Aperture f-stop enum for depth-of-field and exposure control.

    Why: Standardises aperture vocabulary so agents produce consistent depth-of-field
         language without free-text variance.  Python-safe value names avoid the slash
         in f/N.N; the phrase mapping renders the canonical f/N.N notation.
    What: Nine standard f-stops from f/1.4 (shallowest) to f/22 (deepest).
    Test: Aperture("f_1_4") == Aperture.f_1_4; APERTURE_PHRASES[Aperture.f_4] contains "f/4".
    """

    f_1_4 = "f_1_4"
    f_2 = "f_2"
    f_2_8 = "f_2_8"
    f_4 = "f_4"
    f_5_6 = "f_5_6"
    f_8 = "f_8"
    f_11 = "f_11"
    f_16 = "f_16"
    f_22 = "f_22"


#: Prompt phrase for each Aperture value.
#: Phrases drawn from dof-and-lens SKILL.md depth-of-field vocabulary.
APERTURE_PHRASES: dict[Aperture, str] = {
    Aperture.f_1_4: "f/1.4, razor-thin focus plane, creamy bokeh, out-of-focus background",
    Aperture.f_2: "f/2, very shallow depth of field, smooth bokeh",
    Aperture.f_2_8: "f/2.8, shallow depth of field, background blur",
    Aperture.f_4: "f/4, soft background blur, subject sharp, moderate separation",
    Aperture.f_5_6: "f/5.6, moderate depth of field, subject sharp",
    Aperture.f_8: "f/8, near-to-far sharpness",
    Aperture.f_11: "f/11, near-to-far sharpness, hyperfocal depth of field",
    Aperture.f_16: "f/16, deep focus, extensive depth of field",
    Aperture.f_22: "f/22, maximum depth of field, everything in focus",
}


# ---------------------------------------------------------------------------
# New — studio lighting
# ---------------------------------------------------------------------------


class LightingStyle(StrEnum):
    """Studio and strobe lighting setup vocabulary.

    Why: Controlled lighting vocabulary steers the model toward specific shadow
         structures without requiring long freeform descriptions.
    What: Seven classic studio setups drawn from the studio-lighting SKILL.md.
    Test: LightingStyle("rembrandt") == LightingStyle.rembrandt.
         LIGHTING_STYLE_PHRASES[LightingStyle.rembrandt] contains "Rembrandt".
    """

    three_point = "three_point"
    rembrandt = "rembrandt"
    butterfly = "butterfly"
    split_key = (
        "split"  # member named split_key to avoid str.split collision; value is canonical "split"
    )
    high_key = "high_key"
    low_key = "low_key"
    beauty_dish = "beauty_dish"


#: Prompt phrase for each LightingStyle value.
#: Phrases drawn verbatim from studio-lighting SKILL.md classic setup table.
LIGHTING_STYLE_PHRASES: dict[LightingStyle, str] = {
    LightingStyle.three_point: (
        "three-point studio lighting, key light from camera-left, "
        "soft fill from right, rim light from behind"
    ),
    LightingStyle.rembrandt: (
        "Rembrandt lighting, 45-degree key light, "
        "characteristic triangle shadow on cheek, deep shadow on opposite side"
    ),
    LightingStyle.butterfly: (
        "butterfly lighting, key light directly above lens, "
        "symmetrical shadows under nose, classic Hollywood glamour"
    ),
    LightingStyle.split_key: (
        "split lighting, hard key light from 90 degrees, half face in shadow, dramatic contrast"
    ),
    LightingStyle.high_key: (
        "high-key studio lighting, bright even exposure, "
        "neutral grey background, minimal shadows, commercial product look"
    ),
    LightingStyle.low_key: (
        "low-key studio, single hard key light, deep shadows, dark background, chiaroscuro"
    ),
    LightingStyle.beauty_dish: (
        "beauty dish, direct frontal light, even warm illumination on face, subtle catch-lights"
    ),
}


# ---------------------------------------------------------------------------
# New — natural light
# ---------------------------------------------------------------------------


class NaturalLight(StrEnum):
    """Outdoor and window light condition vocabulary.

    Why: Natural-light recipes provide reliable, reproducible scene lighting without
         requiring expertise in prompt engineering.
    What: Six canonical conditions drawn from the natural-light SKILL.md table.
    Test: NaturalLight("golden_hour_backlight") == NaturalLight.golden_hour_backlight.
         NATURAL_LIGHT_PHRASES[NaturalLight.blue_hour] contains "blue hour".
    """

    golden_hour_backlight = "golden_hour_backlight"
    golden_hour_frontfill = "golden_hour_frontfill"
    window_soft = "window_soft"
    overcast = "overcast"
    harsh_midday = "harsh_midday"
    blue_hour = "blue_hour"


#: Prompt phrase for each NaturalLight value.
#: Phrases drawn verbatim from natural-light SKILL.md light-quality vocabulary table.
NATURAL_LIGHT_PHRASES: dict[NaturalLight, str] = {
    NaturalLight.golden_hour_backlight: (
        "golden hour photography, warm backlight, "
        "rim light halo, soft diffuse shadows, cinematic color grade"
    ),
    NaturalLight.golden_hour_frontfill: (
        "golden hour, warm directional sidelight, golden fill from camera position, soft contrast"
    ),
    NaturalLight.window_soft: (
        "window light from camera-left, soft north-facing daylight, no hard shadows, diffuse wrap"
    ),
    NaturalLight.overcast: (
        "overcast sky, soft diffuse daylight, even shadowless illumination, muted saturation"
    ),
    NaturalLight.harsh_midday: (
        "high-noon direct sunlight, hard shadows, strong contrast, bleached highlights"
    ),
    NaturalLight.blue_hour: (
        "blue hour, cool 8000K ambient, last light on horizon, city glow in background"
    ),
}


# ---------------------------------------------------------------------------
# New — exposure style
# ---------------------------------------------------------------------------


class ExposureStyle(StrEnum):
    """Tonal-range and exposure-aesthetic vocabulary.

    Why: Exposure character is a deliberate creative choice; naming it precisely
         lets the model commit to a specific tonal distribution rather than
         defaulting to a balanced exposure.
    What: Eight canonical exposure intents drawn from the exposure-tones SKILL.md.
    Test: ExposureStyle("soft_matte") == ExposureStyle.soft_matte.
    """

    high_key = "high_key"
    low_key = "low_key"
    overexposed_film = "overexposed_film"
    underexposed_noir = "underexposed_noir"
    high_contrast_editorial = "high_contrast_editorial"
    soft_matte = "soft_matte"
    hdr = "hdr"
    silhouette = "silhouette"


#: Prompt phrase for each ExposureStyle value.
#: Phrases drawn verbatim from exposure-tones SKILL.md exposure-vocabulary table.
EXPOSURE_STYLE_PHRASES: dict[ExposureStyle, str] = {
    ExposureStyle.high_key: (
        "high-key exposure, airy light tones, lifted shadows, minimal contrast"
    ),
    ExposureStyle.low_key: ("low-key exposure, dark dramatic tones, crushed blacks, deep shadows"),
    ExposureStyle.overexposed_film: (
        "intentionally overexposed, blown highlights, hazy bloom, faded film look"
    ),
    ExposureStyle.underexposed_noir: (
        "underexposed, murky shadows, near-black mid-tones, noir darkness"
    ),
    ExposureStyle.high_contrast_editorial: (
        "high contrast, punchy blacks, bright whites, bold tonal separation"
    ),
    ExposureStyle.soft_matte: (
        "flat matte colour grade, lifted blacks, desaturated, no deep shadows"
    ),
    ExposureStyle.hdr: (
        "HDR photography, full tonal range, detail in highlights and shadows, vivid"
    ),
    ExposureStyle.silhouette: (
        "silhouette against bright sky, subject as dark outline, backlit only"
    ),
}


# ---------------------------------------------------------------------------
# New — color grade
# ---------------------------------------------------------------------------


class ColorGrade(StrEnum):
    """Post-processing colour grading look.

    Why: Colour grade shapes the emotional register of an image; a named vocabulary
         avoids inconsistent freeform colour descriptions.
    What: Nine grade looks drawn from exposure-tones SKILL.md and standard
         cinematic/photographic grade vocabulary.
    Test: ColorGrade("teal_orange") == ColorGrade.teal_orange.
         COLOR_GRADE_PHRASES[ColorGrade.black_and_white] contains "black and white".
    """

    teal_orange = "teal_orange"
    faded_matte = "faded_matte"
    cross_processed = "cross_processed"
    sepia = "sepia"
    black_and_white = "black_and_white"
    warm = "warm"
    cool = "cool"
    desaturated = "desaturated"
    vibrant = "vibrant"


#: Prompt phrase for each ColorGrade value.
#: Phrases aligned with exposure-tones SKILL.md colour-temperature-and-grade table.
COLOR_GRADE_PHRASES: dict[ColorGrade, str] = {
    ColorGrade.teal_orange: "teal and orange color grade, filmic blockbuster grade",
    ColorGrade.faded_matte: "faded matte, lifted blacks, desaturated, soft tonal grade",
    ColorGrade.cross_processed: (
        "cross-processed, split toning, warm highlights cool shadows, cross-process aesthetic"
    ),
    ColorGrade.sepia: "sepia tone, warm amber, vintage monochrome",
    ColorGrade.black_and_white: "black and white, monochrome, classic greyscale",
    ColorGrade.warm: "warm 3200K color grade, amber cast, golden tones",
    ColorGrade.cool: "cool 8000K, steel blue cast, cold tonal quality",
    ColorGrade.desaturated: "desaturated palette, near-monochrome, faded colour",
    ColorGrade.vibrant: "highly saturated, vivid colour, punchy grade",
}


# ---------------------------------------------------------------------------
# New — film stock
# ---------------------------------------------------------------------------


class FilmStock(StrEnum):
    """Analogue film emulation vocabulary.

    Why: Film-stock names are instantly understood by the model and evoke precise
         grain, colour response, and tonal character without lengthy descriptions.
    What: Six classic stocks drawn from exposure-tones SKILL.md film-emulation table.
    Test: FilmStock("kodak_portra_400") == FilmStock.kodak_portra_400.
    """

    kodak_portra_400 = "kodak_portra_400"
    fujifilm_velvia = "fujifilm_velvia"
    kodak_tri_x = "kodak_tri_x"
    ilford_hp5 = "ilford_hp5"
    kodachrome = "kodachrome"
    ektachrome = "ektachrome"


#: Prompt phrase for each FilmStock value.
#: Phrases drawn from exposure-tones SKILL.md film-emulation examples.
FILM_STOCK_PHRASES: dict[FilmStock, str] = {
    FilmStock.kodak_portra_400: ("Kodak Portra 400 film grain, subtle colour shift, organic tones"),
    FilmStock.fujifilm_velvia: (
        "Fujifilm Velvia, vivid saturated colours, high contrast slide film"
    ),
    FilmStock.kodak_tri_x: ("Kodak Tri-X 400, classic black and white film grain, high contrast"),
    FilmStock.ilford_hp5: ("Ilford HP5, fine black and white grain, wide exposure latitude"),
    FilmStock.kodachrome: ("Kodachrome, warm reds, rich saturation, classic Kodachrome palette"),
    FilmStock.ektachrome: ("Ektachrome, cool blues, sharp grain, reversal film look"),
}


# ---------------------------------------------------------------------------
# New — illustration medium
# ---------------------------------------------------------------------------


class Medium(StrEnum):
    """Illustration medium / material vocabulary.

    Why: Naming the physical or digital medium anchors the model to a specific
         texture and mark-making vocabulary without requiring long descriptions.
    What: Eight canonical media drawn from illustrator style vocabulary and
         style-library SKILL.md.
    Test: Medium("watercolor") == Medium.watercolor.
         MEDIUM_PHRASES[Medium.oil] contains "oil painting".
    """

    watercolor = "watercolor"
    oil = "oil"
    ink = "ink"
    gouache = "gouache"
    digital = "digital"
    vector = "vector"
    pastel = "pastel"
    charcoal = "charcoal"


#: Prompt phrase for each Medium value.
MEDIUM_PHRASES: dict[Medium, str] = {
    Medium.watercolor: (
        "watercolour medium, loose washes, visible paper texture, soft wet-on-wet edges"
    ),
    Medium.oil: "oil painting, thick impasto texture, visible brushstrokes, rich pigment",
    Medium.ink: "ink illustration, bold outlines, fluid line work",
    Medium.gouache: "gouache painting, opaque matte finish, flat bold colours",
    Medium.digital: "digital illustration, clean crisp edges, smooth gradients",
    Medium.vector: "vector illustration, geometric shapes, clean flat design",
    Medium.pastel: "pastel drawing, soft chalky texture, blended colour",
    Medium.charcoal: "charcoal drawing, textured smudged marks, tonal shading",
}


# ---------------------------------------------------------------------------
# New — illustration rendering style
# ---------------------------------------------------------------------------


class RenderingStyle(StrEnum):
    """Illustration rendering / shading technique vocabulary.

    Why: Rendering style defines how light and form are depicted; naming the
         technique precisely steers the model away from ambiguous hybrid looks.
    What: Six canonical rendering techniques drawn from illustrator vocabulary.
    Test: RenderingStyle("cel_shaded") == RenderingStyle.cel_shaded.
    """

    painterly = "painterly"
    cel_shaded = "cel_shaded"
    flat = "flat"
    cross_hatched = "cross_hatched"
    stippled = "stippled"
    line_art = "line_art"


#: Prompt phrase for each RenderingStyle value.
RENDERING_STYLE_PHRASES: dict[RenderingStyle, str] = {
    RenderingStyle.painterly: "painterly rendering, expressive brushwork, artistic texture",
    RenderingStyle.cel_shaded: "cel shading, flat colour fills, bold outlines, anime style",
    RenderingStyle.flat: "flat design, minimal shading, solid fills, clean graphic look",
    RenderingStyle.cross_hatched: "cross-hatching, parallel line shading, pen-and-ink style",
    RenderingStyle.stippled: "stippling, dot-pattern shading, pointillist texture",
    RenderingStyle.line_art: "line art, clean outlines, minimal colour, graphic illustration",
}


__all__ = [
    # Camera enums (moved from xgen.project.schema)
    "CameraAngle",
    "CameraComposition",
    "CameraLens",
    "CameraSize",
    # Phrase dicts for camera enums
    "CAMERA_ANGLE_PHRASES",
    "CAMERA_COMPOSITION_PHRASES",
    "CAMERA_LENS_PHRASES",
    "CAMERA_SIZE_PHRASES",
    # New photography enums
    "Aperture",
    "ColorGrade",
    "ExposureStyle",
    "FilmStock",
    "LightingStyle",
    "NaturalLight",
    # Phrase dicts for photography enums
    "APERTURE_PHRASES",
    "COLOR_GRADE_PHRASES",
    "EXPOSURE_STYLE_PHRASES",
    "FILM_STOCK_PHRASES",
    "LIGHTING_STYLE_PHRASES",
    "NATURAL_LIGHT_PHRASES",
    # New illustration enums
    "Medium",
    "RenderingStyle",
    # Phrase dicts for illustration enums
    "MEDIUM_PHRASES",
    "RENDERING_STYLE_PHRASES",
]
