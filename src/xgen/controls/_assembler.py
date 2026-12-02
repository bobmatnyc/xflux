"""Controls-to-prompt assembler: converts GenerationControls to a prompt fragment.

Why: Encapsulates the mapping from structured controls to prompt text so the
     generation pipeline only needs to call one pure function. Keeping this as
     a separate module makes it independently testable and offline-safe (no MLX,
     no model loading).
What: assemble_controls_fragment(controls) renders every set field into an ordered,
     comma-joined prompt fragment. merge_prompt(base, controls) appends the fragment
     to a base prompt with correct spacing and punctuation. Both functions are
     deterministic: the same controls always produce the same string.
Test: assemble_controls_fragment(GenerationControls()) == "".
     assemble_controls_fragment(GenerationControls(shot_size=CameraSize.WS)) == "wide shot".
     merge_prompt("fox in snow", GenerationControls(shot_size=CameraSize.WS))
         == "fox in snow, wide shot".
     merge_prompt("", GenerationControls(shot_size=CameraSize.WS)) == "wide shot".
     merge_prompt("fox", GenerationControls()) == "fox".
"""

from __future__ import annotations

from xgen.controls._enums import (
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
)
from xgen.controls._models import GenerationControls

# Depth-of-field literal → prompt phrase (inline dict; not a StrEnum)
_DOF_PHRASES: dict[str, str] = {
    "shallow": "shallow depth of field",
    "deep": "deep focus",
}


def assemble_controls_fragment(controls: GenerationControls) -> str:
    """Render set GenerationControls fields into an ordered prompt fragment.

    Why: Provides a single, deterministic entry point so every caller gets
         identical prompt text for the same control values, regardless of which
         persona or code path constructed the GenerationControls object.
    What: Iterates over the 16 possible fields in fixed order, appending the
         mapped phrase for each non-None field. Returns "" for empty controls.
         Field ordering (documented in docs/design/structured-controls.md):
           1. shot_size         (CameraSize phrase)
           2. camera_angle      (CameraAngle phrase)
           3. composition       (CameraComposition phrase)
           4. lens              (CameraLens phrase)
           5. focal_length_mm   ("{N}mm focal length")
           6. aperture          (Aperture phrase)
           7. depth_of_field    ("shallow depth of field" | "deep focus")
           8. bokeh             ("bokeh background blur")
           9. medium            (Medium phrase)
          10. rendering_style   (RenderingStyle phrase)
          11. lighting_style    (LightingStyle phrase)
          12. natural_light     (NaturalLight phrase)
          13. exposure_style    (ExposureStyle phrase)
          14. color_grade       (ColorGrade phrase)
          15. film_stock        (FilmStock phrase)
          16. color_palette     (verbatim free-form string)
    Test: See module docstring examples. Run tests/test_controls.py for full coverage.
    """
    if controls.is_empty():
        return ""

    parts: list[str] = []

    # 1. Shot size
    if controls.shot_size is not None:
        parts.append(CAMERA_SIZE_PHRASES[controls.shot_size])

    # 2. Camera angle
    if controls.camera_angle is not None:
        parts.append(CAMERA_ANGLE_PHRASES[controls.camera_angle])

    # 3. Composition
    if controls.composition is not None:
        parts.append(CAMERA_COMPOSITION_PHRASES[controls.composition])

    # 4. Lens family
    if controls.lens is not None:
        parts.append(CAMERA_LENS_PHRASES[controls.lens])

    # 5. Explicit focal length (mm)
    if controls.focal_length_mm is not None:
        parts.append(f"{controls.focal_length_mm}mm focal length")

    # 6. Aperture f-stop
    if controls.aperture is not None:
        parts.append(APERTURE_PHRASES[controls.aperture])

    # 7. Depth of field
    if controls.depth_of_field is not None:
        parts.append(_DOF_PHRASES[controls.depth_of_field])

    # 8. Bokeh
    if controls.bokeh is True:
        parts.append("bokeh background blur")

    # 9. Illustration medium
    if controls.medium is not None:
        parts.append(MEDIUM_PHRASES[controls.medium])

    # 10. Rendering style
    if controls.rendering_style is not None:
        parts.append(RENDERING_STYLE_PHRASES[controls.rendering_style])

    # 11. Studio lighting
    if controls.lighting_style is not None:
        parts.append(LIGHTING_STYLE_PHRASES[controls.lighting_style])

    # 12. Natural light
    if controls.natural_light is not None:
        parts.append(NATURAL_LIGHT_PHRASES[controls.natural_light])

    # 13. Exposure style
    if controls.exposure_style is not None:
        parts.append(EXPOSURE_STYLE_PHRASES[controls.exposure_style])

    # 14. Colour grade
    if controls.color_grade is not None:
        parts.append(COLOR_GRADE_PHRASES[controls.color_grade])

    # 15. Film stock
    if controls.film_stock is not None:
        parts.append(FILM_STOCK_PHRASES[controls.film_stock])

    # 16. Free-form colour palette (passed verbatim)
    if controls.color_palette is not None:
        palette = controls.color_palette.strip()
        if palette:
            parts.append(palette)

    return ", ".join(parts)


def merge_prompt(base_prompt: str, controls: GenerationControls) -> str:
    """Append a controls fragment to a base prompt with correct punctuation.

    Why: Centralises the join logic so all callers use the same spacing and
         punctuation rules regardless of whether the base or fragment is empty.
    What: Calls assemble_controls_fragment, then joins with ", " when both are
         non-empty; returns whichever part is non-empty when the other is empty;
         returns "" when both are empty.

    PRECONDITION: base_prompt MUST be plain text — NOT an already-formatted
    ideogram JSON string. Appending ", wide shot" to an ideogram JSON blob
    would corrupt the JSON structure and break the ideogram formatter.
    For stage-2+ wiring: always call merge_prompt BEFORE format_prompt(prompt,
    "ideogram"). The correct order is:
        merged = merge_prompt(req.prompt, req.controls)
        formatted = format_prompt(merged, model_spec.prompt_style)

    Test: merge_prompt("fox in snow", GenerationControls(shot_size=CameraSize.WS))
             == "fox in snow, wide shot".
         merge_prompt("", GenerationControls(shot_size=CameraSize.WS)) == "wide shot".
         merge_prompt("fox in snow", GenerationControls()) == "fox in snow".
         merge_prompt("", GenerationControls()) == "".
    """
    fragment = assemble_controls_fragment(controls)
    base = base_prompt.strip()
    if base and fragment:
        return f"{base}, {fragment}"
    if base:
        return base
    return fragment


__all__ = ["assemble_controls_fragment", "merge_prompt"]
