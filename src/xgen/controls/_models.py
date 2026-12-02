"""GenerationControls — all-optional structured controls model.

Why: Provides a single typed container for every visual-style knob that can be
     attached to a generation request in later stages. Keeping it separate from
     GenerationRequest lets stage 1 be entirely self-contained and testable.
What: A Pydantic v2 BaseModel with all fields optional (default None). Covers
     camera/framing, photographer lighting/tone, and illustrator medium/rendering.
     Also provides is_empty() to allow fast short-circuit in the assembler.
Test: GenerationControls() has all fields None; is_empty() returns True.
     GenerationControls(shot_size=CameraSize.WS).is_empty() returns False.
     GenerationControls(focal_length_mm=7) raises ValidationError (below 8mm).
     GenerationControls(focal_length_mm=1201) raises ValidationError (above 1200mm).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from xgen.controls._enums import (
    Aperture,
    CameraAngle,
    CameraComposition,
    CameraLens,
    CameraSize,
    ColorGrade,
    ExposureStyle,
    FilmStock,
    LightingStyle,
    Medium,
    NaturalLight,
    RenderingStyle,
)


class GenerationControls(BaseModel):
    """All-optional structured visual-style controls for a generation request.

    Why: Centralises every visual-style knob in one typed, optional container so
         stage-2+ wiring only needs to attach one field to GenerationRequest and
         call assemble_controls_fragment to extend the prompt.
    What: Sixteen optional fields across three groups:
         (1) Camera/framing — shot_size through bokeh.
         (2) Lighting/tone — lighting_style through film_stock.
         (3) Illustration — medium, rendering_style, color_palette.
         All fields default to None (i.e. not set). The free-text prompt works
         unchanged when GenerationControls is empty or absent.
         extra="forbid" ensures typo'd field names (e.g. shot_siz=...) raise
         ValidationError immediately rather than being silently dropped.
    Test: See module docstring. Instantiate with various field combinations and
         call is_empty(); assert correct boolean result.
         GenerationControls(shot_siz=CameraSize.WS) must raise ValidationError.
    """

    model_config = ConfigDict(extra="forbid")

    # ------------------------------------------------------------------
    # Camera / framing
    # ------------------------------------------------------------------

    shot_size: CameraSize | None = Field(
        default=None, description="Shot size from extreme wide to extreme close-up"
    )
    camera_angle: CameraAngle | None = Field(
        default=None, description="Camera angle (eye level, low, high, dutch, etc.)"
    )
    composition: CameraComposition | None = Field(
        default=None, description="Compositional rule for framing (rule of thirds, centered, etc.)"
    )
    lens: CameraLens | None = Field(
        default=None, description="Lens focal-length family (ultrawide, wide, normal, etc.)"
    )
    focal_length_mm: int | None = Field(
        default=None,
        ge=8,
        le=1200,
        description="Explicit focal length in mm (8–1200); overrides lens family hint",
    )
    aperture: Aperture | None = Field(
        default=None, description="F-stop aperture value (controls depth of field)"
    )
    depth_of_field: Literal["shallow", "deep"] | None = Field(
        default=None, description="Depth-of-field intent: shallow or deep"
    )
    bokeh: bool | None = Field(
        default=None, description="When True, requests bokeh background blur"
    )

    # ------------------------------------------------------------------
    # Lighting / tone  (photographer persona)
    # ------------------------------------------------------------------

    lighting_style: LightingStyle | None = Field(
        default=None,
        description="Studio lighting setup (three_point, rembrandt, butterfly, etc.)",
    )
    natural_light: NaturalLight | None = Field(
        default=None,
        description="Outdoor or window light condition (golden_hour_backlight, etc.)",
    )
    exposure_style: ExposureStyle | None = Field(
        default=None, description="Tonal-range intent (high_key, soft_matte, silhouette, etc.)"
    )
    color_grade: ColorGrade | None = Field(
        default=None, description="Post-processing colour grade look (teal_orange, warm, etc.)"
    )
    film_stock: FilmStock | None = Field(
        default=None, description="Analogue film emulation (kodak_portra_400, etc.)"
    )

    # ------------------------------------------------------------------
    # Illustration  (illustrator persona)
    # ------------------------------------------------------------------

    medium: Medium | None = Field(
        default=None,
        description="Illustration medium (watercolor, oil, ink, etc.)",
    )
    rendering_style: RenderingStyle | None = Field(
        default=None,
        description="Rendering / shading technique (painterly, cel_shaded, flat, etc.)",
    )
    color_palette: str | None = Field(
        default=None,
        description=(
            "Free-form colour palette description or hex list "
            "(e.g. 'muted earth tones' or '#8B0000, #A0522D'). "
            "Passed verbatim into the prompt fragment."
        ),
    )

    def is_empty(self) -> bool:
        """Return True when every field is None (no controls have been set).

        Why: Allows the assembler and later-stage wiring to fast-exit when no
             controls are set, avoiding unnecessary string processing. Using
             model_dump() instead of a 16-way AND chain means new fields added
             in stage 2+ are automatically covered without touching this method.
        What: Serialises all field values via model_dump() and checks every value
             is None. Non-None values (including bokeh=False) correctly cause
             is_empty() to return False.
        Test: GenerationControls().is_empty() == True.
             GenerationControls(shot_size=CameraSize.WS).is_empty() == False.
             GenerationControls(bokeh=False).is_empty() == False.
        """
        return all(v is None for v in self.model_dump().values())


__all__ = ["GenerationControls"]
