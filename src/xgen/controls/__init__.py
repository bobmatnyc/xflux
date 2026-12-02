"""Shared visual-style controls for xgen image and video generation.

Why: Provides a single, importable location for all generation-control enums,
     the GenerationControls model, and the controls-to-prompt assembler, so
     both the project storyboard pipeline and the general generation path share
     one source of truth with no duplication.
What: Re-exports all public names from _enums, _models, and _assembler.
     The four camera enums (CameraSize, CameraAngle, CameraComposition, CameraLens)
     are defined here (moved from xgen.project.schema, which re-imports them for
     backward compatibility). New enums (Aperture, LightingStyle, NaturalLight,
     ExposureStyle, ColorGrade, FilmStock, Medium, RenderingStyle) are also here.
Test: from xgen.controls import CameraSize, GenerationControls, assemble_controls_fragment.
     Verify CameraSize is the same object as xgen.project.schema.CameraSize.
"""

from __future__ import annotations

from xgen.controls._assembler import assemble_controls_fragment, merge_prompt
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
from xgen.controls._models import GenerationControls

__all__ = [
    # Camera enums (single definition; re-exported from xgen.project.schema)
    "CameraAngle",
    "CameraComposition",
    "CameraLens",
    "CameraSize",
    # Camera phrase dicts
    "CAMERA_ANGLE_PHRASES",
    "CAMERA_COMPOSITION_PHRASES",
    "CAMERA_LENS_PHRASES",
    "CAMERA_SIZE_PHRASES",
    # Photography enums
    "Aperture",
    "ColorGrade",
    "ExposureStyle",
    "FilmStock",
    "LightingStyle",
    "NaturalLight",
    # Photography phrase dicts
    "APERTURE_PHRASES",
    "COLOR_GRADE_PHRASES",
    "EXPOSURE_STYLE_PHRASES",
    "FILM_STOCK_PHRASES",
    "LIGHTING_STYLE_PHRASES",
    "NATURAL_LIGHT_PHRASES",
    # Illustration enums
    "Medium",
    "RenderingStyle",
    # Illustration phrase dicts
    "MEDIUM_PHRASES",
    "RENDERING_STYLE_PHRASES",
    # Model
    "GenerationControls",
    # Assembler functions
    "assemble_controls_fragment",
    "merge_prompt",
]
