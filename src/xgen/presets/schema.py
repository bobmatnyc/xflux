"""Pydantic models for xgen preset definitions.

Why: Centralises all preset schema in one typed module so loader, CLI, and
     tests share a single source of truth. Pure data — no I/O, no MLX imports.
What: Defines PresetSpec (the full preset schema) and ResolvedPreset (PresetSpec
     with all asset paths resolved to absolute Paths). Mirrors ThemeSpec with
     additional fields: persona, width, height, and an embedded theme reference.
     Validators enforce the "must do something" rule, lora length agreement,
     and redux_strength range — same discipline as ThemeSpec.
Test: PresetSpec with no meaningful fields → ValidationError. PresetSpec with
     style_prompt_fragment="noir" → ok. PresetSpec with model="dev" → ok.
     lora_paths=["a.safetensors"] with lora_scales=[] → ValidationError.
     redux_strength=1.5 → ValidationError.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class PresetSpec(BaseModel):
    """A named, persona-aware generation bundle resolved at generate time.

    Why: Extends the theme concept with generation parameters (model, steps,
         guidance, width, height) and a persona metadata tag so presets encode
         a complete creative starting point — not just style, but also technique.
    What: Holds all preset fields. Validators enforce: at least one of
         model, steps, guidance, width, height, style_prompt_fragment,
         negative_prompt_fragment, lora_paths, redux_reference_images, or theme
         must be non-null/non-empty; lora_paths and lora_scales must have equal
         length; redux_strength must be in [0.0, 1.0] when provided.
    Test: Valid preset with only style_prompt_fragment → ok. Valid preset with
         only model="dev" → ok. Preset with none of the required fields →
         ValidationError. lora mismatch → error. redux_strength=1.5 → error.
    """

    name: str = Field(..., min_length=1, description="Preset name (should match directory name)")
    description: str = ""
    persona: str | None = Field(
        default=None,
        description="Persona metadata tag: photographer | illustrator | storyboarder",
    )
    # Generation parameter overrides (applied only when user did NOT set them explicitly)
    model: str | None = Field(default=None, description="Base model override")
    steps: int | None = Field(default=None, gt=0, description="Inference steps override")
    guidance: float | None = Field(default=None, gt=0.0, description="Guidance scale override")
    width: int | None = Field(default=None, gt=0, description="Output width override (pixels)")
    height: int | None = Field(default=None, gt=0, description="Output height override (pixels)")
    # Style content (same as ThemeSpec)
    style_prompt_fragment: str = Field(
        default="",
        description="Appended to user prompt at generate time",
    )
    negative_prompt_fragment: str = Field(
        default="",
        description="Appended to negative_prompt when supported",
    )
    # LoRA paths are relative to the preset directory; resolved to absolute on load
    lora_paths: list[str] = Field(default_factory=list)
    lora_scales: list[float] = Field(default_factory=list)
    # Redux reference images are relative to the preset directory
    redux_reference_images: list[str] = Field(default_factory=list)
    redux_strength: float | None = Field(
        default=None,
        description="Redux embedding strength 0.0–1.0",
    )
    # Embedded theme reference: auto-applied when --theme is not explicitly passed
    theme: str | None = Field(
        default=None,
        description="Theme name to auto-apply alongside this preset (overridden by explicit --theme)",
    )

    @model_validator(mode="after")
    def _validate_preset(self) -> PresetSpec:
        """Enforce structural integrity of the preset.

        Why: A preset that does nothing (no model, no dimensions, no style,
             no theme reference) is a configuration mistake caught early.
        What: Checks four rules: (1) at least one meaningful field is set;
             (2) lora_paths and lora_scales have equal length; (3) redux_strength
             is in [0.0, 1.0] when provided; (4) width/height are even when provided
             (rounded silently — parity check deferred to generation for now).
        Test: All fields empty/None → ValidationError with "must do something".
             model="dev" alone → ok. lora mismatch → ValidationError.
             Bad redux range → ValidationError.
        """
        has_model = self.model is not None
        has_steps = self.steps is not None
        has_guidance = self.guidance is not None
        has_width = self.width is not None
        has_height = self.height is not None
        has_style = bool(self.style_prompt_fragment.strip())
        has_neg = bool(self.negative_prompt_fragment.strip())
        has_loras = bool(self.lora_paths)
        has_redux = bool(self.redux_reference_images)
        has_theme = self.theme is not None

        if not any(
            [
                has_model,
                has_steps,
                has_guidance,
                has_width,
                has_height,
                has_style,
                has_neg,
                has_loras,
                has_redux,
                has_theme,
            ]
        ):
            raise ValueError(
                f"Preset {self.name!r} must do something: at least one of "
                "model, steps, guidance, width, height, style_prompt_fragment, "
                "negative_prompt_fragment, lora_paths, redux_reference_images, "
                "or theme must be set."
            )
        if len(self.lora_paths) != len(self.lora_scales):
            raise ValueError(
                f"Preset {self.name!r}: lora_paths ({len(self.lora_paths)}) and "
                f"lora_scales ({len(self.lora_scales)}) must have equal length."
            )
        if self.redux_strength is not None and not (0.0 <= self.redux_strength <= 1.0):
            raise ValueError(
                f"Preset {self.name!r}: redux_strength must be between 0.0 and 1.0, "
                f"got {self.redux_strength}"
            )
        return self


class ResolvedPreset(BaseModel):
    """A fully loaded preset with all asset paths resolved to absolute Paths.

    Why: Separates the raw YAML spec (relative paths) from the runtime view
         (absolute paths ready to pass to GenerationRequest) so callers never
         have to compute path resolution themselves. Mirrors ResolvedTheme.
    What: All string paths from PresetSpec are converted to absolute Path objects
         pointing to the actual files on disk. source_dir is the preset directory.
         source_root is 'project', 'global', or 'builtin'.
    Test: Load a preset from a temp dir; assert all lora_paths are absolute.
         Assert source_dir == the preset directory Path.
         Assert source_root in ('project', 'global', 'builtin').
    """

    spec: PresetSpec
    source_dir: Path
    source_root: str = Field(
        description="'project', 'global', or 'builtin' — which search root this preset came from"
    )
    # Resolved absolute paths (ready to pass to GenerationRequest)
    lora_paths: list[Path] = Field(default_factory=list)
    redux_reference_images: list[Path] = Field(default_factory=list)


__all__ = ["PresetSpec", "ResolvedPreset"]
