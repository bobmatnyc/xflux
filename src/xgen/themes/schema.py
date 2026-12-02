"""Pydantic models for xgen theme definitions.

Why: Centralises all theme schema in one typed module so loader, CLI, and
     tests share a single source of truth. Pure data — no I/O, no MLX imports.
What: Defines ThemeSpec (the full theme schema) and ResolvedTheme (ThemeSpec
     with all asset paths resolved to absolute Paths). Validators enforce the
     "must do something" rule, lora length agreement, and redux_strength range.
Test: ThemeSpec with no style fields → ValidationError. ThemeSpec with
     style_prompt_fragment="noir" → ok. lora_paths=["a.safetensors"] with
     lora_scales=[] → ValidationError. redux_strength=1.5 → ValidationError.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class ThemeSpec(BaseModel):
    """A named, reusable style bundle resolved at generate time.

    Why: Encapsulates style choices (prompt fragment, LoRAs, Redux refs, model
         overrides) into a shareable YAML file so styles are consistent across
         projects and easily shared.
    What: Holds all theme fields. Validators enforce: at least one of
         style_prompt_fragment, lora_paths, or redux_reference_images must be
         non-empty; lora_paths and lora_scales must have equal length;
         redux_strength must be in [0.0, 1.0] when provided.
    Test: Valid theme with only style_prompt_fragment → ok. Theme with none
         of the three style fields → ValidationError. lora mismatch → error.
         redux_strength=1.5 → ValidationError.
    """

    name: str = Field(..., min_length=1, description="Theme name (should match directory name)")
    description: str = ""
    # Model / generation overrides (applied only when user did NOT set them explicitly)
    model: str | None = Field(default=None, description="Base model override")
    steps: int | None = Field(default=None, gt=0, description="Inference steps override")
    guidance: float | None = Field(default=None, gt=0.0, description="Guidance scale override")
    # Style content
    style_prompt_fragment: str = Field(
        default="",
        description="Appended to user prompt at generate time",
    )
    negative_prompt_fragment: str = Field(
        default="",
        description="Appended to negative_prompt when supported",
    )
    # LoRA paths are relative to the theme directory; resolved to absolute on load
    lora_paths: list[str] = Field(default_factory=list)
    lora_scales: list[float] = Field(default_factory=list)
    # Redux reference images are relative to the theme directory
    redux_reference_images: list[str] = Field(default_factory=list)
    redux_strength: float | None = Field(
        default=None,
        description="Redux embedding strength 0.0–1.0",
    )

    @model_validator(mode="after")
    def _validate_theme(self) -> ThemeSpec:
        """Enforce structural integrity of the theme.

        Why: A theme that does nothing (no style, no LoRAs, no Redux refs)
             is a configuration mistake that should be caught early.
        What: Checks three rules: (1) at least one of style_prompt_fragment,
             lora_paths, redux_reference_images is non-empty; (2) lora_paths
             and lora_scales have equal length; (3) redux_strength is in
             [0.0, 1.0] when provided.
        Test: All three empty → ValidationError with "must do something".
             lora mismatch → ValidationError. Bad range → ValidationError.
        """
        has_style = bool(self.style_prompt_fragment.strip())
        has_loras = bool(self.lora_paths)
        has_redux = bool(self.redux_reference_images)
        if not (has_style or has_loras or has_redux):
            raise ValueError(
                f"Theme {self.name!r} must do something: at least one of "
                "style_prompt_fragment, lora_paths, or redux_reference_images must be set."
            )
        if len(self.lora_paths) != len(self.lora_scales):
            raise ValueError(
                f"Theme {self.name!r}: lora_paths ({len(self.lora_paths)}) and "
                f"lora_scales ({len(self.lora_scales)}) must have equal length."
            )
        if self.redux_strength is not None and not (0.0 <= self.redux_strength <= 1.0):
            raise ValueError(
                f"Theme {self.name!r}: redux_strength must be between 0.0 and 1.0, "
                f"got {self.redux_strength}"
            )
        return self


class ResolvedTheme(BaseModel):
    """A fully loaded theme with all asset paths resolved to absolute Paths.

    Why: Separates the raw YAML spec (relative paths) from the runtime view
         (absolute paths ready to pass to GenerationRequest) so callers never
         have to compute path resolution themselves.
    What: All string paths from ThemeSpec are converted to absolute Path objects
         pointing to the actual files on disk. source_dir is the theme directory.
    Test: Load a theme from a temp dir; assert all lora_paths are absolute.
         Assert source_dir == the theme directory Path.
    """

    spec: ThemeSpec
    source_dir: Path
    source_root: str = Field(
        description="'project' or 'global' — which search root this theme came from"
    )
    # Resolved absolute paths (ready to pass to GenerationRequest)
    lora_paths: list[Path] = Field(default_factory=list)
    redux_reference_images: list[Path] = Field(default_factory=list)


__all__ = ["ResolvedTheme", "ThemeSpec"]
