"""Pydantic models for xgen style-template definitions.

Why: Centralises the style-template schema in one typed module so loader,
     API, CLI, and tests share a single source of truth. Pure data — no I/O,
     no MLX imports. Mirrors xgen.presets.schema's structure and discipline.
What: Defines StyleTemplateSpec (the full template schema) and
     ResolvedStyleTemplate (StyleTemplateSpec with asset paths resolved to
     absolute Paths). A style template is a required text instruction (the
     FLUX Kontext prompt) plus model/params, and an OPTIONAL reference image
     (used today as a preview thumbnail; reserved as a future style
     exemplar). Validators enforce: instruction is non-empty after
     stripping whitespace, and reference_thumbnail/example_image are never
     absolute paths (they are resolved relative to the template directory
     by the loader).
Test: StyleTemplateSpec with instruction="draw it as ink art" -> ok.
     StyleTemplateSpec with instruction="   " -> ValidationError ("must do
     something"). reference_thumbnail="/abs/path.png" -> ValidationError.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator


class StyleTemplateSpec(BaseModel):
    """A named, reusable image-to-image stylization bundle.

    Why: Bundles a FLUX Kontext instruction with its tuned model/params so a
         style can be applied by name instead of re-typing a long prompt and
         re-tuning guidance/steps every time.
    What: instruction is the required Kontext prompt (an imperative
         instruction, e.g. "Redraw this photo as ..."). model defaults to
         "dev-kontext" — the instruction-edit backbone this feature is built
         on — but is left as a plain string (not validated against
         MODEL_REGISTRY here) so this module stays offline-safe; the loader
         validates it at load time, mirroring PresetSpec/loader. steps and
         guidance are optional overrides of GenerationRequest's own defaults
         (None = fall back to GenerationRequest's field defaults, NOT the
         model registry's — mirrors xgen.develop.removal.apply_removal,
         which never resolves against MODEL_REGISTRY either).
         image_strength is reserved for a future partial-denoise knob (not
         yet wired into apply_style) — kept in the schema now so templates
         written today do not need a breaking migration later.
         target_long_edge is the desired render-canvas long-edge in pixels
         (256-2048 when set); None means "no template preference" and defers
         to apply_style's own precedence chain (call override -> template ->
         built-in default of 1024). This is the knob that fixes dev-kontext
         rendering small sources at their own (too-small) native resolution.
         reference_thumbnail is an optional relative path to a preview image
         (e.g. a before/after sample) shown in a gallery UI. example_image is
         reserved for a future style-exemplar reference (not yet consumed by
         apply_style). Both are relative to the template directory; the
         loader resolves them to absolute Paths and rejects absolute paths
         in the YAML.
    Test: A spec with only instruction set is valid. instruction="" or
         whitespace-only raises ValidationError ("must do something").
         image_strength=1.5 raises ValidationError. target_long_edge=100 or
         target_long_edge=4000 raises ValidationError (outside [256, 2048]);
         target_long_edge=1024 is accepted. reference_thumbnail accepts a
         relative string; absolute paths are rejected by the model_validator.
    """

    name: str = Field(..., min_length=1, description="Template name (should match directory name)")
    description: str = ""
    instruction: str = Field(
        ...,
        min_length=3,
        description="The FLUX Kontext instruction — this IS the generation prompt",
    )
    model: str = Field(default="dev-kontext", description="Base model (validated by the loader)")
    steps: int | None = Field(default=None, gt=0, description="Inference steps override")
    guidance: float | None = Field(default=None, gt=0.0, description="Guidance scale override")
    image_strength: float | None = Field(
        default=None, description="Reserved for a future partial-denoise knob (not yet used)"
    )
    target_long_edge: int | None = Field(
        default=None,
        ge=256,
        le=2048,
        description=(
            "Desired long-edge (px) of the render canvas. None = fall back to a "
            "per-call --long-edge/target_long_edge override when given, else the "
            "built-in default of 1024. dev-kontext preserves the SOURCE canvas, so "
            "a small source with no target_long_edge would otherwise render at its "
            "own (too-small) size — see xgen.styles.apply.DEFAULT_TARGET_LONG_EDGE."
        ),
    )
    reference_thumbnail: str | None = Field(
        default=None, description="Relative path to an optional preview thumbnail image"
    )
    example_image: str | None = Field(
        default=None, description="Reserved: relative path to a future style-exemplar image"
    )
    tags: list[str] = Field(default_factory=list)

    @field_validator("image_strength")
    @classmethod
    def _validate_image_strength(cls, v: float | None) -> float | None:
        """Validate image_strength is in [0.0, 1.0] when provided.

        Why: Mirrors GenerationRequest._validate_image_strength — every
             other "strength" knob in the codebase (redux_strength,
             controlnet_strength, image_strength) is range-checked at
             schema-construction time rather than left to fail deep inside
             mflux; keeping this reserved field consistent now avoids a
             silent gap once it is wired into apply_style.
        What: Returns v unchanged when None; raises ValueError when v < 0 or
             v > 1.
        Test: image_strength=0.5 is accepted; image_strength=-0.1 and
             image_strength=1.1 each raise ValidationError.
        """
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"image_strength must be between 0.0 and 1.0, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_style_template(self) -> StyleTemplateSpec:
        """Enforce structural integrity of the style template.

        Why: A template whose instruction is blank (or whitespace-only —
             which passes pydantic's min_length=3 char count but does
             nothing useful) is a configuration mistake caught early, same
             discipline as PresetSpec's "must do something" rule. Asset
             paths must stay scoped to the template directory.
        What: Raises ValueError when instruction.strip() is empty, or when
             reference_thumbnail/example_image is an absolute path.
        Test: instruction="   " -> ValidationError with "must do something".
             reference_thumbnail="/etc/passwd" -> ValidationError with
             "absolute".
        """
        if not self.instruction.strip():
            raise ValueError(
                f"Style template {self.name!r} must do something: instruction must be "
                "a non-empty, non-whitespace string."
            )
        for _field_name, _value in (
            ("reference_thumbnail", self.reference_thumbnail),
            ("example_image", self.example_image),
        ):
            if _value is not None and Path(_value).is_absolute():
                raise ValueError(
                    f"Style template {self.name!r}: {_field_name} {_value!r} must be "
                    "relative to the template directory; absolute paths are not allowed."
                )
        return self


class ResolvedStyleTemplate(BaseModel):
    """A fully loaded style template with asset paths resolved to absolute Paths.

    Why: Separates the raw YAML spec (relative paths) from the runtime view
         (absolute paths ready to use) so callers never have to compute path
         resolution themselves. Mirrors ResolvedPreset.
    What: source_dir is the template directory. source_root is 'project',
         'global', or 'builtin'. reference_thumbnail/example_image are the
         resolved absolute paths (None when the spec did not set them).
    Test: Load a template from a temp dir with a reference_thumbnail; assert
         it resolves to an absolute Path under source_dir.
    """

    spec: StyleTemplateSpec
    source_dir: Path
    source_root: str = Field(
        description="'project', 'global', or 'builtin' — which search root this template came from"
    )
    reference_thumbnail: Path | None = None
    example_image: Path | None = None


__all__ = ["ResolvedStyleTemplate", "StyleTemplateSpec"]
