"""Pydantic models for the xgen project manifest (xgen-project.yaml).

Why: Centralises all manifest schema definitions so loader, resolver, and
     tests share a single typed source of truth. Pure data — no I/O, no
     heavy imports — so tests and validate/plan/status run without a GPU.
What: Defines VideoDefaults, ProjectDefaults, Character (with variants),
     Scene, ShotOverrides, Shot (with CameraSpec/keyframes/motion),
     OutputConfig, PreviewConfig, ProjectConfig, and ProjectManifest with
     pydantic v2 validators for structural constraints (version, positive
     dimensions, ref_strength range). Cross-reference semantic checks
     (scene/character references, file existence) are left for the validate
     command to produce precise error codes.
Test: Instantiate ProjectManifest with a minimal valid payload; assert it parses
     without error. Instantiate with version=2; assert ValidationError.
     Instantiate Character with ref_strength=1.5; assert ValidationError.
     Instantiate Shot with frames=-1; assert ValidationError.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

# Camera enums are defined in xgen.controls._enums (shared with GenerationControls).
# They are re-imported here so all existing code that does
#   from xgen.project.schema import CameraSize, CameraAngle, ...
# continues to work without modification, and there is exactly ONE definition
# of each enum in the codebase.
from xgen.controls._enums import (
    CameraAngle,
    CameraComposition,
    CameraLens,
    CameraSize,
)

# ---------------------------------------------------------------------------
# Camera enums (A2 in the cinematography design doc)
# (definitions moved to xgen.controls._enums; re-exported above)
# ---------------------------------------------------------------------------


class CameraMoveType(StrEnum):
    """Camera movement type vocabulary.

    Why: Typed enum prevents typos and allows render_camera() to map moves to
         Ken-Burns transforms or Wan motion-cue prompts deterministically.
    What: Covers all documented move types; orbit/arc/crane-rotate forced to Wan.
    Test: CameraMoveType("push_in") == CameraMoveType.push_in.
    """

    static = "static"
    pan = "pan"
    tilt = "tilt"
    dolly = "dolly"
    push_in = "push_in"
    pull_out = "pull_out"
    truck = "truck"
    track = "track"
    pedestal = "pedestal"
    zoom = "zoom"
    crane = "crane"
    jib = "jib"
    orbit = "orbit"
    arc = "arc"
    handheld = "handheld"
    steadicam = "steadicam"


class CameraSpeed(StrEnum):
    """Camera move speed / easing class.

    Why: Speed maps to ffmpeg easing curves in the Ken-Burns tier and to Wan
         motion-cue prompt adverbs.
    What: slow=ease-in-out, medium=linear, fast=ease-out.
    Test: CameraSpeed("slow") == CameraSpeed.slow.
    """

    slow = "slow"
    medium = "medium"
    fast = "fast"


class MotionMethod(StrEnum):
    """Per-shot motion synthesis method.

    Why: Decouples the choice of motion tier from the still-render pipeline;
         lets plan/status report cost class (tween_cheap vs wan_expensive).
    What: none=still only, kenburns=2.5-D camera move (ffmpeg, no model),
         interpolate=optical-flow A→B (ffmpeg, no model), wan=Wan I2V (generative).
    Test: MotionMethod("kenburns") == MotionMethod.kenburns.
    """

    none = "none"
    kenburns = "kenburns"
    interpolate = "interpolate"
    wan = "wan"


class CharacterVariantKind(StrEnum):
    """Semantic category for a character variant.

    Why: Kind labels help agents pick the right variant for a scene context
         (wardrobe for different costumes, mood for emotional arcs, etc.).
    What: Documented categories from the design spec (B2).
    Test: CharacterVariantKind("wardrobe") == CharacterVariantKind.wardrobe.
    """

    wardrobe = "wardrobe"
    age = "age"
    mood = "mood"
    injury = "injury"
    lighting = "lighting"
    other = "other"


# ---------------------------------------------------------------------------
# Camera sub-models
# ---------------------------------------------------------------------------


class CameraMove(BaseModel):
    """A single camera movement with type, direction, magnitude, and speed.

    Why: Typed move spec so render_camera() can compute Ken-Burns transforms
         and Wan motion-cue prompts deterministically from the same data.
    What: type is the move family (pan/tilt/dolly…); direction is optional
         movement direction (left/right/in/out/up/down); magnitude is 0..1
         (or small/medium/large string shorthand); speed is the easing class.
    Test: CameraMove(type="push_in", direction="in", magnitude=0.5, speed="slow");
         assert .type == "push_in". Omit optional fields; assert defaults.
    """

    type: CameraMoveType = CameraMoveType.static
    direction: str | None = Field(default=None, description="left|right|in|out|up|down")
    magnitude: float | str | None = Field(
        default=None,
        description="0..1 normalized travel, or 'small'|'medium'|'large'",
    )
    speed: CameraSpeed = CameraSpeed.medium

    @field_validator("magnitude", mode="before")
    @classmethod
    def _normalise_magnitude(cls, v: object) -> float | str | None:
        """Coerce string magnitude shortcuts to floats.

        Why: Allows "small"|"medium"|"large" as human-friendly shortcuts.
        What: Maps small→0.25, medium→0.5, large→0.85; passes floats through.
        Test: CameraMove(magnitude="small").magnitude == 0.25.
        """
        if v == "small":
            return 0.25
        if v == "medium":
            return 0.5
        if v == "large":
            return 0.85
        if isinstance(v, (float, str, type(None))):
            return v
        return float(v)  # type: ignore[arg-type]


class CameraSpec(BaseModel):
    """Structured cinematic camera specification for a shot.

    Why: Replaces free-text camera: strings with a structured, agent-friendly
         object that maps deterministically to still-prompt fragments and
         motion parameters. Old string form is preserved as camera.notes.
    What: Covers shot SIZE, ANGLE, COMPOSITION (+ headroom/lead_room),
         LENS (+ focal_mm, dof, bokeh), and MOVE (single or list).
         render_camera() converts this to (prompt_fragment, transform_params).
    Test: CameraSpec(size="WS", angle="low"); assert .size == CameraSize.WS.
         CameraSpec(); assert .size == CameraSize.MS (default).
         CameraSpec(move={"type": "push_in", "magnitude": 0.6}); assert move is CameraMove.
    """

    size: CameraSize = CameraSize.MS
    angle: CameraAngle = CameraAngle.eye_level
    dutch_deg: float = Field(
        default=0.0, description="Roll angle in degrees (meaningful for angle=dutch)"
    )
    composition: CameraComposition = CameraComposition.rule_of_thirds
    headroom: str = Field(default="normal", description="tight|normal|loose")
    lead_room: str = Field(default="none", description="none|left|right|up|down (look/nose room)")
    lens: CameraLens | None = None
    focal_mm: int | None = Field(default=None, description="Explicit focal length (mm)")
    dof: str | None = Field(default=None, description="shallow|deep")
    bokeh: bool = False
    move: CameraMove | list[CameraMove] | None = None
    notes: str = Field(default="", description="Free-text camera notes (appended verbatim)")

    @model_validator(mode="after")
    def _apply_bokeh_implies_shallow_dof(self) -> CameraSpec:
        """Enforce that bokeh=True implies dof=shallow.

        Why: Bokeh is by definition a shallow-depth-of-field effect; having
             both bokeh=True and dof=deep would be contradictory.
        What: When bokeh is True and dof is unset or deep, sets dof to shallow.
        Test: CameraSpec(bokeh=True).dof == "shallow".
        """
        if self.bokeh and self.dof != "shallow":
            object.__setattr__(self, "dof", "shallow")
        return self


# ---------------------------------------------------------------------------
# Keyframes and motion config
# ---------------------------------------------------------------------------


class Keyframe(BaseModel):
    """Start or end keyframe override bag for a shot.

    Why: Lets the agent specify how the shot should begin and end (pose,
         framing) without requiring two separate stills for kenburns mode.
    What: All fields are optional overrides; absent fields inherit from the
         shot's base config. camera overrides apply only at this keyframe.
    Test: Keyframe(pose="mid-stride"); assert .camera is None.
    """

    pose: str | None = None
    action: str | None = None
    camera: CameraSpec | None = None


class Keyframes(BaseModel):
    """Optional start/end development for a shot.

    Why: Structures the two-ended framing spec so kenburns/interpolate modes
         can derive the transform without a second model render.
    What: start describes the opening frame; end (if set) describes the
         closing frame. Semantics vary by motion.method (see design doc A4).
    Test: Keyframes(start=Keyframe(pose="walking")); assert .end is None.
    """

    start: Keyframe | None = None
    end: Keyframe | None = None


class MotionConfig(BaseModel):
    """Per-shot motion synthesis configuration.

    Why: Separates the motion-method choice from the camera spec so status
         can report cost class (tween_cheap vs wan_expensive) independently.
    What: method selects the synthesis tier; defaults to wan (existing behaviour).
    Test: MotionConfig(); assert .method == MotionMethod.wan.
         MotionConfig(method="kenburns"); assert .method == MotionMethod.kenburns.
    """

    method: MotionMethod = MotionMethod.wan


# ---------------------------------------------------------------------------
# Character variant
# ---------------------------------------------------------------------------


class CharacterVariant(BaseModel):
    """A named, versioned variant of a base character.

    Why: Allows characters to evolve (wardrobe, mood, injury) across a story
         while preserving continuity through ref-image anchoring. The approve
         workflow records seed + instruction so every variant is reproducible.
    What: description_delta overlays the base description (appended). refs
         overrides the base refs for this variant (approved anchor). Lineage
         fields (derived_from, derived_via, seed, instruction, approved_at)
         provide full reproducibility and a human-readable audit trail.
    Test: CharacterVariant(id="winter_coat", description_delta="wearing parka");
         assert .version == 1. Supply ref_strength=1.5; assert ValidationError.
    """

    id: str = Field(..., min_length=1)
    version: int = Field(default=1, ge=1)
    kind: CharacterVariantKind = CharacterVariantKind.other
    description_delta: str = ""
    refs: list[Path] = Field(default_factory=list)
    ref_strength: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Override of base ref_strength"
    )
    # Lineage / reproducibility
    derived_from: str = Field(
        default="base",
        description="'base' or another variant id (lineage chain)",
    )
    derived_via: str = Field(
        default="qwen-edit",
        description="qwen-edit | wan | i2i (generation method)",
    )
    seed: int | None = Field(default=None, ge=0)
    instruction: str | None = None
    approved_at: str | None = None  # ISO 8601 timestamp


# ---------------------------------------------------------------------------
# Output and preview config (Phase 1b)
# ---------------------------------------------------------------------------


class OutputConfig(BaseModel):
    """Output path segmentation: separates descriptors from binaries.

    Why: Descriptors (YAML, lock, JSON sidecars) are small, text, and
         version-controlled. Binaries (stills, clips, film) are large and
         gitignored but RELOCATABLE to a different drive (an external volume, etc.).
         Separating them keeps the project portable.
    What: descriptor_dir overrides where descriptor JSONs are written
         (default: project root). binary_dir overrides where stills/clips/
         film go (default: project root / "output"). The lockfile always
         records actual binary paths so descriptors stay portable.
    Test: OutputConfig(); assert .binary_dir is None (default).
         OutputConfig(binary_dir=Path("/ExampleModels/renders")); assert binary_dir set.
    """

    descriptor_dir: Path | None = Field(
        default=None,
        description="Dir for descriptor JSONs (default: project root)",
    )
    binary_dir: Path | None = Field(
        default=None,
        description="Dir for stills/clips/film (default: project root/output)",
    )


class PreviewConfig(BaseModel):
    """Preview-tier configuration for low-cost pre-flight renders.

    Why: Before spending compute on full-quality stills and Wan video, an
         agent can cheaply preview layout/framing at reduced resolution and
         step count to gate quality before the expensive render.
    What: scale is applied to the resolved shot dimensions to derive preview
         size (rounded to even). steps overrides inference steps for previews.
         model overrides the t2i model (default zimage-turbo = fastest).
    Test: PreviewConfig(); assert .scale == 0.5 and .steps == 4.
         PreviewConfig(scale=0.25); assert .scale == 0.25.
    """

    scale: float = Field(default=0.5, gt=0.0, le=1.0, description="Resolution scale factor")
    steps: int = Field(default=4, gt=0, description="Inference steps for preview tier")
    model: str = Field(default="zimage-turbo", description="t2i model for preview renders")
    width: int | None = Field(
        default=None,
        gt=0,
        description="Explicit preview width (overrides scale-derived width)",
    )
    height: int | None = Field(
        default=None,
        gt=0,
        description="Explicit preview height (overrides scale-derived height)",
    )


# ---------------------------------------------------------------------------
# Video defaults / overrides
# ---------------------------------------------------------------------------


class VideoDefaults(BaseModel):
    """Default video generation settings for the whole project.

    Why: Nested to keep the video knobs grouped and separately overridable.
    What: backend chooses mflux (keyframes) or wan (I2V); frames and fps
         apply to the assembled clip. All fields have sensible defaults.
    Test: VideoDefaults(); assert .backend == "mflux" and .frames == 16.
    """

    backend: str = "mflux"
    frames: int = Field(default=16, gt=0, description="Frame count (wan: 4n+1)")
    fps: int = Field(default=12, gt=0, description="Frames per second for assembled MP4")


class VideoOverrides(BaseModel):
    """Per-shot video overrides that shadow project VideoDefaults.

    Why: Lets individual shots use a different backend or frame count.
    What: All fields are optional (None = inherit from project defaults).
    Test: VideoOverrides(); assert all fields are None.
    """

    backend: str | None = None
    frames: int | None = Field(default=None, gt=0)
    fps: int | None = Field(default=None, gt=0)


# ---------------------------------------------------------------------------
# Project-level defaults
# ---------------------------------------------------------------------------


class ProjectDefaults(BaseModel):
    """Project-wide generation defaults inherited by every shot.

    Why: One place to set the preferred model, canvas size, and seed strategy
         so per-shot declarations stay minimal.
    What: model is the t2i model for stills; edit_model is used for
         reference-conditioned placement (qwen-edit). seed_base + shot_index
         * seed_step gives each shot a deterministic seed by default.
         output and preview hold the output-segmentation and preview-tier config.
    Test: ProjectDefaults(); assert .model == "zimage-turbo".
         assert .seed_base == 1000 and .seed_step == 100.
         assert .output == OutputConfig() and .preview == PreviewConfig().
    """

    model: str = "zimage-turbo"
    edit_model: str = "qwen-edit"
    width: int = Field(default=1152, gt=0)
    height: int = Field(default=1536, gt=0)
    seed_base: int = Field(default=1000, ge=0)
    seed_step: int = Field(default=100, ge=0)
    video: VideoDefaults = Field(default_factory=VideoDefaults)
    output: OutputConfig = Field(default_factory=OutputConfig)
    preview: PreviewConfig = Field(default_factory=PreviewConfig)


# ---------------------------------------------------------------------------
# Characters
# ---------------------------------------------------------------------------


class Character(BaseModel):
    """A recurring character with reference images for identity consistency.

    Why: Centralises identity info so every shot that includes this character
         can inherit the same refs + strength without repeating them. Variants
         allow the character to evolve (wardrobe, mood, injury) across a story.
    What: refs[0] is the primary identity anchor; additional refs provide
         supplemental views. ref_strength controls identity fidelity (0=free,
         1=locked). variants is an ordered list of named variant records; each
         carries its own description_delta, refs, and lineage.
    Test: Character(id="ada", refs=[Path("refs/ada.png")]); assert .ref_strength == 0.75.
         Character(id="x", ref_strength=1.5); assert ValidationError.
         Character(id="ada", variants=[CharacterVariant(id="winter_coat")]); assert ok.
    """

    id: str = Field(..., min_length=1, description="Stable unique identifier")
    name: str = ""
    description: str = ""
    refs: list[Path] = Field(
        default_factory=list, description="Reference images (first is primary)"
    )
    ref_strength: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Identity-preservation strength 0..1",
    )
    model: str | None = Field(default=None, description="Per-character t2i model override")
    seed: int | None = Field(default=None, ge=0, description="Fixed identity seed override")
    style_tokens: str | None = Field(
        default=None,
        description="Style tokens appended to every prompt for this character",
    )
    prompt_template: str | None = Field(
        default=None,
        description="Optional prompt template (str.format-style); see docs/manifest-reference.md",
    )
    variants: list[CharacterVariant] = Field(
        default_factory=list,
        description="Named variants (wardrobe, age, mood…) for this character",
    )


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------


class Scene(BaseModel):
    """A location/environment descriptor referenced by one or more shots.

    Why: Centralises environment details so shots in the same location share
         consistent setting, lighting, and style without repetition.
    What: style_ref is an optional anchor image for style conditioning (Wan sref
         equivalent); used in P2 rendering.
    Test: Scene(id="town_square", setting="snowy square"); assert .lighting == "".
    """

    id: str = Field(..., min_length=1)
    setting: str = ""
    lighting: str = ""
    composition: str = ""
    style: str = ""
    style_ref: Path | None = None


# ---------------------------------------------------------------------------
# Shot overrides and Shot
# ---------------------------------------------------------------------------


class ShotOverrides(BaseModel):
    """Per-shot overrides that take highest priority in the inheritance chain.

    Why: Individual shots can deviate from project/scene/character defaults
         (e.g. a close-up shot may need a portrait canvas rather than landscape).
    What: Every field is optional; non-None values shadow the inherited default.
    Test: ShotOverrides(); assert all fields are None.
         ShotOverrides(width=512, height=512); assert .width == 512.
    """

    model: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    seed: int | None = Field(default=None, ge=0)
    video: VideoOverrides | None = None


class Shot(BaseModel):
    """One ordered shot in the storyboard.

    Why: The fundamental unit of the pipeline — each shot resolves to one still
         and one video clip.
    What: scene and characters reference ids declared in the manifest. characters
         entries may use "id@variant" shorthand (e.g. "ada@winter_coat").
         camera may be a CameraSpec object or a legacy free-text string (stored
         as camera.notes for backward compat). keyframes declares optional
         start/end pose. motion declares the motion synthesis method.
         overrides shadow inherited defaults. continuity_from names a prior
         shot whose still is used as the img2img base for temporal cohesion.
    Test: Shot(id="s01", scene="town_square"); assert .characters == [].
         Shot(id="s01", scene="s", frames=-1); assert ValidationError.
         Shot(id="s01", scene="s", camera="wide shot"); assert .camera == "wide shot".
         Shot(id="s01", scene="s", camera={"size": "WS"}); assert camera is CameraSpec.
    """

    id: str = Field(..., min_length=1)
    scene: str = Field(..., min_length=1, description="Scene id this shot belongs to")
    characters: list[str] = Field(
        default_factory=list,
        description="Character ids (or 'id@variant' shorthand) in this shot",
    )
    action: str = ""
    camera: CameraSpec | str | None = Field(
        default=None,
        description=(
            "Camera spec object (structured) or legacy free-text string. "
            "String values are preserved as notes for prompt use. "
            "Use 'camera: {size: WS, angle: low}' for full structured form."
        ),
    )
    pose: str | None = None
    frames: int | None = Field(
        default=None,
        gt=0,
        description="Frame count (wan: must be 4n+1); overrides project.defaults.video.frames",
    )
    duration_s: float | None = Field(
        default=None,
        gt=0,
        description="Informational duration in seconds (frames is authoritative)",
    )
    overrides: ShotOverrides | None = None
    continuity_from: str | None = Field(
        default=None,
        description="Shot id whose still is used as the img2img base for cohesion",
    )
    keyframes: Keyframes | None = Field(
        default=None,
        description="Optional start/end keyframe overrides for motion development",
    )
    motion: MotionConfig | None = Field(
        default=None,
        description="Motion synthesis configuration (method: none|kenburns|interpolate|wan)",
    )

    @field_validator("camera", mode="before")
    @classmethod
    def _coerce_camera_string(cls, v: Any) -> Any:
        """Pass strings and dicts through; None becomes None.

        Why: Ensures backward compatibility with old YAML that has camera: "text"
             while also accepting the new structured dict form.
        What: Strings stay as strings (pydantic union tries CameraSpec first,
             str second — a bare string will always match str). Dicts are
             validated as CameraSpec. None passes through.
        Test: Shot(camera="wide dolly") has camera == "wide dolly".
             Shot(camera={"size": "WS"}) has camera == CameraSpec(size=CameraSize.WS).
        """
        return v


# ---------------------------------------------------------------------------
# Project config and top-level manifest
# ---------------------------------------------------------------------------


class ProjectConfig(BaseModel):
    """Top-level project metadata and global defaults.

    Why: Wraps the project.name/description/defaults block so the YAML hierarchy
         matches the Python object hierarchy cleanly.
    What: name is used in output paths (should be slug-safe). defaults defines
         every project-wide generation knob.
    Test: ProjectConfig(name="my-film"); assert .defaults.model == "zimage-turbo".
    """

    name: str = Field(..., min_length=1, description="Project name (slug-safe; used in paths)")
    description: str = ""
    defaults: ProjectDefaults = Field(default_factory=ProjectDefaults)


class ProjectManifest(BaseModel):
    """Root manifest model for xgen-project.yaml.

    Why: Single source of truth for the entire project; fully typed for
         mypy --strict compliance and round-trippable through pyyaml.
    What: Holds the schema version, project config, and ordered lists of
         characters, scenes, and storyboard shots. Field validators enforce
         version 1; no cross-reference checks here (see loader.validate_semantics).
    Test: Build a minimal manifest (one char, one scene, one shot) and assert
         it round-trips through model_dump / ProjectManifest.model_validate.
         Supply version=2; assert ValidationError is raised.
    """

    version: int = Field(default=1, description="Manifest schema version (must be 1)")
    project: ProjectConfig
    characters: list[Character] = Field(default_factory=list)
    scenes: list[Scene] = Field(default_factory=list)
    storyboard: list[Shot] = Field(default_factory=list)

    @field_validator("version")
    @classmethod
    def _check_version(cls, v: int) -> int:
        """Reject manifests with unsupported schema versions.

        Why: Guards against silently loading a manifest written for a future
             version that may have incompatible field names.
        What: Raises ValueError when v != 1; pydantic converts to ValidationError.
        Test: ProjectManifest(version=2, project=...); expect ValidationError.
        """
        if v != 1:
            raise ValueError(
                f"Unsupported manifest schema version {v}; only version 1 is supported. "
                "Upgrade xgen or downgrade the manifest."
            )
        return v


# ---------------------------------------------------------------------------
# Helper: parse char@variant shorthand
# ---------------------------------------------------------------------------


def parse_char_ref(ref: str) -> tuple[str, str | None]:
    """Split 'ada@winter_coat' into ('ada', 'winter_coat'); bare id → (id, None).

    Why: Allows shots to specify character variants inline using the concise
         'id@variant' shorthand rather than a separate structured field.
    What: Splits on the first '@'; returns (char_id, variant_id) or (char_id, None).
         Both parts are stripped of leading/trailing whitespace.
    Test: parse_char_ref("ada@winter_coat") == ("ada", "winter_coat").
         parse_char_ref("rustbot") == ("rustbot", None).
         parse_char_ref("ada@") == ("ada", "") — caller validates non-empty.
    """
    if "@" in ref:
        left, right = ref.split("@", 1)
        return left.strip(), right.strip()
    return ref.strip(), None


__all__ = [
    "CameraAngle",
    "CameraComposition",
    "CameraLens",
    "CameraMove",
    "CameraMoveType",
    "CameraSize",
    "CameraSpec",
    "CameraSpeed",
    "Character",
    "CharacterVariant",
    "CharacterVariantKind",
    "Keyframe",
    "Keyframes",
    "MotionConfig",
    "MotionMethod",
    "OutputConfig",
    "PreviewConfig",
    "ProjectConfig",
    "ProjectDefaults",
    "ProjectManifest",
    "Scene",
    "Shot",
    "ShotOverrides",
    "VideoDefaults",
    "VideoOverrides",
    "parse_char_ref",
]
