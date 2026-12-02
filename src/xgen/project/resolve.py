"""Resolve per-shot effective settings via the inheritance chain and derive seeds.

Why: Every command (plan, status, render) needs the same resolved settings for
     a shot; centralising this avoids divergence and makes behaviour predictable.
What: resolve_shot walks the inheritance chain (shot.overrides → character.variant
     → character → scene → project.defaults → built-in) to produce a ResolvedShot —
     a flat, fully-defaulted record that carries everything needed to describe or
     plan a generation. Seed derivation is deterministic: seed_base + index*seed_step
     unless overridden. expand_prompt does str.format substitution with a fixed
     variable set. Characters may use the 'id@variant' shorthand; resolve_shot
     parses it and resolves the variant's description_delta + refs into the record.
Test: Build a minimal manifest, call resolve_all; assert each ResolvedShot has
     a seed equal to seed_base + index*seed_step. Override a shot seed; assert
     it appears in the resolved output. Verify that changing seed_base changes
     all derived seeds. Confirm expand_prompt fills all template variables.
     Add a character with a variant and reference it as 'ada@winter_coat' in a
     shot; assert the resolved description includes the delta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from xgen.project.schema import (
    CameraSpec,
    Character,
    CharacterVariant,
    Keyframes,
    MotionMethod,
    ProjectManifest,
    Scene,
    Shot,
    parse_char_ref,
)

# ---------------------------------------------------------------------------
# Default prompt template (used when no character-level template is set)
# ---------------------------------------------------------------------------

DEFAULT_PROMPT_TEMPLATE: str = (
    "{scene_setting}, {scene_lighting}. "
    "{character_names}: {action}. "
    "{camera}, {pose}. "
    "{scene_style}, {style}"
)

#: Template variables available for prompt expansion (documented in manifest-reference.md).
TEMPLATE_VARIABLES: tuple[str, ...] = (
    "description",
    "action",
    "camera",
    "pose",
    "scene_setting",
    "scene_lighting",
    "scene_composition",
    "scene_style",
    "style",
    "character_names",
)


# ---------------------------------------------------------------------------
# Resolved shot data class
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedShot:
    """Flat, fully-defaulted record of a shot's effective generation settings.

    Why: Everything the planner, hasher, and renderer need in one place, with
         no None fields (all inheritance completed, seed derived, prompt built).
    What: Produced by resolve_shot(); immutable (frozen dataclass) so callers
         can cache or hash it without risk of mutation.
         character_variants maps char_id → variant_id for shots using @variant
         shorthand. character_variant_versions maps char_id → variant.version
         (used by P2 hashing). camera is the resolved CameraSpec (or None).
         motion_method is the resolved motion synthesis method.
    Test: resolve_shot on a manifest with no overrides; assert model ==
         project.defaults.model and seed == seed_base + idx*seed_step.
         Resolve a shot with 'ada@winter_coat'; assert character_variants
         == {"ada": "winter_coat"} and description includes the variant delta.
    """

    shot_id: str
    shot_index: int
    scene_id: str
    character_ids: list[str]  # bare IDs (without @variant)
    # Generation settings
    model: str
    edit_model: str
    width: int
    height: int
    seed: int
    # Video settings
    video_backend: str
    video_frames: int
    video_fps: int
    # Prompt
    prompt: str
    # Reference images (from primary character or variant; paths relative to project root)
    ref_paths: list[Path] = field(default_factory=list)
    ref_strength: float = 0.75
    # Continuity
    continuity_from: str | None = None
    # Style tokens (from primary character)
    style_tokens: str = ""
    # Phase 1b extensions
    character_variants: dict[str, str] = field(default_factory=dict)
    # P2: maps char_id → resolved variant.version (folded into the content hash so
    # bumping a variant version after character_adjust approval invalidates the shot).
    character_variant_versions: dict[str, int] = field(default_factory=dict)
    camera: CameraSpec | None = None
    motion_method: MotionMethod = MotionMethod.wan
    keyframes: Keyframes | None = None
    # Preview (populated when --preview flag is used)
    preview_width: int = 0
    preview_height: int = 0
    preview_model: str = ""
    preview_steps: int = 4


# ---------------------------------------------------------------------------
# Prompt template expansion
# ---------------------------------------------------------------------------


def expand_prompt(
    template: str,
    *,
    description: str = "",
    action: str = "",
    camera: str = "",
    pose: str = "",
    scene_setting: str = "",
    scene_lighting: str = "",
    scene_composition: str = "",
    scene_style: str = "",
    style: str = "",
    character_names: str = "",
) -> str:
    """Expand a prompt template with the fixed set of documented variables.

    Why: Deterministic string substitution so an agent can predict the exact
         prompt that will be sent to the model — no LLM calls, no surprises.
    What: Uses str.format_map with a defaultdict that leaves unknown keys
         unchanged (rather than raising KeyError), so partial templates work.
    Test: expand_prompt("{action}, {camera}", action="walks", camera="wide")
         == "walks, wide".
         expand_prompt("{scene_setting}", scene_setting="park") == "park".
         Unused vars in the template are left as-is.
    """
    variables = {
        "description": description,
        "action": action,
        "camera": camera,
        "pose": pose or "natural stance",
        "scene_setting": scene_setting,
        "scene_lighting": scene_lighting,
        "scene_composition": scene_composition,
        "scene_style": scene_style,
        "style": style,
        "character_names": character_names,
    }
    try:
        return template.format_map(variables)
    except (KeyError, ValueError):
        # Fall back to the raw template if formatting fails; never crash.
        return template


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------


def _resolve_model(shot: Shot, primary_char: Character | None, defaults_model: str) -> str:
    """Resolve effective t2i model via the inheritance chain.

    Why: model can be overridden at shot level, character level, or left to
         the project default.
    What: Priority: shot.overrides.model → primary_char.model → defaults_model.
    Test: Override at shot level; assert shot model wins. Set char model only;
         assert char model wins over project default.
    """
    if shot.overrides and shot.overrides.model:
        return shot.overrides.model
    if primary_char and primary_char.model:
        return primary_char.model
    return defaults_model


def _resolve_dim(
    shot_val: int | None,
    default_val: int,
) -> int:
    """Resolve a dimension (width/height) and round down to even.

    Why: libx264 requires even dimensions; round here so all downstream code
         sees even values without repeating the logic.
    What: Uses shot override if provided, otherwise project default. Rounds
         the result down to the nearest even integer.
    Test: _resolve_dim(513, 1152) == 512.
         _resolve_dim(None, 1152) == 1152.
    """
    raw = shot_val if shot_val is not None else default_val
    return (raw // 2) * 2


def _resolve_seed(
    shot: Shot,
    primary_char: Character | None,
    shot_index: int,
    seed_base: int,
    seed_step: int,
) -> int:
    """Derive the deterministic seed for a shot via the priority chain.

    Why: Reproducibility requires an explicit integer seed for every shot.
         The derivation is documented so agents can predict and override it.
    What: Priority: shot.overrides.seed → primary_char.seed →
         (seed_base + shot_index * seed_step). All paths return a non-negative int.
    Test: No overrides: seed == seed_base + idx*seed_step.
         Shot seed override: shot seed wins.
         Character seed override (no shot override): char seed wins.
    """
    if shot.overrides and shot.overrides.seed is not None:
        return shot.overrides.seed
    if primary_char and primary_char.seed is not None:
        return primary_char.seed
    return seed_base + shot_index * seed_step


def _resolve_video_backend(shot: Shot, default_backend: str) -> str:
    """Resolve effective video backend (wan | mflux).

    Why: Shots can override the project default backend.
    What: Priority: shot.overrides.video.backend → default_backend.
    Test: Override at shot level; assert "wan" wins over "mflux" default.
    """
    if shot.overrides and shot.overrides.video and shot.overrides.video.backend:
        return shot.overrides.video.backend
    return default_backend


def _resolve_video_frames(shot: Shot, default_frames: int) -> int:
    """Resolve effective frame count for this shot.

    Why: Shot-level frames field (and video overrides) take priority.
    What: Priority: shot.frames → shot.overrides.video.frames → default_frames.
         All return a positive integer.
    Test: shot.frames=41 overrides default. shot.overrides.video.frames=17
         overrides default when shot.frames is None.
    """
    if shot.frames is not None:
        return shot.frames
    if shot.overrides and shot.overrides.video and shot.overrides.video.frames is not None:
        return shot.overrides.video.frames
    return default_frames


def _resolve_video_fps(shot: Shot, default_fps: int) -> int:
    """Resolve effective FPS for this shot.

    Why: Shots can request a different frame rate than the project default.
    What: Priority: shot.overrides.video.fps → default_fps.
    Test: Override fps=24; assert 24 is returned. No override; assert default.
    """
    if shot.overrides and shot.overrides.video and shot.overrides.video.fps is not None:
        return shot.overrides.video.fps
    return default_fps


def _resolve_motion_method(shot: Shot) -> MotionMethod:
    """Resolve the motion synthesis method for this shot.

    Why: motion.method defaults to wan (preserving existing pipeline behaviour)
         unless explicitly overridden in the shot's motion config.
    What: Returns shot.motion.method if set, else MotionMethod.wan.
    Test: Shot with no motion → MotionMethod.wan.
         Shot with motion=MotionConfig(method="kenburns") → MotionMethod.kenburns.
    """
    if shot.motion is not None:
        return shot.motion.method
    return MotionMethod.wan


def _resolve_camera(shot: Shot) -> CameraSpec | None:
    """Resolve the shot's camera field to a CameraSpec or None.

    Why: camera may be a CameraSpec, a legacy string, or None. Centralising
         the coercion ensures resolve_shot always returns a typed CameraSpec.
    What: CameraSpec → returned as-is. str → CameraSpec(notes=str). None → None.
    Test: _resolve_camera(Shot(id="x", scene="s", camera="wide shot")).notes == "wide shot".
         _resolve_camera(Shot(id="x", scene="s", camera={"size": "WS"})) → CameraSpec.
         _resolve_camera(Shot(id="x", scene="s")) → None.
    """
    cam = shot.camera
    if cam is None:
        return None
    if isinstance(cam, str):
        # Legacy free-text form: wrap as notes for prompt inclusion.
        return CameraSpec(notes=cam) if cam else None
    return cam


def _resolve_variant(
    char: Character,
    variant_id: str | None,
) -> tuple[str, list[Path], float | None]:
    """Resolve description, refs, and ref_strength from a character + variant.

    Why: The variant inheritance chain (shot → variant → base) must be applied
         consistently so description_delta and variant refs override the base.
    What: Returns (description, refs, ref_strength):
         - description = base.description + " " + variant.description_delta (if variant)
         - refs = variant.refs if non-empty, else base.refs
         - ref_strength = variant.ref_strength (if set), else base.ref_strength
         When variant_id is None, returns the base character values.
    Test: _resolve_variant(ada, "winter_coat") includes the delta in description.
         _resolve_variant(ada, None) returns base values.
         _resolve_variant(ada, "missing") returns base values (defensive).
    """
    if variant_id is None:
        return char.description, list(char.refs), char.ref_strength

    variant: CharacterVariant | None = next((v for v in char.variants if v.id == variant_id), None)
    if variant is None:
        # Variant unknown — resolve defensively to base (validator will catch this).
        return char.description, list(char.refs), char.ref_strength

    # Description: base + delta (concatenated with a space).
    desc_parts = [char.description, variant.description_delta]
    description = " ".join(p for p in desc_parts if p)

    # Refs: variant's own refs override base (that's the whole point of approval).
    refs = list(variant.refs) if variant.refs else list(char.refs)

    # ref_strength: variant → base.
    ref_strength = variant.ref_strength if variant.ref_strength is not None else char.ref_strength

    return description, refs, ref_strength


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_shot(
    shot: Shot,
    shot_index: int,
    manifest: ProjectManifest,
) -> ResolvedShot:
    """Resolve a single shot's effective settings from the manifest.

    Why: Callers (plan, status, hashing) need a flat resolved record;
         keeping resolution logic here avoids duplication.
    What: Applies the full inheritance chain for model, dimensions, seed,
         video config, and prompt template. The primary character is the
         first entry in shot.characters (after parsing 'id@variant'
         shorthand); subsequent characters provide style. Variant resolution
         (description_delta + own refs) is handled for all characters.
    Test: Resolve a shot with no overrides; assert model == project.defaults.model.
         Add a shot.overrides.model; assert the override wins.
         Assert seed == seed_base + shot_index * seed_step (default derivation).
         Use 'ada@winter_coat' in characters; assert character_variants correct.
    """
    defaults = manifest.project.defaults
    chars_by_id: dict[str, Character] = {c.id: c for c in manifest.characters}
    scenes_by_id: dict[str, Scene] = {s.id: s for s in manifest.scenes}

    # --- Parse char@variant shorthand from shot.characters ------------------- #
    # character_refs: list of (char_id, variant_id | None)
    character_refs: list[tuple[str, str | None]] = [parse_char_ref(cr) for cr in shot.characters]
    # Bare character IDs for backward-compat fields.
    bare_char_ids: list[str] = [cid for cid, _ in character_refs]
    # Map char_id → variant_id for shots that use @variant.
    char_variants: dict[str, str] = {cid: vid for cid, vid in character_refs if vid is not None}

    # Build character_variant_versions: char_id → variant.version (used by hashing P2)
    char_variant_versions: dict[str, int] = {}
    for cid, vid in char_variants.items():
        _char = chars_by_id.get(cid)
        if _char is not None:
            _variant = next((v for v in _char.variants if v.id == vid), None)
            if _variant is not None:
                char_variant_versions[cid] = _variant.version

    # Primary character is first in the shot's character list (may be absent).
    primary_char: Character | None = None
    primary_variant_id: str | None = None
    if character_refs:
        primary_cid, primary_variant_id = character_refs[0]
        primary_char = chars_by_id.get(primary_cid)

    # Scene (may be absent if not yet in manifest — resolve defensively).
    scene: Scene | None = scenes_by_id.get(shot.scene)

    # --- Resolve each field ------------------------------------------------- #
    model = _resolve_model(shot, primary_char, defaults.model)
    edit_model = defaults.edit_model  # no character-level edit_model override

    width = _resolve_dim(
        shot.overrides.width if shot.overrides else None,
        defaults.width,
    )
    height = _resolve_dim(
        shot.overrides.height if shot.overrides else None,
        defaults.height,
    )

    seed = _resolve_seed(
        shot,
        primary_char,
        shot_index,
        defaults.seed_base,
        defaults.seed_step,
    )

    video_backend = _resolve_video_backend(shot, defaults.video.backend)
    video_frames = _resolve_video_frames(shot, defaults.video.frames)
    video_fps = _resolve_video_fps(shot, defaults.video.fps)

    motion_method = _resolve_motion_method(shot)
    camera = _resolve_camera(shot)

    # --- Variant resolution ------------------------------------------------- #
    # Primary character: resolve description and refs via variant chain.
    primary_description: str = ""
    ref_paths: list[Path] = []
    ref_strength: float = 0.75

    if primary_char:
        primary_description, ref_paths, ref_strength_maybe = _resolve_variant(
            primary_char, primary_variant_id
        )
        ref_strength = (
            ref_strength_maybe if ref_strength_maybe is not None else primary_char.ref_strength
        )

    # --- Prompt ------------------------------------------------------------- #
    # Pick the template from the primary character (if set), else global default.
    template = (
        primary_char.prompt_template
        if primary_char and primary_char.prompt_template
        else DEFAULT_PROMPT_TEMPLATE
    )

    # Collect style tokens from all characters in this shot.
    style_parts = [
        chars_by_id[cid].style_tokens
        for cid in bare_char_ids
        if cid in chars_by_id and chars_by_id[cid].style_tokens
    ]
    style_tokens = ", ".join(filter(None, style_parts))

    character_names = ", ".join(
        chars_by_id[cid].name or cid for cid in bare_char_ids if cid in chars_by_id
    )

    # Camera text for prompt: render_camera fragment (if CameraSpec) or notes string.
    camera_text: str = ""
    if camera is not None:
        if camera.notes:
            camera_text = camera.notes
        else:
            # Import here to avoid circular; camera.py has no imports from resolve.
            from xgen.project.camera import render_camera  # noqa: PLC0415

            frag, _ = render_camera(camera, frames=video_frames, seed=seed)
            camera_text = frag

    prompt = expand_prompt(
        template,
        description=primary_description,
        action=shot.action,
        camera=camera_text,
        pose=shot.pose or "",
        scene_setting=scene.setting if scene else "",
        scene_lighting=scene.lighting if scene else "",
        scene_composition=scene.composition if scene else "",
        scene_style=scene.style if scene else "",
        style=style_tokens,
        character_names=character_names,
    )

    # --- Preview dimensions (from project.defaults.preview) ----------------- #
    preview_cfg = defaults.preview
    prev_width: int = (
        preview_cfg.width
        if preview_cfg.width is not None
        else max(2, (int(width * preview_cfg.scale) // 2) * 2)
    )
    prev_height: int = (
        preview_cfg.height
        if preview_cfg.height is not None
        else max(2, (int(height * preview_cfg.scale) // 2) * 2)
    )

    return ResolvedShot(
        shot_id=shot.id,
        shot_index=shot_index,
        scene_id=shot.scene,
        character_ids=bare_char_ids,
        model=model,
        edit_model=edit_model,
        width=width,
        height=height,
        seed=seed,
        video_backend=video_backend,
        video_frames=video_frames,
        video_fps=video_fps,
        prompt=prompt,
        ref_paths=ref_paths,
        ref_strength=ref_strength,
        continuity_from=shot.continuity_from,
        style_tokens=style_tokens,
        character_variants=char_variants,
        character_variant_versions=char_variant_versions,
        camera=camera,
        motion_method=motion_method,
        keyframes=shot.keyframes,
        preview_width=prev_width,
        preview_height=prev_height,
        preview_model=preview_cfg.model,
        preview_steps=preview_cfg.steps,
    )


def resolve_all(manifest: ProjectManifest) -> list[ResolvedShot]:
    """Resolve all shots in storyboard order.

    Why: Batch resolution preserves ordering (shot_index maps to storyboard
         position), which is required for deterministic seed derivation.
    What: Calls resolve_shot for each shot with its 0-based index.
    Test: Build a manifest with 3 shots; resolve_all returns 3 ResolvedShots
         in order with seeds [base, base+step, base+2*step].
    """
    return [resolve_shot(shot, idx, manifest) for idx, shot in enumerate(manifest.storyboard)]
