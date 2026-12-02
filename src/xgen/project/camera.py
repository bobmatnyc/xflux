"""Pure camera-spec rendering: CameraSpec → still-prompt fragment + motion params.

Why: Every cinematic attribute must resolve into two deterministic artifacts:
     a phrase for the still-prompt (t2i/qwen-edit) and a parameter bag for
     the motion stage (Ken-Burns, Wan motion-cue). Keeping this as a pure
     function (no I/O, no MLX) makes it unit-testable and identical across
     validate/plan/status and the eventual render path.
What: render_camera(spec) returns (prompt_fragment: str, motion_params: dict).
     prompt_fragment is appended to the shot prompt in the existing template.
     motion_params carries Ken-Burns transform endpoints and Wan motion-cue hints.
     All mappings are documented constants; same spec → same output always.
Test: render_camera(CameraSpec()) returns ("medium shot, eye level", {...}).
     render_camera(CameraSpec(size="WS", angle="low", move=CameraMove(type="push_in")))
     returns a fragment containing "wide shot" and "low-angle" and motion_params
     with z_end > 1.0. Same spec twice returns identical tuple (determinism).
"""

from __future__ import annotations

from typing import Any

from xgen.controls._enums import (
    CAMERA_ANGLE_PHRASES as _ANGLE_PHRASES,
)
from xgen.controls._enums import (
    CAMERA_COMPOSITION_PHRASES as _COMPOSITION_PHRASES,
)
from xgen.controls._enums import (
    CAMERA_LENS_PHRASES as _LENS_PHRASES,
)
from xgen.controls._enums import (
    CAMERA_SIZE_PHRASES as _SIZE_PHRASES,
)
from xgen.project.schema import (
    CameraMove,
    CameraMoveType,
    CameraSpec,
    CameraSpeed,
)

# ---------------------------------------------------------------------------
# Prompt-fragment lookup tables
# ---------------------------------------------------------------------------
# _SIZE_PHRASES, _ANGLE_PHRASES, _COMPOSITION_PHRASES, _LENS_PHRASES are
# imported from xgen.controls._enums (single source of truth).  Local aliases
# keep all call-sites in this file unchanged.

#: Headroom modifier → phrase (used when headroom is non-default)
_HEADROOM_PHRASES: dict[str, str] = {
    "tight": "tight headroom",
    "normal": "",
    "loose": "generous headroom",
}

#: Lead room → phrase
_LEAD_ROOM_PHRASES: dict[str, str] = {
    "none": "",
    "left": "lead room to the left",
    "right": "lead room to the right",
    "up": "lead room above",
    "down": "lead room below",
}

#: DoF → phrase
_DOF_PHRASES: dict[str, str] = {
    "shallow": "shallow depth of field",
    "deep": "deep focus",
}

#: Move type → Wan motion-cue phrase
_MOVE_CUE_PHRASES: dict[CameraMoveType, str] = {
    CameraMoveType.static: "static locked-off shot",
    CameraMoveType.pan: "panning",
    CameraMoveType.tilt: "tilting",
    CameraMoveType.dolly: "dolly move",
    CameraMoveType.push_in: "slow push-in",
    CameraMoveType.pull_out: "pull back",
    CameraMoveType.truck: "trucking",
    CameraMoveType.track: "tracking",
    CameraMoveType.pedestal: "pedestal move",
    CameraMoveType.zoom: "zoom",
    CameraMoveType.crane: "crane move",
    CameraMoveType.jib: "jib move",
    CameraMoveType.orbit: "orbital camera arc",
    CameraMoveType.arc: "camera arc",
    CameraMoveType.handheld: "handheld camera, organic movement",
    CameraMoveType.steadicam: "steadicam gliding movement",
}

#: Speed → adverb for motion cue
_SPEED_ADVERBS: dict[CameraSpeed, str] = {
    CameraSpeed.slow: "slowly",
    CameraSpeed.medium: "steadily",
    CameraSpeed.fast: "quickly",
}

# ---------------------------------------------------------------------------
# Ken-Burns transform constants (A5.2 in the design doc)
# ---------------------------------------------------------------------------

#: Base scale multiplier per unit of magnitude for push-in/pull-out.
#: z_end = 1.0 + PUSH_Z_FACTOR * magnitude  (push_in)
_PUSH_Z_FACTOR: float = 0.18

#: Crop margin fraction reserved for pan/tilt travel (over-rendered canvas).
#: Translate travel = MARGIN_FRACTION * magnitude
_MARGIN_FRACTION: float = 0.15

#: bokeh/shallow-dof reduces zoom range to hide parallax absence.
_BOKEH_Z_SCALE: float = 0.8

#: Moves that require true 3-D parallax — forced to wan.
_WAN_ONLY_MOVES: frozenset[CameraMoveType] = frozenset({CameraMoveType.orbit, CameraMoveType.arc})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_camera(
    spec: CameraSpec,
    *,
    frames: int = 16,
    seed: int = 0,
) -> tuple[str, dict[str, Any]]:
    """Map a CameraSpec to a (still-prompt fragment, motion params) pair.

    Why: A pure function that separates the camera spec into its two downstream
         uses — the t2i/qwen-edit still prompt and the motion-tier parameters
         — without touching any model or I/O.
    What: Returns a two-tuple:
         - prompt_fragment: str — comma-separated descriptors for the still
           prompt (size, angle, composition, lens, dof, notes). Appended to
           the shot prompt via the {camera} template variable.
         - motion_params: dict — Ken-Burns transform endpoints and Wan motion-
           cue phrase, plus a 'requires_wan' bool set when orbit/arc is present.
           Keys: z_start, z_end, x_start, x_end, y_start, y_end (0-MARGIN),
           easing, wan_cue (str), requires_wan (bool), moves (list[dict]).
    Test: render_camera(CameraSpec()) → fragment contains "medium shot".
         render_camera(CameraSpec(size="WS", angle="low")) → "wide shot, low-angle".
         render_camera(CameraSpec(move=CameraMove(type="push_in", magnitude=0.5)))
             → z_end == 1.0 + 0.18*0.5 == 1.09 in motion_params.
         Same spec twice → identical return values (determinism).
    """
    parts: list[str] = []

    # 1. Shot size
    parts.append(_SIZE_PHRASES.get(spec.size, str(spec.size)))

    # 2. Camera angle
    angle_phrase = _ANGLE_PHRASES.get(spec.angle, "")
    if angle_phrase:
        parts.append(angle_phrase)

    # 3. Dutch degree (only meaningful when angle is dutch or any tilt)
    if spec.dutch_deg != 0.0:
        parts.append(f"canted {abs(spec.dutch_deg):.0f}° tilt")

    # 4. Composition
    comp_phrase = _COMPOSITION_PHRASES.get(spec.composition, "")
    if comp_phrase:
        parts.append(comp_phrase)

    headroom_phrase = _HEADROOM_PHRASES.get(spec.headroom, "")
    if headroom_phrase:
        parts.append(headroom_phrase)

    lead_phrase = _LEAD_ROOM_PHRASES.get(spec.lead_room, "")
    if lead_phrase:
        parts.append(lead_phrase)

    # 5. Lens / DoF
    if spec.focal_mm is not None:
        parts.append(f"shot on {spec.focal_mm}mm lens")
    elif spec.lens is not None:
        lens_phrase = _LENS_PHRASES.get(spec.lens, "")
        if lens_phrase:
            parts.append(lens_phrase)

    effective_dof = spec.dof
    if spec.bokeh:
        parts.append("shallow depth of field, creamy bokeh")
    elif effective_dof:
        dof_phrase = _DOF_PHRASES.get(effective_dof, "")
        if dof_phrase:
            parts.append(dof_phrase)

    # 6. Notes (free-text, appended verbatim)
    if spec.notes:
        parts.append(spec.notes)

    prompt_fragment = ", ".join(p for p in parts if p)

    # --- Motion parameters ------------------------------------------------ #
    motion_params = _build_motion_params(spec, frames=frames, seed=seed)

    return prompt_fragment, motion_params


def _normalise_magnitude(move: CameraMove) -> float:
    """Resolve move magnitude to a float in [0.0, 1.0].

    Why: Magnitude can be None (use 0.5 default), a float, or a pre-coerced
         float (string shortcuts are already normalised in the model validator).
    What: Returns the float, clamping to [0.0, 1.0].
    Test: _normalise_magnitude(CameraMove(magnitude=None)) == 0.5.
         _normalise_magnitude(CameraMove(magnitude=0.8)) == 0.8.
    """
    raw = move.magnitude
    if raw is None:
        return 0.5
    if isinstance(raw, str):
        # Shouldn't happen after model_validator, but be defensive.
        mapping = {"small": 0.25, "medium": 0.5, "large": 0.85}
        return mapping.get(raw, 0.5)
    return max(0.0, min(1.0, float(raw)))


def _build_motion_params(
    spec: CameraSpec,
    *,
    frames: int,
    seed: int,
) -> dict[str, Any]:
    """Build the motion-tier parameter dict from a CameraSpec.

    Why: Centralises Ken-Burns transform computation and Wan motion-cue assembly
         so render (P2/P3) can consume a pre-built dict without re-parsing.
    What: Aggregates all move contributions (compound move list summed, clamped);
         sets 'requires_wan' when orbit/arc is present; builds 'wan_cue' string.
         All endpoints are deterministic: same spec + frames + seed → same dict.
    Test: _build_motion_params(CameraSpec(), frames=16, seed=0) has z_start==1.0.
         Push-in magnitude=1.0 gives z_end == 1.0 + 0.18 == 1.18.
    """
    # Normalise move to a list.
    moves: list[CameraMove]
    if spec.move is None:
        moves = []
    elif isinstance(spec.move, list):
        moves = spec.move
    else:
        moves = [spec.move]

    # Bokeh reduces the Ken-Burns z-range (less travel looks better with soft bg).
    dof_factor = _BOKEH_Z_SCALE if (spec.bokeh or spec.dof == "shallow") else 1.0

    # Accumulate transform deltas across compound moves (clamped to margin).
    dz = 0.0  # scale change (+ve = push_in, -ve = pull_out)
    dx = 0.0  # x translation (+ve = right)
    dy = 0.0  # y translation (+ve = down)
    requires_wan = False
    wan_cue_parts: list[str] = []
    move_dicts: list[dict[str, Any]] = []

    for move in moves:
        m = _normalise_magnitude(move)
        direction = move.direction or ""
        move_type = move.type

        if move_type in _WAN_ONLY_MOVES:
            requires_wan = True

        # Ken-Burns transform contribution:
        if move_type in (CameraMoveType.push_in, CameraMoveType.dolly) and direction in (
            "in",
            "",
        ):
            dz += _PUSH_Z_FACTOR * m * dof_factor
        elif move_type in (CameraMoveType.pull_out,) or (
            move_type == CameraMoveType.dolly and direction == "out"
        ):
            dz -= _PUSH_Z_FACTOR * m * dof_factor
        elif move_type == CameraMoveType.zoom and direction == "in":
            dz += _PUSH_Z_FACTOR * m * dof_factor
        elif move_type == CameraMoveType.zoom and direction == "out":
            dz -= _PUSH_Z_FACTOR * m * dof_factor
        elif move_type in (CameraMoveType.pan, CameraMoveType.truck, CameraMoveType.track):
            if direction == "right":
                dx += _MARGIN_FRACTION * m
            elif direction == "left":
                dx -= _MARGIN_FRACTION * m
        elif move_type in (CameraMoveType.tilt, CameraMoveType.pedestal):
            if direction == "down":
                dy += _MARGIN_FRACTION * m
            elif direction == "up":
                dy -= _MARGIN_FRACTION * m
        elif move_type in (CameraMoveType.crane, CameraMoveType.jib):
            if direction in ("up",):
                dy -= _MARGIN_FRACTION * m
            elif direction in ("down",):
                dy += _MARGIN_FRACTION * m
            # Optional in/out component of crane:
            if direction in ("in",):
                dz += _PUSH_Z_FACTOR * m * 0.5 * dof_factor
        elif move_type == CameraMoveType.steadicam:
            # Gliding: use same as pan + small push depending on direction.
            if direction in ("left",):
                dx -= _MARGIN_FRACTION * m
            elif direction in ("right",):
                dx += _MARGIN_FRACTION * m
            elif direction in ("in",):
                dz += _PUSH_Z_FACTOR * m * 0.5 * dof_factor
            elif direction in ("out",):
                dz -= _PUSH_Z_FACTOR * m * 0.5 * dof_factor

        # Wan motion-cue contribution:
        cue_phrase = _MOVE_CUE_PHRASES.get(move_type, str(move_type))
        speed_adv = _SPEED_ADVERBS.get(move.speed, "steadily")
        if direction:
            wan_cue_parts.append(f"{speed_adv} {cue_phrase} {direction}")
        else:
            wan_cue_parts.append(f"{speed_adv} {cue_phrase}")

        move_dicts.append(
            {
                "type": str(move_type),
                "direction": direction or None,
                "magnitude": m,
                "speed": str(move.speed),
                "requires_wan": move_type in _WAN_ONLY_MOVES,
            }
        )

    # Clamp cumulative translation to margin.
    dx = max(-_MARGIN_FRACTION, min(_MARGIN_FRACTION, dx))
    dy = max(-_MARGIN_FRACTION, min(_MARGIN_FRACTION, dy))

    # Build easing map: slow=ease-in-out, medium=linear, fast=ease-out.
    # For compound moves, use the speed of the first move (or medium default).
    primary_speed = moves[0].speed if moves else CameraSpeed.medium
    easing_map = {
        CameraSpeed.slow: "ease_in_out",
        CameraSpeed.medium: "linear",
        CameraSpeed.fast: "ease_out",
    }
    easing = easing_map.get(primary_speed, "linear")

    # Build Wan motion-cue string (includes notes and dutch).
    wan_cue = "; ".join(wan_cue_parts) if wan_cue_parts else "static locked-off shot"
    if spec.dutch_deg != 0.0:
        wan_cue += f", {abs(spec.dutch_deg):.0f}° dutch tilt"
    if spec.notes:
        wan_cue += f", {spec.notes}"

    # Lead-room biases the default pan direction if no explicit move pan set.
    pan_bias = _LEAD_ROOM_PHRASES.get(spec.lead_room, "")

    return {
        # Scale (z) endpoints; z_start always 1.0 (full frame).
        "z_start": 1.0,
        "z_end": max(1.0, 1.0 + dz),  # pull-out clamped: never zoom below 1.0
        # Translation endpoints (0 = no offset from centre).
        "x_start": 0.0,
        "x_end": dx,
        "y_start": 0.0,
        "y_end": dy,
        # Easing
        "easing": easing,
        # Wan tier
        "wan_cue": wan_cue,
        "requires_wan": requires_wan,
        # Dutch post-roll
        "dutch_deg": spec.dutch_deg,
        # Helper fields
        "pan_bias": pan_bias,
        "moves": move_dicts,
        "frames": frames,
        "seed": seed,
    }
