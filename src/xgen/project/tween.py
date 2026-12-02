"""Pure motion-tier helpers: Ken-Burns ffmpeg filtergraph and Wan motion prompt.

Why: The clip orchestrator needs two pure, testable functions that convert
     camera motion_params (from camera.render_camera) into actionable parameters
     for the two offline-capable motion strategies:
       - kenburns → ffmpeg zoompan/crop filtergraph applied to a still image
       - wan      → a motion-cue augmented prompt sent to Wan I2V

     Keeping these pure (no subprocess, no model, no I/O) means they can run
     in the planner, the orchestrator, and in tests identically.
What: build_kenburns_filtergraph(motion_params, width, height, num_frames, fps)
         → ffmpeg filtergraph string (zoompan + scale + crop chain)
     build_wan_prompt(base_prompt, motion_params, dutch_deg)
         → base_prompt augmented with motion cue and optional dutch fragment
     build_interpolate_filtergraph(fps)
         → ffmpeg minterpolate filtergraph string for A→B motion interpolation
Test: build_kenburns_filtergraph with push-in params → filtergraph contains
         "zoompan" and the correct fps and duration.
     build_kenburns_filtergraph with static params → filtergraph contains "copy"
         or a no-op zoompan with z=1.
     build_wan_prompt with wan_cue in motion_params → returned string includes
         the cue fragment. dutch_deg != 0 → "dutch" appears in the output.
     All functions are deterministic: same inputs → same output.
"""

from __future__ import annotations

from typing import Any


def build_kenburns_filtergraph(
    motion_params: dict[str, Any],
    width: int,
    height: int,
    num_frames: int,
    fps: int,
) -> str:
    """Build an ffmpeg zoompan/crop filtergraph for Ken-Burns animation.

    Why: Ken-Burns motion is implemented entirely with ffmpeg's `zoompan` filter,
         which interpolates zoom (z) and pan (x/y) over the output duration without
         requiring a generative model. This function isolates the filtergraph math
         so it can be unit-tested and previewed before committing to a full Wan run.
    What: Reads z_start/z_end, x_end, y_end, easing from motion_params.
         Converts fractional x/y endpoints (in [-MARGIN, MARGIN]) to pixel offsets
         relative to the over-rendered canvas so ffmpeg crops correctly.
         Returns an ffmpeg filtergraph string suitable for -vf "...".
         If z_start == z_end == 1.0 and x_end == y_end == 0.0 (pure static),
         returns "null" (ffmpeg pass-through) to avoid a trivially zoomed output.
         The generated video will be exactly num_frames frames at fps fps.
         Scale step: 1/N increment per frame, where N = num_frames.
    Test: build_kenburns_filtergraph({"z_start":1.0,"z_end":1.18,"x_start":0.0,
             "x_end":0.0,"y_start":0.0,"y_end":0.0,"easing":"linear"},
             1024, 576, 16, 12)
         → contains "zoompan" and "fps=12".
         build_kenburns_filtergraph with all zeros (static) → "null".
         Same inputs twice → identical string.
    """
    z_start: float = float(motion_params.get("z_start", 1.0))
    z_end: float = float(motion_params.get("z_end", 1.0))
    x_end: float = float(motion_params.get("x_end", 0.0))
    y_end: float = float(motion_params.get("y_end", 0.0))

    # Static shot: no zoom, no pan — return ffmpeg no-op.
    is_static = (
        abs(z_start - z_end) < 1e-6
        and z_start <= 1.0 + 1e-6
        and abs(x_end) < 1e-6
        and abs(y_end) < 1e-6
    )
    if is_static:
        return "null"

    # Clamp: z must stay >= 1.0 (zoompan will error on z<1).
    z_start = max(1.0, z_start)
    z_end = max(1.0, z_end)

    # ffmpeg zoompan uses integer pixel positions for x/y pan.
    # The zoompan filter crops a window of size (iw/z, ih/z) at position (x, y).
    # x/y pan: motion_params uses fractional offsets relative to frame width/height.
    # x_end = 0 means centred; +0.15 means the window slides 15% of width to the right.
    # In zoompan coords: x = (iw - iw/z)/2 + x_offset_px (centre + offset).
    # We interpolate linearly from frame 0 to num_frames-1.
    n = max(1, num_frames - 1)  # denominator for per-frame step

    # Build z expression: linear interpolation from z_start to z_end.
    if abs(z_start - z_end) < 1e-6:
        z_expr = f"{z_start:.6f}"
    else:
        dz_per_frame = (z_end - z_start) / n
        z_expr = f"{z_start:.6f}+{dz_per_frame:.8f}*on"

    # Build x/y expressions: centre pan + fractional pixel offset.
    # Centre of the zoompan crop = (iw - iw/zoom) / 2
    # Additional pixel offset from motion_params (x_end fraction * output width).
    x_offset_px = int(x_end * width)
    y_offset_px = int(y_end * height)

    x_expr = f"(iw-iw/zoom)/2+{x_offset_px}"
    y_expr = f"(ih-ih/zoom)/2+{y_offset_px}"

    # Total duration in seconds.
    duration_s = num_frames / fps

    # Build the zoompan filter.
    # d= sets the number of output frames for a still input.
    # s= sets output resolution to avoid cropping artefacts from zoompan default
    #    (zoompan defaults to 640x480 — we override to actual dimensions).
    zoompan = (
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}'"
        f":d={num_frames}:s={width}x{height}:fps={fps}"
    )

    # Trim to exact duration to avoid any trailing frames.
    trim = f"trim=duration={duration_s:.6f}"

    return f"{zoompan},{trim}"


def build_wan_prompt(
    base_prompt: str,
    motion_params: dict[str, Any],
    dutch_deg: float = 0.0,
) -> str:
    """Augment a base prompt with Wan motion-cue and optional dutch-angle fragment.

    Why: Wan I2V responds to motion-cue text appended to the prompt; the camera
         module already builds the motion cue phrase (wan_cue) so this function
         just assembles the final Wan prompt without duplicating any logic.
    What: Returns base_prompt + "; " + wan_cue from motion_params.
         If dutch_deg != 0.0, also appends a dutch-tilt fragment.
         If wan_cue is empty or absent, returns base_prompt unchanged (no trailing junk).
    Test: build_wan_prompt("a fox", {"wan_cue": "slow push-in"}) →
         "a fox; slow push-in".
         build_wan_prompt("a fox", {"wan_cue": "slow push-in"}, dutch_deg=10.0) →
         "a fox; slow push-in, 10° dutch tilt".
         build_wan_prompt("a fox", {}) → "a fox" (no cue present).
         build_wan_prompt("a fox", {"wan_cue": ""}) → "a fox" (empty cue).
    """
    wan_cue: str = str(motion_params.get("wan_cue", "") or "")

    parts: list[str] = [base_prompt]
    if wan_cue:
        parts.append(wan_cue)

    if dutch_deg != 0.0:
        # Append a separate dutch fragment only when a tilt angle is specified.
        dutch_fragment = f"{abs(dutch_deg):.0f}° dutch tilt"
        if wan_cue:
            # Already appended cue — add dutch to the second part.
            parts[-1] = parts[-1] + f", {dutch_fragment}"
        else:
            parts.append(dutch_fragment)

    if len(parts) == 1:
        return parts[0]
    return "; ".join([parts[0], parts[1]])


def build_interpolate_filtergraph(fps: int) -> str:
    """Build an ffmpeg minterpolate filtergraph for motion-interpolation between two stills.

    Why: The interpolate motion tier uses ffmpeg minterpolate (mi_mode=mci) to generate
         smooth intermediate frames between a start still and an end still, requiring no
         generative model. Isolating the filtergraph here makes it testable and reusable.
         The frame count is governed entirely by input timing and the output -frames:v
         cap in _run_interpolate_ffmpeg, so num_frames is not needed here.
    What: Returns a filter string "minterpolate=mi_mode=mci:fps={fps}" for use in
         _run_interpolate_ffmpeg's -filter_complex chain. mi_mode=mci is fixed (motion
         compensated interpolation); fps sets the output frame rate.
    Test: build_interpolate_filtergraph(12) → contains "minterpolate" and "fps=12".
         Same input twice → identical string (deterministic).
    """
    return f"minterpolate=mi_mode=mci:fps={fps}"
