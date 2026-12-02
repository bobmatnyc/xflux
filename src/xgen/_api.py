"""Public Python API for xgen image and video generation.

Why: Enables `import xgen; xgen.generate_image(...)` from scripts and Jupyter
     notebooks without going through the CLI. All resolution logic (theme/preset,
     mode detection, parameter defaults) is shared with the CLI via request_builder
     and dispatch — semantics are identical between the two entry points.
What: Three high-level functions:
       generate_image() — text-to-image, img2img, Redux, Fill, Kontext, ControlNet.
       generate_video() — mflux keyframe assembly or Wan2.1 subprocess.
       render_project() — render a project manifest (stills pipeline).
     Public exception types:
       XgenError — base class for all xgen API exceptions.
       InvalidRequestError — bad input arguments (wraps ImageRequestError).
       VideoError — video generation failure (RuntimeError from generators).
       ProjectError — project manifest / pipeline error.
     Never imports typer, click, or rich.
Test: import xgen; xgen.generate_image("a fox") with mocked generators returns
     an ImageResult. InvalidRequestError raised for bad model/mode combos.
     import xgen asserts no typer/click/rich in _api.py source.

Quickstart
----------
    import xgen

    # Text-to-image (default model: "dev")
    result = xgen.generate_image("a red fox in snow at golden hour")
    print(result.path)

    # With explicit model + seed
    result = xgen.generate_image("a red fox", model="zimage-turbo", seed=42)

    # Redux style conditioning
    result = xgen.generate_image(
        "a fox in the style of the reference",
        model="dev",
        style_ref=["my_style_ref.png"],
        redux_strength=0.8,
    )

    # Memory-constrained generation
    from xgen.config import AppConfig
    cfg = AppConfig(max_rss_gb=40, low_ram=True)
    result = xgen.generate_image("a fox", config=cfg)

    # Video (mflux keyframe backend)
    video = xgen.generate_video("a fox running through snow", backend="mflux")
    print(video.path)

    # Project pipeline render
    results = xgen.render_project("xgen-project.yaml", dry_run=True)
    for r in results:
        print(r.shot_id, r.status)

Model caching across calls
--------------------------
generate_image() creates a new generator instance on each call (no shared state).
For repeated generation with the same model, use the generator directly:

    from xgen.generators.image import MFluxImageGenerator
    from xgen.models import GenerationRequest
    from pathlib import Path

    gen = MFluxImageGenerator()
    for prompt in prompts:
        req = GenerationRequest(
            prompt=prompt, model="dev", output_dir=Path("outputs")
        )
        result = gen.generate(req)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xgen.config import AppConfig, apply_model_env
from xgen.controls import GenerationControls
from xgen.dispatch import _dispatch_image
from xgen.models import GenerationRequest, ImageResult, VideoResult
from xgen.request_builder import ImageRequestError, build_image_request

if TYPE_CHECKING:
    from xgen.generators.image import StepProgressCallback
    from xgen.project.orchestrator import RenderShotResult

# ---------------------------------------------------------------------------
# Public exception hierarchy
# ---------------------------------------------------------------------------


class XgenError(Exception):
    """Base class for all xgen API exceptions.

    Why: Gives callers a single catch target for xgen-specific errors, distinct
         from Python builtins, without requiring them to know internal types.
    What: All xgen API functions raise a subclass of this instead of leaking
         internal types (ImageRequestError, ProjectError, RuntimeError).
    Test: Raise XgenError("msg"); assert isinstance(e, Exception).
         Raise InvalidRequestError("bad model"); assert isinstance(e, XgenError).
    """


class InvalidRequestError(XgenError):
    """Raised when generate_image() receives invalid argument combinations.

    Why: Wraps ImageRequestError (internal) as a clean public exception so
         callers don't import from request_builder directly.
    What: Carries the error message from the resolution core. Does not leak
         Rich markup strings — the message is stripped to plain text.
    Test: generate_image("x", model="nonexistent") raises InvalidRequestError
         with "nonexistent" in the message. Catch as XgenError to verify base.
    """


class VideoError(XgenError):
    """Raised when generate_video() fails at the generator level.

    Why: Wraps RuntimeError from WanVideoGenerator/SimpleFrameVideoGenerator
         so callers can distinguish video failures from invalid-request errors.
    What: Carries the original generator error message.
    Test: generate_video("x", backend="wan") with missing venv raises VideoError.
         Catch as XgenError to verify base.
    """


class RenderProjectError(XgenError):
    """Raised when render_project() cannot load or render the project manifest.

    Why: Wraps ProjectError (internal) as a clean public type.
    What: Carries the project error code and message.
    Test: render_project("/nonexistent/path") raises RenderProjectError.
         Catch as XgenError to verify base.
    """


# ---------------------------------------------------------------------------
# generate_image
# ---------------------------------------------------------------------------


def generate_image(  # noqa: PLR0913
    prompt: str,
    *,
    # Model selection
    model: str | None = None,
    preset: str | None = None,
    theme: str | None = None,
    # Generation parameters (None = use model registry / preset / theme defaults)
    steps: int | None = None,
    guidance: float | None = None,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    quantize: int | None = None,
    # Generation mode (mutually exclusive; at most one active at a time)
    image: str | Path | None = None,
    strength: float | None = None,
    mask: str | Path | None = None,
    style_ref: list[str | Path] | None = None,
    redux_strength: float | None = None,
    control_image: str | Path | None = None,
    controlnet_strength: float | None = None,
    # Misc
    raw_prompt: bool = False,
    output_dir: str | Path | None = None,
    # Config override — pass a custom AppConfig to control memory limits etc.
    config: AppConfig | None = None,
    # Structured visual-style controls (camera, lighting, illustration).
    # Merged into the prompt BEFORE any per-model formatting; None = no controls.
    controls: GenerationControls | None = None,
    # Per-request image-system-prompt override (tri-state; None = inherit the
    # persisted Settings default, "" = disable, non-empty = override). Threaded
    # into build_image_request; see that function for the precedence rule.
    system_prompt: str | None = None,
    system_negative_prompt: str | None = None,
    # Server-only warm-model opt-in (see xgen.warm_manager.GeneratorCache).
    # None (every CLI call site) preserves the original build-fresh-every-call
    # behaviour exactly — only xgen.api.jobs wires a real cache in.
    generator_cache: Any = None,
    # Server-only per-diffusion-step progress reporter (see
    # xgen.generators.image.StepProgressCallback). None (every CLI call site)
    # is a complete no-op — only xgen.api.jobs wires one in for a running job.
    progress_cb: StepProgressCallback | None = None,
) -> ImageResult:
    """Generate an image and return an ImageResult.

    Why: Exposes the full image-generation pipeline (theme/preset resolution,
         mode detection, model dispatch) as a plain Python function so scripts
         and notebooks don't need to shell out to the CLI.
    What: Resolves all parameters using the same logic as the CLI image command
         (build_image_request → _dispatch_image). Returns an ImageResult with
         the saved file path and generation metadata. Raises InvalidRequestError
         on bad argument combinations (unknown model, mutually exclusive modes).
         Precedence: explicit kwargs > preset > theme > model-registry defaults.
    Test: Call with model='dev', prompt='a fox'; assert returns ImageResult.
         Call with model='nonexistent'; assert InvalidRequestError.
         Call with style_ref=['a.png'], image='b.png'; assert InvalidRequestError.
         Call with preset='photographer-studio-portrait' (mocked); assert preset
         overrides applied. Call with explicit steps=10 + preset steps; assert
         explicit wins.

    Args:
        prompt: Text prompt for the image.
        model: Model name (default: AppConfig().default_model, i.e. "dev").
        preset: Named preset to apply. Resolved from ./presets/, then
            ~/Library/Application Support/xflux/presets/, then built-in catalog.
            Overrides theme+model defaults; explicit kwargs override preset.
        theme: Named theme to apply. Resolved from ./themes/ then
            ~/Library/Application Support/xflux/themes/. Explicit kwargs override
            theme.
        steps: Diffusion steps (default: model-registry default).
        guidance: Guidance scale (default: model-registry default).
        width: Output width in pixels (default: config.default_width).
        height: Output height in pixels (default: config.default_height).
        seed: RNG seed (default: random).
        quantize: Quantisation bits (default: model-registry default).
        image: Source image path for img2img / edit / fill / kontext.
        strength: Img2img denoising strength 0.0–1.0 (requires image).
        mask: Inpaint mask path for Fill mode (requires image + fill model).
        style_ref: Style-reference image paths for Redux mode.
        redux_strength: Redux embedding strength 0.0–1.0 (requires style_ref).
        control_image: ControlNet conditioning image (requires controlnet model).
        controlnet_strength: ControlNet strength 0.0–1.0 (requires control_image).
        raw_prompt: If True, bypass per-model prompt formatting.
        output_dir: Output directory (default: config.get_output_dir("images")).
        config: AppConfig override. Use to set memory limits, output paths, etc.
        system_prompt: Per-request positive image-system-prompt override
            (tri-state: None inherits the persisted default when enabled, ""
            disables it for this call, non-empty overrides). See
            xgen.request_builder.build_image_request.
        system_negative_prompt: Per-request negative image-system-prompt
            override (same tri-state; only applied to guidance models).
        generator_cache: Server-only warm-model generator cache (see
            xgen.warm_manager.GeneratorCache). Leave unset for CLI/script use.
        progress_cb: Server-only per-diffusion-step progress reporter (see
            xgen.generators.image.StepProgressCallback). Called once per step
            with (fraction, step, total_steps). Leave unset for CLI/script
            use — None is a complete no-op.

    Returns:
        ImageResult with .path (Path to saved PNG), .seed, .model, and other fields.

    Raises:
        InvalidRequestError: Bad argument combination or unknown model name.
    """
    cfg = config or AppConfig()
    apply_model_env(cfg)

    effective_model = model or cfg.default_model
    effective_out = Path(output_dir) if output_dir is not None else cfg.get_output_dir("images")

    # Normalise list-of-paths to list-of-str for build_image_request.
    style_ref_strs: list[str] | None = (
        [str(p) for p in style_ref] if style_ref is not None else None
    )
    control_image_str: str | None = str(control_image) if control_image is not None else None
    input_image_str: str | None = str(image) if image is not None else None
    mask_path: Path | None = Path(mask) if mask is not None else None

    # explicit_* booleans mirror the CLI's ParameterSource bridge:
    # True  → caller supplied the value (beats preset/theme defaults).
    # False → use default resolution hierarchy.
    explicit_model = model is not None
    explicit_steps = steps is not None
    explicit_guidance = guidance is not None
    explicit_theme = theme is not None
    explicit_width = width is not None
    explicit_height = height is not None

    # Fill width/height defaults from config when not explicitly given,
    # matching the CLI's module-level default (Typer evaluates at import).
    resolved_width: int = width if width is not None else cfg.default_width
    resolved_height: int = height if height is not None else cfg.default_height

    try:
        req, mode = build_image_request(
            prompt=prompt,
            model=effective_model,
            input_image=input_image_str,
            strength=strength,
            steps=steps,
            guidance=guidance,
            width=resolved_width,
            height=resolved_height,
            quantize=quantize,
            seed=seed,
            output_dir=effective_out,
            raw_prompt=raw_prompt,
            style_ref=style_ref_strs,
            redux_strength=redux_strength,
            control_image=control_image_str,
            controlnet_strength=controlnet_strength,
            mask=mask_path,
            theme_name=theme,
            preset_name=preset,
            config=cfg,
            explicit_model=explicit_model,
            explicit_steps=explicit_steps,
            explicit_guidance=explicit_guidance,
            explicit_theme=explicit_theme,
            explicit_width=explicit_width,
            explicit_height=explicit_height,
            # on_warning=None: silently skip unresolvable embedded themes in API mode.
            on_warning=None,
            controls=controls,
            system_prompt=system_prompt,
            system_negative_prompt=system_negative_prompt,
        )
    except ImageRequestError as exc:
        # Strip Rich markup (e.g. "[red]Error:…[/red]") for plain-text caller message.
        import re as _re  # noqa: PLC0415

        plain = _re.sub(r"\[/?[^\]]+\]", "", exc.rich_message).strip()
        raise InvalidRequestError(plain) from exc

    # Only forward the optional server-only kwargs when set, so the CLI/script
    # call shape into _dispatch_image stays byte-for-byte identical to before.
    dispatch_kwargs: dict[str, Any] = {}
    if generator_cache is not None:
        dispatch_kwargs["generator_cache"] = generator_cache
    if progress_cb is not None:
        dispatch_kwargs["progress_cb"] = progress_cb
    return _dispatch_image(req, mode, cfg, **dispatch_kwargs)


# ---------------------------------------------------------------------------
# generate_video
# ---------------------------------------------------------------------------


def generate_video(  # noqa: PLR0913
    prompt: str,
    *,
    backend: str = "mflux",
    model: str = "zimage-turbo",
    steps: int | None = None,
    frames: int | None = None,
    fps: int | None = None,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    image: str | Path | None = None,
    tiling: bool = False,
    no_compile: bool = False,
    raw_prompt: bool = False,
    output_dir: str | Path | None = None,
    config: AppConfig | None = None,
) -> VideoResult:
    """Generate a video and return a VideoResult.

    Why: Exposes both video backends (mflux keyframe + Wan subprocess) as a
         single Python function without requiring the CLI.
    What: Routes to SimpleFrameVideoGenerator (backend='mflux') or
         WanVideoGenerator (backend='wan') using the same dimension/frame
         resolution logic as the CLI video command. Returns a VideoResult
         with .path (Path to the output MP4) and frame metadata.
    Test: Call with mocked SimpleFrameVideoGenerator; assert VideoResult returned.
         Call with backend='wan' and missing venv; assert VideoError raised.
         Call with backend='mflux'; assert SimpleFrameVideoGenerator.generate called.

    Args:
        prompt: Text prompt for the video.
        backend: 'mflux' (keyframe assembly) or 'wan' (Wan2.1 subprocess).
        model: Image model for mflux keyframes (default: 'zimage-turbo').
        steps: Inference steps (mflux: per-keyframe; wan: denoiser steps).
        frames: Frame count (mflux default 16; wan default 81, must be 4n+1).
        fps: Output FPS for mflux backend MP4 (wan uses 16 fps natively).
        width: Frame width in pixels (mflux default 1152; wan default 480).
        height: Frame height in pixels (mflux default 1536; wan default 272).
        seed: Base RNG seed (mflux: per-frame seeds derived from base + i*11).
        image: Source image path for Wan I2V (wan backend only).
        tiling: Enable VAE spatial tiling for Wan backend (recommended ≥832×480).
        no_compile: Disable mx.compile for Wan (not recommended; see docs/video.md).
        raw_prompt: If True, bypass per-model prompt formatting for the mflux
            keyframe backend (e.g. skip the Ideogram JSON wrapper). No effect
            on the Wan backend, which does not apply prompt formatting.
        output_dir: Output directory (default: config.get_output_dir("videos")).
        config: AppConfig override for memory limits, paths, etc.

    Returns:
        VideoResult with .path (Path to output MP4), .num_frames, .fps.

    Raises:
        VideoError: Generator failure (missing Wan venv, ffmpeg absent, etc.).
        InvalidRequestError: Invalid argument combination (mflux + --image).
    """
    from xgen.generators.video import SimpleFrameVideoGenerator, WanVideoGenerator  # noqa: PLC0415
    from xgen.model_registry import MODEL_REGISTRY  # noqa: PLC0415
    from xgen.render_lock import render_lock as _render_lock  # noqa: PLC0415

    cfg = config or AppConfig()
    apply_model_env(cfg)

    effective_out = Path(output_dir) if output_dir is not None else cfg.get_output_dir("videos")
    effective_fps: int = fps if fps is not None else cfg.video_fps

    _is_wan = backend.lower() == "wan"

    # Resolve backend-specific dimension defaults; enforce even dimensions
    # (required by libx264 for mflux; also benefits Wan).
    resolved_width: int = width if width is not None else (480 if _is_wan else cfg.default_width)
    resolved_height: int = (
        height if height is not None else (272 if _is_wan else cfg.default_height)
    )
    resolved_width = (resolved_width // 2) * 2
    resolved_height = (resolved_height // 2) * 2

    # Resolve frame count.
    effective_frames: int = (
        frames if frames is not None else (81 if _is_wan else cfg.video_num_frames)
    )

    image_str: str | None = str(image) if image is not None else None

    try:
        if _is_wan:
            wan_python = cfg.wan_python_venv
            if not os.path.exists(wan_python):
                raise RuntimeError(
                    f"--backend wan: the mlx-video venv Python was not found at {wan_python!r}.\n"
                    "Set XGEN_WAN_PYTHON_VENV to an existing Python 3.12 interpreter that\n"
                    "has mlx-video installed, or set up the wan venv:\n"
                    "  1. uv venv /path/to/.venv-wan --python 3.12\n"
                    "  2. /path/to/.venv-wan/bin/pip install "
                    "git+https://github.com/Blaizzy/mlx-video.git\n"
                    "  3. Download Wan MLX weights to XGEN_WAN_MODEL_DIR.\n"
                    "See docs/video.md for full setup instructions."
                )

            video_gen: SimpleFrameVideoGenerator | WanVideoGenerator = WanVideoGenerator(
                model_dir=cfg.wan_model_dir,
                i2v_model_dir=cfg.wan_i2v_model_dir,
                wan_python=wan_python,
                num_frames=effective_frames,
                steps=steps,
                tiling=tiling,
                no_compile=no_compile,
                config=cfg,
            )
            wan_req = GenerationRequest(
                prompt=prompt,
                model=model,
                seed=seed,
                output_dir=effective_out,
                image_path=image_str,
                width=resolved_width,
                height=resolved_height,
            )
            with _render_lock(cfg):
                return video_gen.generate(wan_req)

        else:
            # mflux keyframe backend.
            if image is not None:
                raise InvalidRequestError(
                    "--image / -i is only supported with backend='wan'.\n"
                    "The mflux keyframe backend has no image-to-video (I2V) path.\n"
                    "Use backend='wan' with image=<path> for image-to-video generation."
                )

            if model not in MODEL_REGISTRY:
                from xgen.model_registry import SUPPORTED_MODELS  # noqa: PLC0415

                raise InvalidRequestError(
                    f"Unknown model {model!r}.\nSupported models: {', '.join(SUPPORTED_MODELS)}"
                )

            # Resolve per-model step/guidance defaults.
            from xgen.request_builder import _resolve_params  # noqa: PLC0415

            effective_steps, effective_guidance, effective_quantize = _resolve_params(
                model, steps, guidance=None, quantize=None, default_guidance=cfg.default_guidance
            )

            frame_gen = SimpleFrameVideoGenerator(
                num_frames=effective_frames,
                fps=effective_fps,
                config=cfg,
            )
            mflux_req = GenerationRequest(
                prompt=prompt,
                model=model,
                steps=effective_steps,
                guidance=effective_guidance,
                quantize=effective_quantize,
                width=resolved_width,
                height=resolved_height,
                seed=seed,
                output_dir=effective_out,
                raw_prompt=raw_prompt,
            )
            with _render_lock(cfg):
                return frame_gen.generate(mflux_req)

    except (InvalidRequestError, XgenError):
        raise
    except RuntimeError as exc:
        raise VideoError(str(exc)) from exc


# ---------------------------------------------------------------------------
# render_project
# ---------------------------------------------------------------------------


def render_project(
    manifest_path: str | Path,
    *,
    dry_run: bool = False,
    force: bool = False,
    shot_ids: list[str] | None = None,
    config: AppConfig | None = None,
) -> list[RenderShotResult]:
    """Render still images for all (or selected) shots in an xgen project manifest.

    Why: Exposes the project pipeline programmatically so scripts can drive
         multi-shot production without shelling out to the CLI.
    What: Loads the manifest, resolves which shots to render, calls
         render_stills() (which handles caching, dry-run, and lockfile updates),
         and returns a list of RenderShotResult dataclasses. Each result has
         .shot_id, .status ("cached"|"rendered"|"planned"|"error"), .still_path,
         and .elapsed_s.
    Test: Call with a tmp project that has one shot and a mocked generator;
         assert the returned list has one entry with status=="rendered".
         Call with dry_run=True; assert status=="planned" and generator NOT called.
         Call with nonexistent path; assert RenderProjectError raised.

    Args:
        manifest_path: Path to xgen-project.yaml (file or directory).
        dry_run: If True, plan without generating any images.
        force: If True, re-render even if a shot is already cached.
        shot_ids: Render only these shots (default: all planned/stale shots).
        config: AppConfig override for memory limits and paths.

    Returns:
        List of RenderShotResult dataclasses, one per rendered (or skipped) shot.

    Raises:
        RenderProjectError: Manifest not found, schema invalid, or shot unknown.
    """
    from xgen.project.errors import ProjectError  # noqa: PLC0415
    from xgen.project.loader import load_manifest, require_project_root  # noqa: PLC0415
    from xgen.project.orchestrator import render_stills  # noqa: PLC0415
    from xgen.project.resolve import resolve_all  # noqa: PLC0415
    from xgen.render_lock import render_lock as _render_lock  # noqa: PLC0415

    cfg = config or AppConfig()
    apply_model_env(cfg)

    path_arg = Path(manifest_path)
    try:
        root, mf_path = require_project_root(path_arg)
        manifest = load_manifest(mf_path)
    except ProjectError as exc:
        raise RenderProjectError(f"{exc.code}: {exc}") from exc

    # Resolve which shots to render.
    all_resolved = resolve_all(manifest)

    if shot_ids is not None:
        id_set = set(shot_ids)
        missing = id_set - {r.shot_id for r in all_resolved}
        if missing:
            raise RenderProjectError(f"Shot(s) not found in manifest: {', '.join(sorted(missing))}")
        selected_ids = [r.shot_id for r in all_resolved if r.shot_id in id_set]
    else:
        # Default: render all planned/stale shots (idempotent).
        from xgen.project.hashing import hash_resolved_shot as _hrshot  # noqa: PLC0415
        from xgen.project.lockfile import classify_shot, load_lockfile  # noqa: PLC0415

        lockfile = load_lockfile(root)
        selected_ids = []
        for r in all_resolved:
            h = _hrshot(r, root)
            e = lockfile.shots.get(r.shot_id)
            status, _ = classify_shot(h, e, root)
            if status in ("planned", "stale", "error"):
                selected_ids.append(r.shot_id)

    if not selected_ids:
        return []

    if dry_run:
        return render_stills(
            manifest,
            root,
            selected_ids,
            cfg,
            force=force,
            dry_run=True,
        )

    with _render_lock(cfg):
        return render_stills(
            manifest,
            root,
            selected_ids,
            cfg,
            force=force,
            dry_run=False,
        )
