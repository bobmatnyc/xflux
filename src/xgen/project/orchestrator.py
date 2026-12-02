"""Still-render and clip orchestrator for the xgen narrative pipeline (P2/P3).

Why: Centralises all "do the actual generation" logic — hash computation, cache
     checking, continuity lookups, dry-run, Strategy A/B dispatch, generator
     lazy-load, canonical path move, lockfile update, and film assembly — so
     cli.py only drives parameters and the generator layer stays pure.
What: Provides:
     - render_shot_still / render_stills  — P2 still generation
     - render_shot_clip  / render_clips   — P3 clip generation (none/kenburns/wan)
     - assemble_film                      — P3 ffmpeg concat to final film
     All generators are lazy-imported so that importing this module never triggers
     mflux loading (keeps --help fast, smoke tests clean).
Test: All tests must be offline (no GPU, no model). Mock generators at the lazy-
     import seam. Verify cache hits, --dry-run, --force, strategy dispatch, and
     error results. See tests/project/test_clip_orchestrator.py.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from xgen.models import GenerationRequest
from xgen.project.errors import ErrorCode
from xgen.project.hashing import hash_clip, hash_film, hash_resolved_shot
from xgen.project.hashing import hash_short as _hash_short
from xgen.project.lockfile import (
    LockFile,
    ShotArtifact,
    classify_shot,
    record_render_failure,
    update_lockfile_after_clip,
    update_lockfile_after_film,
    update_lockfile_after_still,
)
from xgen.project.output import clip_path as _clip_path
from xgen.project.output import film_path as _film_path
from xgen.project.output import still_path as _still_path
from xgen.project.resolve import ResolvedShot, resolve_all
from xgen.project.schema import MotionMethod

if TYPE_CHECKING:
    from xgen.config import AppConfig
    from xgen.project.schema import OutputConfig, ProjectManifest


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class RenderShotResult:
    """Outcome of rendering (or skipping) one shot's still image.

    Why: Structured result lets the CLI emit --json output and the orchestrator
         aggregate pass/fail counts without parsing strings.
    What: status is one of "cached", "rendered", "planned" (dry-run), "error".
         cached=True means the generator was NOT called. elapsed_s measures
         wall time from hash-check to return.
    Test: Instantiate; assert .shot_id and .status are set correctly.
    """

    shot_id: str
    status: str  # "cached" | "rendered" | "planned" | "error"
    still_path: Path | None
    cached: bool
    elapsed_s: float
    error: str | None = None


# ---------------------------------------------------------------------------
# ref_strength → (steps, guidance, prompt_prefix) recipe
# ---------------------------------------------------------------------------

# High/medium/low breakpoints for the qwen-edit ref_strength recipe.
# These are INITIAL values to tune at the P2 risk gate.
_REF_STRENGTH_HIGH = 0.7
_REF_STRENGTH_MED = 0.3


def _ref_strength_to_params(ref_strength: float) -> tuple[int, float, str]:
    """Map ref_strength to (steps, guidance, prompt_prefix) for qwen-edit.

    Why: qwen-edit has no strength slider; we encode faithfulness levels as a
         recipe: more steps + an identity-preservation prompt prefix for high
         strength, fewer steps and no prefix for low. INITIAL VALUES — tune at
         the P2 risk gate after test renders.
    What: Returns (steps, guidance, prompt_prefix) based on ref_strength range:
         >= 0.7 → (6, 5.0, "keep the same character identity, only change the scene: ")
         0.3–0.69 → (4, 4.0, "")
         < 0.3  → (3, 3.5, "")
    Test: _ref_strength_to_params(0.9)[0] == 6 and [2] != "".
         _ref_strength_to_params(0.5)[0] == 4 and [2] == "".
         _ref_strength_to_params(0.1)[0] == 3 and [2] == "".
    """
    if ref_strength >= _REF_STRENGTH_HIGH:
        return 6, 5.0, "keep the same character identity, only change the scene: "
    if ref_strength >= _REF_STRENGTH_MED:
        return 4, 4.0, ""
    return 3, 3.5, ""


# ---------------------------------------------------------------------------
# Request builder (Strategy A vs B)
# ---------------------------------------------------------------------------


def _build_still_request(
    resolved: ResolvedShot,
    project_root: Path,
    out_dir: Path,
    *,
    preview: bool = False,
) -> GenerationRequest:
    """Build a GenerationRequest from a ResolvedShot using Strategy A or B.

    Why: Centralises the A/B dispatch so render_shot_still is easier to read
         and the strategy logic is independently testable.
    What: Strategy selection:
         preview=True → Strategy B (t2i, preview model/dims, no image_path).
         elif resolved.ref_paths → Strategy A (qwen-edit, image_path=abs ref,
           _ref_strength_to_params applies steps/guidance/prefix).
         else → Strategy B (t2i, model=resolved.model, registry defaults).
         In all cases: seed=resolved.seed, output_dir=out_dir, metadata=False.
    Test: With ref_paths and preview=False → model=="qwen-edit", image_path set.
         With ref_paths and preview=True → model==preview_model, image_path None.
         Without ref_paths → model==resolved.model, image_path None.
         Strategy A prompt includes prefix when ref_strength is high.
    """
    if preview:
        # Strategy B — preview t2i (fast proofing pass, no editing)
        return GenerationRequest(
            prompt=resolved.prompt,
            seed=resolved.seed,
            width=resolved.preview_width,
            height=resolved.preview_height,
            steps=resolved.preview_steps,
            guidance=3.5,
            model=resolved.preview_model or "zimage-turbo",
            output_dir=out_dir,
            metadata=False,
        )

    if resolved.ref_paths:
        # Strategy A — qwen-edit reference conditioning
        steps, guidance, prefix = _ref_strength_to_params(resolved.ref_strength)
        prompt = prefix + resolved.prompt if prefix else resolved.prompt
        abs_ref = str(project_root / resolved.ref_paths[0])
        return GenerationRequest(
            prompt=prompt,
            seed=resolved.seed,
            width=resolved.width,
            height=resolved.height,
            steps=steps,
            guidance=guidance,
            model=resolved.edit_model,
            image_path=abs_ref,
            output_dir=out_dir,
            metadata=False,
        )

    # Strategy B — t2i (no reference image)
    from xgen.model_registry import MODEL_REGISTRY  # noqa: PLC0415

    spec = MODEL_REGISTRY.get(resolved.model)
    default_steps = spec.default_steps if spec else 4
    default_guidance = spec.default_guidance if spec else 3.5
    return GenerationRequest(
        prompt=resolved.prompt,
        seed=resolved.seed,
        width=resolved.width,
        height=resolved.height,
        steps=default_steps,
        guidance=default_guidance if default_guidance is not None else 3.5,
        model=resolved.model,
        output_dir=out_dir,
        metadata=False,
    )


# ---------------------------------------------------------------------------
# Single-shot render
# ---------------------------------------------------------------------------


def render_shot_still(
    resolved: ResolvedShot,
    project_root: Path,
    lockfile: LockFile,
    config: AppConfig,
    *,
    force: bool = False,
    preview: bool = False,
    dry_run: bool = False,
    output_cfg: OutputConfig | None = None,
) -> RenderShotResult:
    """Render (or skip) the still image for one resolved shot.

    Why: Single-shot rendering is the atomic unit of the pipeline; isolating it
         makes caching, continuity, and error recovery testable independently.
    What: Computes the content hash, checks the cache (unless --force), handles
         dry-run, resolves continuity (prior-shot still as edit base), builds the
         GenerationRequest (Strategy A or B), lazy-imports MFluxImageGenerator,
         generates, moves the result to the canonical still_path, and returns a
         RenderShotResult. On any generation exception: returns error result.
    Test: With a cache-hit entry → cached=True, generator NOT called.
         --force bypasses cache → generator IS called.
         --dry-run → generator NOT called, status=="planned".
         continuity_from set, no prior still → status=="error", E_STILL_MISSING.
         Normal render → generator called once, still_path exists after move.
    """
    start = time.monotonic()

    # 1. Compute content hash and canonical output path.
    current_hash = hash_resolved_shot(resolved, project_root)
    hs = _hash_short(current_hash)
    canon_path = _still_path(resolved.shot_id, hs, project_root, output_cfg, preview=preview)

    # 2. Cache check (skip if fresh + artifact present, unless --force).
    entry = lockfile.shots.get(resolved.shot_id)
    status, _reason = classify_shot(current_hash, entry, project_root)

    if not force and status in ("stills-ready", "video-ready") and canon_path.exists():
        return RenderShotResult(
            shot_id=resolved.shot_id,
            status="cached",
            still_path=canon_path,
            cached=True,
            elapsed_s=time.monotonic() - start,
        )

    # 3. Dry-run: return plan without loading any model.
    if dry_run:
        return RenderShotResult(
            shot_id=resolved.shot_id,
            status="planned",
            still_path=canon_path,
            cached=False,
            elapsed_s=time.monotonic() - start,
        )

    # 4. Continuity: use the prior shot's still as the edit base (overrides ref).
    continuity_image_path: str | None = None
    if resolved.continuity_from is not None:
        prior_entry = lockfile.shots.get(resolved.continuity_from)
        if prior_entry is None or prior_entry.still is None:
            return RenderShotResult(
                shot_id=resolved.shot_id,
                status="error",
                still_path=None,
                cached=False,
                elapsed_s=time.monotonic() - start,
                error=(
                    f"{ErrorCode.E_STILL_MISSING}: prior shot "
                    f"'{resolved.continuity_from}' has no rendered still; "
                    "render it first"
                ),
            )
        prior_still = project_root / prior_entry.still.path
        if not prior_still.exists():
            return RenderShotResult(
                shot_id=resolved.shot_id,
                status="error",
                still_path=None,
                cached=False,
                elapsed_s=time.monotonic() - start,
                error=(
                    f"{ErrorCode.E_STILL_MISSING}: prior shot still file missing at {prior_still}"
                ),
            )
        continuity_image_path = str(prior_still)

    # 5. Build request (Strategy A or B), then override image_path for continuity.
    out_dir = canon_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    req = _build_still_request(resolved, project_root, out_dir, preview=preview)

    if continuity_image_path is not None:
        # Continuity overrides the ref as the edit base.
        req = req.model_copy(
            update={
                "image_path": continuity_image_path,
                "model": resolved.edit_model,
            }
        )

    # 6. Generate — lazy-import MFluxImageGenerator to keep module import fast.
    try:
        from xgen.generators.image import MFluxImageGenerator  # noqa: PLC0415

        gen = MFluxImageGenerator(config=config)
        result = gen.generate(req)
    except Exception as exc:
        return RenderShotResult(
            shot_id=resolved.shot_id,
            status="error",
            still_path=None,
            cached=False,
            elapsed_s=time.monotonic() - start,
            error=str(exc),
        )

    # 7. Move generated file to the canonical pipeline path.
    if result.path.resolve() != canon_path.resolve():
        result.path.rename(canon_path)

    return RenderShotResult(
        shot_id=resolved.shot_id,
        status="rendered",
        still_path=canon_path,
        cached=False,
        elapsed_s=time.monotonic() - start,
    )


# ---------------------------------------------------------------------------
# Batch render
# ---------------------------------------------------------------------------


def render_stills(
    manifest: ProjectManifest,
    project_root: Path,
    shot_ids: list[str],
    config: AppConfig,
    *,
    force: bool = False,
    preview: bool = False,
    dry_run: bool = False,
    overridden_shots: list[ResolvedShot] | None = None,
) -> list[RenderShotResult]:
    """Resolve and render stills for a list of shot ids in storyboard order.

    Why: Storyboard order is required for continuity: a shot that references
         continuity_from must always render AFTER its predecessor.
    What: Resolves the full manifest via resolve_all (or uses overridden_shots
         when provided, e.g. for the --motion override), filters to shot_ids,
         renders each in storyboard order, updates the lockfile after each
         success (or records failure), and returns the full result list.
         The lockfile is mutated in-place across shots so continuity lookups
         see stills rendered within the same batch.
    Test: Build a minimal manifest, call render_stills; assert result list has
         one entry per requested shot_id. With --dry-run, assert no generator
         was called. With --force, assert cached shots are re-rendered.
    """
    from xgen.project.lockfile import load_lockfile, save_lockfile  # noqa: PLC0415

    # Resolve all shots in storyboard order (or use the override-applied list).
    all_resolved = overridden_shots if overridden_shots is not None else resolve_all(manifest)

    # Filter to requested shots, preserving storyboard order.
    id_set = set(shot_ids)
    selected = [r for r in all_resolved if r.shot_id in id_set]

    # Load the current lockfile.
    lockfile = load_lockfile(project_root)

    # Get output config from the manifest defaults (binary/descriptor segmentation).
    output_cfg: OutputConfig | None = manifest.project.defaults.output

    results: list[RenderShotResult] = []
    for resolved in selected:
        shot_result = render_shot_still(
            resolved,
            project_root,
            lockfile,
            config,
            force=force,
            preview=preview,
            dry_run=dry_run,
            output_cfg=output_cfg,
        )
        results.append(shot_result)

        if dry_run:
            continue

        if shot_result.status == "rendered" and shot_result.still_path is not None:
            still_rel = shot_result.still_path.relative_to(project_root)
            artifact = ShotArtifact(
                path=still_rel,
                hash=hash_resolved_shot(resolved, project_root),
                seed=resolved.seed,
            )
            lockfile = update_lockfile_after_still(lockfile, resolved.shot_id, artifact)
            save_lockfile(lockfile, project_root)
        elif shot_result.status == "error":
            lockfile = record_render_failure(lockfile, resolved.shot_id)
            save_lockfile(lockfile, project_root)
        # "cached" shots: no lockfile update needed (already correct).

    return results


# ---------------------------------------------------------------------------
# P3 — Clip render result
# ---------------------------------------------------------------------------


@dataclass
class RenderClipResult:
    """Outcome of rendering (or skipping) one shot's video clip.

    Why: Structured result lets the CLI emit --json output and the orchestrator
         aggregate pass/fail counts without parsing strings.
    What: status is one of "cached", "rendered", "planned" (dry-run), "error".
         cached=True means no generator or subprocess was invoked.
         elapsed_s measures wall time from hash-check to return.
    Test: Instantiate; assert .shot_id and .status are set correctly.
    """

    shot_id: str
    status: str  # "cached" | "rendered" | "planned" | "error"
    clip_path: Path | None
    cached: bool
    elapsed_s: float
    error: str | None = None


# ---------------------------------------------------------------------------
# P3 — Single-shot clip render
# ---------------------------------------------------------------------------


def render_shot_clip(
    resolved: ResolvedShot,
    project_root: Path,
    lockfile: LockFile,
    config: AppConfig,
    *,
    force: bool = False,
    dry_run: bool = False,
    tiling: bool = False,
    no_compile: bool = False,
    output_cfg: OutputConfig | None = None,
) -> RenderClipResult:
    """Render (or skip) the video clip for one resolved shot.

    Why: Encapsulates the full clip pipeline for a single shot — hash, cache,
         dry-run, strategy dispatch (none/kenburns/wan), lockfile update — so
         the batch function and CLI are thin wrappers.
    What: Steps:
         1. Require still: entry must exist and file present, else E_STILL_MISSING.
         2. Build filtergraph (kenburns) or "" (other strategies).
         3. Compute clip hash; canonical clip path.
         4. Cache check: skip if fresh + file present (unless --force).
         5. Dry-run: return "planned" without generation.
         6. Auto-enable tiling when backend=wan and width >= 832 (avoids ~100 GB OOM).
         7. Strategy dispatch:
            - none  → SimpleFrameVideoGenerator T2V keyframes (lazy import).
            - kenburns → ffmpeg zoompan applied to the still (no model).
            - wan (or requires_wan) → WanVideoGenerator I2V with still as image (lazy import).
            - interpolate → ffmpeg minterpolate between the start still and an end
              still (rendered inline with seed+1 if absent), no GPU at clip time.
         8. Rename output to canonical clip path, update lockfile.
         Wraps generation with render_lock (not for dry-run).
         Maps WanVideoGenerator RuntimeError to E_BACKEND_UNAVAILABLE.
    Test: See tests/project/test_clip_orchestrator.py.
    """
    from xgen.project.camera import render_camera  # noqa: PLC0415
    from xgen.project.tween import (  # noqa: PLC0415
        build_interpolate_filtergraph,
        build_kenburns_filtergraph,
    )

    start = time.monotonic()
    shot_id = resolved.shot_id

    # 1. Require a rendered still.
    entry = lockfile.shots.get(shot_id)
    if entry is None or entry.still is None:
        return RenderClipResult(
            shot_id=shot_id,
            status="error",
            clip_path=None,
            cached=False,
            elapsed_s=time.monotonic() - start,
            error=f"{ErrorCode.E_STILL_MISSING}: shot '{shot_id}' has no rendered still; "
            "render stills first",
        )
    abs_still = project_root / entry.still.path
    if not abs_still.exists():
        return RenderClipResult(
            shot_id=shot_id,
            status="error",
            clip_path=None,
            cached=False,
            elapsed_s=time.monotonic() - start,
            error=f"{ErrorCode.E_STILL_MISSING}: still file missing at {abs_still}",
        )

    # 2. Determine motion strategy and build supporting parameters.
    motion_method = resolved.motion_method

    # Evaluate camera motion params (needed for kenburns filtergraph and wan_cue).
    motion_params: dict[str, object] = {}
    requires_wan = False
    if resolved.camera is not None:
        _frag, motion_params = render_camera(
            resolved.camera,
            frames=resolved.video_frames,
            seed=resolved.seed,
        )
        requires_wan = bool(motion_params.get("requires_wan", False))

    still_hash = entry.still.hash

    # 2a. Interpolate tier: require a second (end) still to tween toward. Render it
    #     inline (seed+1, cached in the lockfile) when absent, then fold its content
    #     hash into the clip hash so editing either still invalidates the clip.
    end_still_hash = ""
    abs_end_still: Path | None = None
    if motion_method == MotionMethod.interpolate:
        if resolved.keyframes is None or resolved.keyframes.end is None:
            return RenderClipResult(
                shot_id=shot_id,
                status="error",
                clip_path=None,
                cached=False,
                elapsed_s=time.monotonic() - start,
                error=f"{ErrorCode.E_MANIFEST_INVALID}: interpolate requires keyframes.end; "
                "add 'keyframes.end' to the shot",
            )
        end_artifact = entry.end_still
        end_exists = end_artifact is not None and (project_root / end_artifact.path).exists()
        # render_lock guards the end-still model load (LOW-8); cheap to import here.
        from xgen.render_lock import render_lock as _render_lock  # noqa: PLC0415

        if not end_exists and not dry_run:
            # HIGH-2: wrap in try/except so exceptions return an error result, not raise.
            try:
                with _render_lock(config):  # LOW-8: acquire lock around model load
                    lockfile, end_artifact = _render_end_still(
                        resolved, project_root, config, output_cfg, lockfile
                    )
            except Exception as exc:
                return RenderClipResult(
                    shot_id=shot_id,
                    status="error",
                    clip_path=None,
                    cached=False,
                    elapsed_s=time.monotonic() - start,
                    error=f"end-still render failed: {exc}",
                )
        elif not end_exists and dry_run:
            # MEDIUM-6: compute deterministic sentinel so planned hash == eventual real hash.
            import dataclasses as _dc  # noqa: PLC0415

            end_resolved_s = _dc.replace(resolved, seed=resolved.seed + 1)
            if resolved.keyframes and resolved.keyframes.end:
                kf_s = resolved.keyframes.end
                if kf_s.camera is not None:
                    end_resolved_s = _dc.replace(end_resolved_s, camera=kf_s.camera)
                sfx: list[str] = []
                if kf_s.pose:
                    sfx.append(kf_s.pose)
                if kf_s.action:
                    sfx.append(kf_s.action)
                if sfx:
                    end_resolved_s = _dc.replace(
                        end_resolved_s,
                        prompt=resolved.prompt.rstrip("., ;") + "; end-frame: " + ", ".join(sfx),
                    )
            end_still_hash = hash_resolved_shot(end_resolved_s, project_root)
        if end_artifact is not None and (project_root / end_artifact.path).exists():
            abs_end_still = project_root / end_artifact.path
            end_still_hash = end_artifact.hash

    # Build filtergraph: kenburns → zoompan; interpolate → minterpolate; else empty.
    filtergraph = ""
    if motion_method == MotionMethod.kenburns:
        filtergraph = build_kenburns_filtergraph(
            motion_params,
            resolved.width,
            resolved.height,
            resolved.video_frames,
            resolved.video_fps,
        )
    elif motion_method == MotionMethod.interpolate:
        filtergraph = build_interpolate_filtergraph(resolved.video_fps)

    # 3. Compute clip hash and canonical output path.
    clip_h = hash_clip(
        still_hash,
        resolved,
        tiling=tiling,
        no_compile=no_compile,
        filtergraph=filtergraph,
        end_still_hash=end_still_hash,
    )
    hs = _hash_short(clip_h)
    canon = _clip_path(shot_id, hs, project_root, output_cfg)

    # 4. Cache check.
    if (
        not force
        and entry.clip is not None
        and _hash_short(entry.clip.hash) == hs
        and canon.exists()
    ):
        return RenderClipResult(
            shot_id=shot_id,
            status="cached",
            clip_path=canon,
            cached=True,
            elapsed_s=time.monotonic() - start,
        )

    # 5. Dry-run.
    if dry_run:
        return RenderClipResult(
            shot_id=shot_id,
            status="planned",
            clip_path=canon,
            cached=False,
            elapsed_s=time.monotonic() - start,
        )

    # 7. Auto-enable tiling for Wan at high resolution (avoids ~100 GB OOM).
    effective_tiling = tiling
    if (motion_method == MotionMethod.wan or requires_wan) and resolved.width >= 832:
        effective_tiling = True

    # Ensure output directory exists before generation.
    canon.parent.mkdir(parents=True, exist_ok=True)

    # 8. Strategy dispatch under render_lock.
    from xgen.render_lock import render_lock  # noqa: PLC0415

    try:
        with render_lock(config):
            generated_path = _dispatch_clip_strategy(
                motion_method=motion_method,
                requires_wan=requires_wan,
                resolved=resolved,
                config=config,
                abs_still=abs_still,
                abs_end_still=abs_end_still,
                motion_params=motion_params,
                filtergraph=filtergraph,
                tiling=effective_tiling,
                no_compile=no_compile,
                canon=canon,
                project_root=project_root,
                output_cfg=output_cfg,
            )
    except RuntimeError as exc:
        rt_code = (
            ErrorCode.E_INTERP_BACKEND_UNAVAILABLE
            if motion_method == MotionMethod.interpolate
            else ErrorCode.E_BACKEND_UNAVAILABLE
        )
        return RenderClipResult(
            shot_id=shot_id,
            status="error",
            clip_path=None,
            cached=False,
            elapsed_s=time.monotonic() - start,
            error=f"{rt_code}: {exc}",
        )
    except Exception as exc:
        return RenderClipResult(
            shot_id=shot_id,
            status="error",
            clip_path=None,
            cached=False,
            elapsed_s=time.monotonic() - start,
            error=str(exc),
        )

    # Move to canonical path if the generator wrote elsewhere.
    if generated_path.resolve() != canon.resolve():
        generated_path.rename(canon)

    # 9. Update lockfile (immutable-update pattern: capture return value, then save).
    clip_rel = canon.relative_to(project_root)
    clip_artifact = ShotArtifact(path=clip_rel, hash=clip_h, seed=resolved.seed)
    updated_lockfile = update_lockfile_after_clip(lockfile, shot_id, clip_artifact)
    from xgen.project.lockfile import save_lockfile as _save_lockfile  # noqa: PLC0415

    _save_lockfile(updated_lockfile, project_root)

    return RenderClipResult(
        shot_id=shot_id,
        status="rendered",
        clip_path=canon,
        cached=False,
        elapsed_s=time.monotonic() - start,
    )


def _dispatch_clip_strategy(
    *,
    motion_method: MotionMethod,
    requires_wan: bool,
    resolved: ResolvedShot,
    config: AppConfig,
    abs_still: Path,
    motion_params: dict[str, object],
    filtergraph: str,
    tiling: bool,
    no_compile: bool,
    canon: Path,
    project_root: Path,
    output_cfg: OutputConfig | None,
    abs_end_still: Path | None = None,
) -> Path:
    """Dispatch the clip generation to the appropriate backend and return output path.

    Why: Separates the dispatch logic from render_shot_clip so it can be tested
         independently and kept within the 20-line complexity limit.
    What: Dispatches to:
         - kenburns: ffmpeg-only zoompan (no model import).
         - interpolate: ffmpeg minterpolate between abs_still and abs_end_still
           (no model import); requires abs_end_still to be set.
         - none: SimpleFrameVideoGenerator T2V keyframes (lazy import).
         - wan (or requires_wan): WanVideoGenerator I2V with abs_still as image.
    Test: Called indirectly via render_shot_clip tests.
    """
    if motion_method == MotionMethod.kenburns:
        return _run_kenburns_ffmpeg(
            abs_still=abs_still,
            filtergraph=filtergraph,
            canon=canon,
            video_fps=resolved.video_fps,
            num_frames=resolved.video_frames,
        )

    if motion_method == MotionMethod.interpolate:
        if abs_end_still is None:
            raise RuntimeError("interpolate requires abs_end_still")
        return _run_interpolate_ffmpeg(
            start_still=abs_still,
            end_still=abs_end_still,
            filtergraph=filtergraph,
            canon=canon,
            video_fps=resolved.video_fps,
            num_frames=resolved.video_frames,
        )

    if motion_method == MotionMethod.wan or requires_wan:
        from xgen.project.tween import build_wan_prompt  # noqa: PLC0415

        dutch_raw = motion_params.get("dutch_deg", 0.0)
        dutch_deg = float(dutch_raw) if isinstance(dutch_raw, int | float) else 0.0
        wan_prompt = build_wan_prompt(resolved.prompt, motion_params, dutch_deg)

        from xgen.generators.video import WanVideoGenerator  # noqa: PLC0415

        gen = WanVideoGenerator(
            config=config,
            tiling=tiling,
            no_compile=no_compile,
            num_frames=resolved.video_frames,
        )
        req = GenerationRequest(
            prompt=wan_prompt,
            seed=resolved.seed,
            width=resolved.width,
            height=resolved.height,
            model=resolved.video_backend,
            output_dir=canon.parent,
            image_path=str(abs_still),
            metadata=False,
        )
        result = gen.generate(req)
        return result.path

    # motion_method == MotionMethod.none: T2V keyframe assembly.
    from xgen.generators.video import SimpleFrameVideoGenerator  # noqa: PLC0415

    gen_simple = SimpleFrameVideoGenerator(
        num_frames=resolved.video_frames,
        fps=resolved.video_fps,
        config=config,
    )
    req_t2v = GenerationRequest(
        prompt=resolved.prompt,
        seed=resolved.seed,
        width=resolved.width,
        height=resolved.height,
        model=resolved.model,
        output_dir=canon.parent,
        metadata=False,
    )
    result_t2v = gen_simple.generate(req_t2v)
    return result_t2v.path


def _run_kenburns_ffmpeg(
    *,
    abs_still: Path,
    filtergraph: str,
    canon: Path,
    video_fps: int,
    num_frames: int,
) -> Path:
    """Run ffmpeg to produce a Ken-Burns clip from a still image.

    Why: Ken-Burns is ffmpeg-only — no model import, no GPU needed. This helper
         isolates the subprocess call so it can be mocked in tests independently
         from WanVideoGenerator and SimpleFrameVideoGenerator.
    What: If filtergraph is "null" (static), uses -vf copy for zero-overhead output.
         Otherwise, applies the zoompan filtergraph. Raises RuntimeError if ffmpeg
         is absent or if the subprocess exits non-zero.
    Test: Mock subprocess.run; assert the correct --vf arg is in the command.
         Mock shutil.which to return None; assert RuntimeError is raised.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg is not installed; cannot produce Ken-Burns clip. "
            "Install ffmpeg (e.g. 'brew install ffmpeg' on macOS) and re-run."
        )

    canon.parent.mkdir(parents=True, exist_ok=True)

    # Use a temp path for intermediate output to avoid a partial canon on failure.
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=canon.parent, delete=False) as tmp_f:
        tmp_path = Path(tmp_f.name)

    try:
        vf_arg = filtergraph if filtergraph and filtergraph != "null" else "null"
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-loop",
            "1",
            "-i",
            str(abs_still),
            "-vf",
            vf_arg,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(video_fps),
            "-frames:v",
            str(num_frames),
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode != 0:
            stderr_text = proc.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg Ken-Burns failed (exit {proc.returncode}):\n{stderr_text}")
        return tmp_path
    except Exception:
        # Clean up temp file on any failure.
        if tmp_path.exists():
            tmp_path.unlink()
        raise


# ---------------------------------------------------------------------------
# P3.5 — Interpolate tier: end-still rendering + minterpolate ffmpeg
# ---------------------------------------------------------------------------


def _end_still_path(
    shot_id: str,
    hash_prefix: str,
    project_root: Path,
    output_cfg: OutputConfig | None,
) -> Path:
    """Return the canonical path for the interpolate end-still artifact.

    Why: The interpolate tier needs a second still that must coexist with the
         start still without colliding on the filesystem.
    What: Reuses _still_path's directory/naming, then appends an '_end' suffix to
         the stem so e.g. s01_ab12cd34.png → s01_ab12cd34_end.png.
    Test: _end_still_path("s01", "ab12cd34", root, None).name ==
         "s01_ab12cd34_end.png" and its parent matches _still_path's parent.
    """
    base = _still_path(shot_id, hash_prefix, project_root, output_cfg)
    return base.with_name(base.stem + "_end" + base.suffix)


def _render_end_still(
    resolved: ResolvedShot,
    project_root: Path,
    config: AppConfig,
    output_cfg: OutputConfig | None,
    lockfile: LockFile,
) -> tuple[LockFile, ShotArtifact]:
    """Render the interpolate end still inline and record it in the lockfile.

    Why: The interpolate tier tweens from the base (start) still toward a second
         (end) still. Rendering it inline with a bumped seed (resolved.seed + 1)
         keeps the tween workflow single-command and deterministic; caching it in
         the lockfile means later runs reuse it instead of re-generating.
    What: Builds a seed-bumped copy of resolved, then applies keyframes.end
         overrides (camera, and a "; end-frame: <pose>, <action>" prompt suffix) so
         the end still has meaningfully different content from the start still
         (SEMANTIC). Builds a still GenerationRequest from it, lazy-imports
         MFluxImageGenerator, generates, moves the output to the canonical end-still
         path, then records the artifact with a PARAMS-based hash
         (hash_resolved_shot, not file bytes) so the dry-run sentinel hash matches
         this real-run hash (MEDIUM-6). Records it via update_lockfile_after_end_still,
         saves the lockfile, and returns (updated_lockfile, artifact).
    Test: Mock MFluxImageGenerator; assert the request seed == resolved.seed + 1,
         the captured prompt reflects keyframes.end.pose/action, and the returned
         artifact.path stem ends with '_end'. A lockfile reload shows end_still
         recorded for the shot. Dry-run and real-run produce the same clip hash.
    """
    import dataclasses as _dc  # noqa: PLC0415

    from xgen.generators.image import MFluxImageGenerator  # noqa: PLC0415
    from xgen.project.lockfile import save_lockfile as _save_lockfile  # noqa: PLC0415
    from xgen.project.lockfile import (  # noqa: PLC0415
        update_lockfile_after_end_still as _ulaes,
    )

    end_resolved = _dc.replace(resolved, seed=resolved.seed + 1)

    # SEMANTIC: apply keyframes.end overrides so end still has meaningfully
    # different content (camera/framing, pose, action) from the start still.
    if resolved.keyframes and resolved.keyframes.end:
        kf_end = resolved.keyframes.end
        if kf_end.camera is not None:
            end_resolved = _dc.replace(end_resolved, camera=kf_end.camera)
        prompt_suffix: list[str] = []
        if kf_end.pose:
            prompt_suffix.append(kf_end.pose)
        if kf_end.action:
            prompt_suffix.append(kf_end.action)
        if prompt_suffix:
            end_prompt = resolved.prompt.rstrip("., ;") + "; end-frame: " + ", ".join(prompt_suffix)
            end_resolved = _dc.replace(end_resolved, prompt=end_prompt)

    end_hs = _hash_short(hash_resolved_shot(end_resolved, project_root))
    end_canon = _end_still_path(resolved.shot_id, end_hs, project_root, output_cfg)
    end_canon.parent.mkdir(parents=True, exist_ok=True)

    end_req = _build_still_request(end_resolved, project_root, end_canon.parent)
    gen = MFluxImageGenerator(config=config)
    result = gen.generate(end_req)
    if result.path.resolve() != end_canon.resolve():
        result.path.rename(end_canon)

    # Use params-based hash so dry-run sentinel (computed without I/O) matches
    # the hash recorded here. Content addressing remains deterministic because
    # hash_resolved_shot covers all generation inputs (seed, prompt, camera, refs).
    params_hash = hash_resolved_shot(end_resolved, project_root)
    artifact = ShotArtifact(
        path=end_canon.relative_to(project_root),
        hash=params_hash,
        seed=resolved.seed + 1,
    )
    updated = _ulaes(lockfile, resolved.shot_id, artifact)
    _save_lockfile(updated, project_root)
    return updated, artifact


def _run_interpolate_ffmpeg(
    *,
    start_still: Path,
    end_still: Path,
    filtergraph: str,
    canon: Path,
    video_fps: int,
    num_frames: int,
) -> Path:
    """Run ffmpeg to produce a motion-interpolated clip from two stills.

    Why: The interpolate tier uses ffmpeg minterpolate (mi_mode=mci) between a start
         still and end still, requiring no generative model and no GPU.
         Isolating the subprocess call allows independent mocking in tests.
    What: Feeds each still as a looped input with -t duration only (NO -r on inputs).
         Setting -r 1 on a looped still with a sub-second -t causes ffmpeg to round the
         segment to ZERO frames and write an empty mp4 (silent failure, exit 0). Omitting
         -r lets ffmpeg use its default input rate, so -t half_dur produces a non-empty
         segment; the output -frames:v cap then delivers exactly num_frames. Each still
         covers half the target duration (num_frames / (2 * video_fps) seconds).
         Concatenates the two timed inputs via filter_complex concat, applies the
         minterpolate filtergraph, and caps output at -frames:v num_frames at -r video_fps.
         Uses a temp file to avoid partial canon on failure.
         Raises RuntimeError if ffmpeg is absent or exits non-zero (includes stderr).
    Test: Mock subprocess.run; assert start_still, end_still, and "minterpolate" in cmd args.
         Assert -t appears for BOTH inputs. Assert "-r 1" sequence is NOT present anywhere
         on inputs (only the output -r video_fps is allowed).
         Mock shutil.which to return None → RuntimeError raised.
         Mock subprocess.run returning returncode=1 → RuntimeError with stderr.
         Integration: real ffmpeg + ffprobe must report nb_read_frames == num_frames.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg is not installed; cannot produce interpolated clip. "
            "Install ffmpeg (e.g. 'brew install ffmpeg' on macOS) and re-run."
        )

    canon.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=canon.parent, delete=False) as tmp_f:
        tmp_path = Path(tmp_f.name)

    try:
        # Each still spans half the target duration so concat = num_frames/video_fps seconds.
        half_dur = num_frames / (2 * video_fps)
        # Concat two timed inputs then apply minterpolate.
        filter_complex = f"[0:v][1:v]concat=n=2:v=1:a=0[cat];[cat]{filtergraph}[out]"
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-loop",
            "1",
            "-t",
            f"{half_dur:.6f}",
            "-i",
            str(start_still),
            "-loop",
            "1",
            "-t",
            f"{half_dur:.6f}",
            "-i",
            str(end_still),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-frames:v",
            str(num_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(video_fps),
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode != 0:
            stderr_text = proc.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(
                f"ffmpeg interpolate failed (exit {proc.returncode}):\n{stderr_text}"
            )
        return tmp_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


# ---------------------------------------------------------------------------
# P3 — Batch clip render
# ---------------------------------------------------------------------------


def render_clips(
    manifest: ProjectManifest,
    project_root: Path,
    shot_ids: list[str],
    config: AppConfig,
    *,
    force: bool = False,
    dry_run: bool = False,
    tiling: bool = False,
    no_compile: bool = False,
    overridden_shots: list[ResolvedShot] | None = None,
) -> list[RenderClipResult]:
    """Resolve and render video clips for a list of shot ids in storyboard order.

    Why: Storyboard order matters for continuity; clips should follow the same
         ordering as stills so downstream assembly is deterministic.
    What: Resolves the full manifest via resolve_all (or uses overridden_shots
         when provided, e.g. for the --motion override or the tween command),
         filters to shot_ids, renders each in storyboard order. Saves the lockfile
         after each rendered clip (resumability: a crash mid-batch loses at most
         one shot). Does NOT call render_stills — caller must ensure stills exist.
    Test: Build a minimal manifest, call render_clips with mocked generators;
         assert result list has one entry per requested shot_id.
         Assert lockfile saved after each rendered clip.
    """
    from xgen.project.lockfile import load_lockfile, save_lockfile  # noqa: PLC0415

    all_resolved = overridden_shots if overridden_shots is not None else resolve_all(manifest)
    id_set = set(shot_ids)
    selected = [r for r in all_resolved if r.shot_id in id_set]

    lockfile = load_lockfile(project_root)
    output_cfg: OutputConfig | None = manifest.project.defaults.output

    results: list[RenderClipResult] = []
    for resolved in selected:
        clip_result = render_shot_clip(
            resolved,
            project_root,
            lockfile,
            config,
            force=force,
            dry_run=dry_run,
            tiling=tiling,
            no_compile=no_compile,
            output_cfg=output_cfg,
        )
        results.append(clip_result)

        if dry_run:
            continue

        if clip_result.status == "rendered" and clip_result.clip_path is not None:
            # render_shot_clip already saved the lockfile; reload so continuity
            # lookups in later shots see the fresh clip artifact.
            lockfile = load_lockfile(project_root)
        elif clip_result.status == "error":
            save_lockfile(lockfile, project_root)
        # "cached" shots: no lockfile update needed.

    return results


# ---------------------------------------------------------------------------
# P3 — Film assembly result + function
# ---------------------------------------------------------------------------


@dataclass
class AssembleResult:
    """Outcome of assembling clips into the final film.

    Why: Structured result for JSON output and agent consumption.
    What: film_path is None on error. num_clips is the number of clips concatenated.
         error carries an error code prefix on failure.
    Test: Instantiate; assert .film_path and .num_clips are set correctly.
    """

    film_path: Path | None
    num_clips: int
    elapsed_s: float
    error: str | None = None


def assemble_film(
    manifest: ProjectManifest,
    project_root: Path,
    config: AppConfig,
    *,
    dry_run: bool = False,
    output_cfg: OutputConfig | None = None,
) -> AssembleResult:
    """Assemble all shot clips into the final film in storyboard order.

    Why: Film assembly is deterministic ffmpeg concat; it does not need models.
         Separating it from clip render lets assemble re-run cheaply after any
         clip re-render without going through the full pipeline again.
    What: Steps:
         1. ffmpeg preflight — raises E_BACKEND_UNAVAILABLE if ffmpeg absent.
         2. Resolve all shots in storyboard order; collect each shot's clip from
            lockfile. Missing clip → error result E_CLIP_MISSING.
         3. Dry-run: return planned without ffmpeg call.
         4. Write concat list (file '<abs>' lines), run ffmpeg -f concat -c copy.
         5. Compute film hash, update lockfile, return AssembleResult.
    Test: See tests/project/test_clip_orchestrator.py.
    """
    from xgen.project.lockfile import load_lockfile, save_lockfile  # noqa: PLC0415

    start = time.monotonic()
    effective_cfg = output_cfg or manifest.project.defaults.output

    # 1. ffmpeg preflight.
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return AssembleResult(
            film_path=None,
            num_clips=0,
            elapsed_s=time.monotonic() - start,
            error=f"{ErrorCode.E_BACKEND_UNAVAILABLE}: ffmpeg is not installed; "
            "cannot assemble film. Install ffmpeg (e.g. 'brew install ffmpeg').",
        )

    # 2. Collect clip paths in storyboard order.
    all_resolved = resolve_all(manifest)
    lockfile = load_lockfile(project_root)

    clip_paths: list[Path] = []
    clip_hashes: list[str] = []
    for resolved in all_resolved:
        entry = lockfile.shots.get(resolved.shot_id)
        if entry is None or entry.clip is None:
            return AssembleResult(
                film_path=None,
                num_clips=len(clip_paths),
                elapsed_s=time.monotonic() - start,
                error=(
                    f"{ErrorCode.E_CLIP_MISSING}: shot '{resolved.shot_id}' has no clip; "
                    "run 'xgen project render --video' first"
                ),
            )
        abs_clip = project_root / entry.clip.path
        if not abs_clip.exists():
            return AssembleResult(
                film_path=None,
                num_clips=len(clip_paths),
                elapsed_s=time.monotonic() - start,
                error=(
                    f"{ErrorCode.E_CLIP_MISSING}: clip file missing at {abs_clip}; "
                    "re-render the clip and try again"
                ),
            )
        clip_paths.append(abs_clip)
        clip_hashes.append(entry.clip.hash)

    if not clip_paths:
        return AssembleResult(
            film_path=None,
            num_clips=0,
            elapsed_s=time.monotonic() - start,
            error=f"{ErrorCode.E_CLIP_MISSING}: no clips found in lockfile; "
            "run 'xgen project render --video' first",
        )

    # Canonical film path.
    film_fps = manifest.project.defaults.video.fps
    target_film_path = _film_path(manifest.project.name, project_root, effective_cfg)

    # 3. Dry-run.
    if dry_run:
        return AssembleResult(
            film_path=target_film_path,
            num_clips=len(clip_paths),
            elapsed_s=time.monotonic() - start,
        )

    # 4. Write concat list and run ffmpeg.
    target_film_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", dir=target_film_path.parent, delete=False, encoding="utf-8"
    ) as list_f:
        list_path = Path(list_f.name)
        for cp in clip_paths:
            list_f.write(f"file '{cp.absolute()}'\n")

    try:
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(target_film_path),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode != 0:
            stderr_text = proc.stderr.decode("utf-8", errors="replace")
            return AssembleResult(
                film_path=None,
                num_clips=len(clip_paths),
                elapsed_s=time.monotonic() - start,
                error=f"{ErrorCode.E_BACKEND_UNAVAILABLE}: ffmpeg concat failed "
                f"(exit {proc.returncode}):\n{stderr_text}",
            )
    finally:
        if list_path.exists():
            list_path.unlink()

    # 5. Record film in lockfile.
    film_h = hash_film(clip_hashes, film_fps)
    film_rel = target_film_path.relative_to(project_root)
    film_artifact = ShotArtifact(path=film_rel, hash=film_h)
    lockfile = update_lockfile_after_film(lockfile, film_artifact)
    save_lockfile(lockfile, project_root)

    return AssembleResult(
        film_path=target_film_path,
        num_clips=len(clip_paths),
        elapsed_s=time.monotonic() - start,
    )
