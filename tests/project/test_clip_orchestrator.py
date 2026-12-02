"""Tests for P3 clip render and film assembly in xgen.project.orchestrator (offline).

Why: render_shot_clip, render_clips, and assemble_film are the compute-driving core
     of P3; every branch (strategy dispatch, cache hit/miss, --dry-run, --force,
     still-missing, interpolate deferral, film assembly, lockfile updates) must be
     proven correct without loading any model or touching a GPU.
What: Mocks WanVideoGenerator and SimpleFrameVideoGenerator at the lazy-import seam
     (xgen.generators.video.*), and patches subprocess.run for kenburns/assemble
     ffmpeg calls. All tests pass under default '-m not integration'.
Test: See individual test docstrings.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from xgen.config import AppConfig
from xgen.models import GenerationRequest, ImageResult, VideoResult
from xgen.project.hashing import hash_clip, hash_short
from xgen.project.lockfile import (
    LockFile,
    ShotArtifact,
    ShotLockEntry,
    load_lockfile,
)
from xgen.project.orchestrator import (
    _run_interpolate_ffmpeg,
    assemble_film,
    render_clips,
    render_shot_clip,
)
from xgen.project.output import clip_path as _clip_path
from xgen.project.resolve import ResolvedShot
from xgen.project.schema import (
    Keyframe,
    Keyframes,
    MotionConfig,
    MotionMethod,
    ProjectConfig,
    ProjectDefaults,
    ProjectManifest,
    Scene,
    Shot,
    VideoDefaults,
)

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _config() -> AppConfig:
    """Build an offline AppConfig (no .env, no MLX, no render lock)."""
    return AppConfig(_env_file=None, render_lock_enabled=False)


def _make_resolved(
    *,
    shot_id: str = "s01",
    shot_index: int = 0,
    motion_method: MotionMethod = MotionMethod.none,
    video_backend: str = "mflux",
    video_frames: int = 4,
    video_fps: int = 8,
    width: int = 512,
    height: int = 512,
    seed: int = 1000,
    prompt: str = "a red fox in snow",
    model: str = "zimage-turbo",
) -> ResolvedShot:
    """Construct a ResolvedShot for clip orchestrator tests."""
    return ResolvedShot(
        shot_id=shot_id,
        shot_index=shot_index,
        scene_id="town",
        character_ids=["ada"],
        model=model,
        edit_model="qwen-edit",
        width=width,
        height=height,
        seed=seed,
        video_backend=video_backend,
        video_frames=video_frames,
        video_fps=video_fps,
        prompt=prompt,
        ref_paths=[],
        ref_strength=0.75,
        motion_method=motion_method,
    )


def _make_lockfile_with_still(
    shot_id: str,
    project_root: Path,
    still_hash: str = "sha256:" + "a" * 64,
) -> tuple[LockFile, Path]:
    """Create a lockfile entry with a still on disk; returns (lockfile, still_path)."""
    still_dir = project_root / "output" / "stills"
    still_dir.mkdir(parents=True, exist_ok=True)
    still_file = still_dir / f"{shot_id}_teststill.png"
    still_file.write_bytes(b"PNG-stub")

    entry = ShotLockEntry(
        planned_hash=still_hash,
        planned_seed=1000,
        status="stills-ready",
        still=ShotArtifact(
            path=still_file.relative_to(project_root),
            hash=still_hash,
        ),
    )
    return LockFile(shots={shot_id: entry}), still_file


def _make_video_result(path: Path) -> VideoResult:
    """Build a synthetic VideoResult for a mocked video generator."""
    return VideoResult(
        path=path,
        prompt="test",
        seed=42,
        model="zimage-turbo",
        steps=4,
        guidance=3.5,
        width=512,
        height=512,
        num_frames=4,
        fps=8,
    )


def _make_minimal_manifest(*, shot_id: str = "s01") -> ProjectManifest:
    """Build a minimal single-shot manifest for film-assembly tests.

    Uses motion=none so tests can patch SimpleFrameVideoGenerator without
    worrying about the default wan strategy.
    """
    from xgen.project.schema import Character

    return ProjectManifest(
        version=1,
        project=ProjectConfig(
            name="test-film",
            description="A test project",
            defaults=ProjectDefaults(
                model="zimage-turbo",
                edit_model="qwen-edit",
                width=512,
                height=512,
                seed_base=1000,
                seed_step=100,
                video=VideoDefaults(backend="mflux", frames=4, fps=8),
            ),
        ),
        characters=[
            Character(
                id="ada",
                name="Ada",
                description="A girl with a red coat",
            )
        ],
        scenes=[
            Scene(
                id="town",
                setting="snowy town square",
                lighting="warm dusk light",
                composition="wide establishing",
                style="cinematic",
            )
        ],
        storyboard=[
            Shot(
                id=shot_id,
                scene="town",
                characters=["ada"],
                action="Ada walks forward",
                camera="slow dolly-in",
                frames=4,
                motion=MotionConfig(method=MotionMethod.none),
            )
        ],
    )


# ---------------------------------------------------------------------------
# render_shot_clip — still-missing guard
# ---------------------------------------------------------------------------


class TestRenderShotClipStillMissing:
    def test_no_lockfile_entry_returns_error(self, tmp_path: Path) -> None:
        """No lockfile entry for the shot → error result with E_STILL_MISSING.

        Why: render_shot_clip must guard against being called before the still
             render pass; a clear error is better than a cryptic path failure.
        """
        resolved = _make_resolved()
        result = render_shot_clip(resolved, tmp_path, LockFile(), _config())
        assert result.status == "error"
        assert result.error is not None
        assert "E_STILL_MISSING" in result.error

    def test_entry_but_no_still_artifact_returns_error(self, tmp_path: Path) -> None:
        """Lockfile entry exists but still artifact is None → E_STILL_MISSING."""
        resolved = _make_resolved()
        lockfile = LockFile(
            shots={
                resolved.shot_id: ShotLockEntry(
                    planned_hash="sha256:" + "a" * 64,
                    planned_seed=1000,
                    status="planned",
                )
            }
        )
        result = render_shot_clip(resolved, tmp_path, lockfile, _config())
        assert result.status == "error"
        assert result.error is not None
        assert "E_STILL_MISSING" in result.error

    def test_still_file_missing_from_disk_returns_error(self, tmp_path: Path) -> None:
        """Lockfile points to a still that doesn't exist on disk → E_STILL_MISSING."""
        resolved = _make_resolved()
        entry = ShotLockEntry(
            planned_hash="sha256:" + "a" * 64,
            planned_seed=1000,
            status="stills-ready",
            still=ShotArtifact(
                path=Path("output/stills/s01_missing.png"),
                hash="sha256:" + "a" * 64,
            ),
        )
        lockfile = LockFile(shots={resolved.shot_id: entry})
        result = render_shot_clip(resolved, tmp_path, lockfile, _config())
        assert result.status == "error"
        assert result.error is not None
        assert "E_STILL_MISSING" in result.error


# ---------------------------------------------------------------------------
# render_shot_clip — cache hit
# ---------------------------------------------------------------------------


class TestRenderShotClipCache:
    def test_cache_hit_skips_all_generation(self, tmp_path: Path) -> None:
        """Matching clip hash + clip file on disk → cached=True, no generator called.

        Why: The whole point of content-hash caching is to skip generation when
             nothing has changed. This test verifies the skip path fires.
        """
        resolved = _make_resolved(motion_method=MotionMethod.none)
        lockfile, still_file = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        still_hash = lockfile.shots[resolved.shot_id].still.hash  # type: ignore[union-attr]

        # Pre-compute the clip hash and write a fake clip file.
        clip_h = hash_clip(still_hash, resolved)
        hs = hash_short(clip_h)
        canon = _clip_path(resolved.shot_id, hs, tmp_path)
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_bytes(b"MP4-stub")

        # Inject clip artifact into lockfile entry.
        existing_entry = lockfile.shots[resolved.shot_id]
        updated_entry = existing_entry.model_copy(
            update={
                "clip": ShotArtifact(
                    path=canon.relative_to(tmp_path),
                    hash=clip_h,
                )
            }
        )
        lockfile = lockfile.model_copy(update={"shots": {resolved.shot_id: updated_entry}})

        with (
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
        ):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_wan.assert_not_called()
            mock_simple.assert_not_called()

        assert result.status == "cached"
        assert result.cached is True
        assert result.clip_path == canon

    def test_force_bypasses_cache(self, tmp_path: Path) -> None:
        """--force skips the cache check and calls the generator even if fresh.

        Why: Users may need to re-render a clip after upgrading the model weights
             without changing any manifest inputs.
        """
        resolved = _make_resolved(motion_method=MotionMethod.none)
        lockfile, still_file = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        still_hash = lockfile.shots[resolved.shot_id].still.hash  # type: ignore[union-attr]

        clip_h = hash_clip(still_hash, resolved)
        hs = hash_short(clip_h)
        canon = _clip_path(resolved.shot_id, hs, tmp_path)
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_bytes(b"MP4-stub")

        existing_entry = lockfile.shots[resolved.shot_id]
        updated_entry = existing_entry.model_copy(
            update={"clip": ShotArtifact(path=canon.relative_to(tmp_path), hash=clip_h)}
        )
        lockfile = lockfile.model_copy(update={"shots": {resolved.shot_id: updated_entry}})

        mock_video_result = _make_video_result(canon)
        with patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple:
            mock_simple.return_value.generate.return_value = mock_video_result
            result = render_shot_clip(resolved, tmp_path, lockfile, _config(), force=True)
            mock_simple.return_value.generate.assert_called_once()

        assert result.status == "rendered"


# ---------------------------------------------------------------------------
# render_shot_clip — dry run
# ---------------------------------------------------------------------------


class TestRenderShotClipDryRun:
    def test_dry_run_returns_planned(self, tmp_path: Path) -> None:
        """--dry-run returns status=='planned' without calling any generator."""
        resolved = _make_resolved(motion_method=MotionMethod.none)
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        with (
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
        ):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config(), dry_run=True)
            mock_wan.assert_not_called()
            mock_simple.assert_not_called()

        assert result.status == "planned"
        assert result.cached is False
        assert result.clip_path is not None  # canonical path is still computed


# ---------------------------------------------------------------------------
# render_shot_clip — interpolate tier (P3.5)
# ---------------------------------------------------------------------------


def _make_image_result(path: Path, req: GenerationRequest) -> ImageResult:
    """Build a synthetic ImageResult for a mocked still generator."""
    return ImageResult(
        path=path,
        prompt=req.prompt,
        seed=req.seed,
        model=req.model,
        steps=4,
        guidance=3.5,
        width=req.width,
        height=req.height,
    )


def _fake_ffmpeg_run(cmd: list[str], **kwargs: object) -> MagicMock:
    """Write the output file (cmd[-1]) and return a zero-exit proc mock."""
    out_path = Path(str(cmd[-1]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"MP4-interp")
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    return mock_proc


class TestRenderShotClipInterpolate:
    def _interp_resolved(self) -> ResolvedShot:
        """An interpolate ResolvedShot with keyframes.end set."""
        resolved = _make_resolved(motion_method=MotionMethod.interpolate)
        return replace(resolved, keyframes=Keyframes(end=Keyframe(pose="looking right")))

    def test_no_keyframe_end_returns_error(self, tmp_path: Path) -> None:
        """interpolate without keyframes.end → E_MANIFEST_INVALID (manifest is missing data)."""
        resolved = _make_resolved(motion_method=MotionMethod.interpolate)  # keyframes None
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        result = render_shot_clip(resolved, tmp_path, lockfile, _config())
        assert result.status == "error"
        assert result.error is not None
        assert "E_MANIFEST_INVALID" in result.error

    def test_renders_end_still_inline_then_interpolates(self, tmp_path: Path) -> None:
        """end_still absent → render it inline (seed+1), record it, then minterpolate."""
        resolved = self._interp_resolved()
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        captured: list[GenerationRequest] = []

        def fake_image_generate(req: GenerationRequest) -> ImageResult:
            captured.append(req)
            out = req.output_dir / "endstill_raw.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"PNG-end")
            return _make_image_result(out, req)

        with (
            patch("xgen.generators.image.MFluxImageGenerator") as mock_img,
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
            patch("subprocess.run", side_effect=_fake_ffmpeg_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            mock_img.return_value.generate.side_effect = fake_image_generate
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_img.return_value.generate.assert_called_once()
            mock_wan.assert_not_called()

        assert result.status == "rendered"
        assert result.clip_path is not None
        # End still uses seed + 1 to avoid colliding with the start still.
        assert len(captured) == 1
        assert captured[0].seed == resolved.seed + 1
        # End still recorded in the lockfile.
        reloaded = load_lockfile(tmp_path)
        assert reloaded.shots[resolved.shot_id].end_still is not None

    def test_both_stills_present_skips_inline_render(self, tmp_path: Path) -> None:
        """end_still already present → no model load; minterpolate runs directly."""
        resolved = self._interp_resolved()
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        end_file = tmp_path / "output" / "stills" / "s01_end.png"
        end_file.write_bytes(b"PNG-end")
        entry = lockfile.shots[resolved.shot_id]
        entry2 = entry.model_copy(
            update={
                "end_still": ShotArtifact(
                    path=end_file.relative_to(tmp_path),
                    hash="sha256:" + "e" * 64,
                )
            }
        )
        lockfile = lockfile.model_copy(update={"shots": {resolved.shot_id: entry2}})

        with (
            patch("xgen.generators.image.MFluxImageGenerator") as mock_img,
            patch("subprocess.run", side_effect=_fake_ffmpeg_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_img.assert_not_called()

        assert result.status == "rendered"
        assert result.clip_path is not None

    def test_cache_hit(self, tmp_path: Path) -> None:
        """Matching clip hash (with end_still_hash) + clip on disk → cached, no work."""
        from xgen.project.tween import build_interpolate_filtergraph

        resolved = self._interp_resolved()
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        still_hash = lockfile.shots[resolved.shot_id].still.hash  # type: ignore[union-attr]
        end_hash = "sha256:" + "e" * 64

        end_file = tmp_path / "output" / "stills" / "s01_end.png"
        end_file.write_bytes(b"PNG-end")

        fg = build_interpolate_filtergraph(resolved.video_fps)
        clip_h = hash_clip(still_hash, resolved, filtergraph=fg, end_still_hash=end_hash)
        hs = hash_short(clip_h)
        canon = _clip_path(resolved.shot_id, hs, tmp_path)
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_bytes(b"MP4")

        entry = lockfile.shots[resolved.shot_id]
        entry2 = entry.model_copy(
            update={
                "end_still": ShotArtifact(path=end_file.relative_to(tmp_path), hash=end_hash),
                "clip": ShotArtifact(path=canon.relative_to(tmp_path), hash=clip_h),
            }
        )
        lockfile = lockfile.model_copy(update={"shots": {resolved.shot_id: entry2}})

        with (
            patch("xgen.generators.image.MFluxImageGenerator") as mock_img,
            patch("subprocess.run") as mock_sub,
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_img.assert_not_called()
            mock_sub.assert_not_called()

        assert result.status == "cached"
        assert result.cached is True

    def test_changing_end_still_hash_changes_clip_hash(self) -> None:
        """A different end_still_hash invalidates the clip cache (different hash)."""
        resolved = self._interp_resolved()
        still = "sha256:" + "a" * 64
        h_a = hash_clip(still, resolved, filtergraph="fg", end_still_hash="sha256:" + "1" * 64)
        h_b = hash_clip(still, resolved, filtergraph="fg", end_still_hash="sha256:" + "2" * 64)
        assert h_a != h_b

    def test_end_still_request_uses_keyframes_end_overrides(self, tmp_path: Path) -> None:
        """End-still GenerationRequest reflects keyframes.end pose/camera, not the start-still params.

        Why: Without keyframes.end application, start and end stills are nearly identical
             (same prompt, same camera) — the interpolation tweens between nothing.
        What: Asserts captured end-still request has different prompt than the start still's
             prompt (because keyframes.end.pose is set).
        Test: resolved.keyframes.end.pose='looking right' → captured request prompt contains
             'looking right'; request seed == resolved.seed + 1.
        """
        resolved = self._interp_resolved()  # keyframes.end.pose='looking right'
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        captured: list[GenerationRequest] = []

        def fake_image_generate(req: GenerationRequest) -> ImageResult:
            captured.append(req)
            out = req.output_dir / "endstill_raw.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"PNG-end")
            return _make_image_result(out, req)

        with (
            patch("xgen.generators.image.MFluxImageGenerator") as mock_img,
            patch("subprocess.run", side_effect=_fake_ffmpeg_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            mock_img.return_value.generate.side_effect = fake_image_generate
            render_shot_clip(resolved, tmp_path, lockfile, _config())

        assert len(captured) == 1
        req = captured[0]
        assert req.seed == resolved.seed + 1
        # End-still prompt must include the end keyframe's pose override
        assert "looking right" in req.prompt, (
            f"End-still prompt should contain 'looking right' from keyframes.end, got: {req.prompt!r}"
        )
        # End-still prompt must differ from start-still prompt
        assert req.prompt != resolved.prompt, (
            "End still should have a different prompt than start still"
        )

    def test_dryrun_clip_hash_matches_real_run_clip_hash(self, tmp_path: Path) -> None:
        """Dry-run and real-run produce the same canonical clip path (same clip hash).

        Why: Without a sentinel, dry-run end_still_hash='' gives a different clip hash
             from the real run → the planned path never matches the rendered path.
        What: Assert dry_result.clip_path == real_result.clip_path.
        Test: Run dry-run first (no end still), then real run; clip paths must match.
        """
        resolved = self._interp_resolved()
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        # 1. Dry-run: computes sentinel-based clip hash
        dry_result = render_shot_clip(resolved, tmp_path, lockfile, _config(), dry_run=True)
        assert dry_result.status == "planned"

        def fake_image_generate(req: GenerationRequest) -> ImageResult:
            out = req.output_dir / "endstill_raw.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"PNG-end")
            return _make_image_result(out, req)

        # 2. Real run: generates end still, records params-based hash
        with (
            patch("xgen.generators.image.MFluxImageGenerator") as mock_img,
            patch("subprocess.run", side_effect=_fake_ffmpeg_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            mock_img.return_value.generate.side_effect = fake_image_generate
            real_result = render_shot_clip(resolved, tmp_path, lockfile, _config())

        assert real_result.status == "rendered"
        # The canonical clip path must match — same hash → same path
        assert dry_result.clip_path == real_result.clip_path, (
            f"dry-run path {dry_result.clip_path} != real-run path {real_result.clip_path}"
        )

    def test_end_still_render_failure_returns_error_result(self, tmp_path: Path) -> None:
        """End-still generation failure → RenderClipResult(status='error'), not raised exception.

        Why: _render_end_still was called outside try/except; any OOM or model failure
             would escape render_shot_clip instead of returning a RenderClipResult.
        What: Mock MFluxImageGenerator.generate to raise RuntimeError; assert result.status='error'.
        Test: result.status == 'error' and result.error is not None.
        """
        resolved = self._interp_resolved()
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        with patch("xgen.generators.image.MFluxImageGenerator") as mock_img:
            mock_img.return_value.generate.side_effect = RuntimeError("OOM: model too large")
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())

        assert result.status == "error"
        assert result.error is not None
        assert "OOM" in result.error or "end-still" in result.error.lower()


# ---------------------------------------------------------------------------
# _run_interpolate_ffmpeg — direct subprocess tests
# ---------------------------------------------------------------------------


class TestRunInterpolateFfmpeg:
    def test_normal_path_builds_cmd(self, tmp_path: Path) -> None:
        """cmd includes both still paths and the minterpolate filtergraph; output written."""
        start = tmp_path / "start.png"
        start.write_bytes(b"PNG")
        end = tmp_path / "end.png"
        end.write_bytes(b"PNG")
        canon = tmp_path / "out" / "clip.mp4"
        captured: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            captured.append(cmd)
            out = Path(str(cmd[-1]))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"MP4")
            mock_proc = MagicMock()
            mock_proc.returncode = 0
            return mock_proc

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            out = _run_interpolate_ffmpeg(
                start_still=start,
                end_still=end,
                filtergraph="minterpolate=mi_mode=mci:fps=8",
                canon=canon,
                video_fps=8,
                num_frames=4,
            )

        assert out.exists()
        cmd_str = " ".join(captured[0])
        assert str(start) in cmd_str
        assert str(end) in cmd_str
        assert "minterpolate" in cmd_str

    def test_ffmpeg_absent_raises(self, tmp_path: Path) -> None:
        """ffmpeg missing → RuntimeError."""
        with patch("shutil.which", return_value=None), pytest.raises(RuntimeError):
            _run_interpolate_ffmpeg(
                start_still=tmp_path / "a.png",
                end_still=tmp_path / "b.png",
                filtergraph="x",
                canon=tmp_path / "c.mp4",
                video_fps=8,
                num_frames=4,
            )

    def test_nonzero_exit_raises_with_stderr(self, tmp_path: Path) -> None:
        """Non-zero ffmpeg exit → RuntimeError including the stderr text."""

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            mock_proc = MagicMock()
            mock_proc.returncode = 1
            mock_proc.stderr = b"boom"
            return mock_proc

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
            pytest.raises(RuntimeError, match="boom"),
        ):
            _run_interpolate_ffmpeg(
                start_still=tmp_path / "a.png",
                end_still=tmp_path / "b.png",
                filtergraph="x",
                canon=tmp_path / "out" / "c.mp4",
                video_fps=8,
                num_frames=4,
            )

    def test_input_timing_set_for_both_stills(self, tmp_path: Path) -> None:
        """Both input stills have -t duration; -r 1 is intentionally absent from inputs.

        Why: Setting -r 1 on a looped still with sub-second -t causes ffmpeg to round the
             segment to ZERO frames, writing an empty mp4 (silent failure, exit 0). The
             fix is to omit -r on inputs so ffmpeg uses its default rate; -t half_dur then
             produces a non-empty segment and -frames:v delivers exactly num_frames.
             Regression test for the runtime-confirmed bug (QA observed 0 frames).
        What: Asserts the constructed cmd list contains '-t' for BOTH inputs and that the
             sequence '-r' '1' does NOT appear anywhere in the input portion of cmd.
        Test: Capture cmd args; assert '-t' appears at least twice; assert no '-r' value
             equals '1' anywhere in the command (only output -r video_fps is present).
        """
        start = tmp_path / "start.png"
        start.write_bytes(b"PNG")
        end = tmp_path / "end.png"
        end.write_bytes(b"PNG")
        canon = tmp_path / "out" / "clip.mp4"
        captured: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            captured.append(cmd)
            out = Path(str(cmd[-1]))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"MP4")
            mock_proc = MagicMock()
            mock_proc.returncode = 0
            return mock_proc

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            _run_interpolate_ffmpeg(
                start_still=start,
                end_still=end,
                filtergraph="minterpolate=mi_mode=mci:fps=12",
                canon=canon,
                video_fps=12,
                num_frames=16,
            )

        assert len(captured) == 1
        cmd = captured[0]
        # Both inputs must have -t duration
        assert cmd.count("-t") >= 2, "Both input stills need -t duration"
        # -r 1 must NOT appear on inputs — it zeroes the looped-still frame count
        r_values = [cmd[i + 1] for i, v in enumerate(cmd[:-1]) if v == "-r"]
        assert "1" not in r_values, (
            "'-r 1' found in ffmpeg cmd — this zeroes looped-still frames (silent empty mp4). "
            "Input stills must NOT have an explicit -r flag."
        )
        # Verify duration math: half_dur = 16 / (2*12) = 0.666...
        t_idx = cmd.index("-t")
        assert abs(float(cmd[t_idx + 1]) - (16 / (2 * 12))) < 0.001

    def test_ffmpeg_absent_raises_interp_backend_error_via_render_shot_clip(
        self, tmp_path: Path
    ) -> None:
        """ffmpeg absent on interpolate path → result.error contains E_INTERP_BACKEND_UNAVAILABLE.

        Why: E_INTERP_BACKEND_UNAVAILABLE was defined but never raised; this wires it.
        What: Patches shutil.which to return None, calls render_shot_clip with interpolate
             motion; asserts result.error code is E_INTERP_BACKEND_UNAVAILABLE, not E_BACKEND.
        Test: result.status == 'error' and 'E_INTERP_BACKEND_UNAVAILABLE' in result.error.
        """
        from xgen.project.schema import Keyframe, Keyframes

        resolved = _make_resolved(motion_method=MotionMethod.interpolate)
        resolved = replace(resolved, keyframes=Keyframes(end=Keyframe(pose="test")))
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        # Pre-populate end_still so we skip inline render and go straight to ffmpeg
        end_file = tmp_path / "output" / "stills" / "s01_end.png"
        end_file.write_bytes(b"PNG-end")
        entry = lockfile.shots[resolved.shot_id]
        entry2 = entry.model_copy(
            update={
                "end_still": ShotArtifact(
                    path=end_file.relative_to(tmp_path),
                    hash="sha256:" + "e" * 64,
                )
            }
        )
        lockfile = lockfile.model_copy(update={"shots": {resolved.shot_id: entry2}})

        with patch("shutil.which", return_value=None):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())

        assert result.status == "error"
        assert result.error is not None
        assert "E_INTERP_BACKEND_UNAVAILABLE" in result.error


# ---------------------------------------------------------------------------
# render_shot_clip — strategy dispatch: none → SimpleFrameVideoGenerator
# ---------------------------------------------------------------------------


class TestRenderShotClipStrategyNone:
    def test_none_strategy_uses_simple_generator(self, tmp_path: Path) -> None:
        """motion_method=none → SimpleFrameVideoGenerator called, image_path is None.

        Why: T2V keyframe strategy generates without a reference image.
        """
        resolved = _make_resolved(motion_method=MotionMethod.none)
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        captured_reqs: list[GenerationRequest] = []

        def fake_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            fake_mp4 = req.output_dir / "frames" / "fake.mp4"
            fake_mp4.parent.mkdir(parents=True, exist_ok=True)
            fake_mp4.write_bytes(b"MP4")
            return _make_video_result(fake_mp4)

        with (
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
        ):
            mock_simple.return_value.generate.side_effect = fake_generate
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_wan.assert_not_called()
            mock_simple.return_value.generate.assert_called_once()

        assert result.status == "rendered"
        assert len(captured_reqs) == 1
        assert captured_reqs[0].image_path is None


# ---------------------------------------------------------------------------
# render_shot_clip — strategy dispatch: wan → WanVideoGenerator
# ---------------------------------------------------------------------------


class TestRenderShotClipStrategyWan:
    def test_wan_strategy_uses_wan_generator(self, tmp_path: Path) -> None:
        """motion_method=wan → WanVideoGenerator called, image_path is the still path."""
        resolved = _make_resolved(motion_method=MotionMethod.wan)
        lockfile, still_file = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        captured_reqs: list[GenerationRequest] = []

        def fake_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            fake_mp4 = req.output_dir / "fake_wan.mp4"
            fake_mp4.parent.mkdir(parents=True, exist_ok=True)
            fake_mp4.write_bytes(b"MP4")
            return _make_video_result(fake_mp4)

        with (
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
        ):
            mock_wan.return_value.generate.side_effect = fake_generate
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_simple.assert_not_called()
            mock_wan.return_value.generate.assert_called_once()

        assert result.status == "rendered"
        assert len(captured_reqs) == 1
        # The still file should be passed as image_path for I2V.
        assert captured_reqs[0].image_path == str(still_file)

    def test_requires_wan_overrides_none_method(self, tmp_path: Path) -> None:
        """camera.requires_wan=True forces WanVideoGenerator even if motion_method=none.

        Why: Some camera moves (e.g. orbital) require Wan I2V regardless of the
             explicit motion_method setting. render_camera returns a motion_params dict
             with requires_wan=True; the orchestrator must route to WanVideoGenerator.
        Test: Build a resolved shot with a CameraSpec so render_camera is called;
              patch render_camera (in xgen.project.camera) to report requires_wan=True;
              assert WanVideoGenerator is used and SimpleFrameVideoGenerator is not.
        """
        from xgen.project.schema import CameraMove, CameraMoveType, CameraSize, CameraSpec

        # Build a resolved shot with a CameraSpec to trigger the render_camera call.
        resolved = _make_resolved(motion_method=MotionMethod.none)
        camera_spec = CameraSpec(
            size=CameraSize.MS,
            move=CameraMove(type=CameraMoveType.static),
        )
        resolved_with_camera = replace(resolved, camera=camera_spec)
        lockfile, still_file = _make_lockfile_with_still(resolved.shot_id, tmp_path)
        captured_reqs: list[GenerationRequest] = []

        def fake_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            fake_mp4 = req.output_dir / "fake_wan.mp4"
            fake_mp4.parent.mkdir(parents=True, exist_ok=True)
            fake_mp4.write_bytes(b"MP4")
            return _make_video_result(fake_mp4)

        with (
            # Patch render_camera at the source module so the lazy import picks it up.
            patch("xgen.project.camera.render_camera") as mock_rc,
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
        ):
            mock_rc.return_value = ("", {"requires_wan": True, "wan_cue": "slow push-in"})
            mock_wan.return_value.generate.side_effect = fake_generate
            result = render_shot_clip(resolved_with_camera, tmp_path, lockfile, _config())
            mock_simple.assert_not_called()
            mock_wan.return_value.generate.assert_called_once()

        assert result.status == "rendered"
        assert len(captured_reqs) == 1
        # Still path should be passed as image_path for I2V.
        assert captured_reqs[0].image_path == str(still_file)


# ---------------------------------------------------------------------------
# render_shot_clip — strategy dispatch: kenburns → subprocess.run ffmpeg
# ---------------------------------------------------------------------------


class TestRenderShotClipStrategyKenburns:
    def test_kenburns_calls_ffmpeg_subprocess(self, tmp_path: Path) -> None:
        """motion_method=kenburns → subprocess.run called with ffmpeg, NO model import.

        Why: Ken-Burns is ffmpeg-only; WanVideoGenerator and SimpleFrameVideoGenerator
             must NOT be imported or called.
        """
        resolved = _make_resolved(motion_method=MotionMethod.kenburns)
        lockfile, still_file = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        def fake_subprocess_run(cmd: list[str], **kwargs: object) -> MagicMock:
            # Write the output file so the orchestrator finds it.
            out_path = Path(str(cmd[-1]))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"MP4-kenburns")
            mock_proc = MagicMock()
            mock_proc.returncode = 0
            return mock_proc

        with (
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
            patch("subprocess.run", side_effect=fake_subprocess_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())
            mock_wan.assert_not_called()
            mock_simple.assert_not_called()

        assert result.status == "rendered"

    def test_kenburns_ffmpeg_absent_returns_error(self, tmp_path: Path) -> None:
        """Ken-Burns with ffmpeg absent → error result containing E_BACKEND_UNAVAILABLE."""
        resolved = _make_resolved(motion_method=MotionMethod.kenburns)
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        with patch("shutil.which", return_value=None):
            result = render_shot_clip(resolved, tmp_path, lockfile, _config())

        assert result.status == "error"
        assert result.error is not None
        assert "E_BACKEND_UNAVAILABLE" in result.error


# ---------------------------------------------------------------------------
# render_shot_clip — lockfile save after render
# ---------------------------------------------------------------------------


class TestRenderShotClipLockfile:
    def test_lockfile_saved_with_clip_artifact_after_render(self, tmp_path: Path) -> None:
        """render_shot_clip saves the lockfile with clip artifact after successful render.

        Why: Per-shot saves ensure resumability — a crash mid-batch loses at most
             one clip. Tests that the lock file on disk reflects the new clip.
        """
        resolved = _make_resolved(motion_method=MotionMethod.none)
        lockfile, _still = _make_lockfile_with_still(resolved.shot_id, tmp_path)

        def fake_generate(req: GenerationRequest) -> VideoResult:
            fake_mp4 = req.output_dir / "f.mp4"
            fake_mp4.parent.mkdir(parents=True, exist_ok=True)
            fake_mp4.write_bytes(b"MP4")
            return _make_video_result(fake_mp4)

        with patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple:
            mock_simple.return_value.generate.side_effect = fake_generate
            render_shot_clip(resolved, tmp_path, lockfile, _config())

        # The lockfile should now exist on disk and contain the clip artifact.
        reloaded = load_lockfile(tmp_path)
        entry = reloaded.shots.get(resolved.shot_id)
        assert entry is not None
        assert entry.clip is not None
        assert entry.status == "video-ready"


# ---------------------------------------------------------------------------
# render_clips — batch lockfile updates
# ---------------------------------------------------------------------------


class TestRenderClips:
    def test_render_clips_updates_lockfile_per_shot(self, tmp_path: Path) -> None:
        """render_clips saves the lockfile after each successfully rendered clip.

        Why: batch render must be resumable; saving per-shot means a crash mid-batch
             loses at most one clip.
        """
        manifest = _make_minimal_manifest()
        lockfile, _still = _make_lockfile_with_still("s01", tmp_path)
        # Save the lockfile to disk so render_clips can load it.
        from xgen.project.lockfile import save_lockfile

        save_lockfile(lockfile, tmp_path)

        def fake_generate(req: GenerationRequest) -> VideoResult:
            fake_mp4 = req.output_dir / "f.mp4"
            fake_mp4.parent.mkdir(parents=True, exist_ok=True)
            fake_mp4.write_bytes(b"MP4")
            return _make_video_result(fake_mp4)

        with patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple:
            mock_simple.return_value.generate.side_effect = fake_generate
            results = render_clips(manifest, tmp_path, ["s01"], _config())

        assert len(results) == 1
        assert results[0].status == "rendered"

        # Lockfile on disk reflects the clip artifact.
        reloaded = load_lockfile(tmp_path)
        assert reloaded.shots["s01"].clip is not None

    def test_render_clips_dry_run_no_generation(self, tmp_path: Path) -> None:
        """render_clips with dry_run=True → all results 'planned', no generator called."""
        manifest = _make_minimal_manifest()
        lockfile, _still = _make_lockfile_with_still("s01", tmp_path)
        from xgen.project.lockfile import save_lockfile

        save_lockfile(lockfile, tmp_path)

        with (
            patch("xgen.generators.video.WanVideoGenerator") as mock_wan,
            patch("xgen.generators.video.SimpleFrameVideoGenerator") as mock_simple,
        ):
            results = render_clips(manifest, tmp_path, ["s01"], _config(), dry_run=True)
            mock_wan.assert_not_called()
            mock_simple.assert_not_called()

        assert all(r.status == "planned" for r in results)


# ---------------------------------------------------------------------------
# assemble_film — film assembly
# ---------------------------------------------------------------------------


class TestAssembleFilm:
    def _setup_project_with_clips(
        self, project_root: Path, *, shot_ids: list[str] | None = None
    ) -> tuple[ProjectManifest, LockFile]:
        """Scaffold a project with one shot per shot_id, stills + clips on disk."""
        from xgen.project.loader import save_manifest
        from xgen.project.lockfile import save_lockfile
        from xgen.project.schema import Character

        ids = shot_ids or ["s01"]
        storyboard = [
            Shot(
                id=sid,
                scene="town",
                characters=["ada"],
                action="walks",
                frames=4,
            )
            for sid in ids
        ]
        manifest = ProjectManifest(
            version=1,
            project=ProjectConfig(
                name="test-film",
                description="A test project",
                defaults=ProjectDefaults(
                    model="zimage-turbo",
                    edit_model="qwen-edit",
                    width=512,
                    height=512,
                    seed_base=1000,
                    seed_step=100,
                    video=VideoDefaults(backend="mflux", frames=4, fps=8),
                ),
            ),
            characters=[Character(id="ada", name="Ada", description="A girl with a red coat")],
            scenes=[
                Scene(
                    id="town",
                    setting="snowy town",
                    lighting="dusk",
                    composition="wide",
                    style="cinematic",
                )
            ],
            storyboard=storyboard,
        )
        save_manifest(manifest, project_root / "xgen-project.yaml")

        clips_dir = project_root / "output" / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        shots: dict[str, ShotLockEntry] = {}
        for sid in ids:
            clip_file = clips_dir / f"{sid}_test.mp4"
            clip_file.write_bytes(b"MP4")
            still_dir = project_root / "output" / "stills"
            still_dir.mkdir(parents=True, exist_ok=True)
            still_file = still_dir / f"{sid}_test.png"
            still_file.write_bytes(b"PNG")
            shots[sid] = ShotLockEntry(
                planned_hash="sha256:" + "a" * 64,
                planned_seed=1000,
                status="video-ready",
                still=ShotArtifact(
                    path=still_file.relative_to(project_root),
                    hash="sha256:" + "a" * 64,
                ),
                clip=ShotArtifact(
                    path=clip_file.relative_to(project_root),
                    hash="sha256:" + "b" * 64,
                ),
            )

        lockfile = LockFile(shots=shots)
        save_lockfile(lockfile, project_root)
        return manifest, lockfile

    def test_assemble_dry_run_no_subprocess(self, tmp_path: Path) -> None:
        """assemble_film dry_run=True → returns planned result, no ffmpeg subprocess."""
        manifest, _lf = self._setup_project_with_clips(tmp_path)

        with (
            patch("subprocess.run") as mock_sub,
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            result = assemble_film(manifest, tmp_path, _config(), dry_run=True)
            mock_sub.assert_not_called()

        assert result.error is None
        assert result.film_path is not None
        assert result.num_clips == 1

    def test_assemble_calls_ffmpeg_concat(self, tmp_path: Path) -> None:
        """assemble_film calls ffmpeg with -f concat and clips in storyboard order."""
        manifest, _lf = self._setup_project_with_clips(tmp_path, shot_ids=["s01", "s02"])

        captured_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            captured_cmds.append(cmd)
            # Write the output file.
            out = Path(str(cmd[-1]))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"MP4-film")
            mock_proc = MagicMock()
            mock_proc.returncode = 0
            return mock_proc

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            result = assemble_film(manifest, tmp_path, _config())

        assert result.error is None
        assert result.num_clips == 2
        assert result.film_path is not None

        # ffmpeg should have been called once with -f concat.
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        assert "-f" in cmd
        assert "concat" in cmd

    def test_assemble_missing_clip_returns_error(self, tmp_path: Path) -> None:
        """Shot with no clip in lockfile → error result with E_CLIP_MISSING."""
        manifest, _lf = self._setup_project_with_clips(tmp_path)
        # Remove the clip from the lockfile so assemble sees a missing clip.
        lf = load_lockfile(tmp_path)
        entry = lf.shots["s01"]
        updated = entry.model_copy(update={"clip": None})
        updated_lf = lf.model_copy(update={"shots": {"s01": updated}})
        from xgen.project.lockfile import save_lockfile

        save_lockfile(updated_lf, tmp_path)

        with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
            result = assemble_film(manifest, tmp_path, _config())

        assert result.error is not None
        assert "E_CLIP_MISSING" in result.error

    def test_assemble_ffmpeg_absent_returns_error(self, tmp_path: Path) -> None:
        """assemble_film with ffmpeg absent → error result with E_BACKEND_UNAVAILABLE."""
        manifest, _lf = self._setup_project_with_clips(tmp_path)

        with patch("shutil.which", return_value=None):
            result = assemble_film(manifest, tmp_path, _config())

        assert result.error is not None
        assert "E_BACKEND_UNAVAILABLE" in result.error

    def test_assemble_updates_lockfile_film_artifact(self, tmp_path: Path) -> None:
        """Successful assembly records the film artifact in the lockfile."""
        manifest, _lf = self._setup_project_with_clips(tmp_path)

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            out = Path(str(cmd[-1]))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"MP4-film")
            mock_proc = MagicMock()
            mock_proc.returncode = 0
            return mock_proc

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            assemble_film(manifest, tmp_path, _config())

        reloaded = load_lockfile(tmp_path)
        assert reloaded.film is not None
        assert reloaded.film.path is not None

    def test_assemble_storyboard_order(self, tmp_path: Path) -> None:
        """Clips are concatenated in storyboard order (s01 before s02).

        Why: Film narrative depends on shot ordering; wrong order ruins the story.
        """
        manifest, _lf = self._setup_project_with_clips(tmp_path, shot_ids=["s01", "s02"])

        concat_file_contents: list[str] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            # The -i arg immediately after "-f concat -safe 0" is the concat list.
            try:
                i_idx = cmd.index("-i")
                list_path = Path(cmd[i_idx + 1])
                if list_path.exists():
                    concat_file_contents.append(list_path.read_text())
            except (ValueError, IndexError):
                pass
            out = Path(str(cmd[-1]))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"MP4-film")
            mock_proc = MagicMock()
            mock_proc.returncode = 0
            return mock_proc

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        ):
            assemble_film(manifest, tmp_path, _config())

        # The concat list file should reference clips in storyboard order.
        assert len(concat_file_contents) == 1
        lines = [ln for ln in concat_file_contents[0].splitlines() if ln.strip()]
        # s01 clip appears before s02 clip.
        s01_idx = next((i for i, ln in enumerate(lines) if "s01" in ln), None)
        s02_idx = next((i for i, ln in enumerate(lines) if "s02" in ln), None)
        assert s01_idx is not None
        assert s02_idx is not None
        assert s01_idx < s02_idx


# ---------------------------------------------------------------------------
# WanVideoGenerator AppConfig path priority (commit 6d84624)
# ---------------------------------------------------------------------------


class TestWanVideoGeneratorAppConfigPaths:
    """Verify WanVideoGenerator reads model paths from AppConfig when no explicit
    constructor arg is provided (commit 6d84624 change).

    Why: Hardcoded paths ignored XGEN_WAN_MODEL_DIR / XGEN_WAN_I2V_MODEL_DIR.
         Now the priority is: explicit arg > config field > built-in default.
    Test: Construct with an AppConfig carrying custom paths; assert the
         generator stores those paths.
    """

    def test_config_paths_used_when_no_explicit_args(self, tmp_path: Path) -> None:
        """WanVideoGenerator falls back to AppConfig paths when not explicitly passed."""
        from xgen.generators.video import WanVideoGenerator

        custom_t2v = str(tmp_path / "custom-t2v")
        custom_i2v = str(tmp_path / "custom-i2v")
        config = AppConfig(
            _env_file=None,
            wan_model_dir=custom_t2v,
            wan_i2v_model_dir=custom_i2v,
        )
        gen = WanVideoGenerator(config=config)
        # model_dir should come from config (explicit arg was not provided).
        assert gen.model_dir == custom_t2v
        assert gen.i2v_model_dir == custom_i2v

    def test_explicit_arg_overrides_config(self, tmp_path: Path) -> None:
        """Explicit constructor arg wins over AppConfig path (backward compat)."""
        from xgen.generators.video import WanVideoGenerator

        explicit_dir = str(tmp_path / "explicit-t2v")
        config = AppConfig(
            _env_file=None,
            wan_model_dir=str(tmp_path / "config-t2v"),
        )
        gen = WanVideoGenerator(model_dir=explicit_dir, config=config)
        # The explicit arg must win.
        assert gen.model_dir == explicit_dir

    def test_builtin_default_when_no_config_field(self) -> None:
        """When AppConfig has no custom path, the built-in default is used."""
        from xgen.generators.video import WanVideoGenerator

        config = AppConfig(_env_file=None)
        gen = WanVideoGenerator(config=config)
        # Built-in default is '<hf_home>/wan-t2v-1.3b'
        assert gen.model_dir is not None
        assert len(gen.model_dir) > 0


# ---------------------------------------------------------------------------
# Integration test — real ffmpeg frame count (skipped by default)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestInterpolateFrameCountIntegration:
    """Requires ffmpeg on PATH; skipped by default (-m 'not integration')."""

    def test_real_ffmpeg_produces_exactly_num_frames(self, tmp_path: Path) -> None:
        """Real ffmpeg run produces exactly num_frames frames in the output mp4.

        Why: The HIGH-1 bug silently exits 0 but produces ~1 frame instead of
             num_frames. Only a real ffmpeg + ffprobe run catches this.
        What: Generates two tiny solid-colour PNGs, runs _run_interpolate_ffmpeg
             with real ffmpeg, then uses ffprobe -count_frames to verify frame count.
        Test: ffprobe reports nb_read_frames == num_frames.
        """
        import shutil
        import subprocess

        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if ffmpeg_bin is None or ffprobe_bin is None:
            pytest.skip("ffmpeg/ffprobe not on PATH")

        # Create two tiny solid-colour PNGs using ffmpeg itself.
        start_png = tmp_path / "start.png"
        end_png = tmp_path / "end.png"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=red:size=64x64:duration=0.1",
                "-vframes",
                "1",
                str(start_png),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=blue:size=64x64:duration=0.1",
                "-vframes",
                "1",
                str(end_png),
            ],
            check=True,
            capture_output=True,
        )

        from xgen.project.tween import build_interpolate_filtergraph

        num_frames = 8
        video_fps = 6
        fg = build_interpolate_filtergraph(video_fps)
        canon = tmp_path / "out.mp4"

        out = _run_interpolate_ffmpeg(
            start_still=start_png,
            end_still=end_png,
            filtergraph=fg,
            canon=canon,
            video_fps=video_fps,
            num_frames=num_frames,
        )
        assert out.exists()

        # Count frames with ffprobe.
        probe = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert probe.stdout.strip(), (
            "ffprobe returned no frame count; ffmpeg produced an empty or unreadable file. "
            "This indicates the '-r 1' input-timing bug has regressed (zero frames written)."
        )
        actual_frames = int(probe.stdout.strip())
        assert actual_frames == num_frames, (
            f"Expected {num_frames} frames, got {actual_frames}. "
            "The HIGH-1 input-timing bug may have regressed."
        )
