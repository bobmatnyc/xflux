"""Video generator backends: mflux keyframe assembly and Wan2.1 1.3B / mlx-video.

Why: Provides two distinct paths for video generation — a zero-extra-dep path
     (mflux keyframes → ffmpeg) that works right after `uv sync`, and a
     higher-quality path (Wan2.1 1.3B via mlx-video) for when the Wan weights are
     available.
What:
  SimpleFrameVideoGenerator — generates N keyframes via MFluxImageGenerator,
  writes a concat list, calls ffmpeg to assemble an MP4.  Raises RuntimeError
  when ffmpeg is absent (writes a helper script for the user but does NOT
  return it as a VideoResult).

  WanVideoGenerator — wraps `python -m mlx_video.models.wan_2.generate` via
  subprocess (Popen, start_new_session=True) so mlx-video and Wan model weights
  can live in a separate venv / Python version for compatibility.  A poll loop
  monitors the combined RSS of the subprocess and all its descendants; if RSS
  exceeds the configured cap (or 85 % of total RAM by default) the whole process
  group is force-killed and a descriptive RuntimeError is raised.
  Outputs at 16 fps (Wan2.1 1.3B default).
Test: For SimpleFrameVideoGenerator, mock MFluxImageGenerator.generate() to
      return fake ImageResult objects, mock shutil.which("ffmpeg") to return
      "/usr/bin/ffmpeg", mock subprocess.run(); assert VideoResult.num_frames
      equals the configured frame count.
      Mock shutil.which to return None; assert RuntimeError is raised.
      For WanVideoGenerator, mock subprocess.Popen(); assert the correct
      --prompt and --output-path args are present in the captured command.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from slugify import slugify

from xgen.config import AppConfig
from xgen.generators.base import BaseGenerator
from xgen.generators.image import MFluxImageGenerator, _default_now_tag
from xgen.models import GenerationRequest, VideoResult
from xgen.output_guard import ensure_output_dir_writable

# Default number of frames Wan is asked to produce (must be 4n+1).
# Kept as a module constant so code and docs stay in sync.
_WAN_NUM_FRAMES: int = 81

# Wan2.1 1.3B native output fps (matches model config.json sample_fps).
_WAN_DEFAULT_FPS: int = 16

# Bytes per GB — used for RSS limit calculations.
_GB: int = 1024**3

# Fraction of total physical RAM used as the default RSS cap for the Wan
# subprocess when no explicit --max-rss is configured.  85 % leaves the OS,
# Metal driver, and desktop UI with enough headroom to avoid swap storms or
# kernel-level instability before xgen can react to the overrun.
_WAN_RSS_HEADROOM: float = 0.85


def _check_i2v_preflight(i2v_dir: Path) -> None:
    """Pre-flight guard for Wan I2V: verify the model dir exists and is an I2V model.

    Why: The T2V model has no VAE encoder, so feeding --image to it produces a
         cryptic GPU-timeout or weight-reshape crash deep in mlx-video.  Checking
         before the subprocess launches converts that crash into an immediate,
         actionable error message naming the missing/wrong directory and what to do.
    What: Raises RuntimeError (never returns None with an error) in two cases:
          1. i2v_dir does not exist → tells the user to download Wan2.1-I2V-14B
             or set XGEN_WAN_I2V_MODEL_DIR.
          2. i2v_dir/config.json exists and its model_type == "t2v" (case-insensitive)
             → tells the user the model at that path is text-to-video only.
          Tolerant of a missing config.json, a missing model_type key, an
          unparseable config.json, or an unknown model_type value — only the
          explicit "t2v" triggers a hard failure.
    Test: Pass a non-existent Path; assert RuntimeError message contains the path
          and "XGEN_WAN_I2V_MODEL_DIR".
          Write config.json with model_type="t2v" to a tmp dir; pass that dir;
          assert RuntimeError message contains "t2v".
          Write config.json with model_type="i2v"; assert no exception raised.
          Pass a tmp dir with no config.json; assert no exception raised.
    """
    if not i2v_dir.exists():
        raise RuntimeError(
            f"--backend wan --image requires an I2V model at {str(i2v_dir)!r}.\n"
            "That directory does not exist. Download Wan2.1-I2V-14B weights there, "
            "or set XGEN_WAN_I2V_MODEL_DIR to an existing I2V model directory.\n"
            "See docs/video.md for setup instructions."
        )

    config_path = i2v_dir / "config.json"
    try:
        raw = config_path.read_text(encoding="utf-8")
        cfg: dict[str, object] = json.loads(raw)
    except (FileNotFoundError, ValueError, OSError):
        # No config.json or unparseable — tolerate and let the subprocess try.
        return

    model_type = cfg.get("model_type")
    if isinstance(model_type, str) and model_type.lower() == "t2v":
        raise RuntimeError(
            f"The model at {str(i2v_dir)!r} has model_type='t2v' "
            "(text-to-video only) and cannot process --image (image-to-video).\n"
            "For I2V generation, use a Wan2.1-I2V-14B model and set "
            "XGEN_WAN_I2V_MODEL_DIR to its directory.\n"
            "See docs/video.md for setup instructions."
        )
    # model_type is "i2v", "ti2v", None (key absent), or unknown → allow.


def _wan_rss_sampler(pid: int) -> int:
    """Sum the resident set size of the Wan subprocess and all its descendants.

    Why: The Wan subprocess may spawn grandchildren (e.g. the mlx-video Metal
         JIT compiler); summing all descendants gives an accurate picture of total
         memory consumed by the render rather than the process launcher alone.
    What: Uses psutil to traverse the process tree from pid, summing RSS bytes.
          Guards against NoSuchProcess so a race between poll() and the sampler
          does not raise; returns 0 when the process is already gone.
    Test: Pass a real PID (e.g. os.getpid()); assert result > 0.
          Pass a non-existent PID (e.g. 99999999); assert result == 0.
    """
    import psutil  # noqa: PLC0415

    try:
        proc = psutil.Process(pid)
        total: int = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total
    except psutil.NoSuchProcess:
        return 0


def _terminate_process_group(
    proc: subprocess.Popen[bytes],
    grace_period: float = 5.0,
) -> None:
    """Guarantee a subprocess's process group is dead, escalating SIGTERM→SIGKILL.

    Why: Safety-net teardown for the Wan subprocess on any exit path other than
         the two the poll loop already handles inline (clean exit, RSS-exceeded
         kill) — e.g. a KeyboardInterrupt or unexpected exception raised while
         the loop is polling or sleeping. Without this, `start_new_session=True`
         means the child (and its Metal-JIT / multiprocessing resource_tracker
         grandchildren) survives the parent's unwind and is orphaned.
    What: No-ops if proc.poll() shows the process already exited. Otherwise
          sends SIGTERM to the whole process group (graceful — lets mlx-video
          release Metal/GPU resources), waits up to grace_period seconds, and
          escalates to SIGKILL on timeout. Falls back to proc.kill() when the
          process group can't be reached via killpg (ProcessLookupError/OSError
          — e.g. the group already exited between poll() and killpg()).
    Test: Spawn `python -c "import time; time.sleep(30)"` with
          start_new_session=True; call this function; assert proc.poll() is
          not None afterward (process was terminated) within the grace period.
          See tests/test_wan_process_cleanup.py.
    """
    if proc.poll() is not None:
        return  # already exited — nothing to do

    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, OSError):
        # Process group already gone (race between poll() and killpg()) —
        # fall back to a direct kill on the tracked handle.
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            pass
        else:
            proc.wait()
        return

    try:
        proc.wait(timeout=grace_period)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass
        proc.wait()  # reap so we don't leave a zombie


class SimpleFrameVideoGenerator(BaseGenerator[VideoResult]):
    """Keyframe-based video via MFLUX images + ffmpeg assembly.

    Why: No extra video-model weights needed — leverages the same Flux model
         already used for images, making it usable right after `uv sync`.
    What: Generates num_frames images with slightly varied prompts and
          incrementally shifted seeds (for motion illusion), writes a concat
          list file, and calls ffmpeg to produce an MP4 at fps frames/sec.
          When ffmpeg is absent, writes an assemble_video.sh helper script and
          raises RuntimeError (does NOT return the script path as a success).
    Test: Mock image_gen.generate(); mock shutil.which() to "/usr/bin/ffmpeg";
          mock subprocess.run(); assert frame_paths length equals num_frames and
          VideoResult.path ends with ".mp4".
          Mock shutil.which() to None; assert RuntimeError is raised.
    """

    def __init__(
        self,
        image_gen: MFluxImageGenerator | None = None,
        num_frames: int = 16,
        fps: int = 12,
        config: AppConfig | None = None,
        _now_tag_fn: Callable[[], str] | None = None,
    ) -> None:
        """Initialise with optional injected image generator, video params, and config.

        Why: Allows tests to inject a mock image generator and override defaults.
             Config enables low-RAM eviction after the full video is assembled.
             _now_tag_fn is injected in tests to produce deterministic video filenames;
             production code uses _default_now_tag (current local time).
        What: Stores config (defaults to AppConfig() if None), creates image_gen
              (passing the same config so it shares memory settings), stores
              num_frames, fps, and the timestamp factory.
        Test: Pass a mock MFluxImageGenerator; assert self.image_gen is the mock.
              Pass config with low_ram=True; assert self._config.low_ram is True.
              Pass _now_tag_fn=lambda: "V0"; assert self._now_tag_fn() == "V0".
        """
        self._config: AppConfig = config if config is not None else AppConfig()
        self.image_gen = image_gen or MFluxImageGenerator(config=self._config)
        self.num_frames = num_frames
        self.fps = fps
        self._now_tag_fn: Callable[[], str] = (
            _now_tag_fn if _now_tag_fn is not None else _default_now_tag
        )

    def generate(self, req: GenerationRequest) -> VideoResult:
        """Generate video as assembled keyframes.

        Why: Splits generation into two phases (frames then assembly) to keep
             code testable and to let ffmpeg run once on a finished frame set.
        What: Generates self.num_frames images into a frames/ sub-directory,
              writes frames.txt, assembles with ffmpeg, returns VideoResult.
              Seed=0 is a valid explicit seed and is preserved (not treated as
              falsy).  req is never mutated; base_seed is a local variable.
              Raises RuntimeError when ffmpeg is not installed — writes a helper
              shell script so the user can assemble manually, but does not
              return the script path as a VideoResult.
        Test: See class docstring.
        """
        # Fail fast (issue #111) if the output volume is unmounted or read-only,
        # before generating any keyframes.
        ensure_output_dir_writable(req.output_dir)

        frame_dir = req.output_dir / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)

        # Preserve seed=0 — `req.seed or random...` would treat 0 as falsy.
        base_seed: int = req.seed if req.seed is not None else random.randint(0, 10**8)
        frame_paths: list[Path] = []

        for i in range(self.num_frames):
            frame_prompt = f"{req.prompt}, frame {i + 1} of motion sequence"
            frame_req = req.model_copy(
                update={
                    "prompt": frame_prompt,
                    "seed": base_seed + i * 11,
                    "output_dir": frame_dir,
                    "metadata": False,
                },
                deep=True,
            )
            res = self.image_gen.generate(frame_req)
            frame_paths.append(res.path)

        model_slug = slugify(req.model)
        now_tag = self._now_tag_fn()
        video_path = req.output_dir / f"video_{model_slug}_{base_seed}_{now_tag}.mp4"
        ffmpeg_bin = shutil.which("ffmpeg")

        if ffmpeg_bin is not None:
            list_file = frame_dir / "frames.txt"
            # Per-file `duration` lines give the concat demuxer explicit PTS so
            # each frame is held for exactly 1/fps seconds. Without them, ffmpeg
            # infers PTS from still-image timestamps (all zero) and collapses
            # multiple frames — e.g. 4 frames @ 8 fps → 2-frame / 0.25 s MP4.
            # The trailing durationless repeat is NOT used: instead, -frames:v
            # hard-caps the encoder output at exactly num_frames frames, which
            # is more robust than relying on concat-demuxer flush semantics and
            # prevents the N+1 frame defect caused by the trailing repeat under
            # -r <fps> -vsync cfr.
            frame_duration: float = 1.0 / self.fps
            concat_lines: list[str] = []
            for p in frame_paths:
                concat_lines.append(f"file '{p.absolute()}'\n")
                concat_lines.append(f"duration {frame_duration}\n")
            list_file.write_text("".join(concat_lines))
            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(self.fps),
                "-vsync",
                "cfr",
                "-frames:v",
                str(self.num_frames),
                str(video_path),
            ]
            # Capture stderr so failures include diagnostic output.
            proc = subprocess.run(cmd, check=False, capture_output=True)
            if proc.returncode != 0:
                stderr_text = proc.stderr.decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}):\n{stderr_text}")
        else:
            # ffmpeg is absent — write a helper script so the user can assemble
            # manually, then raise.  We must NOT return the script path as a
            # VideoResult because the contract requires a real video file.
            hint_path = frame_dir / "assemble_video.sh"
            hint_path.write_text(
                "#!/bin/sh\n"
                f"ffmpeg -y -f concat -safe 0 -i frames.txt "
                f"-c:v libx264 -pix_fmt yuv420p -r {self.fps} -vsync cfr "
                f"../{video_path.name}\n"
            )
            raise RuntimeError(
                "ffmpeg is not installed; cannot assemble video frames into an MP4. "
                "Install ffmpeg (e.g. 'brew install ffmpeg' on macOS) and re-run, "
                f"or run the helper script manually: {hint_path}"
            )

        result = VideoResult(
            path=video_path,
            frame_paths=frame_paths,
            prompt=req.prompt,
            fps=self.fps,
            num_frames=self.num_frames,
        )

        # In low-RAM mode, release the image generator's model cache after the
        # full video is assembled. Normal mode retains the cache so a second
        # video call reuses the already-loaded weights (fast path).
        if self._config.low_ram:
            self.image_gen.unload()

        return result


class WanVideoGenerator(BaseGenerator[VideoResult]):
    """Wan2.1 1.3B video generation via mlx-video on Apple Silicon.

    Why: Wan2.1 1.3B (Phantom-Wan, mlx-community) produces higher-quality
         text-to-video and image-to-video results than keyframe assembly. It uses
         the same MLX/Metal stack so stays fully local and fast on Apple Silicon.
    What: Calls `python -m mlx_video.models.wan_2.generate` as a subprocess,
          targeting a dedicated Python 3.12 venv with mlx-video installed.
          Running in a subprocess keeps xgen on Python 3.13 while mlx-video
          (which requires ≤3.12 for librosa/numba) runs in its own environment.
          Supports I2V via --image flag when req.image_path is set.
          Supports VAE spatial tiling via tiling=True (mlx_video --tiling spatial)
          to reduce peak memory at high resolutions (recommended for ≥832×480).
          Supports disabling mx.compile via no_compile=True (mlx_video --no-compile)
          which, combined with tiling, avoids the Metal GPU command-buffer timeout
          at resolutions that otherwise fail under compiled kernels.
          Output fps is 16 (Wan2.1 1.3B native).
          NOTE: --mem-report is not available for this backend; MLX telemetry only
          works for in-process generation.

    VideoResult contract for this backend:
      - path: the MP4 produced by the Wan subprocess.
      - frame_paths: always empty ([]) — the subprocess produces a single output
        file and does not expose individual decoded frames.
      - fps: 16 (read from model config.json sample_fps, else default 16).
      - num_frames: the number of frames *requested* from the subprocess
        (default _WAN_NUM_FRAMES=81); actual frame count in the MP4 may differ if
        Wan truncates output, but no post-hoc frame count is performed.

    Test: Mock subprocess.check_call(); invoke generate() with a sample request;
          assert "--prompt" and "--output-path" appear in the captured args.
          Assert result.fps == 16 (not 24).
          Instantiate with tiling=True; assert "--tiling" and "spatial" in cmd args.
          Instantiate with no_compile=True; assert "--no-compile" in cmd args.

    Setup (not needed for CLI --help or unit tests):
      This machine is already set up — see docs/video.md for paths.
      For a new machine: create a Python 3.12 venv, install mlx-video, download
      Phantom-Wan-1.3B weights from mlx-community/Phantom-Wan-1.3B, set
      XGEN_WAN_PYTHON_VENV and XGEN_WAN_MODEL_DIR.
    """

    def __init__(
        self,
        model_dir: Path | str | None = None,
        i2v_model_dir: Path | str | None = None,
        wan_python: str | None = None,
        num_frames: int = _WAN_NUM_FRAMES,
        steps: int | None = None,
        tiling: bool = False,
        no_compile: bool = False,
        config: AppConfig | None = None,
        _now_tag_fn: Callable[[], str] | None = None,
        _rss_sampler: Callable[[int], int] | None = None,
        _poll_sleep: Callable[[float], None] | None = None,
    ) -> None:
        """Initialise with T2V and I2V model directories, Python interpreter, and generation params.

        Why: Allows the wan python path to be injected for tests and overridden
             at runtime when the dedicated venv exists.
             i2v_model_dir separates the I2V model path from the T2V model path —
             the T2V model has no VAE encoder and crashes when given --image.
             num_frames and steps let callers control generation cost from the CLI.
             tiling enables VAE spatial tiling (--tiling spatial) to reduce peak
             memory during decoding at high resolutions.
             no_compile disables mx.compile on models (--no-compile).  WARNING:
             --no-compile dramatically increases memory usage and can cause OOM at
             higher resolutions — a real 832x480 render ballooned to ~100 GB RSS.
             Prefer --tiling (compile ON) for high-res generation.
             config is used to read max_rss_gb for the subprocess RSS watchdog.
             _rss_sampler is injected in tests to control reported RSS without a
             real subprocess; production code uses _wan_rss_sampler (psutil).
             _poll_sleep is injected in tests as a no-op to avoid real sleeping;
             production code uses time.sleep.
             _now_tag_fn is injected in tests to produce deterministic filenames;
             production code uses _default_now_tag (current local time) so
             successive runs with the same prompt produce distinct output files.
        What: Priority for model_dir / i2v_model_dir / wan_python:
              1. explicit constructor argument (non-None)
              2. config.wan_model_dir / config.wan_i2v_model_dir / config.wan_python_venv
              3. the AppConfig() defaults (env / .env, else built-in defaults)
              This lets the CLI/orchestrator pass an AppConfig and get the correct paths
              from the environment without having to thread every path individually.
              Converts Path to str for subprocess compatibility.
              Stores num_frames (default 81, must be 4n+1) and optional steps
              (None = let Wan use its config.json default of 50).
              Stores tiling and no_compile flags for use in generate().
              Stores the timestamp factory (defaults to _default_now_tag).
        Test: Pass wan_python="/nonexistent"; assert self._resolve_python() returns "python".
              Pass _now_tag_fn=lambda: "W0"; assert self._now_tag_fn() == "W0".
              Pass num_frames=41; assert self.num_frames == 41.
              Pass steps=25; assert self.steps == 25.
              Pass tiling=True; assert self.tiling is True.
              Pass no_compile=True; assert self.no_compile is True.
              Pass i2v_model_dir="/my/i2v"; assert self.i2v_model_dir == "/my/i2v".
              Pass config with wan_model_dir set; assert self.model_dir reads from config.
              Pass both model_dir and config; assert explicit model_dir wins.
        """
        # Resolve paths: explicit arg > config > AppConfig() defaults.
        path_source: AppConfig = config if config is not None else AppConfig()
        self.model_dir: str = (
            str(model_dir) if model_dir is not None else str(path_source.wan_model_dir)
        )
        self.i2v_model_dir: str = (
            str(i2v_model_dir) if i2v_model_dir is not None else str(path_source.wan_i2v_model_dir)
        )
        self._wan_python: str = (
            wan_python if wan_python is not None else path_source.wan_python_venv
        )
        self.num_frames: int = num_frames
        self.steps: int | None = steps
        self.tiling: bool = tiling
        self.no_compile: bool = no_compile
        self._config: AppConfig | None = config
        self._rss_sampler: Callable[[int], int] | None = _rss_sampler
        self._poll_sleep: Callable[[float], None] = (
            _poll_sleep if _poll_sleep is not None else time.sleep
        )
        self._now_tag_fn: Callable[[], str] = (
            _now_tag_fn if _now_tag_fn is not None else _default_now_tag
        )

    def _resolve_python(self) -> str:
        """Return the Python interpreter to use for mlx-video.

        Why: The wan venv may not exist on every machine; falling back to the
             system interpreter avoids a hard failure at instantiation time.
        What: Returns the wan venv Python path if it exists, else "python".
        Test: Assert returns "python" when the configured path does not exist.
        """
        if os.path.exists(self._wan_python):
            return self._wan_python
        return "python"

    def _get_wan_fps(self, model_dir_override: str | None = None) -> int:
        """Read sample_fps from model config.json, defaulting to 16.

        Why: The Wan2.1 1.3B model's native output frame rate is specified in its
             config.json as sample_fps=16; hardcoding 24 was wrong and produced
             incorrect VideoResult.fps metadata that didn't match the actual video.
             model_dir_override lets generate() pass the active model dir (T2V or
             I2V) so fps is read from whichever model was actually used.
        What: Reads {effective_dir}/config.json and extracts sample_fps as int.
              Falls back to _WAN_DEFAULT_FPS (16) if the file is absent, the key
              is missing, or the value cannot be cast to int.
              effective_dir = model_dir_override when provided, else self.model_dir.
        Test: Place a config.json with sample_fps=16 at a tmp dir; assert returns 16.
              Pass a non-existent model_dir; assert returns 16 (default fallback).
              Pass model_dir_override="/other"; assert reads from that path.
        """
        effective = model_dir_override if model_dir_override is not None else self.model_dir
        config_path = Path(effective) / "config.json"
        try:
            cfg: dict[str, object] = json.loads(config_path.read_text(encoding="utf-8"))
            raw = cfg.get("sample_fps")
            if raw is None:
                return _WAN_DEFAULT_FPS
            return int(str(raw))
        except (FileNotFoundError, ValueError, TypeError, OSError):
            return _WAN_DEFAULT_FPS

    def _compute_rss_limit(self) -> int:
        """Return the RSS ceiling in bytes for the subprocess watchdog.

        Why: Provides a configurable hard cap so the Wan render is automatically
             aborted before it can consume all system RAM (as happened in the
             100 GB OOM incident at 832x480 with --no-compile).
        What: Returns int(config.max_rss_gb * _GB) when the config field is set.
              When no explicit cap is configured, falls back to
              int(_WAN_RSS_HEADROOM * psutil.virtual_memory().total) — 85 % of
              physical RAM so the OS, Metal driver, and UI retain enough headroom
              to remain stable.
        Test: With config.max_rss_gb=10: assert result == 10 * _GB.
              Without config (None): mock psutil.virtual_memory().total = 64 GB;
              assert result == int(0.85 * 64 * _GB).
        """
        if self._config is not None and self._config.max_rss_gb is not None:
            return int(self._config.max_rss_gb * _GB)
        # 85 % of physical RAM — safe default headroom so the render cannot
        # consume all system memory.  Leaving 15 % for the OS, Metal driver,
        # and desktop UI prevents swap storms and kernel-level instability.
        import psutil  # noqa: PLC0415

        return int(_WAN_RSS_HEADROOM * psutil.virtual_memory().total)

    def generate(self, req: GenerationRequest) -> VideoResult:
        """Generate video using Wan2.1 1.3B via mlx-video subprocess with RSS watchdog.

        Why: mlx-video has librosa/numba deps that conflict with Python 3.13;
             running it in a subprocess under a Python 3.12 venv lets xgen stay
             on 3.13 while mlx-video runs in its own environment.  The subprocess
             is not covered by xgen's main-process MemoryGuard, so we guard it
             explicitly here with a poll loop (see _compute_rss_limit).
        What: Selects the active model directory based on whether req.image_path
              is set (I2V → self.i2v_model_dir; T2V → self.model_dir) and runs
              a pre-flight guard before the subprocess is launched — the guard
              raises RuntimeError immediately if the I2V dir is absent or is
              flagged as a T2V model, converting the cryptic GPU-timeout crash
              into a clear, actionable error.
              Launches mlx_video.models.wan_2.generate via Popen with
              start_new_session=True so the whole process group can be killed if
              the RSS cap is exceeded.  Poll loop runs every ~1 s (injectable
              _poll_sleep); if combined RSS (subprocess + descendants) exceeds
              _compute_rss_limit(), kills the process group and raises RuntimeError
              with GB figures and remediation hints.  On clean exit verifies the
              output file exists.
              Output filename is derived from sha256(prompt) + timestamp.
              fps is read from the active model's config.json (default 16);
              num_frames and optional steps come from self (set by the constructor).
        Test: See class docstring and tests/test_wan_rss_watchdog.py for watchdog
              tests.  See tests/test_wan_i2v.py for I2V model selection and
              preflight tests.  Integration test requires Wan2.1 MLX weights.
        """
        # Fail fast (issue #111) if the output volume is unmounted or read-only,
        # before spawning the Wan subprocess.
        ensure_output_dir_writable(req.output_dir)

        req.output_dir.mkdir(parents=True, exist_ok=True)

        # Select model dir and run I2V preflight when --image is provided.
        # The T2V model has no VAE encoder; feeding it an image produces a
        # cryptic GPU-timeout or weight-reshape crash deep in mlx-video.
        # Running the guard HERE — before the subprocess is spawned — converts
        # that crash into an immediate, actionable error message.
        if req.image_path:
            active_model_dir_path = Path(self.i2v_model_dir)
            _check_i2v_preflight(active_model_dir_path)
        else:
            active_model_dir_path = Path(self.model_dir)
        active_model_dir: str = str(active_model_dir_path)

        # Deterministic, collision-resistant prompt component derived via sha256.
        # sha256 is stable across processes/platforms; hash() is not.
        # The timestamp suffix ensures successive runs with the same prompt
        # produce distinct filenames and do not silently overwrite each other.
        prompt_hash = hashlib.sha256(req.prompt.encode("utf-8")).hexdigest()[:12]
        now_tag = self._now_tag_fn()
        output_path = req.output_dir / f"wan_{prompt_hash}_{now_tag}.mp4"

        cmd_args: list[str] = [
            "-m",
            "mlx_video.models.wan_2.generate",
            "--model-dir",
            active_model_dir,
            "--prompt",
            req.prompt,
            "--output-path",
            str(output_path),
            "--width",
            str(req.width),
            "--height",
            str(req.height),
            "--num-frames",
            str(self.num_frames),
        ]
        if self.steps is not None:
            cmd_args += ["--steps", str(self.steps)]
        if self.tiling:
            # Spatial VAE tiling reduces peak memory during decoding.
            # "spatial" is the exact mlx_video flag value; "auto" (mlx_video default)
            # is left unchanged when tiling is not requested.
            cmd_args += ["--tiling", "spatial"]
        if self.no_compile:
            # Disabling mx.compile avoids the Metal GPU command-buffer timeout
            # that occurs under compiled kernels at ≥832×480 resolution.
            cmd_args += ["--no-compile"]
        if req.image_path:
            cmd_args += ["--image", req.image_path]
        if req.negative_prompt:
            cmd_args += ["--negative-prompt", req.negative_prompt]
        if req.seed is not None and req.seed >= 0:
            cmd_args += ["--seed", str(req.seed)]

        full_cmd: list[str] = [self._resolve_python()] + cmd_args

        # --- Subprocess RSS watchdog ----------------------------------------
        # The Wan subprocess is invisible to xgen's main-process MemoryGuard.
        # We guard it here: launch in a new session (start_new_session=True
        # calls os.setsid so the child becomes the process-group leader, which
        # lets us kill the whole group — including any grandchildren — with
        # os.killpg).  A poll loop then checks combined RSS every ~1 s and
        # force-kills the group if it exceeds the configured cap.
        limit_bytes: int = self._compute_rss_limit()
        sampler: Callable[[int], int] = (
            self._rss_sampler if self._rss_sampler is not None else _wan_rss_sampler
        )

        # Lazy: memory_guard imports psutil; xgen.cli imports this module for
        # every command, including `xflux tag`.
        from xgen.memory_guard import register_child, unregister_child  # noqa: PLC0415

        proc = subprocess.Popen(full_cmd, start_new_session=True)
        # Register with the RSS-watchdog child registry BEFORE entering the
        # poll loop so that a MemoryGuard hard-exit firing concurrently in the
        # main process (see memory_guard._default_on_exceed) can still find
        # and kill this subprocess even though os._exit() would otherwise
        # bypass the finally block below.
        register_child(proc)

        killed: bool = False
        exceeded_rss_bytes: int = 0
        exit_code: int = 0  # overwritten by proc.poll() when the process exits
        reaped: bool = False  # True once this function has itself reaped proc

        try:
            while True:
                poll_result = proc.poll()
                if poll_result is not None:
                    exit_code = poll_result
                    reaped = True
                    break
                rss: int = sampler(proc.pid)
                if rss > limit_bytes:
                    killed = True
                    exceeded_rss_bytes = rss
                    # Kill the whole process group to take down any grandchildren
                    # (Metal JIT workers, etc.) that mlx_video may have spawned.
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except (ProcessLookupError, OSError):
                        # Process may have exited between poll() and killpg(); fall
                        # back to a direct kill on the tracked handle.
                        try:
                            proc.kill()
                        except (ProcessLookupError, OSError):
                            pass
                    proc.wait()  # reap so we don't leave a zombie
                    reaped = True
                    break
                self._poll_sleep(1.0)
        finally:
            # Unconditional safety net: guarantees the process group is dead
            # on EVERY exit path, including a KeyboardInterrupt (Ctrl-C) or any
            # exception raised while sampling RSS / sleeping between polls —
            # paths the loop above does not otherwise reap. When the loop
            # already reaped proc via a normal break (clean exit or RSS kill),
            # _terminate_process_group() no-ops immediately on its poll() check.
            unregister_child(proc)
            if not reaped:
                _terminate_process_group(proc)

        if killed:
            rss_gb = exceeded_rss_bytes / _GB
            limit_gb = limit_bytes / _GB
            raise RuntimeError(
                f"Wan render aborted: subprocess RSS {rss_gb:.1f} GB exceeded limit "
                f"{limit_gb:.1f} GB. Try a smaller --width/--height or --frames, "
                "or set --max-rss."
            )

        if exit_code != 0:
            raise RuntimeError(
                f"Wan subprocess exited with code {exit_code}. "
                "Check the mlx-video output above for details."
            )

        # Guard against a silent failure where the subprocess exits 0 but
        # produces no output file (e.g. wrong --output-path or Wan bug).
        if not output_path.exists():
            raise RuntimeError(
                f"Wan backend exited 0 but produced no file at {output_path}. "
                "Check that --model-dir points to the converted MLX weights and "
                "that --output-path is writable."
            )

        wan_fps = self._get_wan_fps(active_model_dir)
        return VideoResult(
            path=output_path,
            frame_paths=[],  # subprocess backend: no individual frame files
            prompt=req.prompt,
            fps=wan_fps,
            num_frames=self.num_frames,
        )
