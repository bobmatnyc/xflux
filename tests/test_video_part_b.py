"""Part B — video path hardening tests.

All tests are OFFLINE — no model downloads, no real ffmpeg, no real generation,
no network.  All external calls are monkeypatched or mocked.

Coverage:
  V1. keyframe count honored: SimpleFrameVideoGenerator generates exactly --frames images.
  V2. fps passed to ffmpeg command.
  V3. image model reused (constructed once) across all keyframes.
  V4. prompt formatting applied per frame (ideogram → dict per frame).
  V5. ffmpeg command is well-formed (concat mode, libx264, yuv420p).
  V6. --backend wan without venv setup → clear RuntimeError (not download, not hang).
  V7. output filename uses collision-safe scheme (model_slug, seed, timestamp).
  V8. video command --model and --frames flags appear in --help.
  V9. video command defaults to zimage-turbo model.
  V10. video --fps flag accepted.
  V11. concat list contains a duration line after each file entry (= 1/fps seconds).
  V12. concat list has exactly N file entries — no trailing durationless repeat.
  V13. ffmpeg command includes -vsync cfr to force constant frame rate output.
  V16. ffmpeg command includes -frames:v equal to the requested frame count.
  V14. --width and --height flags appear in xgen video --help.
  V15. --width and --height are threaded through to the keyframe GenerationRequest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.models import GenerationRequest, ImageResult, VideoResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req(**kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest; override fields via kwargs."""
    defaults: dict[str, Any] = {
        "prompt": "a majestic mountain at sunrise",
        "output_dir": Path("/tmp/xgen-video-part-b"),
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _fake_image_result(path: Path) -> ImageResult:
    """Return a stub ImageResult pointing at *path*."""
    return ImageResult(
        path=path,
        prompt="stub",
        seed=42,
        model="zimage-turbo",
        steps=4,
        guidance=0.0,
        width=64,
        height=64,
    )


# ---------------------------------------------------------------------------
# V1. Keyframe count honored
# ---------------------------------------------------------------------------


class TestKeyframeCount:
    """SimpleFrameVideoGenerator generates exactly num_frames keyframes."""

    def test_default_num_frames_16(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default num_frames=16 generates 16 keyframes.

        Why: Users relying on the default should get the documented frame count.
        What: Inject mock image_gen; call generate() with default num_frames=16;
              assert mock image_gen.generate called 16 times.
        Test: mock_image_gen.generate.call_count == 16.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        call_count = 0

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            nonlocal call_count
            call_count += 1
            p = tmp_path / "frames" / f"f{call_count}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=16, fps=12)
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert call_count == 16, f"Expected 16 generate calls, got {call_count}"
        assert result.num_frames == 16

    def test_custom_num_frames_honored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Custom num_frames=4 generates exactly 4 keyframes.

        Why: Users should be able to specify small frame counts for quick tests.
        What: Create generator with num_frames=4; assert 4 generate calls.
        Test: call_count == 4.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        call_count = 0

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            nonlocal call_count
            call_count += 1
            p = tmp_path / "frames" / f"f{call_count}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=4, fps=12)
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert call_count == 4
        assert result.num_frames == 4
        assert len(result.frame_paths) == 4


# ---------------------------------------------------------------------------
# V2. fps passed to ffmpeg command
# ---------------------------------------------------------------------------


class TestFpsPassedToFfmpeg:
    """The fps value set on the generator is forwarded to the ffmpeg command."""

    def test_fps_24_appears_in_ffmpeg_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """fps=24 appears in the subprocess args passed to ffmpeg.

        Why: The output video must have the requested frame rate; a wrong rate
             makes the video too fast or too slow.
        What: Capture subprocess.run args; assert "24" in the -r argument.
        Test: "24" in captured ffmpeg command.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        captured_cmds: list[list[str]] = []

        def capture_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmds.append(cmd)
            return MagicMock(returncode=0, stderr=b"")

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", capture_run)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=24)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert len(captured_cmds) == 1, "ffmpeg should be invoked exactly once"
        cmd = captured_cmds[0]
        assert "24" in cmd, f"Expected fps '24' in ffmpeg args, got {cmd}"
        # The fps must follow the -r flag
        r_idx = cmd.index("-r")
        assert cmd[r_idx + 1] == "24", f"Expected '-r 24' in ffmpeg args; got '-r {cmd[r_idx + 1]}'"

    def test_fps_12_default_in_ffmpeg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Default fps=12 appears in ffmpeg command.

        Why: Counterpart to the fps=24 test; verifies the default.
        What: Create generator with fps=12; assert "12" in ffmpeg -r arg.
        Test: cmd[r_idx + 1] == "12".
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        captured_cmds: list[list[str]] = []

        def capture_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_cmds.append(cmd)
            return MagicMock(returncode=0, stderr=b"")

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", capture_run)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        cmd = captured_cmds[0]
        r_idx = cmd.index("-r")
        assert cmd[r_idx + 1] == "12"


# ---------------------------------------------------------------------------
# V3. Image model reused across all keyframes
# ---------------------------------------------------------------------------


class TestImageModelReuse:
    """SimpleFrameVideoGenerator reuses the cached image model across all frames."""

    def test_model_constructed_once_for_all_frames(self, tmp_path: Path) -> None:
        """MFluxImageGenerator constructor called exactly once for N frames.

        Why: Loading multi-GB weights per frame would make video 16× slower.
             The instance-level cache in MFluxImageGenerator must be exercised.
        What: Patches the mflux class; creates SimpleFrameVideoGenerator with
              no pre-injected image_gen (so it creates its own); generates 4
              frames; asserts model constructor called once.
        Test: mock_zimage_cls.call_count == 1.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        fake_pil = MagicMock(spec=["save"])
        instance = MagicMock()
        instance.generate_image.return_value = fake_pil
        mock_zimage_cls = MagicMock(return_value=instance)

        real_run_side_effect = MagicMock(returncode=0, stderr=b"")

        def fake_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            return real_run_side_effect

        with (
            patch.dict(
                "sys.modules",
                {
                    "mflux": MagicMock(),
                    "mflux.models": MagicMock(),
                    "mflux.models.common": MagicMock(),
                    "mflux.models.common.config": MagicMock(),
                    "mflux.models.common.config.model_config": MagicMock(ModelConfig=MagicMock()),
                    "mflux.models.z_image": MagicMock(),
                    "mflux.models.z_image.variants": MagicMock(),
                    "mflux.models.z_image.variants.z_image": MagicMock(ZImage=mock_zimage_cls),
                },
            ),
            patch("shutil.which", return_value="/usr/bin/ffmpeg"),
            patch("subprocess.run", side_effect=fake_run),
        ):
            gen = SimpleFrameVideoGenerator(num_frames=4, fps=12)
            req = _make_req(
                model="zimage-turbo",
                output_dir=tmp_path,
                quantize=8,
                metadata=False,
            )
            gen.generate(req)

        assert mock_zimage_cls.call_count == 1, (
            f"ZImage constructor should be called once (model cache); "
            f"got {mock_zimage_cls.call_count}"
        )
        assert instance.generate_image.call_count == 4, (
            f"generate_image should be called 4 times (one per frame); "
            f"got {instance.generate_image.call_count}"
        )


# ---------------------------------------------------------------------------
# V4. Prompt formatting applied per frame
# ---------------------------------------------------------------------------


class TestFramePromptFormatting:
    """Per-frame prompts are formatted according to the image model's prompt_style."""

    def test_ideogram_frames_receive_dict_prompts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When video uses ideogram model, each frame's generate_image gets a dict.

        Why: Ideogram formatting must propagate from the video path through to
             each keyframe — the video loop must not bypass per-model formatting.
        What: Injects a mock image_gen whose generate() passes the frame req
              to MFluxImageGenerator.generate() via an internal call; checks
              the captured prompt types.
        Test: All captured frame prompts are dicts.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        captured_frame_prompts: list[Any] = []

        # Fake MFluxImageGenerator that records the prompt from the frame req.
        # In the real path, the generator applies formatting via format_prompt().
        # Here we verify that the frame req's raw_prompt=False allows formatting.
        def fake_image_generate(frame_req: GenerationRequest) -> ImageResult:
            # Simulate what the real generator does: apply formatting.
            from xgen.model_registry import MODEL_REGISTRY  # noqa: PLC0415
            from xgen.prompt_formatter import format_prompt  # noqa: PLC0415

            spec = MODEL_REGISTRY[frame_req.model]
            if not frame_req.raw_prompt:
                formatted = format_prompt(frame_req.prompt, spec.prompt_style)
            else:
                formatted = frame_req.prompt
            captured_frame_prompts.append(formatted)
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return ImageResult(
                path=p,
                prompt=frame_req.prompt,
                seed=frame_req.seed or 0,
                model=frame_req.model,
                steps=frame_req.steps,
                guidance=frame_req.guidance,
                width=frame_req.width,
                height=frame_req.height,
            )

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_image_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=3, fps=12)
        req = _make_req(model="ideogram", output_dir=tmp_path, raw_prompt=False)
        gen.generate(req)

        assert len(captured_frame_prompts) == 3, "Expected 3 frame prompts"
        for i, fp in enumerate(captured_frame_prompts):
            assert isinstance(fp, dict), (
                f"Frame {i} prompt should be dict for ideogram model, got {type(fp).__name__!r}"
            )
            assert "high_level_description" in fp, (
                f"Frame {i} prompt missing high_level_description"
            )

    def test_raw_prompt_frames_receive_str_prompts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With raw_prompt=True, video frames pass string prompts even for ideogram.

        Why: --raw-prompt escape hatch must propagate to every keyframe.
        What: Same setup but req.raw_prompt=True; assert all frame prompts are str.
        Test: All captured frame prompts are str.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        captured_frame_prompts: list[Any] = []

        def fake_image_generate(frame_req: GenerationRequest) -> ImageResult:
            from xgen.model_registry import MODEL_REGISTRY  # noqa: PLC0415
            from xgen.prompt_formatter import format_prompt  # noqa: PLC0415

            spec = MODEL_REGISTRY[frame_req.model]
            if not frame_req.raw_prompt:
                formatted = format_prompt(frame_req.prompt, spec.prompt_style)
            else:
                formatted = frame_req.prompt
            captured_frame_prompts.append(formatted)
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return ImageResult(
                path=p,
                prompt=frame_req.prompt,
                seed=frame_req.seed or 0,
                model=frame_req.model,
                steps=frame_req.steps,
                guidance=frame_req.guidance,
                width=frame_req.width,
                height=frame_req.height,
            )

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_image_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=3, fps=12)
        req = _make_req(model="ideogram", output_dir=tmp_path, raw_prompt=True)
        gen.generate(req)

        assert len(captured_frame_prompts) == 3
        for i, fp in enumerate(captured_frame_prompts):
            assert isinstance(fp, str), (
                f"Frame {i} with raw_prompt=True should be str, got {type(fp).__name__!r}"
            )


# ---------------------------------------------------------------------------
# V5. ffmpeg command is well-formed
# ---------------------------------------------------------------------------


class TestFfmpegCommand:
    """The assembled ffmpeg command uses concat demuxer, libx264, yuv420p."""

    def test_ffmpeg_command_structure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ffmpeg command includes concat, libx264, yuv420p, and -y overwrite.

        Why: These codec/format flags are required for widely compatible MP4 output.
        What: Capture subprocess.run args; assert required flags present.
        Test: All required ffmpeg flags in captured command.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        captured: list[list[str]] = []

        def capture_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured.append(cmd)
            return MagicMock(returncode=0, stderr=b"")

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", capture_run)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        assert len(captured) == 1
        cmd = captured[0]

        # -y: overwrite output without asking
        assert "-y" in cmd, "ffmpeg command should include -y (overwrite)"
        # concat demuxer
        assert "concat" in cmd, "ffmpeg command should use concat demuxer"
        # libx264 codec
        assert "libx264" in cmd, "ffmpeg command should use libx264 codec"
        # yuv420p pixel format for wide compatibility
        assert "yuv420p" in cmd, "ffmpeg command should set yuv420p pixel format"
        # output ends with .mp4
        assert any(arg.endswith(".mp4") for arg in cmd), "ffmpeg output path should end with .mp4"

    def test_ffmpeg_command_includes_cfr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ffmpeg command includes -vsync cfr to enforce constant frame rate.

        Why: Without -vsync cfr the encoder may produce a variable-frame-rate
             stream that appears shorter or drops frames even when per-file
             durations are set correctly in the concat list.
        What: Capture subprocess.run args; assert '-vsync' and 'cfr' appear
              as adjacent tokens in the command.
        Test: cmd[vsync_idx + 1] == 'cfr'.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        captured: list[list[str]] = []

        def capture_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured.append(cmd)
            return MagicMock(returncode=0, stderr=b"")

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", capture_run)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        cmd = captured[0]
        assert "-vsync" in cmd, "ffmpeg command should include -vsync flag"
        vsync_idx = cmd.index("-vsync")
        assert cmd[vsync_idx + 1] == "cfr", (
            f"Expected '-vsync cfr' in ffmpeg args; got '-vsync {cmd[vsync_idx + 1]}'"
        )

    def test_ffmpeg_command_includes_frames_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ffmpeg command includes -frames:v equal to the requested num_frames (V16).

        Why: Without an explicit output frame cap, the durationless trailing-repeat
             trick (now removed) caused ffmpeg -vsync cfr to flush one extra frame,
             producing N+1 frames. -frames:v hard-caps the encoder so output is
             always exactly num_frames frames.
        What: Capture subprocess.run args; assert '-frames:v' is present and its
              value equals str(num_frames).
        Test: cmd[fv_idx + 1] == str(num_frames).
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        num_frames = 4

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        captured: list[list[str]] = []

        def capture_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured.append(cmd)
            return MagicMock(returncode=0, stderr=b"")

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", capture_run)

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=num_frames, fps=8)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)

        cmd = captured[0]
        has_frames_v = "-frames:v" in cmd
        has_vframes = "-vframes" in cmd
        assert has_frames_v or has_vframes, (
            f"ffmpeg command should include '-frames:v' or '-vframes'; got:\n{cmd}"
        )
        if has_frames_v:
            fv_idx = cmd.index("-frames:v")
            assert cmd[fv_idx + 1] == str(num_frames), (
                f"Expected '-frames:v {num_frames}'; got '-frames:v {cmd[fv_idx + 1]}'"
            )
        else:
            vf_idx = cmd.index("-vframes")
            assert cmd[vf_idx + 1] == str(num_frames), (
                f"Expected '-vframes {num_frames}'; got '-vframes {cmd[vf_idx + 1]}'"
            )
        # The cap must appear before the output path (last arg).
        cap_flag_idx = cmd.index("-frames:v") if has_frames_v else cmd.index("-vframes")
        assert cap_flag_idx < len(cmd) - 2, (
            "-frames:v / -vframes must be an output option (before the output path)"
        )


# ---------------------------------------------------------------------------
# V6. --backend wan without setup → clear RuntimeError
# ---------------------------------------------------------------------------


class TestWanFastFail:
    """xgen video --backend wan raises RuntimeError when venv is not set up."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_wan_backend_without_venv_raises_runtime_error(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--backend wan raises RuntimeError when the wan venv Python doesn't exist.

        Why: Without the venv, the subprocess would hang or fail with a confusing
             error about mlx_video not being importable. Fast-fail gives the user
             actionable setup instructions immediately.
        What: Patch os.path.exists to return False for the wan python path;
              invoke 'xgen video "prompt" --backend wan'; assert RuntimeError raised.
        Test: Exception raised in runner, contains setup instructions.
        """
        # Patch os.path.exists so the wan venv path always appears absent.
        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: False)

        result = runner.invoke(app, ["video", "a test prompt", "--backend", "wan"])

        # Typer wraps exceptions — check the exception was raised.
        assert result.exception is not None, (
            "Expected an exception when wan venv is missing; got no exception.\n"
            f"Output: {result.output}"
        )
        assert isinstance(result.exception, RuntimeError), (
            f"Expected RuntimeError, got {type(result.exception).__name__!r}: {result.exception}"
        )

    def test_wan_error_message_contains_setup_instructions(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RuntimeError message contains actionable setup steps.

        Why: Users need to know HOW to fix the problem, not just that it's broken.
        What: Assert the exception message contains uv venv and mlx_video setup info.
        Test: "uv venv" and "mlx-video" (or "mlx_video") in str(exception).
        """
        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: False)

        result = runner.invoke(app, ["video", "a test prompt", "--backend", "wan"])

        assert result.exception is not None
        msg = str(result.exception)
        assert "uv venv" in msg or "venv" in msg.lower(), (
            f"Error message should mention venv setup; got: {msg!r}"
        )
        assert "mlx" in msg.lower() or "wan" in msg.lower(), (
            f"Error message should mention mlx-video or Wan; got: {msg!r}"
        )

    def test_wan_fast_fail_does_not_trigger_download(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The RuntimeError is raised BEFORE any subprocess call or download.

        Why: A download or hanging subprocess call would be worse than the error.
        What: Patch subprocess.Popen to track calls; assert it's never called.
              (WanVideoGenerator now uses Popen + poll loop instead of check_call.)
        Test: popen_count == 0 after the exception.
        """
        monkeypatch.setattr("xgen.cli.os.path.exists", lambda _: False)

        popen_count = 0

        def count_popen(*args: Any, **kwargs: Any) -> None:
            nonlocal popen_count
            popen_count += 1

        monkeypatch.setattr("subprocess.Popen", count_popen)

        runner.invoke(app, ["video", "a test prompt", "--backend", "wan"])

        assert popen_count == 0, (
            f"subprocess.Popen should not be called when wan venv missing; got {popen_count} calls"
        )


# ---------------------------------------------------------------------------
# V7. Output filename collision-safe scheme
# ---------------------------------------------------------------------------


class TestVideoOutputFilename:
    """Video output filename includes model_slug, base_seed, and timestamp."""

    def test_video_filename_contains_model_slug(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Output video filename includes a slug of the model name.

        Why: Distinguishes videos generated with different models in the same
             output directory.
        What: Generate with model="zimage-turbo"; assert "zimage-turbo" slug
              appears in the video filename.
        Test: "zimage" in result.path.stem.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(
            image_gen=mock_image_gen,
            num_frames=2,
            fps=12,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(model="zimage-turbo", output_dir=tmp_path)
        result = gen.generate(req)

        assert "zimage" in result.path.stem.lower(), (
            f"Video filename should contain model slug; got {result.path.stem!r}"
        )

    def test_video_filename_contains_timestamp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Output video filename includes the injected timestamp tag.

        Why: Timestamp suffix prevents successive runs from overwriting each other.
        What: Inject _now_tag_fn=lambda: "TESTTAG"; assert "TESTTAG" in stem.
        Test: "TESTTAG" in result.path.stem.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(
            image_gen=mock_image_gen,
            num_frames=2,
            fps=12,
            _now_tag_fn=lambda: "TESTTAG",
        )
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert "TESTTAG" in result.path.stem, (
            f"Video filename should contain timestamp tag 'TESTTAG'; got {result.path.stem!r}"
        )

    def test_video_path_ends_with_mp4(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Output video file path ends with .mp4.

        Why: Contract: VideoResult.path must point at an MP4, not a shell script.
        What: Generate; assert result.path.suffix == ".mp4".
        Test: suffix check.
        """
        from xgen.generators.video import SimpleFrameVideoGenerator

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            p = tmp_path / "frames" / f"f{frame_req.seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=2, fps=12)
        req = _make_req(output_dir=tmp_path)
        result = gen.generate(req)

        assert result.path.suffix == ".mp4", (
            f"VideoResult.path should end with .mp4; got {result.path.suffix!r}"
        )


# ---------------------------------------------------------------------------
# V8–V10. CLI flag presence and defaults
# ---------------------------------------------------------------------------


class TestVideoCli:
    """xgen video CLI flags and defaults are correct."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_video_help_shows_model_flag(self, runner: CliRunner) -> None:
        """--model flag appears in xgen video --help output.

        Why: Users need to choose the keyframe image model via CLI.
        What: Invoke 'xgen video --help'; assert '--model' in output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, f"--help failed: {result.output}"
        assert "--model" in result.output, "--model should appear in 'xgen video --help'"

    def test_video_help_shows_frames_flag(self, runner: CliRunner) -> None:
        """--frames flag appears in xgen video --help output.

        Why: Users need to control the number of keyframes.
        What: Assert '--frames' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--frames" in result.output, "--frames should appear in 'xgen video --help'"

    def test_video_help_shows_fps_flag(self, runner: CliRunner) -> None:
        """--fps flag appears in xgen video --help output.

        Why: Users need to control the output frame rate.
        What: Assert '--fps' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--fps" in result.output, "--fps should appear in 'xgen video --help'"

    def test_video_help_shows_raw_prompt_flag(self, runner: CliRunner) -> None:
        """--raw-prompt flag appears in xgen video --help output.

        Why: Users need to be able to bypass per-frame prompt formatting.
        What: Assert '--raw-prompt' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--raw-prompt" in result.output, "--raw-prompt should appear in 'xgen video --help'"

    def test_video_default_model_is_zimage_turbo(self, runner: CliRunner) -> None:
        """Default model for xgen video is zimage-turbo (fast, guidance-free).

        Why: zimage-turbo is efficient for 16-frame keyframe sequences vs dev (20 steps).
        What: Assert 'zimage-turbo' appears in the --help default / description.
        Test: 'zimage-turbo' in output.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "zimage-turbo" in result.output, (
            "zimage-turbo should appear in 'xgen video --help' as the default model"
        )

    def test_video_help_shows_backend_flag(self, runner: CliRunner) -> None:
        """--backend flag appears in xgen video --help output.

        Why: Users need to choose between mflux and wan backends.
        What: Assert '--backend' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert "--backend" in result.output


# ---------------------------------------------------------------------------
# V11–V12. Concat list structure: per-frame duration + repeated final entry
# ---------------------------------------------------------------------------


class TestConcatListStructure:
    """The ffmpeg concat list must have explicit per-frame durations and exactly
    N file entries (no trailing durationless repeat). The encoder is capped via
    -frames:v so exactly N frames are written."""

    def _run_gen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_frames: int, fps: int
    ) -> Path:
        """Run SimpleFrameVideoGenerator and return the path to frames.txt."""
        from xgen.generators.video import SimpleFrameVideoGenerator

        call_count = 0

        def fake_generate(frame_req: GenerationRequest) -> ImageResult:
            nonlocal call_count
            call_count += 1
            p = tmp_path / "frames" / f"f{call_count}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            return _fake_image_result(p)

        mock_image_gen = MagicMock(spec=["generate"])
        mock_image_gen.generate.side_effect = fake_generate

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/ffmpeg")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **kw: MagicMock(returncode=0, stderr=b""),
        )

        gen = SimpleFrameVideoGenerator(image_gen=mock_image_gen, num_frames=num_frames, fps=fps)
        req = _make_req(output_dir=tmp_path)
        gen.generate(req)
        return tmp_path / "frames" / "frames.txt"

    def test_concat_list_has_duration_per_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Concat list contains exactly N 'duration' lines for N frames.

        Why: The concat demuxer assigns each frame's display duration from the
             'duration' entry that follows its 'file' line. Missing durations
             cause zero/ambiguous PTS and frame collapse in the encoder.
        What: Generate 4 frames @ 8 fps; read frames.txt; count duration lines.
        Test: len(duration_lines) == 4; each duration value == 1/8 == 0.125.
        """
        num_frames, fps = 4, 8
        list_file = self._run_gen(tmp_path, monkeypatch, num_frames=num_frames, fps=fps)
        content = list_file.read_text()
        lines = content.splitlines()

        duration_lines = [ln for ln in lines if ln.startswith("duration ")]
        assert len(duration_lines) == num_frames, (
            f"Expected {num_frames} duration lines; got {len(duration_lines)}.\n"
            f"Concat list:\n{content}"
        )

        expected_duration = 1.0 / fps
        for ln in duration_lines:
            val = float(ln.split()[1])
            assert abs(val - expected_duration) < 1e-9, (
                f"Duration value should be {expected_duration}; got {val}"
            )

    def test_concat_list_no_trailing_repeat(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The concat list contains exactly N 'file' entries — no trailing durationless repeat.

        Why: The old trailing-repeat trick caused an N+1 frame defect under
             -r <fps> -vsync cfr: the durationless entry flushed one extra frame.
             The fix removes the repeat and relies on -frames:v to cap the output
             at exactly num_frames frames.
        What: Generate 4 frames @ 8 fps; count 'file' lines; assert count == 4.
        Test: len(file_lines) == num_frames.
        """
        num_frames = 4
        list_file = self._run_gen(tmp_path, monkeypatch, num_frames=num_frames, fps=8)
        content = list_file.read_text()
        lines = content.splitlines()

        file_lines = [ln for ln in lines if ln.startswith("file ")]
        assert len(file_lines) == num_frames, (
            f"Expected exactly {num_frames} file lines (no trailing repeat); "
            f"got {len(file_lines)}.\nConcat list:\n{content}"
        )

    def test_concat_list_interleaved_file_duration(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each 'file' line is immediately followed by a 'duration' line.

        Why: The concat demuxer associates each duration with the file entry that
             precedes it. Non-interleaved ordering would mis-assign durations.
        What: Parse lines in order; walk pairs; assert file-then-duration pattern
              for all N frames. No trailing file entry (no repeat).
        Test: Total lines == 2*N; even-indexed lines are 'file'; odd-indexed are
              'duration'.
        """
        num_frames = 3
        list_file = self._run_gen(tmp_path, monkeypatch, num_frames=num_frames, fps=12)
        content = list_file.read_text()
        lines = [ln for ln in content.splitlines() if ln]

        # Expected pattern: (file, duration) × N — no trailing repeat.
        # Total lines: 2*N
        assert len(lines) == 2 * num_frames, (
            f"Expected {2 * num_frames} lines; got {len(lines)}.\n{content}"
        )
        for i in range(num_frames):
            assert lines[2 * i].startswith("file "), (
                f"Line {2 * i} should be 'file'; got {lines[2 * i]!r}"
            )
            assert lines[2 * i + 1].startswith("duration "), (
                f"Line {2 * i + 1} should be 'duration'; got {lines[2 * i + 1]!r}"
            )


# ---------------------------------------------------------------------------
# V14–V15. --width / --height CLI flags and threading
# ---------------------------------------------------------------------------


class TestVideoWidthHeight:
    """--width and --height flags are exposed in xgen video and thread to image_gen."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_video_help_shows_width_flag(self, runner: CliRunner) -> None:
        """--width flag appears in xgen video --help output.

        Why: Users need to override the keyframe width from the CLI.
        What: Assert '--width' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, f"--help failed: {result.output}"
        assert "--width" in result.output, "--width should appear in 'xgen video --help'"

    def test_video_help_shows_height_flag(self, runner: CliRunner) -> None:
        """--height flag appears in xgen video --help output.

        Why: Users need to override the keyframe height from the CLI.
        What: Assert '--height' in help output.
        Test: string containment.
        """
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0, f"--help failed: {result.output}"
        assert "--height" in result.output, "--height should appear in 'xgen video --help'"

    def test_width_height_reach_image_gen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner
    ) -> None:
        """--width and --height CLI values reach the GenerationRequest passed to the generator.

        Why: A user who passes --width 512 --height 384 must get 512×384 keyframes,
             not the model-native 1152×1536. The values must propagate from CLI
             option → GenerationRequest → image_gen.generate() call.
        What: Replace SimpleFrameVideoGenerator in xgen.cli with a mock; invoke
              CLI with --width 512 --height 384; assert captured request has
              width=512 and height=384.
        Test: captured_req.width == 512 and captured_req.height == 384.
        """
        captured_reqs: list[GenerationRequest] = []

        def mock_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            return VideoResult(
                path=tmp_path / "out.mp4",
                frame_paths=[],
                prompt=req.prompt,
                fps=12,
                num_frames=2,
            )

        mock_gen_instance = MagicMock()
        mock_gen_instance.generate.side_effect = mock_generate
        mock_sfvg_cls = MagicMock(return_value=mock_gen_instance)

        monkeypatch.setattr("xgen.cli.SimpleFrameVideoGenerator", mock_sfvg_cls)

        result = runner.invoke(
            app,
            [
                "video",
                "test prompt",
                "--width",
                "512",
                "--height",
                "384",
                "--output",
                str(tmp_path),
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}\n{result.exception}"
        assert len(captured_reqs) == 1, f"Expected 1 generate call; got {len(captured_reqs)}"
        req = captured_reqs[0]
        assert req.width == 512, f"Expected width=512; got {req.width}"
        assert req.height == 384, f"Expected height=384; got {req.height}"

    def test_odd_dimensions_rounded_down_to_even(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner
    ) -> None:
        """Odd --width / --height values are rounded down to the nearest even number.

        Why: libx264 requires even dimensions and raises a hard error otherwise.
             Silently rounding down avoids a confusing encoder error when a user
             specifies an odd pixel count.
        What: Pass --width 511 --height 383; assert captured request has
              width=510 and height=382.
        Test: req.width == 510 and req.height == 382.
        """
        captured_reqs: list[GenerationRequest] = []

        def mock_generate(req: GenerationRequest) -> VideoResult:
            captured_reqs.append(req)
            return VideoResult(
                path=tmp_path / "out.mp4",
                frame_paths=[],
                prompt=req.prompt,
                fps=12,
                num_frames=2,
            )

        mock_gen_instance = MagicMock()
        mock_gen_instance.generate.side_effect = mock_generate
        mock_sfvg_cls = MagicMock(return_value=mock_gen_instance)

        monkeypatch.setattr("xgen.cli.SimpleFrameVideoGenerator", mock_sfvg_cls)

        result = runner.invoke(
            app,
            [
                "video",
                "test prompt",
                "--width",
                "511",
                "--height",
                "383",
                "--output",
                str(tmp_path),
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}\n{result.exception}"
        assert len(captured_reqs) == 1
        req = captured_reqs[0]
        assert req.width == 510, f"Odd width 511 should round down to 510; got {req.width}"
        assert req.height == 382, f"Odd height 383 should round down to 382; got {req.height}"
