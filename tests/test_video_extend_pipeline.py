"""Unit tests for xgen.video_extend.pipeline (video-extend orchestrator).

All OFFLINE — the four seam functions (_extract_last_frame, _describe_frame,
_generate_clip, _concat_videos) are monkeypatched so no ffmpeg, no OpenRouter,
and no Wan/mlx are touched. Covers: full orchestration order, that a
caller-supplied prompt skips the vision step, JSON sidecar contents, scratch
cleanup, and dimension probing/parsing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xgen.config import AppConfig
from xgen.models import VideoResult
from xgen.video_extend import pipeline as vep
from xgen.video_extend.pipeline import VideoExtendResult, VideoExtendSpec, run_video_extend


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    """AppConfig with output + scratch pinned under tmp_path (no env leakage)."""
    return AppConfig(
        _env_file=None,
        output_dir=tmp_path / "out",
        develop_scratch_dir=tmp_path / "scratch",
    )


def _install_fake_seams(
    monkeypatch: pytest.MonkeyPatch,
    *,
    description: str = "the camera drifts forward through the fog",
    clip_frames: int = 81,
    clip_fps: int = 16,
    calls: dict[str, object] | None = None,
) -> dict[str, object]:
    """Monkeypatch all four seams with fakes that write real files; record calls."""
    record: dict[str, object] = calls if calls is not None else {}

    def fake_extract(source: Path, dest: Path, *, seek_seconds: float) -> None:
        record["extract"] = (source, dest, seek_seconds)
        dest.write_bytes(b"\x89PNG-fake-lastframe")

    def fake_describe(image_path: Path, instruction: str, config: AppConfig, model: str) -> str:
        record["describe"] = (image_path, instruction, model)
        return description

    def fake_generate(
        *,
        prompt: str,
        image_path: Path,
        config: AppConfig,
        frames: int,
        fps: int | None,
        width: int | None,
        height: int | None,
        seed: int | None,
        output_dir: Path,
    ) -> VideoResult:
        record["generate"] = {
            "prompt": prompt,
            "image_path": image_path,
            "frames": frames,
            "fps": fps,
            "width": width,
            "height": height,
            "seed": seed,
            "output_dir": output_dir,
        }
        clip = output_dir / "fake_clip.mp4"
        clip.write_bytes(b"FAKE-CLIP")
        return VideoResult(
            path=clip, frame_paths=[], prompt=prompt, fps=clip_fps, num_frames=clip_frames
        )

    def fake_concat(original: Path, clip: Path, output: Path, scratch_dir: Path) -> None:
        record["concat"] = (original, clip, output, scratch_dir)
        output.write_bytes(b"FAKE-EXTENDED")

    monkeypatch.setattr(vep, "_extract_last_frame", fake_extract)
    monkeypatch.setattr(vep, "_describe_frame", fake_describe)
    monkeypatch.setattr(vep, "_generate_clip", fake_generate)
    monkeypatch.setattr(vep, "_concat_videos", fake_concat)
    # No ffprobe in the offline test — force the None branch so probing is inert.
    monkeypatch.setattr(vep, "_probe_dimensions", lambda _source: None)
    return record


def test_full_pipeline_uses_vision_when_no_prompt(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """No prompt -> vision caption drives the clip; sidecar + result reflect it."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"SOURCE-VIDEO")
    record = _install_fake_seams(monkeypatch, description="a fox trots off into the snow")

    result = run_video_extend(VideoExtendSpec(source=src), cfg)

    assert isinstance(result, VideoExtendResult)
    assert result.path.exists()
    assert result.description == "a fox trots off into the snow"
    assert result.prompt_provided is False
    # Default vision model comes from config when spec.vision_model is None.
    assert result.vision_model == cfg.video_extend_vision_model
    assert result.num_frames == 81
    assert result.fps == 16
    # The describe seam WAS called; the generate prompt is the caption.
    assert "describe" in record
    assert record["generate"]["prompt"] == "a fox trots off into the snow"  # type: ignore[index]

    # Sidecar written next to the output.
    sidecar = result.path.with_suffix(".json")
    assert sidecar.exists()
    data = json.loads(sidecar.read_text())
    assert data["source"] == str(src)
    assert data["description"] == "a fox trots off into the snow"
    assert data["prompt_provided"] is False


def test_supplied_prompt_skips_vision(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """A caller prompt is used verbatim and the vision seam is NEVER called."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"SOURCE-VIDEO")
    record = _install_fake_seams(monkeypatch)

    result = run_video_extend(VideoExtendSpec(source=src, prompt="  slow dolly zoom in  "), cfg)

    assert result.prompt_provided is True
    assert result.vision_model is None
    assert result.description == "slow dolly zoom in"  # stripped
    assert "describe" not in record  # vision step skipped
    assert record["generate"]["prompt"] == "slow dolly zoom in"  # type: ignore[index]


def test_scratch_intermediates_cleaned_up(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """The extracted last frame and the continuation clip are deleted afterward."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"SOURCE-VIDEO")
    record = _install_fake_seams(monkeypatch)

    result = run_video_extend(VideoExtendSpec(source=src, prompt="pan right"), cfg)

    last_frame = record["extract"][1]  # type: ignore[index]
    clip = record["generate"]["output_dir"] / "fake_clip.mp4"  # type: ignore[index]
    assert not Path(last_frame).exists()
    assert not Path(clip).exists()
    # But the final output survives.
    assert result.path.exists()


def test_overrides_forwarded_to_generate(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """frames/seed/width/height overrides reach the generate seam."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"SOURCE-VIDEO")
    record = _install_fake_seams(monkeypatch)

    run_video_extend(
        VideoExtendSpec(source=src, prompt="zoom", frames=41, seed=7, width=832, height=480),
        cfg,
    )

    gen = record["generate"]  # type: ignore[assignment]
    assert gen["frames"] == 41  # type: ignore[index]
    assert gen["seed"] == 7  # type: ignore[index]
    assert gen["width"] == 832  # type: ignore[index]
    assert gen["height"] == 480  # type: ignore[index]


def test_cloud_backend_routes_to_cloud_seam(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """backend='cloud' generates via _generate_clip_cloud, NOT the local Wan seam."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"SOURCE-VIDEO")
    record = _install_fake_seams(monkeypatch)  # patches the LOCAL _generate_clip

    def fake_generate_cloud(
        *,
        prompt: str,
        image_path: Path,
        config: AppConfig,
        provider: str,
        model: str,
        duration_s: float | None,
        width: int | None,
        height: int | None,
        seed: int | None,
        output_dir: Path,
    ) -> VideoResult:
        record["generate_cloud"] = {
            "prompt": prompt,
            "provider": provider,
            "model": model,
            "duration_s": duration_s,
            "seed": seed,
            "output_dir": output_dir,
        }
        clip = output_dir / "fake_cloud_clip.mp4"
        clip.write_bytes(b"FAKE-CLOUD-CLIP")
        return VideoResult(path=clip, frame_paths=[], prompt=prompt, fps=16, num_frames=80)

    monkeypatch.setattr(vep, "_generate_clip_cloud", fake_generate_cloud)

    result = run_video_extend(
        VideoExtendSpec(source=src, prompt="drift forward", backend="cloud", duration_s=10.0),
        cfg,
    )

    assert result.path.exists()
    # The CLOUD seam ran; the LOCAL Wan seam did NOT.
    assert "generate_cloud" in record
    assert "generate" not in record
    cloud = record["generate_cloud"]  # type: ignore[assignment]
    assert cloud["prompt"] == "drift forward"  # type: ignore[index]
    assert cloud["provider"] == "atlascloud"  # type: ignore[index]
    assert cloud["model"] == "alibaba/wan-2.7/image-to-video"  # type: ignore[index]
    assert cloud["duration_s"] == 10.0  # type: ignore[index]
    # The result carries the cloud clip's probed frame count / fps.
    assert result.num_frames == 80
    assert result.fps == 16
    # Sidecar records which backend produced the extension.
    data = json.loads(result.path.with_suffix(".json").read_text())
    assert data["backend"] == "cloud"


def test_probe_clip_stats_parses_fps_and_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ffprobe 'r_frame_rate\\nduration' output yields (num_frames, fps); garbage None."""
    monkeypatch.setattr(vep.shutil, "which", lambda _name: "/usr/bin/ffprobe")

    class _Ok:
        returncode = 0
        stdout = b"30/1\n2.0\n"

    monkeypatch.setattr(vep, "_run_ffmpeg", lambda _cmd: _Ok())
    assert vep._probe_clip_stats(tmp_path / "v.mp4") == (60, 30)

    class _Garbage:
        returncode = 0
        stdout = b"not-a-rate"

    monkeypatch.setattr(vep, "_run_ffmpeg", lambda _cmd: _Garbage())
    assert vep._probe_clip_stats(tmp_path / "v.mp4") is None


def test_extract_last_frame_raises_on_ffmpeg_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A non-zero ffmpeg exit surfaces as a RuntimeError carrying stderr."""
    monkeypatch.setattr(vep.shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    class _Proc:
        returncode = 1
        stderr = b"boom: bad input"

    monkeypatch.setattr(vep, "_run_ffmpeg", lambda _cmd: _Proc())
    with pytest.raises(RuntimeError, match="boom: bad input"):
        vep._extract_last_frame(tmp_path / "in.mp4", tmp_path / "out.png", seek_seconds=3.0)


def test_probe_dimensions_parses_wxh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """ffprobe 'WxH' output parses to a tuple; garbage yields None."""
    monkeypatch.setattr(vep.shutil, "which", lambda _name: "/usr/bin/ffprobe")

    class _Ok:
        returncode = 0
        stdout = b"1920x1080\n"

    monkeypatch.setattr(vep, "_run_ffmpeg", lambda _cmd: _Ok())
    assert vep._probe_dimensions(tmp_path / "v.mp4") == (1920, 1080)

    class _Garbage:
        returncode = 0
        stdout = b"not-a-size"

    monkeypatch.setattr(vep, "_run_ffmpeg", lambda _cmd: _Garbage())
    assert vep._probe_dimensions(tmp_path / "v.mp4") is None


def test_concat_falls_back_to_reencode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failed stream-copy triggers the re-encode fallback, which succeeds."""
    monkeypatch.setattr(vep.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    original = tmp_path / "a.mp4"
    clip = tmp_path / "b.mp4"
    output = tmp_path / "out.mp4"
    original.write_bytes(b"A")
    clip.write_bytes(b"B")

    calls: list[list[str]] = []

    class _Fail:
        returncode = 1
        stderr = b"copy mismatch"

    class _Ok:
        returncode = 0
        stderr = b""

    def fake_run(cmd: list[str]) -> object:
        calls.append(cmd)
        if len(calls) == 1:
            return _Fail()  # stream-copy fails
        output.write_bytes(b"REENCODED")  # fallback writes the output
        return _Ok()

    monkeypatch.setattr(vep, "_run_ffmpeg", fake_run)
    vep._concat_videos(original, clip, output, tmp_path)
    assert output.exists()
    assert len(calls) == 2  # copy attempt + re-encode fallback
    assert "-c" in calls[0] and "copy" in calls[0]  # first was stream-copy
    assert "-filter_complex" in calls[1]  # second was the re-encode
