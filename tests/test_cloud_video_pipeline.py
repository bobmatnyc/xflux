"""Unit tests for xgen.cloud_video.pipeline (cloud text-to-video orchestrator).

All OFFLINE — the _resolve_video_provider seam is monkeypatched to a fake
VideoProvider whose submit/poll/download write real files, so no httpx and no
real key are touched. Covers: full orchestration order (submit → poll →
download → sidecar), the FAILED-poll-raises path, the stall-timeout path, and
the JSON sidecar contents.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Initialise xgen.api BEFORE importing any xgen.providers.* submodule (see the
# same guard in tests/test_video_providers.py): the providers package imports
# xgen.api.schemas at init, so a provider-first import re-enters the
# providers<->api cycle.
import xgen.api  # noqa: F401,E402 — ordering guard (see comment above)
from xgen.cloud_video import pipeline as cvp
from xgen.cloud_video.pipeline import CloudVideoResult, CloudVideoSpec, run_cloud_video
from xgen.config import AppConfig
from xgen.providers.video_base import (
    VideoJobHandle,
    VideoJobStatus,
    VideoPollResult,
    VideoProvider,
    VideoProviderModelSpec,
)


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    """AppConfig with output pinned under tmp_path (no env leakage)."""
    return AppConfig(_env_file=None, output_dir=tmp_path / "out", organize_by_date=False)


class _FakeProvider(VideoProvider):
    """A VideoProvider whose three methods record calls and write a tiny MP4."""

    name = "atlascloud"
    CATALOGUE = (VideoProviderModelSpec(name="m", kind="t2v", default_duration_s=5.0),)

    def __init__(self, *, poll_results: list[VideoPollResult]) -> None:
        self._poll_results = poll_results
        self.calls: dict[str, object] = {}

    def submit(self, req: CloudVideoSpec, config: AppConfig) -> VideoJobHandle:  # type: ignore[override]
        self.calls["submit"] = req
        return VideoJobHandle(provider=self.name, external_id="ext-123", model=req.model)

    def poll(self, handle: VideoJobHandle, config: AppConfig) -> VideoPollResult:  # type: ignore[override]
        self.calls.setdefault("poll_count", 0)
        self.calls["poll_count"] = int(self.calls["poll_count"]) + 1  # type: ignore[arg-type]
        return self._poll_results.pop(0)

    def download(self, poll_result: VideoPollResult, dest: Path, config: AppConfig) -> None:  # type: ignore[override]
        self.calls["download_url"] = poll_result.video_url
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"FAKE-CLOUD-MP4")


def _install(monkeypatch: pytest.MonkeyPatch, provider: _FakeProvider) -> None:
    monkeypatch.setattr(cvp, "_resolve_video_provider", lambda _name: provider)


def _spec(**overrides: object) -> CloudVideoSpec:
    base: dict[str, object] = {
        "prompt": "a red fox in the snow",
        "provider": "atlascloud",
        "model": "alibaba/wan-2.7/text-to-video",
    }
    base.update(overrides)
    return CloudVideoSpec(**base)  # type: ignore[arg-type]


def test_full_pipeline_success(monkeypatch: pytest.MonkeyPatch, cfg: AppConfig) -> None:
    """submit → poll(SUCCEEDED) → download → sidecar; result echoes the request."""
    provider = _FakeProvider(
        poll_results=[VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url="https://x/o.mp4")]
    )
    _install(monkeypatch, provider)

    result = run_cloud_video(_spec(duration_s=4.0, seed=7), cfg)

    assert isinstance(result, CloudVideoResult)
    assert result.path.exists()
    assert result.path.read_bytes() == b"FAKE-CLOUD-MP4"
    assert result.provider == "atlascloud"
    assert result.model == "alibaba/wan-2.7/text-to-video"
    assert result.external_id == "ext-123"
    assert provider.calls["download_url"] == "https://x/o.mp4"

    # Sidecar written next to the output.
    sidecar = result.path.with_suffix(".json")
    assert sidecar.exists()
    data = json.loads(sidecar.read_text())
    assert data["prompt"] == "a red fox in the snow"
    assert data["provider"] == "atlascloud"
    assert data["external_id"] == "ext-123"
    assert data["seed"] == 7


def test_pipeline_polls_through_non_terminal_states(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig
) -> None:
    """QUEUED then PROCESSING then SUCCEEDED — the loop keeps polling to terminal."""
    provider = _FakeProvider(
        poll_results=[
            VideoPollResult(status=VideoJobStatus.QUEUED),
            VideoPollResult(status=VideoJobStatus.PROCESSING),
            VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url="https://x/o.mp4"),
        ]
    )
    _install(monkeypatch, provider)
    # Make the inter-poll sleep instant so the test is fast.
    monkeypatch.setattr(cvp.time, "sleep", lambda _s: None)

    result = run_cloud_video(_spec(), cfg)
    assert result.path.exists()
    assert provider.calls["poll_count"] == 3


def test_pipeline_raises_on_failed(monkeypatch: pytest.MonkeyPatch, cfg: AppConfig) -> None:
    """A FAILED poll raises a RuntimeError carrying the provider error."""
    provider = _FakeProvider(
        poll_results=[VideoPollResult(status=VideoJobStatus.FAILED, error="provider boom")]
    )
    _install(monkeypatch, provider)
    with pytest.raises(RuntimeError, match="provider boom"):
        run_cloud_video(_spec(), cfg)


def test_pipeline_stall_timeout(monkeypatch: pytest.MonkeyPatch, cfg: AppConfig) -> None:
    """A never-terminal job raises the stall RuntimeError once the clock passes the cap."""

    class _NeverDone(_FakeProvider):
        def poll(self, handle: VideoJobHandle, config: AppConfig) -> VideoPollResult:  # type: ignore[override]
            return VideoPollResult(status=VideoJobStatus.PROCESSING)

    provider = _NeverDone(poll_results=[])
    _install(monkeypatch, provider)
    monkeypatch.setattr(cvp.time, "sleep", lambda _s: None)
    # Advance the monotonic clock past the stall timeout on the second reading.
    ticks = iter([0.0, cvp._STALL_TIMEOUT_SECONDS + 1.0])
    monkeypatch.setattr(cvp.time, "monotonic", lambda: next(ticks))

    with pytest.raises(RuntimeError, match="did not complete"):
        run_cloud_video(_spec(), cfg)


def test_output_dir_override(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """spec.output_dir wins over config.get_output_dir('videos')."""
    provider = _FakeProvider(
        poll_results=[VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url="https://x/o.mp4")]
    )
    _install(monkeypatch, provider)
    custom = tmp_path / "custom-videos"
    result = run_cloud_video(_spec(output_dir=custom), cfg)
    assert result.path.parent == custom


def test_i2v_source_image_reaches_provider(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """A source_image on an i2v-capable provider flows through to submit()."""
    provider = _FakeProvider(
        poll_results=[VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url="https://x/o.mp4")]
    )
    provider.supports_i2v = True  # AtlasCloud advertises i2v in production
    _install(monkeypatch, provider)
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"PNG")

    run_cloud_video(_spec(source_image=frame), cfg)
    submitted = provider.calls["submit"]
    assert isinstance(submitted, CloudVideoSpec)
    assert submitted.source_image == frame


def test_i2v_guard_rejects_t2v_only_provider(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, tmp_path: Path
) -> None:
    """A source_image routed to a provider without supports_i2v raises pre-network."""
    provider = _FakeProvider(poll_results=[])  # supports_i2v defaults False
    _install(monkeypatch, provider)
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"PNG")

    with pytest.raises(RuntimeError, match="does not support image-to-video"):
        run_cloud_video(_spec(source_image=frame), cfg)
    # The guard fires before any submit/poll/download.
    assert "submit" not in provider.calls
