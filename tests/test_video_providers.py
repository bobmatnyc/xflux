"""Offline tests for the cloud-video provider adapter layer (xgen.providers video).

Why: The VideoProvider layer is the async seam every cloud-video job flows
     through. These tests lock in the registry contract and each adapter's
     submit/poll/download request-building, response-decoding, and error paths
     WITHOUT any network access — fake httpx.post/httpx.get stand in for the
     provider APIs. AtlasCloud's request/response shape was live-verified
     end-to-end 2026-07-15; Together's submit endpoint/shape were confirmed live
     but its response/poll shape is inferred (no account video entitlement) —
     these tests pin the adapter's parsing of that inferred shape.
Test: Run with `-m 'not integration'` (the default) — nothing here hits the
     network or requires a real key.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

# Initialise xgen.api BEFORE importing any xgen.providers.* submodule. The
# providers package imports xgen.api.schemas at package-init time (via
# providers.base / the concrete adapters), so importing a provider submodule
# first would re-enter the partially-initialised providers<->api cycle. This is
# the same import ordering tests/test_providers.py relies on.
import xgen.api  # noqa: F401,E402 — ordering guard (see comment above)
from xgen.cloud_video.pipeline import CloudVideoSpec
from xgen.config import AppConfig
from xgen.providers.atlascloud_video import AtlasCloudVideoProvider
from xgen.providers.together_video import TogetherVideoProvider
from xgen.providers.video_base import (
    VideoJobHandle,
    VideoJobStatus,
    VideoPollResult,
    VideoProvider,
    VideoProviderModelSpec,
)
from xgen.providers.video_registry import VIDEO_PROVIDERS, resolve_video_provider


class _FakeResponse:
    """Minimal stand-in for an httpx.Response (only what the adapters read)."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        json_body: dict[str, Any] | None = None,
        content: bytes = b"",
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json = json_body
        self.content = content
        self.text = text

    def json(self) -> dict[str, Any]:
        assert self._json is not None
        return self._json


def _config(
    tmp_path: Path,
    *,
    atlascloud_key: str | None = "atlas_test_key",
    together_key: str | None = "together_test_key",
) -> AppConfig:
    """AppConfig with output under tmp_path and fixed (fake) keys.

    The provider keys carry validation_alias(es), so they cannot be set by field
    name at construction — model_copy(update=...) sets them by name, bypassing
    the alias, without reading the real .env.local (suppressed by _env_file=None).
    """
    base = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
    return base.model_copy(
        update={"atlascloud_api_key": atlascloud_key, "together_api_key": together_key}
    )


def _spec(**overrides: Any) -> CloudVideoSpec:
    base: dict[str, Any] = {
        "prompt": "a red fox trotting through fresh snow at dawn",
        "provider": "atlascloud",
        "model": "alibaba/wan-2.7/text-to-video",
    }
    base.update(overrides)
    return CloudVideoSpec(**base)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


class TestRegistry:
    def test_providers_catalogue(self) -> None:
        assert set(VIDEO_PROVIDERS) == {"together", "atlascloud"}

    def test_resolve_atlascloud(self) -> None:
        p = resolve_video_provider("atlascloud")
        assert isinstance(p, AtlasCloudVideoProvider)
        assert p.name == "atlascloud"
        assert p.supports_i2v is True

    def test_resolve_together(self) -> None:
        p = resolve_video_provider("together")
        assert isinstance(p, TogetherVideoProvider)
        assert p.name == "together"
        assert p.supports_i2v is False

    def test_resolve_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown video provider"):
            resolve_video_provider("bogus")


class TestABCContract:
    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            VideoProvider()  # type: ignore[abstract]

    def test_defaults(self) -> None:
        assert VideoProvider.CATALOGUE == ()
        assert VideoProvider.supports_i2v is False


class TestCatalogues:
    def test_atlascloud_catalogue(self) -> None:
        from xgen.providers.atlascloud_video import _MODEL_DEFAULT_DURATION_S

        names = [s.name for s in AtlasCloudVideoProvider.CATALOGUE]
        assert names == list(_MODEL_DEFAULT_DURATION_S)
        assert "alibaba/wan-2.7/text-to-video" in names
        for spec in AtlasCloudVideoProvider.CATALOGUE:
            assert isinstance(spec, VideoProviderModelSpec)
            assert spec.kind == "t2v"
            assert spec.moderated is False

    def test_together_catalogue(self) -> None:
        names = [s.name for s in TogetherVideoProvider.CATALOGUE]
        assert names == ["Wan-AI/wan2.7-t2v"]
        assert all(s.kind == "t2v" for s in TogetherVideoProvider.CATALOGUE)


# --------------------------------------------------------------------------- #
# AtlasCloudVideoProvider (contract live-verified 2026-07-15)
# --------------------------------------------------------------------------- #


class TestAtlasCloudVideoProvider:
    def test_submit_builds_body_and_returns_handle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["url"] = url
            captured["json"] = kwargs["json"]
            captured["headers"] = kwargs["headers"]
            return _FakeResponse(
                json_body={"code": 200, "data": {"id": "req-123", "status": "processing"}}
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        handle = AtlasCloudVideoProvider().submit(
            _spec(width=1024, height=576, duration_s=4, seed=99), _config(tmp_path)
        )

        assert handle == VideoJobHandle(
            provider="atlascloud", external_id="req-123", model="alibaba/wan-2.7/text-to-video"
        )
        assert captured["url"].endswith("/api/v1/model/generateImage")
        assert captured["headers"]["Authorization"] == "Bearer atlas_test_key"
        body = captured["json"]
        assert body["model"] == "alibaba/wan-2.7/text-to-video"
        assert body["resolution"] == "720P"  # long edge 1024 < 1080-HD threshold
        assert body["ratio"] == "16:9"
        assert body["duration"] == 4
        assert body["seed"] == 99
        # Video is always async — no sync mode flag.
        assert "enable_sync_mode" not in body
        # A plain t2v request carries NO inline image and keeps the t2v model.
        assert "image" not in body

    def test_submit_i2v_inlines_frame_and_swaps_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A source_image makes submit() an i2v call: inline base64 + i2v model."""
        import base64

        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(json_body={"code": 200, "data": {"id": "i2v-1"}})

        monkeypatch.setattr("httpx.post", _fake_post)
        frame = tmp_path / "frame.png"
        frame.write_bytes(b"\x89PNG-frame-bytes")

        handle = AtlasCloudVideoProvider().submit(_spec(source_image=frame), _config(tmp_path))

        body = captured["json"]
        # The t2v slug was swapped to its image-to-video sibling.
        assert body["model"] == "alibaba/wan-2.7/image-to-video"
        assert handle.model == "alibaba/wan-2.7/image-to-video"
        # The frame rides inline as a base64 PNG data-URI (NO public hosting).
        assert body["image"].startswith("data:image/png;base64,")
        payload = body["image"].split(",", 1)[1]
        assert base64.b64decode(payload) == b"\x89PNG-frame-bytes"

    def test_submit_defaults_when_no_dims_or_seed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(json_body={"code": 200, "data": {"id": "x"}})

        monkeypatch.setattr("httpx.post", _fake_post)
        AtlasCloudVideoProvider().submit(_spec(), _config(tmp_path))
        assert captured["json"]["resolution"] == "720P"
        assert captured["json"]["ratio"] == "16:9"
        assert captured["json"]["duration"] == 5  # provider default
        assert captured["json"]["seed"] == -1  # random sentinel

    def test_submit_hd_resolution_from_long_edge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            "httpx.post",
            lambda url, **kw: (
                captured.update(kw["json"]) or _FakeResponse(json_body={"data": {"id": "x"}})
            ),
        )
        AtlasCloudVideoProvider().submit(_spec(width=1920, height=1080), _config(tmp_path))
        assert captured["resolution"] == "1080P"

    def test_submit_missing_key_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="ATLASCLOUD_API_KEY"):
            AtlasCloudVideoProvider().submit(_spec(), _config(tmp_path, atlascloud_key=None))

    def test_submit_non_200_raises_with_status(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "httpx.post", lambda url, **kw: _FakeResponse(status_code=401, text="unauthorized")
        )
        with pytest.raises(RuntimeError, match="401"):
            AtlasCloudVideoProvider().submit(_spec(), _config(tmp_path))

    def test_poll_processing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "httpx.get",
            lambda url, **kw: _FakeResponse(
                json_body={"data": {"status": "processing", "outputs": None}}
            ),
        )
        result = AtlasCloudVideoProvider().poll(
            VideoJobHandle("atlascloud", "req-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.PROCESSING
        assert result.video_url is None

    def test_poll_completed_returns_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "httpx.get",
            lambda url, **kw: _FakeResponse(
                json_body={"data": {"status": "completed", "outputs": ["https://x/out.mp4"]}}
            ),
        )
        result = AtlasCloudVideoProvider().poll(
            VideoJobHandle("atlascloud", "req-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.SUCCEEDED
        assert result.video_url == "https://x/out.mp4"

    def test_poll_failed_carries_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "httpx.get",
            lambda url, **kw: _FakeResponse(
                json_body={"data": {"status": "failed", "error": "boom"}}
            ),
        )
        result = AtlasCloudVideoProvider().poll(
            VideoJobHandle("atlascloud", "req-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.FAILED
        assert result.error == "boom"

    def test_poll_nsfw_is_failed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "httpx.get",
            lambda url, **kw: _FakeResponse(
                json_body={"data": {"status": "completed", "has_nsfw_contents": [True]}}
            ),
        )
        result = AtlasCloudVideoProvider().poll(
            VideoJobHandle("atlascloud", "req-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.FAILED
        assert "filtered content" in (result.error or "")

    def test_download_writes_bytes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def _fake_get(url: str, **kwargs: Any) -> _FakeResponse:
            captured["url"] = url
            captured["follow_redirects"] = kwargs.get("follow_redirects")
            return _FakeResponse(content=b"MP4-BYTES")

        monkeypatch.setattr("httpx.get", _fake_get)
        dest = tmp_path / "out" / "clip.mp4"
        AtlasCloudVideoProvider().download(
            VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url="https://x/out.mp4"),
            dest,
            _config(tmp_path),
        )
        assert dest.read_bytes() == b"MP4-BYTES"
        assert captured["follow_redirects"] is True

    def test_download_without_url_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="without a completed video URL"):
            AtlasCloudVideoProvider().download(
                VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url=None),
                tmp_path / "x.mp4",
                _config(tmp_path),
            )

    def test_to_i2v_model(self) -> None:
        """t2v slug -> i2v sibling; an already-i2v slug round-trips unchanged."""
        from xgen.providers.atlascloud_video import _to_i2v_model

        assert _to_i2v_model("alibaba/wan-2.7/text-to-video") == "alibaba/wan-2.7/image-to-video"
        assert _to_i2v_model("alibaba/wan-2.7/image-to-video") == "alibaba/wan-2.7/image-to-video"


# --------------------------------------------------------------------------- #
# TogetherVideoProvider (endpoint/shape confirmed; response shape inferred)
# --------------------------------------------------------------------------- #


class TestTogetherVideoProvider:
    def test_submit_builds_payload_wrapped_body(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["url"] = url
            captured["json"] = kwargs["json"]
            return _FakeResponse(json_body={"id": "job-abc", "status": "queued"})

        monkeypatch.setattr("httpx.post", _fake_post)
        spec = _spec(provider="together", model="Wan-AI/wan2.7-t2v", width=1280, seed=3)
        handle = TogetherVideoProvider().submit(spec, _config(tmp_path))

        assert handle.external_id == "job-abc"
        assert handle.provider == "together"
        assert captured["url"].endswith("/v1/videos/generations")
        # Confirmed shape: {model, payload:{...}}.
        assert captured["json"]["model"] == "Wan-AI/wan2.7-t2v"
        assert captured["json"]["payload"]["prompt"].startswith("a red fox")
        assert captured["json"]["payload"]["width"] == 1280
        assert captured["json"]["payload"]["seed"] == 3

    def test_submit_missing_key_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="TOGETHER_API_KEY"):
            TogetherVideoProvider().submit(
                _spec(provider="together", model="Wan-AI/wan2.7-t2v"),
                _config(tmp_path, together_key=None),
            )

    def test_submit_model_not_found_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The live account's entitlement error (400 model_not_found) surfaces."""
        monkeypatch.setattr(
            "httpx.post",
            lambda url, **kw: _FakeResponse(status_code=400, text="model_not_found"),
        )
        with pytest.raises(RuntimeError, match="400"):
            TogetherVideoProvider().submit(
                _spec(provider="together", model="Wan-AI/wan2.7-t2v"), _config(tmp_path)
            )

    def test_poll_succeeded_extracts_url_variants(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # output as {url}
        monkeypatch.setattr(
            "httpx.get",
            lambda url, **kw: _FakeResponse(
                json_body={"status": "completed", "output": {"url": "https://x/v.mp4"}}
            ),
        )
        result = TogetherVideoProvider().poll(
            VideoJobHandle("together", "job-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.SUCCEEDED
        assert result.video_url == "https://x/v.mp4"

    def test_poll_running_is_processing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "httpx.get", lambda url, **kw: _FakeResponse(json_body={"status": "running"})
        )
        result = TogetherVideoProvider().poll(
            VideoJobHandle("together", "job-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.PROCESSING

    def test_poll_failed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "httpx.get",
            lambda url, **kw: _FakeResponse(json_body={"status": "failed", "error": "nope"}),
        )
        result = TogetherVideoProvider().poll(
            VideoJobHandle("together", "job-1", "m"), _config(tmp_path)
        )
        assert result.status == VideoJobStatus.FAILED
        assert result.error == "nope"

    def test_download_writes_bytes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("httpx.get", lambda url, **kw: _FakeResponse(content=b"TOGETHER-MP4"))
        dest = tmp_path / "out" / "clip.mp4"
        TogetherVideoProvider().download(
            VideoPollResult(status=VideoJobStatus.SUCCEEDED, video_url="https://x/v.mp4"),
            dest,
            _config(tmp_path),
        )
        assert dest.read_bytes() == b"TOGETHER-MP4"


class TestOutputUrlExtractor:
    """The inferred Together success shapes each parse to a URL."""

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ({"output": "http://x.mp4"}, "http://x.mp4"),
            ({"output": {"url": "u"}}, "u"),
            ({"output": ["http://a.mp4"]}, "http://a.mp4"),
            ({"output": [{"url": "u2"}]}, "u2"),
            ({"video_url": "v"}, "v"),
            ({"url": "w"}, "w"),
            ({}, None),
        ],
    )
    def test_extract(self, record: dict[str, Any], expected: str | None) -> None:
        from xgen.providers.together_video import _extract_output_url

        assert _extract_output_url(record) == expected
