"""Offline tests for the image-provider adapter layer (xgen.providers).

Why: The provider layer is the seam every generation flows through. These tests
     lock in the registry contract and the Fireworks adapter's request-building,
     response-decoding, sidecar, and error paths WITHOUT any network access — a
     fake httpx.post stands in for the Fireworks API, and no MLX/mflux weights
     are ever loaded.
What: Covers registry resolution, the MlxProvider forwarding contract (via a
     monkeypatched generate_image), and the FireworksProvider happy path +
     every documented error path.
Test: Run with `-m 'not integration'` (the default) — nothing here hits the
     network or requires a real key.
"""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.providers.atlascloud import AtlasCloudProvider
from xgen.providers.fireworks import FireworksProvider
from xgen.providers.mlx import MlxProvider
from xgen.providers.registry import PROVIDERS, resolve_provider
from xgen.providers.together import TogetherProvider


def _tiny_png_bytes(width: int = 8, height: int = 8) -> bytes:
    """Return a real, Pillow-decodable PNG (so save + reopen works in tests)."""
    buf = BytesIO()
    Image.new("RGB", (width, height), (200, 40, 40)).save(buf, format="PNG")
    return buf.getvalue()


def _tiny_jpeg_bytes(width: int = 8, height: int = 8) -> bytes:
    """Return real JPEG bytes — cloud providers often return JPEG despite a .png
    filename, so the adapters must re-encode to a genuine PNG on save."""
    buf = BytesIO()
    Image.new("RGB", (width, height), (200, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


class _FakeResponse:
    """Minimal stand-in for an httpx.Response (only what the adapter reads)."""

    def __init__(
        self,
        *,
        status_code: int,
        content_type: str,
        json_body: dict[str, Any] | None = None,
        content: bytes = b"",
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._json = json_body
        self.content = content
        self.text = text

    def json(self) -> dict[str, Any]:
        assert self._json is not None
        return self._json


def _fireworks_config(
    tmp_path: Path, *, key: str | None = "fw_test_key", disable_moderation: bool = True
) -> AppConfig:
    """An AppConfig with output under tmp_path and a fixed (fake) key.

    fireworks_api_key/disable_moderation carry validation_alias(es), so they
    cannot be populated by field name at construction — model_copy(update=...)
    sets them by name, bypassing the alias, without reading the real .env.local
    (suppressed by _env_file=None).
    """
    base = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
    return base.model_copy(
        update={"fireworks_api_key": key, "disable_moderation": disable_moderation}
    )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


class TestRegistry:
    def test_providers_catalogue(self) -> None:
        assert set(PROVIDERS) == {"local", "fireworks", "together", "atlascloud"}

    def test_resolve_local(self) -> None:
        p = resolve_provider("local")
        assert isinstance(p, MlxProvider)
        assert p.name == "local"
        assert p.supports_img2img is True

    def test_resolve_fireworks(self) -> None:
        p = resolve_provider("fireworks")
        assert isinstance(p, FireworksProvider)
        assert p.name == "fireworks"
        assert p.supports_img2img is False

    def test_resolve_together(self) -> None:
        p = resolve_provider("together")
        assert isinstance(p, TogetherProvider)
        assert p.name == "together"
        # img2img/image-edit enabled (FLUX Kontext, inline base64 data-URI).
        assert p.supports_img2img is True

    def test_resolve_atlascloud(self) -> None:
        p = resolve_provider("atlascloud")
        assert isinstance(p, AtlasCloudProvider)
        assert p.name == "atlascloud"
        # img2img/image-edit enabled (flux-kontext-dev / qwen edit, inline base64).
        assert p.supports_img2img is True

    def test_resolve_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown image provider"):
            resolve_provider("bogus")

    def test_provider_supports_edit_model(self) -> None:
        from xgen.providers.registry import provider_supports_edit_model

        # Cloud edit models -> True.
        assert provider_supports_edit_model("together", "black-forest-labs/FLUX.1-kontext-pro")
        assert provider_supports_edit_model("atlascloud", "black-forest-labs/flux-kontext-dev")
        assert provider_supports_edit_model("atlascloud", "qwen/qwen-image-2.0/edit")
        # Cloud t2i models, unknown models, unknown providers, local -> False.
        assert not provider_supports_edit_model("together", "black-forest-labs/FLUX.1-schnell")
        assert not provider_supports_edit_model("atlascloud", "black-forest-labs/flux-schnell")
        assert not provider_supports_edit_model("together", "does-not-exist")
        assert not provider_supports_edit_model("bogus", "whatever")
        assert not provider_supports_edit_model("local", "dev")

    def test_provider_model_max_images(self) -> None:
        from xgen.providers.registry import provider_model_max_images

        # AtlasCloud multi-image edit models -> their per-model cap.
        assert provider_model_max_images("atlascloud", "google/nano-banana-2/edit") == 6
        assert provider_model_max_images("atlascloud", "alibaba/qwen-image/edit-plus") == 3
        assert provider_model_max_images("atlascloud", "qwen/qwen-image-2.0/edit") == 3
        # Single-image edit + t2i + Together edit -> 1.
        assert provider_model_max_images("atlascloud", "black-forest-labs/flux-kontext-dev") == 1
        assert provider_model_max_images("atlascloud", "black-forest-labs/flux-schnell") == 1
        assert provider_model_max_images("together", "black-forest-labs/FLUX.1-kontext-pro") == 1
        # local / unknown provider / unknown model -> 1 (safe default).
        assert provider_model_max_images("local", "dev") == 1
        assert provider_model_max_images("bogus", "whatever") == 1
        assert provider_model_max_images("atlascloud", "does-not-exist") == 1


class TestImageEncoder:
    def test_encode_image_as_png_data_uri_roundtrips(self, tmp_path: Path) -> None:
        """A JPEG on disk encodes to a `data:image/png;base64,` URI decodable as PNG."""
        from xgen.providers.base import encode_image_as_png_data_uri

        src = tmp_path / "src.jpg"
        src.write_bytes(_tiny_jpeg_bytes())
        uri = encode_image_as_png_data_uri(str(src))
        assert uri.startswith("data:image/png;base64,")
        raw = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(BytesIO(raw)) as img:
            assert img.format == "PNG"


class TestProviderCatalogue:
    """#97: each cloud provider's CATALOGUE is the single source of truth for
    the model names it advertises via GET /v1/models — this locks each
    CATALOGUE to that provider's own `_MODEL_DEFAULT_STEPS` so the two can
    never silently drift, and locks the local provider's CATALOGUE to empty
    (it is sourced from MODEL_REGISTRY instead)."""

    def test_local_catalogue_is_empty(self) -> None:
        assert MlxProvider.CATALOGUE == ()

    def test_fireworks_catalogue_matches_model_default_steps(self) -> None:
        from xgen.providers.fireworks import _MODEL_DEFAULT_STEPS

        assert [spec.name for spec in FireworksProvider.CATALOGUE] == list(_MODEL_DEFAULT_STEPS)
        for spec in FireworksProvider.CATALOGUE:
            assert spec.default_steps == _MODEL_DEFAULT_STEPS[spec.name]
            assert spec.kind == "t2i"
            assert spec.default_guidance == 3.5

    def test_together_catalogue_matches_model_default_steps(self) -> None:
        from xgen.providers.together import _EDIT_MODEL_DEFAULT_STEPS, _MODEL_DEFAULT_STEPS

        t2i = [s for s in TogetherProvider.CATALOGUE if s.kind == "t2i"]
        edit = [s for s in TogetherProvider.CATALOGUE if s.kind == "edit"]
        assert [s.name for s in t2i] == list(_MODEL_DEFAULT_STEPS)
        assert [s.name for s in edit] == list(_EDIT_MODEL_DEFAULT_STEPS)
        for spec in t2i:
            assert spec.default_steps == _MODEL_DEFAULT_STEPS[spec.name]
        for spec in edit:
            assert spec.default_steps == _EDIT_MODEL_DEFAULT_STEPS[spec.name]

    def test_together_catalogue_moderated_flags(self) -> None:
        """The OpenAI-/Google-vendored Together models are flagged moderated=True
        (their server-side content policy can't be bypassed by our toggle or
        Together's own disable_safety_checker — confirmed 2026-07-14 against
        openai/gpt-image-2). Every permissive family, including Ideogram (softer,
        unconfirmed moderation), stays moderated=False."""
        by_name = {spec.name: spec.moderated for spec in TogetherProvider.CATALOGUE}
        for name in (
            "google/imagen-4.0-ultra",
            "google/flash-image-3.1",
            "google/gemini-3-pro-image",
            "openai/gpt-image-2",
        ):
            assert by_name[name] is True, name
        for name in (
            "black-forest-labs/FLUX.1-schnell",
            "black-forest-labs/FLUX.1-dev",
            "Qwen/Qwen-Image-2.0-Pro",
            "ideogram/ideogram-4.0",
        ):
            assert by_name[name] is False, name

    def test_together_catalogue_includes_live_verified_family_flagships(self) -> None:
        """One flagship t2i model per Together family, live-verified 2026-07-14
        (see the together module docstring). Locks in the exact model-id strings
        so a future edit can't silently drop or rename one."""
        t2i_names = [spec.name for spec in TogetherProvider.CATALOGUE if spec.kind == "t2i"]
        assert t2i_names == [
            "black-forest-labs/FLUX.1-schnell",
            "black-forest-labs/FLUX.1-dev",
            "black-forest-labs/FLUX.1.1-pro",
            "black-forest-labs/FLUX.2-max",
            "RunDiffusion/Juggernaut-pro-flux",
            "stabilityai/stable-diffusion-xl-base-1.0",
            "Qwen/Qwen-Image-2.0-Pro",
            "google/imagen-4.0-ultra",
            "google/flash-image-3.1",
            "google/gemini-3-pro-image",
            "openai/gpt-image-2",
            "Wan-AI/Wan2.6-image",
            "ByteDance/Seedream-5.0-lite",
            "ideogram/ideogram-4.0",
        ]
        # The FLUX Kontext image-EDIT flagships (kind="edit"), added this pass.
        edit_names = [spec.name for spec in TogetherProvider.CATALOGUE if spec.kind == "edit"]
        assert edit_names == [
            "black-forest-labs/FLUX.1-kontext-pro",
            "black-forest-labs/FLUX.1-kontext-max",
        ]
        assert all(spec.default_guidance == 3.5 for spec in TogetherProvider.CATALOGUE)

    def test_atlascloud_catalogue_matches_model_default_steps(self) -> None:
        from xgen.providers.atlascloud import _EDIT_MODEL_DEFAULT_STEPS, _MODEL_DEFAULT_STEPS

        t2i = [s for s in AtlasCloudProvider.CATALOGUE if s.kind == "t2i"]
        edit = [s for s in AtlasCloudProvider.CATALOGUE if s.kind == "edit"]
        assert [s.name for s in t2i] == list(_MODEL_DEFAULT_STEPS)
        assert [s.name for s in edit] == list(_EDIT_MODEL_DEFAULT_STEPS)
        for spec in t2i:
            assert spec.default_steps == _MODEL_DEFAULT_STEPS[spec.name]
        for spec in edit:
            assert spec.default_steps == _EDIT_MODEL_DEFAULT_STEPS[spec.name]

    def test_atlascloud_catalogue_moderated_flags(self) -> None:
        """The OpenAI-/Google-vendored AtlasCloud models are flagged
        moderated=True; the permissive families (FLUX, Seedream, Z-Image) and
        Ideogram (softer, unconfirmed moderation) stay moderated=False."""
        by_name = {spec.name: spec.moderated for spec in AtlasCloudProvider.CATALOGUE}
        for name in (
            "google/imagen4-ultra",
            "google/nano-banana-2/text-to-image",
            "openai/gpt-image-1/text-to-image",
            # Multi-image edit, google-vendored (#108).
            "google/nano-banana-2/edit",
        ):
            assert by_name[name] is True, name
        for name in (
            "black-forest-labs/flux-schnell",
            "black-forest-labs/flux-dev",
            "bytedance/seedream-v5.0-lite",
            "z-image/turbo",
            "ideogram/v4/quality/text-to-image",
            "alibaba/wan-2.7/text-to-image",
            "alibaba/wan-2.7-pro/text-to-image",
            # The non-google multi-image edit models (#108) stay unmoderated.
            "bytedance/seedream-v4.5/edit",
            "black-forest-labs/flux-2-pro/edit",
            "alibaba/qwen-image/edit-plus",
            "qwen/qwen-image-2.0/edit",
        ):
            assert by_name[name] is False, name

    def test_atlascloud_catalogue_includes_live_verified_family_flagships(self) -> None:
        """One flagship model per AtlasCloud family, live-verified 2026-07-14
        (see the atlascloud module docstring). Locks in the exact model-id
        strings so a future edit can't silently drop or rename one."""
        t2i_names = [spec.name for spec in AtlasCloudProvider.CATALOGUE if spec.kind == "t2i"]
        assert t2i_names == [
            "black-forest-labs/flux-schnell",
            "black-forest-labs/flux-dev",
            "black-forest-labs/flux-2-pro/text-to-image",
            "bytedance/seedream-v5.0-lite",
            "google/imagen4-ultra",
            "google/nano-banana-2/text-to-image",
            "z-image/turbo",
            "alibaba/wan-2.7/text-to-image",
            "alibaba/wan-2.7-pro/text-to-image",
            "ideogram/v4/quality/text-to-image",
            "openai/gpt-image-1/text-to-image",
        ]
        # The image-EDIT models (kind="edit"): the single-image Kontext/qwen,
        # plus the #108 multi-image models.
        edit_names = [spec.name for spec in AtlasCloudProvider.CATALOGUE if spec.kind == "edit"]
        assert edit_names == [
            "black-forest-labs/flux-kontext-dev",
            "qwen/qwen-image-2.0/edit",
            "google/nano-banana-2/edit",
            "bytedance/seedream-v4.5/edit",
            "black-forest-labs/flux-2-pro/edit",
            "alibaba/qwen-image/edit-plus",
        ]
        assert all(spec.default_guidance == 3.5 for spec in AtlasCloudProvider.CATALOGUE)

    def test_atlascloud_catalogue_max_images(self) -> None:
        """Per-model max_images (#108): 1 for t2i + the single-image Kontext
        edit; 3 for the qwen edit family; 6 for the other multi-image models."""
        from xgen.providers.atlascloud import _EDIT_MODEL_MAX_IMAGES

        by_name = {spec.name: spec.max_images for spec in AtlasCloudProvider.CATALOGUE}
        # Every t2i model is single-image.
        for spec in AtlasCloudProvider.CATALOGUE:
            if spec.kind == "t2i":
                assert spec.max_images == 1, spec.name
        # Edit-model caps track _EDIT_MODEL_MAX_IMAGES exactly.
        for name, cap in _EDIT_MODEL_MAX_IMAGES.items():
            assert by_name[name] == cap, name
        assert by_name["black-forest-labs/flux-kontext-dev"] == 1
        assert by_name["qwen/qwen-image-2.0/edit"] == 3
        assert by_name["google/nano-banana-2/edit"] == 6
        assert by_name["alibaba/qwen-image/edit-plus"] == 3


# --------------------------------------------------------------------------- #
# MlxProvider forwarding
# --------------------------------------------------------------------------- #


class TestMlxProviderForwarding:
    def test_forwards_t2i_kwargs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MlxProvider.generate forwards the t2i knobs into generate_image()."""
        captured: dict[str, Any] = {}

        def _fake_generate_image(prompt: str, **kwargs: Any) -> object:
            captured["prompt"] = prompt
            captured.update(kwargs)
            return object()  # provider returns whatever generate_image returns

        monkeypatch.setattr("xgen._api.generate_image", _fake_generate_image)
        req = GenerateRequest(prompt="a red fox", model="dev", seed=7, steps=10, guidance=3.0)
        MlxProvider().generate(req, AppConfig(_env_file=None))
        assert captured["prompt"] == "a red fox"
        assert captured["model"] == "dev"
        assert captured["seed"] == 7
        assert captured["steps"] == 10
        # No source image -> image/strength NOT forwarded.
        assert "image" not in captured
        assert "strength" not in captured

    def test_forwards_img2img_when_image_path_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def _fake_generate_image(prompt: str, **kwargs: Any) -> object:
            captured.update(kwargs)
            return object()

        monkeypatch.setattr("xgen._api.generate_image", _fake_generate_image)
        req = GenerateRequest(prompt="a red fox", image_path="/tmp/src.png", image_strength=0.4)
        MlxProvider().generate(req, AppConfig(_env_file=None))
        assert captured["image"] == "/tmp/src.png"
        assert captured["strength"] == 0.4

    def test_forwards_progress_cb_when_provided(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-None progress_cb is forwarded to generate_image() (local per-step)."""
        captured: dict[str, Any] = {}

        def _fake_generate_image(prompt: str, **kwargs: Any) -> object:
            captured.update(kwargs)
            return object()

        monkeypatch.setattr("xgen._api.generate_image", _fake_generate_image)
        req = GenerateRequest(prompt="a red fox", model="dev")

        def _cb(_frac: float, _step: int | None, _total: int | None) -> None:  # pragma: no cover
            pass

        MlxProvider().generate(req, AppConfig(_env_file=None), progress_cb=_cb)
        assert captured["progress_cb"] is _cb

    def test_omits_progress_cb_when_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """progress_cb=None (CLI/offline path) is NOT forwarded — call shape unchanged."""
        captured: dict[str, Any] = {}

        def _fake_generate_image(prompt: str, **kwargs: Any) -> object:
            captured.update(kwargs)
            return object()

        monkeypatch.setattr("xgen._api.generate_image", _fake_generate_image)
        req = GenerateRequest(prompt="a red fox", model="dev")
        MlxProvider().generate(req, AppConfig(_env_file=None))
        assert "progress_cb" not in captured


# --------------------------------------------------------------------------- #
# FireworksProvider
# --------------------------------------------------------------------------- #


class TestFireworksProvider:
    def test_happy_path_json_base64(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A JSON base64 (JPEG) response is re-encoded to real PNG + sidecar written."""
        # Provider returns JPEG bytes (the observed real-world case) — the
        # adapter must re-encode so the .png file is genuinely a PNG.
        jpeg = _tiny_jpeg_bytes()
        b64 = base64.b64encode(jpeg).decode("ascii")
        captured_request: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured_request["url"] = url
            captured_request["json"] = kwargs["json"]
            captured_request["headers"] = kwargs["headers"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"base64": b64, "finishReason": "SUCCESS", "seed": 123},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(
            prompt="a red fox in snow",
            model="flux-1-schnell-fp8",
            provider="fireworks",
            aspect_ratio="16:9",
            seed=42,
        )
        result = FireworksProvider().generate(req, cfg)

        # Correct endpoint + auth + body.
        assert captured_request["url"].endswith(
            "/workflows/accounts/fireworks/models/flux-1-schnell-fp8/text_to_image"
        )
        assert captured_request["headers"]["Authorization"] == "Bearer fw_test_key"
        assert captured_request["json"]["aspect_ratio"] == "16:9"
        assert captured_request["json"]["seed"] == 42
        assert "num_inference_steps" in captured_request["json"]
        # disable_moderation defaults True -> safety_check=False present.
        assert captured_request["json"]["safety_check"] is False

        # Saved file is a genuine PNG (re-encoded from the JPEG input), not raw
        # JPEG bytes masquerading under a .png name.
        assert result.path.exists()
        assert result.path.suffix == ".png"
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["provider"] == "fireworks"
        assert sidecar["model"] == "flux-1-schnell-fp8"
        assert sidecar["aspect_ratio"] == "16:9"
        # Returned seed from the response is recorded.
        assert result.seed == 123

    def test_progress_cb_accepted_and_never_called(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cloud provider accepts progress_cb but never invokes it (no steps).

        Why: The generate seam passes progress_cb uniformly to every provider;
             a cloud render is a single opaque HTTP call with no observable
             diffusion steps, so it must accept and ignore the callback — which
             is exactly what keeps the UI on its indeterminate sweep for cloud
             jobs.
        Test: A progress_cb that would fail the test if called is never called.
        """
        jpeg = _tiny_jpeg_bytes()
        b64 = base64.b64encode(jpeg).decode("ascii")

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"base64": b64, "finishReason": "SUCCESS", "seed": 1},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(prompt="a red fox", model="flux-1-schnell-fp8", provider="fireworks")

        calls: list[tuple[float, int | None, int | None]] = []
        FireworksProvider().generate(req, cfg, progress_cb=lambda f, s, t: calls.append((f, s, t)))
        assert calls == []

    def test_moderation_enabled_omits_safety_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        png = _tiny_png_bytes()
        b64 = base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"base64": b64, "seed": 1},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path, disable_moderation=False)
        req = GenerateRequest(prompt="a fox", model="flux-1-dev", provider="fireworks")
        FireworksProvider().generate(req, cfg)
        assert "safety_check" not in captured["json"]

    def test_per_request_moderation_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """req.disable_moderation overrides config.disable_moderation."""
        png = _tiny_png_bytes()
        b64 = base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"base64": b64, "seed": 1},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        # config default disables moderation, but the request re-enables it.
        cfg = _fireworks_config(tmp_path, disable_moderation=True)
        req = GenerateRequest(
            prompt="a fox", model="flux-1-dev", provider="fireworks", disable_moderation=False
        )
        FireworksProvider().generate(req, cfg)
        assert "safety_check" not in captured["json"]

    def test_binary_image_fallback(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A raw image body (no JSON) is re-encoded to a genuine PNG on save."""
        # A raw JPEG body must still land on disk as a real PNG.
        jpeg = _tiny_jpeg_bytes()

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(status_code=200, content_type="image/jpeg", content=jpeg)

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(prompt="a fox", model="flux-1-schnell-fp8", provider="fireworks")
        result = FireworksProvider().generate(req, cfg)
        assert result.path.exists()
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"

    def test_json_seq_content_type_is_not_read_as_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The response reader matched `"application/json" in content_type`,
             a SUBSTRING test that also matches `application/json-seq` — a
             record-stream type whose body is not a single JSON document. Reading
             it with resp.json() misclassifies the body shape.
        What: A 200 whose content-type is `application/json-seq` carrying a raw
             image body, which is what the binary fallback is for.
        Test: The image is saved (fallback taken), i.e. the reader did NOT treat
             `json-seq` as `json`.
        """
        jpeg = _tiny_jpeg_bytes()

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(status_code=200, content_type="application/json-seq", content=jpeg)

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(prompt="a fox", model="flux-1-schnell-fp8", provider="fireworks")
        result = FireworksProvider().generate(req, cfg)
        assert result.path.exists()

    def test_uppercase_json_content_type_is_read_as_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CONTROL (not a regression guard) — passes against the pre-fix source too.

        Why: The old `.lower()` substring test already handled casing here; this
             guards the wrong fix instead — swapping the substring test for a
             case-SENSITIVE equality check would narrow it too far and silently
             route a JSON error body into the binary-image fallback. Media types
             are case-insensitive (RFC 9110 8.3.1), so `Application/JSON` must
             keep taking the JSON branch, CONTENT_FILTERED handling included.
        What: A 200 `Application/JSON; charset=UTF-8` body reporting finishReason
             CONTENT_FILTERED.
        Test: RuntimeError naming the filter, not a silent binary-body save.
        """

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="Application/JSON; charset=UTF-8",
                json_body={"finishReason": "CONTENT_FILTERED"},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(prompt="a fox", model="flux-1-schnell-fp8", provider="fireworks")
        with pytest.raises(RuntimeError, match="CONTENT_FILTERED"):
            FireworksProvider().generate(req, cfg)

    def test_missing_key_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:  # pragma: no cover
            raise AssertionError("network must not be hit when key is missing")

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path, key=None)
        req = GenerateRequest(prompt="a fox", model="flux-1-dev", provider="fireworks")
        with pytest.raises(RuntimeError, match="FIREWORKS_API_KEY"):
            FireworksProvider().generate(req, cfg)

    def test_content_filtered_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"finishReason": "CONTENT_FILTERED"},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(prompt="a cat", model="flux-1-dev", provider="fireworks")
        with pytest.raises(RuntimeError, match="CONTENT_FILTERED"):
            FireworksProvider().generate(req, cfg)

    def test_non_200_raises_with_status(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=401,
                content_type="text/plain",
                text='{"error":{"message":"Unauthorized"}}',
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(prompt="a cat", model="flux-1-dev", provider="fireworks")
        with pytest.raises(RuntimeError, match="401"):
            FireworksProvider().generate(req, cfg)

    def test_img2img_rejected(self, tmp_path: Path) -> None:
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="flux-1-dev", provider="fireworks", image_path="/tmp/s.png"
        )
        with pytest.raises(ValueError, match="text-to-image only"):
            FireworksProvider().generate(req, cfg)

    def test_bad_aspect_ratio_rejected(self, tmp_path: Path) -> None:
        cfg = _fireworks_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="flux-1-dev", provider="fireworks", aspect_ratio="5:5"
        )
        with pytest.raises(ValueError, match="aspect_ratio"):
            FireworksProvider().generate(req, cfg)


# --------------------------------------------------------------------------- #
# TogetherProvider
# --------------------------------------------------------------------------- #


def _together_config(
    tmp_path: Path, *, key: str | None = "tg_test_key", disable_moderation: bool = True
) -> AppConfig:
    """An AppConfig with output under tmp_path and a fixed (fake) Together key.

    together_api_key/disable_moderation carry validation_alias(es), so they
    cannot be populated by field name at construction — model_copy(update=...)
    sets them by name, bypassing the alias, without reading the real .env.local
    (suppressed by _env_file=None).
    """
    base = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
    return base.model_copy(
        update={"together_api_key": key, "disable_moderation": disable_moderation}
    )


class TestTogetherProvider:
    def test_happy_path_json_base64(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A JSON b64_json (JPEG) response is re-encoded to real PNG + sidecar written."""
        # Together returns JPEG bytes in practice (confirmed) despite the .png
        # filename — the adapter must re-encode so the saved file is real PNG.
        jpeg = _tiny_jpeg_bytes()
        b64 = base64.b64encode(jpeg).decode("ascii")
        captured_request: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured_request["url"] = url
            captured_request["json"] = kwargs["json"]
            captured_request["headers"] = kwargs["headers"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={
                    "id": "abc-1",
                    "data": [{"b64_json": b64, "index": 0}],
                    "model": "black-forest-labs/FLUX.1-schnell",
                    "object": "list",
                },
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="a red fox in snow",
            model="black-forest-labs/FLUX.1-schnell",
            provider="together",
            width=768,
            height=512,
            seed=42,
        )
        result = TogetherProvider().generate(req, cfg)

        # Correct endpoint + auth + body shape.
        assert captured_request["url"] == "https://api.together.xyz/v1/images/generations"
        assert captured_request["headers"]["Authorization"] == "Bearer tg_test_key"
        body = captured_request["json"]
        assert body["model"] == "black-forest-labs/FLUX.1-schnell"
        assert body["prompt"] == "a red fox in snow"
        assert body["width"] == 768
        assert body["height"] == 512
        assert body["seed"] == 42
        assert body["n"] == 1
        assert body["response_format"] == "base64"
        # disable_moderation defaults True -> disable_safety_checker True.
        assert body["disable_safety_checker"] is True

        # Saved file is a genuine PNG (re-encoded from the JPEG input) + sidecar.
        assert result.path.exists()
        assert result.path.suffix == ".png"
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["provider"] == "together"
        assert sidecar["model"] == "black-forest-labs/FLUX.1-schnell"
        assert result.seed == 42

    def test_moderation_enabled_sets_flag_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Moderation ON (disable_moderation False) -> disable_safety_checker False."""
        png = _tiny_png_bytes()
        b64 = base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"data": [{"b64_json": b64}]},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path, disable_moderation=False)
        req = GenerateRequest(
            prompt="a fox", model="black-forest-labs/FLUX.1-schnell", provider="together"
        )
        TogetherProvider().generate(req, cfg)
        assert captured["json"]["disable_safety_checker"] is False

    def test_per_request_moderation_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """req.disable_moderation overrides config.disable_moderation."""
        png = _tiny_png_bytes()
        b64 = base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"data": [{"b64_json": b64}]},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        # config default disables moderation, but the request re-enables it.
        cfg = _together_config(tmp_path, disable_moderation=True)
        req = GenerateRequest(
            prompt="a fox",
            model="black-forest-labs/FLUX.1-schnell",
            provider="together",
            disable_moderation=False,
        )
        TogetherProvider().generate(req, cfg)
        assert captured["json"]["disable_safety_checker"] is False

    def test_missing_key_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:  # pragma: no cover
            raise AssertionError("network must not be hit when key is missing")

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path, key=None)
        req = GenerateRequest(
            prompt="a fox", model="black-forest-labs/FLUX.1-schnell", provider="together"
        )
        with pytest.raises(RuntimeError, match="TOGETHER_API_KEY"):
            TogetherProvider().generate(req, cfg)

    def test_safety_rejection_raises_moderation_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=400,
                content_type="application/json",
                text='{"error":{"message":"Request blocked by safety checker (NSFW)"}}',
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/FLUX.1-schnell", provider="together"
        )
        with pytest.raises(RuntimeError, match="filtered content"):
            TogetherProvider().generate(req, cfg)

    def test_non_200_raises_with_status(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=401,
                content_type="text/plain",
                text='{"error":{"message":"Unauthorized"}}',
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/FLUX.1-schnell", provider="together"
        )
        with pytest.raises(RuntimeError, match="401"):
            TogetherProvider().generate(req, cfg)

    def test_missing_data_field_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"id": "x", "object": "list"},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/FLUX.1-schnell", provider="together"
        )
        with pytest.raises(RuntimeError, match="data.*image array"):
            TogetherProvider().generate(req, cfg)

    def test_img2img_rejected(self, tmp_path: Path) -> None:
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat",
            model="black-forest-labs/FLUX.1-schnell",
            provider="together",
            image_path="/tmp/s.png",
        )
        with pytest.raises(ValueError, match="text-to-image only"):
            TogetherProvider().generate(req, cfg)

    def test_edit_model_inlines_image_url_data_uri(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Kontext edit model + source image -> body carries an `image_url`
        FULL data-URI (WITH the mime prefix); the response decodes to a PNG."""
        src = tmp_path / "src.png"
        src.write_bytes(_tiny_png_bytes())
        jpeg = _tiny_jpeg_bytes()
        b64 = base64.b64encode(jpeg).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={"data": [{"b64_json": b64, "index": 0}]},
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="make the fox blue",
            model="black-forest-labs/FLUX.1-kontext-pro",
            provider="together",
            image_path=str(src),
        )
        result = TogetherProvider().generate(req, cfg)
        image_url = captured["json"]["image_url"]
        assert image_url.startswith("data:image/png;base64,")
        # Decodes to a genuine PNG on save.
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["provider"] == "together"
        assert sidecar["model"] == "black-forest-labs/FLUX.1-kontext-pro"

    def test_edit_model_without_image_raises(self, tmp_path: Path) -> None:
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="make it blue",
            model="black-forest-labs/FLUX.1-kontext-pro",
            provider="together",
        )
        with pytest.raises(ValueError, match="requires a source image"):
            TogetherProvider().generate(req, cfg)

    def test_multiple_source_images_rejected(self, tmp_path: Path) -> None:
        """Together edit models are single-image only (#108): >1 source raises a
        clear error rather than being silently dropped to t2i."""
        a = tmp_path / "a.png"
        b = tmp_path / "b.png"
        a.write_bytes(_tiny_png_bytes())
        b.write_bytes(_tiny_png_bytes())
        cfg = _together_config(tmp_path)
        req = GenerateRequest(
            prompt="compose these",
            model="black-forest-labs/FLUX.1-kontext-pro",
            provider="together",
            image_path=str(a),
            image_paths=[str(a), str(b)],
        )
        with pytest.raises(ValueError, match="single source image only"):
            TogetherProvider().generate(req, cfg)


class TestTogetherPerModelBody:
    """Per-model request bodies (the _MODEL_QUIRKS table). Live-verified
    2026-07-14: Together's models reject different optional fields, so the body
    builder must omit/force exactly the right ones. These exercise _build_body
    directly (no network) — the SHAPE is the contract the live API enforces."""

    def test_default_body_carries_all_uniform_fields(self) -> None:
        from xgen.providers.together import _DEFAULT_QUIRKS, _build_body

        body = _build_body(
            model="black-forest-labs/FLUX.1.1-pro",
            prompt="p",
            width=768,
            height=512,
            steps=28,
            seed=7,
            disable_moderation=True,
            quirks=_DEFAULT_QUIRKS,
        )
        assert body["width"] == 768 and body["height"] == 512
        assert body["steps"] == 28
        assert body["seed"] == 7
        assert body["n"] == 1
        assert body["response_format"] == "base64"
        assert body["disable_safety_checker"] is True
        assert "image_size" not in body

    def test_no_steps_models_omit_steps(self) -> None:
        from xgen.providers.together import _MODEL_QUIRKS, _build_body

        for model in ("Qwen/Qwen-Image-2.0-Pro", "google/imagen-4.0-ultra"):
            body = _build_body(
                model=model,
                prompt="p",
                width=1024,
                height=1024,
                steps=28,
                seed=7,
                disable_moderation=True,
                quirks=_MODEL_QUIRKS[model],
            )
            assert "steps" not in body
            assert body["seed"] == 7
            assert body["width"] == 1024

    def test_gpt_image_omits_seed_and_steps(self) -> None:
        from xgen.providers.together import _MODEL_QUIRKS, _build_body

        model = "openai/gpt-image-2"
        body = _build_body(
            model=model,
            prompt="p",
            width=1024,
            height=1024,
            steps=28,
            seed=7,
            disable_moderation=True,
            quirks=_MODEL_QUIRKS[model],
        )
        assert "steps" not in body and "seed" not in body
        assert body["n"] == 1

    def test_gemini_pro_omits_n_and_steps(self) -> None:
        from xgen.providers.together import _MODEL_QUIRKS, _build_body

        model = "google/gemini-3-pro-image"
        body = _build_body(
            model=model,
            prompt="p",
            width=1024,
            height=1024,
            steps=28,
            seed=7,
            disable_moderation=True,
            quirks=_MODEL_QUIRKS[model],
        )
        assert "steps" not in body and "n" not in body
        assert body["seed"] == 7

    def test_forced_dims_models_override_requested_size(self) -> None:
        from xgen.providers.together import _MODEL_QUIRKS, _build_body

        for model, dim in (
            ("Wan-AI/Wan2.6-image", 1280),
            ("ByteDance/Seedream-5.0-lite", 2048),
        ):
            body = _build_body(
                model=model,
                prompt="p",
                width=1024,
                height=1024,
                steps=28,
                seed=7,
                disable_moderation=True,
                quirks=_MODEL_QUIRKS[model],
            )
            assert body["width"] == dim and body["height"] == dim
            assert "steps" not in body

    def test_ideogram_uses_image_size_enum_not_width_height(self) -> None:
        from xgen.providers.together import _MODEL_QUIRKS, _build_body

        model = "ideogram/ideogram-4.0"
        square = _build_body(
            model=model,
            prompt="p",
            width=1024,
            height=1024,
            steps=28,
            seed=7,
            disable_moderation=True,
            quirks=_MODEL_QUIRKS[model],
        )
        assert square["image_size"] == "square_hd"
        assert "width" not in square and "height" not in square and "steps" not in square

        wide = _build_body(
            model=model,
            prompt="p",
            width=1600,
            height=900,
            steps=28,
            seed=7,
            disable_moderation=True,
            quirks=_MODEL_QUIRKS[model],
        )
        assert wide["image_size"] == "landscape_16_9"


# --------------------------------------------------------------------------- #
# AtlasCloudProvider
# --------------------------------------------------------------------------- #


def _atlascloud_config(
    tmp_path: Path, *, key: str | None = "ac_test_key", disable_moderation: bool = True
) -> AppConfig:
    """An AppConfig with output under tmp_path and a fixed (fake) AtlasCloud key.

    atlascloud_api_key/disable_moderation carry validation_alias(es), so they
    cannot be populated by field name at construction — model_copy(update=...)
    sets them by name, bypassing the alias, without reading the real .env.local
    (suppressed by _env_file=None).
    """
    base = AppConfig(_env_file=None, output_dir=tmp_path, organize_by_date=False)
    return base.model_copy(
        update={"atlascloud_api_key": key, "disable_moderation": disable_moderation}
    )


def _atlas_envelope(
    output: str, *, has_nsfw: Any = None, status: str = "completed"
) -> dict[str, Any]:
    """Build a minimal AtlasCloud success envelope with one output data-URI."""
    return {
        "code": 200,
        "message": "success",
        "data": {
            "id": "ac-1",
            "model": "black-forest-labs/flux-schnell",
            "outputs": [output],
            "has_nsfw_contents": has_nsfw,
            "status": status,
            "error": "",
        },
    }


class TestAtlasCloudProvider:
    def test_happy_path_sync_base64(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A sync base64 data-URI (JPEG) output is re-encoded to real PNG + sidecar."""
        # AtlasCloud returns JPEG bytes in a data-URI in practice (confirmed) —
        # the adapter must strip the prefix and re-encode so the file is real PNG.
        jpeg = _tiny_jpeg_bytes()
        data_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        captured_request: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured_request["url"] = url
            captured_request["json"] = kwargs["json"]
            captured_request["headers"] = kwargs["headers"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a red fox in snow",
            model="black-forest-labs/flux-schnell",
            provider="atlascloud",
            width=768,
            height=512,
            seed=42,
        )
        result = AtlasCloudProvider().generate(req, cfg)

        # Correct endpoint + auth + body shape.
        assert captured_request["url"] == "https://api.atlascloud.ai/api/v1/model/generateImage"
        assert captured_request["headers"]["Authorization"] == "Bearer ac_test_key"
        body = captured_request["json"]
        assert body["model"] == "black-forest-labs/flux-schnell"
        assert body["prompt"] == "a red fox in snow"
        assert body["width"] == 768
        assert body["height"] == 512
        assert body["seed"] == 42
        assert body["num_images"] == 1
        assert body["enable_sync_mode"] is True
        assert body["enable_base64_output"] is True
        # disable_moderation defaults True -> enable_safety_checker False.
        assert body["enable_safety_checker"] is False

        # Saved file is a genuine PNG (re-encoded from the JPEG input) + sidecar.
        assert result.path.exists()
        assert result.path.suffix == ".png"
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["provider"] == "atlascloud"
        assert sidecar["model"] == "black-forest-labs/flux-schnell"
        assert result.seed == 42

    def test_bare_base64_output_without_data_uri(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An output that is bare base64 (no data: prefix) still decodes."""
        png = _tiny_png_bytes()
        bare = base64.b64encode(png).decode("ascii")

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(bare),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a fox", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        result = AtlasCloudProvider().generate(req, cfg)
        assert result.path.exists()

    def test_uppercase_data_uri_prefix_is_stripped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: URI schemes are case-insensitive (RFC 3986 3.1), so `DATA:` is the
             same prefix as `data:`. The case-sensitive `startswith("data:")` left
             it in place and fed the whole URI to b64decode, turning a valid
             response into a decode error.
        What: An output whose data-URI prefix is uppercase.
        Test: The image decodes and is saved.
        """
        png = _tiny_png_bytes()
        uri = "DATA:image/png;BASE64," + base64.b64encode(png).decode("ascii")

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a fox", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        result = AtlasCloudProvider().generate(req, cfg)
        assert result.path.exists()

    def test_moderation_enabled_sets_safety_checker_true(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Moderation ON (disable_moderation False) -> enable_safety_checker True."""
        png = _tiny_png_bytes()
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path, disable_moderation=False)
        req = GenerateRequest(
            prompt="a fox", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        AtlasCloudProvider().generate(req, cfg)
        assert captured["json"]["enable_safety_checker"] is True

    def test_per_request_moderation_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """req.disable_moderation overrides config.disable_moderation."""
        png = _tiny_png_bytes()
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        # config default disables moderation, but the request re-enables it.
        cfg = _atlascloud_config(tmp_path, disable_moderation=True)
        req = GenerateRequest(
            prompt="a fox",
            model="black-forest-labs/flux-schnell",
            provider="atlascloud",
            disable_moderation=False,
        )
        AtlasCloudProvider().generate(req, cfg)
        assert captured["json"]["enable_safety_checker"] is True

    def test_missing_key_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:  # pragma: no cover
            raise AssertionError("network must not be hit when key is missing")

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path, key=None)
        req = GenerateRequest(
            prompt="a fox", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        with pytest.raises(RuntimeError, match="ATLASCLOUD_API_KEY"):
            AtlasCloudProvider().generate(req, cfg)

    def test_nsfw_flag_raises_moderation_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A truthy has_nsfw_contents in a 200 envelope surfaces as a moderation error."""
        png = _tiny_png_bytes()
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri, has_nsfw=[True]),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        with pytest.raises(RuntimeError, match="filtered content"):
            AtlasCloudProvider().generate(req, cfg)

    def test_safety_rejection_non_200_raises_moderation_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=400,
                content_type="application/json",
                text='{"error":"Request blocked by safety checker (NSFW)"}',
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        with pytest.raises(RuntimeError, match="filtered content"):
            AtlasCloudProvider().generate(req, cfg)

    def test_non_200_raises_with_status(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=401,
                content_type="text/plain",
                text='{"error":"Unauthorized"}',
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        with pytest.raises(RuntimeError, match="401"):
            AtlasCloudProvider().generate(req, cfg)

    def test_missing_outputs_field_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body={
                    "code": 200,
                    "message": "success",
                    "data": {"id": "x", "status": "completed"},
                },
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat", model="black-forest-labs/flux-schnell", provider="atlascloud"
        )
        with pytest.raises(RuntimeError, match="outputs.*image array"):
            AtlasCloudProvider().generate(req, cfg)

    def test_img2img_rejected(self, tmp_path: Path) -> None:
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a cat",
            model="black-forest-labs/flux-schnell",
            provider="atlascloud",
            image_path="/tmp/s.png",
        )
        with pytest.raises(ValueError, match="text-to-image only"):
            AtlasCloudProvider().generate(req, cfg)

    def test_edit_model_inlines_image_data_uri(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An edit model + source image -> the SAME sync+base64 body plus an
        `image` base64 data-URI; the response decodes to a PNG."""
        src = tmp_path / "src.png"
        src.write_bytes(_tiny_png_bytes())
        jpeg = _tiny_jpeg_bytes()
        data_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["json"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="make the fox blue",
            model="black-forest-labs/flux-kontext-dev",
            provider="atlascloud",
            image_path=str(src),
        )
        result = AtlasCloudProvider().generate(req, cfg)
        body = captured["json"]
        assert body["image"].startswith("data:image/png;base64,")
        # Reuses the unchanged sync+base64 body (verified fields still present).
        assert body["enable_sync_mode"] is True
        assert body["enable_base64_output"] is True
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["provider"] == "atlascloud"
        assert sidecar["model"] == "black-forest-labs/flux-kontext-dev"

    def test_edit_model_without_image_raises(self, tmp_path: Path) -> None:
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="make it blue",
            model="black-forest-labs/flux-kontext-dev",
            provider="atlascloud",
        )
        with pytest.raises(ValueError, match="requires a source image"):
            AtlasCloudProvider().generate(req, cfg)

    # --- Multi-image edit (#108) -------------------------------------------- #

    def _capture_edit_body(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, req: GenerateRequest
    ) -> dict[str, Any]:
        """Run an edit generate() against a fake 200 and return the posted body."""
        png = _tiny_png_bytes()
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["body"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        AtlasCloudProvider().generate(req, _atlascloud_config(tmp_path))
        return captured["body"]

    def test_multi_image_edit_uses_images_array(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A multi-image edit model (max > 1) sends the `images` ARRAY (order
        preserved), NOT the scalar `image`."""
        a = tmp_path / "a.png"
        b = tmp_path / "b.png"
        a.write_bytes(_tiny_png_bytes())
        b.write_bytes(_tiny_png_bytes())
        req = GenerateRequest(
            prompt="compose these",
            model="google/nano-banana-2/edit",
            provider="atlascloud",
            image_path=str(a),
            image_paths=[str(a), str(b)],
        )
        body = self._capture_edit_body(tmp_path, monkeypatch, req)
        assert isinstance(body["images"], list)
        assert len(body["images"]) == 2
        assert all(u.startswith("data:image/png;base64,") for u in body["images"])
        assert "image" not in body  # scalar field NOT used for the array path
        # nano-banana-2/edit REJECTS num_inference_steps (live-verified) — its
        # per-model body must omit it (see _build_nano_banana_edit_body).
        assert "num_inference_steps" not in body

    def test_qwen_edit_single_image_uses_images_array(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BUG FIX (#108): qwen/qwen-image-2.0/edit routes even ONE image through
        `images: [dataURI]` (the scalar `image` is silently ignored -> t2i)."""
        src = tmp_path / "src.png"
        src.write_bytes(_tiny_png_bytes())
        req = GenerateRequest(
            prompt="make it blue",
            model="qwen/qwen-image-2.0/edit",
            provider="atlascloud",
            image_path=str(src),
        )
        body = self._capture_edit_body(tmp_path, monkeypatch, req)
        assert isinstance(body["images"], list)
        assert len(body["images"]) == 1
        assert body["images"][0].startswith("data:image/png;base64,")
        assert "image" not in body  # the ignored scalar field is never sent

    def test_kontext_single_image_still_uses_scalar_image(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """flux-kontext-dev (max 1) keeps the confirmed-working scalar `image`
        field; it never emits the `images` array."""
        src = tmp_path / "src.png"
        src.write_bytes(_tiny_png_bytes())
        req = GenerateRequest(
            prompt="make it blue",
            model="black-forest-labs/flux-kontext-dev",
            provider="atlascloud",
            image_path=str(src),
        )
        body = self._capture_edit_body(tmp_path, monkeypatch, req)
        assert body["image"].startswith("data:image/png;base64,")
        assert "images" not in body

    def test_multi_image_over_limit_raises(self, tmp_path: Path) -> None:
        """More sources than the model's hard cap -> a clear ValueError, no call."""
        paths = []
        for i in range(4):
            p = tmp_path / f"s{i}.png"
            p.write_bytes(_tiny_png_bytes())
            paths.append(str(p))
        req = GenerateRequest(
            prompt="compose these",
            model="alibaba/qwen-image/edit-plus",  # hard max 3
            provider="atlascloud",
            image_path=paths[0],
            image_paths=paths,
        )
        with pytest.raises(ValueError, match="at most 3 source image"):
            AtlasCloudProvider().generate(req, _atlascloud_config(tmp_path))

    # --- Per-model NON-uniform request bodies (Ideogram v4 + GPT-Image) ----- #

    def _capture_body(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, req: GenerateRequest
    ) -> dict[str, Any]:
        """Run generate() against a fake 200 and return the exact posted body."""
        png = _tiny_png_bytes()
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        captured: dict[str, Any] = {}

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured["body"] = kwargs["json"]
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        AtlasCloudProvider().generate(req, cfg)
        return captured["body"]

    def test_ideogram_body_uses_image_size_enum_not_width_height(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ideogram v4 body carries the `image_size` aspect enum and NO width/height."""
        req = GenerateRequest(
            prompt="a red apple on a wooden table",
            model="ideogram/v4/quality/text-to-image",
            provider="atlascloud",
            width=1024,
            height=1024,
            seed=42,
        )
        body = self._capture_body(tmp_path, monkeypatch, req)
        assert body["image_size"] == "square_hd"  # 1:1 -> square_hd
        assert "width" not in body
        assert "height" not in body
        assert "image_size_obj" not in body
        assert "num_inference_steps" not in body
        assert body["seed"] == 42
        # Ideogram DOES honour the safety checker; default cfg disables moderation.
        assert body["enable_safety_checker"] is False
        assert body["enable_sync_mode"] is True
        assert body["enable_base64_output"] is True

    def test_ideogram_body_maps_landscape_aspect(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wide request maps to a landscape `image_size` preset."""
        req = GenerateRequest(
            prompt="a wide vista",
            model="ideogram/v4/quality/text-to-image",
            provider="atlascloud",
            width=1920,
            height=1080,  # 16:9
        )
        body = self._capture_body(tmp_path, monkeypatch, req)
        assert body["image_size"] == "landscape_16_9"

    def test_gpt_image_body_is_openai_shaped_and_omits_safety_checker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """GPT-Image body uses `size`/`n`, omits enable_safety_checker/width/height."""
        req = GenerateRequest(
            prompt="a red apple on a wooden table",
            model="openai/gpt-image-1/text-to-image",
            provider="atlascloud",
            width=1024,
            height=1024,
        )
        body = self._capture_body(tmp_path, monkeypatch, req)
        assert body["size"] == "1024x1024"
        assert body["n"] == 1
        # GPT-Image REJECTS these — they must never appear in its body.
        assert "enable_safety_checker" not in body
        assert "width" not in body
        assert "height" not in body
        assert "num_inference_steps" not in body
        assert body["enable_sync_mode"] is True
        assert body["enable_base64_output"] is True

    def test_gpt_image_body_maps_portrait_aspect(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A tall request maps to the OpenAI portrait `size`."""
        req = GenerateRequest(
            prompt="a tall tower",
            model="openai/gpt-image-1/text-to-image",
            provider="atlascloud",
            width=768,
            height=1344,  # portrait
        )
        body = self._capture_body(tmp_path, monkeypatch, req)
        assert body["size"] == "1024x1536"

    def test_gpt_image_moderation_disable_has_no_safety_field(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even with moderation explicitly ON, GPT-Image sends no safety field."""
        req = GenerateRequest(
            prompt="a cat",
            model="openai/gpt-image-1/text-to-image",
            provider="atlascloud",
            disable_moderation=False,  # moderation ON — but GPT-Image has no toggle
        )
        body = self._capture_body(tmp_path, monkeypatch, req)
        assert "enable_safety_checker" not in body

    def test_gpt_image_response_parses_via_resolved_parser(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The GPT-Image adapter's parser decodes its (standard-envelope) PNG output.

        GPT-Image returns the SAME data.outputs[0] data-URI envelope as every
        other AtlasCloud model (live-verified), so its resolved parser is the
        default decoder — exercised here end-to-end to a genuine saved PNG.
        """
        png = _tiny_png_bytes()
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")

        def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                status_code=200,
                content_type="application/json",
                json_body=_atlas_envelope(data_uri),
            )

        monkeypatch.setattr("httpx.post", _fake_post)
        cfg = _atlascloud_config(tmp_path)
        req = GenerateRequest(
            prompt="a red apple",
            model="openai/gpt-image-1/text-to-image",
            provider="atlascloud",
        )
        result = AtlasCloudProvider().generate(req, cfg)
        assert result.path.exists()
        with Image.open(result.path) as saved:
            assert saved.format == "PNG"
        sidecar = json.loads(result.path.with_suffix(".json").read_text())
        assert sidecar["provider"] == "atlascloud"
        assert sidecar["model"] == "openai/gpt-image-1/text-to-image"

    def test_default_body_unchanged_for_uniform_models(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A standard model still gets the uniform width/height body (no regression)."""
        req = GenerateRequest(
            prompt="a fox",
            model="black-forest-labs/flux-dev",
            provider="atlascloud",
            width=768,
            height=512,
            seed=5,
        )
        body = self._capture_body(tmp_path, monkeypatch, req)
        assert body["width"] == 768
        assert body["height"] == 512
        assert body["num_inference_steps"] == 28
        assert "image_size" not in body
        assert "size" not in body
        assert body["enable_safety_checker"] is False
