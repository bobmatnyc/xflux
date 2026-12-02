"""Offline tests for the provider-aware POST /v1/generate + GET /v1/models.

Why: Locks in the provider routing at the generate seam, the multipart img2img
     extension, the Fireworks+image guard, and the unified /v1/models provider
     field — all WITHOUT network or MLX weights. The provider is faked by
     monkeypatching xgen.providers.registry.resolve_provider (the exact symbol
     the seam resolves), mirroring the seam-mock pattern in tests/test_develop_api.py.
What: A _RecordingProvider captures the GenerateRequest it receives and writes a
     tiny real PNG so the job succeeds and /v1/jobs/{id}/result works.
Test: Default (`-m 'not integration'`) — offline only.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from xgen.api.app import create_app
from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.models import ImageResult


def _write_tiny_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = BytesIO()
    Image.new("RGB", (8, 8), (10, 120, 200)).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())


class _RecordingProvider:
    """Fake ImageProvider that records the request and writes a PNG result."""

    def __init__(self, name: str, out_dir: Path, sink: dict[str, Any]) -> None:
        self.name = name
        self.supports_img2img = name == "local"
        self._out_dir = out_dir
        self._sink = sink

    def generate(
        self,
        req: GenerateRequest,
        config: AppConfig,
        generator_cache: Any = None,
        progress_cb: Any = None,
    ) -> ImageResult:
        self._sink["provider"] = self.name
        self._sink["req"] = req
        # Emit any scripted per-step progress the test requested (mirrors what a
        # LOCAL mflux run reports; cloud providers leave this list empty).
        for frac, step, total in self._sink.get("emit_progress", []):
            if progress_cb is not None:
                progress_cb(frac, step, total)
        out = self._out_dir / f"{self.name}-result.png"
        _write_tiny_png(out)
        return ImageResult(
            path=out,
            prompt=req.prompt,
            seed=req.seed or 0,
            model=req.model,
            steps=req.steps or 4,
            guidance=req.guidance or 3.5,
            width=8,
            height=8,
        )


@pytest.fixture
def sink() -> dict[str, Any]:
    return {}


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sink: dict[str, Any]
) -> Iterator[TestClient]:
    def _fake_resolve(name: str) -> _RecordingProvider:
        return _RecordingProvider(name, tmp_path / "out", sink)

    # The seam resolves resolve_provider from xgen.providers.registry.
    monkeypatch.setattr("xgen.providers.registry.resolve_provider", _fake_resolve)
    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "out",
        organize_by_date=False,
        api_serve_lightbox=False,
    )
    app = create_app(cfg)
    with TestClient(app) as c:
        yield c


def _wait(client: TestClient, job_id: str) -> dict[str, Any]:
    for _ in range(200):
        body = client.get(f"/v1/jobs/{job_id}").json()
        if body["status"] in ("succeeded", "failed"):
            return body
        import time

        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


class TestProviderRouting:
    def test_local_default(self, client: TestClient, sink: dict[str, Any]) -> None:
        resp = client.post("/v1/generate", json={"prompt": "a red fox in snow"})
        assert resp.status_code == 200
        body = _wait(client, resp.json()["job_id"])
        assert body["status"] == "succeeded"
        assert sink["provider"] == "local"
        assert sink["req"].provider == "local"

    def test_fireworks_routing(self, client: TestClient, sink: dict[str, Any]) -> None:
        resp = client.post(
            "/v1/generate",
            json={"prompt": "a red fox", "provider": "fireworks", "model": "flux-1-schnell-fp8"},
        )
        assert resp.status_code == 200
        body = _wait(client, resp.json()["job_id"])
        assert body["status"] == "succeeded"
        assert sink["provider"] == "fireworks"

    def test_together_routing(self, client: TestClient, sink: dict[str, Any]) -> None:
        resp = client.post(
            "/v1/generate",
            json={
                "prompt": "a red fox",
                "provider": "together",
                "model": "black-forest-labs/FLUX.1-schnell",
            },
        )
        assert resp.status_code == 200
        body = _wait(client, resp.json()["job_id"])
        assert body["status"] == "succeeded"
        assert sink["provider"] == "together"

    def test_multipart_img2img_sets_image_path(
        self, client: TestClient, sink: dict[str, Any]
    ) -> None:
        png = BytesIO()
        Image.new("RGB", (16, 16), (0, 0, 0)).save(png, format="PNG")
        resp = client.post(
            "/v1/generate",
            data={"spec": '{"prompt": "a red fox", "provider": "local", "image_strength": 0.5}'},
            files={"file": ("src.png", png.getvalue(), "image/png")},
        )
        assert resp.status_code == 200
        _wait(client, resp.json()["job_id"])
        req = sink["req"]
        assert req.image_path is not None and req.image_path.endswith(".png")
        assert req.image_strength == 0.5

    def test_local_reports_step_progress(self, client: TestClient, sink: dict[str, Any]) -> None:
        """A LOCAL generate job exposes real per-step progress via GET /v1/jobs/{id}.

        Why: This is the whole feature — the provider's per-diffusion-step
             callback must flow through the worker -> dispatcher bridge ->
             report_progress -> snapshot -> router so the polling client can
             render a determinate bar. The final snapshot retains the LAST
             reported step (succeeded does not reset progress), which
             deterministically proves the wiring end-to-end.
        Test: emit_progress=[(0.5,2,4),(1.0,4,4)] -> the succeeded job's status
             body carries stage=="generating", progress==1.0, step==4,
             total_steps==4.
        """
        sink["emit_progress"] = [(0.5, 2, 4), (1.0, 4, 4)]
        resp = client.post("/v1/generate", json={"prompt": "a red fox in snow"})
        assert resp.status_code == 200
        body = _wait(client, resp.json()["job_id"])
        assert body["status"] == "succeeded"
        assert body["stage"] == "generating"
        assert body["stage_label"] == "Generating"
        assert body["progress"] == pytest.approx(1.0)
        assert body["step"] == 4
        assert body["total_steps"] == 4

    def test_cloud_job_reports_no_step_progress(
        self, client: TestClient, sink: dict[str, Any]
    ) -> None:
        """A cloud generate job reports no step progress (stays indeterminate).

        Why: Cloud renders are a single opaque HTTP call with no observable
             steps, so the progress fields stay at their defaults — this is what
             keeps the UI on its indeterminate sweep for cloud providers.
        Test: A fireworks job (no emit_progress scripted) succeeds with
             progress==0.0, stage=="", step is None.
        """
        resp = client.post(
            "/v1/generate",
            json={"prompt": "a red fox", "provider": "fireworks", "model": "flux-1-schnell-fp8"},
        )
        assert resp.status_code == 200
        body = _wait(client, resp.json()["job_id"])
        assert body["status"] == "succeeded"
        assert body["progress"] == 0.0
        assert body["stage"] == ""
        assert body["step"] is None
        assert body["total_steps"] is None

    def test_fireworks_with_image_rejected(self, client: TestClient) -> None:
        png = BytesIO()
        Image.new("RGB", (16, 16), (0, 0, 0)).save(png, format="PNG")
        resp = client.post(
            "/v1/generate",
            data={"spec": '{"prompt": "a red fox", "provider": "fireworks"}'},
            files={"file": ("src.png", png.getvalue(), "image/png")},
        )
        assert resp.status_code == 422
        assert "text-to-image only" in resp.json()["detail"]

    def test_cloud_edit_model_with_image_allowed(
        self, client: TestClient, sink: dict[str, Any]
    ) -> None:
        """A CLOUD image-EDIT model + source image is accepted (image_path set).

        The route guard consults the REAL provider CATALOGUE via
        provider_supports_edit_model, so a Kontext edit model is allowed through
        even though the fake provider's supports_img2img is False.
        """
        png = BytesIO()
        Image.new("RGB", (16, 16), (0, 0, 0)).save(png, format="PNG")
        resp = client.post(
            "/v1/generate",
            data={
                "spec": (
                    '{"prompt": "make it blue", "provider": "together", '
                    '"model": "black-forest-labs/FLUX.1-kontext-pro"}'
                )
            },
            files={"file": ("src.png", png.getvalue(), "image/png")},
        )
        assert resp.status_code == 200
        _wait(client, resp.json()["job_id"])
        req = sink["req"]
        assert req.provider == "together"
        assert req.image_path is not None and req.image_path.endswith(".png")

    def test_cloud_t2i_model_with_image_rejected(self, client: TestClient) -> None:
        """A CLOUD t2i model + source image is rejected early with a 422."""
        png = BytesIO()
        Image.new("RGB", (16, 16), (0, 0, 0)).save(png, format="PNG")
        resp = client.post(
            "/v1/generate",
            data={
                "spec": (
                    '{"prompt": "a fox", "provider": "together", '
                    '"model": "black-forest-labs/FLUX.1-schnell"}'
                )
            },
            files={"file": ("src.png", png.getvalue(), "image/png")},
        )
        assert resp.status_code == 422
        assert "text-to-image only" in resp.json()["detail"]

    @staticmethod
    def _png_part(name: str) -> tuple[str, tuple[str, bytes, str]]:
        buf = BytesIO()
        Image.new("RGB", (16, 16), (0, 0, 0)).save(buf, format="PNG")
        return ("file", (name, buf.getvalue(), "image/png"))

    def test_multi_image_edit_sets_image_paths(
        self, client: TestClient, sink: dict[str, Any]
    ) -> None:
        """Multiple uploads to a multi-image edit model set image_paths (all) and
        image_path (the first)."""
        resp = client.post(
            "/v1/generate",
            data={
                "spec": (
                    '{"prompt": "compose these", "provider": "atlascloud", '
                    '"model": "google/nano-banana-2/edit"}'
                )
            },
            files=[self._png_part("a.png"), self._png_part("b.png"), self._png_part("c.png")],
        )
        assert resp.status_code == 200
        _wait(client, resp.json()["job_id"])
        req = sink["req"]
        assert req.provider == "atlascloud"
        assert req.image_paths is not None and len(req.image_paths) == 3
        assert req.image_path == req.image_paths[0]
        assert len(req.all_image_paths) == 3

    def test_multi_image_over_limit_rejected(self, client: TestClient) -> None:
        """More uploads than the model's max_images -> a 422 before queueing."""
        resp = client.post(
            "/v1/generate",
            data={
                "spec": (
                    '{"prompt": "compose", "provider": "atlascloud", '
                    '"model": "alibaba/qwen-image/edit-plus"}'
                )
            },
            files=[self._png_part(f"s{i}.png") for i in range(4)],  # max 3
        )
        assert resp.status_code == 422
        assert "at most 3" in resp.json()["detail"]

    def test_local_multiple_images_rejected(self, client: TestClient) -> None:
        """The local provider accepts a single img2img source -> >1 is a 422."""
        resp = client.post(
            "/v1/generate",
            data={"spec": '{"prompt": "a fox", "provider": "local"}'},
            files=[self._png_part("a.png"), self._png_part("b.png")],
        )
        assert resp.status_code == 422
        assert "single source image" in resp.json()["detail"]

    def test_missing_prompt_422(self, client: TestClient) -> None:
        assert client.post("/v1/generate", json={}).status_code == 422


class TestUnifiedModels:
    def test_models_carry_provider(self, client: TestClient) -> None:
        models = client.get("/v1/models").json()
        by_name = {m["name"]: m for m in models}
        assert by_name["dev"]["provider"] == "local"
        assert by_name["flux-1-schnell-fp8"]["provider"] == "fireworks"
        assert by_name["flux-1-dev"]["provider"] == "fireworks"
        assert by_name["black-forest-labs/FLUX.1-schnell"]["provider"] == "together"
        assert by_name["flux-1-schnell-fp8"]["supports_img2img"] is False
        # Together/AtlasCloud now enable img2img/image-edit (provider-level flag).
        assert by_name["black-forest-labs/FLUX.1-schnell"]["supports_img2img"] is True
        assert by_name["dev"]["supports_img2img"] is True
        # Cloud image-EDIT models are distinguished by kind=="edit".
        assert by_name["black-forest-labs/FLUX.1-kontext-pro"]["kind"] == "edit"
        assert by_name["black-forest-labs/FLUX.1-kontext-pro"]["provider"] == "together"
        assert by_name["black-forest-labs/flux-kontext-dev"]["kind"] == "edit"
        assert by_name["black-forest-labs/flux-kontext-dev"]["provider"] == "atlascloud"
        assert by_name["qwen/qwen-image-2.0/edit"]["kind"] == "edit"
        # Cloud t2i models stay kind=="t2i".
        assert by_name["black-forest-labs/FLUX.1-schnell"]["kind"] == "t2i"
        # Provider-moderated badge data: local models never carry a
        # provider-side content-policy block; the OpenAI-/Google-vendored
        # cloud models do (see docs/generate.md "Provider-moderated badge").
        assert by_name["dev"]["moderated"] is False
        assert by_name["openai/gpt-image-2"]["moderated"] is True
        assert by_name["black-forest-labs/FLUX.1-schnell"]["moderated"] is False
        assert by_name["openai/gpt-image-1/text-to-image"]["moderated"] is True
        assert by_name["black-forest-labs/flux-schnell"]["moderated"] is False

    def test_full_response_matches_pre_refactor_snapshot(self, client: TestClient) -> None:
        """GET /v1/models is byte-identical before and after the #97 catalogue refactor.

        Why: api/app.py::list_models() used to hardcode the Fireworks/Together/
             AtlasCloud model+step tuples inline; #97 (single source of truth
             for the cloud model catalogue) moves that data into each cloud
             provider module's own catalogue. This is the contract the
             Generate UI + agents depend on, so it must never silently change
             field values or ordering.
        What: Builds the expected list from MODEL_REGISTRY (local entries —
             untouched by #97) plus the literal cloud tuples that existed
             inline in app.py::list_models() before the refactor, and asserts
             it equals the live GET /v1/models JSON exactly, including order
             (local, then fireworks, then together, then atlascloud).
        Test: Passes unmodified both before and after the #97 refactor.
        """
        from xgen.model_registry import MODEL_REGISTRY

        expected: list[dict[str, object]] = [
            {
                "name": name,
                "kind": spec.kind,
                "default_steps": spec.default_steps,
                "default_guidance": spec.default_guidance,
                "provider": "local",
                "supports_img2img": True,
                "moderated": False,
                "max_images": 1,
            }
            for name, spec in sorted(MODEL_REGISTRY.items())
        ]
        expected += [
            {
                "name": name,
                "kind": "t2i",
                "default_steps": steps,
                "default_guidance": 3.5,
                "provider": "fireworks",
                "supports_img2img": False,
                "moderated": False,
                "max_images": 1,
            }
            for name, steps in (("flux-1-schnell-fp8", 4), ("flux-1-dev", 28))
        ]
        # Together: t2i models first (kind="t2i"), then the FLUX Kontext edit
        # models (kind="edit"). supports_img2img is the provider-level flag,
        # True for every Together model since image-edit was enabled.
        expected += [
            {
                "name": name,
                "kind": "t2i",
                "default_steps": steps,
                "default_guidance": 3.5,
                "provider": "together",
                "supports_img2img": True,
                "moderated": moderated,
                "max_images": 1,
            }
            for name, steps, moderated in (
                ("black-forest-labs/FLUX.1-schnell", 4, False),
                ("black-forest-labs/FLUX.1-dev", 28, False),
                ("black-forest-labs/FLUX.1.1-pro", 28, False),
                ("black-forest-labs/FLUX.2-max", 28, False),
                ("RunDiffusion/Juggernaut-pro-flux", 28, False),
                ("stabilityai/stable-diffusion-xl-base-1.0", 28, False),
                ("Qwen/Qwen-Image-2.0-Pro", 28, False),
                ("google/imagen-4.0-ultra", 28, True),
                ("google/flash-image-3.1", 4, True),
                ("google/gemini-3-pro-image", 28, True),
                ("openai/gpt-image-2", 28, True),
                ("Wan-AI/Wan2.6-image", 28, False),
                ("ByteDance/Seedream-5.0-lite", 28, False),
                ("ideogram/ideogram-4.0", 28, False),
            )
        ]
        expected += [
            {
                "name": name,
                "kind": "edit",
                "default_steps": steps,
                "default_guidance": 3.5,
                "provider": "together",
                "supports_img2img": True,
                "moderated": False,
                "max_images": 1,
            }
            for name, steps in (
                ("black-forest-labs/FLUX.1-kontext-pro", 28),
                ("black-forest-labs/FLUX.1-kontext-max", 28),
            )
        ]
        expected += [
            {
                "name": name,
                "kind": "t2i",
                "default_steps": steps,
                "default_guidance": 3.5,
                "provider": "atlascloud",
                "supports_img2img": True,
                "moderated": moderated,
                "max_images": 1,
            }
            for name, steps, moderated in (
                ("black-forest-labs/flux-schnell", 4, False),
                ("black-forest-labs/flux-dev", 28, False),
                ("black-forest-labs/flux-2-pro/text-to-image", 20, False),
                ("bytedance/seedream-v5.0-lite", 20, False),
                ("google/imagen4-ultra", 20, True),
                ("google/nano-banana-2/text-to-image", 4, True),
                ("z-image/turbo", 4, False),
                ("alibaba/wan-2.7/text-to-image", 20, False),
                ("alibaba/wan-2.7-pro/text-to-image", 20, False),
                ("ideogram/v4/quality/text-to-image", 20, False),
                ("openai/gpt-image-1/text-to-image", 20, True),
            )
        ]
        expected += [
            {
                "name": name,
                "kind": "edit",
                "default_steps": steps,
                "default_guidance": 3.5,
                "provider": "atlascloud",
                "supports_img2img": True,
                "moderated": moderated,
                "max_images": max_images,
            }
            for name, steps, moderated, max_images in (
                ("black-forest-labs/flux-kontext-dev", 28, False, 1),
                ("qwen/qwen-image-2.0/edit", 4, False, 3),
                ("google/nano-banana-2/edit", 4, True, 6),
                ("bytedance/seedream-v4.5/edit", 20, False, 6),
                ("black-forest-labs/flux-2-pro/edit", 20, False, 6),
                ("alibaba/qwen-image/edit-plus", 4, False, 3),
            )
        ]

        actual = client.get("/v1/models").json()
        assert actual == expected


# --------------------------------------------------------------------------- #
# Media-type casing (RFC 9110): the upload-size guard must not be bypassable
# --------------------------------------------------------------------------- #

_ODD_BOUNDARY = "XgenBoundary42AbC"


def _raw_multipart(fields: dict[str, str], filler: bytes = b"") -> bytes:
    """Build a multipart/form-data body by hand, so the test owns the header casing.

    Why: TestClient's files=/data= kwargs synthesise their own lowercase
         Content-Type, which is exactly the header these tests need to control.
    What: Emits one text part per `fields` entry plus, when `filler` is
          non-empty, a `file` part carrying it verbatim.
    Test: Used by TestMediaTypeCasing below.
    """
    lines: list[bytes] = []
    for name, value in fields.items():
        lines += [
            f"--{_ODD_BOUNDARY}".encode(),
            f'Content-Disposition: form-data; name="{name}"'.encode(),
            b"",
            value.encode(),
        ]
    if filler:
        lines += [
            f"--{_ODD_BOUNDARY}".encode(),
            b'Content-Disposition: form-data; name="file"; filename="photo.png"',
            b"Content-Type: image/png",
            b"",
            filler,
        ]
    lines += [f"--{_ODD_BOUNDARY}--".encode(), b""]
    return b"\r\n".join(lines)


@pytest.fixture
def capped_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A create_app() client with a 1 MiB upload cap (all routes mounted)."""

    def _fake_resolve(name: str) -> _RecordingProvider:
        return _RecordingProvider(name, tmp_path / "out", {})

    monkeypatch.setattr("xgen.providers.registry.resolve_provider", _fake_resolve)
    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "out",
        organize_by_date=False,
        api_serve_lightbox=False,
        api_max_upload_mb=1,
    )
    with TestClient(create_app(cfg)) as c:
        yield c


class TestMediaTypeCasing:
    """HTTP media types are case-insensitive (RFC 9110 8.3.1) — the guards must agree."""

    def test_odd_cased_multipart_does_not_bypass_size_cap(self, capped_client: TestClient) -> None:
        """Why: A case-sensitive `startswith("multipart/form-data")` let a request
             declaring `MULTIPART/FORM-DATA` skip the Content-Length upload cap
             entirely — a trivially-crafted bypass of a configured resource limit.
        What: POSTs a 2 MiB body to /v1/generate under a 1 MiB cap with an
             UPPERCASE media type; the cap must still reject it.
        Test: Assert 413 (not 415, not 422) — the size check runs first, so an
             oversized request is refused for being oversized.
        """
        body = _raw_multipart({"spec": '{"prompt": "x"}'}, filler=b"\x00" * (2 * 1024 * 1024))
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"MULTIPART/FORM-DATA; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 413, resp.text

    def test_odd_cased_multipart_within_cap_is_rejected_naming_the_casing(
        self, capped_client: TestClient
    ) -> None:
        """Why: Starlette will not parse an odd-cased multipart body as a form
             either, so letting it through only produces a confusing downstream
             422 that names the wrong cause (a "missing" field the client sent).
        What: POSTs a small, well-formed multipart body under an UPPERCASE media
             type; expects an explicit 415 whose detail names media-type casing.
        Test: Assert 415 and that the detail mentions the casing, so the error is
             self-diagnosing (consistent with the #113 diagnostics work).
        """
        body = _raw_multipart({"spec": '{"prompt": "a red fox"}'})
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"Multipart/Form-Data; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 415, resp.text
        detail = resp.json()["detail"].lower()
        assert "case" in detail
        assert "multipart/form-data" in detail

    def test_odd_cased_multipart_rejected_on_pure_multipart_route(
        self, capped_client: TestClient
    ) -> None:
        """Why: /v1/develop, /v1/style/apply and /v1/video/extend share the same
             guard; an odd-cased body there also parses as no form data at all.
        What: POSTs an odd-cased multipart body to /v1/develop.
        Test: Assert 415 rather than the misleading "Field required" 422.
        """
        body = _raw_multipart({"spec": "{}"}, filler=b"\x89PNG\r\n")
        resp = capped_client.post(
            "/v1/develop",
            content=body,
            headers={"Content-Type": f"MULTIPART/form-data; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 415, resp.text

    def test_uppercase_boundary_value_is_not_mangled(
        self, capped_client: TestClient, sink: dict[str, Any]
    ) -> None:
        """CONTROL (not a regression guard) — passes against the pre-fix source too.

        Why: Guards the plausible WRONG fix, not the bug. Lowercasing the whole
             Content-Type header would also "fix" the casing bypass, while
             corrupting every mixed-case boundary; this test is what fails if
             someone takes that shortcut. It never failed on the buggy source,
             so it proves nothing about the bypass itself.
        What: Sends a correctly-cased multipart body whose boundary contains
             uppercase letters; the form must still parse and the job submit.
        Test: Assert 200 (the `spec` part was found, i.e. the body parsed).
        """
        body = _raw_multipart({"spec": '{"prompt": "a red fox"}'})
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"multipart/form-data; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 200, resp.text

    def test_lowercase_multipart_still_capped(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against the pre-fix source too.

        Why: The canonical lowercase path was never the broken one — the bug was
             that OTHER spellings escaped the cap. This test guards the wrong-fix
             direction instead: a fix that narrowed the gate too far (or moved the
             cap after the body read) would break the ordinary path here. Labelled
             honestly because it cannot fail on the source that had the bypass.
        What: A 2 MiB body under the canonical lowercase media type.
        Test: Assert 413.
        """
        body = _raw_multipart({"spec": '{"prompt": "x"}'}, filler=b"\x00" * (2 * 1024 * 1024))
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"multipart/form-data; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 413, resp.text

    def test_oversized_json_body_is_capped(self, capped_client: TestClient) -> None:
        """INTENTIONAL BEHAVIOUR CHANGE — replaces `test_json_body_is_unaffected`.

        Why: This test previously asserted the OPPOSITE. `test_json_body_is_unaffected`
             (added by f52949f, "fix(api): enforce upload size cap regardless of
             media-type casing") pinned /v1/generate's JSON shape as deliberately
             NOT size-capped, so only the multipart shape was bounded. That was
             wrong for this app specifically: `await request.json()` with no bound
             buffers the whole body into RSS, and unified memory is exactly the
             scarce resource MemoryGuard exists to defend (`--max-rss`, the
             os._exit(137) watchdog, `--low-ram` eviction) because MLX already
             peaks at 20-38 GB. A body-shape distinction is not a reason to leave
             one of the two shapes unbounded. No legitimate caller sends a large
             JSON body here: the Generate page posts JSON only for text-to-image
             (scalar fields) and switches to multipart whenever a source image is
             attached; the base64 data-URI inlining for cloud img2img is built
             server-side from an on-disk path in `xgen.providers.base._data_uri`
             and is OUTBOUND only; the MCP server calls resolve_provider()
             in-process and never puts a body on this route at all.
        What: POSTs a ~2 MiB, structurally VALID JSON GenerateRequest (the padding
             rides in `system_prompt`, a real optional field) under a 1 MiB cap.
        Test: Assert 413. Against the pre-change source this returns 200 — the job
             is accepted after the entire oversized body has been buffered.
        """
        body = {"prompt": "a red fox", "system_prompt": "A" * (2 * 1024 * 1024)}
        resp = capped_client.post("/v1/generate", json=body)
        assert resp.status_code == 413, resp.text
        assert "XGEN_API_MAX_UPLOAD_MB" in resp.json()["detail"]

    def test_oversized_body_of_any_media_type_is_capped(self, capped_client: TestClient) -> None:
        """INTENTIONAL BEHAVIOUR CHANGE — the cap is no longer content-type gated.

        Why: Removing the `multipart_only` conditionality means the guard stops
             asking what SHAPE the body claims to be and asks only how big the
             caller says it is. A media type nobody routes on (`text/plain`) is
             the clearest statement of that: it is neither multipart nor JSON, it
             was never capped, and its body still reaches the unbounded
             `request.json()` fallback.
        What: POSTs a 2 MiB `text/plain` body under a 1 MiB cap.
        Test: Assert 413. Against the pre-change source this is a 422 issued only
             AFTER all 2 MiB were read.
        """
        resp = capped_client.post(
            "/v1/generate",
            content=b"A" * (2 * 1024 * 1024),
            headers={"Content-Type": "text/plain"},
        )
        assert resp.status_code == 413, resp.text

    def test_small_json_body_still_passes(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against the pre-change source too.

        Why: This is the half of `test_json_body_is_unaffected` that must NOT
             move. Capping the JSON shape is only correct if an ordinary
             text-to-image request — the overwhelmingly common body on this route
             — is untouched. It cannot evidence the change (it passed before), so
             it is labelled a control rather than dressed as a regression guard.
        What: An ordinary, small JSON POST under the same 1 MiB cap.
        Test: Assert 200 — and specifically not 415: only a genuine multipart
             media type may ever be blamed on its casing, never a JSON body.
        """
        resp = capped_client.post("/v1/generate", json={"prompt": "a red fox"})
        assert resp.status_code == 200, resp.text

    def test_json_body_is_never_blamed_on_casing(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against the pre-change source too.

        Why: Guards the wrong way to widen the cap. The 415 casing rejection sits
             in the same guard as the size check; a change that dropped the
             `is_multipart` equality along with the `multipart_only` gate would
             start answering "your media type casing is wrong" to JSON callers,
             which is a fresh false diagnosis of exactly the #113 kind. The two
             booleans fail in opposite directions and only the cap side moved.
        What: An oversized JSON body (413 path) and a small one (200 path).
        Test: Neither is ever 415.
        """
        big = capped_client.post(
            "/v1/generate",
            json={"prompt": "a red fox", "system_prompt": "A" * (2 * 1024 * 1024)},
        )
        small = capped_client.post("/v1/generate", json={"prompt": "a red fox"})
        assert big.status_code != 415, big.text
        assert small.status_code != 415, small.text


class TestChunkedBodyIsBounded:
    """A body with no declared Content-Length must still be bounded during the read.

    Why: The Content-Length cap is only as honest as the header the client sends.
         `Transfer-Encoding: chunked` sends no length at all, so capping on the
         declared value alone leaves the JSON path defeatable by omitting one
         header — the same defeat-by-one-header shape as the media-type-casing
         bypass f52949f fixed. The multipart path has had a second, authoritative
         layer all along (_read_upload_bounded); the JSON path now has its twin
         (_read_body_bounded).
    """

    def test_chunked_oversized_json_body_is_rejected(self, capped_client: TestClient) -> None:
        """INTENTIONAL BEHAVIOUR CHANGE — a chunked oversized body now 413s.

        Why: Verified live against the pre-change server: a 2 MiB chunked JSON
             body under a 1 MiB cap returned 200 and queued the job, having
             buffered every byte. The declared-length guard never fired because
             there was no declared length.
        What: Streams a ~2 MiB JSON body from a generator, which makes httpx use
             `Transfer-Encoding: chunked` and send no Content-Length.
        Test: Assert 413 and that no Content-Length header was sent (otherwise
             this would be testing the declared-length guard by accident).
        """
        payload = json.dumps(
            {"prompt": "a red fox", "system_prompt": "A" * (2 * 1024 * 1024)}
        ).encode()

        def _stream() -> Iterator[bytes]:
            for i in range(0, len(payload), 64 * 1024):
                yield payload[i : i + 64 * 1024]

        resp = capped_client.post(
            "/v1/generate",
            content=_stream(),
            headers={"Content-Type": "application/json"},
        )
        assert "content-length" not in {k.lower() for k in resp.request.headers}
        assert resp.status_code == 413, resp.text

    def test_chunked_small_json_body_still_passes(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against the pre-change source too.

        Why: Guards the wrong fix. Bounding the body read must not break a
             length-less request that is within budget — a streaming client is
             still a legitimate client.
        What: A small JSON body sent the same chunked way.
        Test: Assert 200.
        """
        payload = json.dumps({"prompt": "a red fox"}).encode()

        def _stream() -> Iterator[bytes]:
            yield payload

        resp = capped_client.post(
            "/v1/generate",
            content=_stream(),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200, resp.text


class TestCapGateIsOverInclusive:
    """The upload cap must gate on a PREFIX, not equality — it is a resource guard.

    Why: An earlier tightening of this gate from `startswith(MULTIPART_FORM_DATA)`
         to `== MULTIPART_FORM_DATA` read as a security improvement but was a
         coverage regression. A body sent as `multipart/form-data-evil` is not a
         parseable form, but /v1/generate's JSON fallback still buffers it whole,
         so declining to cap it means reading an unbounded body — the exact
         failure the cap exists to prevent. Equality is right for the ROUTING and
         casing decisions (which must not misclassify a different media type);
         it is wrong for the cap.
    """

    def test_prefix_matching_media_type_is_still_capped(self, capped_client: TestClient) -> None:
        """Why: `multipart/form-data-evil` slipped the cap under the equality gate
             and was answered 422 only AFTER the whole 2 MiB body was buffered.
        What: POSTs a 2 MiB body under `multipart/form-data-evil` to a 1 MiB cap.
        Test: Assert 413 — refused on the declared Content-Length, before the read.
        """
        body = _raw_multipart({"spec": '{"prompt": "x"}'}, filler=b"\x00" * (2 * 1024 * 1024))
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"multipart/form-data-evil; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 413, resp.text

    def test_uppercase_prefix_matching_media_type_is_still_capped(
        self, capped_client: TestClient
    ) -> None:
        """Why: The two defects compose — an odd-cased prefix-match escaped the
             cap both before the casing fix (case-sensitive) and after it
             (equality). Neither half of the gate may be the weak one.
        What: POSTs a 2 MiB body under `MULTIPART/FORM-DATA-EVIL`.
        Test: Assert 413.
        """
        body = _raw_multipart({"spec": '{"prompt": "x"}'}, filler=b"\x00" * (2 * 1024 * 1024))
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"MULTIPART/FORM-DATA-EVIL; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 413, resp.text

    def test_prefix_match_within_cap_is_not_blamed_on_casing(
        self, capped_client: TestClient
    ) -> None:
        """CONTROL (not a regression guard) — passes against the pre-fix source too.

        Why: Guards the wrong fix of widening the 415 casing rejection to the same
             prefix the cap uses. `multipart/form-data-evil` is a DIFFERENT media
             type, not an odd-cased `multipart/form-data`; answering "your casing
             is wrong" would be a new false diagnosis of exactly the kind issue
             #113 was about. Over-inclusive cap, under-inclusive rejection.
        What: POSTs a small body under `multipart/form-data-evil`.
        Test: Assert the ordinary 422 JSON-parse failure, never 415.
        """
        body = _raw_multipart({"spec": '{"prompt": "a red fox"}'})
        resp = capped_client.post(
            "/v1/generate",
            content=body,
            headers={"Content-Type": f"multipart/form-data-evil; boundary={_ODD_BOUNDARY}"},
        )
        assert resp.status_code == 422, resp.text


class TestParsedMediaType:
    """Unit coverage for the shared media-type parser."""

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            ("multipart/form-data", "multipart/form-data"),
            ("MULTIPART/FORM-DATA", "multipart/form-data"),
            ("Multipart/Form-Data; boundary=AbC", "multipart/form-data"),
            ("  multipart/form-data ; boundary=x", "multipart/form-data"),
            ("application/json", "application/json"),
            ("APPLICATION/JSON; charset=UTF-8", "application/json"),
            ("multipart/form-data-evil", "multipart/form-data-evil"),
            ("", ""),
        ],
    )
    def test_parsed_media_type(self, header: str, expected: str) -> None:
        """Why: The parser is the single seam every casing fix depends on.
        What: Lowercases only the type/subtype and drops parameters.
        Test: Table of header -> media type.
        """
        from xgen.media_type import parsed_media_type

        assert parsed_media_type(header) == expected

    def test_parameters_are_never_returned(self) -> None:
        """Why: The boundary parameter is case-sensitive and must not be mangled.
        What: Asserts the parser never emits the parameter section at all, so it
             cannot lowercase a boundary by accident.
        Test: An uppercase boundary is absent from the result.
        """
        from xgen.media_type import parsed_media_type

        assert "abc" not in parsed_media_type("multipart/form-data; boundary=AbC")
