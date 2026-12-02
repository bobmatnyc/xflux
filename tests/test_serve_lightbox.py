"""Tests for the combined REST API + Lightbox server (xflux serve with lightbox).

Why: When api_serve_lightbox=True, create_app() must serve BOTH the REST API
     (/v1/*) and the Lightbox SPA (/, /app.js, /api/*) from a single FastAPI
     process.  This file verifies that both surfaces work together without
     route shadowing.
What: Uses FastAPI TestClient (offline, no models) with an AppConfig that
     points output_dir at a tmp_path seeded with a tiny real PNG.  Covers:
     1. Combined server: /v1/models (REST) + / (Lightbox HTML) + /api/list.
     2. REST generate lifecycle still resolves alongside the mount.
     3. api_serve_lightbox=False: GET / returns 404, /v1/models still 200.
     4. api_lightbox_root override: lightbox lists images from the override dir.
     5. No route shadowing: /v1/health still 200 with the lightbox mounted.
Test: pytest tests/test_serve_lightbox.py — all tests run offline (no models).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from xgen.api.jobs import JobManager, JobStatus
from xgen.api.schemas import GenerateRequest
from xgen.config import AppConfig
from xgen.models import ImageResult

# A minimal valid 1x1 PNG (matches test_rest_api.py usage).
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_tiny_png(path: Path) -> None:
    """Create a minimal real PNG file at path using Pillow.

    Why: Tests need real image bytes so the Lightbox thumbnail route (Pillow)
         and the /api/list image listing both work correctly.
    What: Creates a 4x4 solid-colour RGB PNG and saves it at path.
    Test: assert path.exists() after call; PIL.Image.open(path) succeeds.
    """
    img = Image.new("RGB", (4, 4), color=(100, 150, 200))
    img.save(path, "PNG")


def _make_fake_seam(out_dir: Path) -> Callable[[GenerateRequest, AppConfig], ImageResult]:
    """Return a fake _generate_image_seam that writes a real tiny PNG.

    Why: Tests must exercise the worker without loading mflux or model weights.
    What: Returns a function matching the seam signature that writes _TINY_PNG to
         out_dir/<seed>.png and returns an ImageResult pointing at it.
    Test: Used by monkeypatch.setattr in the lifecycle tests.
    """

    def _fake(req: GenerateRequest, config: AppConfig, **_kwargs: object) -> ImageResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"{req.seed or 0}.png"
        png.write_bytes(_TINY_PNG)
        return ImageResult(
            path=png,
            prompt=req.prompt,
            seed=req.seed or 0,
            model=req.model,
            steps=req.steps or 4,
            guidance=req.guidance or 0.0,
            width=req.width or 512,
            height=req.height or 512,
        )

    return _fake


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def output_with_image(tmp_path: Path) -> Path:
    """Yield a tmp_path with one real PNG pre-seeded for Lightbox listing tests.

    Why: /api/list must return at least one image for the 'images' key test.
    What: Creates tmp_path/sample.png as a valid 4x4 PNG via Pillow.
    Test: assert (output_with_image / "sample.png").exists() after fixture.
    """
    _make_tiny_png(tmp_path / "sample.png")
    return tmp_path


@pytest.fixture()
def combined_client(output_with_image: Path) -> Iterator[TestClient]:
    """Yield a TestClient for a combined REST + Lightbox server.

    Why: Each test gets an isolated app (own JobManager) so state never leaks.
    What: Builds AppConfig with output_dir=output_with_image, api_serve_lightbox=True,
         and yields a TestClient wrapping the resulting FastAPI app.
    Test: Used by all combined-server tests in this module.
    """
    from xgen.api import create_app

    cfg = AppConfig(
        _env_file=None,
        output_dir=output_with_image,
        organize_by_date=False,
        api_serve_lightbox=True,
    )
    app = create_app(cfg)
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# 1. Combined server: REST and Lightbox coexist
# ---------------------------------------------------------------------------


class TestCombinedServer:
    """REST API (/v1/*) and Lightbox (/) work together from one app."""

    def test_rest_models_still_200(self, combined_client: TestClient) -> None:
        """Why: The /v1/* routes must not be shadowed by the lightbox Mount("/").
        What: GET /v1/models; assert 200 and response contains known model names.
        Test: Assert status 200 and 'dev' in model names.
        """
        resp = combined_client.get("/v1/models")
        assert resp.status_code == 200
        names = {m["name"] for m in resp.json()}
        assert "dev" in names
        assert "zimage-turbo" in names

    def test_lightbox_root_returns_html(self, combined_client: TestClient) -> None:
        """Why: The SPA index must be reachable at / when the lightbox is mounted.
        What: GET /; assert 200 and response contains HTML markup.
        Test: Assert status 200 and '<html' in body (case-insensitive).
        """
        resp = combined_client.get("/")
        assert resp.status_code == 200
        assert "<html" in resp.text.lower()

    def test_lightbox_api_list_shows_seeded_image(self, combined_client: TestClient) -> None:
        """Why: /api/list must enumerate images in the output_dir root.
        What: GET /api/list; assert 200, 'images' key present, seeded PNG listed.
        Test: Assert at least one image named 'sample.png' appears in the list.
        """
        resp = combined_client.get("/api/list")
        assert resp.status_code == 200
        data = resp.json()
        assert "images" in data
        names = [img["name"] for img in data["images"]]
        assert "sample.png" in names

    def test_health_not_shadowed_by_lightbox(self, combined_client: TestClient) -> None:
        """Why: /v1/health must remain reachable with the lightbox mounted.
        What: GET /v1/health; assert 200, status=='ok'.
        Test: Assert no route shadowing.
        """
        resp = combined_client.get("/v1/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# 2. REST generate lifecycle alongside the mount
# ---------------------------------------------------------------------------


class TestGenerateLifecycleWithLightbox:
    """POST /v1/generate lifecycle still works when the lightbox is mounted."""

    def test_generate_lifecycle_with_lightbox(
        self,
        output_with_image: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Why: The lightbox mount must not break the job worker or result download.
        What: Monkeypatch the seam; submit a job; wait; assert succeeded; download result.
        Test: Assert POST /v1/generate → 200, wait → SUCCEEDED, GET result → PNG bytes.
        """
        from xgen.api import create_app

        cfg = AppConfig(
            _env_file=None,
            output_dir=output_with_image,
            organize_by_date=False,
            api_serve_lightbox=True,
        )
        app = create_app(cfg)

        monkeypatch.setattr(
            "xgen.api.jobs._generate_image_seam",
            _make_fake_seam(output_with_image / "results"),
        )

        with TestClient(app) as client:
            resp = client.post("/v1/generate", json={"prompt": "fox in snow", "seed": 3})
            assert resp.status_code == 200
            job_id = resp.json()["job_id"]

            manager: JobManager = client.app.state.manager  # type: ignore[attr-defined]
            job = manager.wait_for_job(job_id, timeout=5.0)
            assert job is not None
            assert job.status == JobStatus.SUCCEEDED

            result_resp = client.get(f"/v1/jobs/{job_id}/result")
            assert result_resp.status_code == 200
            assert result_resp.headers["content-type"] == "image/png"


# ---------------------------------------------------------------------------
# 3. api_serve_lightbox=False: lightbox not mounted
# ---------------------------------------------------------------------------


class TestLightboxDisabled:
    """When api_serve_lightbox=False, GET / must return 404 and /v1/* must work."""

    def test_root_returns_404_when_lightbox_disabled(self, tmp_path: Path) -> None:
        """Why: Users can disable the UI via --no-lightbox; GET / must not 200.
        What: Create app with api_serve_lightbox=False; GET /; assert 404.
        Test: Assert status_code == 404.
        """
        from xgen.api import create_app

        cfg = AppConfig(
            _env_file=None,
            output_dir=tmp_path,
            organize_by_date=False,
            api_serve_lightbox=False,
        )
        app = create_app(cfg)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/")
            assert resp.status_code == 404

    def test_rest_still_200_when_lightbox_disabled(self, tmp_path: Path) -> None:
        """Why: Disabling the lightbox must not break the REST API.
        What: Create app with api_serve_lightbox=False; GET /v1/models; assert 200.
        Test: Assert status 200 and non-empty model list.
        """
        from xgen.api import create_app

        cfg = AppConfig(
            _env_file=None,
            output_dir=tmp_path,
            organize_by_date=False,
            api_serve_lightbox=False,
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            resp = client.get("/v1/models")
            assert resp.status_code == 200
            assert len(resp.json()) > 0


# ---------------------------------------------------------------------------
# 4. api_lightbox_root override
# ---------------------------------------------------------------------------


class TestLightboxRootOverride:
    """api_lightbox_root overrides which directory the lightbox browses."""

    def test_lightbox_lists_from_override_root(self, tmp_path: Path) -> None:
        """Why: --lightbox-root must point the UI at a different directory than output_dir.
        What: Create app with api_lightbox_root pointing to a dir containing
             override.png; assert /api/list returns that file, not any file
             from output_dir.
        Test: Assert 'override.png' in listed image names; 'other.png' absent.
        """
        from xgen.api import create_app

        output_dir = tmp_path / "output"
        output_dir.mkdir()
        # Put a file in output_dir that should NOT appear in the listing.
        _make_tiny_png(output_dir / "other.png")

        override_dir = tmp_path / "override"
        override_dir.mkdir()
        _make_tiny_png(override_dir / "override.png")

        cfg = AppConfig(
            _env_file=None,
            output_dir=output_dir,
            organize_by_date=False,
            api_serve_lightbox=True,
            api_lightbox_root=override_dir,
        )
        app = create_app(cfg)
        with TestClient(app) as client:
            resp = client.get("/api/list")
            assert resp.status_code == 200
            names = {img["name"] for img in resp.json()["images"]}
            assert "override.png" in names
            assert "other.png" not in names


# ---------------------------------------------------------------------------
# 5. Env-string parsing for XGEN_API_SERVE_LIGHTBOX
# ---------------------------------------------------------------------------


class TestEnvParsing:
    """AppConfig parses XGEN_API_SERVE_LIGHTBOX from the real environment."""

    def test_env_zero_disables_lightbox(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: CLI sets XGEN_API_SERVE_LIGHTBOX=0 before uvicorn.run; the factory
             string must read it via AppConfig().
        What: monkeypatch XGEN_API_SERVE_LIGHTBOX=0; construct AppConfig from env;
             assert api_serve_lightbox is False.
        Test: Assert cfg.api_serve_lightbox is False.
        """
        monkeypatch.setenv("XGEN_API_SERVE_LIGHTBOX", "0")
        cfg = AppConfig(_env_file=None, output_dir=tmp_path)
        assert cfg.api_serve_lightbox is False

    def test_env_one_enables_lightbox(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: XGEN_API_SERVE_LIGHTBOX=1 (the default CLI value) must parse to True.
        What: monkeypatch XGEN_API_SERVE_LIGHTBOX=1; construct AppConfig; assert True.
        Test: Assert cfg.api_serve_lightbox is True.
        """
        monkeypatch.setenv("XGEN_API_SERVE_LIGHTBOX", "1")
        cfg = AppConfig(_env_file=None, output_dir=tmp_path)
        assert cfg.api_serve_lightbox is True


# ---------------------------------------------------------------------------
# 6. OpenAPI docs not shadowed by the lightbox Mount("/")
# ---------------------------------------------------------------------------


class TestOpenApiNotShadowed:
    """FastAPI's auto-generated OpenAPI schema and docs must survive the Mount("/")."""

    def test_openapi_json_returns_200_with_lightbox_mounted(
        self, combined_client: TestClient
    ) -> None:
        """Why: Mount("/") catches everything not matched by earlier routes;
             FastAPI's /openapi.json is registered internally and must win.
        What: GET /openapi.json with the lightbox mounted; assert 200 and
             content-type is application/json.
        Test: Assert status 200 and content-type contains 'application/json'.
        """
        resp = combined_client.get("/openapi.json")
        assert resp.status_code == 200
        assert "application/json" in resp.headers["content-type"]

    def test_docs_returns_200_with_lightbox_mounted(self, combined_client: TestClient) -> None:
        """Why: /docs (Swagger UI) is also an internal FastAPI route that must not
             be shadowed by the lightbox mount.
        What: GET /docs; assert 200 and HTML response.
        Test: Assert status 200 and '<html' in body.
        """
        resp = combined_client.get("/docs")
        assert resp.status_code == 200
        assert "<html" in resp.text.lower()
