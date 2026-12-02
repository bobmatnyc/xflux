"""Tests for the xgen Lightbox web service.

Why: The lightbox is a security-sensitive read-only file server; path traversal
     protection and the lazy-import contract are the highest-priority behaviours.
What: Uses FastAPI TestClient with a tmp_path fixture tree (real tiny PNGs via
     Pillow, matching JSON sidecars, a README.md). Tests cover /api/list,
     /api/image, /api/thumb (including cache hit), path traversal rejection,
     and the subprocess lazy-import contract for import xgen.
Test: pytest tests/test_lightbox.py — all tests run offline (no models).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# ---------------------------------------------------------------------------
# Fixture: tiny temp directory tree
# ---------------------------------------------------------------------------


def _make_tiny_png(path: Path, width: int = 4, height: int = 4) -> None:
    """Create a minimal real PNG file at path using Pillow.

    Why: Tests need real image bytes so Pillow can open them for thumbnail generation.
    What: Creates a solid-colour RGB image at the given dimensions and saves as PNG.
    Test: assert path.exists() after call; PIL.Image.open(path) succeeds.
    """
    img = Image.new("RGB", (width, height), color=(100, 150, 200))
    img.save(path, "PNG")


def _make_sidecar(path: Path, **kwargs: object) -> None:
    """Write a JSON sidecar alongside an image file.

    Why: Tests need to verify that /api/list inlines sidecar data correctly.
    What: Writes a JSON file at path.with_suffix('.json') with the given kwargs.
    Test: assert path.with_suffix('.json').exists() after call.
    """
    sidecar_path = path.with_suffix(".json")
    data: dict[str, object] = {
        "prompt": "a red fox in snow",
        "seed": 42,
        "model": "zimage-turbo",
        "steps": 4,
        "guidance": 0.0,
        "width": 512,
        "height": 512,
        "quantize": 8,
        "loras": [],
        "anatomy_guard": None,
        "img2img": None,
    }
    data.update(kwargs)
    sidecar_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """Create a minimal browse-root fixture tree.

    Why: Gives tests a realistic directory hierarchy without requiring real
         generation output or a network.
    What: Creates:
         <root>/
           README.md               — with a <script> injection attempt
           alpha.png + alpha.json  — image with sidecar
           beta.png                — image without sidecar
           subdir/
             deep.png + deep.json  — image in subdirectory
    Test: assert (root / "subdir").is_dir() after fixture yields.
    """
    # Root-level images
    _make_tiny_png(tmp_path / "alpha.png")
    _make_sidecar(tmp_path / "alpha.png", prompt="alpha fox", seed=1)

    _make_tiny_png(tmp_path / "beta.png")
    # No sidecar for beta — tests null sidecar handling.

    # README with a <script> tag to test sanitisation.
    (tmp_path / "README.md").write_text(
        "# Browse Root\n\nGenerated images.\n\n<script>alert('xss')</script>",
        encoding="utf-8",
    )

    # Subdirectory with one image.
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    _make_tiny_png(subdir / "deep.png")
    _make_sidecar(subdir / "deep.png", prompt="deep image", seed=99)

    return tmp_path


@pytest.fixture()
def client(root: Path) -> TestClient:
    """Return a TestClient bound to the lightbox app rooted at the fixture tree.

    Why: Avoids starting a real uvicorn process; TestClient runs synchronously.
    What: Imports create_lightbox_app lazily (requires api extra); wraps in
         TestClient for direct HTTP calls in tests.
    Test: assert client.get('/').status_code == 200 after fixture yields.
    """
    from xgen.lightbox.app import create_lightbox_app

    return TestClient(create_lightbox_app(root=root))


# ---------------------------------------------------------------------------
# SPA static routes
# ---------------------------------------------------------------------------


class TestStaticAssets:
    """SPA assets are served with correct content-types."""

    def test_index_html(self, client: TestClient) -> None:
        """Why: Root URL must serve the Home tool-launcher landing page.
        What: GET / → 200, text/html, body contains <html> and links to every
             primary tool plus the Gallery — i.e. it is the launcher, not the
             gallery SPA.
        Test: status 200, content-type header, tool-tile links present.
        """
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "<html" in resp.text.lower()
        body = resp.text
        for href in (
            "/generate",
            "/improve",
            "/style",
            "/infographic",
            "/video",
            "/gallery",
            "/settings",
            "/help",
            "/credits",
        ):
            assert f'href="{href}"' in body, href
        # The launcher is NOT the gallery SPA: it does not bootstrap app.js.
        assert "/app.js" not in body

    def test_gallery_serves_recents_spa(self, client: TestClient) -> None:
        """Why: The recents/folder gallery moved off "/" to "/gallery".
        What: GET /gallery → 200, text/html, body bootstraps the gallery SPA
             (app.js) and carries the Recents landing section.
        Test: status 200, content-type, app.js + recents markers present.
        """
        resp = client.get("/gallery")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        body = resp.text
        assert "/app.js" in body
        assert 'id="recents"' in body

    def test_app_js(self, client: TestClient) -> None:
        """Why: SPA JS must load for the app to function.
        What: GET /app.js → 200, application/javascript.
        Test: status 200, content-type check.
        """
        resp = client.get("/app.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]

    def test_style_css(self, client: TestClient) -> None:
        """Why: SPA CSS must load for the dark-theme UI.
        What: GET /style.css → 200, text/css.
        Test: status 200, content-type check.
        """
        resp = client.get("/style.css")
        assert resp.status_code == 200
        assert "css" in resp.headers["content-type"]

    def test_pico_css(self, client: TestClient) -> None:
        """Why: The UI loads the vendored Pico CSS v2 base layer (before
             style.css) on every page — it must be served locally (no CDN) so
             the app stays offline/CSP-safe.
        What: GET /vendor/pico.min.css → 200, text/css, non-empty Pico bundle.
        Test: status 200, css content-type, body carries the Pico banner.
        """
        resp = client.get("/vendor/pico.min.css")
        assert resp.status_code == 200
        assert "css" in resp.headers["content-type"]
        assert "Pico CSS" in resp.text

    def test_native_save_js(self, client: TestClient) -> None:
        """Why: The gallery's Save/Save to Photos actions call into this
             shared bridge (see app.js) — it must be reachable at its own
             URL, mirroring drop-guard.js's dedicated route.
        What: GET /native-save.js → 200, application/javascript, and the
              body defines the two bridge functions app.js/improve.js call.
        Test: status 200, content-type check, function names present.
        """
        resp = client.get("/native-save.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert "function saveImageNative" in resp.text
        assert "function saveToPhotosNative" in resp.text

    def test_index_html_loads_native_save_js(self, client: TestClient) -> None:
        """Why: app.js calls saveImageNative()/saveToPhotosNative(), which are
             only defined once native-save.js has loaded — the gallery must
             include it (before app.js) for Save to work.
        What: GET /gallery → body includes '/native-save.js' before '/app.js'.
        Test: Both script srcs present in document order.
        """
        resp = client.get("/gallery")
        assert resp.status_code == 200
        native_save_idx = resp.text.index("/native-save.js")
        app_js_idx = resp.text.index("/app.js")
        assert native_save_idx < app_js_idx


class TestStaticAssetTable:
    """Locks the _STATIC_ASSETS parametrized-route table (issue #98 refactor).

    Why: create_lightbox_app() registers ~20 static-asset routes from a single
         data table (_STATIC_ASSETS) instead of ~20 near-identical closures.
         This test enumerates that table directly so a future edit to it (an
         added/removed route, a changed Cache-Control) is caught here instead
         of only via the individual per-page tests scattered across this file
         and tests/test_serve_settings.py.
    What: For every entry, asserts 200, the expected Content-Type family, and
         the expected Cache-Control header (present with the exact value, or
         absent entirely when cache_control is None -- matching "/", "/app.js",
         "/style.css" today).
    Test: iterates xgen.lightbox.app._STATIC_ASSETS against a live client.
    """

    def test_every_static_asset_serves_with_expected_headers(self, client: TestClient) -> None:
        """Why: One assertion sweep over the whole table beats one test per row.
        What: GET each asset.route; check status, Content-Type, Cache-Control.
        Test: see class docstring.
        """
        from xgen.lightbox.app import _STATIC_ASSETS

        assert len(_STATIC_ASSETS) >= 15  # sanity: table wasn't accidentally emptied

        for asset in _STATIC_ASSETS:
            resp = client.get(asset.route)
            assert resp.status_code == 200, asset.route

            content_type = resp.headers["content-type"]
            if asset.html:
                assert "text/html" in content_type, asset.route
            else:
                assert asset.media_type.split("/")[-1] in content_type, asset.route

            if asset.cache_control is None:
                assert "cache-control" not in resp.headers, asset.route
            else:
                assert resp.headers["cache-control"] == asset.cache_control, asset.route

    def test_static_asset_routes_are_unique(self) -> None:
        """Why: Two entries sharing a route would silently shadow one another.
        What: Every asset.route in _STATIC_ASSETS is distinct.
        Test: len(set(routes)) == len(routes).
        """
        from xgen.lightbox.app import _STATIC_ASSETS

        routes = [asset.route for asset in _STATIC_ASSETS]
        assert len(set(routes)) == len(routes)


# ---------------------------------------------------------------------------
# /api/list
# ---------------------------------------------------------------------------


class TestApiList:
    """Directory listing returns correct structure."""

    def test_root_listing(self, client: TestClient) -> None:
        """Why: Root listing must include both images and the subdirectory.
        What: GET /api/list → 200, dirs contains 'subdir', images contains
             'alpha.png' and 'beta.png', breadcrumbs has one entry (root).
        Test: keys present, counts match, names correct.
        """
        resp = client.get("/api/list")
        assert resp.status_code == 200
        data = resp.json()

        assert data["path"] == ""
        assert len(data["breadcrumbs"]) == 1
        assert data["breadcrumbs"][0]["name"] == "root"

        dir_names = [d["name"] for d in data["dirs"]]
        assert "subdir" in dir_names

        img_names = [i["name"] for i in data["images"]]
        assert "alpha.png" in img_names
        assert "beta.png" in img_names

    def test_root_listing_inlines_sidecar(self, client: TestClient) -> None:
        """Why: Inline sidecar avoids a second round-trip per image from the SPA.
        What: alpha.png has a sidecar; its sidecar field in /api/list must be
             the parsed JSON dict with prompt/seed/model fields.
        Test: sidecar is dict with expected prompt value.
        """
        resp = client.get("/api/list")
        data = resp.json()
        images_by_name = {i["name"]: i for i in data["images"]}

        alpha = images_by_name["alpha.png"]
        assert alpha["sidecar"] is not None
        assert isinstance(alpha["sidecar"], dict)
        assert alpha["sidecar"]["prompt"] == "alpha fox"
        assert alpha["sidecar"]["seed"] == 1

    def test_image_without_sidecar_has_null(self, client: TestClient) -> None:
        """Why: Missing sidecar must not crash the listing; null is correct.
        What: beta.png has no .json file; its sidecar field must be null.
        Test: sidecar is None.
        """
        resp = client.get("/api/list")
        data = resp.json()
        images_by_name = {i["name"]: i for i in data["images"]}
        assert images_by_name["beta.png"]["sidecar"] is None

    def test_nested_path_listing(self, client: TestClient) -> None:
        """Why: Deep tree navigation must work (e.g. agents/photographer/2026-06-30).
        What: GET /api/list?path=subdir → 200, images has 'deep.png',
             breadcrumbs has two entries (root, subdir).
        Test: breadcrumbs length, image name, sidecar prompt.
        """
        resp = client.get("/api/list?path=subdir")
        assert resp.status_code == 200
        data = resp.json()

        assert data["path"] == "subdir"
        assert len(data["breadcrumbs"]) == 2
        assert data["breadcrumbs"][1]["name"] == "subdir"

        img_names = [i["name"] for i in data["images"]]
        assert "deep.png" in img_names

        images_by_name = {i["name"]: i for i in data["images"]}
        assert images_by_name["deep.png"]["sidecar"]["prompt"] == "deep image"

    def test_image_urls_in_listing(self, client: TestClient) -> None:
        """Why: The SPA uses image_url and thumb_url directly from the listing response.
        What: Each image entry must have image_url starting with /api/image and
             thumb_url starting with /api/thumb.
        Test: URL prefix check for both fields.
        """
        resp = client.get("/api/list")
        data = resp.json()
        for img in data["images"]:
            assert img["image_url"].startswith("/api/image")
            assert img["thumb_url"].startswith("/api/thumb")

    def test_readme_rendered(self, client: TestClient) -> None:
        """Why: README.md in a directory should appear as rendered HTML.
        What: /api/list returns readme_html containing an <h1> from the README.
        Test: readme_html is not None and contains 'Browse Root'.
        """
        resp = client.get("/api/list")
        data = resp.json()
        assert data["readme_html"] is not None
        assert "Browse Root" in data["readme_html"]

    def test_readme_sanitized_no_script(self, client: TestClient) -> None:
        """Why: A README with a <script> must NOT inject executable JS into the browser.
        What: The README.md fixture contains <script>alert('xss')</script>;
             readme_html must not contain any <script tag.
        Test: '<script' not in readme_html (case-insensitive).
        """
        resp = client.get("/api/list")
        data = resp.json()
        html = data["readme_html"] or ""
        assert "<script" not in html.lower()

    def test_nonexistent_path_returns_404(self, client: TestClient) -> None:
        """Why: Browsing a path that does not exist should return 404, not 500.
        What: GET /api/list?path=does_not_exist → 404.
        Test: status 404.
        """
        resp = client.get("/api/list?path=does_not_exist")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /api/image
# ---------------------------------------------------------------------------


class TestApiImage:
    """Original image is served with correct content-type."""

    def test_serve_png(self, client: TestClient) -> None:
        """Why: Lightbox overlay loads the full-resolution original.
        What: GET /api/image?path=alpha.png → 200, Content-Type: image/png.
        Test: status 200, content-type image/png, non-empty body.
        """
        resp = client.get("/api/image?path=alpha.png")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert len(resp.content) > 0

    def test_serve_nested_image(self, client: TestClient) -> None:
        """Why: Images in subdirectories must also be served.
        What: GET /api/image?path=subdir/deep.png → 200, image/png.
        Test: status 200.
        """
        resp = client.get("/api/image?path=subdir/deep.png")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"


# ---------------------------------------------------------------------------
# /api/thumb
# ---------------------------------------------------------------------------


class TestApiThumb:
    """Thumbnails are generated, cached, and returned as JPEG."""

    def test_returns_jpeg(self, client: TestClient) -> None:
        """Why: Thumbnails must be JPEG for consistent Content-Type and compression.
        What: GET /api/thumb?path=alpha.png → 200, image/jpeg, non-empty body.
        Test: status 200, content-type image/jpeg, body is valid JPEG.
        """
        resp = client.get("/api/thumb?path=alpha.png")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        assert len(resp.content) > 0
        # JPEG magic bytes
        assert resp.content[:2] == b"\xff\xd8"

    def test_smaller_than_original(self, client: TestClient, root: Path) -> None:
        """Why: Thumbnails should be ≤ the requested bounding box.
        What: GET /api/thumb?path=alpha.png&size=64 → returned image dimensions ≤ 64.
        Test: Open returned JPEG with Pillow; assert both dimensions ≤ 64.
        """
        import io

        resp = client.get("/api/thumb?path=alpha.png&size=64")
        assert resp.status_code == 200
        img = Image.open(io.BytesIO(resp.content))
        assert img.width <= 64
        assert img.height <= 64

    def test_cache_hit_no_error(self, client: TestClient) -> None:
        """Why: Repeated requests must hit the cache and return the same content.
        What: Two GET /api/thumb requests for the same path and size must both
             succeed (200) and return identical byte sequences.
        Test: first_bytes == second_bytes.
        """
        first = client.get("/api/thumb?path=alpha.png&size=128")
        assert first.status_code == 200
        second = client.get("/api/thumb?path=alpha.png&size=128")
        assert second.status_code == 200
        assert first.content == second.content

    def test_size_clamped(self, client: TestClient) -> None:
        """Why: Clients must not request arbitrarily large thumbnails (DoS vector).
        What: GET /api/thumb?path=alpha.png&size=9999 → 422 (validation error).
        Test: status 422.
        """
        resp = client.get("/api/thumb?path=alpha.png&size=9999")
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Path traversal — critical security tests
# ---------------------------------------------------------------------------


class TestPathTraversal:
    """All traversal and escape attempts must be rejected with 403 or 404."""

    @pytest.mark.parametrize(
        "bad_path",
        [
            "../../etc/passwd",
            "../README.md",
            "subdir/../../etc/passwd",
            "subdir/../../../etc/passwd",
        ],
    )
    def test_dotdot_traversal_image(self, client: TestClient, bad_path: str) -> None:
        """Why: '..' in any component must never allow reading outside root.
        What: GET /api/image?path=<bad_path> → 403.
        Test: status_code in {403, 404} (403 preferred; 404 acceptable for
             paths that are rejected before existence check).
        """
        resp = client.get(f"/api/image?path={bad_path}")
        assert resp.status_code in {403, 404}

    @pytest.mark.parametrize(
        "bad_path",
        [
            "../../etc/passwd",
            "../README.md",
        ],
    )
    def test_dotdot_traversal_thumb(self, client: TestClient, bad_path: str) -> None:
        """Why: Traversal via the thumbnail route must also be rejected.
        What: GET /api/thumb?path=<bad_path> → 403.
        Test: status_code in {403, 404}.
        """
        resp = client.get(f"/api/thumb?path={bad_path}")
        assert resp.status_code in {403, 404}

    @pytest.mark.parametrize(
        "bad_path",
        [
            "../../etc/passwd",
            "../README.md",
        ],
    )
    def test_dotdot_traversal_list(self, client: TestClient, bad_path: str) -> None:
        """Why: Traversal via the list route must also be rejected.
        What: GET /api/list?path=<bad_path> → 403.
        Test: status_code in {403, 404}.
        """
        resp = client.get(f"/api/list?path={bad_path}")
        assert resp.status_code in {403, 404}

    def test_absolute_path_rejected(self, client: TestClient) -> None:
        """Why: An absolute path like /etc/passwd bypasses relative confinement.
        What: GET /api/image?path=/etc/passwd → 403.
        Test: status_code == 403.
        """
        resp = client.get("/api/image?path=/etc/passwd")
        assert resp.status_code == 403

    def test_absolute_path_thumb_rejected(self, client: TestClient) -> None:
        """Why: Absolute path via thumb route must also be rejected.
        What: GET /api/thumb?path=/etc/passwd → 403.
        Test: status_code == 403.
        """
        resp = client.get("/api/thumb?path=/etc/passwd")
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Lazy-import contract: import xgen must NOT pull in fastapi
# ---------------------------------------------------------------------------


def test_import_xgen_does_not_import_fastapi() -> None:
    """Verify that `import xgen` does not eagerly import fastapi.

    Why: xgen's public API (image generation, config, models) must be importable
         without the api extra installed. The lightbox package mirrors this contract.
    What: Runs a fresh Python subprocess that imports xgen and then asserts
         'fastapi' is not in sys.modules.
    Test: subprocess exit code == 0 (assertion in child process did not fail).
    """
    script = (
        "import xgen; "
        "import sys; "
        "assert 'fastapi' not in sys.modules, "
        "'fastapi was imported by: ' + str([k for k in sys.modules if \"fastapi\" in k])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"import xgen pulled in fastapi.\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )


def test_import_xgen_lightbox_module_does_not_import_fastapi() -> None:
    """Verify that the lightbox module path (xgen.lightbox) is not at xgen top-level.

    Why: xgen/__init__.py must not import xgen.lightbox or xgen.api eagerly.
    What: Child process imports xgen; asserts 'xgen.lightbox' not in sys.modules.
    Test: subprocess exit code == 0.
    """
    script = (
        "import xgen; "
        "import sys; "
        "assert 'xgen.lightbox' not in sys.modules, "
        "'xgen.lightbox was eagerly imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"xgen.lightbox was eagerly imported.\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )


# ---------------------------------------------------------------------------
# XSS sanitisation — parametrised bypass tests (Finding 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "xss_payload",
    [
        "<img src=x onerror=alert(1)>",
        "<svg onload=alert(1)></svg>",
        '<a href="javascript:alert(1)">click</a>',
        "<details open ontoggle=alert(1)>",
        "<script>alert(1)",  # unclosed script tag
    ],
)
def test_readme_xss_payloads_sanitized(tmp_path: Path, xss_payload: str) -> None:
    """Verify nh3 neutralises XSS payloads that a <script>-only regex misses.

    Why: Browsers execute event-handler attributes and javascript: URLs injected
         via innerHTML even when <script> tags are absent. nh3 must strip them.
    What: Write a README.md containing each payload; assert the rendered
         readme_html has no onerror/onload/ontoggle attrs, no javascript: URLs,
         and no <script tags.
    Test: readme_html from /api/list must not contain the dangerous patterns.
    """
    from xgen.lightbox.app import create_lightbox_app

    (tmp_path / "README.md").write_text(f"# Test\n\n{xss_payload}", encoding="utf-8")
    xss_client = TestClient(create_lightbox_app(root=tmp_path))

    resp = xss_client.get("/api/list")
    assert resp.status_code == 200
    html = resp.json().get("readme_html") or ""

    assert "onerror" not in html.lower(), f"onerror survived in: {html!r}"
    assert "onload" not in html.lower(), f"onload survived in: {html!r}"
    assert "ontoggle" not in html.lower(), f"ontoggle survived in: {html!r}"
    assert "javascript:" not in html.lower(), f"javascript: survived in: {html!r}"
    assert "<script" not in html.lower(), f"<script survived in: {html!r}"


# ---------------------------------------------------------------------------
# /api/image extension guard (Finding 2 test coverage)
# ---------------------------------------------------------------------------


def test_api_image_non_image_returns_415(client: TestClient) -> None:
    """Verify /api/image rejects non-image files with 415.

    Why: Without an extension check, any file under the browse root (JSON
         sidecars, README.md) was served to network peers.
    What: GET /api/image?path=README.md and ?path=alpha.json → 415.
    Test: status 415 for both a Markdown and a JSON file.
    """
    resp_md = client.get("/api/image?path=README.md")
    assert resp_md.status_code == 415

    resp_json = client.get("/api/image?path=alpha.json")
    assert resp_json.status_code == 415


# ---------------------------------------------------------------------------
# /api/thumb error handling (Finding 3 test coverage)
# ---------------------------------------------------------------------------


def test_thumb_corrupt_image_returns_415(tmp_path: Path) -> None:
    """Verify that a corrupt image file yields 415, not 500, from /api/thumb.

    Why: OSError from PIL should surface as a client-facing 415, not a server 500.
    What: Write invalid bytes to a .png file; assert /api/thumb returns 415.
    Test: status 415.
    """
    from xgen.lightbox.app import create_lightbox_app

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"this is not a real PNG file")

    corrupt_client = TestClient(create_lightbox_app(root=tmp_path))
    resp = corrupt_client.get("/api/thumb?path=corrupt.png")
    assert resp.status_code == 415


def test_thumb_decompression_bomb_returns_415(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a PIL DecompressionBombError yields 415, not 500.

    Why: An oversized image (>178 MP) raises DecompressionBombError and must
         not propagate as a 500 to the caller.
    What: Monkeypatch PIL.Image.open to raise DecompressionBombError; assert
         /api/thumb returns 415.
    Test: status 415.
    """
    from PIL import Image as PILImage

    import xgen.lightbox.app as lightbox_app

    def _boom(*args: object, **kwargs: object) -> None:
        raise PILImage.DecompressionBombError("synthetic bomb for testing")

    # Patch the Image class that app.py imported so _make_thumbnail calls _boom.
    monkeypatch.setattr(PILImage, "open", _boom)

    bomb_client = TestClient(lightbox_app.create_lightbox_app(root=root))
    resp = bomb_client.get("/api/thumb?path=alpha.png")
    assert resp.status_code == 415


# ---------------------------------------------------------------------------
# DELETE /api/image + POST /api/clear (Trash-based delete/clear)
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_trash(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace send2trash.send2trash with a real-unlink fake; record calls.

    Why: Tests must not invoke the real OS Trash (unavailable/unreliable in a
         headless CI sandbox); a fake that actually unlinks the tmp-dir file
         lets tests assert removal behaviour without touching Finder's Trash.
    What: Patches the send2trash *module's* `send2trash` attribute directly
         (rather than reaching through xgen.lightbox.app, which does not
         explicitly re-export it — mypy --strict flags that as attr-defined).
         `import send2trash` here resolves to the same cached module object
         that xgen.lightbox.app imported, so app.py's `send2trash.send2trash(...)`
         calls pick up the patched attribute at call time. Returns the list of
         paths passed to it, in order.
    Test: after a DELETE call, fake_trash contains the deleted file's str path.
    """
    import send2trash as send2trash_module

    calls: list[str] = []

    def _fake_send2trash(path: str) -> None:
        calls.append(str(path))
        Path(path).unlink(missing_ok=True)

    monkeypatch.setattr(send2trash_module, "send2trash", _fake_send2trash)
    return calls


class TestApiDeleteImage:
    """DELETE /api/image moves an image + sidecar + cached thumb to Trash."""

    def test_delete_valid_image(
        self, client: TestClient, root: Path, fake_trash: list[str]
    ) -> None:
        """Why: The core happy path — delete must remove image + sidecar.
        What: DELETE /api/image?path=alpha.png (has a sidecar) → 200,
             {"deleted": "alpha.png", "sidecar_deleted": true}; both files gone.
        Test: status 200, response fields, filesystem state.
        """
        assert (root / "alpha.png").is_file()
        assert (root / "alpha.json").is_file()

        resp = client.delete("/api/image?path=alpha.png")
        assert resp.status_code == 200
        data = resp.json()
        assert data["deleted"] == "alpha.png"
        assert data["sidecar_deleted"] is True

        assert not (root / "alpha.png").exists()
        assert not (root / "alpha.json").exists()
        assert len(fake_trash) == 2

    def test_delete_image_without_sidecar(
        self, client: TestClient, root: Path, fake_trash: list[str]
    ) -> None:
        """Why: Deleting an image with no .json sidecar must not error.
        What: DELETE /api/image?path=beta.png → 200, sidecar_deleted is False.
        Test: status 200, sidecar_deleted False, only one trash call.
        """
        resp = client.delete("/api/image?path=beta.png")
        assert resp.status_code == 200
        assert resp.json()["sidecar_deleted"] is False
        assert not (root / "beta.png").exists()
        assert len(fake_trash) == 1

    def test_delete_purges_thumb_cache(
        self, client: TestClient, root: Path, fake_trash: list[str]
    ) -> None:
        """Why: A stale cached thumbnail must not survive the source's deletion.
        What: GET /api/thumb?path=alpha.png (populates cache at default size),
             then DELETE /api/image?path=alpha.png → the cache file is gone.
        Test: cache file exists after thumb request, absent after delete.
        """
        import xgen.lightbox.app as lightbox_app

        img_path = root / "alpha.png"
        cache_path = lightbox_app._thumb_cache_key(img_path, lightbox_app._THUMB_SIZE_DEFAULT)

        thumb_resp = client.get("/api/thumb?path=alpha.png")
        assert thumb_resp.status_code == 200
        assert cache_path.exists()

        del_resp = client.delete("/api/image?path=alpha.png")
        assert del_resp.status_code == 200
        assert not cache_path.exists()

    def test_delete_nonexistent_returns_404(self, client: TestClient) -> None:
        """Why: Deleting a path that does not exist must 404, not crash.
        What: DELETE /api/image?path=does_not_exist.png → 404.
        Test: status 404.
        """
        resp = client.delete("/api/image?path=does_not_exist.png")
        assert resp.status_code == 404

    def test_delete_non_image_returns_415(self, client: TestClient) -> None:
        """Why: The extension guard must apply to delete too, mirroring GET.
        What: DELETE /api/image?path=README.md → 415.
        Test: status 415.
        """
        resp = client.delete("/api/image?path=README.md")
        assert resp.status_code == 415

    @pytest.mark.parametrize(
        "bad_path",
        ["../../etc/passwd", "../README.md", "subdir/../../etc/passwd"],
    )
    def test_delete_traversal_rejected(self, client: TestClient, bad_path: str) -> None:
        """Why: DELETE must reuse _safe_resolve exactly like every GET route.
        What: DELETE /api/image?path=<bad_path> → 403 or 404.
        Test: status_code in {403, 404}.
        """
        resp = client.delete(f"/api/image?path={bad_path}")
        assert resp.status_code in {403, 404}

    def test_delete_absolute_path_rejected(self, client: TestClient) -> None:
        """Why: Absolute paths must be rejected on the delete route too.
        What: DELETE /api/image?path=/etc/passwd → 403.
        Test: status 403.
        """
        resp = client.delete("/api/image?path=/etc/passwd")
        assert resp.status_code == 403


class TestApiClear:
    """POST /api/clear moves every image in one directory (non-recursive) to Trash."""

    def test_clear_root_is_non_recursive(
        self, client: TestClient, root: Path, fake_trash: list[str]
    ) -> None:
        """Why: Clearing root must remove root-level images but leave subdir/ alone.
        What: POST /api/clear {"path": ""} → 200, {"cleared": 2, "path": ""};
             alpha.png/beta.png gone, subdir/deep.png untouched.
        Test: status 200, cleared count, filesystem state for both levels.
        """
        resp = client.post("/api/clear", json={"path": ""})
        assert resp.status_code == 200
        data = resp.json()
        assert data["cleared"] == 2
        assert data["path"] == ""

        assert not (root / "alpha.png").exists()
        assert not (root / "beta.png").exists()
        # Non-recursive: nested subdir file must survive.
        assert (root / "subdir" / "deep.png").exists()
        assert (root / "subdir" / "deep.json").exists()

    def test_clear_subdir(self, client: TestClient, root: Path, fake_trash: list[str]) -> None:
        """Why: Clearing a named subdirectory must scope to that directory only.
        What: POST /api/clear {"path": "subdir"} → 200, {"cleared": 1}; deep.png
             + deep.json gone; root-level images untouched.
        Test: status 200, cleared count, filesystem state.
        """
        resp = client.post("/api/clear", json={"path": "subdir"})
        assert resp.status_code == 200
        assert resp.json()["cleared"] == 1

        assert not (root / "subdir" / "deep.png").exists()
        assert not (root / "subdir" / "deep.json").exists()
        assert (root / "alpha.png").exists()
        assert (root / "beta.png").exists()

    def test_clear_nonexistent_dir_returns_404(self, client: TestClient) -> None:
        """Why: Clearing a directory that does not exist must 404, not crash.
        What: POST /api/clear {"path": "does_not_exist"} → 404.
        Test: status 404.
        """
        resp = client.post("/api/clear", json={"path": "does_not_exist"})
        assert resp.status_code == 404

    def test_clear_traversal_rejected(self, client: TestClient) -> None:
        """Why: /api/clear must reuse _safe_resolve exactly like every other route.
        What: POST /api/clear {"path": "../../etc"} → 403 or 404.
        Test: status_code in {403, 404}.
        """
        resp = client.post("/api/clear", json={"path": "../../etc"})
        assert resp.status_code in {403, 404}

    def test_clear_absolute_path_rejected(self, client: TestClient) -> None:
        """Why: Absolute paths must be rejected on the clear route too.
        What: POST /api/clear {"path": "/etc"} → 403.
        Test: status 403.
        """
        resp = client.post("/api/clear", json={"path": "/etc"})
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# GET /credits, GET /help
# ---------------------------------------------------------------------------


class TestInfoPages:
    """Credits and Help are static-ish pages served like /improve and /style."""

    def test_credits_shows_real_version(self, client: TestClient) -> None:
        """Why: The version shown must come from xgen.__version__, not be hardcoded.
        What: GET /credits → 200, text/html, body contains xgen.__version__.
        Test: status 200, content-type, version string present.
        """
        from xgen import __version__

        resp = client.get("/credits")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert __version__ in resp.text
        assert "{{VERSION}}" not in resp.text

    def test_help_page_loads(self, client: TestClient) -> None:
        """Why: Help must be reachable and render its content marker.
        What: GET /help → 200, text/html, body has #help-content.
        Test: status 200, content-type, marker present.
        """
        resp = client.get("/help")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert 'id="help-content"' in resp.text

    def test_generate_page_loads(self, client: TestClient) -> None:
        """Why: The Generate page must be reachable and render its form marker.
        What: GET /generate → 200, text/html, body has #generate-form.
        Test: status 200, content-type, marker present.
        """
        resp = client.get("/generate")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert 'id="generate-form"' in resp.text

    def test_generate_js_served(self, client: TestClient) -> None:
        """Why: generate.html loads /generate.js; it must be served as JS.
        What: GET /generate.js → 200, Content-Type: application/javascript.
        Test: status 200, JS content-type, body references /v1/generate.
        """
        resp = client.get("/generate.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert "/v1/generate" in resp.text


# ---------------------------------------------------------------------------
# GET /video (unified Generate|Extend page) + /video-extend legacy redirect
# ---------------------------------------------------------------------------


class TestVideoPage:
    """Video Extend was folded into /video behind a Generate|Extend tab switch;
    the standalone /video-extend page/JS are gone and /video-extend now
    redirects into the Extend tab (/video#extend)."""

    def test_video_page_has_both_tabs_and_forms(self, client: TestClient) -> None:
        """Why: /video must host BOTH tools — the cloud t2v Generate form (cv-*)
             and the folded-in Extend form (ve-*, with its backend selector) —
             behind a Generate|Extend tab control.
        What: GET /video → 200, text/html; body carries the tab buttons, both
             form markers, and the extend backend selector.
        Test: tab controls + #cv-form + #ve-form + #ve-backend all present.
        """
        resp = client.get("/video")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert 'id="video-tab-generate"' in resp.text
        assert 'id="video-tab-extend"' in resp.text
        assert 'id="cv-form"' in resp.text
        assert 'id="ve-form"' in resp.text
        assert 'id="ve-backend"' in resp.text

    def test_video_extend_redirects_to_extend_tab(self, client: TestClient) -> None:
        """Why: Old /video-extend bookmarks/links must keep working by landing on
             the Extend tab of the unified page.
        What: GET /video-extend (no auto-follow) → 301 to /video#extend.
        Test: status 301, Location header == /video#extend.
        """
        resp = client.get("/video-extend", follow_redirects=False)
        assert resp.status_code == 301
        assert resp.headers["location"] == "/video#extend"

    def test_video_extend_js_gone(self, client: TestClient) -> None:
        """Why: The standalone Extend JS asset was folded into video.js and must
             no longer be served on its own.
        What: GET /video-extend.js → 404 (no route registered).
        Test: status 404.
        """
        resp = client.get("/video-extend.js")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /api/recent — default "recents" landing view (newest generated images first)
# ---------------------------------------------------------------------------


def _make_recents_root(base: Path) -> Path:
    """Build a date-organised output tree with controlled mtimes for /api/recent.

    Why: The recents scan walks root/YYYY-MM-DD/images/ folders and sorts by file
         mtime; tests need deterministic mtimes and an image outside the root to
         prove the scan never escapes.
    What: Creates <base>/gallery/ as the browse root with:
         2026-07-09/images/old.png   (oldest)  + sidecar prompt/model
         2026-07-10/images/mid.png   (middle)  + NO sidecar (null-sidecar case)
         2026-07-10/images/new.png   (newest)  + sidecar prompt/model
         and <base>/outside.png (a real image OUTSIDE the root). Returns the root.
    Test: assert (root / '2026-07-10' / 'images' / 'new.png').exists().
    """
    root = base / "gallery"
    root.mkdir()

    d9 = root / "2026-07-09" / "images"
    d10 = root / "2026-07-10" / "images"
    d9.mkdir(parents=True)
    d10.mkdir(parents=True)

    old_png = d9 / "old.png"
    mid_png = d10 / "mid.png"
    new_png = d10 / "new.png"
    _make_tiny_png(old_png)
    _make_tiny_png(mid_png)
    _make_tiny_png(new_png)
    _make_sidecar(old_png, prompt="old fox", model="dev")
    _make_sidecar(new_png, prompt="new fox", model="qwen")
    # mid.png intentionally has no sidecar → exercises null-sidecar handling.

    base_epoch = 1_700_000_000.0
    os.utime(old_png, (base_epoch, base_epoch))  # oldest
    os.utime(mid_png, (base_epoch + 100, base_epoch + 100))
    os.utime(new_png, (base_epoch + 200, base_epoch + 200))  # newest

    # A real image OUTSIDE the browse root — must never appear in results.
    _make_tiny_png(base / "outside.png")

    return root


@pytest.fixture()
def recents_client(tmp_path: Path) -> TestClient:
    """TestClient bound to a date-organised recents fixture tree."""
    from xgen.lightbox.app import create_lightbox_app

    return TestClient(create_lightbox_app(root=_make_recents_root(tmp_path)))


class TestApiRecent:
    """/api/recent returns the newest generated images across date folders."""

    def test_newest_first(self, recents_client: TestClient) -> None:
        """Why: The landing view lists the most recent outputs first.
        What: GET /api/recent → names ordered new.png, mid.png, old.png by mtime.
        Test: exact ordering by descending mtime.
        """
        resp = recents_client.get("/api/recent")
        assert resp.status_code == 200
        names = [i["name"] for i in resp.json()["images"]]
        assert names == ["new.png", "mid.png", "old.png"]

    def test_respects_limit(self, recents_client: TestClient) -> None:
        """Why: The compact list shows ~N rows; limit must bound the result.
        What: GET /api/recent?limit=2 → the two newest only, still newest-first.
        Test: length 2, names [new.png, mid.png], echoed limit.
        """
        resp = recents_client.get("/api/recent?limit=2")
        assert resp.status_code == 200
        data = resp.json()
        assert data["limit"] == 2
        assert [i["name"] for i in data["images"]] == ["new.png", "mid.png"]

    def test_limit_clamped(self, recents_client: TestClient) -> None:
        """Why: Out-of-range limits must clamp (1–200), never 422.
        What: ?limit=0 → clamped to 1 (single newest); ?limit=9999 → all 3.
        Test: statuses 200; counts 1 and 3; echoed clamped limit.
        """
        low = recents_client.get("/api/recent?limit=0")
        assert low.status_code == 200
        assert low.json()["limit"] == 1
        assert [i["name"] for i in low.json()["images"]] == ["new.png"]

        high = recents_client.get("/api/recent?limit=9999")
        assert high.status_code == 200
        assert high.json()["limit"] == 200
        assert len(high.json()["images"]) == 3

    def test_reuses_list_shape_plus_mtime(self, recents_client: TestClient) -> None:
        """Why: Reusing /api/list's image shape means zero SPA plumbing changes.
        What: Each item has name/path/image_url/thumb_url/sidecar + an mtime; the
             URLs embed the relative path.
        Test: keys present, mtime is a number, urls reference the rel path.
        """
        resp = recents_client.get("/api/recent")
        new = next(i for i in resp.json()["images"] if i["name"] == "new.png")
        assert set(new) >= {"name", "path", "image_url", "thumb_url", "sidecar", "mtime"}
        assert new["path"] == "2026-07-10/images/new.png"
        assert new["image_url"] == "/api/image?path=2026-07-10/images/new.png"
        assert new["thumb_url"] == "/api/thumb?path=2026-07-10/images/new.png"
        assert isinstance(new["mtime"], (int, float))

    def test_sidecar_prompt_and_model(self, recents_client: TestClient) -> None:
        """Why: Rows render prompt + model from the sidecar.
        What: new.png's sidecar carries prompt='new fox', model='qwen'.
        Test: parsed sidecar dict has the expected fields.
        """
        resp = recents_client.get("/api/recent")
        new = next(i for i in resp.json()["images"] if i["name"] == "new.png")
        assert new["sidecar"]["prompt"] == "new fox"
        assert new["sidecar"]["model"] == "qwen"

    def test_null_sidecar_tolerated(self, recents_client: TestClient) -> None:
        """Why: A missing sidecar must not crash the scan; null is correct.
        What: mid.png has no .json companion.
        Test: its sidecar field is None.
        """
        resp = recents_client.get("/api/recent")
        mid = next(i for i in resp.json()["images"] if i["name"] == "mid.png")
        assert mid["sidecar"] is None

    def test_never_escapes_root(self, recents_client: TestClient) -> None:
        """Why: The scan is confined to the browse root, like every other route.
        What: A real image sits outside the root; results must exclude it and
             every returned path stays relative and free of '..'.
        Test: 'outside.png' absent; no path is absolute or contains '..'.
        """
        resp = recents_client.get("/api/recent")
        images = resp.json()["images"]
        assert "outside.png" not in [i["name"] for i in images]
        for item in images:
            assert not item["path"].startswith("/")
            assert ".." not in Path(item["path"]).parts

    def test_list_stays_single_level(self, recents_client: TestClient) -> None:
        """Why: /api/recent is additive — /api/list must remain non-recursive.
        What: GET /api/list at root shows the date folders as dirs and no images
             (images live one level down, only recents reaches them).
        Test: dirs include the date folders; images is empty at root.
        """
        resp = recents_client.get("/api/list")
        assert resp.status_code == 200
        data = resp.json()
        assert "2026-07-10" in [d["name"] for d in data["dirs"]]
        assert data["images"] == []


# ---------------------------------------------------------------------------
# Live browse-root resolution (output_root override / vault redirect)
# ---------------------------------------------------------------------------


class TestBrowseRootFollowsConfigLive:
    """The browse/recents root resolves fresh per request from the config."""

    def test_browse_root_follows_output_root_live(self, tmp_path: Path) -> None:
        """Why: The Settings-page output_root picker (and, later, the private
             vault) changes where outputs land at runtime; the browse view must
             follow that change WITHOUT recreating the app or restarting serve.
        What: Build one lightbox app bound to a config whose output_dir is
             dir_a and whose settings.json initially has no output_root. Assert
             /api/list shows dir_a's image. Then persist output_root=dir_b and
             assert the SAME app's /api/list now shows dir_b's image instead —
             proving the root is resolved per request, not frozen at build time.
        Test: 'in_a.png' listed first; after the override, 'in_b.png' listed
             and 'in_a.png' gone.
        """
        from xgen.config import AppConfig
        from xgen.lightbox.app import create_lightbox_app
        from xgen.settings_store import SettingsStore

        dir_a = tmp_path / "a"
        dir_a.mkdir()
        _make_tiny_png(dir_a / "in_a.png")
        dir_b = tmp_path / "b"
        dir_b.mkdir()
        _make_tiny_png(dir_b / "in_b.png")

        settings_path = tmp_path / "settings.json"
        cfg = AppConfig(
            _env_file=None,
            output_dir=dir_a,
            organize_by_date=False,
            settings_path=settings_path,
        )
        app = create_lightbox_app(root=dir_a, config=cfg)
        with TestClient(app) as client:
            names = {img["name"] for img in client.get("/api/list").json()["images"]}
            assert "in_a.png" in names
            assert "in_b.png" not in names

            # Persist an output_root override on the SAME running app.
            SettingsStore(path=settings_path).update({"output_root": str(dir_b)})

            names = {img["name"] for img in client.get("/api/list").json()["images"]}
            assert "in_b.png" in names
            assert "in_a.png" not in names

    def test_standalone_cli_root_unchanged(self, root: Path) -> None:
        """Why: The standalone `xgen lightbox` CLI passes no config; that path
             must keep browsing exactly the root it was given.
        What: Build the app with config=None and assert /api/list still lists
             the fixture root's images.
        Test: 'alpha.png' present with config=None.
        """
        from xgen.lightbox.app import create_lightbox_app

        app = create_lightbox_app(root=root)
        with TestClient(app) as client:
            names = {img["name"] for img in client.get("/api/list").json()["images"]}
            assert "alpha.png" in names


# ---------------------------------------------------------------------------
# Tool-nav Video discoverability (every tool page links to /video)
# ---------------------------------------------------------------------------


class TestVideoNavDiscoverability:
    """The Video generation page must be reachable from every tool page's nav.

    Regression guard: /improve (the desktop landing) and the other secondary
    tool pages previously carried a minimal breadcrumb that omitted Video, so
    /video was unreachable without typing the URL. Every tool page now exposes
    the full primary-tool set (matching index.html's tool-nav), so each must
    carry an href="/video" link.
    """

    def test_every_tool_page_links_to_video(self, client: TestClient) -> None:
        """Why: Video was unreachable from the tool nav (esp. the desktop
             landing at /improve). Each tool page must link to /video.
        What: GET each tool page; assert 200 and 'href="/video"' present.
        Test: assert the link marker for the home page and all secondary pages.
        """
        pages = (
            "/",
            "/improve",
            "/generate",
            "/style",
            "/infographic",
            "/settings",
            "/help",
            "/credits",
        )
        for path in pages:
            resp = client.get(path)
            assert resp.status_code == 200, path
            assert 'href="/video"' in resp.text, path

    def test_no_tool_page_links_to_standalone_video_extend(self, client: TestClient) -> None:
        """Why: Video Extend was folded into the /video page's Extend tab, so the
             standalone 'Video Extend' nav entry was removed everywhere. No tool
             page should still link to the old /video-extend route (which now only
             301-redirects into the Extend tab).
        What: GET each tool page; assert 200 and NO 'href="/video-extend"' link.
        Test: the link marker is absent from the home page and all secondary pages.
        """
        pages = (
            "/",
            "/improve",
            "/generate",
            "/style",
            "/infographic",
            "/settings",
            "/help",
            "/credits",
            "/video",
        )
        for path in pages:
            resp = client.get(path)
            assert resp.status_code == 200, path
            assert 'href="/video-extend"' not in resp.text, path

    def test_secondary_pages_keep_gallery_and_theme_toggle(self, client: TestClient) -> None:
        """Why: The expanded nav must preserve each page's Gallery crumb (now
             pointing at /gallery), the brand→Home ("/") link, and the theme
             toggle (regression guard for the Home-launcher nav rewrite).
        What: GET each secondary tool page; assert the Gallery link (/gallery),
             the brand Home link ("/"), the theme-toggle control, and the
             page's own current-page marker.
        Test: 'href="/gallery"', 'href="/"', 'data-theme-toggle', and
             'aria-current="page"' present.
        """
        pages = (
            "/improve",
            "/generate",
            "/style",
            "/infographic",
            "/settings",
            "/help",
            "/credits",
            "/video",
        )
        for path in pages:
            resp = client.get(path)
            assert resp.status_code == 200, path
            assert 'href="/gallery"' in resp.text, path
            assert 'href="/"' in resp.text, path
            assert "data-theme-toggle" in resp.text, path
            assert 'aria-current="page"' in resp.text, path
