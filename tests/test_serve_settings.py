"""Tests for the Settings page routes (GET /settings, GET /settings.js).

Why: The Settings page is a new no-build client for GET/PUT /v1/settings and
     POST /v1/models/{warm,evict}, mounted inside the Lightbox app (same
     factory as /improve, /style, /credits, /help). These tests verify the
     two new literal file-read routes serve the right content-type and body,
     that the existing routes are unaffected by their addition, that the
     tool-nav / page headers link to Settings, and that the shared
     drag-and-drop guard is present on every non-receiving page -- mirroring
     the style of tests/test_serve_style.py.
What: Uses FastAPI TestClient(create_lightbox_app(tmp_path)) directly.
Test: pytest tests/test_serve_settings.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app


class TestSettingsPage:
    """GET /settings and GET /settings.js are served from the Lightbox app."""

    def test_settings_returns_html_with_control_markers(self, tmp_path: Path) -> None:
        """Why: The page must be reachable and contain its control ids.
        What: GET /settings; assert 200, text/html, and the keep-warm toggle,
             idle-ttl input, debug-logs toggle, default-quality select,
             ai-enhance-max-long-edge select, warm/free buttons, and status
             region ids are all present.
        Test: Assert status 200, Content-Type includes text/html, and every
             id marker appears in the body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/settings")
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert 'id="keep-warm-toggle"' in resp.text
            assert 'id="idle-ttl-input"' in resp.text
            assert 'id="debug-logs-toggle"' in resp.text
            assert 'id="default-quality-select"' in resp.text
            assert 'id="ai-enhance-max-long-edge-select"' in resp.text
            assert 'id="output-root-current"' in resp.text
            assert 'id="output-root-input"' in resp.text
            assert 'id="output-root-set-btn"' in resp.text
            assert 'id="output-root-choose-btn"' in resp.text
            assert 'id="warm-now-btn"' in resp.text
            assert 'id="free-now-btn"' in resp.text
            assert 'id="settings-status"' in resp.text
            # Private vault: its own discoverable Settings section (not buried
            # inside "Output location").
            assert 'id="vault-section"' in resp.text
            assert "Private Vault" in resp.text
            assert 'id="vault-reveal-link"' in resp.text
            assert 'id="vault-password-input"' in resp.text
            assert 'id="vault-unlock-btn"' in resp.text
            assert 'id="vault-lock-btn"' in resp.text
            assert 'type="password"' in resp.text

    def test_settings_returns_no_store_cache_header(self, tmp_path: Path) -> None:
        """Why: Mirrors /improve, /style -- assets change between versions/
             restarts, so a stale cached page must never survive a redeploy.
        What: GET /settings; assert Cache-Control: no-store.
        Test: Assert the header value.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/settings")
            assert resp.status_code == 200
            assert resp.headers["cache-control"] == "no-store"

    def test_settings_js_returns_javascript(self, tmp_path: Path) -> None:
        """Why: The page's client logic must be served with the correct
             media type so browsers execute it as a script.
        What: GET /settings.js; assert 200, Content-Type:
              application/javascript, and Cache-Control: no-store.
        Test: Assert status 200 and both header values.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/settings.js")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "application/javascript"
            assert resp.headers["cache-control"] == "no-store"

    def test_settings_js_has_core_functions(self, tmp_path: Path) -> None:
        """Why: The page is inert without its JS wiring -- guards against the
             core load/PUT/poll functions being silently dropped from the
             served script.
        What: GET /settings.js; assert the key function names appear.
        Test: Assert 'async function loadSettings', 'async function
              putSettings', and 'async function pollStatus' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/settings.js")
            assert resp.status_code == 200
            assert "async function loadSettings" in resp.text
            assert "async function putSettings" in resp.text
            assert "async function pollStatus" in resp.text
            assert "async function submitOutputRoot" in resp.text

    def test_settings_js_reevaluates_output_picker_on_pywebviewready(self, tmp_path: Path) -> None:
        """Why: pywebview injects window.pywebview.api asynchronously, so a
             one-shot folder-picker check at DOMContentLoaded loses the race and
             the desktop native "Choose folder…" picker never appears inside the
             app (regression: the browser text input showed instead). The served
             script must re-evaluate the output-location mode when the bridge
             announces itself.
        What: GET /settings.js; assert the idempotent mode switch
             (applyOutputLocationMode) and the `pywebviewready` re-check are both
             present.
        Test: Assert 'applyOutputLocationMode' and "'pywebviewready'" appear.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/settings.js")
            assert resp.status_code == 200
            assert "function applyOutputLocationMode" in resp.text
            assert "pywebviewready" in resp.text

    def test_settings_loads_native_save_bridge(self, tmp_path: Path) -> None:
        """Why: The desktop folder-picker branch needs native-save.js's
             chooseOutputDirNative()/hasNativeFolderPickerApi() loaded before
             settings.js -- so /settings must include the bridge script.
        What: GET /settings; assert the /native-save.js script tag is present
             and the bridge itself serves the folder-picker helpers.
        Test: Assert '/native-save.js' in the settings page and the helper
             names in the served bridge.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            page = client.get("/settings")
            assert page.status_code == 200
            assert "/native-save.js" in page.text
            bridge = client.get("/native-save.js")
            assert bridge.status_code == 200
            assert "hasNativeFolderPickerApi" in bridge.text
            assert "chooseOutputDirNative" in bridge.text

    def test_drop_guard_js_served(self, tmp_path: Path) -> None:
        """Why: Credits/Help/Settings load no other JS -- the shared guard
             must be reachable at its own URL for those pages to include it.
        What: GET /drop-guard.js; assert 200, application/javascript.
        Test: Assert status 200 and the header value.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/drop-guard.js")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "application/javascript"

    def test_gallery_root_unaffected(self, tmp_path: Path) -> None:
        """Why: Adding /settings and /settings.js must not shadow or
             otherwise change the existing gallery SPA route, now at "/gallery".
        What: GET /gallery; assert 200 and the gallery's own HTML (not the
              settings page), and that the tool-nav links to Settings.
        Test: Assert status 200, '/app.js' present, '#keep-warm-toggle'
             absent, and 'href="/settings"' present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/gallery")
            assert resp.status_code == 200
            assert "/app.js" in resp.text
            assert 'id="keep-warm-toggle"' not in resp.text
            assert 'href="/settings"' in resp.text

    def test_improve_style_credits_help_still_200_and_link_settings(self, tmp_path: Path) -> None:
        """Why: Adding /settings must not break any existing tool page, and
             each page's header should link to Settings for consistency.
        What: GET /improve, /style, /credits, /help; assert 200 and
              'href="/settings"' present in each body.
        Test: Assert status 200 and the link marker for all four pages.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            for path in ("/improve", "/style", "/credits", "/help"):
                resp = client.get(path)
                assert resp.status_code == 200, path
                assert 'href="/settings"' in resp.text, path


class TestDragDropScoping:
    """Non-receiving pages carry the drop guard; Improve/Style still accept."""

    def test_credits_help_settings_load_drop_guard(self, tmp_path: Path) -> None:
        """Why: These three pages load no other JS, so without an explicit
             include the shared window-level drop guard would be missing.
        What: GET /credits, /help, /settings; assert each includes
              '/drop-guard.js'.
        Test: Assert the script src is present in each body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            for path in ("/credits", "/help", "/settings"):
                resp = client.get(path)
                assert resp.status_code == 200, path
                assert "/drop-guard.js" in resp.text, path

    def test_gallery_index_has_no_drop_hint_element(self, tmp_path: Path) -> None:
        """Why: The prior "drop onto Improve or Style" hint toast is being
             removed -- drops on non-receiving screens should simply be
             inert, with no hint shown.
        What: GET /gallery; assert 'drop-hint' does not appear anywhere in
             the body.
        Test: Assert the marker is absent.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/gallery")
            assert resp.status_code == 200
            assert "drop-hint" not in resp.text

    def test_improve_and_style_still_have_own_dropzone_guard(self, tmp_path: Path) -> None:
        """Why: Improve/Style must keep accepting drops on their own
             dropzone -- this guards against the drag-drop scoping change
             accidentally also disabling their existing drop handling.
        What: GET /improve.js, /style.js; assert each still wires a 'drop'
              listener on its Before-pane dropzone element.
        Test: Assert "elBeforeFrame.addEventListener('drop'" is present in
             both served scripts.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            improve_js = client.get("/improve.js").text
            style_js = client.get("/style.js").text
        assert "elBeforeFrame.addEventListener('drop'" in improve_js
        assert "elBeforeFrame.addEventListener('drop'" in style_js
