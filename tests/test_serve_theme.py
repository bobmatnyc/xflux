"""Tests for the light/dark/system theme support in the Lightbox UI.

Why: The Lightbox UI gained a light/dark/system theme system: a shared
     controller served at GET /theme.js, an inline no-flash <head> script and a
     header toggle on every page, and an authoritative segmented control on the
     Settings page. Pages no longer hard-code <html data-theme="dark"> — the
     theme is resolved at runtime (localStorage + prefers-color-scheme). These
     tests pin the HTTP contract of the new asset and the presence of the theme
     wiring across pages, mirroring tests/test_serve_settings.py.
What: Uses FastAPI TestClient(create_lightbox_app(tmp_path)) directly.
Test: pytest tests/test_serve_theme.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# Every page that carries the shared theme wiring.
_PAGES = ("/", "/improve", "/style", "/infographic", "/settings", "/help", "/credits")


class TestThemeAsset:
    """GET /theme.js is served as executable JavaScript."""

    def test_theme_js_returns_javascript(self, tmp_path: Path) -> None:
        """Why: The shared controller must be served with the correct media type
             so browsers execute it as a script.
        What: GET /theme.js; assert 200, Content-Type: application/javascript,
             Cache-Control: no-store.
        Test: Assert status and both header values.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/theme.js")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "application/javascript"
            assert resp.headers["cache-control"] == "no-store"

    def test_theme_js_has_core_logic(self, tmp_path: Path) -> None:
        """Why: Guards against the core preference/apply logic being silently
             dropped from the served script.
        What: GET /theme.js; assert the localStorage key and the key functions
             are present.
        Test: Assert 'xflux-theme', 'function getPref', 'function setPref', and
             'prefers-color-scheme' appear.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            body = client.get("/theme.js").text
        assert "xflux-theme" in body
        assert "function getPref" in body
        assert "function setPref" in body
        assert "prefers-color-scheme" in body


class TestThemeWiringOnPages:
    """Every page carries the no-flash script, /theme.js, and a header toggle."""

    def test_no_page_hardcodes_dark_theme(self, tmp_path: Path) -> None:
        """Why: The theme is resolved at runtime now; a hard-coded
             <html data-theme="dark"> would pin dark and defeat light/system.
        What: GET each page; assert 'data-theme="dark"' does NOT appear.
        Test: Assert the marker is absent from every page body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            for path in _PAGES:
                resp = client.get(path)
                assert resp.status_code == 200, path
                assert 'data-theme="dark"' not in resp.text, path

    def test_every_page_loads_theme_assets(self, tmp_path: Path) -> None:
        """Why: Both the pre-paint inline script (keyed on the 'xflux-theme'
             localStorage key) and the shared /theme.js module must be present
             on every page for the theme to apply and be controllable.
        What: GET each page; assert the localStorage key, the /theme.js include,
             and a header theme toggle are all present.
        Test: Assert 'xflux-theme', 'src="/theme.js"', and 'data-theme-toggle'
             appear in every page body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            for path in _PAGES:
                resp = client.get(path)
                assert resp.status_code == 200, path
                assert "xflux-theme" in resp.text, path
                assert 'src="/theme.js"' in resp.text, path
                assert "data-theme-toggle" in resp.text, path

    def test_settings_has_segmented_theme_control(self, tmp_path: Path) -> None:
        """Why: The Settings page hosts the authoritative light/dark/system
             selector; its three options must be present.
        What: GET /settings; assert a data-theme-set button for each mode.
        Test: Assert 'data-theme-set="light"', '..."dark"', and '..."system"'.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            body = client.get("/settings").text
        assert 'data-theme-set="light"' in body
        assert 'data-theme-set="dark"' in body
        assert 'data-theme-set="system"' in body
