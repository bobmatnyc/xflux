"""Tests for the private-vault (NSFW) purple window ring in the Lightbox UI.

Why: While the private vault is unlocked the app reads and writes the private
     space — a mode the user can forget they are in. The whole app window
     therefore gets an unmistakable purple ring, driven off the LIVE
     vault_unlocked state. The wiring spans three assets that are easy to break
     independently (a token in style.css, the <html data-vault> writer in
     theme.js, and the live unlock/lock repaint in settings.js), so each leg is
     pinned here. The ring is a privacy signal: a silent regression means the
     user believes they are locked when they are not.
What: Uses FastAPI TestClient(create_lightbox_app(tmp_path)) directly, mirroring
     tests/test_serve_theme.py. Asserts the served asset text, plus the
     GET /v1/settings contract the ring depends on.
Test: pytest tests/test_serve_vault_border.py -- all tests run offline (no
     models, no network, no hdiutil: the vault stays locked throughout).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen import vault
from xgen.api.app import create_app
from xgen.lightbox import create_lightbox_app

# The selector that gates the ring. Locked => attribute absent => no match.
_RING_SELECTOR = ':root[data-vault="unlocked"] body::after'


class TestVaultBorderStylesheet:
    """style.css carries the --nsfw-border token and the gating rule."""

    def test_nsfw_border_token_defined_for_dark_and_light(self, tmp_path: Path) -> None:
        """Why: The ring must be visible in BOTH themes. The light palette is
             declared twice (explicit data-theme="light" AND the system-light
             @media mirror) and style.css tells you to keep them in sync -- a
             token added to only one leaves system-light with no ring colour.
        What: GET /style.css; count --nsfw-border definitions.
        Test: Assert the dark value plus BOTH light-palette definitions appear.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            css = client.get("/style.css").text
        # Dark (base :root) once; light twice (explicit + system mirror).
        assert css.count("--nsfw-border: #a855f7;") == 1
        assert css.count("--nsfw-border: #7c3aed;") == 2

    def test_ring_rule_is_gated_on_unlocked_vault(self, tmp_path: Path) -> None:
        """Why: The ring must key off <html data-vault="unlocked"> and nothing
             else -- an ungated rule would ring the window permanently.
        What: GET /style.css; assert the gated selector is present and consumes
             the token.
        Test: Assert the selector appears and pointer-events:none keeps it from
             swallowing clicks.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            css = client.get("/style.css").text
        assert _RING_SELECTOR in css
        ring = css.split(_RING_SELECTOR, 1)[1].split("}", 1)[0]
        assert "var(--nsfw-border)" in ring
        assert "pointer-events: none;" in ring
        assert "position: fixed;" in ring

    def test_ring_outranks_the_lightbox_layer(self, tmp_path: Path) -> None:
        """Why: The signal must survive a fullscreen image view. The lightbox
             sits at z-index 100 (the app's highest layer); a ring below it
             would vanish exactly when private content fills the screen.
        What: GET /style.css; parse the ring's z-index.
        Test: Assert it exceeds 100.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            css = client.get("/style.css").text
        ring = css.split(_RING_SELECTOR, 1)[1].split("}", 1)[0]
        z_line = next(ln for ln in ring.splitlines() if "z-index" in ln)
        assert int(z_line.split(":", 1)[1].strip().rstrip(";")) > 100


class TestVaultBorderScript:
    """theme.js writes <html data-vault> from the shared /v1/settings fetch."""

    def test_theme_js_applies_vault_border(self, tmp_path: Path) -> None:
        """Why: theme.js is the only shared module every page loads and it
             already fetches /v1/settings, so it owns the ring on all pages.
        What: GET /theme.js; assert the writer, the attribute and the field it
             reads are present.
        Test: Assert the function, 'data-vault' and 'vault_unlocked' appear.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            body = client.get("/theme.js").text
        assert "function applyVaultBorder" in body
        assert "data-vault" in body
        assert "vault_unlocked" in body

    def test_theme_js_exposes_hook_for_live_repaint(self, tmp_path: Path) -> None:
        """Why: The Settings page must flip the ring the instant the user
             unlocks/locks, rather than waiting for a reload. It does that
             through this global hook -- renaming it silently breaks the live
             update while leaving both files individually 'working'.
        What: GET /theme.js; assert the hook is published on window.
        Test: Assert the exact global name is assigned.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            body = client.get("/theme.js").text
        assert "window.xfluxApplyVaultBorder = applyVaultBorder;" in body

    def test_vault_border_is_not_cached_client_side(self, tmp_path: Path) -> None:
        """Why: The vault lives in server-process memory and resets to locked on
             restart. Caching 'unlocked' the way the theme caches its
             preference would paint the ring when the vault is actually locked
             -- a privacy signal that lies. The server must stay the only truth.
        What: GET /theme.js; isolate the vault writer.
        Test: Assert the writer never touches localStorage.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            body = client.get("/theme.js").text
        writer = body.split("function applyVaultBorder", 1)[1].split("\n  }", 1)[0]
        assert "localStorage" not in writer

    def test_settings_js_repaints_ring_on_unlock_and_lock(self, tmp_path: Path) -> None:
        """Why: Unlock/lock both re-sync through applyVaultToDisplay(); that is
             where the ring gets its live repaint with no reload.
        What: GET /settings.js; assert it calls the shared hook.
        Test: Assert the hook is invoked from the vault display sync.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            body = client.get("/settings.js").text
        assert "window.xfluxApplyVaultBorder(unlocked)" in body


class TestVaultBorderState:
    """The ring's data source: GET /v1/settings' live vault_unlocked flag.

    Uses the COMPOSED create_app() -- the app the desktop/serve entry point
    actually runs -- because the Lightbox mount alone does not serve /v1
    (create_lightbox_app() 404s there; theme.js tolerates that by design and
    simply leaves the ring off on a pure static serve).
    """

    def test_settings_reports_vault_locked_by_default(self) -> None:
        """Why: The ring is driven entirely by this field. A fresh process must
             report locked so the default state is 'no ring' -- and so this
             suite never needs a real (hdiutil-backed) vault to run offline.
        What: GET /v1/settings on a freshly composed app.
        Test: Assert vault_unlocked is present and False.
        """
        with TestClient(create_app()) as client:
            data = client.get("/v1/settings").json()
        assert data["vault_unlocked"] is False

    def test_settings_reports_vault_unlocked_when_vault_is_open(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why: The locked case passing proves little on its own -- a field
             hard-wired to False would pass it and the ring would NEVER paint.
             This pins the transition the ring actually depends on.
        What: Simulate an open vault by setting the module-level _active_root
             (the documented single source of truth for is_unlocked()), so no
             hdiutil / real sparsebundle is touched. monkeypatch restores it,
             keeping the locked-by-default test order-independent.
        Test: GET /v1/settings reports vault_unlocked True.
        """
        monkeypatch.setattr(vault, "_active_root", tmp_path)
        assert vault.is_unlocked() is True
        with TestClient(create_app()) as client:
            data = client.get("/v1/settings").json()
        assert data["vault_unlocked"] is True

    def test_theme_js_and_settings_are_same_origin(self) -> None:
        """Why: theme.js reads the ring state from a bare-path fetch of
             '/v1/settings'. That only resolves if the Lightbox assets and the
             API are served from ONE origin -- the mount order in create_app()
             is what makes the ring work at all.
        What: Fetch both /theme.js and /v1/settings from the composed app.
        Test: Both return 200 from the same client.
        """
        with TestClient(create_app()) as client:
            assert client.get("/theme.js").status_code == 200
            assert client.get("/v1/settings").status_code == 200
