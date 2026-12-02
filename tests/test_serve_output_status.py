"""Tests for the shared output-volume alert module (/output-status.js) and its callers.

Why: The output root defaults to a REMOVABLE volume. When it is not mounted, the
     only thing that ever said so was the job-submission guard — after the user
     had chosen a model, written a prompt, uploaded a photo and pressed the
     button. The maintainer asked for "just alert if not available", and the
     alert has to arrive BEFORE the work, which means the UI has to ask rather
     than wait to be told. These tests lock the client half: the module is served
     and registered, it asks the cheap endpoint, it stays silent when it cannot
     tell, it names the real path and the real remedy, it re-checks after the
     volume can have been unplugged, and every page loads it.
What: Asserts client behaviour via the served JS/HTML text — this project's
      established no-build client-testing pattern (see
      tests/test_serve_error_copy.py, tests/test_serve_upload_bytes.py). There is
      no JS runtime in this suite, so what is provable here is that the shipped
      source contains the mechanisms, and that every page pulls it in.
Test: pytest tests/test_serve_output_status.py — offline, no models.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# Every page that must carry the alert, with its own page script (or None for the
# script-less launcher). Scope is "anywhere the user starts work or looks for
# results": the five tool pages, the launcher they pass through, the gallery
# whose contents live on the volume, and Settings, which is where the remedy is.
ALERT_PAGES = [
    "/",
    "/gallery",
    "/generate",
    "/improve",
    "/style",
    "/video",
    "/infographic",
    "/settings",
]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """A TestClient over a Lightbox app rooted at an empty tmp_path.

    Why: Every test here reads static assets only, so an empty root suffices —
         mirrors the plain client fixture in tests/test_serve_error_copy.py.
    What: create_lightbox_app(tmp_path) wrapped in a TestClient.
    Test: client.get('/output-status.js').status_code == 200.
    """
    return TestClient(create_lightbox_app(tmp_path))


class TestSharedOutputStatusModule:
    """GET /output-status.js serves the one output-alert implementation."""

    def test_output_status_js_is_served(self, client: TestClient) -> None:
        """The shared module is reachable at its own URL and defines the installer.

        Why: Eight pages depend on a global none of them defines. This project has
             no bundler, so a plain global-scope script served at its own path IS
             the shared-module mechanism (drop-guard.js, native-save.js,
             upload-bytes.js, copy-image.js, error-copy.js).
        What: GET /output-status.js; assert 200, a JavaScript content type, and the
              installer's declaration.
        Test: status 200, 'javascript' in Content-Type,
              'function installOutputStatus' present.
        """
        resp = client.get("/output-status.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert "function installOutputStatus" in resp.text

    def test_output_status_js_is_in_the_static_asset_table(self) -> None:
        """/output-status.js is a table entry, so the table-wide tests cover it.

        Why: tests/test_lightbox.py walks _STATIC_ASSETS to check every route's
             status, Content-Type, Cache-Control and route-uniqueness. A
             hand-rolled route would serve fine while opting out of all of it.
        What: import _STATIC_ASSETS; assert one entry with the shared-module shape.
        Test: exactly one entry, application/javascript, no-store.
        """
        from xgen.lightbox.app import _STATIC_ASSETS

        entries = [a for a in _STATIC_ASSETS if a.route == "/output-status.js"]
        assert len(entries) == 1
        asset = entries[0]
        assert asset.filename == "output-status.js"
        assert asset.media_type == "application/javascript"
        assert asset.html is False
        assert asset.cache_control == "no-store"


class TestItAsksTheCheapEndpoint:
    """The module reads /v1/output/status and nothing else."""

    def test_it_calls_the_output_status_endpoint(self, client: TestClient) -> None:
        """The module fetches the dedicated status route.

        Why: The endpoint exists because it is cheap enough to call on load and on
             an interval. Any other source (submitting a probe job, listing the
             gallery) would cost real work to answer a yes/no question.
        What: GET /output-status.js; assert the endpoint path and a fetch call.
        Test: '/v1/output/status' and 'fetch(' both present.
        """
        body = client.get("/output-status.js").text
        assert "/v1/output/status" in body
        assert "fetch(" in body

    def test_it_stays_silent_when_it_cannot_tell(self, client: TestClient) -> None:
        """A missing endpoint or a failed fetch shows nothing at all.

        Why: `xgen lightbox` runs the Lightbox app standalone, with no /v1 routes
             mounted at all, so the call 404s there by design. A module that
             rendered "output unavailable" on a 404 would put a permanent false
             alarm on every standalone page — an alert that is wrong is worse than
             no alert.
        What: GET /output-status.js; assert the not-ok and exception paths both
              yield the "cannot tell" sentinel rather than an unavailable verdict.
        Test: a `resp.ok` guard returning null, and a catch that returns null.
        """
        body = client.get("/output-status.js").text
        assert "resp.ok" in body
        assert body.count("return null") >= 2

    def test_a_healthy_volume_renders_no_banner(self, client: TestClient) -> None:
        """available === true removes any banner instead of rendering one.

        Why: "Just alert if not available" — the healthy case must be invisible,
             and a volume that comes BACK must clear the alert without a reload.
        What: GET /output-status.js; assert the available branch removes the node.
        Test: 'status.available' guard and a '.remove()' call.
        """
        body = client.get("/output-status.js").text
        assert "status.available" in body
        assert ".remove()" in body


class TestTheAlertIsActionable:
    """The banner names the real path and the two real remedies."""

    def test_it_shows_the_configured_path(self, client: TestClient) -> None:
        """The banner renders the server-reported path, never a generic phrase.

        Why: "Your output folder is unavailable" is unactionable when the reader
             does not know which folder that is — and the whole reason this
             failure is confusing is that the configured path is off-screen.
        What: GET /output-status.js; assert it reads `root`/`path` off the response.
        Test: both field names appear in the module.
        """
        body = client.get("/output-status.js").text
        assert "status.root" in body
        assert "status.path" in body

    def test_it_links_to_the_settings_page(self, client: TestClient) -> None:
        """The banner offers the change-the-output-root remedy as a link.

        Why: There are exactly two fixes — mount the volume, or point the output
             somewhere else. The second one has a page in this app, so the alert
             should be one click from it rather than describing where to go.
        What: GET /output-status.js; assert the /settings href.
        Test: "'/settings'" appears in the module.
        """
        body = client.get("/output-status.js").text
        assert "/settings" in body

    def test_it_offers_a_recheck_control(self, client: TestClient) -> None:
        """A button re-runs the check after the user plugs the disk back in.

        Why: The remedy for the commonest case is physical. Having fixed it, the
             user is standing in front of a stale banner; a re-check is cheaper
             and more obvious than "reload the page".
        What: GET /output-status.js; assert the button and its click handler.
        Test: createElement('button') and a click listener are present.
        """
        body = client.get("/output-status.js").text
        assert "createElement('button')" in body
        assert "addEventListener('click'" in body


class TestKnownUiTraps:
    """The two documented Lightbox UI traps are avoided by construction."""

    def test_the_button_overrides_pico_native_button_styling(self, client: TestClient) -> None:
        """The re-check button sets appearance:none, both prefixed and not.

        Why: Pico styles native `<button>` elements, so a control this module
             injects inherits Pico's look instead of the banner's — the trap
             recorded from the Lightbox modernisation work.
        What: GET /output-status.js; assert both properties ship.
        Test: 'appearance: none' and '-webkit-appearance: none' present.
        """
        body = client.get("/output-status.js").text
        assert "appearance: none" in body
        assert "-webkit-appearance: none" in body

    def test_it_never_toggles_visibility_with_the_hidden_attribute(
        self, client: TestClient
    ) -> None:
        """The banner is created and removed, never hidden with `hidden`.

        Why: The other documented trap — an author `display` rule (and an inline
             one is the strongest there is) defeats the UA's `[hidden] {display:
             none}`, so an element carrying both silently stays visible. This
             module sets inline styles, so it must not use `hidden` at all; it
             sidesteps the interaction entirely by adding and removing the node.
        What: GET /output-status.js; assert no `hidden` property assignment. The
              positive assertion comes first on purpose — a pair of "not in"
              checks against a 404 body would pass for a module that does not
              exist, which is exactly the vacuous green this suite must not have.
        Test: the module is really being read, and neither '.hidden =' nor
              "setAttribute('hidden'" appears in it.
        """
        body = client.get("/output-status.js").text
        assert "function installOutputStatus" in body
        assert ".hidden =" not in body
        assert "setAttribute('hidden'" not in body


class TestItRechecksWhileRunning:
    """A one-shot check at load is not enough: the volume is removable."""

    def test_it_rechecks_when_the_page_becomes_visible(self, client: TestClient) -> None:
        """Returning to the tab or window re-runs the check.

        Why: The realistic sequence is: app open, disk ejected or unplugged, user
             comes back to the app. Visibility and focus are the free signals that
             something may have changed in the interval, and they cost nothing
             while the user is away.
        What: GET /output-status.js; assert both listeners.
        Test: 'visibilitychange' and a window focus listener are present.
        """
        body = client.get("/output-status.js").text
        assert "visibilitychange" in body
        assert "'focus'" in body

    def test_the_interval_is_slow_and_suspended_while_hidden(self, client: TestClient) -> None:
        """The background poll is minute-scale and does not run in a hidden tab.

        Why: The brief was explicitly "not an aggressive polling loop". A slow
             interval that skips its turn whenever the page is not being looked at
             catches the eject-while-watching case for a handful of requests an
             hour.
        What: GET /output-status.js; assert the interval constant is >= 30s and
              that the tick is gated on document.hidden.
        Test: a setInterval whose declared period is at least 30000 ms, and a
              'document.hidden' guard.
        """
        import re

        body = client.get("/output-status.js").text
        assert "setInterval" in body
        assert "document.hidden" in body
        periods = [int(m) for m in re.findall(r"POLL_MS\s*=\s*(\d+)", body)]
        assert periods, "no POLL_MS constant found"
        assert min(periods) >= 30000


class TestEveryPageLoadsIt:
    """The alert is only proactive if it is on the page the user is already on."""

    @pytest.mark.parametrize("page", ALERT_PAGES)
    def test_page_loads_the_shared_module(self, client: TestClient, page: str) -> None:
        """Each work/results page pulls in /output-status.js.

        Why: An alert on one page is not an alert. The user starts on the
             launcher, works on a tool page, and looks for results in the gallery;
             an unmounted volume breaks all of them and the remedy page (Settings)
             is where they will end up either way.
        What: GET the page; assert the script tag.
        Test: '<script src="/output-status.js">' present in the served HTML.
        """
        html = client.get(page).text
        assert '<script src="/output-status.js"></script>' in html
