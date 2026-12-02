"""Tests for the shared error-banner copy module (/error-copy.js) and its callers.

Why: Every debugging round-trip with the maintainer to date has run on
     SCREENSHOTS of the red error banner. That is not merely inconvenient — it
     is lossy in two independent ways, and both are now the banner's own fault.
     (1) The banners carry real diagnostic payloads: the develop submit path
     interpolates the server's whole 422 body — `{"detail": …,
     "request_diagnostic": {…}}` from xgen/api/diagnostics.py — plus a
     client-side `sent keys=[…] file=…/…B/… buffered=…B` descriptor, which
     together run to several hundred characters. (2) The Improve page's shell is
     `height:100vh; overflow:hidden` with `.improve-main` also `overflow:hidden`
     (see style.css "Improve page"), so a message that long is CLIPPED by the
     container with no scrollbar — the pixels the maintainer photographs are
     genuinely not the whole message. On top of that, WKWebView (the desktop
     app's renderer) treats content as unselectable unless `-webkit-user-select`
     is explicitly set, which is why the banner text cannot even be dragged over
     and copied by hand — the same trap style.css already documents on
     `.meta-prompt`. These tests lock the shared module that fixes all three, and
     lock every page's use of it, so it cannot be undone one page at a time.
What: Asserts client behaviour via the served JS/HTML text (the project's
     established no-build client-testing pattern — see
     tests/test_serve_upload_bytes.py): the module is served and registered in
     the static-asset table, it makes banners selectable and scrollable rather
     than clipped, it copies a payload RICHER than what is displayed (page URL,
     timestamp, user agent, and any embedded JSON re-emitted pretty-printed),
     it auto-installs on every `role="alert"` banner, and every error page loads
     it before its own script.
Test: pytest tests/test_serve_error_copy.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# (page route, page script route) for every page that renders an error banner.
# Derived from the nine `role="alert"` elements in static/*.html — the exact set
# the module's auto-install selector targets.
ERROR_PAGES = [
    ("/improve", "/improve.js"),
    ("/generate", "/generate.js"),
    ("/style", "/style.js"),
    ("/video", "/video.js"),
    ("/settings", "/settings.js"),
    ("/infographic", "/infographic.js"),
]

# (page route, banner element id) for every error banner on every page. Style and
# Video carry more than one, which is precisely why per-page hand-wiring was
# rejected in favour of the module's own `[role="alert"]` sweep.
ERROR_BANNERS = [
    ("/improve", "error-msg"),
    ("/generate", "gen-error"),
    ("/style", "error-msg"),
    ("/style", "template-gallery-error"),
    ("/style", "template-builder-error"),
    ("/video", "cv-error-msg"),
    ("/video", "ve-error-msg"),
    ("/settings", "settings-error"),
    ("/infographic", "ig-error"),
]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """A TestClient over a Lightbox app rooted at an empty tmp_path.

    Why: Every test here only reads static assets, so an empty root suffices —
         mirrors the plain (non-context-manager) client fixture in
         tests/test_lightbox.py and tests/test_serve_upload_bytes.py.
    What: create_lightbox_app(tmp_path) wrapped in a TestClient.
    Test: client.get('/error-copy.js').status_code == 200.
    """
    return TestClient(create_lightbox_app(tmp_path))


class TestSharedErrorCopyModule:
    """GET /error-copy.js serves the one error-copy implementation."""

    def test_error_copy_js_is_served(self, client: TestClient) -> None:
        """The shared module is reachable at its own URL and defines the helper.

        Why: Nine banners across six pages depend on a global installErrorCopy()
             none of them defines. If this route or file goes missing the pages
             do not degrade visibly — the banners simply go back to being
             screenshot-only, which is the failure this whole change exists to
             end. Mirrors the dedicated routes drop-guard.js / native-save.js /
             upload-bytes.js / copy-image.js already have; this project has no
             bundler, so a plain global-scope script served at its own path IS
             the shared-module mechanism.
        What: GET /error-copy.js; assert 200, a JavaScript content type, and the
              installer's declaration.
        Test: status 200, 'javascript' in Content-Type,
              'function installErrorCopy' present.
        """
        resp = client.get("/error-copy.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert "function installErrorCopy" in resp.text

    def test_error_copy_js_is_in_the_static_asset_table(self) -> None:
        """/error-copy.js is a table entry, so the table-wide tests cover it.

        Why: tests/test_lightbox.py walks _STATIC_ASSETS to check every route's
             status, Content-Type, Cache-Control and route-uniqueness. A
             hand-rolled route would serve fine while silently opting out of all
             of that. Registering it in the table is what buys the shared
             coverage.
        What: import _STATIC_ASSETS; assert the entry exists with the same
              no-store JavaScript shape as the other shared modules.
        Test: exactly one entry for '/error-copy.js', serving error-copy.js as
              application/javascript with no-store.
        """
        from xgen.lightbox.app import _STATIC_ASSETS

        entries = [a for a in _STATIC_ASSETS if a.route == "/error-copy.js"]
        assert len(entries) == 1
        asset = entries[0]
        assert asset.filename == "error-copy.js"
        assert asset.media_type == "application/javascript"
        assert asset.html is False
        assert asset.cache_control == "no-store"


class TestBannersBecomeSelectableAndScrollable:
    """The module fixes the two reasons the text is unreachable today."""

    def test_module_forces_text_selection_on_the_banner(self, client: TestClient) -> None:
        """The banner is explicitly made selectable, webkit prefix included.

        Why: WKWebView treats content as unselectable by default unless
             `-webkit-user-select` is set to something other than `none` — the
             prefixed property is load-bearing there, not a vendor-prefix
             formality. style.css already documents and works around exactly
             this on `.meta-prompt`. Without it, "just select the text and copy
             it" is not available to the maintainer in the desktop app at all,
             which is the root of the screenshot habit. The unprefixed property
             is asserted alongside so ordinary browsers keep the same behaviour.
        What: GET /error-copy.js; assert both the prefixed and unprefixed
              user-select assignments ship.
        Test: "webkitUserSelect = 'text'" and "userSelect = 'text'" present.
        """
        body = client.get("/error-copy.js").text
        assert "webkitUserSelect = 'text'" in body
        assert "userSelect = 'text'" in body

    def test_module_makes_a_long_banner_scroll_instead_of_clip(self, client: TestClient) -> None:
        """An over-long message gets a scrollbar rather than being cut off.

        Why: The Improve shell is `height:100vh; overflow:hidden` and
             `.improve-main` is `overflow:hidden` too, so the banner — the last
             child of that fixed-height flex column — is silently CLIPPED once
             the message outgrows the leftover space. No scrollbar appears and
             no indication is given, so a screenshot of the banner is not even a
             screenshot of the whole displayed message. Capping the height and
             turning on overflow-y is what converts invisible truncation into a
             scrollable region.
        What: GET /error-copy.js; assert the max-height cap and the auto
              overflow-y assignment ship.
        Test: 'maxHeight = ERROR_COPY_MAX_HEIGHT' and "overflowY = 'auto'"
              present.
        """
        body = client.get("/error-copy.js").text
        assert "maxHeight = ERROR_COPY_MAX_HEIGHT" in body
        assert "overflowY = 'auto'" in body

    def test_copy_button_visibility_avoids_the_hidden_attribute_trap(
        self, client: TestClient
    ) -> None:
        """The button is shown/hidden via inline display, never via `hidden`.

        Why: This codebase has been bitten repeatedly by an author `display`
             rule beating the UA `[hidden] { display: none }` rule — style.css
             carries a whole `body.improve-page [hidden] { display: none
             !important }` block naming three elements it has already broken.
             The copy button needs an inline `display` to lay itself out, and an
             inline `display` is the highest-priority author rule there is, so
             using `btn.hidden` on it would produce a button that can never be
             hidden. Setting `style.display` directly sidesteps the interaction
             entirely.
        What: GET /error-copy.js; assert the inline display toggle ships and the
              `hidden` property is not used on the button.
        Test: 'btn.style.display' present; 'btn.hidden' absent.
        """
        body = client.get("/error-copy.js").text
        assert "btn.style.display" in body
        assert "btn.hidden" not in body


class TestCopiedPayloadIsRicherThanTheBanner:
    """One click yields more than the pixels — context plus expanded JSON."""

    def test_report_carries_page_url_timestamp_and_user_agent(self, client: TestClient) -> None:
        """The copied text answers "where and when" without being asked.

        Why: A pasted error message on its own repeatedly costs a follow-up
             round-trip: which page, which run, which build. All three are free
             to capture at copy time and worthless to reconstruct afterwards.
             The user agent is what distinguishes the desktop app's WKWebView
             from a Safari/Chrome tab — the single most load-bearing
             environmental fact in this project's bug history, since nearly
             every client-side defect found so far has been WKWebView-specific.
        What: GET /error-copy.js; assert the three context values are read into
              the report.
        Test: 'location.href', 'toISOString()', 'navigator.userAgent' present.
        """
        body = client.get("/error-copy.js").text
        assert "location.href" in body
        assert "toISOString()" in body
        assert "navigator.userAgent" in body

    def test_report_reemits_embedded_json_pretty_printed(self, client: TestClient) -> None:
        """Any JSON inside the message is appended re-indented.

        Why: The payload the maintainer actually needs — `request_diagnostic`
             (content-type, byte counts, form part names) — arrives as a single
             unbroken line of minified JSON embedded mid-sentence in a longer
             message. That is the least readable form it could take and the form
             most likely to be the part a clipped banner drops. Re-emitting it
             indented, as an appendix, is what makes the pasted text usable
             without a JSON formatter, and is the concrete sense in which the
             copied payload is richer than the displayed one.
        What: GET /error-copy.js; assert the extract-and-pretty-print path ships
              and is keyed off a real parse, not a regex guess.
        Test: 'function extractJsonBlocks', 'JSON.parse(', 'JSON.stringify(' with
              ', null, 2)' present.
        """
        body = client.get("/error-copy.js").text
        assert "function extractJsonBlocks" in body
        assert "JSON.parse(" in body
        assert ", null, 2)" in body

    def test_report_copies_the_full_text_not_the_visible_text(self, client: TestClient) -> None:
        """The payload is built from textContent, which a scroll cap cannot cut.

        Why: This is the whole point. `textContent` returns the complete string
             the page set, independent of how much of it the layout chose to
             render — so even if a future stylesheet re-introduces clipping, the
             copied text stays complete. Reading `innerText` instead would
             reintroduce exactly the bug being fixed, because innerText is
             defined in terms of rendered output.
        What: GET /error-copy.js; assert textContent is the source and innerText
              is not used.
        Test: '.textContent' present; 'innerText' absent.
        """
        body = client.get("/error-copy.js").text
        assert ".textContent" in body
        assert "innerText" not in body

    def test_copy_uses_the_async_clipboard_api_and_never_throws(self, client: TestClient) -> None:
        """copyText() reports failure as a value, matching copyImage()'s contract.

        Why: The sibling module copy-image.js established that a clipboard write
             must resolve to a {copied, reason, detail} record and never throw,
             because a rejected promise inside a click handler surfaces as
             nothing at all to the user. Text reuses that mechanism rather than
             inventing a second one: same async Clipboard API, which
             copy-image.js measured as genuinely working inside pywebview's
             WKWebView, and the same never-throw result shape.
        What: GET /error-copy.js; assert the writeText call and the failure
              record ship.
        Test: 'navigator.clipboard.writeText', 'copied: false',
              "reason: 'error'" present.
        """
        body = client.get("/error-copy.js").text
        assert "navigator.clipboard.writeText" in body
        assert "copied: false" in body
        assert "reason: 'error'" in body


class TestModuleInstallsItselfOnEveryBanner:
    """Auto-discovery, so a new banner is covered the day it is added."""

    def test_module_sweeps_every_role_alert_element(self, client: TestClient) -> None:
        """Installation targets `[role="alert"]`, on DOM ready.

        Why: There are nine banners across six pages, three of them on Style
             alone and two on Video. Hand-wiring an install call per banner is
             nine chances to miss one, and guarantees the tenth banner someone
             adds ships without a Copy button. Every existing banner already
             carries `role="alert"` — it is the markup's own declaration that the
             element announces errors — so the accessibility attribute doubles
             as an exact, zero-maintenance selector.
        What: GET /error-copy.js; assert the selector sweep and the DOM-ready
              entry point ship.
        Test: '[role="alert"]', 'querySelectorAll', 'DOMContentLoaded' present.
        """
        body = client.get("/error-copy.js").text
        assert '[role="alert"]' in body
        assert "querySelectorAll" in body
        assert "DOMContentLoaded" in body

    def test_module_syncs_the_button_with_the_banner_visibility(self, client: TestClient) -> None:
        """The button follows the banner's `hidden` state, with no page edits.

        Why: All nine banners are shown and cleared by their page's own
             setError(), each of which sets `el.hidden` and `el.textContent`
             directly. Observing that attribute is what lets one module serve
             every page without editing eight separate setError()
             implementations — the alternative being eight edits that must all
             stay in step forever. A sibling button also survives
             `el.textContent = …`, which a child button would not.
        What: GET /error-copy.js; assert the observer on the hidden attribute
              and the sibling insertion ship.
        Test: 'MutationObserver', "attributeFilter: ['hidden']",
              "insertAdjacentElement('afterend'" present.
        """
        body = client.get("/error-copy.js").text
        assert "MutationObserver" in body
        assert "attributeFilter: ['hidden']" in body
        assert "insertAdjacentElement('afterend'" in body

    def test_module_reports_copy_success_and_failure_on_the_button(
        self, client: TestClient
    ) -> None:
        """Feedback lands on the control the user clicked.

        Why: A clipboard action that says nothing is indistinguishable from one
             that failed, and this one can genuinely fail (a denied permission,
             an engine with no async Clipboard API). The label flash is the
             idiom copy-image.js already established for clipboard buttons in
             this codebase; it is also the only feedback channel available on
             all six pages, since the status lines differ per page and are in
             active use for job progress when an error appears.
        What: GET /error-copy.js; assert both outcomes have a label and that the
              original label is restored on a timer.
        Test: 'Copied ✓', 'Copy failed', 'ERROR_COPY_FLASH_MS', 'setTimeout('
              present.
        """
        body = client.get("/error-copy.js").text
        assert "Copied ✓" in body
        assert "Copy failed" in body
        assert "ERROR_COPY_FLASH_MS" in body
        assert "setTimeout(" in body


class TestErrorPagesLoadTheSharedModule:
    """Every page with an error banner pulls in /error-copy.js before its script."""

    @pytest.mark.parametrize(("page", "script"), ERROR_PAGES)
    def test_page_loads_error_copy_before_its_script(
        self, client: TestClient, page: str, script: str
    ) -> None:
        """The shared module is loaded, and loaded first.

        Why: installErrorCopy() is a plain global — it exists only once
             /error-copy.js has executed. Script order is the load-bearing
             detail here, the same way index.html must load /native-save.js
             before /app.js (see tests/test_lightbox.py). A page that omits the
             tag fails silently: the banner still renders, just without the one
             affordance this change exists to add, which is precisely the kind
             of regression nobody notices until the next debugging session.
        What: GET the page; assert both script srcs appear and the shared one
              comes first in document order.
        Test: '/error-copy.js' index < page-script index.
        """
        resp = client.get(page)
        assert resp.status_code == 200
        assert "/error-copy.js" in resp.text, page
        assert resp.text.index("/error-copy.js") < resp.text.index(script), page


class TestBannerMarkupContract:
    """CONTROL — passes at HEAD too; the markup the auto-install depends on.

    Why: The module finds its banners by `role="alert"` alone. That attribute
         was already on all nine elements for accessibility reasons, so these
         assertions passed before this change and pass after — they are NOT
         evidence the copy feature landed. They are here because auto-discovery
         converts a previously cosmetic accessibility attribute into a
         functional dependency: dropping `role="alert"` from a banner would now
         silently remove its Copy button, and nothing else would complain.
    """

    @pytest.mark.parametrize(("page", "banner_id"), ERROR_BANNERS)
    def test_banner_still_declares_role_alert(
        self, client: TestClient, page: str, banner_id: str
    ) -> None:
        """CONTROL — each banner keeps the attribute the sweep selects on.

        Why: See class docstring. Not a regression guard for the copy feature
             itself.
        What: GET the page; assert the banner's id and role="alert" appear on
              the same element.
        Test: `id="<banner_id>" ... role="alert"` present in the served HTML.
        """
        body = client.get(page).text
        assert f'id="{banner_id}"' in body, page
        marker = body[body.index(f'id="{banner_id}"') :][:120]
        assert 'role="alert"' in marker, f"{page}#{banner_id}"
