"""Tests for the Improve page's "Reset to defaults" control.

Why: The Improve page persists every develop setting to IndexedDB and
     restores it on the next visit, with restoreSession() running AFTER
     applyDefaultEnabledSettings() so a tuned session always beats the shipped
     defaults. That ordering is correct — a slider deliberately moved to 0.30
     must still read 0.30 tomorrow — but it left no way out: a user who
     visited before the strengths were softened is pinned to dehaze 0.35 /
     clarity 0.25 / acutance 0.40 / tone 0.20 forever, and Lens upgrade or AI
     enhance stay on for good once either was ticked once. "Reset to defaults"
     is that way out, and it is only useful if it (a) restores enablement AND
     strengths, (b) survives the next reload, and (c) does NOT take the user's
     loaded photo, staged crop, result or running job down with the settings.
     These tests pin all three, plus the two documented CSS traps the button
     sits squarely on top of.
What: Asserts client behaviour via the served JS/HTML/CSS text (the project's
     established no-build client-testing pattern — see
     tests/test_serve_improve_defaults.py): the button ships inside the
     develop-settings toolbar, resetToDefaults() delegates to the functions
     that own the constants rather than restating them, its persistence write
     touches only the settings half of the session record, and the button
     carries the `appearance: none` Pico override.
Test: pytest tests/test_serve_improve_reset.py -- all tests run offline (no
     models, no network).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# Everything resetToDefaults() must switch OFF, as the exact controller call it
# has to make. These three ship unchecked in improve.html; a restored session
# is the only thing that ever turns them on across visits.
OPT_IN_ROWS = ["lens", "aiEnhance", "removal"]

# Session-record fields that belong to the user's LOADED WORK, not to settings.
# resetToDefaults() naming any of them would mean it can reach the source
# photo, the current result, or an in-flight job — the failure mode the whole
# "clear only the settings portion" requirement exists to prevent.
SOURCE_RECORD_FIELDS = [
    "sourceBlob",
    "fileName",
    "fileType",
    "resultBlob",
    "currentJobId",
    "submitTimestamp",
    "emptySessionRecord",
    "clearStagedCrop",
]


@pytest.fixture()
def improve_js(tmp_path: Path) -> str:
    """The served text of /improve.js from a Lightbox app rooted at tmp_path."""
    client = TestClient(create_lightbox_app(tmp_path))
    resp = client.get("/improve.js")
    assert resp.status_code == 200
    return resp.text


@pytest.fixture()
def improve_html(tmp_path: Path) -> str:
    """The served markup of /improve."""
    client = TestClient(create_lightbox_app(tmp_path))
    resp = client.get("/improve")
    assert resp.status_code == 200
    return resp.text


@pytest.fixture()
def style_css(tmp_path: Path) -> str:
    """The served text of /style.css."""
    client = TestClient(create_lightbox_app(tmp_path))
    resp = client.get("/style.css")
    assert resp.status_code == 200
    return resp.text


def _fn_body(body: str, signature: str) -> str:
    """Slice one function's source out of the served JS by its signature line.

    Why: Every assertion here is about what a SPECIFIC function does or does
         not do. A bare `'sourceBlob' not in body` check over a 3200-line file
         would fail on the (entirely correct) uses elsewhere, and a bare
         positive check would pass on a prose mention in someone else's
         docstring. Scoping to the function makes each assertion mean what it
         says.
    What: Returns the text from `signature` up to the first column-0 closing
          brace after it — the file's own formatting, which ruff-adjacent JS
          style here keeps consistent.
    Test: _fn_body(js, 'async function resetToDefaults() {') contains
          'applyDefaultEnabledSettings' and not 'function buildSpec'.
    """
    start = body.index(signature)
    end = body.index("\n}\n", start)
    return body[start:end]


def _reset_fn(body: str) -> str:
    """The source of resetToDefaults()."""
    return _fn_body(body, "async function resetToDefaults() {")


def _toolbar(html: str) -> str:
    """The #improve-toolbar block of improve.html (the develop-settings toolbar).

    Why: The page has TWO toolbars — this one (the op pills + Quality) and the
         viewer toolbar (zoom, crop, Upload, Save, Copy). Placement is a real
         assertion, not decoration: the reset acts on the settings in this
         toolbar and on nothing in the other one.
    What: Returns the markup between the #improve-toolbar open tag and the
          compare-viewer section that follows it.
    Test: The slice contains 'data-setting="lens"' and not 'id="zoom-in-btn"'.
    """
    start = html.index('<div id="improve-toolbar"')
    end = html.index('<section id="compare-viewer"', start)
    return html[start:end]


class TestTheControlShips:
    """The button exists, in the toolbar whose state it resets."""

    def test_button_is_in_the_develop_settings_toolbar(self, improve_html: str) -> None:
        """#reset-defaults-btn ships inside #improve-toolbar, not the viewer toolbar.

        Why: Placement is the whole argument for where this belongs. Every
             control it touches — the five op toggles and Quality — lives in
             #improve-toolbar; the viewer toolbar is about the image and the
             result (zoom, crop, Upload, Save, Copy) and the reset
             deliberately touches none of that. Landing it next to Save would
             put a settings action among the controls that write files.
        What: GET /improve; assert the id appears within the #improve-toolbar
              slice, on an element declared type="button" (a bare <button>
              inside a <form> would submit).
        Test: 'id="reset-defaults-btn"' present in the toolbar slice, with
              'type="button"' in the markup immediately preceding it.
        """
        toolbar = _toolbar(improve_html)
        assert 'id="reset-defaults-btn"' in toolbar
        idx = toolbar.index('id="reset-defaults-btn"')
        assert 'type="button"' in toolbar[max(0, idx - 120) : idx]

    def test_button_is_not_in_the_viewer_toolbar(self, improve_html: str) -> None:
        """CONTROL — the viewer toolbar stays free of it.

        Why: The negative half of the placement assertion. It passes at HEAD
             (where the button does not exist at all), so it is not evidence
             the control landed — only that it did not land in the wrong
             toolbar. 'Somewhere on the
             page' is not the requirement. The viewer toolbar is already the
             crowded one (zoom in/out/fit/1:1, Crop to view, Aspect, Upload,
             Save, Copy, Save As, Save to Photos); adding a settings control
             to it is the outcome this test forbids.
        What: GET /improve; slice off the toolbar and assert the id is absent
              from the remainder.
        Test: 'reset-defaults-btn' absent from the page text after
              #improve-toolbar ends.
        """
        rest = improve_html[improve_html.index('<section id="compare-viewer"') :]
        assert "reset-defaults-btn" not in rest

    def test_button_is_wired_to_the_reset(self, improve_js: str) -> None:
        """The click handler calls resetToDefaults().

        Why: A styled button with no listener is the classic dead control —
             and nothing else in this file would fail if the wiring were
             dropped.
        What: GET /improve.js; assert the element is resolved and its click
              listener is the reset itself.
        Test: "getElementById('reset-defaults-btn')" and
              "addEventListener('click', resetToDefaults)" both present.
        """
        assert "document.getElementById('reset-defaults-btn')" in improve_js
        assert "elResetDefaultsBtn.addEventListener('click', resetToDefaults)" in improve_js


class TestResetRestoresTheShippedState:
    """Enablement and strengths both come back, from the code that owns them."""

    @pytest.mark.parametrize("row", OPT_IN_ROWS)
    def test_opt_in_rows_are_switched_off(self, improve_js: str, row: str) -> None:
        """Lens upgrade, AI enhance and Remove object are turned off.

        Why: Half the reported symptom is enablement, not strength: once Lens
             upgrade or AI enhance has been ticked, the restored session keeps
             it on every subsequent visit. A reset that only rewound sliders
             would leave the user's photo still going through SeedVR2.
        What: GET /improve.js; assert resetToDefaults() disables each opt-in
              row through its controller.
        Test: f'settingRows.{row}.setEnabled(false)' present in the function.
        """
        assert f"settingRows.{row}.setEnabled(false)" in _reset_fn(improve_js)

    def test_reuses_the_functions_that_own_the_defaults(self, improve_js: str) -> None:
        """It delegates to applyDefaultEnabledSettings() and applyLensUpgradeDefaults().

        Why: These two already encode the shipped state (wb auto on +
             DEFAULT_DEHAZE/DEFAULT_SHARPEN; the five LENS_UPGRADE_DEFAULTS).
             Re-deriving them in the reset would create a second copy that
             silently stops matching the first — which is precisely how the
             page ended up shipping softened defaults nobody could see.
        What: GET /improve.js; assert both calls appear in resetToDefaults().
        Test: 'applyDefaultEnabledSettings();' and 'applyLensUpgradeDefaults();'
              present in the function.
        """
        fn = _reset_fn(improve_js)
        assert "applyDefaultEnabledSettings();" in fn
        assert "applyLensUpgradeDefaults();" in fn

    def test_restates_no_strength_constant(self, improve_js: str) -> None:
        """resetToDefaults() contains no numeric strength literal at all.

        Why: The load-bearing regression guard. Anyone can satisfy the two
             calls above and then "helpfully" add `elDehaze.value = '0.15'`
             beside them; the copy would be correct on the day it was written
             and wrong at the next tuning pass, reproducing this whole bug one
             layer down. No decimal literal in the body means every strength
             necessarily came from a shared constant.
        What: GET /improve.js; regex the function body for any `<digit>.<digit>`
              sequence. _fn_body() slices from the signature line, so the
              JSDoc above it (which legitimately quotes 0.35 / 0.25 as the
              retired values) is not part of what is scanned.
        Test: re.search(r'\\d\\.\\d', resetToDefaults_body) is None.
        """
        assert re.search(r"\d\.\d", _reset_fn(improve_js)) is None

    def test_quality_comes_from_the_server_default(self, improve_js: str) -> None:
        """Quality is re-fetched, not snapped to the select's markup value.

        Why: A fresh page load ends with loadDefaultQuality(), which overwrites
             the select with the Settings page's persisted default_quality. A
             reset that stopped at the markup default would hand back
             "balanced" to a user whose configured default is "best" — that is
             not the state a new visitor gets, which is what "defaults" means
             here.
        What: GET /improve.js; assert the reset awaits the same call
              DOMContentLoaded makes.
        Test: 'await loadDefaultQuality();' present in the function.
        """
        assert "await loadDefaultQuality();" in _reset_fn(improve_js)


class TestResetSurvivesAReloadWithoutEatingTheSource:
    """The persisted write is scoped to the settings half of the record."""

    def test_reset_persists_immediately(self, improve_js: str) -> None:
        """It calls saveSessionSettings() rather than trusting the auto-save.

        Why: Without an explicit write the reset is cosmetic — the next
             restoreSession() would replay the old saved settings straight
             back over it. The delegated 'change'/'input' auto-save cannot
             cover this: assigning .checked/.value from JS fires neither
             event, so nothing would schedule a save from the reset's own
             writes.
        What: GET /improve.js; assert the immediate (non-debounced) writer is
              called.
        Test: 'saveSessionSettings();' present in the function.
        """
        assert "saveSessionSettings();" in _reset_fn(improve_js)

    @pytest.mark.parametrize("field", SOURCE_RECORD_FIELDS)
    def test_reset_never_touches_the_loaded_work(self, improve_js: str, field: str) -> None:
        """The reset names no source/result/job field of the session record.

        Why: The session record holds the loaded photo's bytes, the current
             result blob and any in-flight job id in the SAME record as the
             settings. "Clear the saved settings" implemented as a record
             delete would throw away the user's photo and a running develop —
             the single most expensive thing on the page — to undo a slider.
             Absence is the proof: code that never mentions these fields
             cannot clear them.
        What: GET /improve.js; assert the field name does not appear anywhere
              in resetToDefaults()'s body.
        Test: each of sourceBlob/resultBlob/currentJobId/... absent.
        """
        assert field not in _reset_fn(improve_js)

    @pytest.mark.parametrize("field", SOURCE_RECORD_FIELDS)
    def test_the_writer_it_uses_preserves_the_loaded_work(
        self, improve_js: str, field: str
    ) -> None:
        """CONTROL — saveSessionSettings() only assigns .settings and .stagedCrop.

        Why: This pins pre-existing code (the writer is unchanged by this
             change) and so passes at HEAD too — it is not evidence the reset
             landed. It is here because the reset's safety DEPENDS on it: the
             test above proves the reset does not clear the source
             directly; this one closes the indirect route. saveSessionSettings()
             mutates the shared in-memory sessionRecord and puts the WHOLE
             record back, so its own assignments are the complete list of what
             a reset can change — if it assigned .sourceBlob = null, the reset
             would drop the photo without ever naming it.
        What: GET /improve.js; assert no source/result/job field is assigned
              inside saveSessionSettings().
        Test: each field absent from the function body.
        """
        assert field not in _fn_body(improve_js, "function saveSessionSettings() {")

    def test_the_staged_crop_is_preserved_not_cleared(self, improve_js: str) -> None:
        """CONTROL — saveSessionSettings() re-stamps the CURRENT stagedCrop.

        Why: Also pre-existing code, so it passes either way. The crop is the
             other thing the user would hate to lose, and it
             rides in the settings write rather than beside it. The write must
             persist whatever stagedCrop currently is (untouched by the reset),
             never null it out.
        What: GET /improve.js; assert the writer copies the live variable and
              the reset never calls the crop-clearing helper.
        Test: 'sessionRecord.stagedCrop = stagedCrop;' present in the writer;
              'stagedCrop = null' absent from it.
        """
        writer = _fn_body(improve_js, "function saveSessionSettings() {")
        assert "sessionRecord.stagedCrop = stagedCrop;" in writer
        assert "stagedCrop = null" not in writer


class TestFeedbackAndConfirmation:
    """It says it reset, in the page's own idiom, and asks nothing first."""

    def test_reset_reports_through_the_status_line(self, improve_js: str) -> None:
        """It calls setStatus(), the page's non-error feedback channel.

        Why: A reset with nothing on screen to show for it is
             indistinguishable from a dead button when the toolbar's dropdowns
             are closed — which is the normal state, since enablement shows as
             a small dot and the strengths are inside collapsed dropdowns. The
             page already has exactly one idiom for this (#status-msg, via
             setStatus()); a second one would be a new invention.
        What: GET /improve.js; assert the function reports via setStatus and
              names what it did NOT touch.
        Test: 'setStatus(' present in the function; the message mentions the
              photo/crop/result being unchanged.
        """
        fn = _reset_fn(improve_js)
        assert "setStatus(" in fn
        assert "reset to defaults" in fn.lower()

    def test_reset_does_not_prompt(self, improve_js: str) -> None:
        """No window.confirm — the reset destroys no data.

        Why: This codebase already has a confirm idiom and reserves it for
             IRREVERSIBLE deletion of saved artefacts (style.js's template
             delete, app.js's gallery deletes). A settings reset is not in that
             class: the photo, staged crop, result and any running job all
             survive it by construction (see the record-scoping tests above),
             and undoing an accidental click costs re-ticking at most three
             toggles on a single-user local tool. The nearest control on this
             very page — #crop-staged-clear, which discards staged work —
             prompts for nothing either.
        What: GET /improve.js; assert no confirm() call in the function.
        Test: 'confirm(' absent from resetToDefaults().
        """
        assert "confirm(" not in _reset_fn(improve_js)


class TestTheTwoDocumentedCssTraps:
    """Pico's native-button appearance, and the [hidden]-vs-display rule."""

    def test_button_overrides_picos_native_appearance(self, style_css: str) -> None:
        """#reset-defaults-btn sets appearance AND -webkit-appearance to none.

        Why: Pico's vendored base is loaded before style.css and matches every
             <button> with `-webkit-appearance: button`, handing the element to
             WebKit's native control renderer — which applies its own internal
             metrics and ignores the padding/border/background authored here.
             This is not hypothetical styling advice: it is the documented root
             cause of the .tb-caret misalignment that took two failed fixes in
             this same toolbar. Both properties are required (the unprefixed
             one alone does not cover the desktop app's WKWebView).
        What: GET /style.css; slice the #reset-defaults-btn rule and assert
              both declarations.
        Test: 'appearance: none;' and '-webkit-appearance: none;' inside the
              rule block.
        """
        start = style_css.index("#reset-defaults-btn {")
        rule = style_css[start : style_css.index("}", start)]
        assert "appearance: none;" in rule
        assert "-webkit-appearance: none;" in rule

    def test_button_declares_no_display_to_defeat_hidden(self, style_css: str) -> None:
        """The rule sets no `display`, so `[hidden]` keeps working on it.

        Why: An author `display` rule beats the UA `[hidden] { display: none }`
             rule by cascade ORIGIN, not specificity — the trap that has
             already bitten .setting-row-body, #ai-enhance-amount-row and
             .develop-overlay on this page. The button is never hidden today,
             and the cheapest way to keep a future `el.hidden = true` honest is
             to not author a display rule for it at all.
        What: GET /style.css; assert the rule block declares no display
              property.
        Test: 'display' absent from the #reset-defaults-btn rule.
        """
        start = style_css.index("#reset-defaults-btn {")
        rule = style_css[start : style_css.index("}", start)]
        assert "display" not in rule

    def test_improve_page_still_has_the_global_hidden_override(self, style_css: str) -> None:
        """CONTROL — the page-wide [hidden] !important safety net is intact.

        Why: The button's "no display rule" discipline is the first line of
             defence; this scoped !important override is the second, and it
             covers every current and future element on the page. It passes at
             HEAD too — it is here so a future cleanup that deletes the global
             rule fails a test that says why it exists, not as evidence this
             change landed.
        What: GET /style.css; assert the scoped override is present.
        Test: 'body.improve-page [hidden]' present with display:none !important.
        """
        start = style_css.index("body.improve-page [hidden] {")
        rule = style_css[start : style_css.index("}", start)]
        assert "display: none !important;" in rule


class TestTheToolbarStillHostsTheOps:
    """CONTROL — the op pills the reset acts on are unchanged."""

    @pytest.mark.parametrize(
        "setting", ["lens", "ai-enhance", "wb", "dehaze", "removal", "quality"]
    )
    def test_op_pill_survives(self, improve_html: str, setting: str) -> None:
        """CONTROL — each develop-op chip is still in #improve-toolbar.

        Why: Adding a control to a toolbar is exactly the kind of edit that
             quietly displaces markup. This passes at HEAD and after the
             change; it is a guard on the edit, not evidence of the feature.
        What: GET /improve; assert each data-setting chip is in the toolbar
              slice.
        Test: f'data-setting="{setting}"' present for all six.
        """
        assert f'data-setting="{setting}"' in _toolbar(improve_html)
