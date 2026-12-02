"""Tests for the Improve page routes (GET /improve, GET /improve.js).

Why: The Improve page is a new no-build client for POST /v1/develop mounted
     inside the Lightbox app (create_lightbox_app). These tests verify the
     two new literal file-read routes serve the right content-type and body,
     and that the existing gallery route at "/" is unaffected by their
     addition -- mirroring the style of tests/test_lightbox.py, which tests
     create_lightbox_app() directly (no need for the full REST API/JobManager
     stack these routes do not touch).
What: Uses FastAPI TestClient(create_lightbox_app(tmp_path)) directly.
Test: pytest tests/test_serve_improve.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app


class TestImprovePage:
    """GET /improve and GET /improve.js are served from the Lightbox app."""

    def test_improve_returns_html_with_form_marker(self, tmp_path: Path) -> None:
        """Why: The improve page must be reachable and contain its control form.
        What: GET /improve; assert 200, text/html, and the #improve-form marker.
        Test: Assert status 200, Content-Type includes text/html, and
             'id="improve-form"' appears in the body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert 'id="improve-form"' in resp.text

    def test_improve_returns_html_with_quality_selector(self, tmp_path: Path) -> None:
        """The Improve page ships the Fast/Balanced/Best Quality selector.

        Why: xgen.develop.pipeline.QUALITY_PRESETS is only reachable from the
             browser if the selector that feeds buildSpec()'s `quality` field
             is actually served — a regression here would silently strand
             every develop run on whatever quality happens to be resolved
             server-side, with no client-visible control.
        What: GET /improve; assert the selector id and its three option
              values are all present.
        Test: Assert 'id="develop-quality-select"' and each of
             'value="fast"'/'value="balanced"'/'value="best"' appear.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="develop-quality-select"' in resp.text
            assert 'value="fast"' in resp.text
            assert 'value="balanced"' in resp.text
            assert 'value="best"' in resp.text

    def test_improve_returns_html_with_lens_and_viewer_markers(self, tmp_path: Path) -> None:
        """The Improve page ships the lens-upgrade button and the zoom viewer.

        Why: These are the two newest additions to the page (the "Upgrade
             lens" one-click default and the synchronised zoom/pan
             before/after viewer) — a regression here would silently drop
             either feature from what's served.
        What: GET /improve; assert the "Upgrade lens" button id and the
              compare-viewer container id both appear in the body.
        Test: Assert 'id="upgrade-lens-btn"' and 'id="compare-viewer"' are
              both present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="upgrade-lens-btn"' in resp.text
            assert 'id="compare-viewer"' in resp.text

    def test_improve_js_returns_javascript(self, tmp_path: Path) -> None:
        """Why: The improve page's client logic must be served with the correct
             media type so browsers execute it as a script.
        What: GET /improve.js; assert 200 and Content-Type: application/javascript.
        Test: Assert status 200 and Content-Type header value.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve.js")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "application/javascript"

    def test_improve_before_frame_is_the_upload_target(self, tmp_path: Path) -> None:
        """The Before pane is the single drop/paste/click upload target (UX rework).

        Why: The old page had a separate "Source" dropzone panel; it was
             folded into the Before pane of the comparison viewer so the
             viewer sits at the top of the page as the centerpiece. Losing
             the '#before-frame' marker (or the hidden '#source-file' input
             it drives) would silently regress the upload affordance.
        What: GET /improve; assert 'id="before-frame"' and 'id="source-file"'
              both appear, and the old '#dropzone' marker is gone.
        Test: Assert both markers present and 'id="dropzone"' absent.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="before-frame"' in resp.text
            assert 'id="source-file"' in resp.text
            assert 'id="dropzone"' not in resp.text

    def test_improve_develop_is_hero_action_below_toolbar_split_buttons(
        self, tmp_path: Path
    ) -> None:
        """Develop is the hero CTA below the viewer; settings are toolbar split-buttons.

        Why: The toolbar redesign moved every develop op (lens, white
             balance, dehaze/sharpen, generative removal, AI enhance) out of
             the vertical settings-list accordion into a horizontal toolbar
             of split-buttons ABOVE the viewer, each keyed off the same
             '{key}-enable' checkbox and '{key}-row-header'/'{key}-row-body'
             pair as before (buildSpec() and setupSettingRow() are
             presentation-agnostic — only the ids matter). '#submit-btn'
             ("Develop", with the sparkle) now lives in '.develop-bar',
             directly under the viewer. Losing any of these markers would
             regress the toolbar structure, the hero placement, or a
             specific op's checkbox/dropdown wiring that improve.js depends
             on. (The Output row was removed in a later UX pass — see
             test_improve_output_setting_row_is_removed — so it is no longer
             one of the representative rows checked here.)
        What: GET /improve; assert the toolbar container, one representative
              op's checkbox/caret/dropdown ids, and the develop bar are all
              present.
        Test: Assert 'id="improve-toolbar"', 'class="tb-item"',
              'id="lens-enable"', 'id="lens-row-header"',
              'id="lens-row-body"', 'id="dehaze-enable"', and
              'class="develop-bar"' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="improve-toolbar"' in resp.text
            assert 'class="tb-item"' in resp.text
            assert 'id="lens-enable"' in resp.text
            assert 'id="lens-row-header"' in resp.text
            assert 'id="lens-row-body"' in resp.text
            assert 'id="dehaze-enable"' in resp.text
            assert 'class="develop-bar"' in resp.text

    def test_improve_toolbar_split_buttons_have_caret_and_dropdown_markers(
        self, tmp_path: Path
    ) -> None:
        """Each toolbar op is a split-button: a left caret plus a settings dropdown.

        Why: The redesign's core interaction is a caret (left side of each
             split-button) that opens that op's settings dropdown, separate
             from the toggle (a native `<label for>` wrapping the enable
             checkbox) that turns the op on/off. Losing the '.tb-caret' or
             '.tb-dropdown' classes would silently regress that structure
             even if the underlying ids survived.
        What: GET /improve; assert the caret and dropdown classes are
              present, and that a representative dropdown ships `hidden` by
              default (collapsed, matching the pre-existing accordion
              behavior).
        Test: Assert 'class="tb-caret"' and 'class="tb-dropdown"' both
              appear, and the lens dropdown's tag includes `hidden`.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'class="tb-caret"' in resp.text
            assert 'class="tb-dropdown"' in resp.text

            body_start = resp.text.index('id="lens-row-body"')
            body_tag = resp.text[body_start : body_start + 120]
            assert "hidden" in body_tag

    def test_improve_toolbar_includes_quality_control(self, tmp_path: Path) -> None:
        """The Quality selector ships inside the toolbar, not a separate row.

        Why: The redesign folds the Quality selector into the same
             horizontal toolbar as the develop ops (as a plain, non-toggle
             control — it has no on/off state) rather than leaving it in its
             own pre-viewer row.
        What: GET /improve; assert the toolbar container and the quality
              select id both appear, with the select nested after the
              toolbar's opening tag.
        Test: Assert 'id="improve-toolbar"' appears before
              'id="develop-quality-select"' in the response body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            toolbar_pos = resp.text.index('id="improve-toolbar"')
            quality_pos = resp.text.index('id="develop-quality-select"')
            assert toolbar_pos < quality_pos

    def test_improve_output_setting_row_is_removed(self, tmp_path: Path) -> None:
        """The develop "Output" accordion (output_format/jpeg_quality) is gone.

        Why: A later UX pass removed the Output setting-row entirely — format
             is now chosen only at Save As (GET /v1/jobs/{id}/result?format=
             ...), and the develop job itself always uses DevelopSpec's own
             default (PNG). This guards against the row (or its buildSpec()
             wiring) silently reappearing.
        What: GET /improve; assert none of the old row's ids/markers are
              present anywhere in the served HTML.
        Test: Assert 'id="output-enable"', 'id="output-row-header"',
              'id="output-row-body"', 'id="output-format"', and
              'id="jpeg-quality"' are all absent.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="output-enable"' not in resp.text
            assert 'id="output-row-header"' not in resp.text
            assert 'id="output-row-body"' not in resp.text
            assert 'id="output-format"' not in resp.text
            assert 'id="jpeg-quality"' not in resp.text

    def test_improve_returns_html_with_upload_button(self, tmp_path: Path) -> None:
        """The viewer toolbar's explicit Upload button is served.

        Why: The Before pane's click/keyboard-to-upload gesture was removed
             (it collided with the pan-drag gesture); '#upload-btn' is now
             the only click/keyboard path to the file picker. Losing this
             marker would silently drop the upload affordance entirely.
        What: GET /improve; assert 'id="upload-btn"' is present.
        Test: Assert the marker is present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="upload-btn"' in resp.text

    def test_improve_returns_html_with_save_as_button_and_format_menu(self, tmp_path: Path) -> None:
        """The Save As button and its JPEG/PNG/TIFF popover are served.

        Why: improve.js's toggleSaveAsMenu()/saveAsFormat() resolve
             '#save-as-btn' and '#save-as-menu' by id; losing either would
             silently drop the format-choice affordance. The popover must
             ship disabled (button) and hidden (menu) by default — no result
             exists yet on page load.
        What: GET /improve; assert 'id="save-as-btn"' and 'id="save-as-menu"'
              are present, the button ships disabled, and the menu ships
              hidden with its three format buttons present.
        Test: Assert both markers present, "disabled" in the button's tag,
              "hidden" in the menu's tag, and all three
              'data-format="..."' values present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="save-as-btn"' in resp.text
            assert 'id="save-as-menu"' in resp.text

            btn_start = resp.text.index('id="save-as-btn"')
            btn_tag = resp.text[btn_start : btn_start + 320]
            assert "disabled" in btn_tag

            menu_start = resp.text.index('id="save-as-menu"')
            menu_tag = resp.text[menu_start : menu_start + 120]
            assert "hidden" in menu_tag

            assert 'data-format="jpeg"' in resp.text
            assert 'data-format="png"' in resp.text
            assert 'data-format="tiff"' in resp.text

    def test_improve_returns_html_with_save_as_change_folder_item(self, tmp_path: Path) -> None:
        """The "Save to folder…" menu item is served, hidden by default.

        Why: improve.js's chooseSaveDirectory()/updateSaveFolderLabel()
             resolve '#save-as-change-folder' by id — losing it would
             silently drop the folder-picker affordance. It must ship
             `hidden` so browsers without the File System Access API never
             see a dead control (improve.js only un-hides it when
             HAS_DIRECTORY_PICKER is true).
        What: GET /improve; assert 'id="save-as-change-folder"' is present
              and its tag includes the `hidden` attribute.
        Test: Assert the marker is present and "hidden" appears within its
              opening tag.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="save-as-change-folder"' in resp.text
            btn_start = resp.text.index('id="save-as-change-folder"')
            btn_tag = resp.text[btn_start : btn_start + 320]
            assert "hidden" in btn_tag

    def test_improve_returns_html_with_elapsed_clock_element(self, tmp_path: Path) -> None:
        """The progress overlay's live elapsed-clock element is served.

        Why: improve.js's startDevelopOverlay()/tick() resolve
             '#develop-overlay-elapsed' by id to show a live M:SS clock while
             a develop job is queued/running (see the module docstring on why
             this exists — a 1-step faithful enhance can look frozen during
             its silent model load). Losing this marker would silently drop
             the only "still alive" signal during that window.
        What: GET /improve; assert 'id="develop-overlay-elapsed"' is present.
        Test: Assert the marker is present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="develop-overlay-elapsed"' in resp.text

    def test_improve_returns_html_with_ai_enhance_row_markers(self, tmp_path: Path) -> None:
        """The AI enhance accordion row (generative sharpen/detail pass) is served.

        Why: This row wires improve.js's ai_enhance/ai_enhance_instruction
             fields (DevelopSpec's generative dev-kontext detail pass) into
             the form; losing any of its ids would silently drop the
             checkbox/expand-collapse wiring or the instruction field
             buildSpec() reads from.
        What: GET /improve; assert the row's enable checkbox, header,
              collapsible body, and instruction input ids are all present.
        Test: Assert 'id="ai-enhance-enable"', 'id="ai-enhance-row-header"',
              'id="ai-enhance-row-body"', and 'id="ai-enhance-instruction"'
              are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="ai-enhance-enable"' in resp.text
            assert 'id="ai-enhance-row-header"' in resp.text
            assert 'id="ai-enhance-row-body"' in resp.text
            assert 'id="ai-enhance-instruction"' in resp.text

    def test_improve_returns_html_with_ai_enhance_mode_selector(self, tmp_path: Path) -> None:
        """The AI enhance mode selector (faithful/creative) is served.

        Why: improve.js's buildSpec() reads the checked radio in the
             "ai-enhance-mode" group (via currentAiEnhanceMode()) to set
             ai_enhance_mode on the DevelopSpec; losing either radio's id
             would silently drop the faithful/creative choice from the page.
             "faithful" (SeedVR2 — genuinely preserves detail while adding
             resolution) is the default; "creative" (img2img re-render) is
             the honest, opt-in alternative that WILL alter fine detail.
        What: GET /improve; assert both mode radio ids are present, the
              faithful radio is present and defaults to checked (matches the
              backend's "faithful" default), and the creative radio is
              present.
        Test: Assert 'id="ai-enhance-mode-faithful"' and
              'id="ai-enhance-mode-creative"' are both present, and that the
              faithful radio's markup includes "checked".
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="ai-enhance-mode-faithful"' in resp.text
            assert 'id="ai-enhance-mode-creative"' in resp.text
            faithful_start = resp.text.index('id="ai-enhance-mode-faithful"')
            faithful_tag = resp.text[faithful_start : faithful_start + 80]
            assert "checked" in faithful_tag

    def test_improve_returns_html_with_faithful_upscale_softness_controls(
        self, tmp_path: Path
    ) -> None:
        """The faithful-mode upscale factor select and Softness slider are served.

        Why: improve.js's buildSpec() reads #ai-enhance-upscale (sent
             verbatim as upscale_resolution) and #ai-enhance-softness (sent
             as softness when > 0) only for "faithful" mode; losing any of
             these ids would silently drop the SeedVR2 controls from the
             page. The faithful field group starts VISIBLE (matches the
             now-default "faithful" mode).
        What: GET /improve; assert the faithful field-group wrapper, the
              upscale select, the softness range input, and its readout
              output element are all present, and the wrapper does NOT
              start hidden.
        Test: Assert 'id="ai-enhance-faithful-fields"',
              'id="ai-enhance-upscale"', 'id="ai-enhance-softness"', and
              'id="ai-enhance-softness-out"' are all present; assert the
              faithful wrapper's tag does NOT include "hidden".
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="ai-enhance-faithful-fields"' in resp.text
            assert 'id="ai-enhance-upscale"' in resp.text
            assert 'id="ai-enhance-softness"' in resp.text
            assert 'id="ai-enhance-softness-out"' in resp.text

            wrapper_start = resp.text.index('id="ai-enhance-faithful-fields"')
            wrapper_tag = resp.text[wrapper_start : wrapper_start + 60]
            assert "hidden" not in wrapper_tag

    def test_improve_returns_html_with_creative_amount_slider_hidden_by_default(
        self, tmp_path: Path
    ) -> None:
        """The creative-mode "Rework amount" slider is served but starts hidden.

        Why: improve.js's buildSpec() reads #ai-enhance-amount's 0-1 "rework
             amount" value and maps it to mflux's image_strength (see
             reworkToImageStrength()) only when mode is "creative"; the
             creative field group (which now wraps this slider) starts
             HIDDEN because "faithful" is the default mode.
        What: GET /improve; assert the creative field-group wrapper, the
              range input (with its min/max/step/default value attributes),
              and the readout output element are all present, and the
              wrapper DOES start hidden.
        Test: Assert 'id="ai-enhance-creative-fields"', 'id="ai-enhance-amount"',
              and 'id="ai-enhance-amount-out"' are all present; assert the
              range input's tag includes min="0", max="1", and value="0.35";
              assert the creative wrapper's tag DOES include "hidden".
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="ai-enhance-creative-fields"' in resp.text
            assert 'id="ai-enhance-amount"' in resp.text
            assert 'id="ai-enhance-amount-out"' in resp.text

            wrapper_start = resp.text.index('id="ai-enhance-creative-fields"')
            wrapper_tag = resp.text[wrapper_start : wrapper_start + 60]
            assert "hidden" in wrapper_tag

            slider_start = resp.text.index('id="ai-enhance-amount"')
            slider_tag = resp.text[slider_start : slider_start + 120]
            assert 'min="0"' in slider_tag
            assert 'max="1"' in slider_tag
            assert 'value="0.35"' in slider_tag

    def test_improve_returns_html_with_develop_overlay_markers(self, tmp_path: Path) -> None:
        """The Grok-style estimated-progress overlay markup is served in the After pane.

        Why: improve.js's startDevelopOverlay()/setDevelopOverlayPercent()/
             finishDevelopOverlaySuccess()/hideDevelopOverlay() all resolve
             DOM elements by these ids; losing any of them would silently
             break the queued/running progress overlay shown while a develop
             job is in flight.
        What: GET /improve; assert the overlay container, backdrop image,
              ring, percent label, and status label ids are all present.
        Test: Assert 'id="develop-overlay"', 'id="develop-overlay-backdrop"',
              'id="develop-overlay-ring"', 'id="develop-overlay-percent"', and
              'id="develop-overlay-label"' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="develop-overlay"' in resp.text
            assert 'id="develop-overlay-backdrop"' in resp.text
            assert 'id="develop-overlay-ring"' in resp.text
            assert 'id="develop-overlay-percent"' in resp.text
            assert 'id="develop-overlay-label"' in resp.text

    def test_improve_returns_html_with_save_result_button(self, tmp_path: Path) -> None:
        """The Save (download) button for the After-pane result is served.

        Why: improve.js's fetchResult()/downloadCurrentResult() resolve
             '#save-result-btn' by id to enable it once a result exists and
             to wire its click handler; losing this marker would silently
             drop the download affordance from the page. It must also ship
             disabled by default (no result exists on page load yet).
        What: GET /improve; assert 'id="save-result-btn"' is present and its
              tag includes the `disabled` attribute.
        Test: Assert the marker is present and "disabled" appears within its
              opening tag.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="save-result-btn"' in resp.text
            btn_start = resp.text.index('id="save-result-btn"')
            btn_tag = resp.text[btn_start : btn_start + 120]
            assert "disabled" in btn_tag

    def test_improve_returns_html_with_save_photos_button(self, tmp_path: Path) -> None:
        """The desktop-only "Save to Photos" button is served, hidden by default.

        Why: improve.js's saveToPhotos() resolves '#save-photos-btn' by id to
             wire its click handler and to reveal it only inside the desktop
             app (hasNativePhotosApi()); losing this marker would silently
             drop the Photos-import affordance. It must ship both `hidden`
             (no window.pywebview in a plain page load) and `disabled` (no
             result exists yet) by default.
        What: GET /improve; assert 'id="save-photos-btn"' is present and its
              tag includes both the `hidden` and `disabled` attributes.
        Test: Assert the marker is present and both attributes appear within
              its opening tag.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="save-photos-btn"' in resp.text
            btn_start = resp.text.index('id="save-photos-btn"')
            btn_end = resp.text.index(">", btn_start)
            btn_tag = resp.text[btn_start:btn_end]
            assert "hidden" in btn_tag
            assert "disabled" in btn_tag

    def test_improve_loads_native_save_js_before_improve_js(self, tmp_path: Path) -> None:
        """The shared native-save bridge must load before improve.js uses it.

        Why: improve.js's saveViaNativeApi()/saveToPhotos() call
             saveImageNative()/saveToPhotosNative()/hasNativePhotosApi(),
             which are only defined once native-save.js has loaded.
        What: GET /improve; assert '/native-save.js' appears before
              '/improve.js' in the served HTML.
        Test: Both script srcs present, in document order.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            native_save_idx = resp.text.index("/native-save.js")
            improve_js_idx = resp.text.index("/improve.js")
            assert native_save_idx < improve_js_idx

    def test_improve_returns_html_with_crop_to_view_button(self, tmp_path: Path) -> None:
        """The "Crop to view" (zoom-to-crop) toolbar button is served.

        Why: improve.js's applyCropToView() resolves '#crop-to-view-btn' by
             id to wire its click handler and to enable/disable it as a
             before-image is loaded/cleared; losing this marker would
             silently drop the zoom-to-crop affordance from the toolbar. It
             must also ship disabled by default (no before image loaded yet
             on page load).
        What: GET /improve; assert 'id="crop-to-view-btn"' is present and its
              tag includes the `disabled` attribute.
        Test: Assert the marker is present and "disabled" appears within its
              opening tag.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="crop-to-view-btn"' in resp.text
            btn_start = resp.text.index('id="crop-to-view-btn"')
            btn_tag = resp.text[btn_start : btn_start + 200]
            assert "disabled" in btn_tag

    def test_improve_crop_setting_row_is_removed(self, tmp_path: Path) -> None:
        """The manual Crop accordion (L/T/R/B inputs + aspect preset select) is gone.

        Why: A later UX pass replaced the manual Crop setting-row with
             "Crop to view" (zoom/pan the Before pane, then click a toolbar
             button) plus a toolbar aspect-ratio constraint select — crop can
             now ONLY be set from the viewer, never by typing pixel
             coordinates. This guards against the old row (or its buildSpec()
             wiring) silently reappearing, mirroring
             test_improve_output_setting_row_is_removed's pattern for the
             earlier Output row removal.
        What: GET /improve; assert none of the old manual-panel ids are
              present anywhere in the served HTML, while the surviving
              "Crop to view" button and the new aspect-ratio select ARE
              present.
        Test: Assert 'id="crop-enable"', 'id="crop-row-header"',
              'id="crop-row-body"', 'id="crop-mode-none"',
              'id="crop-mode-box"', 'id="crop-mode-aspect"',
              'id="crop-box-fields"', 'id="crop-left"', 'id="crop-top"',
              'id="crop-right"', 'id="crop-bottom"', 'id="crop-aspect-field"',
              and 'id="crop-aspect"' (the OLD select, not the new
              "crop-aspect-ratio" one) are all absent; assert
              'id="crop-to-view-btn"' and 'id="crop-aspect-ratio"' are both
              present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="crop-enable"' not in resp.text
            assert 'id="crop-row-header"' not in resp.text
            assert 'id="crop-row-body"' not in resp.text
            assert 'id="crop-mode-none"' not in resp.text
            assert 'id="crop-mode-box"' not in resp.text
            assert 'id="crop-mode-aspect"' not in resp.text
            assert 'id="crop-box-fields"' not in resp.text
            assert 'id="crop-left"' not in resp.text
            assert 'id="crop-top"' not in resp.text
            assert 'id="crop-right"' not in resp.text
            assert 'id="crop-bottom"' not in resp.text
            assert 'id="crop-aspect-field"' not in resp.text
            assert 'id="crop-aspect"' not in resp.text

            assert 'id="crop-to-view-btn"' in resp.text
            assert 'id="crop-aspect-ratio"' in resp.text

    def test_improve_js_has_crop_to_view_handler(self, tmp_path: Path) -> None:
        """The client-side geometry/handler functions behind "Crop to view" ship.

        Why: The button is inert without its JS wiring — this guards against
             the handler (applyCropToView) or the geometry computation it
             depends on (computeCropFromView, which inverts the viewer's
             zoom/pan transform to a source-pixel crop box) being silently
             dropped from the served script.
        What: GET /improve.js; assert both function names appear in the body.
        Test: Assert 'function computeCropFromView' and
              'function applyCropToView' are both present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve.js")
            assert resp.status_code == 200
            assert "function computeCropFromView" in resp.text
            assert "function applyCropToView" in resp.text

    def test_improve_js_buffers_upload_bytes_before_posting(self, tmp_path: Path) -> None:
        """The source file's bytes are read into memory before the FormData is built.

        Why: Issue #113. Appending a File straight into a FormData leaves the
             request body as a single-use, file-backed upload stream, and in
             WKWebView (the `xflux app` shell) that stream intermittently
             produced NOTHING — a correct
             `multipart/form-data; boundary=----WebKitFormBoundary…` header with
             `Content-Length: 0` and zero bytes on the wire, losing even the
             plain `spec` string. Reading the bytes first makes the body an
             ordinary in-memory buffer and moves every possible read failure to
             a place that can throw and be reported. The negative assertion is
             the load-bearing one: if `formData.append('file', file)` ever comes
             back, the buffering has been undone however the rest reads.
        What: GET /improve.js; assert the buffered read is awaited before the
              FormData is built, that the FormData is fed the buffered Blob WITH
              the original filename (the server derives the RAW/raster extension
              from it — see _safe_upload_suffix), and that the raw File is no
              longer appended. readFileForUpload() itself now lives in the shared
              /upload-bytes.js module (Style/Video/Generate carry the identical
              hazard) — its body is asserted in tests/test_serve_upload_bytes.py.
        Test: 'await readFileForUpload(file)' and
              "formData.append('file', fileBytes, file.name)" present;
              "formData.append('file', file)" absent.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve.js")
            assert resp.status_code == 200
            assert "await readFileForUpload(file)" in resp.text
            assert "formData.append('file', fileBytes, file.name)" in resp.text
            assert "formData.append('file', file)" not in resp.text

    def test_improve_js_names_an_unreadable_source_file(self, tmp_path: Path) -> None:
        """An unreadable source fails with an actionable message, not an empty POST.

        Why: The failure modes that leave a File's metadata intact while its
             bytes are gone — a disconnected volume, an iCloud placeholder that
             was never materialised, a file moved after it was chosen — used to
             surface as a server-side "spec Field required", which named the
             wrong thing entirely. The message has to name the FILE and the
             recovery step, because the user is the only one who can perform it.
             The message now comes from the shared /upload-bytes.js module (see
             tests/test_serve_upload_bytes.py for its wording and short-read
             check); what this test guards is that the Improve page still LOADS
             that module and still routes the thrown message into its own error
             banner rather than swallowing it.
        What: GET /improve, assert the shared module is loaded before
              /improve.js; GET /improve.js, assert the read failure is caught
              and handed to setError().
        Test: '/upload-bytes.js' precedes '/improve.js' in the page; 'catch (err)
              { setError(err.message)' path present in the script.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            page = client.get("/improve")
            assert page.status_code == 200
            assert page.text.index("/upload-bytes.js") < page.text.index("/improve.js")

            resp = client.get("/improve.js")
            assert resp.status_code == 200
            assert "fileBytes = await readFileForUpload(file);" in resp.text
            assert "setError(err.message);" in resp.text

    def test_improve_js_has_save_directory_persistence(self, tmp_path: Path) -> None:
        """The Save-to-folder feature-detect guard and its handlers ship.

        Why: The "Save to folder…" menu item (#save-as-change-folder) and
             the plain Save button's silent folder/format reuse are inert
             without this JS — this guards against the feature-detect
             constant, the picker/write handler, or the shared save
             entry-point being silently dropped from the served script. The
             feature-detect guard is what keeps Safari/Firefox on the
             pre-existing `<a download>` fallback instead of throwing on a
             missing `showDirectoryPicker`.
        What: GET /improve.js; assert the feature-detect constant, the
              folder-picker handler, and the shared save function all
              appear in the body.
        Test: Assert "'showDirectoryPicker' in window", "async function
              chooseSaveDirectory", and "async function saveResult" are all
              present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve.js")
            assert resp.status_code == 200
            assert "'showDirectoryPicker' in window" in resp.text
            assert "async function chooseSaveDirectory" in resp.text
            assert "async function saveResult" in resp.text

    def test_favicon_returns_svg(self, tmp_path: Path) -> None:
        """Why: The Improve page's <head> links /favicon.svg for the browser tab
             icon; the route must actually exist and serve valid SVG content.
        What: GET /favicon.svg; assert 200, Content-Type: image/svg+xml, and
              the body contains an <svg> root element.
        Test: Assert status 200, exact Content-Type header, and '<svg' in body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/favicon.svg")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "image/svg+xml"
            assert "<svg" in resp.text

    def test_gallery_root_unaffected(self, tmp_path: Path) -> None:
        """Why: Adding /improve and /improve.js must not shadow or otherwise
             change the existing gallery SPA route, now at "/gallery".
        What: GET /gallery; assert 200 and the gallery's own HTML (not the improve page).
        Test: Assert status 200, '<html' present, and the gallery's script tag
             ('/app.js') is present while the improve page's is not the only one.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/gallery")
            assert resp.status_code == 200
            assert "<html" in resp.text.lower()
            assert "/app.js" in resp.text
            assert 'id="improve-form"' not in resp.text

    def test_stylesheet_hides_develop_overlay_when_hidden(self, tmp_path: Path) -> None:
        """The develop overlay's `[hidden]` state must actually hide it.

        Why: `.develop-overlay` sets `display: flex`, which (as an author rule)
             beats the UA `[hidden] { display: none }` rule. Without an explicit
             `.develop-overlay[hidden] { display: none }` override, the JS
             `overlay.hidden = true` on job completion has no visual effect and
             the overlay stays stuck on "Done" over the result. This guards that
             regression (same cascade trap as .setting-row-body / the sliders).
        What: GET /style.css; assert the `.develop-overlay[hidden]` override is
             present with `display: none`.
        Test: Assert '.develop-overlay[hidden]' and a following 'display: none'
             appear in the served stylesheet.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            css = client.get("/style.css").text
        assert ".develop-overlay[hidden]" in css
        marker = css.split(".develop-overlay[hidden]", 1)[1]
        assert "display: none" in marker.split("}", 1)[0]

    def test_stylesheet_has_global_hidden_override(self, tmp_path: Path) -> None:
        """A single scoped rule hides ANY [hidden] element on the improve page.

        Why: An author `display` rule beats the UA `[hidden] { display: none }`
             rule (cascade-origin, not specificity), so every element the JS
             toggles via `el.hidden` needs an override or it fails to hide. This
             trap has bitten .setting-row-body, #ai-enhance-amount-row, and
             .develop-overlay. A single `body.improve-page [hidden]` rule with
             `!important` kills the whole class for current AND future elements;
             this test guards it so nobody removes it.
        What: GET /style.css; assert the scoped global override is present with
             `display: none !important`.
        Test: Assert 'body.improve-page [hidden]' and 'display: none !important'
             appear together in the served stylesheet.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            css = client.get("/style.css").text
        assert "body.improve-page [hidden]" in css
        marker = css.split("body.improve-page [hidden]", 1)[1].split("}", 1)[0]
        assert "display: none !important" in marker

    def test_improve_js_has_two_phase_interim_swap(self, tmp_path: Path) -> None:
        """The two-phase develop overlay swaps to the deterministic interim result.

        Why: pollJob() must react to GET /v1/jobs/{id}'s interim_available
             flag by swapping the overlay backdrop to the deterministic
             preview (GET /v1/jobs/{id}/result?interim=1) with a lighter
             blur -- losing this wiring would silently regress the two-phase
             overlay back to showing a heavy blur of the original for the
             whole job, even once the deterministic result is ready.
        What: GET /improve.js; assert the swap function is defined, is
              invoked from pollJob when interim_available is truthy, and
              requests the interim result at the correct URL.
        Test: Assert 'async function swapDevelopOverlayToInterim',
              'statusBody.interim_available', 'swapDevelopOverlayToInterim(jobId)',
              and "result?interim=1" are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            js = client.get("/improve.js").text
        assert "async function swapDevelopOverlayToInterim" in js
        assert "statusBody.interim_available" in js
        assert "swapDevelopOverlayToInterim(jobId)" in js
        assert "result?interim=1" in js

    def test_improve_js_resets_after_placeholder_on_submit_failure(self, tmp_path: Path) -> None:
        """Both submitDevelop() failure paths clear the "Developing…" placeholder.

        Why: submitDevelop() sets the After pane's placeholder to "Developing…"
             before posting to /v1/develop. Its two failure branches (a non-2xx
             response and a network error) surfaced the error but never reset
             that text, leaving the pane permanently claiming a job was still
             running -- the four poll/result failure paths already reset it, so
             this was an inconsistency users read as a hung develop.
        What: GET /improve.js; slice out submitDevelop()'s body (up to the
              pollJob definition that follows it) and assert the placeholder
              reset appears once per failure branch alongside the "Developing…"
              set that precedes them.
        Test: Assert the slice contains 'Developing…' once and the reset string
              'Run Develop to see the result' exactly twice.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            js = client.get("/improve.js").text
        assert "async function submitDevelop" in js
        submit_src = js.split("async function submitDevelop", 1)[1].split(
            "async function pollJob", 1
        )[0]
        assert submit_src.count("'Developing…'") == 1
        assert submit_src.count("'Run Develop to see the result'") == 2

    def test_improve_js_reports_what_it_sent_on_submit_failure(self, tmp_path: Path) -> None:
        """submitDevelop() names the FormData keys and file it built on failure.

        Why: Issue #113 -- POST /v1/develop intermittently answered
             "spec Field required" even though submitDevelop() appends `spec`
             unconditionally, and the failure was never reproduced because
             nothing recorded what the CLIENT actually sent. The server now
             reports what it RECEIVED (`request_diagnostic`, see
             xgen/api/diagnostics.py); this is the other half of that pair. It
             must land in the error BANNER, not only the console, because the
             banner is what users screenshot -- a recurrence has to be
             diagnosable from that screenshot with no devtools open.
        What: GET /improve.js; slice out submitDevelop()'s body and assert it
              builds a `sentDescriptor` from the live FormData keys plus the
              file's name/size/type, and interpolates it into BOTH failure
              branches (the non-2xx response and the network-error catch).
        Test: Assert the descriptor is built from formData.keys()/file.size and
              that 'sent ${sentDescriptor}' appears in both failure branches.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            js = client.get("/improve.js").text
        submit_src = js.split("async function submitDevelop", 1)[1].split(
            "async function pollJob", 1
        )[0]
        # Derived from the real FormData/File, never hard-coded -- otherwise it
        # would report the keys we THINK we sent rather than the ones we did.
        assert "Array.from(formData.keys())" in submit_src
        assert "file.size" in submit_src
        # Once in the non-2xx branch, once in the network-error catch.
        assert submit_src.count("sent ${sentDescriptor}") == 2

    def test_style_css_has_interim_backdrop_lighter_blur(self, tmp_path: Path) -> None:
        """The interim backdrop uses a lighter blur than the pre-render guess.

        Why: The whole point of the two-phase overlay is that the interim
             preview reads as "your crop/WB/dehaze result, softly previewed"
             rather than the heavy blur used before any real pixels exist --
             losing this override would make the swap invisible to the user.
        What: GET /style.css; assert '.develop-overlay-backdrop.interim' is
              present and its blur radius is smaller than the base rule's.
        Test: Assert the selector is present and 'blur(6px)' (the lighter
              value) appears within its declaration block.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            css = client.get("/style.css").text
        assert ".develop-overlay-backdrop.interim" in css
        marker = css.split(".develop-overlay-backdrop.interim", 1)[1].split("}", 1)[0]
        assert "blur(6px)" in marker
