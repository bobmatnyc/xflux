"""Tests for the Apply Style page routes (GET /style, GET /style.js).

Why: The Apply Style page is a new no-build client for POST /v1/style/apply
     mounted inside the Lightbox app (create_lightbox_app), mirroring the
     Improve page. These tests verify the two new literal file-read routes
     serve the right content-type and body, that the existing gallery route
     at "/" and the /improve route are unaffected by their addition, and that
     the shared `[hidden]` CSS override still applies to this page's body
     class -- mirroring the style of tests/test_serve_improve.py.
What: Uses FastAPI TestClient(create_lightbox_app(tmp_path)) directly.
Test: pytest tests/test_serve_style.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app


class TestStylePage:
    """GET /style and GET /style.js are served from the Lightbox app."""

    def test_style_returns_html_with_form_marker(self, tmp_path: Path) -> None:
        """Why: The style page must be reachable and contain its control form.
        What: GET /style; assert 200, text/html, and the #style-form marker.
        Test: Assert status 200, Content-Type includes text/html, and
             'id="style-form"' appears in the body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert 'id="style-form"' in resp.text

    def test_style_returns_no_store_cache_header(self, tmp_path: Path) -> None:
        """Why: Mirrors /improve -- assets change between versions/restarts,
             so a stale cached page must never survive a redeploy.
        What: GET /style; assert Cache-Control: no-store.
        Test: Assert the header value.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert resp.headers["cache-control"] == "no-store"

    def test_style_returns_html_with_template_gallery_markers(self, tmp_path: Path) -> None:
        """Why: The template gallery is the centerpiece of this page; losing
             its container/grid ids would silently break style.js's
             loadTemplates()/renderTemplateGrid() DOM lookups.
        What: GET /style; assert the gallery section, grid, and "+ New
              template" button ids are all present.
        Test: Assert 'id="template-gallery"', 'id="template-grid"', and
              'id="new-template-btn"' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'id="template-gallery"' in resp.text
            assert 'id="template-grid"' in resp.text
            assert 'id="new-template-btn"' in resp.text

    def test_style_returns_html_with_viewer_markers(self, tmp_path: Path) -> None:
        """Why: The before/after synced-zoom viewer is reused from the
             Improve page's scaffolding; losing these ids would silently
             break style.js's viewer wiring.
        What: GET /style; assert the compare-viewer container and the
              before/after frame ids are all present.
        Test: Assert 'id="compare-viewer"', 'id="before-frame"', and
              'id="after-frame"' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'id="compare-viewer"' in resp.text
            assert 'id="before-frame"' in resp.text
            assert 'id="after-frame"' in resp.text

    def test_style_returns_html_with_apply_button(self, tmp_path: Path) -> None:
        """Why: The hero "Apply Style" submit button must ship disabled by
             default (no template/source selected on page load yet).
        What: GET /style; assert 'id="submit-btn"' is present and disabled.
        Test: Assert the marker is present and "disabled" appears within its
              opening tag.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'id="submit-btn"' in resp.text
            btn_start = resp.text.index('id="submit-btn"')
            btn_tag = resp.text[btn_start : btn_start + 120]
            assert "disabled" in btn_tag

    def test_style_returns_html_with_target_long_edge_overrides(self, tmp_path: Path) -> None:
        """Why: StyleApplyRequest.target_long_edge and StyleTemplateBody.
             target_long_edge are both real backend fields (256-2048 px,
             default 1024) -- losing either form control would silently drop
             the ability to control render size from the UI.
        What: GET /style; assert both the per-run override input and the
              Template Builder's own target_long_edge input are present.
        Test: Assert 'id="target-long-edge-override"' and
              'id="tpl-target-long-edge"' are both present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'id="target-long-edge-override"' in resp.text
            assert 'id="tpl-target-long-edge"' in resp.text

    def test_style_returns_html_with_template_builder_dialog(self, tmp_path: Path) -> None:
        """Why: The Template Builder <dialog> (create/edit/delete) is a
             required deliverable; losing its markers would silently drop
             the whole authoring UI.
        What: GET /style; assert the dialog, form, name/instruction/model
              fields, and delete button ids are all present.
        Test: Assert 'id="template-builder-dialog"', 'id="tpl-name"',
              'id="tpl-instruction"', 'id="tpl-model"', and
              'id="template-builder-delete"' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'id="template-builder-dialog"' in resp.text
            assert 'id="tpl-name"' in resp.text
            assert 'id="tpl-instruction"' in resp.text
            assert 'id="tpl-model"' in resp.text
            assert 'id="template-builder-delete"' in resp.text

    def test_style_returns_html_with_save_as_button_and_format_menu(self, tmp_path: Path) -> None:
        """Why: style.js's toggleSaveAsMenu()/saveAsFormat() resolve
             '#save-as-btn'/'#save-as-menu' by id, mirroring improve.js.
        What: GET /style; assert both markers are present, the button ships
              disabled, and the menu ships hidden with its three format
              buttons present.
        Test: Assert both ids present, "disabled" in the button's tag,
              "hidden" in the menu's tag, and all three
              'data-format="..."' values present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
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

    def test_style_returns_html_with_progress_overlay_markers(self, tmp_path: Path) -> None:
        """Why: style.js's startStyleOverlay()/setStyleOverlayPercent()/
             finishStyleOverlaySuccess()/hideStyleOverlay() all resolve DOM
             elements by these ids; losing any of them would silently break
             the queued/running progress overlay.
        What: GET /style; assert the overlay container, ring, percent label,
              status label, and elapsed-clock ids are all present.
        Test: Assert 'id="style-overlay"', 'id="style-overlay-ring"',
              'id="style-overlay-percent"', 'id="style-overlay-label"', and
              'id="style-overlay-elapsed"' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'id="style-overlay"' in resp.text
            assert 'id="style-overlay-ring"' in resp.text
            assert 'id="style-overlay-percent"' in resp.text
            assert 'id="style-overlay-label"' in resp.text
            assert 'id="style-overlay-elapsed"' in resp.text

    def test_style_returns_html_with_gallery_crumb(self, tmp_path: Path) -> None:
        """Why: The page must offer a way back to the gallery, plus a brand
             link home to the launcher.
        What: GET /style; assert the Gallery crumb points to "/gallery" and the
             brand links home to "/".
        Test: Assert 'href="/gallery"' and 'href="/"' both appear in the body.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style")
            assert resp.status_code == 200
            assert 'href="/gallery"' in resp.text
            assert 'href="/"' in resp.text

    def test_style_js_returns_javascript(self, tmp_path: Path) -> None:
        """Why: The style page's client logic must be served with the correct
             media type so browsers execute it as a script.
        What: GET /style.js; assert 200, Content-Type: application/javascript,
              and Cache-Control: no-store.
        Test: Assert status 200 and both header values.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style.js")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "application/javascript"
            assert resp.headers["cache-control"] == "no-store"

    def test_style_js_has_template_gallery_and_apply_functions(self, tmp_path: Path) -> None:
        """Why: The page is inert without its JS wiring -- guards against the
             core gallery-load and apply-submit functions being silently
             dropped from the served script.
        What: GET /style.js; assert the key function names appear in the body.
        Test: Assert 'async function loadTemplates', 'function
              renderTemplateGrid', and 'async function submitStyleApply' are
              all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style.js")
            assert resp.status_code == 200
            assert "async function loadTemplates" in resp.text
            assert "function renderTemplateGrid" in resp.text
            assert "async function submitStyleApply" in resp.text

    def test_style_js_has_template_builder_crud_functions(self, tmp_path: Path) -> None:
        """Why: Guards against the Template Builder's create/edit/delete
             wiring being silently dropped from the served script.
        What: GET /style.js; assert the create/edit-open and submit/delete
              handler function names all appear in the body.
        Test: Assert 'async function openTemplateBuilderForCreate',
              'async function openTemplateBuilderForEdit',
              'async function submitTemplateBuilder', and
              'async function deleteTemplateBuilder' are all present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/style.js")
            assert resp.status_code == 200
            assert "async function openTemplateBuilderForCreate" in resp.text
            assert "async function openTemplateBuilderForEdit" in resp.text
            assert "async function submitTemplateBuilder" in resp.text
            assert "async function deleteTemplateBuilder" in resp.text

    def test_gallery_root_unaffected(self, tmp_path: Path) -> None:
        """Why: Adding /style and /style.js must not shadow or otherwise
             change the existing gallery SPA route, now at "/gallery".
        What: GET /gallery; assert 200 and the gallery's own HTML (not the style page).
        Test: Assert status 200, '<html' present, '/app.js' present, and
             '#style-form' absent.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/gallery")
            assert resp.status_code == 200
            assert "<html" in resp.text.lower()
            assert "/app.js" in resp.text
            assert 'id="style-form"' not in resp.text

    def test_improve_route_unaffected(self, tmp_path: Path) -> None:
        """Why: Adding /style and /style.js must not shadow or otherwise
             change the existing /improve route.
        What: GET /improve; assert 200 and the improve page's own form marker.
        Test: Assert status 200 and 'id="improve-form"' present.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            resp = client.get("/improve")
            assert resp.status_code == 200
            assert 'id="improve-form"' in resp.text

    def test_stylesheet_global_hidden_override_covers_style_page(self, tmp_path: Path) -> None:
        """The shared `body.improve-page [hidden]` override also hides
        elements on this page, since <body> carries BOTH classes.

        Why: An author `display` rule beats the UA `[hidden] { display: none }`
             rule (cascade-origin, not specificity) -- this trap has bitten
             several elements across this project already. style.html's
             <body class="improve-page style-page"> deliberately reuses the
             existing `body.improve-page [hidden]` !important override rather
             than duplicating it under a `.style-page` selector -- this test
             guards that both the shared rule AND the class pairing survive.
        What: GET /style.js -- wait, GET /style; assert the body tag carries
             both classes, then GET /style.css; assert the override rule
             itself is present with `display: none !important`.
        Test: Assert 'class="improve-page style-page"' appears in /style's
             body tag, and 'body.improve-page [hidden]' with
             'display: none !important' appears in /style.css.
        """
        app = create_lightbox_app(tmp_path)
        with TestClient(app) as client:
            page = client.get("/style").text
            css = client.get("/style.css").text
        assert 'class="improve-page style-page"' in page
        assert "body.improve-page [hidden]" in css
        marker = css.split("body.improve-page [hidden]", 1)[1].split("}", 1)[0]
        assert "display: none !important" in marker
