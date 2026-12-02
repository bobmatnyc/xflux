"""Tests for two Lightbox UI behaviours: sticky provider/model + full-pane detail.

Why: (1) The Generate page and the Video page's Cloud tab each carry a
     provider + model picker that used to reset to the default on every page
     load. Both now stick per-device via localStorage (the same convention as
     the aspect/resolution keys and theme.js's 'xflux-theme'), with a
     validate-against-the-fetched-options restore so a stale stored name can
     never leave a broken/empty selection. (2) The image detail view
     (.lb-panel) used to float as a bordered, max-width card inside the main
     pane; it now fills the pane edge-to-edge with no inner border/inset,
     while the private-vault window ring (z-index 1000) still draws above it.
What: Uses FastAPI TestClient(create_lightbox_app(tmp_path)) and asserts on
     the served static asset text, mirroring tests/test_serve_vault_border.py.
Test: pytest tests/test_serve_lightbox_ui.py — all tests run offline (no
     models, no network).
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app


def _asset(tmp_path: Path, name: str) -> str:
    app = create_lightbox_app(tmp_path)
    with TestClient(app) as client:
        resp = client.get(f"/{name}")
    assert resp.status_code == 200
    return resp.text


class TestStickyProviderModelGenerate:
    """generate.js persists + restores the provider radios and model select."""

    def test_keys_follow_the_page_scoped_convention(self, tmp_path: Path) -> None:
        """Why: Every sticky preference in the Lightbox uses a page-scoped
             'xflux.<page>.<pref>' localStorage key (aspect/resolution set the
             precedent); the provider/model keys must join that namespace and
             stay distinct from the Video page's.
        What: GET /generate.js; assert both key constants.
        Test: Assert the exact key strings appear.
        """
        body = _asset(tmp_path, "generate.js")
        assert "'xflux.generate.provider'" in body
        assert "'xflux.generate.model.'" in body
        # Never the video page's keys.
        assert "xflux.video.provider" not in body

    def test_model_is_stored_per_provider(self, tmp_path: Path) -> None:
        """Why: A single shared model key would be clobbered on every provider
             switch (the other provider's list can't contain it), losing the
             remembered model for the provider you switch back to.
        What: GET /generate.js; assert the model key is composed with the
             active provider on both the write and the read path.
        Test: Assert prefix+provider composition appears for get and set.
        """
        body = _asset(tmp_path, "generate.js")
        assert "localStorage.setItem(LS_MODEL_KEY_PREFIX + selectedProvider()" in body
        assert "localStorage.getItem(LS_MODEL_KEY_PREFIX + provider)" in body

    def test_restore_validates_against_offered_options(self, tmp_path: Path) -> None:
        """Why: The model list is fetched (GET /v1/models) and changes over
             time. A stored name that is no longer offered must be ignored so
             the selection silently falls back to the default — never an
             empty/broken select.
        What: GET /generate.js; assert the stored model is checked against the
             fetched models before being applied.
        Test: Assert the guarded membership test precedes assignment.
        """
        body = _asset(tmp_path, "generate.js")
        assert "if (stored && models.some(m => m.name === stored)) elModel.value = stored;" in body

    def test_provider_restores_before_models_load(self, tmp_path: Path) -> None:
        """Why: The provider choice drives which model list populates, so it
             must be re-checked BEFORE loadModels() runs populateModels() —
             restoring it after would filter models by the wrong provider.
        What: GET /generate.js; assert init() calls restoreProviderPref()
             ahead of loadModels().
        Test: Assert the call order within the served source.
        """
        body = _asset(tmp_path, "generate.js")
        assert "function restoreProviderPref" in body
        assert body.index("restoreProviderPref();") < body.index("loadModels().then(")


class TestStickyProviderModelVideo:
    """video.js (Cloud tab) persists + restores its provider/model selects."""

    def test_keys_follow_the_page_scoped_convention(self, tmp_path: Path) -> None:
        """Why: Same convention as the Generate page, under the video page's
             own namespace (distinct keys, distinct surfaces).
        What: GET /video.js; assert both key constants.
        Test: Assert the exact key strings appear.
        """
        body = _asset(tmp_path, "video.js")
        assert "'xflux.video.provider'" in body
        assert "'xflux.video.model.'" in body
        assert "xflux.generate.provider" not in body

    def test_restore_validates_against_offered_options(self, tmp_path: Path) -> None:
        """Why: Both selects are populated from GET /v1/video/models; a stored
             provider or model that is no longer served must fall back to the
             default silently.
        What: GET /video.js; assert both restores are guarded by membership in
             the fetched lists.
        Test: Assert provider- and model-restore guards appear.
        """
        body = _asset(tmp_path, "video.js")
        assert "if (stored && providers.includes(stored)) elProvider.value = stored;" in body
        assert "if (stored && models.some(m => m.name === stored)) elModel.value = stored;" in body

    def test_provider_restore_happens_in_populate_providers(self, tmp_path: Path) -> None:
        """Why: loadModels() runs populateProviders() then populateModels(), so
             restoring the provider inside populateProviders() guarantees the
             model list is filtered by the RESTORED provider before the
             per-provider model restore runs (provider first, model second).
        What: GET /video.js; assert the provider restore sits between the two
             populate functions' definitions... i.e. inside populateProviders.
        Test: Assert the getItem(LS_PROVIDER_KEY) read appears inside the
             populateProviders function body.
        """
        body = _asset(tmp_path, "video.js")
        populate_providers = body.split("function populateProviders", 1)[1]
        populate_providers = populate_providers.split("function populateModels", 1)[0]
        assert "localStorage.getItem(LS_PROVIDER_KEY)" in populate_providers


class TestLightboxDetailFullPane:
    """The detail view (.lb-panel) fills the main pane with no inner border."""

    def _panel_rule(self, tmp_path: Path) -> str:
        css = _asset(tmp_path, "style.css")
        return css.split(".lb-panel {", 1)[1].split("}", 1)[0]

    def test_panel_has_no_border_or_card_inset(self, tmp_path: Path) -> None:
        """Why: The detail view used to render as a bordered, rounded,
             max-width card floating inside the pane — the requested change is
             edge-to-edge content with no inside border.
        What: GET /style.css; isolate the .lb-panel declaration block.
        Test: Assert no border/border-radius/box-shadow/max-* remain.
        """
        rule = self._panel_rule(tmp_path)
        assert "border" not in rule  # covers border AND border-radius
        assert "box-shadow" not in rule
        assert "max-width" not in rule
        assert "max-height" not in rule

    def test_panel_fills_the_pane(self, tmp_path: Path) -> None:
        """Why: Removing the card chrome only helps if the panel also grows to
             claim the whole pane in both dimensions.
        What: GET /style.css; isolate the .lb-panel declaration block.
        Test: Assert full-size width/height.
        """
        rule = self._panel_rule(tmp_path)
        assert "width: 100%;" in rule
        assert "height: 100%;" in rule

    def test_image_area_has_no_padding_inset(self, tmp_path: Path) -> None:
        """Why: The image strip carried its own 1rem inset (0.5rem on narrow
             viewports), stopping the image short of the pane edges even with
             the card chrome gone.
        What: GET /style.css; isolate the .lb-image-wrap declaration block.
        Test: Assert no padding declaration remains (anywhere — the old narrow
             -viewport override is gone too).
        """
        css = _asset(tmp_path, "style.css")
        rule = css.split(".lb-image-wrap {", 1)[1].split("}", 1)[0]
        assert "padding" not in rule
        assert ".lb-image-wrap { padding" not in css

    def test_panel_border_removal_is_theme_neutral(self, tmp_path: Path) -> None:
        """Why: The old border used var(--border), which differs per palette;
             the removal must hold in BOTH themes — i.e. no theme-scoped rule
             may reintroduce a .lb-panel border.
        What: GET /style.css; scan every .lb-panel selector occurrence.
        Test: Assert exactly one .lb-panel rule block exists (so no light/dark
             override can diverge).
        """
        css = _asset(tmp_path, "style.css")
        assert css.count(".lb-panel {") == 1

    def test_vault_ring_still_outranks_the_full_pane_detail(self, tmp_path: Path) -> None:
        """Why: The purple private-vault ring (body::after) must stay visible
             around the window while the detail view fills the pane — it only
             does so because its z-index (1000) exceeds the lightbox layer's
             (100). This pins the pairing from the detail view's side (the
             vault suite pins it from the ring's side).
        What: GET /style.css; read both z-index values.
        Test: Assert the gated ring rule survives and sits above .lightbox.
        """
        css = _asset(tmp_path, "style.css")
        ring = css.split(':root[data-vault="unlocked"] body::after', 1)[1].split("}", 1)[0]
        lightbox = css.split(".lightbox {", 1)[1].split("}", 1)[0]

        def z(rule: str) -> int:
            line = next(ln for ln in rule.splitlines() if "z-index" in ln)
            return int(line.split(":", 1)[1].strip().rstrip(";"))

        assert z(ring) > z(lightbox)
