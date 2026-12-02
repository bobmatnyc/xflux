"""Tests for the Improve page's shipped default treatment strengths.

Why: The Improve page's "develop with zero interaction" defaults live in the
     CLIENT (src/xgen/lightbox/static/improve.js), not in the server-side
     DevelopSpec — every API/CLI/MCP surface defaults these ops OFF, so
     improve.js is the single source of truth for what a first-time user's
     photo actually gets. A measurement pass on a 2400x1600
     dark-subject-on-bright-sky fixture showed the previous defaults were
     overcooked: dehaze 0.35 destroyed 22% of fine detail and darkened the sky
     by -0.090 luma, and clarity 0.25 was the largest remaining halo/rim
     source (+0.0203 against a +0.0089 source baseline). These tests pin the
     gentler measured values so the treatment cannot silently drift back up.
What: Asserts client behaviour via the served JS text (the project's
     established no-build client-testing pattern — see
     tests/test_serve_upload_bytes.py): GET /improve.js and check the
     DEFAULT_DEHAZE/DEFAULT_SHARPEN constants and the LENS_UPGRADE_DEFAULTS
     literal, both positively (the new values ship) and negatively (the old
     overcooked values are gone).
Test: pytest tests/test_serve_improve_defaults.py -- all tests run offline
     (no models, no network).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# The shipped lens-upgrade strengths, as they must appear in the
# LENS_UPGRADE_DEFAULTS object literal. clarity/acutance/tone were lowered
# (they were the measured rim and micro-contrast sources); defringe and
# vibrance were measured harmless and are unchanged.
LENS_UPGRADE_DEFAULTS = {
    "defringe": "0.2",
    "clarity": "0.1",
    "tone": "0.1",
    "vibrance": "0.1",
    "acutance": "0.2",
}

# Values that must NOT come back — each was measured as a distinct symptom of
# the maintainer's "overcooked" report.
RETIRED_LENS_VALUES = ["clarity: 0.25", "acutance: 0.4", "tone: 0.2"]


@pytest.fixture()
def improve_js(tmp_path: Path) -> str:
    """The served text of /improve.js from a Lightbox app rooted at tmp_path.

    Why: Every test here only reads a static asset, so an empty root suffices.
    What: TestClient(create_lightbox_app(tmp_path)).get('/improve.js').text.
    Test: The returned string is non-empty and contains 'use strict'.
    """
    client = TestClient(create_lightbox_app(tmp_path))
    resp = client.get("/improve.js")
    assert resp.status_code == 200
    return resp.text


def _lens_defaults_block(body: str) -> str:
    """Slice out the LENS_UPGRADE_DEFAULTS object literal from improve.js text.

    Why: Bare substring checks like `'clarity: 0.1' in body` would also match a
         prose mention in a docstring elsewhere in the 3000-line file. Scoping
         every assertion to the literal itself makes the tests assert the
         SHIPPED value rather than any sentence that happens to quote a number.
    What: Returns the source text between the declaration and its closing brace.
    Test: The returned slice contains 'defringe:' and not 'function'.
    """
    start = body.index("const LENS_UPGRADE_DEFAULTS = {")
    end = body.index("};", start)
    return body[start:end]


class TestDehazeAndSharpenDefaults:
    """DEFAULT_DEHAZE/DEFAULT_SHARPEN are the values applied on a fresh page."""

    def test_dehaze_default_is_gentle(self, improve_js: str) -> None:
        """Dehaze ships at 0.15, not the measured-overcooked 0.35.

        Why: At 0.35 the fixture retained only 78.1% of source fine detail and
             lost 0.090 luma of sky — the maintainer's "slightly smeared fine
             detail" symptom, measured. At 0.15 the same fixture retains 90.6%
             of fine detail for a -0.039 luma sky shift. The negative assertion
             is the load-bearing one: a returning 0.35 undoes the whole change
             no matter how the rest of the file reads.
        What: GET /improve.js; assert the new constant ships and the old one
              does not.
        Test: 'const DEFAULT_DEHAZE = 0.15;' present;
              'const DEFAULT_DEHAZE = 0.35;' absent.
        """
        assert "const DEFAULT_DEHAZE = 0.15;" in improve_js
        assert "const DEFAULT_DEHAZE = 0.35;" not in improve_js

    def test_sharpen_default_is_unchanged(self, improve_js: str) -> None:
        """CONTROL — sharpen stays at 0.2 now that it is luma-only.

        Why: Sharpening was measured clean at every amount once it stopped
             touching chroma (rim flat, grain 100%, chroma exact — see the
             luma-only sharpening fix). It is deliberately NOT part of the
             softening pass, and this test exists so a future "turn everything
             down" sweep has to make that choice explicitly rather than by
             accident. Passes at HEAD too; not evidence the softening landed.
        What: GET /improve.js; assert the sharpen constant is untouched.
        Test: 'const DEFAULT_SHARPEN = 0.2;' present.
        """
        assert "const DEFAULT_SHARPEN = 0.2;" in improve_js


class TestLensUpgradeDefaults:
    """LENS_UPGRADE_DEFAULTS carries the softened per-op strengths."""

    @pytest.mark.parametrize(("name", "value"), sorted(LENS_UPGRADE_DEFAULTS.items()))
    def test_lens_default_strength(self, improve_js: str, name: str, value: str) -> None:
        """Each lens-upgrade op ships at its measured strength.

        Why: These five values are what the "Apply tuned defaults" button and
             the lens row's onEnable hook write into the sliders, so they are
             the treatment a user gets the moment Lens upgrade is switched on
             (and, via restored IndexedDB session state, on every subsequent
             visit). clarity was the largest remaining rim source and acutance
             a strong micro-contrast push stacked on top of sharpen; tone was
             the "amplified colour and contrast" symptom.
        What: GET /improve.js; assert the key/value pair inside the
              LENS_UPGRADE_DEFAULTS literal (not merely somewhere in the file).
        Test: f'{name}: {value},' present in the sliced literal.
        """
        block = _lens_defaults_block(improve_js)
        assert f"{name}: {value}," in block

    @pytest.mark.parametrize("retired", RETIRED_LENS_VALUES)
    def test_retired_lens_strengths_are_gone(self, improve_js: str, retired: str) -> None:
        """The overcooked strengths are absent from the literal.

        Why: A positive assertion alone cannot catch a duplicated or re-added
             key — the literal would still contain the new pair while the JS
             object took the last one. Asserting the old pairs are gone is what
             makes this a real regression guard.
        What: GET /improve.js; assert each retired key/value pair is absent
              from the LENS_UPGRADE_DEFAULTS literal.
        Test: 'clarity: 0.25', 'acutance: 0.4' and 'tone: 0.2' all absent.
        """
        block = _lens_defaults_block(improve_js)
        assert retired not in block


class TestDefaultsDocstringMatchesTheCode:
    """The applyDefaultEnabledSettings() contract text states the shipped values."""

    def test_docstring_quotes_the_new_dehaze_value(self, improve_js: str) -> None:
        """The docstring's stated Test: expectation tracks the constants.

        Why: applyDefaultEnabledSettings()'s docstring spells out what
             buildSpec() should contain after a zero-interaction load. A
             docstring quoting 0.35 while the constant says 0.15 is worse than
             no docstring — it is the first thing a reader trusts, and it is
             the only place the default treatment is described in prose.
        What: GET /improve.js; assert the docstring quotes the shipped value
              and no longer quotes the retired one.
        Test: 'dehaze 0.15' present; 'dehaze 0.35' absent.
        """
        assert "dehaze 0.15" in improve_js
        assert "dehaze 0.35" not in improve_js
