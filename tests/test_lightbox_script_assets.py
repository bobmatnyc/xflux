"""Every `<script src="/…">` a shipped page references must actually be served.

Why: The Lightbox serves static assets from an explicit _STATIC_ASSETS table,
     so adding a shared helper takes TWO edits — the file, and its table entry —
     and the page that references it takes a third. Miss any one and the page
     still loads, the script 404s silently in the console, and the feature it
     carried is simply absent at runtime. Observed live during the /v1/develop
     404 investigation: `/error-copy.js` was referenced by six pages while its
     route answered 404. Nothing in the suite noticed, because every existing
     test asserts the assets it already knows about rather than asking the
     pages what they require.
What: Parses every shipped static/*.html for root-relative script sources and
     asserts each one is served (200, a JavaScript media type, non-empty body).
     Derived from the PAGES, not from _STATIC_ASSETS — a test that reads the
     same table the app reads could never catch a missing entry.
Test: pytest tests/test_lightbox_script_assets.py -- offline, reads only
     static assets from an empty tmp root.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

#: Root-relative script sources only. A page may legitimately carry inline
#: scripts (no src) — those need no route.
_SCRIPT_SRC = re.compile(r"""<script[^>]*\bsrc=["'](/[^"']+)["']""", re.IGNORECASE)

_STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "xgen" / "lightbox" / "static"


def _pages() -> list[Path]:
    """Every shipped HTML page, sorted for a stable parametrisation order."""
    return sorted(_STATIC_DIR.glob("*.html"))


def _referenced_scripts() -> set[tuple[str, str]]:
    """(page name, script route) for every root-relative script the pages load."""
    return {
        (page.name, src)
        for page in _pages()
        for src in _SCRIPT_SRC.findall(page.read_text(encoding="utf-8"))
    }


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    """A TestClient over a Lightbox app rooted at an empty tmp_path."""
    with TestClient(create_lightbox_app(root=tmp_path)) as test_client:
        yield test_client


def test_the_static_directory_actually_contains_pages() -> None:
    """Guard the guard: a glob that matches nothing would pass every test below."""
    assert len(_pages()) >= 5, f"only found {[p.name for p in _pages()]}"


@pytest.mark.parametrize(("page", "src"), sorted(_referenced_scripts()))
def test_every_script_a_page_references_is_served(client: TestClient, page: str, src: str) -> None:
    """The route exists, serves JavaScript, and the file behind it is non-empty.

    Why: All three failures look identical in a browser — a console 404 and a
         feature that quietly does nothing. Asserting the body is non-empty
         also catches a registered route pointing at a placeholder file.
    """
    response = client.get(src)

    assert response.status_code == 200, (
        f"{page} loads {src}, but the Lightbox does not serve it "
        f"({response.status_code}). Add a _StaticAsset entry in "
        f"xgen/lightbox/app.py, or drop the <script> tag."
    )
    assert "javascript" in response.headers["content-type"], response.headers["content-type"]
    assert response.content.strip(), f"{src} is served but empty"
