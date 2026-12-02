"""Tests for the shared copy-to-clipboard module (/copy-image.js) and its callers.

Why: Copying an image is uniquely prone to failing SILENTLY. Two WebKit
     behaviours, both established empirically against a real pywebview WKWebView
     rather than assumed, make that concrete: a clipboard write of a
     non-PNG-typed image RESOLVES while leaving nothing pasteable on the
     pasteboard, and a write whose ClipboardItem is built after the bytes are
     awaited loses the user activation it needs. Either mistake produces a
     "Copied" message and an empty Cmd-V. These tests pin the two properties
     that prevent it — normalise to PNG, construct the item from a PROMISE — so
     a later refactor toward the more obvious `const blob = await …` shape
     cannot land unnoticed.
What: Asserts client behaviour via the served JS/HTML text (the project's
     established no-build client-testing pattern — see
     tests/test_serve_upload_bytes.py), covering the shared module, its
     registration as a static asset, and both callers' controls and wiring.
Test: pytest tests/test_serve_copy_image.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# (page route, page script route) for both pages that offer a copy control.
COPY_PAGES = [
    ("/improve", "/improve.js"),
    ("/gallery", "/app.js"),
]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """A TestClient over a Lightbox app rooted at an empty tmp_path.

    Why: Every test here only reads static assets, so an empty root suffices —
         mirrors the client fixture in tests/test_serve_upload_bytes.py.
    What: create_lightbox_app(tmp_path) wrapped in a TestClient.
    Test: client.get('/copy-image.js').status_code == 200.
    """
    return TestClient(create_lightbox_app(tmp_path))


class TestSharedCopyImageModule:
    """GET /copy-image.js serves the one clipboard implementation."""

    def test_copy_image_js_is_served(self, client: TestClient) -> None:
        """The shared module is reachable at its own URL and defines its helpers.

        Why: Both callers invoke globals they do not define. If this route or
             file goes missing the pages do not degrade — the Copy control is
             hidden outright (canCopyImages is a ReferenceError at
             DOMContentLoaded), so the feature vanishes with no error anyone
             sees. Mirrors the dedicated routes native-save.js/upload-bytes.js
             already have; this project has no bundler, so a plain global-scope
             script served at its own path IS the shared-module mechanism.
        What: GET /copy-image.js; assert 200, a JavaScript content type, and
              each exported helper's declaration.
        Test: status 200, 'javascript' in Content-Type, and the three helper
              declarations present.
        """
        resp = client.get("/copy-image.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert "function canCopyImages()" in resp.text
        assert "async function copyImage(blobPromise, name)" in resp.text
        assert "function describeCopyBytes(bytes)" in resp.text

    def test_copy_image_js_normalises_every_image_to_png(self, client: TestClient) -> None:
        """Bytes are re-encoded to PNG before they ever reach the clipboard.

        Why: THE silent-failure guard. Measured in a real WKWebView,
             ClipboardItem.supports('image/jpeg') is false and a write of a
             JPEG-typed item still RESOLVES — the pasteboard is left holding only
             com.apple.WebKit.custom-pasteboard-data, with no public.png and no
             public.tiff, so pasting yields nothing while the UI says "Copied".
             The gallery serves .jpg/.jpeg/.webp beside .png (_IMAGE_EXTENSIONS
             in lightbox/app.py), so this path is routinely taken, not
             theoretical.
        What: GET /copy-image.js; assert the PNG passthrough, the canvas
              re-encode, and that image/png is the only type handed to
              ClipboardItem.
        Test: the toPngBlob passthrough test, the canvas toBlob re-encode, and
              the single 'image/png' ClipboardItem key are all present; no
              'image/jpeg' key is constructed.
        """
        body = client.get("/copy-image.js").text
        assert "function toPngBlob(blob)" in body
        assert "if (blob.type === 'image/png') return Promise.resolve(blob);" in body
        assert "canvas.toBlob(png => {" in body
        assert "}, 'image/png');" in body
        assert "new ClipboardItem({ 'image/png': pngPromise })" in body
        assert "'image/jpeg':" not in body

    def test_copy_image_js_builds_the_item_from_a_promise(self, client: TestClient) -> None:
        """The ClipboardItem is constructed from a promise, not an awaited blob.

        Why: The other silent-failure guard. A clipboard write needs transient
             user activation; awaiting the bytes and only then constructing the
             ClipboardItem spends that activation and the write can reject with
             NotAllowedError. The correct shape hands ClipboardItem a PROMISE so
             the item exists inside the click's own turn while the bytes resolve
             later. The negative assertion is the load-bearing one: the natural
             refactor toward `const png = await …; new ClipboardItem({...: png})`
             reads cleaner and is exactly the bug.
        What: GET /copy-image.js; assert copyImage takes a promise parameter,
              chains rather than awaits it, and awaits only the write itself.
        Test: 'const pngPromise = Promise.resolve(blobPromise)' and
              'await navigator.clipboard.write(' present; 'await blobPromise'
              absent.
        """
        body = client.get("/copy-image.js").text
        assert "const pngPromise = Promise.resolve(blobPromise)" in body
        assert "await navigator.clipboard.write(" in body
        assert "await blobPromise" not in body

    def test_copy_image_js_never_throws_and_reports_a_reason(self, client: TestClient) -> None:
        """Every outcome comes back as a result record the caller can present.

        Why: A copy that silently does nothing is the failure this feature must
             avoid, so copyImage() may never leak an exception past a caller's
             `await` (which would abandon a "Copying…" status on screen forever)
             and may never report a bare boolean the caller cannot explain to the
             user. Each failure mode gets a distinguishable reason: 'unsupported'
             for an engine without the API at all, 'error' with a detail for a
             fetch/decode/permission failure.
        What: GET /copy-image.js; assert both failure records and the success
              record ship.
        Test: the 'unsupported' and 'error' result literals and the
              '{ copied: true, bytes, name }' success record are present.
        """
        body = client.get("/copy-image.js").text
        assert "{ copied: false, reason: 'unsupported' }" in body
        assert "reason: 'error'," in body
        assert "return { copied: true, bytes, name };" in body

    def test_copy_image_js_flags_a_large_copy_rather_than_refusing_it(
        self, client: TestClient
    ) -> None:
        """A very large image is copied at full resolution and called out, not blocked.

        Why: Measured against a real WKWebView, a 55.8 MB source PNG took 2538 ms
             and left ~132 MB resident on the pasteboard (61.4 MB public.png plus
             a 70.6 MB public.tiff flavour WebKit materialises eagerly). That is
             worth surfacing on a machine that also holds a multi-GB MLX model —
             but NOT worth refusing (which makes the feature unreliable) and
             emphatically not worth silently downscaling, which would hand back
             a smaller image than the user asked for with no way to notice. The
             threshold therefore drives the MESSAGE only; nothing in this module
             may resize or reject.
        What: GET /copy-image.js; assert the threshold exists and only feeds the
              description, and that no downscale/refusal path was introduced.
        Test: COPY_LARGE_BYTES defined and consulted by describeCopyBytes; the
              ', large' annotation present; no resize/scale/refuse machinery.
        """
        body = client.get("/copy-image.js").text
        assert "const COPY_LARGE_BYTES = 32 * 1024 * 1024;" in body
        assert "bytes > COPY_LARGE_BYTES ? `${size}, large` : size" in body
        # Nothing may shrink the image behind the user's back.
        assert "drawImage(img, 0, 0, " not in body, "a scaled drawImage means a silent downscale"
        assert "too large to copy" not in body, "a refusal path was introduced"

    def test_copy_image_js_is_the_only_definition(self, client: TestClient) -> None:
        """copyImage() is defined once, in the shared module only.

        Why: The whole point of extracting it is that a change to the PNG
             normalisation or the promise-shaped construction lands in one place.
             A page that re-declares it shadows the shared global with a stale
             copy, silently and only on that page.
        What: Assert the shared module declares it and neither page's script
              does. The positive half matters: without it this test would pass
              vacuously on a tree where copyImage() exists nowhere at all.
        Test: 'function copyImage' present in /copy-image.js, absent from
              /improve.js and /app.js.
        """
        assert "function copyImage" in client.get("/copy-image.js").text
        for _page, script in COPY_PAGES:
            body = client.get(script).text
            assert "function copyImage" not in body, script


class TestCopyPagesLoadTheSharedModule:
    """Both copy-capable pages pull in /copy-image.js before their own script."""

    @pytest.mark.parametrize(("page", "script"), COPY_PAGES)
    def test_page_loads_copy_image_before_its_script(
        self, client: TestClient, page: str, script: str
    ) -> None:
        """The shared module is loaded, and loaded first.

        Why: canCopyImages() is a plain global — it exists only once
             /copy-image.js has executed, and both pages call it during
             DOMContentLoaded to decide whether to reveal the Copy control. A
             page that omits the tag, or places it after its own script, throws
             ReferenceError before any control is wired. Script order is the
             load-bearing detail, the same way index.html must load
             /native-save.js before /app.js.
        What: GET the page; assert both script srcs appear and the shared one
              comes first in document order.
        Test: '/copy-image.js' index < page-script index.
        """
        resp = client.get(page)
        assert resp.status_code == 200
        assert "/copy-image.js" in resp.text, page
        assert resp.text.index("/copy-image.js") < resp.text.index(script), page


class TestImprovePageCopiesTheAfterPane:
    """/improve exposes a Copy control that can only ever copy the develop result."""

    def test_improve_page_has_a_copy_control_beside_save(self, client: TestClient) -> None:
        """The Copy button ships next to the existing Save controls, disabled.

        Why: The requested placement — Copy belongs with Save/Save As/Save to
             Photos, not somewhere new. It carries `disabled` in the markup so
             that between page load and the first successful develop there is
             nothing to click, which is what makes "never silently copy the
             Before image" true from the very first frame rather than only after
             JS runs.
        What: GET /improve; assert the button and its initial disabled state.
        Test: 'id="copy-result-btn"' present, and the element carries `disabled`.
        """
        body = client.get("/improve").text
        assert 'id="copy-result-btn"' in body
        button = body[body.index('id="copy-result-btn"') :].split(">")[0]
        assert "disabled" in button

    def test_improve_js_copies_the_result_blob_not_the_source(self, client: TestClient) -> None:
        """copyResult() copies the AFTER pane's PNG and nothing else.

        Why: The maintainer's stated contract: Copy means the develop result;
             an empty After pane must disable the control rather than quietly
             hand over the Before image. currentResultBlob is by construction the
             result (set only in fetchResult()/session restore), so copying it —
             and guarding on it — is what encodes that. Copying the PNG
             regardless of the Save As format choice is deliberate: PNG is the
             only image format WebKit will put on the clipboard.
        What: GET /improve.js; assert the guard, the result-blob source, and the
              promise-shaped (non-awaited) hand-off.
        Test: the '!currentResultBlob' guard and
              'copyImage(Promise.resolve(currentResultBlob)' are present; no
              before-image or Save-As-format source is used.
        """
        body = client.get("/improve.js").text
        assert "async function copyResult()" in body
        assert "if (!currentResultBlob) return;" in body
        assert "await copyImage(Promise.resolve(currentResultBlob), filename);" in body
        assert "copyImage(elBeforeImg" not in body

    def test_improve_js_disables_copy_in_lockstep_with_save(self, client: TestClient) -> None:
        """Copy is enabled/disabled everywhere Save is, so it tracks the After pane.

        Why: "Disabled when the After pane is empty" is only true if EVERY
             transition that clears or restores the result touches the Copy
             button too — a new develop run, a successful fetchResult(), a
             restored session, and a cleared page. Missing one leaves a live
             Copy button pointing at a stale or absent result, which is exactly
             the silent-wrong-image outcome the guard above exists to prevent.
             Counting against #save-result-btn (whose enablement already encodes
             "a result is showing") is what keeps the two from drifting apart.
        What: GET /improve.js; assert the Copy button's disabled-toggle count
              matches Save's.
        Test: occurrences of 'elCopyResultBtn.disabled' at the four state
              transitions == occurrences of 'elSaveResultBtn.disabled'.
        """
        body = client.get("/improve.js").text
        save_sites = body.count("elSaveResultBtn.disabled = ")
        copy_sites = body.count("elCopyResultBtn.disabled = ")
        assert save_sites == 4, f"expected 4 Save state transitions, found {save_sites}"
        # Copy tracks all four, plus its own busy-toggle pair inside copyResult().
        assert copy_sites == save_sites + 2, (
            f"Copy toggles at {copy_sites} sites, Save at {save_sites}"
        )

    def test_improve_js_reports_both_outcomes_in_the_page_status_area(
        self, client: TestClient
    ) -> None:
        """Success and failure both reach the user through this page's own idiom.

        Why: A copy that silently does nothing is the failure mode to avoid, and
             on a large image the write takes seconds — so the user needs a
             "Copying…" acknowledgement up front, a confirmation naming the size
             after, and a real error when it fails. This page's established pair
             is setStatus()/setError(); anything else (a console log, a bare
             button flash) would be invisible here.
        What: GET /improve.js; assert the pre-status, the size-bearing success
              status, and the error path.
        Test: 'Copying ${filename}…', 'Copied ${filename} to the clipboard' and
              "setError(`Couldn't copy" are all present.
        """
        body = client.get("/improve.js").text
        assert "setStatus(`Copying ${filename}…`);" in body
        assert "Copied ${filename} to the clipboard (${size})." in body
        assert "setError(`Couldn't copy ${filename}:" in body

    def test_improve_js_hides_copy_when_the_engine_cannot(self, client: TestClient) -> None:
        """The control is hidden, not merely broken, on an engine without the API.

        Why: Same treatment #save-photos-btn already gets for a capability that
             may not exist. A visible Copy button that can only ever fail is
             worse than no button, and feature-detecting once at DOMContentLoaded
             (rather than on click) is what keeps the toolbar honest.
        What: GET /improve.js; assert the feature-detected hide and the click
              wiring.
        Test: 'elCopyResultBtn.hidden = !canCopyImages();' and the click listener
              are present.
        """
        body = client.get("/improve.js").text
        assert "elCopyResultBtn.hidden = !canCopyImages();" in body
        assert "elCopyResultBtn.addEventListener('click', copyResult);" in body


class TestGalleryCopiesFullResolution:
    """The gallery's detail view copies the full-resolution file, not the thumbnail."""

    def test_gallery_has_a_copy_control_in_the_detail_view(self, client: TestClient) -> None:
        """Copy sits in the lightbox action row beside Save.

        Why: The detail view is where every other per-image action already lives
             (Save, Save to Photos, Open in…, Move to Trash) and is the only
             place a single image is unambiguously "the current one" — the grid
             has no per-item controls at all, so a thumbnail-hover Copy would
             introduce an interaction pattern this UI does not otherwise have.
        What: GET /gallery; assert the button ships inside the save action row.
        Test: 'id="lb-copy-btn"' present, and it falls between the row's opening
              tag and its close.
        """
        body = client.get("/gallery").text
        assert 'id="lb-copy-btn"' in body
        row = body[body.index('class="lb-save-row"') : body.index('class="lb-delete-row"')]
        assert 'id="lb-copy-btn"' in row, "Copy is not in the lightbox save-action row"

    def test_gallery_copies_the_full_resolution_image_not_the_thumb(
        self, client: TestClient
    ) -> None:
        """The copied bytes come from image_url, never thumb_url.

        Why: The maintainer's stated default — Copy means the full-resolution
             image. thumb_url is a 256 px JPEG the grid already has in hand and
             would be the convenient thing to reach for; pasting it into another
             app would be a silent, unrecoverable downgrade of exactly the
             content the user asked to copy.
        What: GET /app.js; assert the copy path fetches image_url and that the
              thumbnail is not the source.
        Test: 'copyImage(\\n    fetch(img.image_url)' present;
              'copyImage(fetch(img.thumb_url' absent.
        """
        body = client.get("/app.js").text
        assert "async function copyCurrentLightboxImage()" in body
        assert "fetch(img.image_url).then(resp => {" in body
        assert "img.thumb_url" not in body.split("async function copyCurrentLightboxImage()")[1]

    def test_gallery_passes_the_unawaited_fetch_chain(self, client: TestClient) -> None:
        """The blob is handed over as a promise, keeping the user gesture alive.

        Why: The gallery is the caller most likely to be "fixed" into the
             obvious `const resp = await fetch(...); const blob = await
             resp.blob();` shape, because that is what saveCurrentLightboxImage()
             right above it does. For Save that is correct; for Copy it spends
             the user activation the clipboard write needs. A non-OK response is
             turned into a throw INSIDE the chain so it arrives as
             copyImage()'s own error result rather than as an empty clipboard
             write.
        What: GET /app.js; assert the chain is passed un-awaited and the status
              check throws within it.
        Test: 'throw new Error(`could not fetch the image (${resp.status})`)'
              present; no awaited blob precedes the copyImage call.
        """
        body = client.get("/app.js").text
        copy_fn = body.split("async function copyCurrentLightboxImage()")[1].split("\n}")[0]
        assert "throw new Error(`could not fetch the image (${resp.status})`);" in copy_fn
        assert "await fetch(" not in copy_fn, "awaiting the fetch spends the user gesture"

    def test_gallery_reports_both_outcomes(self, client: TestClient) -> None:
        """Success flashes the button; failure alerts — this page's own idiom.

        Why: The gallery has no status line (unlike Improve), so its established
             conventions are a disabled/relabelled button for progress and
             window.alert() for errors — the same pair saveCurrentLightboxImage()
             and deleteCurrentImage() use. Reporting the byte count in the flash
             is what makes a multi-second large copy legible rather than a hang.
        What: GET /app.js; assert the in-progress label, the size-bearing
              confirmation, its restore timer, and the alert path.
        Test: 'Copying…', 'Copied ✓ (${size})', the LB_COPY_FLASH_MS restore and
              the window.alert failure are present.
        """
        body = client.get("/app.js").text
        assert "elLbCopyBtn.textContent = 'Copying…';" in body
        assert "elLbCopyBtn.textContent = size ? `Copied ✓ (${size})` : 'Copied ✓';" in body
        assert "LB_COPY_FLASH_MS" in body
        assert "window.alert(`Couldn't copy ${img.name}:" in body

    def test_gallery_hides_copy_when_the_engine_cannot(self, client: TestClient) -> None:
        """The control is hidden, not merely broken, on an engine without the API.

        Why: Same rationale and same treatment as #lb-save-photos-btn directly
             above it in the wiring block.
        What: GET /app.js; assert the feature-detected hide and the click wiring.
        Test: 'elLbCopyBtn.hidden = !canCopyImages();' and the click listener are
              present.
        """
        body = client.get("/app.js").text
        assert "elLbCopyBtn.hidden = !canCopyImages();" in body
        assert "copyCurrentLightboxImage();" in body


class TestCopyImageIsRegisteredAsAStaticAsset:
    """The new module goes through the _STATIC_ASSETS table, not a bespoke route."""

    def test_copy_image_is_in_the_static_asset_table(self) -> None:
        """/copy-image.js is a table entry, so the table-wide tests cover it.

        Why: tests/test_lightbox.py walks _STATIC_ASSETS to check every route's
             status, Content-Type, Cache-Control and route-uniqueness. A
             hand-rolled route would serve fine while silently opting out of all
             of that. Registering it in the table is what buys the shared
             coverage.
        What: import _STATIC_ASSETS; assert the entry exists with the same
              no-store JavaScript shape as the other shared modules.
        Test: exactly one entry for '/copy-image.js', serving copy-image.js as
              application/javascript with no-store.
        """
        from xgen.lightbox.app import _STATIC_ASSETS

        entries = [a for a in _STATIC_ASSETS if a.route == "/copy-image.js"]
        assert len(entries) == 1
        asset = entries[0]
        assert asset.filename == "copy-image.js"
        assert asset.media_type == "application/javascript"
        assert asset.html is False
        assert asset.cache_control == "no-store"


class TestSaveControlsUnchanged:
    """CONTROL — passes at HEAD too; guards the addition against collateral damage.

    Why: The Copy control is inserted directly among the existing Save controls
         on both pages, and improve.js's disabled-state edits touch the same four
         lines Save uses. This class asserts what must NOT change — that the
         native-save bridge wiring both pages depend on is still intact. It is
         deliberately labelled CONTROL: it passed before this change and passes
         after, and is not evidence that the Copy feature landed.
    """

    def test_native_save_bridge_still_wired_on_both_pages(self, client: TestClient) -> None:
        """CONTROL — the Save / Save-to-Photos native paths are untouched.

        Why: See class docstring. Not a regression guard for the copy feature.
        What: GET both pages and both scripts; assert /native-save.js is still
              loaded and both native entry points are still called.
        Test: the script tag and the two native calls survive on each page.
        """
        for page, script in COPY_PAGES:
            assert "/native-save.js" in client.get(page).text, page
            body = client.get(script).text
            assert "hasNativeSaveApi()" in body, script
            assert "saveToPhotosNative(" in body, script
