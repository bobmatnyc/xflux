"""Tests for the shared upload-buffering module (/upload-bytes.js) and its callers.

Why: Issue #113 — a FormData carrying a File cannot be flattened into an
     in-memory body, so WebKit attaches a single-use, file-backed upload stream
     instead; any path where that stream yields nothing at send time produces a
     correct `multipart/form-data; boundary=…` header with `Content-Length: 0`
     and zero bytes, and reaches the user as a 422 blaming a field the client
     did send. The original fix buffered the bytes on the Improve page only;
     Style (/v1/style/apply), Video Extend (/v1/video/extend) and Generate
     img2img (/v1/generate) built the identical File-carrying FormData and
     carried the identical hazard. These tests lock the shared helper AND every
     caller's use of it, so the fix cannot be undone on one page at a time.
What: Asserts client behaviour via the served JS/HTML text (the project's
     established no-build client-testing pattern — see tests/test_serve_improve.py):
     the module is served, defines the helper, and each page loads it before its
     own script and appends the BUFFERED Blob with the original filename rather
     than the raw File.
Test: pytest tests/test_serve_upload_bytes.py -- all tests run offline (no models).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.lightbox import create_lightbox_app

# (page route, page script route) for every page that POSTs a File-carrying
# FormData. Improve is included so the shared-module wiring is checked uniformly;
# its own page-specific assertions live in tests/test_serve_improve.py.
UPLOAD_PAGES = [
    ("/improve", "/improve.js"),
    ("/style", "/style.js"),
    ("/video", "/video.js"),
    ("/generate", "/generate.js"),
]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """A TestClient over a Lightbox app rooted at an empty tmp_path.

    Why: Every test here only reads static assets, so an empty root suffices —
         mirrors the plain (non-context-manager) client fixture in
         tests/test_lightbox.py.
    What: create_lightbox_app(tmp_path) wrapped in a TestClient.
    Test: client.get('/upload-bytes.js').status_code == 200.
    """
    return TestClient(create_lightbox_app(tmp_path))


class TestSharedUploadBytesModule:
    """GET /upload-bytes.js serves the one readFileForUpload() implementation."""

    def test_upload_bytes_js_is_served(self, client: TestClient) -> None:
        """The shared module is reachable at its own URL and defines the helper.

        Why: Every upload page now calls a global readFileForUpload() it does not
             define. If this route or file goes missing the pages do not degrade
             — they throw ReferenceError on submit and no upload works at all.
             Mirrors the dedicated routes drop-guard.js/native-save.js already
             have; this project has no bundler, so a plain global-scope script
             served at its own path IS the shared-module mechanism.
        What: GET /upload-bytes.js; assert 200, a JavaScript content type, and
              the exported helper's declaration.
        Test: status 200, 'javascript' in Content-Type,
              'async function readFileForUpload' present.
        """
        resp = client.get("/upload-bytes.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert "async function readFileForUpload" in resp.text

    def test_upload_bytes_js_reads_and_validates_the_byte_count(self, client: TestClient) -> None:
        """The helper reads the bytes up front and rejects a short/empty read.

        Why: Reading via file.arrayBuffer() is what removes the file-backed
             upload stream from the request entirely — the body becomes a plain
             in-memory buffer. The byte-count check is what converts the silent
             failure into a loud one: a File whose backing store disappeared
             still reports its original name/size/type, so only comparing the
             bytes actually read against the size the File claims can catch it.
        What: GET /upload-bytes.js; assert the arrayBuffer read, the
              zero/short-read check, and the Blob construction all ship.
        Test: 'await file.arrayBuffer()', 'buffer.byteLength === 0',
              'buffer.byteLength !== file.size', 'new Blob([buffer]' present.
        """
        body = client.get("/upload-bytes.js").text
        assert "await file.arrayBuffer()" in body
        assert "buffer.byteLength === 0" in body
        assert "buffer.byteLength !== file.size" in body
        assert "new Blob([buffer]" in body

    def test_upload_bytes_js_names_the_file_and_the_recovery_step(self, client: TestClient) -> None:
        """The thrown message names the file and tells the user what to do.

        Why: The failure modes that leave a File's metadata intact while its
             bytes are gone — a disconnected volume, an iCloud placeholder never
             materialised, a file moved after it was chosen — used to surface as
             a server-side "spec Field required", which named the wrong thing
             entirely. The user is the only one who can perform the recovery, so
             the message must name the FILE and the step.
        What: GET /upload-bytes.js; assert the guidance text ships intact.
        Test: 'macOS could not read ${file.name}', 'disconnected volume',
              'Re-select the file' present.
        """
        body = client.get("/upload-bytes.js").text
        assert "macOS could not read ${file.name}" in body
        assert "disconnected volume" in body
        assert "Re-select the file" in body

    def test_upload_bytes_js_is_the_only_definition(self, client: TestClient) -> None:
        """readFileForUpload() is defined once, in the shared module only.

        Why: The whole point of extracting it is that a future change to the
             read/validation logic lands in one place. A page that re-declares
             it shadows the shared global with a stale copy, silently and only
             on that page — exactly the divergence this refactor removes.
        What: GET each upload page's script; assert none of them declare the
              helper themselves.
        Test: 'function readFileForUpload' absent from /improve.js, /style.js,
              /video.js and /generate.js.
        """
        for _page, script in UPLOAD_PAGES:
            body = client.get(script).text
            assert "function readFileForUpload" not in body, script


class TestUploadPagesLoadTheSharedModule:
    """Every File-uploading page pulls in /upload-bytes.js before its own script."""

    @pytest.mark.parametrize(("page", "script"), UPLOAD_PAGES)
    def test_page_loads_upload_bytes_before_its_script(
        self, client: TestClient, page: str, script: str
    ) -> None:
        """The shared module is loaded, and loaded first.

        Why: readFileForUpload() is a plain global — it exists only once
             /upload-bytes.js has executed. A page that omits the script tag, or
             places it after its own script, throws ReferenceError the first time
             the user presses submit. Script order is the load-bearing detail
             here, the same way index.html must load /native-save.js before
             /app.js (see tests/test_lightbox.py).
        What: GET the page; assert both script srcs appear and the shared one
              comes first in document order.
        Test: '/upload-bytes.js' index < page-script index.
        """
        resp = client.get(page)
        assert resp.status_code == 200
        assert "/upload-bytes.js" in resp.text, page
        assert resp.text.index("/upload-bytes.js") < resp.text.index(script), page


class TestStylePageBuffersUpload:
    """/style.js buffers the source photo before building its FormData."""

    def test_style_js_appends_buffered_blob_with_original_filename(
        self, client: TestClient
    ) -> None:
        """The Style page posts the buffered Blob, not the raw File.

        Why: Issue #113 verbatim, on /v1/style/apply. The negative assertion is
             the load-bearing one: if `formData.append('file', file)` ever comes
             back, the buffering has been undone however the rest reads. The
             filename third argument matters because the server derives the
             upload's extension — and therefore whether to run the RAW decoder —
             from the part's filename (_safe_upload_suffix in xgen/api/deps.py);
             a Blob appended without it arrives as "blob" and loses .CR2/.jpeg.
        What: GET /style.js; assert the awaited buffered read and the
              filename-preserving append ship, and the raw-File append is gone.
        Test: 'await readFileForUpload(file)' and
              "formData.append('file', fileBytes, file.name)" present;
              "formData.append('file', file)" absent.
        """
        body = client.get("/style.js").text
        assert "await readFileForUpload(file)" in body
        assert "formData.append('file', fileBytes, file.name)" in body
        assert "formData.append('file', file)" not in body

    def test_style_js_surfaces_a_read_failure_in_its_error_banner(self, client: TestClient) -> None:
        """A failed read is caught and shown, not swallowed or left to the server.

        Why: readFileForUpload() throws by design so each caller can surface the
             message in its own UI. The Style page's error banner is setError();
             an uncaught throw here would leave the user staring at a form that
             did nothing, which is strictly worse than the 422 this replaces.
        What: GET /style.js; assert the read is wrapped and the caught message
              goes to setError().
        Test: 'fileBytes = await readFileForUpload(file);' and
              'setError(err.message);' present.
        """
        body = client.get("/style.js").text
        assert "fileBytes = await readFileForUpload(file);" in body
        assert "setError(err.message);" in body


class TestVideoPageBuffersUpload:
    """/video.js buffers the source video before building its FormData."""

    def test_video_js_appends_buffered_blob_with_original_filename(
        self, client: TestClient
    ) -> None:
        """The Video Extend page posts the buffered Blob, not the raw File.

        Why: Issue #113 verbatim, on /v1/video/extend. Source videos are the
             largest uploads any page sends and the most likely to live on an
             external volume, so this is the caller most exposed to the
             vanishing-backing-store failure mode. The negative assertion is the
             load-bearing one: a returning `formData.append('file', file)` undoes
             the buffering however the rest reads.
        What: GET /video.js; assert the awaited buffered read and the
              filename-preserving append ship, and the raw-File append is gone.
        Test: 'await readFileForUpload(file)' and
              "formData.append('file', fileBytes, file.name)" present;
              "formData.append('file', file)" absent.
        """
        body = client.get("/video.js").text
        assert "await readFileForUpload(file)" in body
        assert "formData.append('file', fileBytes, file.name)" in body
        assert "formData.append('file', file)" not in body

    def test_video_js_surfaces_a_read_failure_in_its_error_banner(self, client: TestClient) -> None:
        """A failed read is caught and shown in the Extend tab's error banner.

        Why: Same contract as the Style page — readFileForUpload() throws, and
             the caller owns the presentation. video.js runs inside an IIFE with
             its own setError()/setStatus() pair, so this also checks the
             conversion targeted the right scope's helpers.
        What: GET /video.js; assert the read is wrapped and the caught message
              goes to setError().
        Test: 'fileBytes = await readFileForUpload(file);' and
              'setError(err.message);' present.
        """
        body = client.get("/video.js").text
        assert "fileBytes = await readFileForUpload(file);" in body
        assert "setError(err.message);" in body


class TestGeneratePageBuffersUploads:
    """/generate.js buffers EVERY source image before building its FormData."""

    def test_generate_js_buffers_each_source_image(self, client: TestClient) -> None:
        """Each of the up-to-N source images is read before the FormData exists.

        Why: Generate is the only multi-file caller (#108 multi-image cloud
             edits append one `file` part per image). Buffering only the first
             would leave every other part file-backed and the whole request still
             capable of arriving empty — one dead file among several silently
             voids the entire submission. The loop is therefore the behaviour
             under test, not merely the presence of a call.
        What: GET /generate.js; assert the per-file buffering loop over
              sourceFiles ships.
        Test: 'for (const f of sourceFiles)' and 'await readFileForUpload(f)'
              present.
        """
        body = client.get("/generate.js").text
        assert "for (const f of sourceFiles)" in body
        assert "await readFileForUpload(f)" in body

    def test_generate_js_appends_buffered_blobs_with_original_filenames(
        self, client: TestClient
    ) -> None:
        """The FormData is fed buffered Blobs carrying each file's own name.

        Why: The server derives each upload's extension from its part filename
             (_safe_upload_suffix in xgen/api/deps.py), so every buffered part
             must carry its own original name — not one shared name, and not the
             "blob" default. The negative assertion is the load-bearing one: a
             returning `fd.append('file', f)` undoes the buffering for all parts
             at once.
        What: GET /generate.js; assert the buffered append with per-file name
              ships and the raw-File append is gone.
        Test: "fd.append('file', s.bytes, s.name)" present;
              "fd.append('file', f)" absent.
        """
        body = client.get("/generate.js").text
        assert "fd.append('file', s.bytes, s.name)" in body
        assert "fd.append('file', f)" not in body

    def test_generate_js_surfaces_a_read_failure_in_its_error_banner(
        self, client: TestClient
    ) -> None:
        """A failed read on any image is caught and shown before the job starts.

        Why: Same contract as the other callers, with one extra requirement —
             the buffering must run BEFORE setSubmitBusy(true), so an early
             return leaves no busy button or hidden result pane to unwind. The
             thrown message already names the specific file that failed.
        What: GET /generate.js; assert the caught message goes to setError() and
              that the buffering precedes the busy-state toggle in source order.
        Test: 'setError(err.message);' present; 'readFileForUpload(f)' index <
              'setSubmitBusy(true);' index (the CALL — the trailing semicolon
              excludes prose mentions of it in comments).
        """
        body = client.get("/generate.js").text
        assert "setError(err.message);" in body
        assert body.index("readFileForUpload(f)") < body.index("setSubmitBusy(true);")


class TestUploadEndpointsUnchanged:
    """CONTROL — passes at HEAD too; guards the refactor against collateral damage.

    Why: The conversions above rewrite the lines immediately preceding each
         page's fetch(). This class asserts the thing that must NOT change —
         which endpoint each page posts to — so a botched edit that moves or
         mangles the submit path is caught here rather than at runtime. It is
         deliberately labelled CONTROL: it passed before this change and passes
         after, and is not evidence that the buffering fix landed.
    """

    @pytest.mark.parametrize(
        ("script", "endpoint"),
        [
            ("/improve.js", "'/v1/develop'"),
            ("/style.js", "'/v1/style/apply'"),
            ("/video.js", "'/v1/video/extend'"),
            ("/generate.js", "'/v1/generate'"),
        ],
    )
    def test_page_still_posts_to_its_endpoint(
        self, client: TestClient, script: str, endpoint: str
    ) -> None:
        """CONTROL — the page's multipart POST target is untouched by the refactor.

        Why: See class docstring. Not a regression guard for #113.
        What: GET the page script; assert its fetch target string is still there.
        Test: the endpoint literal appears in the served script.
        """
        body = client.get(script).text
        assert endpoint in body, script
