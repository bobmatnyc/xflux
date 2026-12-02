/**
 * Shared upload-buffering helper for every page that POSTs a FormData upload.
 *
 * Why: #113. The WKWebView desktop shell (`xflux app`) intermittently POSTed a
 *      body-less request for a FormData that demonstrably held both parts — the
 *      captured diagnostic showed a correct
 *      `multipart/form-data; boundary=----WebKitFormBoundary…` header with
 *      `Content-Length: 0` and zero bytes received, losing even the plain
 *      `spec` STRING. A FormData carrying a File cannot be flattened to an
 *      in-memory body by WebKit, so it is attached as a single-use, file-backed
 *      upload stream instead; every way that stream can come up empty — the
 *      backing file became unreadable behind a File object still reporting its
 *      original name/size/type, or the stream could not be replayed when the
 *      network layer re-sent the request — reaches the server as exactly this
 *      body-less POST, and reaches the user as a 422 blaming a field the client
 *      did send. The hazard is not specific to one page: Improve (/v1/develop),
 *      Style (/v1/style/apply), Video Extend (/v1/video/extend) and Generate
 *      img2img (/v1/generate) all build the same File-carrying FormData. This
 *      file is the ONE implementation all four share — loaded as a plain
 *      global-scope `<script>` (like drop-guard.js/native-save.js) before each
 *      page's own script, since this project has no bundler and no ES-module
 *      loading for its page scripts.
 * What: readFileForUpload(file) awaits file.arrayBuffer() and returns a Blob
 *       over that buffer, carrying the file's media type across. Throws an
 *       Error whose message names the file and what to do about it when the
 *       read rejects, or when it yields a byte count that is zero or disagrees
 *       with the size the File reported — both mean the backing store is gone
 *       or changed since it was chosen. Callers append the returned Blob with
 *       the ORIGINAL FILENAME as FormData.append()'s third argument: the server
 *       derives the upload's extension (and therefore whether to run the RAW
 *       decoder) from the part's filename — see _safe_upload_suffix in
 *       xgen/api/deps.py — and a Blob appended without it arrives as "blob".
 * Test: tests/test_serve_upload_bytes.py (the module + every caller page), plus
 *       tests/test_serve_improve.py::TestImprovePage::
 *       test_improve_js_buffers_upload_bytes_before_posting and
 *       test_improve_js_names_an_unreadable_source_file.
 */

'use strict';

/**
 * Read a source File's bytes and return an equivalent memory-backed Blob.
 *
 * See the file header for why this exists. Throws (never returns a partial
 * result) so callers can surface the message in their own error UI.
 */
async function readFileForUpload(file) {
  const unreadable =
    `macOS could not read ${file.name} — it may be on a disconnected volume, ` +
    'not yet downloaded from iCloud, or moved since you chose it. ' +
    'Re-select the file and try again.';
  let buffer;
  try {
    buffer = await file.arrayBuffer();
  } catch (err) {
    throw new Error(`${unreadable} (${err.name || 'read error'}: ${err.message})`);
  }
  if (buffer.byteLength === 0 || buffer.byteLength !== file.size) {
    throw new Error(`${unreadable} (read ${buffer.byteLength} of ${file.size} bytes)`);
  }
  return new Blob([buffer], { type: file.type || 'application/octet-stream' });
}
