/**
 * Shared "copy image to the clipboard" helper for the Improve and Gallery pages.
 *
 * Why: Unlike Save — where pywebview's embedded WKWebView is genuinely broken
 *      (`<a download>` navigates the whole app window, which is why Save routes
 *      through the native bridge in native-save.js) — the async Clipboard API
 *      DOES work inside the desktop shell, so there is no native counterpart
 *      here and none is needed. Measured in a real pywebview window against a
 *      http://127.0.0.1 origin (WebKit 605.1.15 / macOS 26.5):
 *      `navigator.clipboard.write` and `ClipboardItem` both exist,
 *      `ClipboardItem.supports('image/png')` is true, and a write performed with
 *      user activation lands `public.png` + `public.tiff` on the general
 *      NSPasteboard. One implementation therefore serves both surfaces.
 *
 *      Two WebKit behaviours dictate the shape of this file, and both are
 *      silent-data-loss traps rather than errors:
 *
 *      1. `ClipboardItem.supports('image/jpeg')` is FALSE, and a write of a
 *         JPEG-typed item RESOLVES anyway while leaving nothing pasteable
 *         behind — the pasteboard ends up holding only
 *         `com.apple.WebKit.custom-pasteboard-data`, with no `public.png` and no
 *         `public.tiff`, so Cmd-V into Preview/Pages/Photos yields nothing. A
 *         resolved promise is therefore NOT evidence the copy worked. Everything
 *         is normalised to real PNG bytes (toPngBlob) so the one format WebKit
 *         actually honours is the only one ever handed over.
 *      2. A clipboard write needs transient user activation. `ClipboardItem`
 *         must be constructed SYNCHRONOUSLY in the click's own turn, with a
 *         PROMISE for the bytes — awaiting the bytes first and only then
 *         building the item spends the activation. copyImage() therefore takes a
 *         Promise<Blob>, never a Blob, and callers must invoke it without
 *         awaiting anything beforehand.
 *
 *      Loaded as a plain global-scope `<script>` (like drop-guard.js /
 *      native-save.js / upload-bytes.js) before each page's own script, since
 *      this project has no bundler and no ES-module loading for page scripts.
 * What: canCopyImages() feature-detects the API pair. copyImage(blobPromise,
 *       name) constructs the ClipboardItem synchronously, normalises the bytes
 *       to PNG, writes, and resolves to a {copied, reason, detail, bytes} record
 *       — it NEVER throws and never reports success it cannot substantiate.
 *       describeCopyBytes() renders the byte count for a user-facing message,
 *       flagging anything over COPY_LARGE_BYTES so a multi-second, hundreds-of-MB
 *       copy is never silent. Callers own the presentation (setStatus/setError on
 *       Improve; a button-label flash + window.alert() on the gallery).
 * Test: tests/test_serve_copy_image.py asserts the served module and both
 *       callers' wiring. The WebKit behaviours above are not reachable from any
 *       JS test runner here; they were established empirically against a real
 *       pywebview WKWebView — see docs/desktop.md.
 */

'use strict';

/**
 * Byte count above which a copy is called out as large in the user-facing
 * message rather than reported as a bare success.
 *
 * Why: Measured against a real WKWebView, a 55.8 MB source PNG took 2538 ms to
 *      write and left ~132 MB resident on the general pasteboard (61.4 MB
 *      `public.png` plus a 70.6 MB `public.tiff` flavour WebKit materialises
 *      eagerly) — a ~2.4x amplification that persists until the next copy. On a
 *      machine that also holds a multi-GB MLX model, and in an app that will
 *      hard-exit on an RSS ceiling (see memory_guard.py), that is worth saying
 *      out loud. It is deliberately NOT a refusal and deliberately NOT a
 *      downscale: refusing makes the feature unreliable, and silently shrinking
 *      an image the user asked to copy at full resolution is invisible damage
 *      they would only discover after pasting. 32 MB sits above every ordinary
 *      xgen output (a 1152x1536 PNG is ~2-4 MB) and below the pathological
 *      RAW-derived case.
 */
const COPY_LARGE_BYTES = 32 * 1024 * 1024;

/** True when this engine can put an image on the clipboard at all. */
function canCopyImages() {
  return Boolean(
    typeof ClipboardItem === 'function' &&
      navigator.clipboard &&
      typeof navigator.clipboard.write === 'function'
  );
}

/**
 * Render `bytes` for a user-facing message, e.g. "2.4 MB" or "54.2 MB, large".
 *
 * Over COPY_LARGE_BYTES the ", large" suffix is appended so the cost of the copy
 * (see that constant's Why note) shows up in the success message the caller
 * displays, instead of the user simply noticing the app went quiet for a while.
 */
function describeCopyBytes(bytes) {
  if (!bytes) return '';
  const mb = bytes / (1024 * 1024);
  const size = mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
  return bytes > COPY_LARGE_BYTES ? `${size}, large` : size;
}

/**
 * Re-encode `blob` to real PNG bytes, or pass it through when it already is one.
 *
 * Why: WebKit only honours `image/png` on the clipboard (see this file's header,
 *      trap 1) — a JPEG or WebP handed over under its own type produces a
 *      resolved promise and an empty paste. The gallery serves .jpg/.jpeg/.webp
 *      alongside .png (see _IMAGE_EXTENSIONS in lightbox/app.py), so a
 *      normalisation step is mandatory, not defensive.
 * What: PNG input is returned untouched (no decode, no re-encode — the common
 *       case for xgen's own output). Anything else is drawn to a canvas at its
 *       natural size and re-encoded via canvas.toBlob('image/png'), which
 *       measured ~118 ms for a 1600x1200 JPEG. Rejects with a plain-language
 *       Error if the image cannot be decoded, or if toBlob yields null — the
 *       signal that the canvas exceeded the engine's maximum backing-store size,
 *       which must surface as a failure rather than an empty clipboard.
 */
function toPngBlob(blob) {
  if (blob.type === 'image/png') return Promise.resolve(blob);
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.getContext('2d').drawImage(img, 0, 0);
      canvas.toBlob(png => {
        URL.revokeObjectURL(url);
        if (png) resolve(png);
        else reject(new Error('This image is too large for the clipboard to re-encode.'));
      }, 'image/png');
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not decode this ${blob.type || 'image'} to copy it.`));
    };
    img.src = url;
  });
}

/**
 * Put the image produced by `blobPromise` on the system clipboard as PNG.
 *
 * MUST be called synchronously from a click handler with nothing awaited first —
 * `blobPromise` is the caller's un-awaited fetch/blob chain, so the
 * ClipboardItem is constructed inside the gesture's own turn (see this file's
 * header, trap 2). Passing an already-awaited Blob defeats that and can fail
 * with NotAllowedError.
 *
 * Resolves to {copied, reason, detail, bytes} and never throws:
 *   {copied: true, bytes}                    — real PNG bytes are on the clipboard
 *   {copied: false, reason: 'unsupported'}   — no Clipboard image API in this engine
 *   {copied: false, reason: 'error', detail} — fetch/decode/permission failure
 */
async function copyImage(blobPromise, name) {
  if (!canCopyImages()) {
    return { copied: false, reason: 'unsupported' };
  }
  // Recorded from inside the promise chain so the caller can report the real
  // size without this function awaiting anything before ClipboardItem exists.
  let bytes = 0;
  const pngPromise = Promise.resolve(blobPromise)
    .then(toPngBlob)
    .then(png => {
      bytes = png.size;
      return png;
    });
  try {
    // Constructed here, synchronously, while the user gesture is still live.
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': pngPromise })]);
  } catch (err) {
    return {
      copied: false,
      reason: 'error',
      detail: `${err.message || err.name || 'unknown error'}`,
      bytes,
    };
  }
  return { copied: true, bytes, name };
}
