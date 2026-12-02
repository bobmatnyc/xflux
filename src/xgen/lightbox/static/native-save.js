/**
 * Shared native-save bridge for pages that run inside the xflux desktop app.
 *
 * Why: pywebview's embedded WKWebView does not honour the HTML `download`
 *      attribute — clicking a `<a download>` link there navigates the whole
 *      app window to the blob URL instead of writing to Downloads (see
 *      xgen.desktop.launcher._DesktopApi's Why note). Both the Improve
 *      result view (improve.js) and the Lightbox gallery/detail view
 *      (app.js) need to save an image without navigating the window, and
 *      both need the desktop-only "Save to Photos" action. This file is the
 *      one implementation shared by both, instead of two copies of the same
 *      bridge-call plumbing — loaded as a plain global-scope `<script>`
 *      (like drop-guard.js) before improve.js/app.js on their respective
 *      pages.
 * What: hasNativeSaveApi()/hasNativePhotosApi() feature-detect
 *       window.pywebview.api.save_image / .save_to_photos — both are only
 *       present inside the desktop app, never in a plain browser tab.
 *       saveImageNative(blob, filename) and saveToPhotosNative(blob,
 *       filename) each convert `blob` to a base64 data URL (the only shape
 *       pywebview's JS↔Python bridge can pass a binary payload as) and call
 *       the matching bridge method, returning its {saved, reason, detail}
 *       result unchanged — or a synthesised {saved:false, reason:'error',
 *       detail:...} if the FileReader/bridge call itself throws. Callers
 *       decide how to surface success/failure (setStatus/setError on
 *       Improve; a button-label flash + window.alert() on the gallery — see
 *       each page's own JS).
 *       hasNativeFolderPickerApi()/chooseOutputDirNative() likewise
 *       feature-detect + wrap window.pywebview.api.choose_output_dir, used by
 *       the Settings page's "Output location" folder picker (settings.js) —
 *       chooseOutputDirNative() returns the chosen absolute path string (or
 *       null on cancel/error) and never throws.
 * Test: Not unit-testable from this file (no real window.pywebview in any
 *       JS test runner here); verified interactively in the built .app — see
 *       docs/desktop.md. The Python side (_DesktopApi.save_image /
 *       save_to_photos) is unit-tested in tests/test_desktop_launcher.py.
 */

'use strict';

/** True only inside the desktop app — window.pywebview.api.save_image exists. */
function hasNativeSaveApi() {
  return Boolean(
    window.pywebview &&
      window.pywebview.api &&
      typeof window.pywebview.api.save_image === 'function'
  );
}

/** True only inside the desktop app — window.pywebview.api.save_to_photos exists. */
function hasNativePhotosApi() {
  return Boolean(
    window.pywebview &&
      window.pywebview.api &&
      typeof window.pywebview.api.save_to_photos === 'function'
  );
}

/** True only inside the desktop app — window.pywebview.api.choose_output_dir exists. */
function hasNativeFolderPickerApi() {
  return Boolean(
    window.pywebview &&
      window.pywebview.api &&
      typeof window.pywebview.api.choose_output_dir === 'function'
  );
}

/**
 * Open the desktop app's native "choose folder" dialog
 * (xgen.desktop.launcher._DesktopApi.choose_output_dir) and return the chosen
 * absolute path string, or null if the user cancelled / the bridge errored.
 * Never throws. The caller (settings.js) POSTs the returned path to
 * PUT /v1/settings so the folder is created + validated server-side.
 */
async function chooseOutputDirNative() {
  try {
    return await window.pywebview.api.choose_output_dir();
  } catch (err) {
    return null;
  }
}

/** Read `blob` as a `data:` URL (base64) — the only shape pywebview's JS↔Python bridge can pass a binary payload as. */
function blobToDataURL(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error || new Error('FileReader failed'));
    reader.readAsDataURL(blob);
  });
}

/**
 * Save `blob` as `filename` via the desktop app's native "Save As…" dialog
 * (xgen.desktop.launcher._DesktopApi.save_image) — never a window-navigating
 * `<a download>`. Returns the bridge's own result dict; never throws.
 */
async function saveImageNative(blob, filename) {
  try {
    const dataUrl = await blobToDataURL(blob);
    return await window.pywebview.api.save_image(dataUrl, filename);
  } catch (err) {
    return { saved: false, reason: 'error', detail: err.message };
  }
}

/**
 * Import `blob` (as `filename`) into the macOS Photos library via the
 * desktop app's native bridge (xgen.desktop.launcher._DesktopApi.
 * save_to_photos). Returns the bridge's own result dict; never throws.
 */
async function saveToPhotosNative(blob, filename) {
  try {
    const dataUrl = await blobToDataURL(blob);
    return await window.pywebview.api.save_to_photos(dataUrl, filename);
  } catch (err) {
    return { saved: false, reason: 'error', detail: err.message };
  }
}
