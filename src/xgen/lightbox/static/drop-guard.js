/**
 * Shared drag-and-drop guard for pages with no dropzone of their own.
 *
 * Why: Credits, Help, and Settings load no other JS (they're pure info/
 *      control pages), so without this they'd fall through to the browser/
 *      WKWebView default on a dropped file, which navigates the whole
 *      window to the dropped `file://` — tearing down the app. The gallery
 *      (app.js) and Improve/Style (improve.js/style.js) carry the identical
 *      `dragover`/`drop` `preventDefault()` pair inline, since those pages
 *      also need their own dropzone-specific handlers alongside it; this
 *      file exists so the three non-receiving info/control pages don't each
 *      duplicate the same two lines.
 * What: Swallows every `dragover`/`drop` at the window level. Does nothing
 *       else — no hint, no toast; drops on these pages are simply inert.
 * Test: GET /drop-guard.js -> 200, application/javascript. Dropping a file
 *      anywhere on /credits, /help, or /settings does not navigate the page.
 */

'use strict';

window.addEventListener('dragover', event => event.preventDefault());
window.addEventListener('drop', event => event.preventDefault());
