/**
 * Shared "copy this error banner" helper for every Lightbox page.
 *
 * Why: Debugging this app has been running on SCREENSHOTS of the red banner,
 *      and that is lossy in three independent ways — all of them the banner's
 *      own fault, and all of them fixed here:
 *
 *      1. THE TEXT CANNOT BE SELECTED. WKWebView (the desktop app's renderer)
 *         treats content as unselectable unless `-webkit-user-select` is
 *         explicitly set to something other than `none` — style.css already
 *         documents and works around exactly this on `.meta-prompt`. So
 *         "just drag over it and press Cmd-C" is not an option inside the app,
 *         which is what makes a screenshot the path of least resistance.
 *      2. THE TEXT IS CLIPPED. The Improve shell is `height:100vh;
 *         overflow:hidden` and `.improve-main` is `overflow:hidden` too (see
 *         style.css, "Improve page"), so the banner — the last child of that
 *         fixed-height flex column — is silently cut off once the message
 *         outgrows the leftover space. No scrollbar, no ellipsis, no hint. A
 *         photograph of the banner is therefore not even a photograph of the
 *         whole DISPLAYED message, let alone the whole message.
 *      3. THE INTERESTING PART IS UNREADABLE ANYWAY. The develop submit path
 *         interpolates the server's entire 422 body — `{"detail": …,
 *         "request_diagnostic": {…}}` from xgen/api/diagnostics.py, carrying
 *         content-type, byte counts and form part names — plus a client-side
 *         `sent keys=[…] file=…/…B/… buffered=…B` descriptor, as one unbroken
 *         line of minified JSON embedded mid-sentence.
 *
 *      The clipboard mechanism is deliberately the one copy-image.js already
 *      established: the async Clipboard API, which that module measured as
 *      genuinely working inside pywebview's WKWebView (no native bridge, unlike
 *      Save — see native-save.js), returning a {copied, reason, detail} record
 *      that never throws. Text is the easy half of that API: writeText() takes a
 *      plain string, so the ClipboardItem-must-be-built-in-the-gesture's-own-turn
 *      constraint that shapes copy-image.js does not apply — the whole payload is
 *      assembled synchronously before the write.
 * What: Auto-installs on every `[role="alert"]` element at DOM ready. Per banner
 *       it makes the text selectable, caps the height and turns on overflow-y so
 *       a long message scrolls instead of being clipped, and inserts a sibling
 *       "Copy details" button that appears and disappears with the banner.
 *       Clicking it copies buildErrorReport(): the FULL `textContent` (never the
 *       rendered text, so a layout cap can never shorten it) plus page URL,
 *       timestamp and user agent, plus every embedded JSON object re-emitted
 *       pretty-printed as an appendix.
 *
 *       Auto-discovery rather than a per-banner install call is the point:
 *       there are nine banners across six pages — three on Style alone, two on
 *       Video — each shown by its page's own setError() writing `el.hidden` and
 *       `el.textContent` directly. Sweeping `role="alert"` covers all nine
 *       without editing eight separate setError() implementations, and covers
 *       the tenth banner someone adds without them having to know this module
 *       exists.
 *
 *       Loaded as a plain global-scope `<script>` (like drop-guard.js /
 *       native-save.js / upload-bytes.js / copy-image.js) before each page's own
 *       script, since this project has no bundler and no ES-module loading for
 *       page scripts.
 * Test: tests/test_serve_error_copy.py asserts the served module and every
 *       page's script tag. The clipboard write and WKWebView's selection
 *       behaviour are not reachable from any JS test runner here; the selection
 *       trap was established empirically against a real pywebview WKWebView —
 *       see style.css's `.meta-prompt` note and docs/desktop.md.
 */

'use strict';

/** How long the copy button shows its outcome before restoring its label, in ms. */
const ERROR_COPY_FLASH_MS = 2000;

/**
 * Height cap above which a banner scrolls rather than growing.
 *
 * Sized to be irrelevant to ordinary one-line errors and to kick in only for the
 * multi-hundred-character diagnostic messages that trigger the clipping described
 * in this file's header. Large enough that the cap itself is not a new way to
 * hide text — and it never can be, since the copy payload is built from
 * `textContent`, which no layout can shorten.
 */
const ERROR_COPY_MAX_HEIGHT = '40vh';

/** Resting label of the per-banner copy button. */
const ERROR_COPY_LABEL = 'Copy details';

/** True when this engine can put text on the clipboard at all. */
function canCopyText() {
  return Boolean(navigator.clipboard && typeof navigator.clipboard.writeText === 'function');
}

/**
 * Put `text` on the system clipboard.
 *
 * Resolves to {copied, reason, detail} and never throws — same contract as
 * copyImage() in copy-image.js, and for the same reason: a rejected promise
 * inside a click handler surfaces as nothing at all to the user, so a failed
 * copy would be indistinguishable from a successful one.
 */
async function copyText(text) {
  if (!canCopyText()) {
    return { copied: false, reason: 'unsupported' };
  }
  try {
    await navigator.clipboard.writeText(text);
  } catch (err) {
    return { copied: false, reason: 'error', detail: `${err.message || err.name || 'unknown'}` };
  }
  return { copied: true };
}

/**
 * Return every syntactically valid JSON object embedded in `text`, pretty-printed.
 *
 * Why: The payload worth having — `request_diagnostic` — arrives minified and
 *      inline, which is both the least readable form and the form a reader is
 *      most likely to skim past. Re-emitting it indented is the concrete sense
 *      in which the copied text is richer than the displayed text.
 * What: Walks the string for `{`, tracks brace depth while skipping over string
 *       literals and their escapes (so a `}` inside `"detail"` cannot close the
 *       object early), and offers each balanced candidate to JSON.parse. Parsing
 *       — not a regex — is the test: anything that does not round-trip is prose
 *       that merely contains braces and is skipped. Scanning resumes after a
 *       matched object so nested objects are reported once, as part of their
 *       parent, rather than repeatedly.
 */
function extractJsonBlocks(text) {
  const blocks = [];
  let i = 0;
  while (i < text.length) {
    if (text[i] !== '{') { i += 1; continue; }
    let depth = 0;
    let inString = false;
    let escaped = false;
    let end = -1;
    for (let j = i; j < text.length; j += 1) {
      const ch = text[j];
      if (escaped) { escaped = false; continue; }
      if (ch === '\\') { escaped = true; continue; }
      if (ch === '"') { inString = !inString; continue; }
      if (inString) continue;
      if (ch === '{') depth += 1;
      else if (ch === '}') {
        depth -= 1;
        if (depth === 0) { end = j; break; }
      }
    }
    if (end === -1) break;
    const candidate = text.slice(i, end + 1);
    try {
      blocks.push(JSON.stringify(JSON.parse(candidate), null, 2));
      i = end + 1;
    } catch (_err) {
      i += 1;
    }
  }
  return blocks;
}

/**
 * Build the text a copy click puts on the clipboard.
 *
 * Deliberately richer than the banner: the message alone has repeatedly cost a
 * follow-up round-trip for context that is free to capture here and impossible
 * to reconstruct later. The user agent earns its line because it is what
 * distinguishes the desktop app's WKWebView from an ordinary browser tab — very
 * nearly every client-side defect in this project's history has been
 * WKWebView-specific (see native-save.js, copy-image.js, upload-bytes.js).
 */
function buildErrorReport(message) {
  const lines = [
    'xflux error report',
    `page:  ${location.href}`,
    `time:  ${new Date().toISOString()}`,
    `agent: ${navigator.userAgent}`,
    '',
    'message:',
    message,
  ];
  const blocks = extractJsonBlocks(message);
  blocks.forEach((block, n) => {
    lines.push('', blocks.length > 1 ? `json[${n}]:` : 'json:', block);
  });
  return lines.join('\n');
}

/**
 * Make one error banner readable, selectable and copyable in a single click.
 *
 * Why: Each of the three assignments below undoes one of the three losses listed
 *      in this file's header, and the button undoes the need for a screenshot at
 *      all. The button is a SIBLING, inserted after the banner, because every
 *      page's setError() assigns `el.textContent` — a child button would be
 *      destroyed by the next error it is meant to help with.
 * What: Applies the selection/scroll fixes, inserts the button, and mirrors the
 *       banner's `hidden` attribute onto the button via a MutationObserver so no
 *       page's setError() needs to know this module exists. Returns the button,
 *       or null when the engine cannot copy text (in which case the selection
 *       and scroll fixes still apply — a dead control would be worse than none,
 *       and manual selection remains a real fallback).
 */
function installErrorCopy(el) {
  if (!el || el.dataset.errorCopyInstalled) return null;
  el.dataset.errorCopyInstalled = '1';

  // (1) WKWebView needs the prefixed property explicitly set to something other
  //     than `none` before any of this text can be selected by hand at all.
  el.style.webkitUserSelect = 'text';
  el.style.userSelect = 'text';
  el.style.cursor = 'text';
  // (2) Convert the fixed-height container's invisible clipping into a
  //     scrollable region. See ERROR_COPY_MAX_HEIGHT.
  el.style.maxHeight = ERROR_COPY_MAX_HEIGHT;
  el.style.overflowY = 'auto';

  if (!canCopyText()) return null;

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'error-copy-btn';
  btn.textContent = ERROR_COPY_LABEL;
  btn.title = 'Copy the full error text, page, time and expanded JSON to the clipboard';
  btn.setAttribute('aria-label', 'Copy the full error details to the clipboard');
  // Inline, theme-aware styling: this project has no bundler and no per-page
  // stylesheet hook for a control that six pages share. `display` is set here
  // rather than via the `hidden` property on purpose — an inline `display` is
  // the highest-priority author rule there is and would defeat the UA's
  // `[hidden] { display: none }`, the exact trap style.css already carries a
  // `body.improve-page [hidden] { display: none !important }` block for.
  btn.style.cssText = [
    'display: none',
    'margin: 0.35rem auto 0',
    'padding: 0.2rem 0.7rem',
    'font: inherit',
    'font-size: 0.8rem',
    'line-height: 1.6',
    'color: var(--danger-text)',
    'background: var(--bg3)',
    'border: 1px solid var(--border)',
    'border-radius: var(--radius-sm, 4px)',
    'cursor: pointer',
    'appearance: none',
    '-webkit-appearance: none',
  ].join('; ');

  let flashTimer = null;
  btn.addEventListener('click', async () => {
    // textContent, never the rendered text: it is the complete string the page
    // set, independent of how much of it the layout chose to show.
    const report = buildErrorReport(el.textContent.trim());
    const result = await copyText(report);
    if (flashTimer) clearTimeout(flashTimer);
    btn.textContent = result.copied
      ? `Copied ✓ (${report.length} chars)`
      : `Copy failed: ${result.detail || result.reason}`;
    flashTimer = setTimeout(() => {
      btn.textContent = ERROR_COPY_LABEL;
      flashTimer = null;
    }, ERROR_COPY_FLASH_MS);
  });

  el.insertAdjacentElement('afterend', btn);

  const sync = () => { btn.style.display = el.hidden ? 'none' : 'block'; };
  sync();
  new MutationObserver(sync).observe(el, { attributes: true, attributeFilter: ['hidden'] });

  return btn;
}

/**
 * Install on every error banner under `root` (default: the whole document).
 *
 * `role="alert"` is the markup's own declaration that an element announces
 * errors, and all nine banners across the six pages already carry it — so the
 * accessibility attribute doubles as an exact, zero-maintenance selector. Safe
 * to call more than once; installErrorCopy() is idempotent per element.
 */
function installErrorCopyAll(root) {
  const scope = root || document;
  return Array.from(scope.querySelectorAll('[role="alert"]')).map(installErrorCopy).filter(Boolean)
    .length;
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', () => installErrorCopyAll());
} else {
  installErrorCopyAll();
}
