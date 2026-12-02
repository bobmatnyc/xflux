/**
 * Shared "your output volume is not available" alert for every Lightbox page.
 *
 * Why: The output root is often an EXTERNAL, REMOVABLE volume
 *      (`/Volumes/<name>/...`). When it is not mounted, nothing can be written —
 *      and until now the only thing that said so was the pre-flight guard at job
 *      submission, i.e. after the user had picked a model, written a prompt,
 *      uploaded a photo and pressed the button. The guard's message is accurate
 *      and arrives far too late to be useful. The maintainer's instruction was
 *      "for volume access, just alert if not available"; the load-bearing word is
 *      *alert*, which is a thing the UI does on its own initiative, not a better
 *      error it hands back afterwards.
 *
 *      Three constraints shape what this is allowed to be:
 *
 *      1. IT MUST BE SILENT WHEN IT CANNOT TELL. `xgen lightbox` serves this app
 *         standalone with no /v1 routes at all, so the status call 404s there by
 *         design. Rendering "output unavailable" on a 404 would put a permanent
 *         false alarm on every standalone page. A wrong alert is worse than none,
 *         so anything other than an explicit `available: false` shows nothing.
 *      2. IT CANNOT BE A ONE-SHOT CHECK AT BOOT. The volume is removable; it can
 *         and does disappear mid-session. But it also cannot be a busy poll for
 *         something that changes a handful of times a week.
 *      3. IT MUST NAME THE PATH AND THE FIX. The reason this failure is confusing
 *         in the first place is that the configured output root is off-screen. An
 *         alert that says "output unavailable" and stops reproduces the problem.
 *
 *      The freshness answer to (2) is that the two events which most often FOLLOW
 *      an eject — coming back to the tab, refocusing the window — are free to
 *      observe, and cost literally nothing while the user is elsewhere. They are
 *      backed by a one-minute interval that skips its turn whenever the page is
 *      hidden, which covers ejecting the disk while staring at the page. The
 *      submit-time guard remains the backstop for the seconds in between; this
 *      never replaces it.
 * What: Auto-installs at DOM ready. Fetches GET /v1/output/status; on
 *       `available: false` inserts a banner as the first child of <body> naming
 *       the configured root, the guard's own one-line diagnosis, a link to the
 *       Settings page (the second of the two remedies) and a Re-check button. On
 *       `available: true` — or on any answer it cannot interpret — it removes the
 *       banner if present and renders nothing.
 *
 *       Loaded as a plain global-scope `<script>` (like error-copy.js /
 *       drop-guard.js / upload-bytes.js) before each page's own script; this
 *       project has no bundler and no ES-module loading for page scripts.
 *
 *       Two documented UI traps are avoided deliberately. Pico styles native
 *       `<button>` elements, so the Re-check button sets `appearance: none` and
 *       its `-webkit-` twin (see the Lightbox modernisation notes). And nothing
 *       here touches the `hidden` attribute: this module sets INLINE `display`,
 *       which is the strongest author rule there is and would defeat the UA's
 *       `[hidden] { display: none }` — the exact trap style.css already carries a
 *       `body.improve-page [hidden] { display: none !important }` block for. The
 *       banner is added and removed instead, so the interaction cannot arise.
 * Test: tests/test_serve_output_status.py asserts the served module and every
 *       page's script tag; tests/test_output_status_api.py covers the endpoint it
 *       reads. There is no JS runtime in this suite (the project's established
 *       no-build client-testing pattern), so the rendering itself was verified
 *       against a live server with the output root pointed at an absent volume.
 */

'use strict';

/** The cheap availability probe. See xgen/api/routers/output.py. */
const OUTPUT_STATUS_ENDPOINT = '/v1/output/status';

/**
 * Background re-check period, in ms.
 *
 * Deliberately minute-scale, and skipped entirely while the page is hidden: the
 * thing being watched changes when someone unplugs a disk, not continuously.
 */
const OUTPUT_STATUS_POLL_MS = 60000;

/** Element id of the banner, so repeated renders replace rather than stack. */
const OUTPUT_STATUS_BANNER_ID = 'xf-output-status-banner';

/** Resting label of the re-check control. */
const OUTPUT_STATUS_RECHECK_LABEL = 'Re-check';

/**
 * Ask the server whether the output directory is usable.
 *
 * Returns the parsed status object, or null for "cannot tell" — a 404 (no /v1
 * routes mounted, i.e. standalone Lightbox), a non-JSON body, a server that is
 * down, or a network failure. Never throws and never rejects: every caller
 * treats null as "render nothing", which is constraint (1) in this file's header.
 */
async function fetchOutputStatus() {
  let resp;
  try {
    resp = await fetch(OUTPUT_STATUS_ENDPOINT, { cache: 'no-store' });
  } catch (_err) {
    return null;
  }
  if (!resp.ok) return null;
  try {
    return await resp.json();
  } catch (_err) {
    return null;
  }
}

/**
 * Style one injected control so Pico's native-button rules do not claim it.
 *
 * `appearance: none` plus the `-webkit-` prefix is the documented workaround:
 * Pico targets bare `<button>`, so any control this module creates inherits
 * Pico's look instead of the banner's unless it opts out explicitly.
 */
function styleBannerButton(btn) {
  btn.style.cssText = [
    'margin: 0',
    'padding: 0.15rem 0.6rem',
    'font: inherit',
    'font-size: 0.8rem',
    'line-height: 1.6',
    'color: inherit',
    'background: transparent',
    'border: 1px solid currentColor',
    'border-radius: 4px',
    'cursor: pointer',
    'appearance: none',
    '-webkit-appearance: none',
  ].join('; ');
}

/**
 * Build the banner element for an unavailable output directory.
 *
 * The headline carries the configured ROOT rather than the dated subdirectory a
 * job would write into: the root is what the user actually set and what the
 * Settings page changes, so it is the string they can recognise and act on. The
 * guard's own first line follows as the diagnosis — it is the one sentence that
 * distinguishes an absent disk from a privacy denial, and it is now short enough
 * to show verbatim. The full text stays reachable via `title` for a bug report.
 */
function buildOutputStatusBanner(status) {
  const message = status.message || '';
  const headline = message.split('\n')[0];

  const bar = document.createElement('div');
  bar.id = OUTPUT_STATUS_BANNER_ID;
  bar.setAttribute('role', 'alert');
  bar.title = message;
  bar.style.cssText = [
    'display: flex',
    'flex-wrap: wrap',
    'align-items: center',
    'gap: 0.5rem 0.75rem',
    'padding: 0.55rem 0.9rem',
    'font-size: 0.85rem',
    'line-height: 1.5',
    'color: var(--danger-text, #c62828)',
    'background: var(--bg3, rgba(198, 40, 40, 0.08))',
    'border-bottom: 1px solid var(--danger-border, #e0a3a3)',
    'user-select: text',
    '-webkit-user-select: text',
  ].join('; ');

  const label = document.createElement('strong');
  label.textContent = 'Output folder unavailable';
  bar.appendChild(label);

  const where = document.createElement('code');
  where.textContent = status.root || status.path || '';
  where.style.cssText = 'font-size: 0.8rem; opacity: 0.9';
  bar.appendChild(where);

  const detail = document.createElement('span');
  detail.textContent = headline;
  detail.style.cssText = 'flex: 1 1 20rem; min-width: 0';
  bar.appendChild(detail);

  // The two remedies, in the order of effort: fix the volume, or send output
  // somewhere else. The second one has a page in this app, so it is a link
  // rather than a description of where to go — except on that page already.
  if (!location.pathname.startsWith('/settings')) {
    const link = document.createElement('a');
    link.href = '/settings';
    link.textContent = 'Change output folder';
    link.style.cssText = 'color: inherit; font-weight: 600';
    bar.appendChild(link);
  }

  const recheck = document.createElement('button');
  recheck.type = 'button';
  recheck.textContent = OUTPUT_STATUS_RECHECK_LABEL;
  recheck.setAttribute('aria-label', 'Check the output folder again');
  styleBannerButton(recheck);
  recheck.addEventListener('click', () => {
    recheck.textContent = 'Checking…';
    refreshOutputStatus().then(() => {
      // Only reached when the banner survived the refresh; a recovered volume
      // removes this element (and this button with it) instead.
      recheck.textContent = OUTPUT_STATUS_RECHECK_LABEL;
    });
  });
  bar.appendChild(recheck);

  return bar;
}

/**
 * Show, refresh, or remove the banner for one status answer.
 *
 * Returns true when a banner is on the page afterwards. A null status (see
 * fetchOutputStatus) and an available one take the same branch on purpose:
 * neither is grounds for an alert, and both must clear a stale one.
 */
function renderOutputStatus(status) {
  const existing = document.getElementById(OUTPUT_STATUS_BANNER_ID);
  if (!status || status.available) {
    if (existing) existing.remove();
    return false;
  }
  const bar = buildOutputStatusBanner(status);
  if (existing) {
    existing.replaceWith(bar);
  } else {
    document.body.insertBefore(bar, document.body.firstChild);
  }
  return true;
}

/** Ask once and render the answer. */
async function refreshOutputStatus() {
  return renderOutputStatus(await fetchOutputStatus());
}

/**
 * Start watching the output directory for this page.
 *
 * Idempotent: a second call is a no-op, so a page that loads this module twice
 * does not double its request rate. Safe to call more than once.
 */
function installOutputStatus() {
  if (document.body.dataset.outputStatusInstalled) return;
  document.body.dataset.outputStatusInstalled = '1';

  refreshOutputStatus();

  // The two free signals that something may have changed while we were not
  // looking. Neither costs anything when the user is elsewhere.
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) refreshOutputStatus();
  });
  window.addEventListener('focus', refreshOutputStatus);

  // Backstop for an eject that happens while the page is being watched. Skips
  // its turn whenever the page is hidden, so a backgrounded tab costs nothing.
  setInterval(() => {
    if (!document.hidden) refreshOutputStatus();
  }, OUTPUT_STATUS_POLL_MS);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', installOutputStatus);
} else {
  installOutputStatus();
}
