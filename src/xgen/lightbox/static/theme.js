/**
 * xFlux Lightbox — shared root-presentation controller.
 *
 * Owns the two pieces of app-shell state that live on <html> and must be
 * identical on every page: the THEME (light / dark / system) and the
 * private-vault (NSFW) WINDOW RING (<html data-vault="unlocked">). They share a
 * module because they share one GET /v1/settings round-trip per page — this is
 * the only shared module every page already loads, so folding the ring in here
 * costs zero extra fetches and zero extra <script> tags. See applyVaultBorder()
 * below and "Private-vault window ring" in style.css.
 *
 * Why: A single, offline, no-build module shared by every page so theme logic
 *      lives in ONE place. The pre-paint work (reading the saved preference and
 *      setting <html data-theme> before first paint, to avoid a flash) is done
 *      by a tiny INLINE <head> script on each page — this module only drives the
 *      INTERACTIVE controls, keeps them in sync, listens for live OS-appearance
 *      changes while in "system" mode, and persists the choice.
 * What: Preference is stored in localStorage under 'xflux-theme' with one of
 *       'light' | 'dark' | 'system' (default 'system') AND, when the API is
 *       reachable, persisted server-side via PUT /v1/settings so the choice
 *       follows the user across sessions/machines. localStorage stays the
 *       pre-paint no-flash source; on load this module fetches GET
 *       /v1/settings and, if the server holds a DIFFERENT theme, adopts it
 *       (server wins) — rewriting localStorage and re-applying. If that fetch
 *       fails (offline / pure static serve / API down) it silently keeps the
 *       localStorage value and never breaks the UI; a failed PUT is likewise
 *       swallowed. For light/dark it sets
 *       <html data-theme=…>; for system it REMOVES the attribute so both the
 *       app's own CSS tokens (via @media prefers-color-scheme) AND vendored Pico
 *       (its built-in prefers-color-scheme handling) follow the OS live. Wires:
 *         • any [data-theme-toggle] pill in the header → cycles system→light→dark
 *         • any [data-theme-set="light|dark|system"] button (Settings segmented
 *           control) → sets that mode directly
 *       and re-renders every control's active state after each change and on
 *       OS-appearance change.
 * Test: Served at GET /theme.js (application/javascript). See
 *       tests/test_serve_theme.py for the HTTP contract; browser behaviour is
 *       verified interactively.
 */

'use strict';

(function () {
  var KEY = 'xflux-theme';
  var MODES = ['system', 'light', 'dark']; // cycle order for the header toggle
  var LABELS = { light: 'Light', dark: 'Dark', system: 'Auto' };
  var ICONS = {
    // Sun
    light:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
      'stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/>' +
      '<path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.4 1.4M17.6 17.6L19 19' +
      'M19 5l-1.4 1.4M6.4 17.6L5 19"/></svg>',
    // Moon
    dark:
      '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">' +
      '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
    // Half-filled circle = "auto / follow system"
    system:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
      'aria-hidden="true"><circle cx="12" cy="12" r="9"/>' +
      '<path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor" stroke="none"/></svg>'
  };

  var mql =
    typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-color-scheme: dark)')
      : null;

  function getPref() {
    try {
      var p = localStorage.getItem(KEY);
      if (p === 'light' || p === 'dark' || p === 'system') return p;
    } catch (e) {
      /* private mode / storage disabled — fall through to default */
    }
    return 'system';
  }

  function persist(pref) {
    try {
      localStorage.setItem(KEY, pref);
    } catch (e) {
      /* non-fatal: the attribute is still applied for this session */
    }
  }

  function applyAttr(pref) {
    var root = document.documentElement;
    if (pref === 'light' || pref === 'dark') {
      root.setAttribute('data-theme', pref);
    } else {
      root.removeAttribute('data-theme'); // system → let prefers-color-scheme rule
    }
  }

  // Private-vault (NSFW) window ring — see "Private-vault window ring" in
  // style.css. Sets <html data-vault="unlocked"> while the vault is open; the
  // CSS does the rest. Deliberately NOT cached in localStorage: the vault lives
  // in server-process memory and resets to locked on restart, so a stale cached
  // "unlocked" would paint a privacy signal that isn't true. The server is the
  // only source of truth, which costs one frame after load (no pre-paint ring).
  function applyVaultBorder(unlocked) {
    var root = document.documentElement;
    if (unlocked) root.setAttribute('data-vault', 'unlocked');
    else root.removeAttribute('data-vault');
  }

  // Exposed so the Settings page can flip the ring the INSTANT the user
  // unlocks/locks, instead of waiting for the next page load or status poll.
  window.xfluxApplyVaultBorder = applyVaultBorder;

  function render(pref) {
    var toggles = document.querySelectorAll('[data-theme-toggle]');
    for (var i = 0; i < toggles.length; i++) {
      var btn = toggles[i];
      btn.innerHTML =
        ICONS[pref] +
        '<span class="theme-toggle-label">' +
        LABELS[pref] +
        '</span>';
      btn.setAttribute('aria-label', 'Theme: ' + LABELS[pref] + ' (activate to change)');
      btn.title = 'Theme: ' + LABELS[pref];
    }
    var segs = document.querySelectorAll('[data-theme-set]');
    for (var j = 0; j < segs.length; j++) {
      var on = segs[j].getAttribute('data-theme-set') === pref;
      segs[j].setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }

  function pushServer(pref) {
    // Fire-and-forget PUT so the choice is persisted server-side and follows
    // the user across sessions/machines. A failed PUT (offline, pure static
    // serve, API down) must NEVER break the toggle — localStorage already
    // holds the value for this browser, so we simply swallow every error.
    try {
      fetch('/v1/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ theme: pref })
      }).catch(function () {
        /* non-fatal: localStorage still drives this browser */
      });
    } catch (e) {
      /* fetch unavailable (very old runtime) — non-fatal */
    }
  }

  // setPref(pref, push): apply + persist locally, re-render controls, and —
  // only for a user-initiated change (push === true) — persist server-side.
  // Server-driven reconciliation calls setPref(pref, false) to adopt the
  // stored value WITHOUT echoing it straight back to the server.
  function setPref(pref, push) {
    if (pref !== 'light' && pref !== 'dark' && pref !== 'system') return;
    applyAttr(pref);
    persist(pref);
    render(pref);
    if (push) pushServer(pref);
  }

  function cycle() {
    var idx = MODES.indexOf(getPref());
    setPref(MODES[(idx + 1) % MODES.length], true);
  }

  function reconcile() {
    // Cross-session source of truth = the SERVER. localStorage already drove
    // the pre-paint render (no flash); here, after paint, we ask the server
    // for its stored theme and — if it differs — adopt it (a one-frame
    // adjust) and rewrite localStorage so the next pre-paint is already
    // correct. Any failure (offline, /v1/settings unreachable, pure static
    // serve) silently leaves localStorage as the source of truth.
    var req;
    try {
      req = fetch('/v1/settings', { headers: { Accept: 'application/json' } });
    } catch (e) {
      return; // fetch unavailable — keep localStorage
    }
    req
      .then(function (resp) {
        if (!resp.ok) throw new Error('GET /v1/settings ' + resp.status);
        return resp.json();
      })
      .then(function (data) {
        // Vault ring FIRST: it must not be skipped by the theme early-return
        // below (a server with no/!valid stored theme still has a vault state).
        applyVaultBorder(!!(data && data.vault_unlocked));
        var t = data && data.theme;
        if (t !== 'light' && t !== 'dark' && t !== 'system') return;
        if (t !== getPref()) setPref(t, false); // adopt server value, no echo
      })
      .catch(function () {
        /* offline / API down — localStorage remains the source of truth */
      });
  }

  function init() {
    var cur = getPref();
    applyAttr(cur); // re-assert (the inline head script already did this pre-paint)
    render(cur);

    var toggles = document.querySelectorAll('[data-theme-toggle]');
    for (var i = 0; i < toggles.length; i++) {
      toggles[i].addEventListener('click', cycle);
    }
    var segs = document.querySelectorAll('[data-theme-set]');
    for (var j = 0; j < segs.length; j++) {
      segs[j].addEventListener('click', function (ev) {
        setPref(ev.currentTarget.getAttribute('data-theme-set'), true);
      });
    }

    if (mql) {
      // In system mode the CSS @media rules already re-theme the page live; this
      // only keeps the controls' displayed state honest on an OS change.
      var onChange = function () {
        if (getPref() === 'system') render('system');
      };
      if (typeof mql.addEventListener === 'function') mql.addEventListener('change', onChange);
      else if (typeof mql.addListener === 'function') mql.addListener(onChange);
    }

    // After paint, reconcile against the server's stored theme (cross-session
    // source of truth). Offline-tolerant: a failed fetch keeps localStorage.
    reconcile();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
