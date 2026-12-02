/**
 * xgen Video page (unified: cloud text-to-video Generate + Video Extend)
 *
 * Why: A no-build client for the single /video page, which hosts two tools behind
 *      a Generate|Extend tab switch (the standalone /video-extend page was folded
 *      in here; /video-extend now 301-redirects to /video#extend). Both tools keep
 *      their exact prior behaviour — this file is the former video.js and
 *      video-extend.js concatenated, each wrapped in its own IIFE so their
 *      module-level consts/helpers (POLL_INTERVAL_MS, setStatus, pollJob, …) no
 *      longer collide, plus a small tab controller.
 * What: Three independent units, in order:
 *        1. setupVideoTabs()  — the Generate|Extend segmented control. Reads the
 *           URL hash (#extend opens the Extend tab, so old /video-extend bookmarks
 *           land right), remembers the last-used tab in localStorage, and shows one
 *           panel at a time by toggling `hidden` on #video-panel-generate /
 *           #video-panel-extend.
 *        2. Generate (cv-* ids) — POST /v1/video/generate, verbatim from the old
 *           video.js (submit/status/error ids renamed cv-submit-btn/…).
 *        3. Extend  (ve-* ids) — POST /v1/video/extend, verbatim from the old
 *           video-extend.js (submit/status/error ids renamed ve-submit-btn/…).
 * Test: Open http://host:8080/video — the Generate tab shows the t2v form;
 *       clicking Extend swaps to the source-video/backend form without navigation;
 *       /video#extend opens straight on Extend. Both forms submit, show their own
 *       progress overlay (cv-overlay vs ve-overlay — distinct ids, no clash), and
 *       Save/Extend-again work as before.
 */

'use strict';

// ===========================================================================
// Tab controller — Generate | Extend
// ===========================================================================

(() => {
  'use strict';

  const LS_TAB_KEY = 'xflux.video.tab';
  const TABS = ['generate', 'extend'];

  function panelFor(name) {
    return document.getElementById(`video-panel-${name}`);
  }
  function tabFor(name) {
    return document.getElementById(`video-tab-${name}`);
  }

  /** Show one panel, hide the other, and reflect the choice on the tab buttons. */
  function selectTab(name, { persist = true, updateHash = true } = {}) {
    if (!TABS.includes(name)) name = 'generate';
    for (const t of TABS) {
      const panel = panelFor(t);
      const tab = tabFor(t);
      const active = t === name;
      if (panel) panel.hidden = !active;
      if (tab) {
        tab.setAttribute('aria-selected', active ? 'true' : 'false');
        tab.classList.toggle('active', active);
      }
    }
    if (persist) {
      try {
        localStorage.setItem(LS_TAB_KEY, name);
      } catch (err) {
        // Non-fatal: last-tab memory is a nicety.
      }
    }
    if (updateHash) {
      // Keep the URL shareable/deep-linkable without adding history entries.
      const target = name === 'extend' ? '#extend' : '#generate';
      if (window.location.hash !== target) {
        window.history.replaceState(null, '', target);
      }
    }
  }

  /** Initial tab: explicit #extend/#generate hash wins, else the stored pref, else Generate. */
  function initialTab() {
    const hash = (window.location.hash || '').replace('#', '').toLowerCase();
    if (TABS.includes(hash)) return hash;
    try {
      const stored = localStorage.getItem(LS_TAB_KEY);
      if (stored && TABS.includes(stored)) return stored;
    } catch (err) {
      // Non-fatal: fall back to the default.
    }
    return 'generate';
  }

  document.addEventListener('DOMContentLoaded', () => {
    for (const t of TABS) {
      const tab = tabFor(t);
      if (tab) tab.addEventListener('click', () => selectTab(t));
    }
    // A hash typed/changed after load (e.g. clicking a #extend link) switches tab
    // without rewriting the hash again.
    window.addEventListener('hashchange', () => {
      const hash = (window.location.hash || '').replace('#', '').toLowerCase();
      if (TABS.includes(hash)) selectTab(hash, { updateHash: false });
    });
    // Don't rewrite the hash on first paint unless one was already present, so a
    // bare /video URL stays clean.
    const hadHash = TABS.includes((window.location.hash || '').replace('#', '').toLowerCase());
    selectTab(initialTab(), { updateHash: hadHash });
  });
})();

// ===========================================================================
// Generate tab — cloud text-to-video (POST /v1/video/generate)
// ===========================================================================

(() => {
  'use strict';

  // ---------------------------------------------------------------------------
  // Constants
  // ---------------------------------------------------------------------------

  const POLL_INTERVAL_MS = 2000;
  const POLL_STALL_TIMEOUT_MS = 20 * 60 * 1000; // 20 minutes of inactivity

  // --- Aspect ratio + resolution -> derived width/height ---------------------
  // The Resolution select is the SHORT side (px); width/height are derived from
  // the Aspect ratio so the shorter dimension equals the chosen resolution, then
  // each derived dimension is floored to a multiple of DIM_MULTIPLE (mirrors the
  // Generate page). A cloud provider maps these onto its nearest preset. Sticky
  // per-device via localStorage, under keys distinct from the Generate page.
  const DIM_MULTIPLE = 16;
  const LS_ASPECT_KEY = 'xflux.video.aspect';
  const LS_RESOLUTION_KEY = 'xflux.video.resolution';
  const LS_DURATION_KEY = 'xflux.video.duration';

  // --- Sticky provider + model choice ---------------------------------------
  // Mirrors the Generate page (see generate.js's LS_PROVIDER_KEY /
  // LS_MODEL_KEY_PREFIX): the last explicit provider and, per provider, the
  // last explicit model stick per-device via localStorage. Restore order is
  // provider first (populateProviders), then the model list repopulates for
  // that provider and the per-provider model is restored on top
  // (populateModels). A stored value no longer offered is silently ignored —
  // the default wins, never a broken selection.
  const LS_PROVIDER_KEY = 'xflux.video.provider';
  const LS_MODEL_KEY_PREFIX = 'xflux.video.model.';

  // --- Video length (duration_s) options, scoped per provider ----------------
  // AtlasCloud accepts 2–15s, so all three offered. Together's set is unverified
  // and entitlement-blocked, so it is scoped to 5/10 (15 dropped) — mirrors the
  // provider→model filtering above. Default 5s. This map is the single source of
  // truth for populateDurations(); a provider absent here falls back to the full
  // set.
  const DEFAULT_DURATION_S = 5;
  const PROVIDER_DURATIONS_S = {
    atlascloud: [5, 10, 15],
    together: [5, 10],
  };
  const FALLBACK_DURATIONS_S = [5, 10, 15];

  function floorToMultiple(value, multiple) {
    return Math.max(multiple, Math.floor(value / multiple) * multiple);
  }

  /**
   * Derive {width, height} from an aspect ratio and a short-side resolution (px).
   * Landscape ratios put the long edge on width; portrait ratios put it on height;
   * 1:1 is square. Each dimension is floored to a multiple of 16.
   *   1:1  720 -> 720x720    16:9 720 -> 1280x720   9:16 720 -> 720x1280
   *   3:2  720 -> 1072x720   2:3  720 -> 720x1072   (1440 tier scales the same)
   */
  function deriveDimensions(aspect, shortSide) {
    const r = shortSide;
    let w;
    let h;
    switch (aspect) {
      case '16:9': w = Math.round((r * 16) / 9); h = r; break;
      case '9:16': w = r; h = Math.round((r * 16) / 9); break;
      case '3:2':  w = Math.round((r * 3) / 2); h = r; break;
      case '2:3':  w = r; h = Math.round((r * 3) / 2); break;
      case '1:1':
      default:     w = r; h = r; break;
    }
    return {
      width: floorToMultiple(w, DIM_MULTIPLE),
      height: floorToMultiple(h, DIM_MULTIPLE),
    };
  }

  // Cloud-video jobs never report step-level progress (no progress_cb is wired for
  // JobKind.CLOUD_VIDEO in xgen.api.jobs — same as a "video_extend" job), so the
  // overlay here is purely time-based, mirroring video-extend.js. EXPECTED_MS is a
  // PLACEHOLDER: the AtlasCloud smoke test finished a 720P/2s clip in ~40s, but a
  // longer/HD clip runs several minutes. 90s keeps the exponential approach curve
  // meaningful for a short clip while still reaching MAX_PCT (not stalling at 0)
  // for longer runs — tune once real production latencies are observed.
  const CLOUD_VIDEO_OVERLAY_EXPECTED_MS = 90000;
  const CLOUD_VIDEO_OVERLAY_MIN_PCT = 8;
  const CLOUD_VIDEO_OVERLAY_MAX_PCT = 92;
  const CLOUD_VIDEO_OVERLAY_SUCCESS_HIDE_DELAY_MS = 260;

  // ---------------------------------------------------------------------------
  // DOM refs (resolved after DOMContentLoaded)
  // ---------------------------------------------------------------------------

  let elForm, elPrompt, elProvider, elModel, elModelBadge;
  let elAspectRatio, elResolution;
  let elDuration, elWidth, elHeight, elSeed;
  let elSubmitBtn, elStatusMsg, elErrorMsg;
  let elResultFrame, elResultVideo, elResultPlaceholder, elResultActions, elSaveBtn;
  let elOverlay, elOverlayBackdrop, elOverlayRing, elOverlayPercent, elOverlayLabel, elOverlayElapsed;

  // All models fetched from GET /v1/video/models (list of VideoModelInfo).
  let allModels = [];

  // Result blob/URL/job-id bookkeeping for Save.
  let currentResultUrl = null;
  let currentJobId = null;

  // ---------------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------------

  function setStatus(text) {
    elStatusMsg.textContent = text || '';
  }

  function setError(text) {
    if (text) {
      elErrorMsg.textContent = text;
      elErrorMsg.hidden = false;
    } else {
      elErrorMsg.textContent = '';
      elErrorMsg.hidden = true;
    }
  }

  /** True once a non-empty prompt AND a selected model are present. */
  function updateSubmitEnabled() {
    elSubmitBtn.disabled = !(elPrompt.value.trim() && elModel.value);
  }

  // ---------------------------------------------------------------------------
  // Provider/model dropdowns (populated from GET /v1/video/models). Styled like
  // generate.js's populateModels(), including the moderated shield badge.
  // ---------------------------------------------------------------------------

  function selectedProvider() {
    return elProvider.value;
  }

  /** Populate the provider <select> with the distinct providers in allModels. */
  function populateProviders() {
    const providers = [...new Set(allModels.map(m => m.provider))];
    elProvider.innerHTML = '';
    for (const p of providers) {
      const opt = document.createElement('option');
      opt.value = p;
      opt.textContent = p;
      elProvider.appendChild(opt);
    }
    // Sticky provider: restore the last explicit choice when still offered
    // (BEFORE populateModels() filters by it); a stale name keeps the default.
    try {
      const stored = localStorage.getItem(LS_PROVIDER_KEY);
      if (stored && providers.includes(stored)) elProvider.value = stored;
    } catch (err) {
      // Non-fatal: persistence is a nicety.
    }
  }

  /** Populate the model <select> with the models served by the active provider. */
  function populateModels() {
    const provider = selectedProvider();
    const models = allModels.filter(m => m.provider === provider);
    elModel.innerHTML = '';
    for (const m of models) {
      const opt = document.createElement('option');
      opt.value = m.name;
      // Native <option> renders plain text only, so a moderated model gets a
      // shield-emoji suffix right in the option label (mirrors generate.js).
      opt.textContent = m.moderated ? `${m.name} \u{1F6E1}` : m.name;
      if (m.moderated) {
        opt.title = "This model enforces the provider's content policy, which can't be disabled.";
      }
      elModel.appendChild(opt);
    }
    // Sticky model: the user's last explicit choice for THIS provider wins
    // over the first-option default when still offered; a stale name is
    // ignored (the first model stays selected).
    try {
      const stored = localStorage.getItem(LS_MODEL_KEY_PREFIX + provider);
      if (stored && models.some(m => m.name === stored)) elModel.value = stored;
    } catch (err) {
      // Non-fatal: persistence is a nicety.
    }
    applyModelBadge();
  }

  /** Persist the active provider so it is restored on the next page load. */
  function saveProviderPref() {
    try {
      localStorage.setItem(LS_PROVIDER_KEY, selectedProvider());
    } catch (err) {
      // Non-fatal: persistence is a nicety.
    }
  }

  /** Persist the selected model under the active provider's own key. */
  function saveModelPref() {
    try {
      if (elModel.value) localStorage.setItem(LS_MODEL_KEY_PREFIX + selectedProvider(), elModel.value);
    } catch (err) {
      // Non-fatal: persistence is a nicety.
    }
  }

  /**
   * Populate the Length <select> with the durations the active provider supports
   * (see PROVIDER_DURATIONS_S). Preserves the current choice across a provider
   * switch when it still exists, else the stored preference, else the default
   * (5s). Mirrors the provider→model filtering pattern.
   */
  function populateDurations() {
    const durations = PROVIDER_DURATIONS_S[selectedProvider()] || FALLBACK_DURATIONS_S;
    const previous = elDuration.value;
    let stored = null;
    try {
      stored = localStorage.getItem(LS_DURATION_KEY);
    } catch (err) {
      // Non-fatal: persistence is a nicety.
    }
    elDuration.innerHTML = '';
    for (const d of durations) {
      const opt = document.createElement('option');
      opt.value = String(d);
      opt.textContent = `${d}s`;
      elDuration.appendChild(opt);
    }
    const offered = value => durations.some(d => String(d) === value);
    if (offered(previous)) elDuration.value = previous;
    else if (stored && offered(stored)) elDuration.value = stored;
    else elDuration.value = String(DEFAULT_DURATION_S);
  }

  function saveDurationPref() {
    try {
      localStorage.setItem(LS_DURATION_KEY, elDuration.value);
    } catch (err) {
      // Non-fatal: persistence is a nicety.
    }
  }

  /** Show/hide the moderated badge for the currently-selected model. */
  function applyModelBadge() {
    const provider = selectedProvider();
    const model = allModels.find(m => m.provider === provider && m.name === elModel.value);
    if (elModelBadge) elModelBadge.hidden = !(model && model.moderated);
  }

  async function loadModels() {
    try {
      const resp = await fetch('/v1/video/models');
      if (!resp.ok) {
        setError(`Could not load video models (${resp.status}).`);
        return;
      }
      allModels = await resp.json();
      if (!Array.isArray(allModels) || allModels.length === 0) {
        setError('No cloud video models are available.');
        return;
      }
      populateProviders();
      populateModels();
      populateDurations();
      updateSubmitEnabled();
    } catch (err) {
      setError(`Network error loading models: ${err.message}`);
    }
  }

  // ---------------------------------------------------------------------------
  // Progress overlay (time-based estimate — no real-step data; see module
  // docstring). Mirrors video-extend.js's overlay almost verbatim, renamed to a
  // "CloudVideo" prefix.
  // ---------------------------------------------------------------------------

  let overlayState = null;
  let overlayRaf = null;

  function formatElapsedClock(ms) {
    const totalSeconds = Math.max(0, Math.floor(ms / 1000));
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}:${String(seconds).padStart(2, '0')}`;
  }

  function setOverlayPercent(percent) {
    const clamped = Math.max(0, Math.min(100, percent));
    const sweepDeg = clamped * 3.6;
    const midDeg = sweepDeg / 2;
    elOverlayRing.style.background =
      `conic-gradient(from -90deg, #2f6bff 0deg, #8b3cf0 ${midDeg}deg, ` +
      `#e24bf2 ${sweepDeg}deg, rgba(255,255,255,0.14) ${sweepDeg}deg 360deg)`;
    elOverlayPercent.textContent = `${Math.round(clamped)}%`;
  }

  function stopOverlayAnimation() {
    if (overlayRaf !== null) {
      cancelAnimationFrame(overlayRaf);
      overlayRaf = null;
    }
  }

  /** Start the overlay: a single time-based percent estimate + live elapsed clock. */
  function startCloudVideoOverlay() {
    stopOverlayAnimation();
    overlayState = { phase: 'queued', queuedStart: performance.now(), runningStart: null, displayPercent: 0 };

    // No backdrop image (no source photo/video for a text-to-video request).
    elOverlayBackdrop.hidden = true;

    elOverlayLabel.textContent = 'Queued…';
    elOverlayElapsed.textContent = '0:00';
    setOverlayPercent(0);
    elOverlay.hidden = false;

    const tick = () => {
      if (!overlayState) return;
      const now = performance.now();
      const start =
        overlayState.phase === 'running' && overlayState.runningStart !== null
          ? overlayState.runningStart
          : overlayState.queuedStart;
      const elapsed = now - start;
      const tau = CLOUD_VIDEO_OVERLAY_EXPECTED_MS / 3;
      const percent =
        CLOUD_VIDEO_OVERLAY_MIN_PCT +
        (CLOUD_VIDEO_OVERLAY_MAX_PCT - CLOUD_VIDEO_OVERLAY_MIN_PCT) * (1 - Math.exp(-elapsed / tau));
      overlayState.displayPercent = Math.max(overlayState.displayPercent, percent);
      setOverlayPercent(overlayState.displayPercent);
      elOverlayElapsed.textContent = formatElapsedClock(now - overlayState.queuedStart);
      overlayRaf = requestAnimationFrame(tick);
    };
    overlayRaf = requestAnimationFrame(tick);
  }

  function setOverlayPhase(status) {
    if (!overlayState) return;
    if (status === 'running') {
      if (overlayState.phase !== 'running') {
        overlayState.phase = 'running';
        overlayState.runningStart = performance.now();
      }
      elOverlayLabel.textContent = 'Generating video…';
    } else if (status === 'queued') {
      elOverlayLabel.textContent = 'Queued…';
    }
  }

  function finishOverlaySuccess() {
    stopOverlayAnimation();
    if (!overlayState) return;
    elOverlayLabel.textContent = 'Done';
    setOverlayPercent(100);
    setTimeout(() => {
      elOverlay.hidden = true;
      overlayState = null;
    }, CLOUD_VIDEO_OVERLAY_SUCCESS_HIDE_DELAY_MS);
  }

  function hideOverlay() {
    stopOverlayAnimation();
    elOverlay.hidden = true;
    overlayState = null;
  }

  // ---------------------------------------------------------------------------
  // Submission + polling
  // ---------------------------------------------------------------------------

  // --- Aspect/resolution -> width/height (sticky via localStorage) -----------

  /**
   * Recompute width/height from the current aspect + resolution selects and write
   * them into the Advanced Width/Height inputs (which buildRequest reads). Also
   * persists the two choices to localStorage so they stick per-device.
   */
  function applyDimPrefs() {
    const aspect = elAspectRatio.value;
    const shortSide = parseInt(elResolution.value, 10) || 720;
    const { width, height } = deriveDimensions(aspect, shortSide);
    elWidth.value = String(width);
    elHeight.value = String(height);
    saveDimPrefs();
  }

  function saveDimPrefs() {
    try {
      localStorage.setItem(LS_ASPECT_KEY, elAspectRatio.value);
      localStorage.setItem(LS_RESOLUTION_KEY, elResolution.value);
    } catch (err) {
      // Non-fatal: persistence is a nicety, not a requirement.
    }
  }

  /**
   * Restore the last aspect + resolution choice from localStorage (falling back to
   * the markup defaults, 1:1 @ 720), then derive width/height from them. A stored
   * value that is no longer a valid option is ignored. Called once on init.
   */
  function restoreDimPrefs() {
    try {
      const aspect = localStorage.getItem(LS_ASPECT_KEY);
      const resolution = localStorage.getItem(LS_RESOLUTION_KEY);
      if (aspect && [...elAspectRatio.options].some(o => o.value === aspect)) {
        elAspectRatio.value = aspect;
      }
      if (resolution && [...elResolution.options].some(o => o.value === resolution)) {
        elResolution.value = resolution;
      }
    } catch (err) {
      // Non-fatal: fall back to the markup defaults.
    }
    applyDimPrefs();
  }

  /**
   * Build a CloudVideoRequest-shaped object from the form — field names/types
   * match xgen.api.schemas.CloudVideoRequest exactly: prompt/provider/model (str),
   * width/height/seed (int|None), duration_s (float|None).
   */
  function buildRequest() {
    const req = {
      prompt: elPrompt.value.trim(),
      provider: selectedProvider(),
      model: elModel.value,
    };
    if (elDuration.value !== '') req.duration_s = parseFloat(elDuration.value);
    if (elWidth.value !== '') req.width = parseInt(elWidth.value, 10);
    if (elHeight.value !== '') req.height = parseInt(elHeight.value, 10);
    if (elSeed.value !== '') req.seed = parseInt(elSeed.value, 10);
    return req;
  }

  function resetResultArea() {
    elResultVideo.hidden = true;
    elResultVideo.removeAttribute('src');
    elResultFrame.classList.remove('has-result');
    elResultPlaceholder.hidden = false;
    elResultPlaceholder.textContent = 'Type a prompt and press Generate Video';
    elResultActions.hidden = true;
    currentResultUrl = null;
    currentJobId = null;
  }

  async function submitCloudVideo(event) {
    event.preventDefault();
    setError(null);

    const req = buildRequest();
    if (!req.prompt) {
      setError('Type a prompt first.');
      return;
    }
    if (!req.model) {
      setError('Select a model first.');
      return;
    }

    elSubmitBtn.disabled = true;
    resetResultArea();
    elResultPlaceholder.textContent = 'Generating video…';
    setStatus('Submitting…');
    startCloudVideoOverlay();

    let jobId;
    try {
      const resp = await fetch('/v1/video/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
      });
      if (!resp.ok) {
        const detail = await resp.text();
        setError(`Submit failed (${resp.status}): ${detail}`);
        updateSubmitEnabled();
        setStatus('');
        hideOverlay();
        return;
      }
      const body = await resp.json();
      jobId = body.job_id;
    } catch (err) {
      setError(`Network error: ${err.message}`);
      updateSubmitEnabled();
      setStatus('');
      hideOverlay();
      return;
    }

    setStatus(`Job ${jobId} queued…`);
    await pollJob(jobId);
    updateSubmitEnabled();
  }

  async function pollJob(jobId) {
    let lastActivity = Date.now();
    let lastStatus = null;

    for (;;) {
      let statusBody;
      try {
        const resp = await fetch(`/v1/jobs/${jobId}`);
        if (!resp.ok) {
          hideOverlay();
          setError(`Status check failed (${resp.status}).`);
          setStatus('');
          return;
        }
        statusBody = await resp.json();
      } catch (err) {
        hideOverlay();
        setError(`Network error while polling: ${err.message}`);
        setStatus('');
        return;
      }

      if (statusBody.status === 'succeeded') {
        finishOverlaySuccess();
        setStatus('Succeeded — fetching result…');
        await fetchResult(jobId);
        return;
      }
      if (statusBody.status === 'failed') {
        hideOverlay();
        setError(statusBody.error || 'Cloud video job failed.');
        setStatus('');
        elResultPlaceholder.textContent = 'Type a prompt and press Generate Video';
        return;
      }

      if (statusBody.status !== lastStatus) {
        lastActivity = Date.now();
        lastStatus = statusBody.status;
      } else if (Date.now() - lastActivity > POLL_STALL_TIMEOUT_MS) {
        hideOverlay();
        setError('The cloud video job appears to have stalled (no progress for 20 minutes).');
        setStatus('');
        elResultPlaceholder.textContent = 'Type a prompt and press Generate Video';
        return;
      }

      setOverlayPhase(statusBody.status);
      setStatus(`Job ${jobId} ${statusBody.status}…`);
      await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL_MS));
    }
  }

  async function fetchResult(jobId) {
    try {
      const resp = await fetch(`/v1/jobs/${jobId}/result`);
      if (!resp.ok) {
        const detail = await resp.text();
        setError(`Result fetch failed (${resp.status}): ${detail}`);
        setStatus('');
        elResultPlaceholder.textContent = 'Type a prompt and press Generate Video';
        return;
      }
      const blob = await resp.blob();
      elResultVideo.src = URL.createObjectURL(blob);
      elResultVideo.hidden = false;
      elResultPlaceholder.hidden = true;
      setStatus('Done.');

      currentResultUrl = elResultVideo.src;
      currentJobId = jobId;
      elResultActions.hidden = false;
      elResultFrame.classList.add('has-result');
    } catch (err) {
      setError(`Network error fetching result: ${err.message}`);
      setStatus('');
      elResultPlaceholder.textContent = 'Type a prompt and press Generate Video';
    }
  }

  // ---------------------------------------------------------------------------
  // Save
  // ---------------------------------------------------------------------------

  /** Format `date` as "YYYYMMDD-HHMMSS" for a download filename. */
  function formatTimestampForFilename(date) {
    const pad = n => String(n).padStart(2, '0');
    return (
      `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
      `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
    );
  }

  function resultFilenameStem() {
    return `xflux-video-${formatTimestampForFilename(new Date())}`;
  }

  function triggerDownload(url, filename) {
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function saveResult() {
    if (!currentResultUrl) return;
    triggerDownload(currentResultUrl, `${resultFilenameStem()}.mp4`);
  }

  // ---------------------------------------------------------------------------
  // Event wiring
  // ---------------------------------------------------------------------------

  document.addEventListener('DOMContentLoaded', () => {
    elForm = document.getElementById('cv-form');
    elPrompt = document.getElementById('cv-prompt');
    elProvider = document.getElementById('cv-provider');
    elModel = document.getElementById('cv-model');
    elModelBadge = document.getElementById('cv-model-badge');

    elAspectRatio = document.getElementById('cv-aspect-ratio');
    elResolution = document.getElementById('cv-resolution');

    elDuration = document.getElementById('cv-duration');
    elWidth = document.getElementById('cv-width');
    elHeight = document.getElementById('cv-height');
    elSeed = document.getElementById('cv-seed');

    elSubmitBtn = document.getElementById('cv-submit-btn');
    elStatusMsg = document.getElementById('cv-status-msg');
    elErrorMsg = document.getElementById('cv-error-msg');

    elResultFrame = document.getElementById('cv-result-frame');
    elResultVideo = document.getElementById('cv-result-video');
    elResultPlaceholder = document.getElementById('cv-result-placeholder');
    elResultActions = document.getElementById('cv-result-actions');
    elSaveBtn = document.getElementById('cv-save-btn');

    elOverlay = document.getElementById('cv-overlay');
    elOverlayBackdrop = document.getElementById('cv-overlay-backdrop');
    elOverlayRing = document.getElementById('cv-overlay-ring');
    elOverlayPercent = document.getElementById('cv-overlay-percent');
    elOverlayLabel = document.getElementById('cv-overlay-label');
    elOverlayElapsed = document.getElementById('cv-overlay-elapsed');

    elProvider.addEventListener('change', () => {
      saveProviderPref();
      populateModels();
      populateDurations();
      updateSubmitEnabled();
    });
    elDuration.addEventListener('change', saveDurationPref);
    elModel.addEventListener('change', () => {
      saveModelPref();
      applyModelBadge();
      updateSubmitEnabled();
    });
    elPrompt.addEventListener('input', updateSubmitEnabled);
    elAspectRatio.addEventListener('change', applyDimPrefs);
    elResolution.addEventListener('change', applyDimPrefs);

    elForm.addEventListener('submit', submitCloudVideo);
    elSaveBtn.addEventListener('click', saveResult);

    restoreDimPrefs();
    loadModels();
  });
})();

// ===========================================================================
// Extend tab — video-extend (POST /v1/video/extend)
// ===========================================================================

(() => {
  'use strict';

  // ---------------------------------------------------------------------------
  // Constants
  // ---------------------------------------------------------------------------

  const POLL_INTERVAL_MS = 1000;
  const POLL_STALL_TIMEOUT_MS = 10 * 60 * 1000; // 10 minutes of inactivity

  // Video-extend jobs never report step-level progress (no progress_cb is wired
  // for JobKind.VIDEO_EXTEND in xgen.api.jobs — see the DEVELOP-only branch that
  // passes progress_cb; VIDEO_EXTEND falls through to the plain seam call, same
  // as a "generate" job), so the overlay here is purely time-based, mirroring
  // style.js's Apply Style overlay. EXPECTED_MS is much larger than Apply
  // Style's 60s: a Wan I2V continuation clip runs in a separate subprocess and
  // typically takes several minutes (vs. one Kontext image-edit pass), so a
  // short expected duration would park the ring near MAX_PCT for most of the
  // job — 3 minutes keeps the exponential approach curve meaningful for the
  // common case while still reaching MAX_PCT and holding there (not stalling
  // at 0) for longer-than-expected runs.
  const EXTEND_OVERLAY_EXPECTED_MS = 180000;
  const EXTEND_OVERLAY_MIN_PCT = 8;
  const EXTEND_OVERLAY_MAX_PCT = 92;
  const EXTEND_OVERLAY_SUCCESS_HIDE_DELAY_MS = 260;

  // Backend selection (local Wan2.1 I2V vs. cloud AtlasCloud Wan 2.7 i2v). The
  // choice is sent in the spec as `backend` and is sticky per-device.
  const LS_BACKEND_KEY = 'xflux.video-extend.backend';

  // ---------------------------------------------------------------------------
  // DOM refs (resolved after DOMContentLoaded)
  // ---------------------------------------------------------------------------

  let elForm, elSourceFile, elDropzone, elDropzonePlaceholder, elChooseBtn, elSourcePreview;
  let elPrompt, elBackend, elFrames, elFps, elSeed, elWidth, elHeight;
  let elSubmitBtn, elStatusMsg, elErrorMsg;
  let elResultFrame, elResultVideo, elResultPlaceholder, elResultActions, elSaveBtn, elExtendAgainBtn;
  let elExtendOverlay, elExtendOverlayBackdrop, elExtendOverlayRing, elExtendOverlayPercent;
  let elExtendOverlayLabel, elExtendOverlayElapsed;

  // Result blob/URL/job-id bookkeeping for Save/Extend-again.
  let currentResultBlob = null;
  let currentResultUrl = null;
  let currentJobId = null;

  // ---------------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------------

  function setStatus(text) {
    elStatusMsg.textContent = text;
  }

  function setError(text) {
    if (text) {
      elErrorMsg.textContent = text;
      elErrorMsg.hidden = false;
    } else {
      elErrorMsg.textContent = '';
      elErrorMsg.hidden = true;
    }
  }

  /** True once a source video is loaded. */
  function updateSubmitEnabled() {
    elSubmitBtn.disabled = !elSourceFile.files[0];
  }

  // ---------------------------------------------------------------------------
  // Source file selection (file input, drag-and-drop) — mirrors style.js's
  // setupBeforeDropTarget()/setSourceFile(), adapted for a single video input
  // with no paste support (pasting a video file is not a realistic browser flow
  // the way pasting a screenshot/image is).
  // ---------------------------------------------------------------------------

  function setSourceFile(file) {
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(file);
    elSourceFile.files = dataTransfer.files;
    elSourceFile.dispatchEvent(new Event('change'));
  }

  function extractDroppedVideo(dataTransfer) {
    if (dataTransfer.files && dataTransfer.files.length > 0) {
      return dataTransfer.files[0];
    }
    if (dataTransfer.items) {
      for (const item of dataTransfer.items) {
        if (item.kind === 'file') {
          const file = item.getAsFile();
          if (file) return file;
        }
      }
    }
    return null;
  }

  function setupDropzone() {
    // Belt-and-suspenders window-level guard (mirrors style.js's
    // setupBeforeDropTarget()): without this pair, a drop that misses the
    // dropzone falls through to the browser/WKWebView default of navigating
    // the whole window to the dropped file, tearing down the app.
    window.addEventListener('dragover', event => event.preventDefault());
    window.addEventListener('drop', event => event.preventDefault());

    const activate = event => {
      event.preventDefault();
      elDropzone.classList.add('drop-active');
    };
    elDropzone.addEventListener('dragenter', activate);
    elDropzone.addEventListener('dragover', activate);
    elDropzone.addEventListener('dragleave', event => {
      if (!elDropzone.contains(event.relatedTarget)) {
        elDropzone.classList.remove('drop-active');
      }
    });
    elDropzone.addEventListener('drop', event => {
      event.preventDefault();
      elDropzone.classList.remove('drop-active');
      const file = extractDroppedVideo(event.dataTransfer);
      if (file) {
        setError(null);
        setSourceFile(file);
      } else {
        setError('Could not read the dropped item. Drag a video file, or click Choose Video.');
      }
    });

    elChooseBtn.addEventListener('click', () => elSourceFile.click());
  }

  // ---------------------------------------------------------------------------
  // Video-extend progress overlay (time-based estimate — no real-step data;
  // see module docstring). Mirrors style.js's startStyleOverlay()/
  // setStyleOverlayPercent()/etc. almost verbatim, renamed to an "Extend" prefix.
  // ---------------------------------------------------------------------------

  let extendOverlayState = null;
  let extendOverlayRaf = null;

  function formatElapsedClock(ms) {
    const totalSeconds = Math.max(0, Math.floor(ms / 1000));
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}:${String(seconds).padStart(2, '0')}`;
  }

  function setExtendOverlayPercent(percent) {
    const clamped = Math.max(0, Math.min(100, percent));
    const sweepDeg = clamped * 3.6;
    const midDeg = sweepDeg / 2;
    elExtendOverlayRing.style.background =
      `conic-gradient(from -90deg, #2f6bff 0deg, #8b3cf0 ${midDeg}deg, ` +
      `#e24bf2 ${sweepDeg}deg, rgba(255,255,255,0.14) ${sweepDeg}deg 360deg)`;
    elExtendOverlayPercent.textContent = `${Math.round(clamped)}%`;
  }

  function stopExtendOverlayAnimation() {
    if (extendOverlayRaf !== null) {
      cancelAnimationFrame(extendOverlayRaf);
      extendOverlayRaf = null;
    }
  }

  /** Start the video-extend overlay: a single time-based percent estimate + live elapsed clock. */
  function startExtendOverlay() {
    stopExtendOverlayAnimation();
    extendOverlayState = { phase: 'queued', queuedStart: performance.now(), runningStart: null, displayPercent: 0 };

    // No backdrop image: unlike Apply Style (which has a still source photo to
    // blur), the source here is a video — grabbing a poster frame would need a
    // canvas capture for little visual payoff on a short-lived overlay, so the
    // backdrop stays hidden and the dim scrim (.develop-overlay::after) shows
    // over the plain background instead.
    elExtendOverlayBackdrop.hidden = true;

    elExtendOverlayLabel.textContent = 'Queued…';
    elExtendOverlayElapsed.textContent = '0:00';
    setExtendOverlayPercent(0);
    elExtendOverlay.hidden = false;

    const tick = () => {
      if (!extendOverlayState) return;
      const now = performance.now();
      const start =
        extendOverlayState.phase === 'running' && extendOverlayState.runningStart !== null
          ? extendOverlayState.runningStart
          : extendOverlayState.queuedStart;
      const elapsed = now - start;
      const tau = EXTEND_OVERLAY_EXPECTED_MS / 3;
      const percent = EXTEND_OVERLAY_MIN_PCT + (EXTEND_OVERLAY_MAX_PCT - EXTEND_OVERLAY_MIN_PCT) * (1 - Math.exp(-elapsed / tau));
      extendOverlayState.displayPercent = Math.max(extendOverlayState.displayPercent, percent);
      setExtendOverlayPercent(extendOverlayState.displayPercent);
      elExtendOverlayElapsed.textContent = formatElapsedClock(now - extendOverlayState.queuedStart);
      extendOverlayRaf = requestAnimationFrame(tick);
    };
    extendOverlayRaf = requestAnimationFrame(tick);
  }

  function setExtendOverlayPhase(status) {
    if (!extendOverlayState) return;
    if (status === 'running') {
      if (extendOverlayState.phase !== 'running') {
        extendOverlayState.phase = 'running';
        extendOverlayState.runningStart = performance.now();
      }
      elExtendOverlayLabel.textContent = 'Extending video…';
    } else if (status === 'queued') {
      elExtendOverlayLabel.textContent = 'Queued…';
    }
  }

  function finishExtendOverlaySuccess() {
    stopExtendOverlayAnimation();
    if (!extendOverlayState) return;
    elExtendOverlayLabel.textContent = 'Done';
    setExtendOverlayPercent(100);
    setTimeout(() => {
      elExtendOverlay.hidden = true;
      extendOverlayState = null;
    }, EXTEND_OVERLAY_SUCCESS_HIDE_DELAY_MS);
  }

  function hideExtendOverlay() {
    stopExtendOverlayAnimation();
    elExtendOverlay.hidden = true;
    extendOverlayState = null;
  }

  // ---------------------------------------------------------------------------
  // Submission + polling
  // ---------------------------------------------------------------------------

  /**
   * Build a VideoExtendSpecBody-shaped object (minus source_path/file) from the
   * form — field names/types match xgen.api.schemas.VideoExtendSpecBody exactly:
   * prompt (str|None), frames/fps/seed/width/height (int|None).
   */
  function buildExtendSpec() {
    const spec = {};
    const prompt = elPrompt.value.trim();
    if (prompt) spec.prompt = prompt;
    // backend is always sent ("local" default preserves prior behaviour; "cloud"
    // routes the continuation clip through the AtlasCloud Wan 2.7 i2v provider).
    spec.backend = elBackend.value;
    if (elFrames.value !== '') spec.frames = parseInt(elFrames.value, 10);
    if (elFps.value !== '') spec.fps = parseInt(elFps.value, 10);
    if (elSeed.value !== '') spec.seed = parseInt(elSeed.value, 10);
    if (elWidth.value !== '') spec.width = parseInt(elWidth.value, 10);
    if (elHeight.value !== '') spec.height = parseInt(elHeight.value, 10);
    return spec;
  }

  function resetResultArea() {
    elResultVideo.hidden = true;
    elResultVideo.removeAttribute('src');
    elResultFrame.classList.remove('has-result');
    elResultPlaceholder.hidden = false;
    elResultPlaceholder.textContent = 'Choose a source video and press Extend Video';
    elResultActions.hidden = true;
    currentResultBlob = null;
    currentResultUrl = null;
    currentJobId = null;
  }

  async function submitExtend(event) {
    event.preventDefault();
    setError(null);

    const file = elSourceFile.files[0];
    if (!file) {
      setError('Choose a source video first.');
      return;
    }

    // #113: buffer the bytes BEFORE the FormData exists, so an unreadable
    // source fails here with an actionable message in the page's own error
    // banner instead of being posted as an empty body (which the server can
    // only report as "spec Field required" — the wrong field entirely). Source
    // videos are the largest uploads any page sends, so they are also the most
    // likely to sit on an external volume that went away. Done before the
    // "Extending video…" pane setup below, so this early return has no UI state
    // to unwind. readFileForUpload() lives in the shared /upload-bytes.js
    // module loaded by video.html.
    let fileBytes;
    setStatus('Reading file…');
    try {
      fileBytes = await readFileForUpload(file);
    } catch (err) {
      setError(err.message);
      setStatus('');
      return;
    }

    const spec = buildExtendSpec();
    const formData = new FormData();
    formData.append('spec', JSON.stringify(spec));
    // The third argument is required: the server derives the upload's extension
    // from the part's filename — see _safe_upload_suffix in xgen/api/deps.py. A
    // Blob appended without it would arrive as "blob" and lose the .mp4/.mov
    // suffix.
    formData.append('file', fileBytes, file.name);

    elSubmitBtn.disabled = true;
    resetResultArea();
    elResultPlaceholder.textContent = 'Extending video…';
    setStatus('Submitting…');
    startExtendOverlay();

    let jobId;
    try {
      const resp = await fetch('/v1/video/extend', { method: 'POST', body: formData });
      if (!resp.ok) {
        const detail = await resp.text();
        setError(`Submit failed (${resp.status}): ${detail}`);
        updateSubmitEnabled();
        setStatus('');
        hideExtendOverlay();
        return;
      }
      const body = await resp.json();
      jobId = body.job_id;
    } catch (err) {
      setError(`Network error: ${err.message}`);
      updateSubmitEnabled();
      setStatus('');
      hideExtendOverlay();
      return;
    }

    setStatus(`Job ${jobId} queued…`);
    await pollJob(jobId);
    updateSubmitEnabled();
  }

  async function pollJob(jobId) {
    let lastActivity = Date.now();
    let lastStatus = null;

    for (;;) {
      let statusBody;
      try {
        const resp = await fetch(`/v1/jobs/${jobId}`);
        if (!resp.ok) {
          hideExtendOverlay();
          setError(`Status check failed (${resp.status}).`);
          setStatus('');
          return;
        }
        statusBody = await resp.json();
      } catch (err) {
        hideExtendOverlay();
        setError(`Network error while polling: ${err.message}`);
        setStatus('');
        return;
      }

      if (statusBody.status === 'succeeded') {
        finishExtendOverlaySuccess();
        setStatus('Succeeded — fetching result…');
        await fetchResult(jobId);
        return;
      }
      if (statusBody.status === 'failed') {
        hideExtendOverlay();
        setError(statusBody.error || 'Video-extend job failed.');
        setStatus('');
        elResultPlaceholder.textContent = 'Choose a source video and press Extend Video';
        return;
      }

      if (statusBody.status !== lastStatus) {
        lastActivity = Date.now();
        lastStatus = statusBody.status;
      } else if (Date.now() - lastActivity > POLL_STALL_TIMEOUT_MS) {
        hideExtendOverlay();
        setError('The video-extend job appears to have stalled (no progress for 10 minutes).');
        setStatus('');
        elResultPlaceholder.textContent = 'Choose a source video and press Extend Video';
        return;
      }

      setExtendOverlayPhase(statusBody.status);
      setStatus(`Job ${jobId} ${statusBody.status}…`);
      await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL_MS));
    }
  }

  async function fetchResult(jobId) {
    try {
      const resp = await fetch(`/v1/jobs/${jobId}/result`);
      if (!resp.ok) {
        const detail = await resp.text();
        setError(`Result fetch failed (${resp.status}): ${detail}`);
        setStatus('');
        elResultPlaceholder.textContent = 'Choose a source video and press Extend Video';
        return;
      }
      const blob = await resp.blob();
      elResultVideo.src = URL.createObjectURL(blob);
      elResultVideo.hidden = false;
      elResultPlaceholder.hidden = true;
      setStatus('Done.');

      currentResultBlob = blob;
      currentResultUrl = elResultVideo.src;
      currentJobId = jobId;
      elResultActions.hidden = false;
      elResultFrame.classList.add('has-result');
    } catch (err) {
      setError(`Network error fetching result: ${err.message}`);
      setStatus('');
      elResultPlaceholder.textContent = 'Choose a source video and press Extend Video';
    }
  }

  // ---------------------------------------------------------------------------
  // Save / Extend again
  // ---------------------------------------------------------------------------

  /** Format `date` as "YYYYMMDD-HHMMSS" for a download filename. */
  function formatTimestampForFilename(date) {
    const pad = n => String(n).padStart(2, '0');
    return (
      `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
      `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
    );
  }

  function resultFilenameStem() {
    return `xflux-video-extend-${formatTimestampForFilename(new Date())}`;
  }

  function triggerDownload(url, filename) {
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function saveResult() {
    if (!currentResultUrl) return;
    triggerDownload(currentResultUrl, `${resultFilenameStem()}.mp4`);
  }

  /**
   * Feed the just-produced result video back in as the new source, so a user
   * can chain continuations without a manual download+re-upload round-trip.
   * Re-fetches the result from the server (rather than reusing currentResultBlob
   * directly) so this stays correct even if blob bookkeeping ever changes.
   */
  async function extendAgain() {
    if (!currentJobId) return;
    setError(null);
    try {
      const resp = await fetch(`/v1/jobs/${currentJobId}/result`);
      if (!resp.ok) {
        setError(`Could not reload the result for another extension (${resp.status}).`);
        return;
      }
      const blob = await resp.blob();
      const file = new File([blob], `${resultFilenameStem()}.mp4`, { type: 'video/mp4' });
      setSourceFile(file);
    } catch (err) {
      setError(`Network error preparing "Extend again": ${err.message}`);
    }
  }

  // ---------------------------------------------------------------------------
  // Event wiring
  // ---------------------------------------------------------------------------

  document.addEventListener('DOMContentLoaded', () => {
    elForm = document.getElementById('ve-form');
    elSourceFile = document.getElementById('ve-source-file');
    elDropzone = document.getElementById('ve-dropzone');
    elDropzonePlaceholder = document.getElementById('ve-dropzone-placeholder');
    elChooseBtn = document.getElementById('ve-choose-btn');
    elSourcePreview = document.getElementById('ve-source-preview');

    elPrompt = document.getElementById('ve-prompt');
    elBackend = document.getElementById('ve-backend');
    elFrames = document.getElementById('ve-frames');
    elFps = document.getElementById('ve-fps');
    elSeed = document.getElementById('ve-seed');
    elWidth = document.getElementById('ve-width');
    elHeight = document.getElementById('ve-height');

    elSubmitBtn = document.getElementById('ve-submit-btn');
    elStatusMsg = document.getElementById('ve-status-msg');
    elErrorMsg = document.getElementById('ve-error-msg');

    elResultFrame = document.getElementById('ve-result-frame');
    elResultVideo = document.getElementById('ve-result-video');
    elResultPlaceholder = document.getElementById('ve-result-placeholder');
    elResultActions = document.getElementById('ve-result-actions');
    elSaveBtn = document.getElementById('ve-save-btn');
    elExtendAgainBtn = document.getElementById('ve-extend-again-btn');

    elExtendOverlay = document.getElementById('ve-overlay');
    elExtendOverlayBackdrop = document.getElementById('ve-overlay-backdrop');
    elExtendOverlayRing = document.getElementById('ve-overlay-ring');
    elExtendOverlayPercent = document.getElementById('ve-overlay-percent');
    elExtendOverlayLabel = document.getElementById('ve-overlay-label');
    elExtendOverlayElapsed = document.getElementById('ve-overlay-elapsed');

    setupDropzone();

    // Restore the sticky backend choice, then persist any change.
    try {
      const storedBackend = localStorage.getItem(LS_BACKEND_KEY);
      if (storedBackend && [...elBackend.options].some(o => o.value === storedBackend)) {
        elBackend.value = storedBackend;
      }
    } catch (err) {
      // Non-fatal: fall back to the markup default (local).
    }
    elBackend.addEventListener('change', () => {
      try {
        localStorage.setItem(LS_BACKEND_KEY, elBackend.value);
      } catch (err) {
        // Non-fatal: persistence is a nicety.
      }
    });

    elSourceFile.addEventListener('change', () => {
      const file = elSourceFile.files[0];
      if (file) {
        elSourcePreview.src = URL.createObjectURL(file);
        elSourcePreview.hidden = false;
        elDropzonePlaceholder.hidden = true;
        elDropzone.classList.add('has-video');
      } else {
        elSourcePreview.hidden = true;
        elSourcePreview.removeAttribute('src');
        elDropzonePlaceholder.hidden = false;
        elDropzone.classList.remove('has-video');
      }
      resetResultArea();
      updateSubmitEnabled();
    });

    elForm.addEventListener('submit', submitExtend);
    elSaveBtn.addEventListener('click', saveResult);
    elExtendAgainBtn.addEventListener('click', extendAgain);
  });
})();
