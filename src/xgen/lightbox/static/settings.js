/**
 * xFlux Settings page
 *
 * Why: A no-build client for GET/PUT /v1/settings and POST /v1/models/
 *      {warm,evict} -- lets a user control whether the develop AI models
 *      stay resident between jobs (and for how long), turn on detailed
 *      debug logging, pick the default develop quality (Fast/Balanced/
 *      Best), cap the AI-enhance (SeedVR2) output resolution, see live
 *      warm/resident-model/memory status, pick where outputs are saved
 *      (the "Output location" root — a native folder chooser inside the
 *      desktop app, a typed-path input in the browser; either way the server
 *      creates + validates the folder), and force a warm-up or free-now
 *      without leaving the browser.
 * What: On load, fetches GET /v1/settings and populates the writable
 *       controls (keep_warm, idle_ttl_seconds shown as minutes, debug_logs,
 *       default_quality, ai_enhance_max_long_edge, and the image system prompt:
 *       image_system_prompt_enabled + the positive/negative textareas) plus the
 *       read-only status block (warm_active, resident_models, active_memory_gb).
 *       The two system-prompt textareas persist on a debounced input; a focused
 *       textarea is never clobbered by a background poll. Each
 *       control issues a PUT /v1/settings on change (the idle-minutes input
 *       is debounced -- see IDLE_TTL_DEBOUNCE_MS -- so continuous
 *       typing/spinning doesn't fire a PUT per keystroke).
 *       "Warm now" / "Free memory now" POST to /v1/models/warm /
 *       /v1/models/evict, which enqueue a control job and return
 *       immediately -- this page does NOT poll the job to completion (that
 *       can take a while for a real model load); instead the status block
 *       polls GET /v1/settings every STATUS_POLL_INTERVAL_MS and picks up
 *       the change once the worker finishes.
 * Test: Open in browser at http://host:8080/settings. Toggle "Keep models
 *      warm" -> a PUT fires and the control reflects the server's response.
 *      Change the idle-minutes field -> a debounced PUT fires. Click "Warm
 *      now" -> the button briefly shows an in-flight state and the status
 *      block eventually shows warm_active=true / a non-empty resident-models
 *      list. See tests/test_serve_settings.py for the served routes (this
 *      file's HTTP contract, not its browser behaviour).
 */

'use strict';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Mirrors xgen.settings_store.MIN_IDLE_TTL_SECONDS / MAX_IDLE_TTL_SECONDS
// (30-3600s), expressed in the minutes unit this page's input uses.
const MIN_IDLE_TTL_MINUTES = 0.5;
const MAX_IDLE_TTL_MINUTES = 60;

const STATUS_POLL_INTERVAL_MS = 4000;
const IDLE_TTL_DEBOUNCE_MS = 600;
const ACTION_STATUS_HIDE_DELAY_MS = 6000;
// Debounce for the free-text image system-prompt textareas so continuous
// typing doesn't fire a PUT per keystroke (mirrors IDLE_TTL_DEBOUNCE_MS).
const SYSTEM_PROMPT_DEBOUNCE_MS = 700;

// ---------------------------------------------------------------------------
// DOM refs (resolved after DOMContentLoaded)
// ---------------------------------------------------------------------------

let elKeepWarmToggle, elIdleTtlInput, elDebugLogsToggle, elDefaultQualitySelect;
let elAiEnhanceMaxLongEdgeSelect;
let elImageSystemPromptEnabledToggle, elImageSystemPromptInput, elImageNegativePromptInput;
let elOutputRootCurrent, elOutputRootInput, elOutputRootSetBtn;
let elOutputRootBrowserRow, elOutputRootDesktopRow, elOutputRootChooseBtn;
let elVaultRevealLink, elVaultUnlockRow, elVaultPasswordInput, elVaultUnlockBtn;
let elVaultLockedRow, elVaultLockBtn;
let elStatusWarmActive, elStatusResidentModels, elStatusActiveMemory;
let elWarmNowBtn, elFreeNowBtn, elActionStatus, elErrorMsg;

let idleTtlDebounceTimer = null;
let actionStatusHideTimer = null;
let statusPollTimer = null;
let systemPromptDebounceTimer = null;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function secondsToMinutes(seconds) {
  return Math.round((seconds / 60) * 100) / 100;
}

function minutesToSeconds(minutes) {
  return Math.round(minutes * 60);
}

function setError(message) {
  if (message) {
    elErrorMsg.textContent = message;
    elErrorMsg.hidden = false;
  } else {
    elErrorMsg.hidden = true;
    elErrorMsg.textContent = '';
  }
}

function setActionStatus(message) {
  if (actionStatusHideTimer) clearTimeout(actionStatusHideTimer);
  if (!message) {
    elActionStatus.hidden = true;
    elActionStatus.textContent = '';
    return;
  }
  elActionStatus.textContent = message;
  elActionStatus.hidden = false;
  actionStatusHideTimer = setTimeout(() => { elActionStatus.hidden = true; }, ACTION_STATUS_HIDE_DELAY_MS);
}

/**
 * Apply a SettingsResponse body to the three writable controls.
 *
 * Why: Called after the initial load and after every successful PUT, so the
 *      form always reflects exactly what the server persisted (e.g. a value
 *      clamped/rejected server-side never lingers in the UI as if accepted).
 */
function applySettingsToForm(data) {
  elKeepWarmToggle.checked = !!data.keep_warm;
  elIdleTtlInput.value = String(secondsToMinutes(data.idle_ttl_seconds));
  elDebugLogsToggle.checked = !!data.debug_logs;
  if (data.default_quality) {
    elDefaultQualitySelect.value = data.default_quality;
  }
  if (data.ai_enhance_max_long_edge !== undefined && data.ai_enhance_max_long_edge !== null) {
    elAiEnhanceMaxLongEdgeSelect.value = String(data.ai_enhance_max_long_edge);
  }
  applyImageSystemPromptToForm(data);
  applyOutputRootToDisplay(data);
}

/**
 * Populate the image system-prompt controls from a SettingsResponse. Only
 * updates a textarea when it is NOT focused, so a background poll / a PUT
 * response never clobbers text the user is mid-edit on.
 */
function applyImageSystemPromptToForm(data) {
  if (elImageSystemPromptEnabledToggle && typeof data.image_system_prompt_enabled === 'boolean') {
    elImageSystemPromptEnabledToggle.checked = data.image_system_prompt_enabled;
  }
  if (elImageSystemPromptInput && typeof data.image_system_prompt === 'string'
      && document.activeElement !== elImageSystemPromptInput) {
    elImageSystemPromptInput.value = data.image_system_prompt;
  }
  if (elImageNegativePromptInput && typeof data.image_negative_prompt === 'string'
      && document.activeElement !== elImageNegativePromptInput) {
    elImageNegativePromptInput.value = data.image_negative_prompt;
  }
}

/**
 * Show the currently-active output root. Prefers output_root_effective (the
 * path actually in use right now, whether an explicit override or the default);
 * falls back to output_root or a "(default)" affordance. In the browser branch,
 * the typed input is left alone (never clobbered mid-edit) unless it's empty.
 */
function applyOutputRootToDisplay(data) {
  if (!elOutputRootCurrent) return;
  const effective = data.output_root_effective || data.output_root || '';
  if (effective) {
    elOutputRootCurrent.textContent = effective;
    // Annotate when we're on the fallback default (no explicit override set).
    if (!data.output_root) {
      elOutputRootCurrent.textContent = `${effective}  (default)`;
    }
  } else {
    elOutputRootCurrent.textContent = '(default)';
  }
}

/** Apply the live-status fields of a SettingsResponse body to the status block. */
function applyStatusToDisplay(data) {
  elStatusWarmActive.textContent = data.warm_active ? 'Yes' : 'No';
  const models = Array.isArray(data.resident_models) ? data.resident_models : [];
  elStatusResidentModels.textContent = models.length > 0 ? models.join(', ') : 'None';
  const memGb = typeof data.active_memory_gb === 'number' ? data.active_memory_gb : 0;
  elStatusActiveMemory.textContent = `${memGb.toFixed(2)} GB`;
  applyVaultToDisplay(data);
}

/**
 * Reflect the LIVE vault_unlocked state (from GET /v1/settings) onto the vault
 * affordance. Locked: show the muted "Private vault…" reveal link; unlocked:
 * hide the reveal + passphrase entry and show the discreet "🔒 Private"
 * indicator + Lock button. Called on load and from every status poll, so a
 * restart (which resets the vault to locked) is picked up without a refresh.
 */
function applyVaultToDisplay(data) {
  const unlocked = !!data.vault_unlocked;
  // Flip the purple window ring (theme.js owns <html data-vault>). Done BEFORE
  // the elVaultLockedRow bail-out so the ring still tracks the vault even if
  // this page's vault controls are absent, and so unlock/lock — which routes
  // here via loadSettings() — repaints the ring with no reload.
  if (typeof window.xfluxApplyVaultBorder === 'function') {
    window.xfluxApplyVaultBorder(unlocked);
  }
  if (!elVaultLockedRow) return;
  elVaultLockedRow.hidden = !unlocked;
  if (unlocked) {
    // Unlocked: collapse the reveal link + passphrase entry.
    if (elVaultRevealLink) elVaultRevealLink.parentElement.hidden = true;
    if (elVaultUnlockRow) elVaultUnlockRow.hidden = true;
    if (elVaultPasswordInput) elVaultPasswordInput.value = '';
  } else {
    // Locked: show the muted reveal link (passphrase row stays hidden until
    // the link is clicked — never auto-revealed).
    if (elVaultRevealLink) elVaultRevealLink.parentElement.hidden = false;
  }
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

async function fetchSettings() {
  const resp = await fetch('/v1/settings');
  if (!resp.ok) {
    throw new Error(`GET /v1/settings failed (${resp.status})`);
  }
  return resp.json();
}

async function putSettings(partial) {
  const resp = await fetch('/v1/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(partial),
  });
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(`PUT /v1/settings failed (${resp.status}): ${detail}`);
  }
  return resp.json();
}

/** Initial load: populate both the form controls and the status block. */
async function loadSettings() {
  try {
    const data = await fetchSettings();
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(`Could not load settings: ${err.message}`);
  }
}

/** Periodic background refresh: status block only -- never touches the form,
 *  so it can't clobber a value the user is mid-edit on. */
async function pollStatus() {
  try {
    const data = await fetchSettings();
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    // A transient poll failure isn't worth interrupting the user with --
    // the next tick tries again. Only surface it if it's the only signal
    // the page has (handled by loadSettings on initial failure).
  }
}

// ---------------------------------------------------------------------------
// Control handlers
// ---------------------------------------------------------------------------

async function onKeepWarmChange() {
  const desired = elKeepWarmToggle.checked;
  try {
    const data = await putSettings({ keep_warm: desired });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    elKeepWarmToggle.checked = !desired; // revert on failure
  }
}

async function onDebugLogsChange() {
  const desired = elDebugLogsToggle.checked;
  try {
    const data = await putSettings({ debug_logs: desired });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    elDebugLogsToggle.checked = !desired; // revert on failure
  }
}

async function onDefaultQualityChange() {
  const desired = elDefaultQualitySelect.value;
  try {
    const data = await putSettings({ default_quality: desired });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    await loadSettings(); // revert to server state on failure
  }
}

async function onAiEnhanceMaxLongEdgeChange() {
  const desired = parseInt(elAiEnhanceMaxLongEdgeSelect.value, 10);
  try {
    const data = await putSettings({ ai_enhance_max_long_edge: desired });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    await loadSettings(); // revert to server state on failure
  }
}

/** Master switch: enable/disable applying the persisted image system prompt. */
async function onImageSystemPromptEnabledChange() {
  const desired = elImageSystemPromptEnabledToggle.checked;
  try {
    const data = await putSettings({ image_system_prompt_enabled: desired });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    elImageSystemPromptEnabledToggle.checked = !desired; // revert on failure
  }
}

/** Debounced persist for the two free-text system-prompt textareas. */
function onImageSystemPromptInput() {
  if (systemPromptDebounceTimer) clearTimeout(systemPromptDebounceTimer);
  systemPromptDebounceTimer = setTimeout(submitImageSystemPrompt, SYSTEM_PROMPT_DEBOUNCE_MS);
}

async function submitImageSystemPrompt() {
  // "" is a valid persisted value (no directive), so send the raw text as-is.
  const partial = {
    image_system_prompt: elImageSystemPromptInput.value,
    image_negative_prompt: elImageNegativePromptInput.value,
  };
  try {
    const data = await putSettings(partial);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    await loadSettings(); // re-sync from the server on failure
  }
}

/**
 * Persist a new output root by PUTting the path (typed or picked). The server
 * creates + validates the folder and returns the normalised absolute path; a
 * 422 (un-creatable / unwritable) is surfaced and the persisted state is left
 * unchanged (we re-sync from the server on failure so nothing stale lingers).
 */
async function submitOutputRoot(path) {
  const trimmed = (path || '').trim();
  if (!trimmed) {
    return;
  }
  try {
    const data = await putSettings({ output_root: trimmed });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    if (elOutputRootInput) elOutputRootInput.value = '';
    setError(null);
  } catch (err) {
    setError(err.message);
    await loadSettings(); // revert to the server's persisted state on failure
  }
}

async function onOutputRootSetClick() {
  await submitOutputRoot(elOutputRootInput.value);
}

async function onOutputRootChooseClick() {
  // Desktop-only: open the native folder chooser (native-save.js), then PUT
  // the chosen path so the server unifies creation + validation with the
  // browser text-input branch. A null return means the user cancelled.
  if (typeof chooseOutputDirNative !== 'function') return;
  elOutputRootChooseBtn.disabled = true;
  try {
    const chosen = await chooseOutputDirNative();
    if (chosen) {
      await submitOutputRoot(chosen);
    }
  } finally {
    elOutputRootChooseBtn.disabled = false;
  }
}

/**
 * Show the right "Set folder" control: the desktop native folder chooser when
 * the pywebview bridge is available, else the browser text input + Set button.
 *
 * Why: pywebview injects window.pywebview.api ASYNCHRONOUSLY and announces it
 *      with a `pywebviewready` event — at DOMContentLoaded the native
 *      folder-picker API is frequently NOT present yet inside the desktop app.
 *      Deciding the visible row ONCE at load (the old behaviour) stranded
 *      desktop users on the browser text input: the native "Choose folder…"
 *      picker never appeared because detection had already lost the race. This
 *      function is idempotent and re-run on `pywebviewready`, so the picker
 *      upgrades in place the moment the bridge is live (mirrors native-save.js's
 *      detect-when-actually-needed contract used by the Save/Photos actions).
 * What: Toggles output-root-desktop-row / output-root-browser-row by the live
 *       hasNativeFolderPickerApi() result. Wiring of both rows' handlers is done
 *       once in DOMContentLoaded (harmless on the hidden row), so this only
 *       flips visibility.
 */
function applyOutputLocationMode() {
  const desktop =
    typeof hasNativeFolderPickerApi === 'function' && hasNativeFolderPickerApi();
  if (elOutputRootDesktopRow) elOutputRootDesktopRow.hidden = !desktop;
  if (elOutputRootBrowserRow) elOutputRootBrowserRow.hidden = desktop;
}

function onIdleTtlInput() {
  if (idleTtlDebounceTimer) clearTimeout(idleTtlDebounceTimer);
  idleTtlDebounceTimer = setTimeout(submitIdleTtl, IDLE_TTL_DEBOUNCE_MS);
}

async function submitIdleTtl() {
  let minutes = parseFloat(elIdleTtlInput.value);
  if (Number.isNaN(minutes)) {
    return;
  }
  minutes = Math.min(MAX_IDLE_TTL_MINUTES, Math.max(MIN_IDLE_TTL_MINUTES, minutes));
  const seconds = minutesToSeconds(minutes);
  try {
    const data = await putSettings({ idle_ttl_seconds: seconds });
    applySettingsToForm(data);
    applyStatusToDisplay(data);
    setError(null);
  } catch (err) {
    setError(err.message);
    // Re-sync from the server so the input doesn't keep showing a rejected value.
    await loadSettings();
  }
}

async function onWarmNowClick() {
  elWarmNowBtn.disabled = true;
  setActionStatus('Warming… loading models on the server. This can take a while.');
  try {
    await fetch('/v1/models/warm', { method: 'POST' });
    setError(null);
  } catch (err) {
    setError(`Warm request failed: ${err.message}`);
  } finally {
    elWarmNowBtn.disabled = false;
    await pollStatus();
  }
}

async function onFreeNowClick() {
  elFreeNowBtn.disabled = true;
  setActionStatus('Freeing memory…');
  try {
    await fetch('/v1/models/evict', { method: 'POST' });
    setError(null);
  } catch (err) {
    setError(`Free request failed: ${err.message}`);
  } finally {
    elFreeNowBtn.disabled = false;
    await pollStatus();
  }
}

// ---------------------------------------------------------------------------
// Private vault
// ---------------------------------------------------------------------------

/** Reveal the passphrase entry (locked -> ready-to-unlock). */
function onVaultRevealClick(event) {
  if (event) event.preventDefault();
  if (elVaultUnlockRow) elVaultUnlockRow.hidden = false;
  if (elVaultRevealLink) elVaultRevealLink.parentElement.hidden = true;
  if (elVaultPasswordInput) elVaultPasswordInput.focus();
}

/**
 * POST the passphrase to /v1/vault/unlock. The password is sent once, over
 * HTTPS-or-localhost only, and is NEVER stored in the page (cleared on success
 * AND failure). A 401 surfaces "Incorrect password"; any other error surfaces
 * its detail. On success we re-sync from the server so the affordance flips to
 * the unlocked state. Reuses the setError/re-sync idiom from submitOutputRoot.
 */
async function onVaultUnlockClick() {
  if (!elVaultPasswordInput) return;
  const password = elVaultPasswordInput.value;
  if (!password) {
    setError('Enter the vault passphrase.');
    return;
  }
  elVaultUnlockBtn.disabled = true;
  try {
    const resp = await fetch('/v1/vault/unlock', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password }),
    });
    if (!resp.ok) {
      const msg = resp.status === 401
        ? 'Incorrect password'
        : `Vault unlock failed (${resp.status})`;
      throw new Error(msg);
    }
    setError(null);
    await loadSettings(); // re-sync: flips the affordance to unlocked.
  } catch (err) {
    setError(err.message);
  } finally {
    // Never leave the passphrase lingering in the DOM, success or failure.
    elVaultPasswordInput.value = '';
    elVaultUnlockBtn.disabled = false;
  }
}

/** POST /v1/vault/lock, then re-sync (flips the affordance back to locked). */
async function onVaultLockClick() {
  elVaultLockBtn.disabled = true;
  try {
    const resp = await fetch('/v1/vault/lock', { method: 'POST' });
    if (!resp.ok) {
      throw new Error(`Vault lock failed (${resp.status})`);
    }
    setError(null);
    await loadSettings();
  } catch (err) {
    setError(err.message);
  } finally {
    elVaultLockBtn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
  elKeepWarmToggle = document.getElementById('keep-warm-toggle');
  elIdleTtlInput = document.getElementById('idle-ttl-input');
  elDebugLogsToggle = document.getElementById('debug-logs-toggle');
  elDefaultQualitySelect = document.getElementById('default-quality-select');
  elAiEnhanceMaxLongEdgeSelect = document.getElementById('ai-enhance-max-long-edge-select');
  elImageSystemPromptEnabledToggle = document.getElementById('image-system-prompt-enabled-toggle');
  elImageSystemPromptInput = document.getElementById('image-system-prompt-input');
  elImageNegativePromptInput = document.getElementById('image-negative-prompt-input');
  elOutputRootCurrent = document.getElementById('output-root-current');
  elOutputRootInput = document.getElementById('output-root-input');
  elOutputRootSetBtn = document.getElementById('output-root-set-btn');
  elOutputRootBrowserRow = document.getElementById('output-root-browser-row');
  elOutputRootDesktopRow = document.getElementById('output-root-desktop-row');
  elOutputRootChooseBtn = document.getElementById('output-root-choose-btn');
  elVaultRevealLink = document.getElementById('vault-reveal-link');
  elVaultUnlockRow = document.getElementById('vault-unlock-row');
  elVaultPasswordInput = document.getElementById('vault-password-input');
  elVaultUnlockBtn = document.getElementById('vault-unlock-btn');
  elVaultLockedRow = document.getElementById('vault-locked-row');
  elVaultLockBtn = document.getElementById('vault-lock-btn');
  elStatusWarmActive = document.getElementById('status-warm-active');
  elStatusResidentModels = document.getElementById('status-resident-models');
  elStatusActiveMemory = document.getElementById('status-active-memory');
  elWarmNowBtn = document.getElementById('warm-now-btn');
  elFreeNowBtn = document.getElementById('free-now-btn');
  elActionStatus = document.getElementById('settings-action-status');
  elErrorMsg = document.getElementById('settings-error');

  elKeepWarmToggle.addEventListener('change', onKeepWarmChange);
  elDebugLogsToggle.addEventListener('change', onDebugLogsChange);
  elDefaultQualitySelect.addEventListener('change', onDefaultQualityChange);
  elAiEnhanceMaxLongEdgeSelect.addEventListener('change', onAiEnhanceMaxLongEdgeChange);
  if (elImageSystemPromptEnabledToggle) {
    elImageSystemPromptEnabledToggle.addEventListener('change', onImageSystemPromptEnabledChange);
  }
  if (elImageSystemPromptInput) {
    elImageSystemPromptInput.addEventListener('input', onImageSystemPromptInput);
  }
  if (elImageNegativePromptInput) {
    elImageNegativePromptInput.addEventListener('input', onImageSystemPromptInput);
  }
  elIdleTtlInput.addEventListener('input', onIdleTtlInput);
  elWarmNowBtn.addEventListener('click', onWarmNowClick);
  elFreeNowBtn.addEventListener('click', onFreeNowClick);

  // Private vault: reveal link -> passphrase entry -> unlock; lock button.
  if (elVaultRevealLink) elVaultRevealLink.addEventListener('click', onVaultRevealClick);
  if (elVaultUnlockBtn) elVaultUnlockBtn.addEventListener('click', onVaultUnlockClick);
  if (elVaultPasswordInput) {
    elVaultPasswordInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); onVaultUnlockClick(); }
    });
  }
  if (elVaultLockBtn) elVaultLockBtn.addEventListener('click', onVaultLockClick);

  // Output location: wire BOTH the desktop native-picker and the browser
  // text-input paths once (each handler is a no-op while its row is hidden),
  // then let applyOutputLocationMode() choose which row is visible. The desktop
  // bridge (window.pywebview.api) is injected asynchronously, so re-run the
  // choice on `pywebviewready` — otherwise the native "Choose folder…" picker
  // never appears inside the app (detection loses the race at DOMContentLoaded).
  if (elOutputRootChooseBtn) elOutputRootChooseBtn.addEventListener('click', onOutputRootChooseClick);
  if (elOutputRootSetBtn) elOutputRootSetBtn.addEventListener('click', onOutputRootSetClick);
  if (elOutputRootInput) {
    elOutputRootInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); onOutputRootSetClick(); }
    });
  }
  applyOutputLocationMode();
  window.addEventListener('pywebviewready', applyOutputLocationMode);

  loadSettings();
  statusPollTimer = setInterval(pollStatus, STATUS_POLL_INTERVAL_MS);
});
