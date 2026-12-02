/**
 * xgen Improve page
 *
 * Why: A no-build client for the RAW-develop pipeline (POST /v1/develop). Lets
 *      a user upload a photo (via the Upload button, drag-and-drop, or
 *      paste), tune crop/white-balance/dehaze/sharpen/lens-upgrade/
 *      generative-removal/generative-ai-enhance controls, submit a develop
 *      job, and inspect the before/after result at the pixel level with a
 *      synchronised zoom/pan viewer, without leaving the browser. Lens
 *      upgrade, white balance (auto), and mild dehaze/sharpen are enabled by
 *      default (see applyDefaultEnabledSettings()) so a fresh Develop with no
 *      user interaction already improves the photo. The develop job itself
 *      always writes PNG (no output-format control in this UI any more —
 *      see buildSpec()); JPEG/TIFF are available on demand via Save As
 *      (saveAsFormat()), which re-encodes server-side through
 *      GET /v1/jobs/{id}/result?format=.... On Chromium-family browsers
 *      (feature-detected via HAS_DIRECTORY_PICKER), Save/Save As can also
 *      write straight into a remembered folder via the File System Access
 *      API instead of the browser's Downloads folder — see the "Save
 *      persistence" section (chooseSaveDirectory(), saveResult()). The
 *      chosen folder (an IndexedDB-persisted FileSystemDirectoryHandle) and
 *      format (a localStorage string) are both remembered across reloads;
 *      Safari/Firefox lack the API and silently keep today's plain
 *      `<a download>` behaviour (still remembering the format). Inside the
 *      xflux desktop app, `<a download>` never reaches the Downloads
 *      folder — pywebview's embedded WKWebView treats it as a plain
 *      navigation and replaces the whole window with the raw image — so
 *      saveResult() feature-detects `window.pywebview.api.save_image`
 *      (exposed only inside the desktop app; see xgen/desktop/launcher.py's
 *      _DesktopApi) and routes Save/Save As through a native "Save As…"
 *      dialog + direct file write instead, ahead of both the File System
 *      Access API and the `<a download>` fallback (see saveViaNativeApi()).
 *      A separate "Save to Photos" toolbar button (#save-photos-btn) imports
 *      the result straight into the macOS Photos library via the same
 *      desktop bridge's save_to_photos method (see saveToPhotos()); it has
 *      no browser equivalent, so it stays `hidden` outside the desktop app
 *      (hasNativePhotosApi(), checked once at DOMContentLoaded). Both native
 *      bridge calls live in the shared native-save.js (loaded before this
 *      file — see improve.html), which the Lightbox gallery (app.js) also
 *      uses for the same two actions on its own images.
 * What: Builds a DevelopSpec-shaped JSON object from the form controls
 *       (omitting unset/default fields so it validates against
 *       xgen.develop.pipeline.DevelopSpec), submits it as multipart/form-data
 *       (`file` + `spec` parts) to POST /v1/develop, polls GET /v1/jobs/{id}
 *       until a terminal status (showing a live elapsed clock and per-stage
 *       timing in the progress overlay — see startDevelopOverlay()), then
 *       downloads GET /v1/jobs/{id}/result and displays it next to the
 *       original upload in the zoom/pan viewer. The Before pane is
 *       zoom/pan + drag-drop + paste only (no click-to-upload — use the
 *       Upload button); the After pane's image, once a result exists, is
 *       itself a one-click Save (saveResult()). A "Save" toolbar button
 *       (#save-result-btn, disabled until a result is showing) silently
 *       reuses the remembered format + save folder (see saveResult());
 *       "Save As" (#save-as-btn) opens a small anchored popover
 *       (#save-as-menu) offering JPEG/PNG/TIFF plus a "Save to folder…" item
 *       (#save-as-change-folder, shown only when the browser supports the
 *       File System Access API) to pick or change the remembered folder.
 *       "Save to Photos" (#save-photos-btn, desktop-only) imports the
 *       result into Apple Photos (saveToPhotos()). "Copy" (#copy-result-btn,
 *       disabled in lockstep with Save so it can never quietly copy the
 *       Before image) puts the AFTER pane's PNG on the system clipboard via
 *       the shared copy-image.js helper — that path needs no native bridge,
 *       since unlike `<a download>` the async Clipboard API does work inside
 *       the desktop app's WKWebView (see copyResult()).
 * Test: Open in browser at http://host:8080/improve; press Upload (or drag a
 *       file onto the Before pane, or paste one), submit, verify status text
 *       and the elapsed clock update while queued/running, the after-image
 *       appears in the viewer on success, clicking it downloads the result,
 *       Save/Save As become enabled, Save As offers JPEG/PNG/TIFF,
 *       "Save to Photos" stays hidden (no window.pywebview in a real
 *       browser), and scrolling/dragging one pane moves both panes
 *       identically. See tests/test_serve_improve.py for the served routes
 *       (this file's HTTP contract, not its browser behaviour).
 */

'use strict';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const POLL_INTERVAL_MS = 1000;
// Give up ONLY after this long with no status/progress change. The server is
// authoritative and generative develops can run many minutes (more so under
// machine load), so a slow-but-still-progressing job must never be abandoned
// early — a fixed wall-clock timeout was cutting real jobs off before they
// finished. Only a genuinely stalled job (no activity for this whole window,
// e.g. a wedged worker) is treated as dead.
const POLL_STALL_TIMEOUT_MS = 10 * 60 * 1000; // 10 minutes of inactivity

// Estimated develop-overlay durations (see startDevelopOverlay() docstring):
// used only as a FALLBACK while GET /v1/jobs/{id} has not yet reported a real
// (step, total_steps) pair for the current diffusion pass -- true for every
// deterministic stage (load/crop/white_balance/dehaze/lens/sharpen/encode)
// and for the two model-load stages (removing_load/enhance_load), since none
// of those carry step counts. See recordDevelopOverlayStage() for the
// handoff from this time-based estimate to real per-step progress.
const DEVELOP_OVERLAY_SHORT_MS = 4000; // deterministic pipeline (no generative pass)
const DEVELOP_OVERLAY_LONG_MS = 180000; // ai_enhance / generative removal pass
const DEVELOP_OVERLAY_SUCCESS_HIDE_DELAY_MS = 260;
// Once GET /v1/jobs/{id} reports a real (step, total_steps) pair for the
// current diffusion pass, the ring is driven by step/total instead of the
// time estimate above -- mapped onto this range rather than 0-100 so the
// ring reads as "already underway" the instant real steps arrive (never
// starts back near 0%) and so it never visually completes before the job's
// status actually flips to 'succeeded'. The same MIN_PCT also caps the
// time-based fallback creep (see tick() below) so a deterministic-only
// develop, or the long silent model-load before the first diffusion step,
// never looks anywhere close to done.
const DEVELOP_OVERLAY_REAL_MIN_PCT = 8;
const DEVELOP_OVERLAY_REAL_MAX_PCT = 92;
// Per-frame lerp factor easing the displayed percent toward the real-progress
// target (real step/total only updates ~1/poll, so this smooths the jump).
const DEVELOP_OVERLAY_REAL_EASE_RATE = 0.12;

// Tuned lens-upgrade strengths, applied by applyLensUpgradeDefaults() (the
// "Apply tuned defaults" button and the lens row's onEnable hook).
//
// Measured on a 2400x1600 dark-subject-on-bright-sky fixture, against a source
// edge-rim baseline of +0.0089: clarity's rim contribution scales linearly with
// its strength (0.10 -> +0.0106, 0.25 -> +0.0203, 0.40 -> +0.0301), making it
// the single largest remaining halo source, so it sits at 0.10. acutance is
// halo-safe since #65 but at 0.40 was a strong micro-contrast push stacked on
// top of the separate sharpen stage, and tone at 0.20 was the measured source
// of the "amplified colour and contrast" look — both halved. defringe and
// vibrance measured harmless (rim and chroma unchanged) and are as they were.
// The full chain at these values measures rim +0.0090 (baseline +0.0089), fine
// detail 94.1%, sky grain 99.3%.
const LENS_UPGRADE_DEFAULTS = {
  defringe: 0.2,
  clarity: 0.1,
  tone: 0.1,
  vibrance: 0.1,
  acutance: 0.2,
};

const ZOOM_MIN = 0.1;
const ZOOM_MAX = 20;
const ZOOM_BUTTON_FACTOR = 1.25;
const ZOOM_WHEEL_FACTOR = 1.1;

// ---------------------------------------------------------------------------
// DOM refs (resolved after DOMContentLoaded)
// ---------------------------------------------------------------------------

let elForm, elSourceFile, elSubmitBtn, elDevelopQualitySelect;
let elCropAspectRatio, elCropStagedIndicator, elCropStagedSize, elCropStagedClear;
let elWbAuto, elWbTemp, elWbTempOut, elWbTint, elWbTintOut;
let elDehaze, elDehazeOut, elSharpen, elSharpenOut;
let elUpgradeLensBtn, elResetDefaultsBtn;
let elLensSliders; // { defringe: {input, output}, ... }
let elRemoveInstruction;
let elAiEnhanceInstruction, elAiEnhanceModeRadios;
let elAiEnhanceAmount, elAiEnhanceAmountOut;
let elAiEnhanceFaithfulFields, elAiEnhanceCreativeFields;
let elAiEnhanceUpscale, elAiEnhanceSoftness, elAiEnhanceSoftnessOut;
let elAiEnhanceTextGuard, elAiEnhanceTextGuardStrength, elAiEnhanceTextGuardStrengthOut;
let elAiEnhanceTextGuardStrengthLabel;
let elAiEnhanceBlend, elAiEnhanceBlendOut;
let elStatusMsg, elErrorMsg;
let elBeforeFrame, elAfterFrame, elBeforeImg, elAfterImg, elBeforePlaceholder, elAfterPlaceholder;
let elZoomOutBtn, elZoomInBtn, elZoomFitBtn, elZoom100Btn, elZoomLevel;
let elUploadBtn, elSaveResultBtn, elSavePhotosBtn, elCopyResultBtn;
let elSaveAsBtn, elSaveAsMenu, elSaveAsFormatBtns;
let elSaveAsChangeFolder, elSaveAsFolderDivider;
let elCropToViewBtn;
let elDevelopOverlay, elDevelopOverlayBackdrop, elDevelopOverlayRing, elDevelopOverlayPercent, elDevelopOverlayLabel;
let elDevelopOverlayElapsed, elDevelopOverlayStageElapsed, elDevelopOverlayStageSummary;

// Result blob/URL/job-id bookkeeping for Save/Save As — see fetchResult()
// and saveResult(). currentResultUrl is always the SAME object URL already
// assigned to elAfterImg.src (never a second blob), so there is nothing
// extra to revoke when it changes. currentJobId is the develop job that
// produced the currently-shown result — Save/Save As need it to build the
// GET /v1/jobs/{id}/result?format=... URL.
let currentResultBlob = null;
let currentResultUrl = null;
let currentJobId = null;

// Collapsible setting-row enable checkboxes (buildSpec() gates on these) and
// their row controllers (see setupSettingRow()), keyed by row name. (Crop
// no longer has a collapsible row -- it is staged directly from the viewer
// toolbar's "Crop to view" button; see `stagedCrop` below.)
let elLensEnable, elAiEnhanceEnable, elWbEnable, elDehazeEnable, elRemovalEnable;
let settingRows; // { lens: {isEnabled, setEnabled}, aiEnhance: {...}, wb: {...}, ... }

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Parse an "A:B" aspect preset string into a [A, B] integer tuple. */
function parseAspect(value) {
  const parts = value.split(':').map(part => parseInt(part, 10));
  if (parts.length !== 2 || parts.some(n => Number.isNaN(n))) return null;
  return parts;
}

/**
 * Return the [W, H] tuple for the toolbar's crop aspect-ratio constraint, or
 * null when "Free" is selected (no constraint -- "Crop to view" uses the
 * visible region's own aspect, unmodified).
 */
function currentCropAspectRatio() {
  if (elCropAspectRatio.value === 'free') return null;
  return parseAspect(elCropAspectRatio.value);
}

/**
 * Fetch GET /v1/settings and set the Quality selector's initial value to the
 * server's persisted default_quality, if the request succeeds.
 *
 * Why: The Quality selector's out-of-the-box value should match whatever the
 *      user configured as their default on the Settings page, not a
 *      hardcoded guess baked into this file — this page and Settings must
 *      never drift out of sync. A failed fetch (offline settings store,
 *      transient error) is not worth surfacing as a page error — the
 *      select's own HTML default ("balanced", matching
 *      settings_store.DEFAULT_QUALITY) is a reasonable fallback and the user
 *      can still change it manually before submitting.
 * What: Awaits fetch('/v1/settings'); on a 2xx response with a
 *       default_quality field, sets elDevelopQualitySelect.value to it.
 *       Any failure (network error, non-2xx, missing field) is swallowed.
 * Test: See tests/test_serve_improve.py for the served page's markup (this
 *      function's browser behaviour is not covered by the Python test
 *      suite).
 */
async function loadDefaultQuality() {
  try {
    const resp = await fetch('/v1/settings');
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.default_quality) {
      elDevelopQualitySelect.value = data.default_quality;
    }
  } catch (err) {
    // Offline/transient failure — keep the select's own HTML default.
  }
}

/** Return the currently-selected AI-enhance mode ("faithful" | "creative"). */
function currentAiEnhanceMode() {
  for (const radio of elAiEnhanceModeRadios) {
    if (radio.checked) return radio.value;
  }
  return 'faithful';
}

/**
 * Map the "Rework amount" slider (0 = less change .. 1 = more change) to
 * mflux's image_strength (the fraction of the ORIGINAL photo to PRESERVE —
 * verified against mflux's own config.py: HIGHER strength starts denoising
 * LATER, runs FEWER steps, and stays CLOSER to the source; 0.0 ~= full
 * re-render from noise, 1.0 ~= untouched).
 *
 * Why: A raw image_strength control would be backwards for users (moving the
 *      slider right, toward "more rework", would have to mean a LOWER
 *      strength number) and unsafe (below ~0.80 identity starts to drift; a
 *      slider that can reach 0.0 could produce the old, inverted default's
 *      near-total hallucination). Exposing a friendly 0-1 "rework amount"
 *      and mapping it server-side-shaped here keeps the UI direction
 *      intuitive while clamping the actual dispatched strength to a safe,
 *      empirically-verified band.
 * What: Returns Math.min(0.95, Math.max(0.75, 0.95 - 0.20 * r)). r=0 -> 0.95
 *       (barely touched); r=0.35 (the slider's default) -> 0.88 (the
 *       proven, faithful-yet-visibly-sharper sweet spot — matches
 *       xgen.develop.pipeline._AI_ENHANCE_CREATIVE_AMOUNT); r=1 -> 0.75
 *       (the strongest rework still considered safe).
 * Test: reworkToImageStrength(0) === 0.95; reworkToImageStrength(0.35) is
 *       approx 0.88; reworkToImageStrength(1) === 0.75.
 */
function reworkToImageStrength(r) {
  return Math.min(0.95, Math.max(0.75, 0.95 - 0.2 * r));
}

/** Format the "Rework amount" slider (0-1) as a friendly percentage, e.g. "35%". */
function updateAiEnhanceAmountOutput() {
  const r = parseFloat(elAiEnhanceAmount.value);
  elAiEnhanceAmountOut.textContent = `${Math.round(r * 100)}%`;
}

/** Format the "Softness" slider (0-1) as a friendly percentage, e.g. "20%". */
function updateAiEnhanceSoftnessOutput() {
  const s = parseFloat(elAiEnhanceSoftness.value);
  elAiEnhanceSoftnessOut.textContent = `${Math.round(s * 100)}%`;
}

/** Format the "Text guard strength" slider (0-1) as a friendly percentage, e.g. "100%". */
function updateAiEnhanceTextGuardStrengthOutput() {
  const s = parseFloat(elAiEnhanceTextGuardStrength.value);
  elAiEnhanceTextGuardStrengthOut.textContent = `${Math.round(s * 100)}%`;
}

// #119: DevelopSpec.ai_enhance_blend's own default (_AI_ENHANCE_DEFAULT_BLEND
// in xgen/develop/pipeline.py) and the #ai-enhance-blend markup default.
// buildSpec() omits the field at this value so the server default stays the
// single source of truth.
const AI_ENHANCE_DEFAULT_BLEND = 0.5;

/** Format the "Plain-upscale blend" slider (0-1) as a friendly percentage, e.g. "50%". */
function updateAiEnhanceBlendOutput() {
  const b = parseFloat(elAiEnhanceBlend.value);
  elAiEnhanceBlendOut.textContent = `${Math.round(b * 100)}%`;
}

/**
 * Show/enable the "Text guard strength" slider only when the "Preserve text
 * & fine detail" checkbox is checked.
 *
 * Why: The strength slider is meaningless (and buildSpec() never reads it)
 *      once the guard checkbox is unchecked — hiding it avoids dead UI.
 * What: Toggles the `hidden` attribute on
 *       #ai-enhance-text-guard-strength-label and the slider's `disabled`
 *       based on elAiEnhanceTextGuard.checked.
 */
function updateAiEnhanceTextGuardUI() {
  const enabled = elAiEnhanceTextGuard.checked;
  elAiEnhanceTextGuardStrengthLabel.hidden = !enabled;
  elAiEnhanceTextGuardStrength.disabled = !enabled;
}

/**
 * Build a DevelopSpec-shaped object from the current form state.
 *
 * Why: The backend's DevelopSpec model_validator rejects crop+crop_aspect
 *      both set and remove_mask+remove_instruction both set — so the client
 *      must never send a combination that would trip those guards. Each
 *      remaining setting lives behind its own collapsible-row enable
 *      checkbox (see setupSettingRow()) — an unchecked row must contribute
 *      nothing to the spec at all, even if its (hidden) controls hold a
 *      non-default value from earlier tinkering. Crop is the one exception:
 *      it has no row/checkbox of its own any more — it is staged entirely
 *      from the viewer toolbar's "Crop to view" button (see
 *      applyCropToView()), and `stagedCrop` is the single source of truth.
 *      This UI has no output-format control at all — develop jobs always
 *      use DevelopSpec's own default (PNG); a JPEG/TIFF copy of the result
 *      is available on demand via Save As (saveAsFormat()), which re-encodes
 *      server-side without a second develop job.
 * What: Omits every field whose row is disabled, and — for enabled rows —
 *       omits fields at their DevelopSpec default (0.0 for wb_temp/wb_tint,
 *       None for dehaze/sharpen/remove_instruction/ai_enhance_instruction,
 *       the five lens fields) so the JSON payload is minimal and always
 *       valid. Sends spec.crop (an explicit [left, top, right, bottom]
 *       integer pixel box — never crop_aspect) whenever a crop is staged;
 *       omits it entirely otherwise. ai_enhance_mode is always sent
 *       explicitly when ai_enhance is on (even though "faithful" is also the
 *       backend's own default) so the choice is unambiguous regardless of
 *       future default changes. For "faithful" (SeedVR2), upscale_resolution
 *       is always sent (the select's own value, "1x"/"2x") and softness is
 *       sent only when > 0 (0.0 is DevelopSpec's own default — and #119: it
 *       is mflux's INPUT pre-downsample, so a nonzero value throws away
 *       source resolution before the model runs; the page must never send
 *       one the user did not ask for). text_guard
 *       (the "Preserve text & fine detail" checkbox, default checked) is
 *       sent as `false` only when unchecked (true is DevelopSpec's own
 *       default); its strength slider is sent only when checked AND not at
 *       its default (1). ai_enhance_blend is likewise sent only when moved
 *       off AI_ENHANCE_DEFAULT_BLEND, so the server keeps owning that
 *       default. For "creative" (img2img),
 *       ai_enhance_amount is sent — never the raw #ai-enhance-amount slider
 *       value: that control is a friendly 0-1 "rework amount" (left = less
 *       change, right = more), mapped through reworkToImageStrength() to
 *       mflux's actual image_strength (fraction of the original to
 *       PRESERVE) before being sent, so the slider can never dispatch a
 *       value in the hallucination zone — and ai_enhance_instruction is
 *       sent only when non-empty. spec.quality is always sent explicitly
 *       (the Quality selector's current value — "fast"/"balanced"/"best"),
 *       even though the backend would otherwise fall back to the settings
 *       default when omitted, so the choice visible in the UI is exactly
 *       what gets dispatched regardless of a later settings-default change.
 * Test: buildSpec() never includes "output_format" or "jpeg_quality" keys
 *       regardless of form state (there is no longer a control that sets
 *       them). buildSpec() never includes "crop_aspect" (the UI no longer
 *       has a control for it).
 */
function buildSpec() {
  const spec = {};

  if (stagedCrop) {
    spec.crop = stagedCrop;
  }

  if (elWbEnable.checked) {
    if (elWbAuto.checked) {
      spec.wb_auto = true;
    } else {
      const temp = parseFloat(elWbTemp.value);
      const tint = parseFloat(elWbTint.value);
      if (temp !== 0) spec.wb_temp = temp;
      if (tint !== 0) spec.wb_tint = tint;
    }
  }

  if (elDehazeEnable.checked) {
    const dehaze = parseFloat(elDehaze.value);
    if (dehaze > 0) spec.dehaze = dehaze;

    const sharpen = parseFloat(elSharpen.value);
    if (sharpen > 0) spec.sharpen = sharpen;
  }

  if (elLensEnable.checked) {
    for (const name of Object.keys(LENS_UPGRADE_DEFAULTS)) {
      const value = parseFloat(elLensSliders[name].input.value);
      if (value > 0) spec[name] = value;
    }
  }

  if (elRemovalEnable.checked) {
    const instruction = elRemoveInstruction.value.trim();
    if (instruction) {
      spec.remove_instruction = instruction;
    }
  }

  if (elAiEnhanceEnable.checked) {
    spec.ai_enhance = true;
    const mode = currentAiEnhanceMode();
    spec.ai_enhance_mode = mode;
    if (mode === 'faithful') {
      spec.upscale_resolution = elAiEnhanceUpscale.value;
      const softness = parseFloat(elAiEnhanceSoftness.value);
      if (softness > 0) spec.softness = softness;
      if (!elAiEnhanceTextGuard.checked) {
        spec.text_guard = false;
      } else {
        const textGuardStrength = parseFloat(elAiEnhanceTextGuardStrength.value);
        if (textGuardStrength !== 1) spec.text_guard_strength = textGuardStrength;
      }
      const blend = parseFloat(elAiEnhanceBlend.value);
      if (blend !== AI_ENHANCE_DEFAULT_BLEND) spec.ai_enhance_blend = blend;
    } else {
      const rework = parseFloat(elAiEnhanceAmount.value);
      spec.ai_enhance_amount = reworkToImageStrength(rework);
      const instruction = elAiEnhanceInstruction.value.trim();
      if (instruction) spec.ai_enhance_instruction = instruction;
    }
  }

  spec.quality = elDevelopQualitySelect.value;

  return spec;
}

/** Show a status message (non-error). */
function setStatus(text) {
  elStatusMsg.textContent = text;
}

/** Show (or clear) the error message area. */
function setError(text) {
  if (text) {
    elErrorMsg.textContent = text;
    elErrorMsg.hidden = false;
  } else {
    elErrorMsg.textContent = '';
    elErrorMsg.hidden = true;
  }
}

// ---------------------------------------------------------------------------
// UI state wiring
// ---------------------------------------------------------------------------

function updateWbAutoUI() {
  const auto = elWbAuto.checked;
  elWbTemp.disabled = auto;
  elWbTint.disabled = auto;
}

/**
 * Show only the field group matching the selected AI-enhance mode
 * ("faithful" -> upscale/softness/text guard/blend; "creative" -> rework
 * amount/instruction).
 *
 * Why: Each mode's controls are only meaningful (and only read by
 *      buildSpec()) when that mode is selected — surfacing both groups at
 *      once would be confusing dead UI.
 * What: Toggles the `hidden` attribute on #ai-enhance-faithful-fields and
 *       #ai-enhance-creative-fields based on currentAiEnhanceMode().
 * Test: Check "Creative re-render" -> creative fields become visible,
 *       faithful fields hide. Check "Enhance detail (faithful)" -> the
 *       reverse.
 */
function updateAiEnhanceModeUI() {
  const faithful = currentAiEnhanceMode() === 'faithful';
  elAiEnhanceFaithfulFields.hidden = !faithful;
  elAiEnhanceCreativeFields.hidden = faithful;
  updateAiEnhanceTextGuardUI();
}

function updateRangeOutput(rangeEl, outEl) {
  outEl.textContent = parseFloat(rangeEl.value).toFixed(2);
}

/** Format a 0-1 slider value as a rounded percentage string, e.g. "20%". */
function updateLensSliderOutput(name) {
  const { input, output } = elLensSliders[name];
  output.textContent = `${Math.round(parseFloat(input.value) * 100)}%`;
}

/** Set the tuned lens-upgrade defaults into the five sliders (and their readouts). */
function applyLensUpgradeDefaults() {
  for (const [name, value] of Object.entries(LENS_UPGRADE_DEFAULTS)) {
    elLensSliders[name].input.value = String(value);
    updateLensSliderOutput(name);
  }
}

// Mild dehaze/sharpen values applied by applyDefaultEnabledSettings() below.
//
// Dehaze is the pipeline's heaviest deterministic op and the measured source of
// the "slightly smeared fine detail" symptom: on a 2400x1600
// dark-subject-on-bright-sky fixture, 0.35 retained only 78.1% of source fine
// detail and darkened the sky by -0.090 luma, where 0.15 retains 90.6% for
// -0.039. Sharpen stays at 0.2 — measured clean at any amount now that it is
// luma-only (rim flat, grain 100%, chroma exact), so it is not part of the
// softening.
const DEFAULT_DEHAZE = 0.15;
const DEFAULT_SHARPEN = 0.2;

/**
 * Enable a sensible set of develop settings on page load so a Develop run
 * with zero user interaction already improves the photo.
 *
 * Why: A first-time user who drops a photo and immediately clicks Develop
 *      should get a subtly better image out of the box (auto white balance,
 *      mild dehaze/sharpen) rather than a no-op pass. AI enhance (SeedVR2)
 *      is the primary detail-enhancement path and keeps its own HTML
 *      default; the deterministic clarity/acutance "Lens upgrade" stack is
 *      opt-in (its guided-filter clarity pass can mottle flat skies near
 *      high-contrast edges at full strength) so it starts unchecked like
 *      crop, generative removal, and AI enhance -- the user can still turn
 *      it on via its checkbox or the "Apply tuned defaults" button, which
 *      fills in LENS_UPGRADE_DEFAULTS on enable. Enabling a row is
 *      orthogonal to expanding it (see setupSettingRow's docstring), so
 *      this only flips checkboxes/values -- the accordion stays collapsed
 *      until the user wants to inspect or tune something.
 * What: Enables (checks) the white balance and dehaze/sharpen rows; turns
 *       Auto white balance on, and sets dehaze/sharpen to
 *       DEFAULT_DEHAZE/DEFAULT_SHARPEN. Lens upgrade, crop, generative
 *       removal, and AI enhance are left unchecked (their HTML defaults).
 * Test: Call on a freshly-loaded page, then call buildSpec() with no other
 *       interaction -- the result should contain wb_auto: true,
 *       dehaze 0.15, sharpen 0.2, and no defringe/clarity/tone/vibrance/
 *       acutance/crop/remove_instruction/ai_enhance keys. See
 *       tests/test_serve_improve_defaults.py, which pins these values as
 *       served.
 */
function applyDefaultEnabledSettings() {
  settingRows.wb.setEnabled(true);
  elWbAuto.checked = true;
  updateWbAutoUI();

  settingRows.dehaze.setEnabled(true);
  elDehaze.value = String(DEFAULT_DEHAZE);
  elSharpen.value = String(DEFAULT_SHARPEN);
  updateRangeOutput(elDehaze, elDehazeOut);
  updateRangeOutput(elSharpen, elSharpenOut);
}

/**
 * Restore one control to the default baked into improve.html — its `value` /
 * `checked` ATTRIBUTE, read back via defaultValue/defaultChecked/
 * defaultSelected rather than re-typed here as a JS literal.
 *
 * Why: resetToDefaults() has to return roughly a dozen controls (manual white
 *      balance, every AI-enhance field, the removal instruction, Quality) to
 *      their shipped values, and those values live in the markup — copying
 *      them into this file would create a second source of truth that drifts
 *      the first time someone edits improve.html.
 * What: checkbox/radio -> defaultChecked; <select> -> each option's
 *       defaultSelected; everything else -> defaultValue. Fires no 'input' or
 *       'change' event (a programmatic value assignment never does), so the
 *       caller owns persistence and any dependent readout refresh.
 * Test: With `<input type="range" id="x" value="0.5">` dragged to 0.9,
 *       resetControlToMarkupDefault(x) puts x.value back to "0.5".
 */
function resetControlToMarkupDefault(el) {
  if (el.tagName === 'SELECT') {
    for (const option of el.options) option.selected = option.defaultSelected;
  } else if (el.type === 'checkbox' || el.type === 'radio') {
    el.checked = el.defaultChecked;
  } else {
    el.value = el.defaultValue;
  }
}

/**
 * Page-wide "Reset to defaults": put every develop setting back to the state a
 * brand-new visitor gets, and make that survive a reload.
 *
 * Why: restoreSession() deliberately runs AFTER applyDefaultEnabledSettings()
 *      so a tuned session always wins over the shipped defaults — that is the
 *      right behaviour (a slider a user moved to 0.30 must still read 0.30
 *      tomorrow) but it has no exit. A returning user is pinned to whatever
 *      the page shipped the day they first opened it: the pre-#119 dehaze
 *      0.35 / clarity 0.25 / acutance 0.40 / tone 0.20 strengths never soften,
 *      and Lens upgrade or AI enhance stay enabled forever once either was
 *      ticked even once. This is that exit, and it is the ONLY way to reach
 *      the current shipped defaults short of clearing site data.
 * What: Turns the three opt-in ops OFF (lens, AI enhance, removal) and the two
 *       shipped-on ops back ON via applyDefaultEnabledSettings(); writes the
 *       tuned LENS_UPGRADE_DEFAULTS into the lens sliders via
 *       applyLensUpgradeDefaults() — the same call the row's own onEnable hook
 *       makes, so an OFF row still holds today's constants rather than
 *       yesterday's tuning the moment it is switched back on; returns every
 *       remaining control to its markup default; then re-applies the server's
 *       persisted Quality exactly as page load does (loadDefaultQuality()).
 *       Neither strength constant is duplicated here — both come from the
 *       functions that own them.
 *
 *       Persistence is scoped to the SETTINGS half of the session record:
 *       saveSessionSettings() rewrites only `.settings` (and re-stamps the
 *       unchanged `.stagedCrop`) on the same in-memory sessionRecord and puts
 *       it back whole, so sourceBlob/fileName/fileType, resultBlob,
 *       currentJobId and submitTimestamp are carried across untouched. The
 *       loaded photo, the staged crop, the current result and any running
 *       develop job all survive a reset — which is also why this asks for no
 *       confirmation: it destroys no data, and the whole cost of an
 *       accidental click is re-ticking at most three toggles. (The codebase
 *       reserves window.confirm for irreversible deletion of saved artefacts —
 *       see style.js's template delete and app.js — and the closest control on
 *       this page, #crop-staged-clear, discards staged work with no prompt.)
 *       The explicit save is required: assigning .checked/.value in JS fires
 *       no 'change'/'input' event, so the delegated debounced auto-save would
 *       otherwise not see the reset at all.
 * Test: Tune a slider, tick Lens upgrade, reload (settings restore), click
 *       Reset to defaults, reload again — the softened defaults come back and
 *       the Before pane still shows the same photo. See
 *       tests/test_serve_improve_reset.py.
 */
async function resetToDefaults() {
  // Ops that ship OFF. setEnabled(false) never runs the row's onEnable hook,
  // so disabling lens here cannot fight the slider write below.
  settingRows.lens.setEnabled(false);
  settingRows.aiEnhance.setEnabled(false);
  settingRows.removal.setEnabled(false);

  // Ops that ship ON: auto white balance + mild dehaze/sharpen.
  applyDefaultEnabledSettings();
  applyLensUpgradeDefaults();

  // Manual white balance: applyDefaultEnabledSettings() only sets the auto
  // checkbox, so the temp/tint sliders under it are still the user's.
  resetControlToMarkupDefault(elWbTemp);
  resetControlToMarkupDefault(elWbTint);
  updateRangeOutput(elWbTemp, elWbTempOut);
  updateRangeOutput(elWbTint, elWbTintOut);
  updateWbAutoUI();

  resetControlToMarkupDefault(elRemoveInstruction);

  for (const radio of elAiEnhanceModeRadios) resetControlToMarkupDefault(radio);
  resetControlToMarkupDefault(elAiEnhanceUpscale);
  resetControlToMarkupDefault(elAiEnhanceSoftness);
  resetControlToMarkupDefault(elAiEnhanceAmount);
  resetControlToMarkupDefault(elAiEnhanceInstruction);
  resetControlToMarkupDefault(elAiEnhanceTextGuard);
  resetControlToMarkupDefault(elAiEnhanceTextGuardStrength);
  resetControlToMarkupDefault(elAiEnhanceBlend);
  updateAiEnhanceSoftnessOutput();
  updateAiEnhanceAmountOutput();
  updateAiEnhanceTextGuardStrengthOutput();
  updateAiEnhanceBlendOutput();
  updateAiEnhanceModeUI();

  // Quality's page-load default is the Settings page's persisted
  // default_quality, not the select's own markup default — reset to the
  // markup value first so a failed fetch still lands somewhere sane, then
  // re-run the exact call DOMContentLoaded makes.
  resetControlToMarkupDefault(elDevelopQualitySelect);
  await loadDefaultQuality();

  saveSessionSettings();
  setStatus('Settings reset to defaults — your photo, crop and result are unchanged.');
}

// ---------------------------------------------------------------------------
// Collapsible setting rows (accordion: header-click open/close, fully
// decoupled from the enable checkbox)
// ---------------------------------------------------------------------------

// Every wired setting-row controller (see setupSettingRow()), used by
// closeAllDropdowns() to enforce "only one dropdown open at a time" and to
// close whatever's open on an outside click / Escape / window resize.
const settingRowControllers = [];

/** Close every setting-row dropdown except `keep` (or all, if omitted). */
function closeAllDropdowns(keep) {
  for (const controller of settingRowControllers) {
    if (controller !== keep) controller.setExpanded(false);
  }
}

/**
 * Position a `position:fixed` dropdown directly under its anchor button,
 * clamped so it never overflows the viewport on any edge — flipping above
 * the anchor when there isn't room below.
 *
 * Why: The toolbar can wrap to any row, and a caret near the right/bottom
 *      edge of the 1280×860 app window must still open a fully on-screen
 *      dropdown — clamping in JS (rather than trusting CSS alone) is the
 *      only way to guarantee that regardless of where the button lands.
 * What: Reads `anchor`'s viewport rect and `dropdown`'s natural size (after
 *       it's been unhidden, so offsetWidth/Height are real), then sets
 *       `dropdown.style.left/top` (position:fixed, see .tb-dropdown in
 *       style.css) so the box stays within an 8px margin of every edge.
 * Test: An anchor near the right edge with a 260px-wide dropdown and a
 *       1280px-wide viewport gets `left` clamped to `1280 - 8 - 260`, not
 *       the anchor's own (larger) left offset.
 */
function positionDropdown(anchor, dropdown) {
  const margin = 8;
  const rect = anchor.getBoundingClientRect();
  const dw = dropdown.offsetWidth;
  const dh = dropdown.offsetHeight;

  let left = Math.max(margin, Math.min(rect.left, window.innerWidth - margin - dw));
  let top = rect.bottom + 4;
  if (top + dh > window.innerHeight - margin) {
    top = Math.max(margin, rect.top - dh - 4);
  }
  dropdown.style.left = `${left}px`;
  dropdown.style.top = `${top}px`;
}

/**
 * Wire one develop-op toolbar split-button: a caret that opens/closes a
 * settings dropdown, plus a toggle (the `${key}-enable` checkbox, wrapped in
 * a native `<label for>`) that enables/disables the setting and drives
 * buildSpec()'s gating — independently of whether the dropdown is open.
 *
 * Why: Each develop setting (lens, white balance, dehaze/sharpen, generative
 *      removal, AI enhance) lives in its own split-button in the horizontal
 *      toolbar above the viewer (formerly a vertical accordion row — same
 *      ids, same buildSpec() contract, only the presentation moved). Opening
 *      the dropdown and enabling the setting are two independent questions —
 *      "do I want to look at/tune this op's controls" vs "should this op's
 *      values be sent at all" — so a user can open the dropdown just to
 *      inspect it without enabling the op, or enable it and immediately
 *      close the dropdown once tuned, without either action forcing the
 *      other. Only one dropdown is open at a time (closeAllDropdowns()),
 *      and it closes on an outside click, Escape, or window resize.
 * What: `key` maps to `#${key}-enable` (checkbox), `#${key}-row-header`
 *       (caret button), `#${key}-row-body` (the dropdown content, now
 *       `position:fixed` and clamped on-screen by positionDropdown()).
 *       Clicking the caret toggles the dropdown's open/closed state
 *       regardless of the checkbox. Clicking the toggle label flips the
 *       checkbox (native `<label for>` behavior — no JS needed for that
 *       part) which fires 'change' -> setEnabled(). `onEnable` (optional)
 *       runs whenever the row transitions to enabled — used by the lens row
 *       to (re)apply LENS_UPGRADE_DEFAULTS.
 * Test: Click the caret while unchecked -> dropdown becomes visible,
 *       aria-expanded="true", checkbox stays unchecked (buildSpec() still
 *       omits the setting). Click the caret again -> dropdown hides. Click
 *       the toggle label -> checkbox becomes checked, row gets
 *       'tb-item-active' class and onEnable fires, but the dropdown's
 *       open/closed state is unchanged either way. Opening a second
 *       dropdown closes the first.
 */
function setupSettingRow(key, { onEnable } = {}) {
  const row = document.querySelector(`.tb-item[data-setting="${key}"]`);
  const checkbox = document.getElementById(`${key}-enable`);
  const headerBtn = document.getElementById(`${key}-row-header`);
  const body = document.getElementById(`${key}-row-body`);

  function setExpanded(expanded) {
    if (body.hidden === !expanded) return;
    body.hidden = !expanded;
    headerBtn.setAttribute('aria-expanded', String(expanded));
    if (expanded) {
      closeAllDropdowns(controller);
      positionDropdown(headerBtn, body);
    }
  }

  function setEnabled(enabled) {
    checkbox.checked = enabled;
    row.classList.toggle('tb-item-active', enabled);
    if (enabled && onEnable) onEnable();
    saveSessionSettingsDebounced();
  }

  checkbox.addEventListener('change', () => setEnabled(checkbox.checked));
  headerBtn.addEventListener('click', () => setExpanded(body.hidden));
  // Any click anywhere inside THIS split-button (the caret, the toggle
  // label/checkbox, or the dropdown's own controls) must never bubble to
  // the document-level outside-click listener that closes open dropdowns --
  // otherwise clicking the toggle label while this row's own dropdown is
  // open would immediately close the dropdown it just opened (a real bug
  // caught by Playwright verification: opening the dropdown then flipping
  // the enable toggle closed the dropdown on the very same click). Switching
  // to a DIFFERENT row's dropdown still closes this one -- that's handled
  // explicitly by closeAllDropdowns(controller) in setExpanded() above, not
  // by this listener.
  row.addEventListener('click', event => event.stopPropagation());

  const controller = { isEnabled: () => checkbox.checked, setEnabled, setExpanded };
  settingRowControllers.push(controller);
  return controller;
}

// ---------------------------------------------------------------------------
// Source file selection (file input, drag-and-drop, paste)
// ---------------------------------------------------------------------------

/** Assign `file` to the hidden file input and dispatch a 'change' event. */
function setSourceFile(file) {
  const dataTransfer = new DataTransfer();
  dataTransfer.items.add(file);
  elSourceFile.files = dataTransfer.files;
  elSourceFile.dispatchEvent(new Event('change'));
}

/**
 * Extract an image File from a drop's dataTransfer, handling browser and macOS
 * variations. Returns a Promise<File|null>.
 *
 * Order: (1) dataTransfer.files (Finder and most direct file drags);
 * (2) the items API's getAsFile() (some browsers deliver here); (3) a URL
 * fallback for images dragged from a web page (http/https only — file:// URLs,
 * which is what Apple Photos hands over as a *promised* file, are sandboxed and
 * cannot be fetched, so those resolve to null and the caller shows guidance).
 */
async function extractDroppedImage(dataTransfer) {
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
  const uri = (dataTransfer.getData('text/uri-list') || dataTransfer.getData('URL') || '')
    .split('\n')
    .map(line => line.trim())
    .find(line => line && !line.startsWith('#'));
  if (uri && /^https?:\/\//i.test(uri)) {
    try {
      const resp = await fetch(uri);
      const blob = await resp.blob();
      if (blob.type.startsWith('image/')) {
        const name = uri.split('/').pop().split('?')[0] || 'dropped-image';
        return new File([blob], name, { type: blob.type });
      }
    } catch (_err) {
      // Fall through to the null / guidance path below.
    }
  }
  return null;
}

/**
 * Deep-link intake: if this page was opened as `?image=<gallery-relative-path>`
 * (the gallery's "Open in Improve" action — see openCurrentImageIn() in
 * app.js), fetch that image back from the gallery and hand it to
 * setSourceFile() exactly as a drop/paste would.
 *
 * Why: Lets the gallery hand its currently-open image straight into this tool
 *      with no re-download/re-upload round-trip. The gallery serves any image
 *      same-origin via GET /api/image?path=<rel> — the same route its
 *      thumbnails use — so no new server surface is needed. Mirrors
 *      extractDroppedImage()'s http(s)-URL fallback (fetch → blob → new File),
 *      but sourced from our own same-origin API rather than a dragged web URL.
 * What: Reads ?image via URLSearchParams; no-op when absent. Otherwise fetches
 *       /api/image?path=<encoded>, wraps the response blob in a File named
 *       after the path's basename, and calls setSourceFile() (which dispatches
 *       the same 'change' the file picker does). Meant to run AFTER
 *       restoreSession() so an explicit deep-link always wins over a stale
 *       saved session. Failures surface via setError() (this page's
 *       convention), leaving the user to retry with a manual upload.
 */
async function loadDeepLinkImage() {
  const rel = new URLSearchParams(window.location.search).get('image');
  if (!rel) return;
  try {
    const resp = await fetch('/api/image?path=' + encodeURIComponent(rel));
    if (!resp.ok) {
      setError(`Could not open the selected image (${resp.status}).`);
      return;
    }
    const blob = await resp.blob();
    const name = rel.split('/').pop() || 'image';
    const file = new File([blob], name, { type: blob.type || 'image/png' });
    setError(null);
    setSourceFile(file);
  } catch (err) {
    setError(`Could not open the selected image: ${err.message}`);
  }
}

/**
 * Wire the Before pane as the source-image drop / paste target (zoom/pan
 * only — NOT a click/keyboard upload target; use the Upload button instead).
 *
 * Why: The old layout had a separate "Source" panel with its own dropzone;
 *      folding that into the Before pane means there is exactly one obvious
 *      place to put a photo, and it doubles as the comparison view. Dropping
 *      or pasting a new image must work identically whether the pane is
 *      empty or already showing a previous photo (setSourceFile() always
 *      replaces the current source). Click-to-upload was removed from this
 *      pane (it collided with the pan-drag gesture and was easy to trigger
 *      by accident while zooming/panning) — #upload-btn in the viewer
 *      toolbar is now the only click/keyboard path to the file picker.
 * What: drag/drop and paste land on elBeforeFrame and call setSourceFile()
 *       via the existing extractDroppedImage() extraction logic (unchanged).
 *       Zoom/pan on the frame is wired separately in setupViewer() (plain
 *       pan, no onTap callback for this frame).
 * Test: drop a file anywhere on the Before pane (empty or already loaded) ->
 *       it replaces the preview. Paste an image -> same. Click the pane
 *       (without dragging) -> nothing happens (no file picker). Drag to pan
 *       a loaded image -> works as before.
 */
function setupBeforeDropTarget() {
  // Prevent the browser from navigating away / opening the file when a drop
  // lands anywhere outside the Before pane (a near-miss otherwise replaces
  // the page, which reads as "drag-and-drop is broken").
  window.addEventListener('dragover', event => event.preventDefault());
  window.addEventListener('drop', event => event.preventDefault());

  const activate = event => {
    event.preventDefault();
    elBeforeFrame.classList.add('drop-active');
  };
  elBeforeFrame.addEventListener('dragenter', activate);
  elBeforeFrame.addEventListener('dragover', activate);

  elBeforeFrame.addEventListener('dragleave', event => {
    // Ignore leave events fired when moving onto a child element.
    if (!elBeforeFrame.contains(event.relatedTarget)) {
      elBeforeFrame.classList.remove('drop-active');
    }
  });

  elBeforeFrame.addEventListener('drop', async event => {
    event.preventDefault();
    elBeforeFrame.classList.remove('drop-active');
    const file = await extractDroppedImage(event.dataTransfer);
    if (file) {
      setError(null);
      setSourceFile(file);
    } else {
      setError(
        'Could not read the dropped item. Dragging directly from Apple Photos ' +
          'hands over a protected file the browser cannot open — instead copy ' +
          'the photo in Photos and paste it here (Cmd/Ctrl+V), drag it from ' +
          'Finder, or click the box to choose a file.'
      );
    }
  });

  document.addEventListener('paste', event => {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          setError(null);
          setSourceFile(file);
        }
        return;
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Zoom/pan viewer (synchronised before/after comparison)
// ---------------------------------------------------------------------------

/**
 * Shared zoom/pan transform state, applied identically to both panes.
 *
 * Why: The whole point of the viewer is that zooming/panning one pane
 *      applies the IDENTICAL transform to the other, so the same screen
 *      position always shows the same relative image region at the same
 *      magnification — this single shared state object is what makes that
 *      trivial (one render() call updates both <img> elements).
 * What: zoom is a multiplier on top of each image's own "contain" fit inside
 *       its frame (so differing before/after pixel dimensions, e.g. from a
 *       crop, are each normalised to fill their frame independently at
 *       zoom=1 — see the module docstring). panX/panY are CSS-pixel
 *       translations applied after scaling about the frame's centre
 *       (transform-origin: 50% 50%).
 */
const viewerState = { zoom: 1, panX: 0, panY: 0 };

/** Apply viewerState identically to both the before and after <img> elements. */
function renderViewerTransform() {
  const transform = `translate(${viewerState.panX}px, ${viewerState.panY}px) scale(${viewerState.zoom})`;
  elBeforeImg.style.transform = transform;
  elAfterImg.style.transform = transform;
  updateZoomLevelDisplay();
}

/** Reset zoom/pan to the default "Fit" state. */
function resetViewerTransform() {
  viewerState.zoom = 1;
  viewerState.panX = 0;
  viewerState.panY = 0;
  renderViewerTransform();
}

/**
 * The reference image used for "1:1" and the displayed zoom percentage.
 *
 * Why: Before/after may have different native pixel dimensions (e.g. a crop
 *      changes them); "actual pixels" and "current zoom %" need exactly one
 *      concrete image to anchor to, so this prefers the after-image (the
 *      result the user is judging) once it exists, falling back to before.
 */
function referenceImageForZoom() {
  if (!elAfterImg.hidden && elAfterImg.naturalWidth > 0) return elAfterImg;
  if (!elBeforeImg.hidden && elBeforeImg.naturalWidth > 0) return elBeforeImg;
  return null;
}

/** The "contain" fit scale (image px -> CSS px) at viewerState.zoom == 1. */
function containScaleFor(imgEl) {
  const frame = imgEl === elAfterImg ? elAfterFrame : elBeforeFrame;
  if (!imgEl.naturalWidth || !imgEl.naturalHeight) return 1;
  const scaleX = frame.clientWidth / imgEl.naturalWidth;
  const scaleY = frame.clientHeight / imgEl.naturalHeight;
  return Math.min(scaleX, scaleY);
}

/** Update the "NN%" readout — 100% means actual pixels (1 image px = 1 CSS px). */
function updateZoomLevelDisplay() {
  const ref = referenceImageForZoom();
  const containScale = ref ? containScaleFor(ref) : 1;
  const percent = Math.round(viewerState.zoom * containScale * 100);
  elZoomLevel.textContent = `${percent}%`;
}

function clampZoom(zoom) {
  return Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoom));
}

/** Zoom by `factor`, keeping the content under (frameX, frameY) fixed on screen. */
function zoomAt(factor, frameX, frameY, frame) {
  const centerX = frame.clientWidth / 2;
  const centerY = frame.clientHeight / 2;

  const newZoom = clampZoom(viewerState.zoom * factor);
  if (newZoom === viewerState.zoom) return;

  // Content coordinate (relative to frame centre, pre-scale) currently under the cursor.
  const contentX = (frameX - centerX - viewerState.panX) / viewerState.zoom;
  const contentY = (frameY - centerY - viewerState.panY) / viewerState.zoom;

  viewerState.panX = frameX - centerX - newZoom * contentX;
  viewerState.panY = frameY - centerY - newZoom * contentY;
  viewerState.zoom = newZoom;
  renderViewerTransform();
}

/** Zoom by `factor` about the frame's centre (used by the +/- buttons). */
function zoomAboutCenter(factor) {
  const newZoom = clampZoom(viewerState.zoom * factor);
  // Pan is already relative to centre, so it needs no adjustment when
  // zooming about the centre — only the scale changes.
  viewerState.zoom = newZoom;
  renderViewerTransform();
}

function setZoomFit() {
  resetViewerTransform();
}

function setZoomActualPixels() {
  const ref = referenceImageForZoom();
  if (!ref) return;
  const containScale = containScaleFor(ref);
  if (containScale <= 0) return;
  viewerState.zoom = clampZoom(1 / containScale);
  viewerState.panX = 0;
  viewerState.panY = 0;
  renderViewerTransform();
}

// Minimum crop-box side (source pixels) below which "Crop to view" refuses to
// act — anything smaller is almost certainly an accidental near-zero-area
// selection rather than an intentional tight crop.
const CROP_TO_VIEW_MIN_PX = 16;

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

/**
 * The single source of truth for the currently staged crop, or null when no
 * crop is staged.
 *
 * Why: The manual Crop panel (deleted) used to own this as four L/T/R/B
 *      number-input values plus an enable checkbox; now that "Crop to view"
 *      is the ONLY way to set a crop, applyCropToView() is the sole writer
 *      and buildSpec() the sole reader — a single module-level variable is
 *      simpler and cannot drift out of sync with hidden form controls.
 * What: An integer [left, top, right, bottom] source-pixel array (the exact
 *       shape DevelopSpec.crop expects), or null.
 */
let stagedCrop = null;

/**
 * Shrink a source-pixel box to the given W:H aspect ratio, centered within
 * the original box (the largest such rectangle that still fits inside it).
 *
 * Why: "Crop to view" + a fixed aspect-ratio selection must still crop to
 *      exactly what the user framed — shrinking (never growing) the visible
 *      region to the target ratio, anchored on the region's own center, is
 *      the only way to land on the requested ratio without extending past
 *      what was actually visible.
 * What: Compares the box's own aspect ratio to ratioW/ratioH: if the box is
 *       relatively WIDER than the target, its width is shrunk to match
 *       (height kept); otherwise its height is shrunk (width kept). The
 *       result is centered on the original box's center, rounded to integer
 *       pixels, and clamped so it never extends past the original box
 *       (guards against rounding pushing a corner outside).
 * Test: constrainBoxToAspect({left:0,top:0,right:100,bottom:100}, 16, 9)
 *       keeps the full 100px width and shrinks height to 56px, centered
 *       (top=22, bottom=78). constrainBoxToAspect(box, 1, 1) on a
 *       {0,0,200,100} box keeps the full 100px height and shrinks width to
 *       100px, centered (left=50, right=150).
 */
function constrainBoxToAspect(box, ratioW, ratioH) {
  const { left, top, right, bottom } = box;
  const width = right - left;
  const height = bottom - top;
  const targetRatio = ratioW / ratioH;
  const boxRatio = width / height;

  let newWidth = width;
  let newHeight = height;
  if (boxRatio > targetRatio) {
    newWidth = Math.round(height * targetRatio);
  } else {
    newHeight = Math.round(width / targetRatio);
  }

  const centerX = (left + right) / 2;
  const centerY = (top + bottom) / 2;
  const newLeft = clamp(Math.round(centerX - newWidth / 2), left, right - newWidth);
  const newTop = clamp(Math.round(centerY - newHeight / 2), top, bottom - newHeight);

  return {
    left: newLeft,
    top: newTop,
    right: newLeft + newWidth,
    bottom: newTop + newHeight,
  };
}

/**
 * Compute the SOURCE-pixel region (left, top, right, bottom) of the BEFORE
 * image currently visible in its frame, given the shared viewerState
 * {zoom, panX, panY}.
 *
 * Why: "Crop to view" lets a user frame a region by zooming/panning the
 *      Before pane and stage it as the crop box directly, without manually
 *      reading pixel coordinates off the image. This is the exact algebraic
 *      inverse of zoomAt()'s content-coordinate math (frame point -> content
 *      point under the current pan/zoom), extended one step further to map
 *      contain-scaled CSS content px back to the image's native pixel grid.
 * What: For a frame point (fx, fy): contentX/Y = (f{x,y} - center -
 *       pan{X,Y}) / zoom (contain-scaled CSS px, relative to the image
 *       center, matching zoomAt()'s own contentX/contentY derivation); then
 *       s{x,y} = nat{W,H}/2 + content{X,Y} / containScale converts that into
 *       native source pixels. Maps the frame's own two corners, (0,0) and
 *       (frameW, frameH), to get the visible region's top-left and
 *       bottom-right in source pixels, then clamps each coordinate to
 *       [0, natW]/[0, natH] (panning/zooming out can point past the image's
 *       edges) and rounds to the nearest integer pixel. Returns null when
 *       the before image has no natural dimensions yet (nothing loaded) or
 *       containScaleFor() reports a non-positive scale (frame not laid out).
 * Test: With viewerState={zoom:1,panX:0,panY:0} and a before image exactly
 *       filling its frame at containScale, computeCropFromView() returns
 *       {left:0, top:0, right:natW, bottom:natH} (the whole image visible).
 *       Zooming in and panning so only the image's center quarter is visible
 *       returns a box roughly {natW/4, natH/4, 3*natW/4, 3*natH/4}.
 */
function computeCropFromView() {
  if (!elBeforeImg.naturalWidth || !elBeforeImg.naturalHeight) return null;
  const containScale = containScaleFor(elBeforeImg);
  if (containScale <= 0) return null;

  const natW = elBeforeImg.naturalWidth;
  const natH = elBeforeImg.naturalHeight;
  const frameW = elBeforeFrame.clientWidth;
  const frameH = elBeforeFrame.clientHeight;
  const centerX = frameW / 2;
  const centerY = frameH / 2;

  const sourceXAt = fx => {
    const contentX = (fx - centerX - viewerState.panX) / viewerState.zoom;
    return natW / 2 + contentX / containScale;
  };
  const sourceYAt = fy => {
    const contentY = (fy - centerY - viewerState.panY) / viewerState.zoom;
    return natH / 2 + contentY / containScale;
  };

  const left = clamp(Math.round(sourceXAt(0)), 0, natW);
  const top = clamp(Math.round(sourceYAt(0)), 0, natH);
  const right = clamp(Math.round(sourceXAt(frameW)), 0, natW);
  const bottom = clamp(Math.round(sourceYAt(frameH)), 0, natH);

  return { left, top, right, bottom, natW, natH };
}

/**
 * Sync the viewer toolbar's staged-crop indicator to `stagedCrop`.
 *
 * Why: The manual Crop panel used to show the staged box in its L/T/R/B
 *      inputs; now that "Crop to view" is the only way to set a crop,
 *      something in the toolbar itself must confirm what is staged (and let
 *      the user clear it), or the crop becomes invisible state that only
 *      shows up as a surprise in the developed result.
 * What: Hides #crop-staged-indicator when stagedCrop is null; otherwise
 *       shows it and sets #crop-staged-size to "{width}×{height}".
 */
function updateCropStagedIndicator() {
  if (!stagedCrop) {
    elCropStagedIndicator.hidden = true;
    elCropStagedSize.textContent = '';
    return;
  }
  const [left, top, right, bottom] = stagedCrop;
  elCropStagedSize.textContent = `${right - left}×${bottom - top}`;
  elCropStagedIndicator.hidden = false;
}

/**
 * Clear the staged crop so buildSpec() omits spec.crop, and hide the
 * indicator. Wired to the indicator's "✕" button and to the "Fit" /
 * reset-zoom control (see setupViewer()).
 */
function clearStagedCrop() {
  stagedCrop = null;
  updateCropStagedIndicator();
  saveSessionSettingsDebounced();
}

/**
 * "Crop to view" toolbar button handler: stage the crop box from the
 * viewer's current zoom/pan, optionally constrained to a fixed aspect ratio.
 *
 * Why: Lets a user frame a region visually (zoom/pan the Before pane) and
 *      commit it as the crop box in one click, instead of reading pixel
 *      coordinates off the image and typing them into fields by hand.
 *      Guards against two degenerate outcomes: a near-zero-area box (zoomed
 *      out so far, or panned so far off-image, that the visible region
 *      collapses to a sliver) and a no-op box (still at/below Fit, so the
 *      "visible region" is just the whole image and there is nothing to
 *      crop). The optional #crop-aspect-ratio selector (Free/16:9/1:1/4:3/
 *      3:2) constrains the result to a specific ratio without requiring the
 *      user to frame it pixel-perfectly by hand.
 * What: Requires a loaded before image and a non-null computeCropFromView()
 *       result (else shows a status message and returns without touching
 *       `stagedCrop`). Rejects a box narrower or shorter than
 *       CROP_TO_VIEW_MIN_PX. Rejects a box that clamped out to cover the
 *       full image (left<=0 && top<=0 && right>=natW && bottom>=natH) as a
 *       no-op -- both guards run on the RAW visible-region box, before any
 *       aspect constraint. When #crop-aspect-ratio is not "Free",
 *       constrainBoxToAspect() then shrinks the box to that ratio, centered.
 *       Stores the final integer [left, top, right, bottom] in `stagedCrop`,
 *       refreshes the indicator (updateCropStagedIndicator()), and shows a
 *       brief confirmation status.
 * Test: With no image loaded, elCropToViewBtn is disabled so this never
 *       fires; called directly it shows a status and leaves stagedCrop
 *       untouched. With viewerState at its default (zoom=1, no pan) — i.e.
 *       the whole image visible — it shows "Already showing the full
 *       image." and leaves stagedCrop untouched. Zoomed in on a small
 *       region with "Free" selected, stagedCrop becomes exactly the visible
 *       box; with "1:1" selected on a non-square visible region, stagedCrop
 *       is the largest centered square that fits inside it.
 */
function applyCropToView() {
  if (!elBeforeImg.naturalWidth) {
    setStatus('Load a photo before cropping to view.');
    return;
  }

  const box = computeCropFromView();
  if (!box) {
    setStatus('Load a photo before cropping to view.');
    return;
  }

  const { left, top, right, bottom, natW, natH } = box;
  const width = right - left;
  const height = bottom - top;

  if (width < CROP_TO_VIEW_MIN_PX || height < CROP_TO_VIEW_MIN_PX) {
    setStatus('Zoom in further to crop.');
    return;
  }

  const isFullImage = left <= 0 && top <= 0 && right >= natW && bottom >= natH;
  if (isFullImage) {
    setStatus('Already showing the full image.');
    return;
  }

  const ratio = currentCropAspectRatio();
  const finalBox = ratio
    ? constrainBoxToAspect({ left, top, right, bottom }, ratio[0], ratio[1])
    : { left, top, right, bottom };

  stagedCrop = [finalBox.left, finalBox.top, finalBox.right, finalBox.bottom];
  updateCropStagedIndicator();
  saveSessionSettingsDebounced();

  const finalWidth = finalBox.right - finalBox.left;
  const finalHeight = finalBox.bottom - finalBox.top;
  setStatus(`Crop set to ${finalWidth}×${finalHeight} from view.`);
}

function setupViewerWheelZoom(frame) {
  frame.addEventListener(
    'wheel',
    event => {
      event.preventDefault();
      const rect = frame.getBoundingClientRect();
      const frameX = event.clientX - rect.left;
      const frameY = event.clientY - rect.top;
      const factor = event.deltaY < 0 ? ZOOM_WHEEL_FACTOR : 1 / ZOOM_WHEEL_FACTOR;
      zoomAt(factor, frameX, frameY, frame);
    },
    { passive: false }
  );
}

const PAN_CLICK_THRESHOLD_PX = 4;

/**
 * Wire pointer-drag panning on `frame`, sharing the viewport transform.
 *
 * Why: A plain click and a pan-drag are both pointerdown+pointerup on the
 *      same element, so they must be told apart here rather than relying on
 *      the browser's own (inconsistent) click-after-drag suppression. The
 *      optional `onTap` callback lets a caller react to a tap-not-drag; no
 *      current caller passes one, but the distinction is kept general.
 * What: Tracks total pointer movement between pointerdown and pointerup; if
 *       it stayed under PAN_CLICK_THRESHOLD_PX, treats it as a tap and calls
 *       `onTap` (if provided) instead of having panned.
 */
function setupViewerDragPan(frame, onTap) {
  let dragging = false;
  let moved = false;
  let startX = 0;
  let startY = 0;
  let startPanX = 0;
  let startPanY = 0;

  frame.addEventListener('pointerdown', event => {
    dragging = true;
    moved = false;
    startX = event.clientX;
    startY = event.clientY;
    startPanX = viewerState.panX;
    startPanY = viewerState.panY;
    frame.classList.add('viewer-frame-dragging');
    frame.setPointerCapture(event.pointerId);
  });

  frame.addEventListener('pointermove', event => {
    if (!dragging) return;
    const dx = event.clientX - startX;
    const dy = event.clientY - startY;
    if (Math.abs(dx) > PAN_CLICK_THRESHOLD_PX || Math.abs(dy) > PAN_CLICK_THRESHOLD_PX) {
      moved = true;
    }
    viewerState.panX = startPanX + dx;
    viewerState.panY = startPanY + dy;
    renderViewerTransform();
  });

  const stopDragging = event => {
    if (!dragging) return;
    dragging = false;
    frame.classList.remove('viewer-frame-dragging');
    if (event && frame.hasPointerCapture(event.pointerId)) {
      frame.releasePointerCapture(event.pointerId);
    }
    if (!moved && onTap) onTap(event);
  };

  frame.addEventListener('pointerup', stopDragging);
  frame.addEventListener('pointercancel', stopDragging);
}

function setupViewer() {
  setupViewerWheelZoom(elBeforeFrame);
  setupViewerWheelZoom(elAfterFrame);
  setupViewerDragPan(elBeforeFrame);
  setupViewerDragPan(elAfterFrame);

  elZoomOutBtn.addEventListener('click', () => zoomAboutCenter(1 / ZOOM_BUTTON_FACTOR));
  elZoomInBtn.addEventListener('click', () => zoomAboutCenter(ZOOM_BUTTON_FACTOR));
  // "Fit" also clears any staged crop -- resetting the view is the natural
  // "start over framing" gesture, and a stale crop from a since-abandoned
  // framing must not silently ride along into the next Develop.
  elZoomFitBtn.addEventListener('click', () => {
    setZoomFit();
    clearStagedCrop();
  });
  elZoom100Btn.addEventListener('click', setZoomActualPixels);
  elCropToViewBtn.addEventListener('click', applyCropToView);
  elCropStagedClear.addEventListener('click', clearStagedCrop);
  elUploadBtn.addEventListener('click', () => elSourceFile.click());
  elSaveResultBtn.addEventListener('click', () => saveResult());
  elSavePhotosBtn.addEventListener('click', () => saveToPhotos());
  elSaveAsBtn.addEventListener('click', toggleSaveAsMenu);
  for (const btn of elSaveAsFormatBtns) {
    btn.addEventListener('click', () => saveAsFormat(btn.dataset.format));
  }
  if (HAS_DIRECTORY_PICKER) {
    elSaveAsChangeFolder.hidden = false;
    elSaveAsFolderDivider.hidden = false;
    elSaveAsChangeFolder.addEventListener('click', chooseSaveDirectory);
    loadSaveDirHandle();
  }
}

// ---------------------------------------------------------------------------
// Develop overlay (Grok-style estimated progress, shown in the After pane)
// ---------------------------------------------------------------------------

// Mutable animation state for the current develop run, or null when idle.
// { phase: 'queued'|'running', queuedStart, runningStart, expectedMs,
//   sawStage, hasRealStep, targetPercent, lastStep, displayPercent,
//   stageKey, stageLabel, stageStart, completedStages }
// (all timestamps are performance.now() ms; sawStage is true once any real
// stage_label has been seen from the backend -- once true,
// recordDevelopOverlayStage() owns the ring caption instead of the generic
// "Queued…"/"Developing…" text; hasRealStep is true once any real
// (step, total_steps) pair has been seen for the CURRENT diffusion pass;
// targetPercent is the 0-100 target derived from the most recent step/total
// (monotonic -- see recordDevelopOverlayStage()); lastStep is the most
// recently seen `step` value (or null), used to detect an anatomy-guard
// retry restarting the step counter (see recordDevelopOverlayStage());
// displayPercent is the last percent rendered onto the ring, 0-100.
// stageKey is the raw `stage` value (e.g. "dehaze") of the CURRENT stage, or
// null before the first one arrives; stageLabel is its human caption;
// stageStart is when the current stage began (performance.now() ms);
// completedStages is an ordered list of {label, durationMs} for every stage
// that has already finished — see recordDevelopOverlayStage() and
// finishDevelopOverlaySuccess(), which closes out the still-open final
// stage. queuedStart doubles as the overall job's start time for the M:SS
// elapsed clock (tick() below), since it is set once per job regardless of
// phase).
let developOverlayState = null;
let developOverlayRaf = null;

/**
 * Format a millisecond duration as "M:SS" (no leading zero on minutes).
 *
 * Why: Shared formatting for the overlay's overall elapsed clock, the
 *      current stage's own elapsed time, and each entry in the completed-
 *      stages summary — all three want the same compact, glanceable format.
 * What: Floors `ms` to whole seconds, then returns
 *       "`minutes`:`seconds` (zero-padded to 2 digits)".
 * Test: formatElapsedClock(0) === '0:00'; formatElapsedClock(65000) ===
 *       '1:05'; formatElapsedClock(599999) === '9:59'.
 */
function formatElapsedClock(ms) {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

/**
 * Render the compact one-line "completed stages + durations" summary.
 *
 * Why: A user staring at a long silent model-load benefits from seeing WHAT
 *      already finished and how long each step took (e.g. "crop 0:01 ·
 *      loading model 0:22"), not just a single live number.
 * What: Joins developOverlayState.completedStages as
 *       "`label` `M:SS`" entries separated by " · " into
 *       #develop-overlay-stage-summary's text content (empty string, so the
 *       element renders as blank, when there are no completed stages yet).
 * Test: With completedStages = [{label: 'Crop', durationMs: 1200},
 *       {label: 'Loading model', durationMs: 22300}], renders
 *       "Crop 0:01 · Loading model 0:22".
 */
function renderDevelopOverlayStageSummary() {
  if (!developOverlayState || developOverlayState.completedStages.length === 0) {
    elDevelopOverlayStageSummary.textContent = '';
    return;
  }
  elDevelopOverlayStageSummary.textContent = developOverlayState.completedStages
    .map(entry => `${entry.label} ${formatElapsedClock(entry.durationMs)}`)
    .join(' · ');
}

/**
 * Pick the expected-duration estimate (short vs long) for a submitted spec.
 *
 * Why: GET /v1/jobs/{id} only carries a real (step, total_steps) pair while a
 *      generative pass (removal/ai_enhance) is mid-diffusion -- every
 *      deterministic stage and the two model-load stages (removing_load/
 *      enhance_load) report a stage/stage_label but no step count, so the
 *      overlay's percentage during those windows is still a client-side
 *      time-based guess (see module-level constants and the docstring on
 *      startDevelopOverlay()). The guess needs a plausible target duration to
 *      ease towards, and the two develop paths have very different
 *      real-world durations: the deterministic pipeline (crop/WB/dehaze/
 *      sharpen/lens) finishes in a few seconds, while a generative pass
 *      (ai_enhance or a Kontext-based removal) — including its own
 *      often-lengthy model-load — runs a local diffusion model and can take
 *      minutes.
 * What: Returns DEVELOP_OVERLAY_LONG_MS if spec.ai_enhance is true or
 *       spec.remove_instruction/remove_mask is set, else
 *       DEVELOP_OVERLAY_SHORT_MS.
 * Test: pickDevelopOverlayDurationMs({}) === DEVELOP_OVERLAY_SHORT_MS;
 *       pickDevelopOverlayDurationMs({ai_enhance: true}) === LONG;
 *       pickDevelopOverlayDurationMs({remove_instruction: 'x'}) === LONG.
 */
function pickDevelopOverlayDurationMs(spec) {
  const hasGenerativePass =
    spec.ai_enhance === true || Boolean(spec.remove_instruction) || Boolean(spec.remove_mask);
  return hasGenerativePass ? DEVELOP_OVERLAY_LONG_MS : DEVELOP_OVERLAY_SHORT_MS;
}

/**
 * Render `percent` (0-100, an ESTIMATE -- see module docstring) onto the ring.
 *
 * Why: The ring must read as a single continuous xFlux-gradient (blue ->
 *      purple -> magenta) pie sweeping clockwise, not a flat single-color
 *      arc, to match the page's brand gradient used elsewhere (#submit-btn,
 *      the wordmark). A conic-gradient with three explicit color stops
 *      scaled to the current sweep angle approximates that gradient at any
 *      percentage, with the remaining arc rendered as a faint track.
 * What: Sets #develop-overlay-ring's inline background to a conic-gradient
 *       from blue (0deg) through purple (half the sweep) to magenta (the
 *       full sweep angle), then a translucent track for the remainder, and
 *       updates the integer percentage text in the ring's centre.
 * Test: setOverlayPercent(50) -> ring background contains three color stops
 *       ending at 180deg and the percent label reads "50%".
 */
function setDevelopOverlayPercent(percent) {
  const clamped = Math.max(0, Math.min(100, percent));
  const sweepDeg = clamped * 3.6;
  const midDeg = sweepDeg / 2;
  elDevelopOverlayRing.style.background =
    `conic-gradient(from -90deg, #2f6bff 0deg, #8b3cf0 ${midDeg}deg, ` +
    `#e24bf2 ${sweepDeg}deg, rgba(255,255,255,0.14) ${sweepDeg}deg 360deg)`;
  elDevelopOverlayPercent.textContent = `${Math.round(clamped)}%`;
}

function stopDevelopOverlayAnimation() {
  if (developOverlayRaf !== null) {
    cancelAnimationFrame(developOverlayRaf);
    developOverlayRaf = null;
  }
}

/**
 * Start (or restart) the develop overlay for a newly-submitted job.
 *
 * Why: A bare status string (queued/running/succeeded/failed) reads as
 *      "frozen" to a user staring at the After pane for up to several
 *      minutes (ai_enhance / removal runs a local generative model, often
 *      with a lengthy silent weight-load before the first diffusion step).
 *      A smoothly animating, ever-advancing estimate -- blurred source
 *      backdrop + xFlux-gradient pie + percent + a stage caption -- communicates
 *      "working, and here's what on" far better than static text, as long as
 *      it never appears to finish before the job actually does.
 * What: Shows #develop-overlay over the After pane, copies the current
 *       Before image as a heavily-blurred backdrop (or hides the backdrop
 *       <img> if there is none), and starts a requestAnimationFrame loop
 *       that eases the percentage up: a gentle time-based creep capped at
 *       DEVELOP_OVERLAY_REAL_MIN_PCT while no real (step, total_steps) pair
 *       has been reported yet (every deterministic stage and the two
 *       model-load stages), then -- once GET /v1/jobs/{id} reports real
 *       steps for the current diffusion pass (see
 *       recordDevelopOverlayStage()) -- an eased approach toward whatever
 *       percent that step/total maps to in the
 *       [DEVELOP_OVERLAY_REAL_MIN_PCT, DEVELOP_OVERLAY_REAL_MAX_PCT] band
 *       (never reaching 100% on its own). The loop is driven by wall-clock
 *       time (performance.now()), independent of the poll interval, so it
 *       stays smooth even though status updates only arrive once a second.
 * Test: Call with spec={}, assert #develop-overlay.hidden is false and the
 *       percent label is non-decreasing across repeated animation frames
 *       until setDevelopOverlayPhase('running')/finish*() is called.
 */
function startDevelopOverlay(spec) {
  stopDevelopOverlayAnimation();

  developOverlayState = {
    phase: 'queued',
    queuedStart: performance.now(),
    runningStart: null,
    expectedMs: pickDevelopOverlayDurationMs(spec),
    sawStage: false,
    hasRealStep: false,
    targetPercent: 0,
    lastStep: null,
    displayPercent: 0,
    stageKey: null,
    stageLabel: '',
    stageStart: null,
    completedStages: [],
    // Two-phase overlay: flips true the moment the deterministic interim
    // preview has been fetched and swapped in -- see
    // swapDevelopOverlayToInterim(). Guards against re-fetching it on every
    // subsequent poll once interim_available is reported.
    interimShown: false,
  };

  elDevelopOverlayBackdrop.classList.remove('interim');
  if (!elBeforeImg.hidden && elBeforeImg.src) {
    elDevelopOverlayBackdrop.src = elBeforeImg.src;
    elDevelopOverlayBackdrop.hidden = false;
  } else {
    elDevelopOverlayBackdrop.hidden = true;
  }

  elDevelopOverlayLabel.textContent = 'Queued…';
  elDevelopOverlayElapsed.textContent = '0:00';
  elDevelopOverlayStageElapsed.textContent = '';
  elDevelopOverlayStageSummary.textContent = '';
  setDevelopOverlayPercent(0);
  elDevelopOverlay.hidden = false;

  const tick = () => {
    if (!developOverlayState) return;

    const now = performance.now();

    // Real per-step progress (see recordDevelopOverlayStage) wins outright
    // the moment it arrives -- the time estimate below is only a fallback
    // for every stage that carries no step count (deterministic ops, and
    // the removing_load/enhance_load model-load markers).
    if (developOverlayState.hasRealStep) {
      const target = developOverlayState.targetPercent;
      // Ease toward the target rather than snapping (step/total only updates
      // ~once per poll), but never move backward -- targetPercent is already
      // monotonic (see recordDevelopOverlayStage), and this keeps the lerp
      // from undershooting it.
      const eased =
        developOverlayState.displayPercent +
        (target - developOverlayState.displayPercent) * DEVELOP_OVERLAY_REAL_EASE_RATE;
      developOverlayState.displayPercent = Math.max(developOverlayState.displayPercent, Math.min(target, eased));
    } else {
      let percent;
      if (developOverlayState.phase === 'running' && developOverlayState.runningStart !== null) {
        const elapsed = now - developOverlayState.runningStart;
        const tau = developOverlayState.expectedMs / 3;
        percent = DEVELOP_OVERLAY_REAL_MIN_PCT * (1 - Math.exp(-elapsed / tau));
      } else {
        const elapsed = now - developOverlayState.queuedStart;
        percent = DEVELOP_OVERLAY_REAL_MIN_PCT * (1 - Math.exp(-elapsed / 800));
      }
      // Never move backward here either, in case a stage flip briefly drops
      // the estimate below what was already shown.
      developOverlayState.displayPercent = Math.max(developOverlayState.displayPercent, percent);
    }

    setDevelopOverlayPercent(developOverlayState.displayPercent);

    // Live elapsed clock: proves the job is alive even while the ring's
    // percentage is asymptotically parked (e.g. a long silent model load) --
    // see the module docstring. Ticks every animation frame, independent of
    // the ~1s poll interval.
    elDevelopOverlayElapsed.textContent = formatElapsedClock(now - developOverlayState.queuedStart);
    if (developOverlayState.stageKey !== null) {
      elDevelopOverlayStageElapsed.textContent =
        `${developOverlayState.stageLabel} · ${formatElapsedClock(now - developOverlayState.stageStart)}`;
    }

    developOverlayRaf = requestAnimationFrame(tick);
  };
  developOverlayRaf = requestAnimationFrame(tick);
}

/** Move the overlay's animation into (or keep it in) the given job phase. */
function setDevelopOverlayPhase(status) {
  if (!developOverlayState) return;
  if (status === 'running') {
    if (developOverlayState.phase !== 'running') {
      developOverlayState.phase = 'running';
      developOverlayState.runningStart = performance.now();
    }
    // Once a real stage label has been seen, recordDevelopOverlayStage owns
    // the caption -- leave it alone here so the two don't fight.
    if (!developOverlayState.sawStage) {
      elDevelopOverlayLabel.textContent = 'Developing…';
    }
  } else if (status === 'queued') {
    if (!developOverlayState.sawStage) {
      elDevelopOverlayLabel.textContent = 'Queued…';
    }
  }
}

/**
 * Feed a fresh backend status reading (stage/stage_label/step/total_steps)
 * into the overlay's caption and animation-target state.
 *
 * Why: GET /v1/jobs/{id}'s `stage`/`stage_label` fields let the ring caption
 *      show what is ACTUALLY happening (e.g. "Dehaze", "Loading model",
 *      "Enhancing") instead of a generic "Developing…", and `step`/
 *      `total_steps` (only present during a generative pass's diffusion
 *      loop) are strictly more truthful than the time-based guess in
 *      startDevelopOverlay()'s tick() -- the guess has no way to know a slow
 *      job is genuinely only 60% done and asymptotically parks near its
 *      ceiling instead, which is the "stuck near 90%" bug real per-step data
 *      replaces. The handoff is one-directional per pass: once
 *      hasRealStep is true, tick() never consults the time estimate again
 *      for the rest of this job -- including across a second generative pass
 *      (e.g. removal then ai_enhance), whose own step/total resets to a
 *      small fraction; targetPercent's monotonic max() means the NUMERIC
 *      percent simply holds at its prior high through that second pass
 *      (never regresses) while the CAPTION still updates truthfully to the
 *      new stage/step -- an accepted, deliberate trade-off (visual regression
 *      would look worse than a stalled-looking number that never lies about
 *      having gone backward). The anatomy guard can also silently re-run the
 *      WHOLE diffusion in place (same stage, step counter dropping back to
 *      1) when it rejects a generation — reported as a genuine step
 *      regression rather than a new pass, so the caption swaps to "Refining
 *      detail…" for that one reading instead of a confusing "Enhancing 1/N"
 *      that would look like real progress had been lost.
 * What: When stage_label is non-empty, marks sawStage=true. Detects a
 *       restart — step is a number, a previous step was already recorded
 *       (lastStep is not null), the new step is LESS than lastStep, and
 *       displayPercent has already advanced past DEVELOP_OVERLAY_REAL_MIN_PCT
 *       (i.e. this is not simply the first-ever step reading) — and if so
 *       sets the caption to "Refining detail…" instead of the normal
 *       "`stage_label`  `step` / `total_steps`" text; otherwise shows
 *       "`stage_label`  `step` / `total_steps`" when both step and
 *       total_steps are numbers, else just stage_label. Always updates
 *       lastStep to the latest step value (or leaves it when step is null).
 *       When step and total_steps are both present and total_steps > 0,
 *       computes target = DEVELOP_OVERLAY_REAL_MIN_PCT + (step/total_steps) *
 *       (DEVELOP_OVERLAY_REAL_MAX_PCT - DEVELOP_OVERLAY_REAL_MIN_PCT), sets
 *       hasRealStep=true, and updates targetPercent to
 *       max(current targetPercent, target) (monotonic).
 *
 *       Per-stage timing: also keyed off `stage` (the raw, stable machine
 *       key — e.g. "dehaze" — unlike `stage_label`'s human caption, which
 *       stays constant across a stage's own step updates so it is safe to
 *       diff). When `stage` is non-empty and differs from
 *       developOverlayState.stageKey, the PREVIOUS stage (if any) is closed
 *       out into completedStages with its elapsed duration, then stageKey/
 *       stageLabel/stageStart are reset to the new stage — see
 *       renderDevelopOverlayStageSummary() and tick()'s per-frame "current
 *       stage elapsed" readout.
 * Test: recordDevelopOverlayStage({stage_label: 'Enhancing', step: 2,
 *       total_steps: 10}) sets the caption to "Enhancing  2 / 10" and
 *       targetPercent to MIN_PCT + 0.2*(MAX_PCT-MIN_PCT). A later call with
 *       step: 1, total_steps: 20 (a fresh, lower-fraction pass) leaves
 *       targetPercent unchanged (monotonic). Once displayPercent has advanced
 *       past MIN_PCT, a call with step: 1 (down from a previously-seen
 *       higher step) sets the caption to "Refining detail…" instead of
 *       "Enhancing  1 / 20". A call with stage_label: 'Dehaze' and no
 *       step/total sets the caption to "Dehaze" and leaves
 *       hasRealStep/targetPercent untouched. A call with stage: 'dehaze'
 *       followed by a call with stage: 'enhance_load' appends {label:
 *       <dehaze's label>, durationMs} to completedStages.
 */
function recordDevelopOverlayStage(statusBody) {
  if (!developOverlayState) return;

  const stage = (statusBody && statusBody.stage) || '';
  const stageLabel = (statusBody && statusBody.stage_label) || '';
  const step = typeof (statusBody && statusBody.step) === 'number' ? statusBody.step : null;
  const total =
    typeof (statusBody && statusBody.total_steps) === 'number' ? statusBody.total_steps : null;

  const isRestart =
    step !== null &&
    developOverlayState.lastStep !== null &&
    step < developOverlayState.lastStep &&
    developOverlayState.displayPercent > DEVELOP_OVERLAY_REAL_MIN_PCT;

  if (step !== null) {
    developOverlayState.lastStep = step;
  }

  if (stageLabel) {
    developOverlayState.sawStage = true;
    if (isRestart) {
      elDevelopOverlayLabel.textContent = 'Refining detail…';
    } else if (step !== null && total !== null) {
      elDevelopOverlayLabel.textContent = `${stageLabel}  ${step} / ${total}`;
    } else {
      elDevelopOverlayLabel.textContent = stageLabel;
    }
  }

  if (step !== null && total !== null && total > 0) {
    const stepFraction = Math.max(0, Math.min(1, step / total));
    const target =
      DEVELOP_OVERLAY_REAL_MIN_PCT +
      stepFraction * (DEVELOP_OVERLAY_REAL_MAX_PCT - DEVELOP_OVERLAY_REAL_MIN_PCT);
    developOverlayState.hasRealStep = true;
    developOverlayState.targetPercent = Math.max(developOverlayState.targetPercent, target);
  }

  if (stage && stage !== developOverlayState.stageKey) {
    const now = performance.now();
    if (developOverlayState.stageKey !== null) {
      developOverlayState.completedStages.push({
        label: developOverlayState.stageLabel || developOverlayState.stageKey,
        durationMs: now - developOverlayState.stageStart,
      });
    }
    developOverlayState.stageKey = stage;
    developOverlayState.stageLabel = stageLabel || stage;
    developOverlayState.stageStart = now;
    renderDevelopOverlayStageSummary();
  }
}

/**
 * Two-phase overlay: swap the develop overlay's backdrop from the original
 * (heavily-blurred) upload to the deterministic interim result, once the
 * backend reports it's ready.
 *
 * Why: The develop pipeline runs its deterministic ops (crop/white-balance/
 *      dehaze/lens/sharpen) FIRST, then -- only for a job with a generative
 *      stage (object removal / AI enhance) -- an AI phase. Until now the
 *      overlay showed a heavy blur of the ORIGINAL upload for the entire
 *      job, even after the deterministic result was already sitting on
 *      disk. Swapping to that interim result (see GET /v1/jobs/{id}
 *      ?interim=1 and xgen.develop.pipeline._emit_interim) the moment it's
 *      available lets the user see their crop/WB/dehaze result immediately,
 *      with a much lighter blur (.develop-overlay-backdrop.interim in
 *      style.css) than the initial pre-render guess -- communicating "this
 *      part is done, now the AI phase is running" far better than a static
 *      heavy blur of the unedited original for minutes on end.
 * What: No-ops if there's no active overlay or the interim has already been
 *       shown (developOverlayState.interimShown -- set BEFORE the await so
 *       concurrent polls can't trigger a duplicate fetch). Fetches
 *       GET /v1/jobs/{id}/result?interim=1; on a non-2xx response (e.g. a
 *       409 race where the interim vanished between the status poll and
 *       this fetch) leaves the existing backdrop untouched -- not fatal.
 *       On success, swaps elDevelopOverlayBackdrop.src to the interim blob,
 *       unhides it, and adds the 'interim' class for the lighter blur. If
 *       no real stage_label has been recorded yet (recordDevelopOverlayStage
 *       hasn't fired for the AI phase's model-load stage -- enhance_load/
 *       removing_load -- this poll), sets a bridging "AI phase" caption so
 *       the label doesn't sit on a stale deterministic-stage caption; once
 *       recordDevelopOverlayStage sees that stage's real stage_label
 *       ("Loading model…"), it takes over the caption as usual.
 * Test: A running develop job whose GET /v1/jobs/{id} flips
 *      interim_available true -> elDevelopOverlayBackdrop.src changes to
 *      the interim blob's object URL, .hidden is false, and it carries the
 *      'interim' class. A second poll with interim_available still true
 *      does not re-fetch (interimShown already true).
 */
async function swapDevelopOverlayToInterim(jobId) {
  if (!developOverlayState || developOverlayState.interimShown) return;
  developOverlayState.interimShown = true;

  try {
    const resp = await fetch(`/v1/jobs/${jobId}/result?interim=1`);
    if (!resp.ok) return;
    const blob = await resp.blob();
    if (!developOverlayState) return; // job may have finished while this fetch was in flight
    elDevelopOverlayBackdrop.src = URL.createObjectURL(blob);
    elDevelopOverlayBackdrop.hidden = false;
    elDevelopOverlayBackdrop.classList.add('interim');
    if (!developOverlayState.sawStage) {
      elDevelopOverlayLabel.textContent = 'AI phase — loading model…';
    }
  } catch (err) {
    // Non-fatal: worst case the user keeps seeing the pre-render blurred
    // backdrop until the job finishes.
  }
}

/**
 * On success: close out the still-open final stage into the summary, snap
 * the ring to 100% briefly, then remove the overlay.
 *
 * Why: Without this, the stage that was running when the job succeeded
 *      would never appear in the completed-stages summary (recordDevelop-
 *      OverlayStage only closes a stage out when the NEXT one starts).
 * What: If a stage is still open (stageKey non-null), pushes it onto
 *       completedStages with its final elapsed duration and re-renders the
 *       summary, then proceeds with the existing 100%-then-hide behaviour.
 */
function finishDevelopOverlaySuccess() {
  stopDevelopOverlayAnimation();
  if (!developOverlayState) return;
  if (developOverlayState.stageKey !== null) {
    developOverlayState.completedStages.push({
      label: developOverlayState.stageLabel || developOverlayState.stageKey,
      durationMs: performance.now() - developOverlayState.stageStart,
    });
    developOverlayState.stageKey = null;
    renderDevelopOverlayStageSummary();
  }
  elDevelopOverlayLabel.textContent = 'Done';
  setDevelopOverlayPercent(100);
  setTimeout(() => {
    elDevelopOverlay.hidden = true;
    developOverlayState = null;
  }, DEVELOP_OVERLAY_SUCCESS_HIDE_DELAY_MS);
}

/** On failure, submit error, or poll timeout: remove the overlay immediately. */
function hideDevelopOverlay() {
  stopDevelopOverlayAnimation();
  elDevelopOverlay.hidden = true;
  developOverlayState = null;
}

// ---------------------------------------------------------------------------
// Submission + polling
// ---------------------------------------------------------------------------

// readFileForUpload() — the #113 upload-buffering helper — lives in the shared
// /upload-bytes.js module, loaded by improve.html before this file (as
// native-save.js is). Style, Video Extend and Generate img2img build the same
// File-carrying FormData and share the one implementation there rather than
// each keeping a copy.

async function submitDevelop(event) {
  event.preventDefault();
  setError(null);

  const file = elSourceFile.files[0];
  if (!file) {
    setError('Choose a file to develop.');
    return;
  }

  // #113: buffer the bytes BEFORE the FormData exists, so an unreadable source
  // fails here with an actionable message instead of being posted as an empty
  // body. Done before any of the "Developing…" pane setup below, so this early
  // return has no UI state to unwind. See readFileForUpload().
  let fileBytes;
  setStatus('Reading file…');
  try {
    fileBytes = await readFileForUpload(file);
  } catch (err) {
    setError(err.message);
    setStatus('');
    return;
  }

  const spec = buildSpec();
  const formData = new FormData();
  formData.append('spec', JSON.stringify(spec));
  // The third argument is required: the server derives the upload's extension
  // (and therefore whether to run the RAW decoder) from the part's filename —
  // see _safe_upload_suffix in xgen/api/deps.py. A Blob appended without it
  // would arrive as "blob" and lose the .CR2/.NEF/.jpeg suffix.
  formData.append('file', fileBytes, file.name);

  // #113: the server's 422 "spec Field required" cannot distinguish a body that
  // arrived without the part from a body that never arrived at all, so record
  // what the CLIENT built right before the fetch. Paired with the server's
  // `request_diagnostic` (see xgen/api/diagnostics.py) in the failure banner
  // below, a recurrence is self-diagnosing from a screenshot alone — no
  // devtools required. Cheap and side-effect free: names, byte counts and file
  // metadata only, never the file bytes or the spec contents.
  const sentDescriptor =
    `keys=[${Array.from(formData.keys()).join(',')}] ` +
    `file=${file.name}/${file.size}B/${file.type || 'no-type'} ` +
    `buffered=${fileBytes.size}B`;
  console.log('[develop] POST /v1/develop', sentDescriptor);

  elSubmitBtn.disabled = true;
  elAfterImg.hidden = true;
  elAfterFrame.classList.remove('has-result');
  elAfterFrame.removeAttribute('title');
  elAfterImg.removeAttribute('title');
  elAfterPlaceholder.hidden = false;
  elAfterPlaceholder.textContent = 'Developing…';
  setStatus('Submitting…');
  startDevelopOverlay(spec);

  // A new develop run supersedes any previous result — disable Save/Save As
  // until this run's fetchResult() succeeds (they stay disabled on
  // failure/error, since they're only ever re-enabled from a successful
  // fetchResult()).
  elSaveResultBtn.disabled = true;
  elSavePhotosBtn.disabled = true;
  elSaveAsBtn.disabled = true;
  elCopyResultBtn.disabled = true;
  closeSaveAsMenu();
  currentResultBlob = null;
  currentResultUrl = null;
  currentJobId = null;

  let jobId;
  try {
    const resp = await fetch('/v1/develop', { method: 'POST', body: formData });
    if (!resp.ok) {
      const detail = await resp.text();
      setError(`Submit failed (${resp.status}): ${detail} — sent ${sentDescriptor}`);
      elSubmitBtn.disabled = false;
      setStatus('');
      hideDevelopOverlay();
      elAfterPlaceholder.textContent = 'Run Develop to see the result';
      return;
    }
    const body = await resp.json();
    jobId = body.job_id;
  } catch (err) {
    setError(`Network error: ${err.message} — sent ${sentDescriptor}`);
    elSubmitBtn.disabled = false;
    setStatus('');
    hideDevelopOverlay();
    elAfterPlaceholder.textContent = 'Run Develop to see the result';
    return;
  }

  // Persist the job id (+ submit time) the moment it's known, so a reload
  // mid-poll can re-attach to it — see saveSessionJobStart()/reattachJob().
  saveSessionJobStart(jobId);

  setStatus(`Job ${jobId} queued…`);
  await pollJob(jobId);
  elSubmitBtn.disabled = false;
}

async function pollJob(jobId) {
  // Stall-based, not wall-clock: keep polling as long as the job keeps changing
  // (status transitions or progress advancing). Only bail if nothing changes
  // for POLL_STALL_TIMEOUT_MS — so a legitimately slow generative pass always
  // runs to completion in the UI.
  let lastActivity = Date.now();
  let lastStatus = null;
  let lastProgress = -1;

  for (;;) {
    let statusBody;
    try {
      const resp = await fetch(`/v1/jobs/${jobId}`);
      if (!resp.ok) {
        hideDevelopOverlay();
        setError(`Status check failed (${resp.status}).`);
        setStatus('');
        return;
      }
      statusBody = await resp.json();
    } catch (err) {
      hideDevelopOverlay();
      setError(`Network error while polling: ${err.message}`);
      setStatus('');
      return;
    }

    // Feed the real stage/step (if any) in before the status checks below so
    // it's recorded even on the poll that also observes success.
    recordDevelopOverlayStage(statusBody);

    // Deliberately not awaited: the interim fetch shouldn't stall the poll
    // loop. swapDevelopOverlayToInterim() sets interimShown synchronously
    // (before its first await) so a burst of polls while it's in flight
    // can't trigger a duplicate fetch.
    if (statusBody.interim_available) {
      swapDevelopOverlayToInterim(jobId);
    }

    if (statusBody.status === 'succeeded') {
      finishDevelopOverlaySuccess();
      setStatus('Succeeded — fetching result…');
      await fetchResult(jobId);
      return;
    }
    if (statusBody.status === 'failed') {
      hideDevelopOverlay();
      setError(statusBody.error || 'Develop job failed.');
      setStatus('');
      elAfterPlaceholder.textContent = 'Run Develop to see the result';
      return;
    }

    // Any status change or forward progress counts as "alive" and resets the
    // stall clock. Model loading before the first step reports no progress, so
    // the stall window is generous enough to cover a slow large-model load.
    const progress = typeof statusBody.progress === 'number' ? statusBody.progress : 0;
    if (statusBody.status !== lastStatus || progress > lastProgress) {
      lastActivity = Date.now();
      lastStatus = statusBody.status;
      lastProgress = progress;
    } else if (Date.now() - lastActivity > POLL_STALL_TIMEOUT_MS) {
      hideDevelopOverlay();
      setError('The develop job appears to have stalled (no progress for 10 minutes).');
      setStatus('');
      elAfterPlaceholder.textContent = 'Run Develop to see the result';
      return;
    }

    setDevelopOverlayPhase(statusBody.status);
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
      elAfterPlaceholder.textContent = 'Run Develop to see the result';
      return;
    }
    const blob = await resp.blob();
    elAfterImg.src = URL.createObjectURL(blob);
    elAfterImg.hidden = false;
    elAfterPlaceholder.hidden = true;
    elAfterImg.addEventListener('load', updateZoomLevelDisplay, { once: true });
    setStatus('Done.');

    // Save/Save As reuse the SAME object URL already assigned to
    // elAfterImg.src above (no second blob) for the PNG case, so saving
    // writes exactly what's on screen. See saveResult(). currentJobId also
    // builds GET /v1/jobs/{id}/result?format=... for JPEG/TIFF.
    currentResultBlob = blob;
    currentResultUrl = elAfterImg.src;
    currentJobId = jobId;
    elSaveResultBtn.disabled = false;
    elSavePhotosBtn.disabled = false;
    elSaveAsBtn.disabled = false;
    elCopyResultBtn.disabled = false;
    elAfterFrame.classList.add('has-result');
    saveSessionResult(jobId, blob);
  } catch (err) {
    setError(`Network error fetching result: ${err.message}`);
    setStatus('');
    elAfterPlaceholder.textContent = 'Run Develop to see the result';
  }
}

/** Format `date` as "YYYYMMDD-HHMMSS" for use in a download filename. */
function formatTimestampForFilename(date) {
  const pad = n => String(n).padStart(2, '0');
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  );
}

/**
 * The shared filename stem ("xflux-improve-<timestamp>", no extension) used
 * by both the Save button and every Save As format.
 *
 * Why: Save and Save As save the SAME underlying result in different
 *      containers — sharing one stem-generator keeps their filenames
 *      consistent (differing only by extension) without duplicating the
 *      timestamp logic.
 * What: Returns `xflux-improve-${formatTimestampForFilename(new Date())}`.
 */
function resultFilenameStem() {
  return `xflux-improve-${formatTimestampForFilename(new Date())}`;
}

// ---------------------------------------------------------------------------
// Save As (format popover)
// ---------------------------------------------------------------------------

//: Download extension for each Save As format value.
const SAVE_AS_EXTENSIONS = { png: 'png', jpeg: 'jpg', tiff: 'tiff' };

//: True when the browser supports writing straight into a user-chosen
//: folder (File System Access API). Guards every folder-related code path
//: below — Safari/Firefox fall back to the pre-existing `<a download>`
//: behaviour untouched.
const HAS_DIRECTORY_PICKER = 'showDirectoryPicker' in window && 'showSaveFilePicker' in window;

//: localStorage key remembering the last format Save/Save As used, so the
//: plain Save button can silently reuse it (see getSavedFormat()).
const SAVE_FORMAT_STORAGE_KEY = 'xflux-improve-save-format';

/**
 * Read the last-used Save format from localStorage.
 *
 * Why: The plain Save button has no format picker — it must silently reuse
 *      whatever format the user last chose (via Save As, or a previous
 *      plain Save, which also records its default).
 * What: Returns the stored value if it's a key of SAVE_AS_EXTENSIONS,
 *       otherwise "png" (matching the develop job's own native output).
 *       Swallows storage errors (private browsing) and returns "png".
 */
function getSavedFormat() {
  try {
    const stored = localStorage.getItem(SAVE_FORMAT_STORAGE_KEY);
    return stored && SAVE_AS_EXTENSIONS[stored] ? stored : 'png';
  } catch {
    return 'png';
  }
}

/**
 * Persist `fmt` as the format Save/Save As should reuse next time.
 *
 * Why: Every successful save (plain Save or an explicit Save As choice)
 *      updates this so the NEXT plain Save reuses whatever format was most
 *      recently used, without a popover.
 * What: Writes SAVE_FORMAT_STORAGE_KEY to localStorage. Swallows storage
 *       errors (private browsing / storage disabled) — persistence is a
 *       nice-to-have, never a save blocker.
 */
function setSavedFormat(fmt) {
  try {
    localStorage.setItem(SAVE_FORMAT_STORAGE_KEY, fmt);
  } catch {
    // Storage disabled or full: the save itself still succeeds below, it
    // just won't be remembered for next time.
  }
}

// ---------------------------------------------------------------------------
// Save-directory persistence (IndexedDB) + File System Access API writes
// ---------------------------------------------------------------------------
//
// Why: A chosen FileSystemDirectoryHandle is structured-cloneable but NOT
//      JSON-serialisable, so localStorage (used for the format, above)
//      cannot hold it — IndexedDB can. This is a tiny fixed-key store (one
//      object store, one record) purpose-built for the single remembered
//      save-directory handle; it is not a general-purpose IndexedDB
//      wrapper. All of it is skipped entirely when !HAS_DIRECTORY_PICKER.

const SAVE_DIR_DB_NAME = 'xflux-improve';
// Bumped 1 -> 2 to add SESSION_STORE alongside the pre-existing SAVE_DIR_STORE
// (see the "Per-tool session persistence" section below) -- a single shared
// onupgradeneeded creates whichever of the two stores is missing, so this
// runs correctly both for a brand-new database and for one upgrading from
// version 1.
const SAVE_DIR_DB_VERSION = 2;
const SAVE_DIR_STORE = 'handles';
const SAVE_DIR_KEY = 'save-directory';
const SESSION_STORE = 'session';
const SESSION_KEY = 'current';

/** Open (creating if needed) the IndexedDB database backing both the remembered save directory and the session store. */
function openSaveDirDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(SAVE_DIR_DB_NAME, SAVE_DIR_DB_VERSION);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(SAVE_DIR_STORE)) {
        req.result.createObjectStore(SAVE_DIR_STORE);
      }
      if (!req.result.objectStoreNames.contains(SESSION_STORE)) {
        req.result.createObjectStore(SESSION_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

/** Read the remembered FileSystemDirectoryHandle from IndexedDB, or null if none is stored. */
async function idbGetSaveDirHandle() {
  const db = await openSaveDirDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SAVE_DIR_STORE, 'readonly');
    const req = tx.objectStore(SAVE_DIR_STORE).get(SAVE_DIR_KEY);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

/** Persist `handle` (a FileSystemDirectoryHandle) to IndexedDB as the remembered save directory. */
async function idbSetSaveDirHandle(handle) {
  const db = await openSaveDirDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SAVE_DIR_STORE, 'readwrite');
    tx.objectStore(SAVE_DIR_STORE).put(handle, SAVE_DIR_KEY);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

// ---------------------------------------------------------------------------
// Per-tool session persistence (IndexedDB) — survives navigating away and
// back to /improve (e.g. via the gallery) without losing the loaded source,
// current result, edited settings, or an in-flight develop job.
// ---------------------------------------------------------------------------
//
// Why: The gallery, Settings, and every other page are a real navigation
//      (not an SPA route), so plain in-memory JS state is lost the moment the
//      user leaves /improve. Losing the loaded source photo, every tuned
//      setting, or — worst of all — a develop job that's still running is a
//      needless "start over" that IndexedDB (which, unlike localStorage, can
//      hold Blobs directly) can trivially prevent. Reuses the SAME database
//      as the save-directory-handle store above (SAVE_DIR_DB_NAME) rather
//      than opening a second DB — see openSaveDirDb()'s shared
//      onupgradeneeded, which creates SESSION_STORE alongside SAVE_DIR_STORE.
// What: A single fixed-key record (SESSION_KEY) holding the source File's
//       bytes (sourceBlob) + its fileName/fileType (NOT a blob: URL, which
//       dies across navigation), the current result Blob (if any), the
//       develop job id + its submit timestamp (Date.now(), wall-clock so it
//       survives a reload where performance.now() resets to 0), and a
//       captureSettingsState()-shaped snapshot of every develop-setting DOM
//       control plus the staged crop. See saveSession*() (writers, called
//       from the source-file change handler, submitDevelop(), fetchResult(),
//       and every settings-changing control) and restoreSession() (the sole
//       reader, called once from DOMContentLoaded).

// True only while restoreSession() is actively repopulating the DOM from a
// saved record — guards every saveSession*() writer below so restoring a
// session never immediately overwrites the very record it just read (the
// source-file 'change' handler, in particular, would otherwise treat the
// silent restore as "the user chose a new photo" and wipe the saved
// result/job before reattachJob() ever gets to look at it).
let isRestoringSession = false;

// In-memory mirror of the persisted session record (see emptySessionRecord()
// for its shape); null until a source photo has been loaded or restored.
// Every saveSession*() writer below mutates this object and writes the WHOLE
// thing back in one idbSetSession() put(), so there is never a partial or
// racing read-modify-write against IndexedDB.
let sessionRecord = null;

function emptySessionRecord() {
  return {
    sourceBlob: null,
    fileName: null,
    fileType: null,
    resultBlob: null,
    currentJobId: null,
    submitTimestamp: null,
    settings: null,
    stagedCrop: null,
  };
}

/** Read the saved per-tool session record from IndexedDB, or null if none is stored. */
async function idbGetSession() {
  const db = await openSaveDirDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SESSION_STORE, 'readonly');
    const req = tx.objectStore(SESSION_STORE).get(SESSION_KEY);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

/** Persist `record` as the saved per-tool session, overwriting any existing one. */
async function idbSetSession(record) {
  const db = await openSaveDirDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SESSION_STORE, 'readwrite');
    tx.objectStore(SESSION_STORE).put(record, SESSION_KEY);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

/**
 * Snapshot every develop-setting DOM control into a plain object (the staged
 * crop is tracked separately in sessionRecord.stagedCrop, not here).
 *
 * Why: buildSpec() is the wrong shape to persist — it deliberately OMITS
 *      disabled rows and default-valued fields, so it cannot round-trip a
 *      row's raw enabled/value state back onto the controls. This captures
 *      the full, literal DOM state instead, restored 1:1 by
 *      applySettingsState().
 */
function captureSettingsState() {
  const lens = {};
  for (const name of Object.keys(LENS_UPGRADE_DEFAULTS)) {
    lens[name] = elLensSliders[name].input.value;
  }
  return {
    quality: elDevelopQualitySelect.value,
    cropAspectRatio: elCropAspectRatio.value,
    wb: { enabled: elWbEnable.checked, auto: elWbAuto.checked, temp: elWbTemp.value, tint: elWbTint.value },
    dehaze: { enabled: elDehazeEnable.checked, dehaze: elDehaze.value, sharpen: elSharpen.value },
    lens: { enabled: elLensEnable.checked, values: lens },
    removal: { enabled: elRemovalEnable.checked, instruction: elRemoveInstruction.value },
    aiEnhance: {
      enabled: elAiEnhanceEnable.checked,
      mode: currentAiEnhanceMode(),
      upscale: elAiEnhanceUpscale.value,
      softness: elAiEnhanceSoftness.value,
      amount: elAiEnhanceAmount.value,
      instruction: elAiEnhanceInstruction.value,
      textGuard: elAiEnhanceTextGuard.checked,
      textGuardStrength: elAiEnhanceTextGuardStrength.value,
      blend: elAiEnhanceBlend.value,
    },
  };
}

// #119: the softness value this page used to SHIP as its default, before it was
// established that softness is mflux's input pre-downsample rather than an
// output guard. A restored session holding exactly this value came from the old
// markup, not from a user who dragged the slider there — see applySettingsState().
const LEGACY_SHIPPED_SOFTNESS = '0.18';

/** Apply a captureSettingsState()-shaped object back onto the DOM controls (the restore path). */
function applySettingsState(s) {
  if (!s) return;

  elDevelopQualitySelect.value = s.quality;
  elCropAspectRatio.value = s.cropAspectRatio;

  settingRows.wb.setEnabled(s.wb.enabled);
  elWbAuto.checked = s.wb.auto;
  elWbTemp.value = s.wb.temp;
  elWbTint.value = s.wb.tint;
  updateWbAutoUI();
  updateRangeOutput(elWbTemp, elWbTempOut);
  updateRangeOutput(elWbTint, elWbTintOut);

  settingRows.dehaze.setEnabled(s.dehaze.enabled);
  elDehaze.value = s.dehaze.dehaze;
  elSharpen.value = s.dehaze.sharpen;
  updateRangeOutput(elDehaze, elDehazeOut);
  updateRangeOutput(elSharpen, elSharpenOut);

  settingRows.lens.setEnabled(s.lens.enabled);
  for (const name of Object.keys(LENS_UPGRADE_DEFAULTS)) {
    if (s.lens.values[name] !== undefined) {
      elLensSliders[name].input.value = s.lens.values[name];
      updateLensSliderOutput(name);
    }
  }

  settingRows.removal.setEnabled(s.removal.enabled);
  elRemoveInstruction.value = s.removal.instruction;

  settingRows.aiEnhance.setEnabled(s.aiEnhance.enabled);
  for (const radio of elAiEnhanceModeRadios) {
    radio.checked = radio.value === s.aiEnhance.mode;
  }
  elAiEnhanceUpscale.value = s.aiEnhance.upscale;
  // A session saved by the old page pins softness to the value it shipped, so
  // restoring it verbatim would keep dispatching the pre-downsample forever
  // (the #119 fix would be inert for every returning user). Only that one exact
  // value is dropped — any other number is a deliberate user setting.
  elAiEnhanceSoftness.value =
    s.aiEnhance.softness === LEGACY_SHIPPED_SOFTNESS
      ? elAiEnhanceSoftness.defaultValue
      : s.aiEnhance.softness;
  elAiEnhanceAmount.value = s.aiEnhance.amount;
  elAiEnhanceInstruction.value = s.aiEnhance.instruction;
  elAiEnhanceTextGuard.checked = s.aiEnhance.textGuard;
  elAiEnhanceTextGuardStrength.value = s.aiEnhance.textGuardStrength;
  // Sessions saved before the blend slider existed have no `blend` key at all;
  // assigning undefined to a range input silently snaps it to the range midpoint.
  if (s.aiEnhance.blend !== undefined) elAiEnhanceBlend.value = s.aiEnhance.blend;
  updateAiEnhanceSoftnessOutput();
  updateAiEnhanceAmountOutput();
  updateAiEnhanceTextGuardStrengthOutput();
  updateAiEnhanceBlendOutput();
  updateAiEnhanceModeUI();
}

/** Persist the current settings/crop snapshot into the session record. Cheap — never touches a blob. */
function saveSessionSettings() {
  if (isRestoringSession || !sessionRecord) return;
  sessionRecord.settings = captureSettingsState();
  sessionRecord.stagedCrop = stagedCrop;
  idbSetSession(sessionRecord).catch(() => {});
}

// Debounced so a dragged slider (a burst of 'input' events) writes once,
// shortly after the user stops moving it, rather than on every pixel.
let settingsSaveDebounceTimer = null;
function saveSessionSettingsDebounced() {
  clearTimeout(settingsSaveDebounceTimer);
  settingsSaveDebounceTimer = setTimeout(saveSessionSettings, 400);
}

/**
 * Persist a freshly-chosen source file as a brand-new session, discarding any
 * previously-saved result/job — loading a new photo always supersedes
 * whatever was saved before.
 */
async function saveSessionSource(file) {
  if (isRestoringSession) return;
  sessionRecord = emptySessionRecord();
  sessionRecord.sourceBlob = file;
  sessionRecord.fileName = file.name;
  sessionRecord.fileType = file.type;
  sessionRecord.settings = captureSettingsState();
  sessionRecord.stagedCrop = stagedCrop;
  try {
    await idbSetSession(sessionRecord);
  } catch {
    // Best-effort persistence (private browsing / quota) — must never block
    // the develop workflow itself.
  }
}

/** Persist a just-submitted job id (before it has a result) so a reload mid-poll can re-attach to it. */
function saveSessionJobStart(jobId) {
  if (isRestoringSession || !sessionRecord) return;
  sessionRecord.currentJobId = jobId;
  sessionRecord.resultBlob = null;
  sessionRecord.submitTimestamp = Date.now();
  idbSetSession(sessionRecord).catch(() => {});
}

/** Persist a freshly-fetched result blob against the job id that produced it. */
function saveSessionResult(jobId, blob) {
  if (isRestoringSession || !sessionRecord) return;
  sessionRecord.resultBlob = blob;
  sessionRecord.currentJobId = jobId;
  idbSetSession(sessionRecord).catch(() => {});
}

/**
 * Re-attach to a develop job that was in flight (or had already finished)
 * when the page was last left, using the LIVE status from GET /v1/jobs/{id}
 * — never trusted from the saved record alone, since the job may have kept
 * running, finished, failed, or been evicted entirely while the page was
 * away.
 *
 * Why: A saved jobId with status still queued/running must resume the exact
 *      same overlay + poll loop a fresh submit would have started, with its
 *      elapsed clock continuing from the ORIGINAL submit time (submitted via
 *      wall-clock Date.now(), since performance.now() resets to 0 across a
 *      reload/navigation) rather than snapping back to 0:00.
 * What: 'succeeded' -> fetchResult(jobId) (also re-persists the result via
 *       saveSessionResult()). 'failed' -> drops the stale jobId from the
 *       session and surfaces the error. A non-2xx (typically 404 — server
 *       restarted or the job was evicted) drops the stale jobId and leaves
 *       the restored source/settings alone. Otherwise (still
 *       queued/running) calls startDevelopOverlay(buildSpec()) — the
 *       settings were already restored by this point, so buildSpec()
 *       reproduces a spec close enough for the overlay's short/long duration
 *       estimate — then rewinds its queuedStart so the live elapsed clock
 *       reads as if it had been ticking the whole time, and resumes
 *       pollJob(jobId) (which owns the overlay/result handoff from here,
 *       identically to a fresh submit).
 */
async function reattachJob(jobId, submitTimestamp) {
  let statusBody;
  try {
    const resp = await fetch(`/v1/jobs/${jobId}`);
    if (!resp.ok) {
      sessionRecord.currentJobId = null;
      idbSetSession(sessionRecord).catch(() => {});
      return;
    }
    statusBody = await resp.json();
  } catch {
    // Network error checking the job: leave the saved jobId as-is — the next
    // restore attempt (e.g. another reload) can try again.
    return;
  }

  if (statusBody.status === 'succeeded') {
    setStatus('Job finished while away — fetching result…');
    await fetchResult(jobId);
    return;
  }
  if (statusBody.status === 'failed') {
    sessionRecord.currentJobId = null;
    idbSetSession(sessionRecord).catch(() => {});
    setError(statusBody.error || 'Develop job failed while away.');
    return;
  }

  elAfterPlaceholder.hidden = false;
  elAfterPlaceholder.textContent = 'Developing…';
  setStatus(`Job ${jobId} ${statusBody.status}… (resumed)`);
  startDevelopOverlay(buildSpec());
  if (submitTimestamp && developOverlayState) {
    developOverlayState.queuedStart = performance.now() - (Date.now() - submitTimestamp);
  }
  elSubmitBtn.disabled = true;
  await pollJob(jobId);
  elSubmitBtn.disabled = false;
}

/**
 * Rehydrate the page from a saved per-tool session, if one exists — called
 * once from DOMContentLoaded, after the page's own default-state setup so a
 * restored session always wins over the out-of-the-box defaults.
 *
 * Why: Navigating to the gallery and back (or a reload) must not lose an
 *      in-progress Develop: the loaded source, the current result, every
 *      edited setting, and — if a job was still queued/running — the poll
 *      itself, re-attached by id.
 * What: No-ops if no session (or one with no source photo) is stored. Sets
 *       isRestoringSession=true for the duration so every saveSession*()
 *       writer above is a no-op while this function repopulates the DOM.
 *       Restores the source file into #source-file via a DataTransfer
 *       WITHOUT dispatching 'change' (the real change handler's "new photo"
 *       reset would immediately wipe the result/job being restored here) and
 *       reproduces its Before-pane "file loaded" DOM state directly, then
 *       applySettingsState() + the staged crop, then — if a result blob was
 *       saved — reproduces fetchResult()'s After-pane DOM state (image,
 *       `.has-result`, Save/Save As enabled) so Save doesn't stay wrongly
 *       disabled. Finally, if a jobId was saved, hands off to reattachJob()
 *       (outside the isRestoringSession guard, since fetchResult() and the
 *       overlay/poll it may trigger are themselves legitimate new writes).
 */
async function restoreSession() {
  let session;
  try {
    session = await idbGetSession();
  } catch {
    return;
  }
  if (!session || !session.sourceBlob) return;

  isRestoringSession = true;
  sessionRecord = session;
  try {
    const file = new File([session.sourceBlob], session.fileName || 'restored-image', {
      type: session.fileType || session.sourceBlob.type,
    });
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(file);
    elSourceFile.files = dataTransfer.files;

    elBeforeImg.src = URL.createObjectURL(file);
    elBeforeImg.hidden = false;
    elBeforePlaceholder.hidden = true;
    elBeforeFrame.classList.add('has-image');
    elBeforeImg.addEventListener('load', updateZoomLevelDisplay, { once: true });
    elCropToViewBtn.disabled = false;

    applySettingsState(session.settings);
    stagedCrop = session.stagedCrop || null;
    updateCropStagedIndicator();

    if (session.resultBlob) {
      elAfterImg.src = URL.createObjectURL(session.resultBlob);
      elAfterImg.hidden = false;
      elAfterPlaceholder.hidden = true;
      elAfterImg.addEventListener('load', updateZoomLevelDisplay, { once: true });
      elAfterFrame.classList.add('has-result');
      currentResultBlob = session.resultBlob;
      currentResultUrl = elAfterImg.src;
      currentJobId = session.currentJobId;
      elSaveResultBtn.disabled = false;
      elSavePhotosBtn.disabled = false;
      elSaveAsBtn.disabled = false;
      elCopyResultBtn.disabled = false;
      setStatus('Restored previous result.');
    }
  } finally {
    isRestoringSession = false;
  }

  if (session.currentJobId) {
    await reattachJob(session.currentJobId, session.submitTimestamp);
  }
}

// In-memory cache of the remembered save-directory handle (or null), loaded
// once at startup by loadSaveDirHandle() so repeated saves don't re-hit
// IndexedDB. Updated by chooseSaveDirectory() when the user picks a new one.
let savedDirHandle = null;

/**
 * Load the remembered save-directory handle from IndexedDB (if any) into
 * savedDirHandle and refresh the Save As menu's folder label.
 *
 * Why: The handle must survive page reloads so the plain Save button can
 *      silently reuse it; IndexedDB is queried once at startup rather than
 *      on every save. Only called when HAS_DIRECTORY_PICKER.
 * What: On any failure (e.g. IndexedDB unavailable in private browsing),
 *       leaves savedDirHandle null — the next save just falls back to
 *       `<a download>`, same as a browser without the API at all.
 */
async function loadSaveDirHandle() {
  try {
    savedDirHandle = await idbGetSaveDirHandle();
  } catch {
    savedDirHandle = null;
  }
  updateSaveFolderLabel();
}

/** Reflect the remembered save folder's name (or its absence) in the "Save to folder…" menu item. */
function updateSaveFolderLabel() {
  if (!elSaveAsChangeFolder) return;
  elSaveAsChangeFolder.textContent = savedDirHandle
    ? `Change folder (${savedDirHandle.name})`
    : 'Save to folder…';
}

/**
 * Prompt the user to choose (or change) the save folder, and remember it.
 *
 * Why: This is the ONLY place that ever calls showDirectoryPicker() — the
 *      plain Save button must never prompt for a new folder, only silently
 *      reuse the remembered one (see saveResult()). Runs inside a user
 *      gesture (the menu item's own click handler), which the picker API
 *      requires.
 * What: Closes the Save As popover, opens the native folder picker, and on
 *       success stores the handle (IndexedDB) and updates savedDirHandle +
 *       the menu label. Cancelling the picker (AbortError) is a silent
 *       no-op — no error spam for a deliberate cancel. Any other failure
 *       surfaces via setError().
 */
async function chooseSaveDirectory() {
  closeSaveAsMenu();
  try {
    const handle = await window.showDirectoryPicker({ mode: 'readwrite' });
    savedDirHandle = handle;
    await idbSetSaveDirHandle(handle);
    updateSaveFolderLabel();
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    setError(`Couldn't set save folder: ${err.message}`);
  }
}

/**
 * Ensure `handle` currently has read/write permission, prompting only if
 * the browser hasn't already decided.
 *
 * Why: queryPermission() alone never shows UI; a 'prompt' result must be
 *      escalated via requestPermission(), which requires the SAME user
 *      gesture that triggered the save (so this must be awaited directly
 *      inside a click handler, never deferred).
 * What: Returns true if permission is (or becomes) 'granted'. Returns false
 *       — never throws — for 'denied', a declined prompt, or any error
 *       (e.g. a stale/revoked handle raising NotFoundError); callers treat
 *       false as "fall back to a normal download".
 */
async function ensureDirHandlePermission(handle) {
  try {
    const opts = { mode: 'readwrite' };
    if ((await handle.queryPermission(opts)) === 'granted') return true;
    return (await handle.requestPermission(opts)) === 'granted';
  } catch {
    return false;
  }
}

/** Write `blob` as `filename` into `dirHandle`, creating/overwriting it. Throws on failure — the caller decides how to surface it. */
async function writeBlobToDirectory(dirHandle, filename, blob) {
  const fileHandle = await dirHandle.getFileHandle(filename, { create: true });
  const writable = await fileHandle.createWritable();
  await writable.write(blob);
  await writable.close();
}

/** Trigger a `<a download>` click for `url` named `filename` (the pre-existing browser-Downloads fallback). */
function triggerDownload(url, filename) {
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

/**
 * Save `blob` as `filename` via the desktop app's native "Save As…" dialog
 * (xgen.desktop.launcher._DesktopApi.save_image, called through
 * saveImageNative() in the shared native-save.js — see improve.html's script
 * order), instead of the window-navigating `<a download>` fallback.
 *
 * Why: pywebview's embedded WKWebView does not honour the HTML `download`
 *      attribute — clicking a `<a download>` link there navigates the whole
 *      app window to the blob URL, replacing the UI with the raw image (the
 *      bug this function exists to avoid). Routing through
 *      saveImageNative()/window.pywebview.api.save_image() opens a real
 *      native file-save dialog and writes bytes directly to disk; nothing in
 *      this path ever calls window.location/`<a>`.click(), so the window
 *      never navigates.
 * What: Awaits saveImageNative(blob, filename) (native-save.js). A
 *       {saved: true} response reports success via setStatus(). A
 *       {saved: false, reason: 'cancelled'} response (the user dismissed the
 *       dialog) is a silent no-op — deliberately NOT treated as a failure,
 *       and deliberately NOT falling through to triggerDownload(), since
 *       that fallback is exactly the navigation bug being fixed here. Any
 *       other failure (a decode error, a write error, or a thrown
 *       FileReader/bridge error, all already normalised by
 *       saveImageNative()) surfaces via setError().
 * Test: Not unit-testable from this file (no real window.pywebview in any
 *       JS test runner here); verified interactively in the built .app — see
 *       docs/desktop.md. The Python side (_DesktopApi.save_image) is
 *       unit-tested in tests/test_desktop_launcher.py.
 */
async function saveViaNativeApi(blob, filename) {
  const result = await saveImageNative(blob, filename);
  if (result && result.saved) {
    setStatus(`Saved ${filename}.`);
  } else if (!result || result.reason !== 'cancelled') {
    setError(`Couldn't save ${filename}: ${(result && result.detail) || 'unknown error'}`);
  }
}

/**
 * Import the current result into the macOS Photos library via the desktop
 * app's native bridge (xgen.desktop.launcher._DesktopApi.save_to_photos,
 * called through saveToPhotosNative() in native-save.js).
 *
 * Why: Desktop-only — Photos.app has no browser equivalent, so this is
 *      wired to a button (#save-photos-btn) that stays `hidden` unless
 *      hasNativePhotosApi() at DOMContentLoaded (see the event-wiring
 *      section below). Reuses resolveResultBlob() so the imported bytes
 *      match whatever format is currently selected, identical to
 *      saveResult().
 * What: Resolves the current result's blob via resolveResultBlob(getSavedFormat()),
 *       then awaits saveToPhotosNative(blob, filename). Reports success via
 *       setStatus(); a cancelled/denied import is not a distinguishable
 *       outcome for Photos (there is no dialog to cancel), so any
 *       {saved: false} response surfaces via setError().
 * Test: Not unit-testable from this file (no real window.pywebview in any
 *       JS test runner here); verified interactively in the built .app — see
 *       docs/desktop.md. The Python side (_DesktopApi.save_to_photos) is
 *       unit-tested in tests/test_desktop_launcher.py.
 */
async function saveToPhotos() {
  if (!currentResultUrl || !currentJobId) return;
  const fmt = getSavedFormat();
  const ext = SAVE_AS_EXTENSIONS[fmt];
  const filename = `${resultFilenameStem()}.${ext}`;

  const resolved = await resolveResultBlob(fmt);
  if (!resolved) return;
  const { blob, url, revoke } = resolved;

  try {
    const result = await saveToPhotosNative(blob, filename);
    if (result && result.saved) {
      setStatus(`Imported ${filename} into Photos.`);
    } else {
      setError(`Couldn't import into Photos: ${(result && result.detail) || 'unknown error'}`);
    }
  } finally {
    if (revoke) {
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  }
}

/**
 * Copy the AFTER pane's image — the develop result — to the system clipboard.
 *
 * Why: "Copy" on this page means the RESULT, never the Before image: silently
 *      copying the source when there is no result would hand the user the one
 *      thing they did not ask for, undetectably. That case cannot arise here —
 *      #copy-result-btn is disabled in lockstep with #save-result-btn, so it is
 *      only live once a result is actually showing (see the four
 *      elSaveResultBtn.disabled sites) — and the `!currentResultBlob` guard
 *      below is the belt to that braces.
 * What: Always copies the PNG result already held in memory from fetchResult(),
 *       NOT the Save As format selection: PNG is the only image format WebKit
 *       will put on the clipboard (see copy-image.js's header), so honouring a
 *       JPEG/TIFF choice here would either re-encode straight back to PNG or
 *       produce an empty clipboard. Passing Promise.resolve(currentResultBlob)
 *       — rather than awaiting it — keeps the ClipboardItem construction inside
 *       this click's own turn, which is what the write's user-activation
 *       requirement needs. Success and failure both surface through this page's
 *       existing setStatus()/setError() pair, with the byte count included so a
 *       large, slow copy is visibly accounted for.
 * Test: Wiring is asserted from the served JS in tests/test_serve_copy_image.py;
 *       the clipboard behaviour itself is not reachable from a JS test runner
 *       here — see copy-image.js's Test note.
 */
async function copyResult() {
  if (!currentResultBlob) return;
  const filename = `${resultFilenameStem()}.png`;

  setError(null);
  setStatus(`Copying ${filename}…`);
  elCopyResultBtn.disabled = true;

  const result = await copyImage(Promise.resolve(currentResultBlob), filename);

  elCopyResultBtn.disabled = false;
  if (result.copied) {
    const size = describeCopyBytes(result.bytes);
    setStatus(size ? `Copied ${filename} to the clipboard (${size}).` : `Copied ${filename}.`);
  } else {
    setStatus('');
    setError(`Couldn't copy ${filename}: ${result.detail || result.reason}`);
  }
}

/**
 * Resolve the blob to save for `fmt` ("png" | "jpeg" | "tiff").
 *
 * Why: Both the plain Save button and every Save As format need "the bytes
 *      for this format" — PNG is already in memory from fetchResult(),
 *      JPEG/TIFF require a round trip to the backend's re-encode endpoint.
 *      Centralising this avoids two copies of the fetch-and-error-handle
 *      logic that used to live separately in Save and Save As.
 * What: For "png", reuses currentResultBlob/currentResultUrl directly (no
 *       network round-trip). Otherwise fetches
 *       `/v1/jobs/${currentJobId}/result?format=${fmt}`. Returns
 *       { blob, url, revoke } on success — `revoke` is true only when `url`
 *       is a freshly-created object URL the caller must
 *       URL.revokeObjectURL() when done (the reused PNG url stays owned by
 *       #after-img). Returns null (after calling setError()) on a failed
 *       fetch.
 */
async function resolveResultBlob(fmt) {
  if (fmt === 'png' && currentResultBlob) {
    return { blob: currentResultBlob, url: currentResultUrl, revoke: false };
  }
  try {
    const resp = await fetch(`/v1/jobs/${currentJobId}/result?format=${fmt}`);
    if (!resp.ok) {
      const detail = await resp.text();
      setError(`Save ${fmt.toUpperCase()} failed (${resp.status}): ${detail}`);
      return null;
    }
    const blob = await resp.blob();
    return { blob, url: URL.createObjectURL(blob), revoke: true };
  } catch (err) {
    setError(`Save network error: ${err.message}`);
    return null;
  }
}

/**
 * Save the current result, preferring the remembered save directory and
 * falling back to a browser download.
 *
 * Why: The single implementation behind both the plain Save button (called
 *      with no argument — reuses getSavedFormat() and any remembered
 *      directory silently) and each Save As format choice (called with an
 *      explicit fmt, which also becomes the new remembered format). Must be
 *      invoked directly from a user-gesture handler, since both
 *      ensureDirHandlePermission()'s requestPermission() call and the native
 *      save dialog require one.
 * What: Resolves fmt via getSavedFormat() when omitted and records it via
 *       setSavedFormat(); resolves the blob via resolveResultBlob(). Inside
 *       the desktop app (hasNativeSaveApi()), routes through
 *       saveViaNativeApi() and returns — this branch NEVER falls through to
 *       triggerDownload(), because that `<a download>` fallback is exactly
 *       what replaces the whole app window with the raw image on pywebview
 *       (see saveViaNativeApi's Why note); a cancelled or failed native save
 *       is handled entirely inside saveViaNativeApi. Otherwise (a real
 *       browser tab), if HAS_DIRECTORY_PICKER, a directory is remembered,
 *       and permission is (or becomes) granted, writes the file directly
 *       into that directory and reports success via setStatus() — no
 *       browser download. A write failure after permission was granted
 *       surfaces via setError() and THEN falls back to a download, so the
 *       result is never silently lost. In every other browser case (no API,
 *       no remembered directory, denied permission, or a cancelled prompt)
 *       falls back to the pre-existing `<a download>` behaviour. No-ops if
 *       there is no current result/job.
 * Test: saveResult('png') with no remembered directory downloads via <a>,
 *       identical to the old downloadCurrentResult(). With a granted
 *       remembered directory it instead writes into that directory and
 *       never triggers a browser download. Inside the desktop app (stubbed
 *       window.pywebview.api), routes through saveViaNativeApi() and never
 *       calls triggerDownload() — see saveViaNativeApi's own Test note for
 *       why that path isn't unit-tested from this file.
 */
async function saveResult(fmt) {
  if (!currentResultUrl || !currentJobId) return;
  const resolvedFmt = fmt || getSavedFormat();
  setSavedFormat(resolvedFmt);

  const ext = SAVE_AS_EXTENSIONS[resolvedFmt];
  const filename = `${resultFilenameStem()}.${ext}`;

  const resolved = await resolveResultBlob(resolvedFmt);
  if (!resolved) return;
  const { blob, url, revoke } = resolved;

  try {
    if (hasNativeSaveApi()) {
      // Desktop app: native save dialog only. Deliberately never falls
      // through to the code below — see this function's What note.
      await saveViaNativeApi(blob, filename);
      return;
    }
    if (HAS_DIRECTORY_PICKER && savedDirHandle) {
      const permitted = await ensureDirHandlePermission(savedDirHandle);
      if (permitted) {
        try {
          await writeBlobToDirectory(savedDirHandle, filename, blob);
          setStatus(`Saved ${filename} to ${savedDirHandle.name}.`);
          return;
        } catch (err) {
          setError(`Couldn't write to ${savedDirHandle.name}: ${err.message}`);
          // Fall through to the download fallback so the result is never
          // silently lost even when the remembered folder stops working.
        }
      }
    }
    triggerDownload(url, filename);
  } finally {
    if (revoke) {
      // Give the download a moment to actually start before revoking.
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  }
}

/** True while the Save As popover is open. */
function isSaveAsMenuOpen() {
  return !elSaveAsMenu.hidden;
}

/** Dismiss the Save As popover on a pointerdown outside it (and outside the button). */
function handleSaveAsOutsideClick(event) {
  if (elSaveAsMenu.contains(event.target) || event.target === elSaveAsBtn) return;
  closeSaveAsMenu();
}

/** Dismiss the Save As popover on Escape, returning focus to its button. */
function handleSaveAsEscape(event) {
  if (event.key !== 'Escape') return;
  closeSaveAsMenu();
  elSaveAsBtn.focus();
}

/**
 * Open the Save As popover (anchored under #save-as-btn via CSS) and start
 * listening for a dismissal (click outside, or Escape).
 *
 * Why: A small anchored popover (not a full-screen modal) needs its own
 *      lightweight "click outside to dismiss" handling — the global
 *      listeners are only attached while the popover is actually open, so
 *      they cost nothing the rest of the time.
 */
function openSaveAsMenu() {
  elSaveAsMenu.hidden = false;
  elSaveAsBtn.setAttribute('aria-expanded', 'true');
  document.addEventListener('pointerdown', handleSaveAsOutsideClick, true);
  document.addEventListener('keydown', handleSaveAsEscape, true);
}

/** Close the Save As popover and remove its dismissal listeners. */
function closeSaveAsMenu() {
  elSaveAsMenu.hidden = true;
  elSaveAsBtn.setAttribute('aria-expanded', 'false');
  document.removeEventListener('pointerdown', handleSaveAsOutsideClick, true);
  document.removeEventListener('keydown', handleSaveAsEscape, true);
}

/** Toggle the Save As popover open/closed. */
function toggleSaveAsMenu() {
  if (isSaveAsMenuOpen()) {
    closeSaveAsMenu();
  } else {
    openSaveAsMenu();
  }
}

/**
 * Save the current result explicitly re-encoded to `fmt` ("png" | "jpeg" |
 * "tiff"), and remember `fmt` as the new default for the plain Save button.
 *
 * Why: Save As is the only way to CHOOSE a format (as opposed to the plain
 *      Save button, which always reuses whatever was last chosen) — the
 *      actual save/write/download work is identical either way, so this
 *      just closes the popover and delegates to saveResult().
 * What: Closes the popover, then calls saveResult(fmt).
 * Test: saveAsFormat('png') with a current result saves currentResultBlob
 *       with a ".png" filename and no network request. saveAsFormat('jpeg')
 *       fetches ?format=jpeg and saves its body with a ".jpg" filename.
 */
async function saveAsFormat(fmt) {
  closeSaveAsMenu();
  await saveResult(fmt);
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', async () => {
  elForm = document.getElementById('improve-form');
  elSourceFile = document.getElementById('source-file');
  elSubmitBtn = document.getElementById('submit-btn');
  elDevelopQualitySelect = document.getElementById('develop-quality-select');

  elCropAspectRatio = document.getElementById('crop-aspect-ratio');
  elCropStagedIndicator = document.getElementById('crop-staged-indicator');
  elCropStagedSize = document.getElementById('crop-staged-size');
  elCropStagedClear = document.getElementById('crop-staged-clear');

  elWbAuto = document.getElementById('wb-auto');
  elWbTemp = document.getElementById('wb-temp');
  elWbTempOut = document.getElementById('wb-temp-out');
  elWbTint = document.getElementById('wb-tint');
  elWbTintOut = document.getElementById('wb-tint-out');

  elDehaze = document.getElementById('dehaze');
  elDehazeOut = document.getElementById('dehaze-out');
  elSharpen = document.getElementById('sharpen');
  elSharpenOut = document.getElementById('sharpen-out');

  elUpgradeLensBtn = document.getElementById('upgrade-lens-btn');
  elResetDefaultsBtn = document.getElementById('reset-defaults-btn');
  elLensSliders = {};
  for (const name of Object.keys(LENS_UPGRADE_DEFAULTS)) {
    elLensSliders[name] = {
      input: document.getElementById(name),
      output: document.getElementById(`${name}-out`),
    };
  }

  elRemoveInstruction = document.getElementById('remove-instruction');

  elAiEnhanceInstruction = document.getElementById('ai-enhance-instruction');
  elAiEnhanceModeRadios = document.getElementsByName('ai-enhance-mode');
  elAiEnhanceFaithfulFields = document.getElementById('ai-enhance-faithful-fields');
  elAiEnhanceCreativeFields = document.getElementById('ai-enhance-creative-fields');
  elAiEnhanceUpscale = document.getElementById('ai-enhance-upscale');
  elAiEnhanceSoftness = document.getElementById('ai-enhance-softness');
  elAiEnhanceSoftnessOut = document.getElementById('ai-enhance-softness-out');
  elAiEnhanceAmount = document.getElementById('ai-enhance-amount');
  elAiEnhanceAmountOut = document.getElementById('ai-enhance-amount-out');
  elAiEnhanceTextGuard = document.getElementById('ai-enhance-text-guard');
  elAiEnhanceTextGuardStrength = document.getElementById('ai-enhance-text-guard-strength');
  elAiEnhanceTextGuardStrengthOut = document.getElementById('ai-enhance-text-guard-strength-out');
  elAiEnhanceTextGuardStrengthLabel = document.getElementById(
    'ai-enhance-text-guard-strength-label'
  );
  elAiEnhanceBlend = document.getElementById('ai-enhance-blend');
  elAiEnhanceBlendOut = document.getElementById('ai-enhance-blend-out');

  elStatusMsg = document.getElementById('status-msg');
  elErrorMsg = document.getElementById('error-msg');

  elBeforeFrame = document.getElementById('before-frame');
  elAfterFrame = document.getElementById('after-frame');
  elBeforeImg = document.getElementById('before-img');
  elAfterImg = document.getElementById('after-img');
  elBeforePlaceholder = document.getElementById('before-placeholder');
  elAfterPlaceholder = document.getElementById('after-placeholder');

  elDevelopOverlay = document.getElementById('develop-overlay');
  elDevelopOverlayBackdrop = document.getElementById('develop-overlay-backdrop');
  elDevelopOverlayRing = document.getElementById('develop-overlay-ring');
  elDevelopOverlayPercent = document.getElementById('develop-overlay-percent');
  elDevelopOverlayLabel = document.getElementById('develop-overlay-label');
  elDevelopOverlayElapsed = document.getElementById('develop-overlay-elapsed');
  elDevelopOverlayStageElapsed = document.getElementById('develop-overlay-stage-elapsed');
  elDevelopOverlayStageSummary = document.getElementById('develop-overlay-stage-summary');

  elZoomOutBtn = document.getElementById('zoom-out-btn');
  elZoomInBtn = document.getElementById('zoom-in-btn');
  elZoomFitBtn = document.getElementById('zoom-fit-btn');
  elZoom100Btn = document.getElementById('zoom-100-btn');
  elZoomLevel = document.getElementById('zoom-level');
  elCropToViewBtn = document.getElementById('crop-to-view-btn');
  elUploadBtn = document.getElementById('upload-btn');
  elSaveResultBtn = document.getElementById('save-result-btn');
  elCopyResultBtn = document.getElementById('copy-result-btn');
  elSavePhotosBtn = document.getElementById('save-photos-btn');
  elSaveAsBtn = document.getElementById('save-as-btn');
  elSaveAsMenu = document.getElementById('save-as-menu');
  elSaveAsFormatBtns = document.querySelectorAll('#save-as-menu .save-as-format');
  elSaveAsChangeFolder = document.getElementById('save-as-change-folder');
  elSaveAsFolderDivider = document.getElementById('save-as-folder-divider');

  // "Save to Photos" only exists inside the desktop app (Photos.app has no
  // browser equivalent) — stays hidden in a plain browser tab. See
  // native-save.js's hasNativePhotosApi().
  elSavePhotosBtn.hidden = !hasNativePhotosApi();

  // Copy needs navigator.clipboard.write + ClipboardItem. Both are present in
  // the desktop app's WKWebView and in every current browser, but an engine
  // without them can only fail on click, so hide rather than offer a dead
  // control — same treatment as "Save to Photos" above. It stays `disabled`
  // until a result exists, in lockstep with #save-result-btn. See
  // copy-image.js's canCopyImages().
  elCopyResultBtn.hidden = !canCopyImages();
  elCopyResultBtn.addEventListener('click', copyResult);

  elLensEnable = document.getElementById('lens-enable');
  elAiEnhanceEnable = document.getElementById('ai-enhance-enable');
  elWbEnable = document.getElementById('wb-enable');
  elDehazeEnable = document.getElementById('dehaze-enable');
  elRemovalEnable = document.getElementById('removal-enable');

  // Source file selection: drag-and-drop, paste, and the classic file input,
  // all targeting the Before pane itself.
  setupBeforeDropTarget();

  // Before-image preview (local, no round-trip) + reset the viewer for a new photo.
  elSourceFile.addEventListener('change', () => {
    const file = elSourceFile.files[0];
    if (file) {
      elBeforeImg.src = URL.createObjectURL(file);
      elBeforeImg.hidden = false;
      elBeforePlaceholder.hidden = true;
      elBeforeFrame.classList.add('has-image');
      elBeforeImg.addEventListener('load', updateZoomLevelDisplay, { once: true });
      elCropToViewBtn.disabled = false;
      // A real, user-chosen source always supersedes whatever session was
      // saved before (restoreSession()'s silent DataTransfer assignment
      // never dispatches this 'change' event, so this only fires for an
      // actual new upload/drop/paste).
      saveSessionSource(file);
    } else {
      elBeforeImg.hidden = true;
      elBeforePlaceholder.hidden = false;
      elBeforeFrame.classList.remove('has-image');
      elCropToViewBtn.disabled = true;
    }
    elAfterImg.hidden = true;
    elAfterImg.removeAttribute('src');
    elAfterFrame.classList.remove('has-result');
    elAfterFrame.removeAttribute('title');
    elAfterImg.removeAttribute('title');
    elAfterPlaceholder.hidden = false;
    elAfterPlaceholder.textContent = 'Run Develop to see the result';
    resetViewerTransform();

    // A staged crop's pixel coordinates are tied to the PREVIOUS photo's
    // native dimensions -- carrying it over to a newly-chosen source would
    // silently apply the wrong region (or an out-of-bounds one).
    clearStagedCrop();

    // A freshly-chosen source photo has no result yet — disable Save/Save As
    // until the next successful fetchResult().
    elSaveResultBtn.disabled = true;
    elSavePhotosBtn.disabled = true;
    elSaveAsBtn.disabled = true;
    elCopyResultBtn.disabled = true;
    closeSaveAsMenu();
    currentResultBlob = null;
    currentResultUrl = null;
    currentJobId = null;
  });

  // Collapsible setting rows (accordion): the header toggles the body
  // open/closed; the checkbox only enables the row (included in buildSpec()).
  // The two are fully decoupled -- see setupSettingRow().
  settingRows = {
    lens: setupSettingRow('lens', { onEnable: applyLensUpgradeDefaults }),
    aiEnhance: setupSettingRow('ai-enhance'),
    wb: setupSettingRow('wb'),
    dehaze: setupSettingRow('dehaze'),
    removal: setupSettingRow('removal'),
  };

  // Close any open toolbar dropdown on an outside click, Escape, or window
  // resize (a resized window can strand a clamped-open dropdown in the
  // wrong place — simplest correct behavior is to just close it).
  document.addEventListener('click', () => closeAllDropdowns());
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') closeAllDropdowns();
  });
  window.addEventListener('resize', () => closeAllDropdowns());

  // Lens upgrade: the button re-applies (and, if the row isn't already
  // enabled, also enables) the tuned defaults -- see setupSettingRow's
  // onEnable, which calls applyLensUpgradeDefaults(). Also expand the row so
  // the just-applied values are visible; expansion is otherwise decoupled
  // from enablement, but this explicit button click is a reasonable
  // exception -- the user asked to see what "tuned defaults" means.
  elUpgradeLensBtn.addEventListener('click', () => {
    settingRows.lens.setEnabled(true);
    settingRows.lens.setExpanded(true);
    saveSessionSettingsDebounced();
  });
  for (const name of Object.keys(LENS_UPGRADE_DEFAULTS)) {
    elLensSliders[name].input.addEventListener('input', () => updateLensSliderOutput(name));
  }

  // Reset to defaults: the escape hatch from a restored session's pinned
  // settings (see resetToDefaults()). Deliberately NOT stopPropagation'd —
  // the click should also close whatever dropdown is open, since the reset
  // has just changed what's inside it.
  elResetDefaultsBtn.addEventListener('click', resetToDefaults);

  // Crop: no accordion row any more -- #crop-aspect-ratio just needs its
  // initial indicator state (hidden -- nothing staged yet on page load).
  updateCropStagedIndicator();

  // White balance.
  elWbAuto.addEventListener('change', updateWbAutoUI);
  updateWbAutoUI();
  elWbTemp.addEventListener('input', () => updateRangeOutput(elWbTemp, elWbTempOut));
  elWbTint.addEventListener('input', () => updateRangeOutput(elWbTint, elWbTintOut));

  // Dehaze / sharpen.
  elDehaze.addEventListener('input', () => updateRangeOutput(elDehaze, elDehazeOut));
  elSharpen.addEventListener('input', () => updateRangeOutput(elSharpen, elSharpenOut));

  // AI-enhance mode: reveal/hide the faithful (upscale/softness) vs creative
  // (rework amount/instruction) field groups, and keep their readouts in sync.
  for (const radio of elAiEnhanceModeRadios) {
    radio.addEventListener('change', updateAiEnhanceModeUI);
  }
  elAiEnhanceAmount.addEventListener('input', updateAiEnhanceAmountOutput);
  elAiEnhanceSoftness.addEventListener('input', updateAiEnhanceSoftnessOutput);
  elAiEnhanceTextGuard.addEventListener('change', updateAiEnhanceTextGuardUI);
  elAiEnhanceTextGuardStrength.addEventListener('input', updateAiEnhanceTextGuardStrengthOutput);
  elAiEnhanceBlend.addEventListener('input', updateAiEnhanceBlendOutput);
  updateAiEnhanceAmountOutput();
  updateAiEnhanceSoftnessOutput();
  updateAiEnhanceTextGuardStrengthOutput();
  updateAiEnhanceBlendOutput();
  updateAiEnhanceModeUI();

  // Zoom/pan viewer.
  setupViewer();
  renderViewerTransform();

  // Sensible out-of-the-box defaults: lens upgrade + auto white balance +
  // mild dehaze/sharpen enabled (still collapsed); everything else stays
  // unchecked. See applyDefaultEnabledSettings() docstring.
  applyDefaultEnabledSettings();

  // Quality selector: start from the persisted settings default (falls back
  // to the select's own HTML default, "balanced", on fetch failure). Awaited
  // so a subsequently-restored session's own saved quality (below) always
  // wins over this server default, not whichever fetch happens to resolve
  // last.
  await loadDefaultQuality();

  // Submit.
  elForm.addEventListener('submit', submitDevelop);

  // Cheap settings/crop persistence: any 'change' (checkbox/select) or
  // 'input' (slider/textarea) anywhere on the page schedules a debounced
  // save (see saveSessionSettingsDebounced()) — delegated on `document`
  // since the toolbar's setting controls live outside #improve-form.
  document.addEventListener('change', saveSessionSettingsDebounced);
  document.addEventListener('input', saveSessionSettingsDebounced);

  // Rehydrate a saved session (source photo, result, settings, and any
  // still-running job), if one exists — must run after every default/state
  // setup above so a restored session always wins.
  await restoreSession();

  // Deep-link intake (?image=<gallery path>) runs LAST so an explicit "Open in
  // Improve" from the gallery always supersedes whatever restoreSession()
  // rehydrated. No-op when the URL carries no ?image.
  await loadDeepLinkImage();
});
