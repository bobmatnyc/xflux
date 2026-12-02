/*
 * Generate page logic — multi-provider text-to-image / img2img.
 *
 * Why: A no-build client for POST /v1/generate. Mirrors improve.js's
 *      submit -> poll(/v1/jobs/{id}) -> fetchResult(/v1/jobs/{id}/result)
 *      flow, plus a provider toggle (Local MLX / Together / AtlasCloud /
 *      Fireworks) that reshapes the controls and filters the model list from
 *      GET /v1/models by provider.
 * What: Local provider sends width/height and (optionally) an img2img source
 *       via multipart; Together and AtlasCloud send width/height + a moderation
 *       toggle as JSON; Fireworks sends aspect_ratio + a moderation toggle as JSON.
 *       A source-image upload is shown for LOCAL (any model — strength-based
 *       img2img) and for a CLOUD image-EDIT model (kind==="edit", e.g. Kontext),
 *       whose source is sent via multipart too; it stays hidden for cloud t2i
 *       models. The ?image= deep-link loads a gallery image as the local
 *       img2img source (mirrors improve.js loadDeepLinkImage).
 */

'use strict';

const POLL_INTERVAL_MS = 1200;
const POLL_STALL_TIMEOUT_MS = 10 * 60 * 1000;

// --- Aspect ratio + resolution -> derived width/height ---------------------
// The Resolution select is the SHORT side (px); width/height are derived from
// the Aspect ratio so the shorter dimension equals the chosen resolution, then
// each derived dimension is floored to a multiple of DIM_MULTIPLE. FLUX/mflux
// reject dimensions that are not a multiple of 16 (see xgen.develop.removal
// _DIM_MULTIPLE / _round_to_multiple, which floors the same way). 720 and 1440
// are both exact multiples of 16, so the short side always stays on its tier.
// Sticky per-device via localStorage (distinct keys from the Video page).
const DIM_MULTIPLE = 16;
const LS_ASPECT_KEY = 'xflux.generate.aspect';
const LS_RESOLUTION_KEY = 'xflux.generate.resolution';

// --- Sticky provider + model choice -----------------------------------------
// The last explicitly-chosen provider and model stick per-device via
// localStorage (same convention as the aspect/resolution keys above and
// theme.js's 'xflux-theme'). The model is stored under a PER-PROVIDER key so
// switching providers never clobbers the remembered model of the one you
// switch back to. A stored value that is no longer offered (model list
// changed) is silently ignored — the default wins, never a broken selection.
const LS_PROVIDER_KEY = 'xflux.generate.provider';
const LS_MODEL_KEY_PREFIX = 'xflux.generate.model.';

function floorToMultiple(value, multiple) {
  return Math.max(multiple, Math.floor(value / multiple) * multiple);
}

/**
 * Derive {width, height} from an aspect ratio and a short-side resolution (px).
 * Landscape ratios put the long edge on width; portrait ratios put it on height;
 * 1:1 is square. Each dimension is floored to a multiple of 16.
 *   1:1  720 -> 720x720    1:1  1440 -> 1440x1440
 *   16:9 720 -> 1280x720   16:9 1440 -> 2560x1440
 *   9:16 720 -> 720x1280   9:16 1440 -> 1440x2560
 *   3:2  720 -> 1072x720   3:2  1440 -> 2160x1440
 *   2:3  720 -> 720x1072   2:3  1440 -> 1440x2160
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

/** @type {Array<{name:string,provider:string,kind:string,supports_img2img:boolean,default_steps:number,default_guidance:number|null,moderated:boolean,max_images:number}>} */
let allModels = [];
/**
 * Selected source images, in order. One for local img2img / a single-image
 * cloud edit; up to the selected model's max_images for a multi-image cloud
 * edit model (#108). Submitted as one `file` multipart part each.
 * @type {File[]}
 */
let sourceFiles = [];

// --- Element handles (assigned in init) ------------------------------------
let elForm, elProviderRadios, elModel, elModelBadge, elPrompt, elLocalControls, elFwControls,
    elModerationControls, elFwWarn, elTogetherWarn, elAtlasWarn, elWidth, elHeight, elAspect,
    elAspectRatio, elResolution,
    elModeration, elSteps, elGuidance, elSeed, elImg2img, elImg2imgTitle,
    elStrengthBlock, elEditHint, elUploadBtn,
    elSourceFile, elSourceThumbs, elSourceLimit, elSourceClear, elStrength, elStrengthOut,
    elAdvanced, elSystemPrompt, elSystemNegative,
    elSubmit, elSubmitLabel, elProgressFill,
    elStatus, elError, elResult, elResultImg, elResultGallery;

const SUBMIT_IDLE_LABEL = '✨ Generate';
const SUBMIT_BUSY_LABEL = 'Generating…';

// --- Elapsed-seconds counter -----------------------------------------------
// A live "Generating… 12s" counter on the submit label, shown for the WHOLE
// generation regardless of provider. For a cloud job (indeterminate sweep, no
// per-step fraction) it is the only running feedback the user gets; for a local
// job it sits harmlessly alongside the real determinate fill. It is driven off
// wall-clock time on the client (never a faked fraction), and the label text is
// NOT an aria-live region, so the per-second updates stay silent to assistive
// tech (aria-busy already conveys "in progress").
let elapsedTimer = null;
let elapsedStartMs = 0;

function renderElapsed() {
  const secs = Math.max(0, Math.floor((Date.now() - elapsedStartMs) / 1000));
  elSubmitLabel.textContent = `${SUBMIT_BUSY_LABEL} ${secs}s`;
}

function startElapsedTimer() {
  stopElapsedTimer();
  elapsedStartMs = Date.now();
  renderElapsed();
  elapsedTimer = setInterval(renderElapsed, 1000);
}

function stopElapsedTimer() {
  if (elapsedTimer !== null) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

/**
 * Toggle the submit button's busy state: aria-busy drives the CSS
 * left-to-right progress-fill sweep (see generate.html's #gen-submit rules).
 * A job STARTS indeterminate (no fraction known yet) and — for LOCAL (mflux)
 * jobs only — switches to a determinate fill once /v1/jobs/{id} reports a real
 * per-step progress fraction (see pollJob -> setDeterminateProgress). Cloud
 * jobs never report a fraction, so they stay on the indeterminate sweep. Every
 * busy transition resets to the indeterminate state so a fresh run never
 * inherits the previous run's determinate width. While busy, a live
 * elapsed-seconds counter runs on the label ("Generating… 12s"); it stops and
 * the label returns to idle when busy clears (completion / error / cancel).
 */
function setSubmitBusy(busy) {
  elSubmit.disabled = busy;
  elSubmit.setAttribute('aria-busy', busy ? 'true' : 'false');
  if (busy) {
    startElapsedTimer();            // sets the label to "Generating… 0s"
  } else {
    stopElapsedTimer();
    elSubmitLabel.textContent = SUBMIT_IDLE_LABEL;
  }
  clearDeterminateProgress();
}

/**
 * Switch the submit-button fill to a DETERMINATE width = fraction (0..1),
 * disabling the indeterminate sweep. Keeps aria-valuenow (0..100) in sync and
 * exposes the current diffusion step via aria-valuetext when known. Called only
 * for LOCAL jobs that report a real per-step fraction.
 */
function setDeterminateProgress(fraction, step, total) {
  const f = Math.max(0, Math.min(1, Number(fraction) || 0));
  elSubmit.classList.add('gen-progress-determinate');
  if (elProgressFill) elProgressFill.style.transform = 'scaleX(' + f + ')';
  const pct = Math.round(f * 100);
  elSubmit.setAttribute('aria-valuemin', '0');
  elSubmit.setAttribute('aria-valuemax', '100');
  elSubmit.setAttribute('aria-valuenow', String(pct));
  elSubmit.setAttribute(
    'aria-valuetext',
    (step != null && total != null) ? ('Step ' + step + ' of ' + total) : (pct + '%')
  );
}

/**
 * Return the fill to the indeterminate state: drop the determinate class, clear
 * the inline transform (so the CSS sweep governs again), and remove the
 * aria-value* attributes so the button reads as "busy, no known fraction".
 */
function clearDeterminateProgress() {
  elSubmit.classList.remove('gen-progress-determinate');
  if (elProgressFill) elProgressFill.style.transform = '';
  elSubmit.removeAttribute('aria-valuenow');
  elSubmit.removeAttribute('aria-valuemin');
  elSubmit.removeAttribute('aria-valuemax');
  elSubmit.removeAttribute('aria-valuetext');
}

function selectedProvider() {
  for (const r of elProviderRadios) if (r.checked) return r.value;
  return 'local';
}

function setError(msg) {
  if (!msg) { elError.hidden = true; elError.textContent = ''; return; }
  elError.hidden = false;
  elError.textContent = msg;
}

function setStatus(msg) { elStatus.textContent = msg || ''; }

/** Populate the model <select> with the models served by the active provider. */
function populateModels() {
  const provider = selectedProvider();
  const models = allModels.filter(m => m.provider === provider);
  elModel.innerHTML = '';
  for (const m of models) {
    const opt = document.createElement('option');
    opt.value = m.name;
    // Native <option> elements render plain text only (no HTML badge), so a
    // moderated model gets a shield-emoji suffix right in the option label —
    // visible while browsing the dropdown, before a model is even selected.
    // The fuller #gen-model-badge chip (with tooltip) reinforces this for
    // whichever model ends up selected (see applyProviderUI).
    opt.textContent = m.moderated ? `${m.name} \u{1F6E1}` : m.name;
    if (m.moderated) {
      opt.title = "This model enforces the provider's content policy, which can't be disabled.";
    }
    elModel.appendChild(opt);
  }
  // Sensible defaults: prefer a fast model when present.
  const preferred = provider === 'local'
    ? 'zimage-turbo'
    : provider === 'together'
      ? 'black-forest-labs/FLUX.1-schnell'
      : provider === 'atlascloud'
        ? 'black-forest-labs/flux-schnell'
        : 'flux-1-schnell-fp8';
  if (models.some(m => m.name === preferred)) elModel.value = preferred;
  // Sticky model: the user's last explicit choice for THIS provider wins over
  // the preferred default when it is still offered; a stale name is ignored.
  try {
    const stored = localStorage.getItem(LS_MODEL_KEY_PREFIX + provider);
    if (stored && models.some(m => m.name === stored)) elModel.value = stored;
  } catch (err) {
    // Non-fatal: persistence is a nicety, not a requirement.
  }
}

/** Persist the active provider so it is restored on the next page load. */
function saveProviderPref() {
  try {
    localStorage.setItem(LS_PROVIDER_KEY, selectedProvider());
  } catch (err) {
    // Non-fatal: persistence is a nicety, not a requirement.
  }
}

/** Persist the selected model under the active provider's own key. */
function saveModelPref() {
  try {
    if (elModel.value) localStorage.setItem(LS_MODEL_KEY_PREFIX + selectedProvider(), elModel.value);
  } catch (err) {
    // Non-fatal: persistence is a nicety, not a requirement.
  }
}

/**
 * Re-check the stored provider radio (before the model list loads, so
 * populateModels() filters by the restored provider and can then restore the
 * per-provider model on top — provider first, model second). A stored value
 * that matches no radio is ignored: the markup default (local) stays checked.
 */
function restoreProviderPref() {
  try {
    const stored = localStorage.getItem(LS_PROVIDER_KEY);
    if (!stored) return;
    for (const r of elProviderRadios) {
      if (r.value === stored) r.checked = true;
    }
  } catch (err) {
    // Non-fatal: fall back to the markup default.
  }
}

/** Reshape the controls to the active provider (and hide img2img when unsupported). */
function applyProviderUI() {
  const provider = selectedProvider();
  const isLocal = provider === 'local';
  const isFireworks = provider === 'fireworks';
  const isTogether = provider === 'together';
  const isAtlas = provider === 'atlascloud';
  const isCloud = isFireworks || isTogether || isAtlas;
  const model = allModels.find(m => m.provider === provider && m.name === elModel.value);
  // A cloud image-EDIT model is flagged by its kind ("edit"); the local provider
  // does img2img on ANY model via a denoising strength (supports_img2img=True).
  const isEdit = !!(model && model.kind === 'edit');
  // Reveal the source-image upload when: local (any local model, strength-based
  // img2img) OR a cloud edit model (instruction-based edit). A cloud t2i model
  // never shows it, even though its provider-level supports_img2img is True.
  const showSource = isLocal ? (model ? model.supports_img2img : true) : isEdit;

  // Provider-moderated badge: informational only, never blocks selection. Shown
  // only for models whose CATALOGUE entry (Together/AtlasCloud, OpenAI-/Google-
  // vendored ids) carries moderated:true — local models are always False.
  if (elModelBadge) elModelBadge.hidden = !(model && model.moderated);

  // Width/height apply to local, Together AND AtlasCloud; Fireworks uses aspect_ratio.
  elLocalControls.hidden = !(isLocal || isTogether || isAtlas);
  elFwControls.hidden = !isFireworks;
  // Moderation toggle applies to all cloud providers.
  elModerationControls.hidden = !isCloud;
  elFwWarn.hidden = !isFireworks;
  elTogetherWarn.hidden = !isTogether;
  elAtlasWarn.hidden = !isAtlas;
  // Source-image upload: local img2img OR a cloud edit model.
  elImg2img.hidden = !showSource;
  // Strength is a local-only control; a cloud edit model shows the edit hint.
  if (elStrengthBlock) elStrengthBlock.hidden = !isLocal;
  if (elEditHint) elEditHint.hidden = isLocal;
  // Multi-image support (#108): a cloud edit model with max_images > 1 accepts
  // several source images. Reflect the cap in the title, the limit hint, the
  // file-input `multiple` attribute, and by trimming any over-cap selection.
  const maxImages = isEdit ? (model && model.max_images ? model.max_images : 1) : 1;
  const isMulti = maxImages > 1;
  if (elImg2imgTitle) {
    elImg2imgTitle.textContent = isLocal
      ? 'Image to image (optional)'
      : (isMulti ? 'Source images (required)' : 'Source image (required)');
  }
  if (elSourceLimit) {
    elSourceLimit.hidden = !isMulti;
    if (isMulti) elSourceLimit.textContent = `Add up to ${maxImages} source images to compose.`;
  }
  if (elSourceFile) {
    if (isMulti) elSourceFile.setAttribute('multiple', '');
    else elSourceFile.removeAttribute('multiple');
  }
  if (!showSource) {
    clearSource();
  } else if (sourceFiles.length > maxImages) {
    // A model switch narrowed the cap — drop the extras and re-render.
    sourceFiles = sourceFiles.slice(0, maxImages);
    renderThumbs();
  } else {
    renderThumbs();  // keep the add-button disabled state in sync with the cap
  }
  // The image system prompt is injected only on the LOCAL provider path
  // (build_image_request); cloud providers ignore it, so hide Advanced there.
  if (elAdvanced) elAdvanced.hidden = !isLocal;
}

/**
 * Pre-fill the Advanced system-prompt textareas from the persisted Settings
 * default (GET /v1/settings), so the user sees exactly what will be applied and
 * can tweak or clear it for this generation only. A load failure is non-fatal —
 * the boxes just stay empty (equivalent to "no override typed", which on submit
 * would disable the directive; acceptable degradation for an optional control).
 */
async function loadSystemPromptDefaults() {
  try {
    const resp = await fetch('/v1/settings');
    if (!resp.ok) return;
    const data = await resp.json();
    // Reflect the master switch: when the system prompt is disabled in Settings,
    // nothing is applied by default, so show empty boxes (submitting empty keeps
    // it disabled for this run — the user can still type to opt in per-request).
    const enabled = data.image_system_prompt_enabled !== false;
    if (elSystemPrompt && typeof data.image_system_prompt === 'string') {
      elSystemPrompt.value = enabled ? data.image_system_prompt : '';
    }
    if (elSystemNegative && typeof data.image_negative_prompt === 'string') {
      elSystemNegative.value = enabled ? data.image_negative_prompt : '';
    }
  } catch (err) {
    // Non-fatal: leave the boxes empty.
  }
}

async function loadModels() {
  try {
    const resp = await fetch('/v1/models');
    if (!resp.ok) { setError(`Could not load models (${resp.status}).`); return; }
    allModels = await resp.json();
  } catch (err) {
    setError(`Could not load models: ${err.message}`);
    return;
  }
  populateModels();
  applyProviderUI();
}

// --- img2img / multi-image source handling ---------------------------------

/**
 * The max source images the currently-selected model accepts. Local img2img and
 * single-image cloud edits are 1; a multi-image cloud edit model exposes its
 * max_images from GET /v1/models (#108). Falls back to 1 when unknown.
 */
function currentMaxImages() {
  const provider = selectedProvider();
  if (provider === 'local') return 1;
  const model = allModels.find(m => m.provider === provider && m.name === elModel.value);
  return (model && model.max_images) ? model.max_images : 1;
}

/**
 * Append the chosen files (a FileList or array), capped at the model's
 * max_images. For a single-image model the newest pick REPLACES the previous
 * one; for a multi-image model files are appended up to the cap (extras beyond
 * the cap are ignored). Re-renders the thumbnails.
 */
function addFiles(files) {
  const max = currentMaxImages();
  const incoming = Array.from(files || []);
  if (max <= 1) {
    sourceFiles = incoming.length ? [incoming[incoming.length - 1]] : sourceFiles;
  } else {
    for (const f of incoming) {
      if (sourceFiles.length >= max) break;
      sourceFiles.push(f);
    }
  }
  renderThumbs();
}

function removeFileAt(index) {
  sourceFiles.splice(index, 1);
  renderThumbs();
}

function clearSource() {
  sourceFiles = [];
  if (elSourceFile) elSourceFile.value = '';
  renderThumbs();
}

/** Rebuild the source-thumbnail strip (each thumb has its own remove button). */
function renderThumbs() {
  if (!elSourceThumbs) return;
  elSourceThumbs.innerHTML = '';
  sourceFiles.forEach((file, i) => {
    const wrap = document.createElement('div');
    wrap.className = 'gen-source-thumb';
    const img = document.createElement('img');
    img.src = URL.createObjectURL(file);
    img.alt = `Source ${i + 1}`;
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'gen-thumb-remove';
    rm.textContent = '×';
    rm.title = 'Remove this image';
    rm.setAttribute('aria-label', `Remove source image ${i + 1}`);
    rm.addEventListener('click', () => removeFileAt(i));
    wrap.appendChild(img);
    wrap.appendChild(rm);
    elSourceThumbs.appendChild(wrap);
  });
  // "Clear all" only appears once at least one image is selected.
  if (elSourceClear) elSourceClear.hidden = sourceFiles.length === 0;
  // Disable the add button once the cap is reached (multi-image models).
  const max = currentMaxImages();
  if (elUploadBtn) elUploadBtn.disabled = sourceFiles.length >= max && max > 1;
}

/**
 * ?image=<encoded path> deep-link: load a gallery image as the local img2img
 * source (mirrors improve.js loadDeepLinkImage). Forces the provider to local.
 */
async function loadDeepLinkImage() {
  const rel = new URLSearchParams(window.location.search).get('image');
  if (!rel) return;
  // Deep-linked source only makes sense on the local (img2img-capable) provider.
  document.getElementById('gen-provider-local').checked = true;
  populateModels();
  applyProviderUI();
  try {
    const resp = await fetch('/api/image?path=' + encodeURIComponent(rel));
    if (!resp.ok) { setError(`Could not open the selected image (${resp.status}).`); return; }
    const blob = await resp.blob();
    const name = rel.split('/').pop() || 'image';
    const file = new File([blob], name, { type: blob.type || 'image/png' });
    setError(null);
    clearSource();
    addFiles([file]);
    setStatus('Loaded source image for img2img.');
  } catch (err) {
    setError(`Could not open the selected image: ${err.message}`);
  }
}

// --- Aspect/resolution -> width/height (sticky via localStorage) -----------

/**
 * Recompute width/height from the current aspect + resolution selects and write
 * them into the Width/Height number inputs (which remain the submitted source of
 * truth). Also persists the two choices to localStorage so they stick per-device
 * across reloads.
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
 * value that is no longer a valid option is ignored (the select keeps its
 * default). Called once on init.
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

// --- Submit / poll / result -------------------------------------------------

/** Build the JSON spec object from the current controls for the active provider. */
function buildSpec() {
  const provider = selectedProvider();
  const spec = {
    prompt: elPrompt.value.trim(),
    provider,
    model: elModel.value,
  };
  const steps = parseInt(elSteps.value, 10);
  if (!Number.isNaN(steps)) spec.steps = steps;
  const guidance = parseFloat(elGuidance.value);
  if (!Number.isNaN(guidance)) spec.guidance = guidance;
  const seed = parseInt(elSeed.value, 10);
  if (!Number.isNaN(seed)) spec.seed = seed;

  if (provider === 'fireworks') {
    spec.aspect_ratio = elAspect.value;
    // Toggle is "enable moderation"; the request field is disable_moderation.
    spec.disable_moderation = !elModeration.checked;
  } else if (provider === 'together' || provider === 'atlascloud') {
    const w = parseInt(elWidth.value, 10);
    const h = parseInt(elHeight.value, 10);
    if (!Number.isNaN(w)) spec.width = w;
    if (!Number.isNaN(h)) spec.height = h;
    spec.disable_moderation = !elModeration.checked;
  } else {
    const w = parseInt(elWidth.value, 10);
    const h = parseInt(elHeight.value, 10);
    if (!Number.isNaN(w)) spec.width = w;
    if (!Number.isNaN(h)) spec.height = h;
    if (sourceFiles.length) spec.image_strength = parseFloat(elStrength.value);
    // Per-request image-system-prompt override (local provider only). Send the
    // raw textarea text, including "" (which disables the directive for this
    // run). These are ignored by cloud providers.
    if (elSystemPrompt) spec.system_prompt = elSystemPrompt.value;
    if (elSystemNegative) spec.system_negative_prompt = elSystemNegative.value;
  }
  return spec;
}

async function submit(event) {
  event.preventDefault();
  setError(null);
  setStatus('');

  const spec = buildSpec();
  if (!spec.prompt || spec.prompt.length < 3) {
    setError('Enter a prompt (at least 3 characters).');
    return;
  }

  // #113: buffer EVERY source image's bytes BEFORE the FormData exists, so an
  // unreadable source fails here with an actionable message naming the offending
  // file instead of being posted as an empty body (which the server can only
  // report as "spec Field required" — the wrong field entirely). A multi-image
  // edit is the worst case: one dead file among several silently voids the whole
  // request, so each is buffered and any failure names which one. Done before the
  // busy-state toggle below, so this early return has no UI state to unwind.
  // readFileForUpload() lives in the shared /upload-bytes.js module loaded by
  // generate.html.
  const bufferedSources = [];
  if (sourceFiles.length) {
    setStatus('Reading images…');
    try {
      for (const f of sourceFiles) {
        bufferedSources.push({ bytes: await readFileForUpload(f), name: f.name });
      }
    } catch (err) {
      setError(err.message);
      setStatus('');
      return;
    }
  }

  setSubmitBusy(true);
  elResult.hidden = true;
  setStatus('Submitting…');

  let jobId;
  try {
    let resp;
    // Any provider with source image(s) -> multipart (spec + one `file` part per
    // image): local img2img, a single-image cloud edit, OR a multi-image cloud
    // edit model (#108). Everything else goes as plain JSON.
    if (bufferedSources.length) {
      const fd = new FormData();
      fd.append('spec', JSON.stringify(spec));
      // The third argument is required: the server derives each upload's
      // extension from the part's filename — see _safe_upload_suffix in
      // xgen/api/deps.py. A Blob appended without it would arrive as "blob".
      for (const s of bufferedSources) fd.append('file', s.bytes, s.name);
      resp = await fetch('/v1/generate', { method: 'POST', body: fd });
    } else {
      resp = await fetch('/v1/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(spec),
      });
    }
    if (!resp.ok) {
      const detail = await resp.text();
      setError(`Submit failed (${resp.status}): ${detail}`);
      setSubmitBusy(false);
      setStatus('');
      return;
    }
    jobId = (await resp.json()).job_id;
  } catch (err) {
    setError(`Network error: ${err.message}`);
    setSubmitBusy(false);
    setStatus('');
    return;
  }

  setStatus(`Job ${jobId} queued…`);
  await pollJob(jobId);
  setSubmitBusy(false);
}

async function pollJob(jobId) {
  let lastActivity = Date.now();
  let lastStatus = null;
  let lastProgress = -1;
  for (;;) {
    let body;
    try {
      const resp = await fetch(`/v1/jobs/${jobId}`);
      if (!resp.ok) { setError(`Status check failed (${resp.status}).`); setStatus(''); return; }
      body = await resp.json();
    } catch (err) {
      setError(`Network error while polling: ${err.message}`);
      setStatus('');
      return;
    }

    if (body.status === 'succeeded') {
      setStatus('Succeeded — fetching result…');
      await fetchResult(jobId);
      return;
    }
    if (body.status === 'failed') {
      setError(body.error || 'Generation failed.');
      setStatus('');
      return;
    }

    const progress = typeof body.progress === 'number' ? body.progress : 0;
    if (body.status !== lastStatus || progress > lastProgress) {
      lastActivity = Date.now();
      lastStatus = body.status;
      lastProgress = progress;
    } else if (Date.now() - lastActivity > POLL_STALL_TIMEOUT_MS) {
      setError('The generation appears to have stalled (no progress for 10 minutes).');
      setStatus('');
      return;
    }

    // LOCAL (mflux) jobs report a real per-diffusion-step fraction (0→1) once
    // the first step lands — drive a determinate fill. Before the first step,
    // or for cloud jobs (which never report a fraction), progress stays 0 and
    // the button keeps its indeterminate sweep.
    if (body.status === 'running' && progress > 0) {
      setDeterminateProgress(progress, body.step, body.total_steps);
      const stepMsg = (body.step != null && body.total_steps != null)
        ? ` — step ${body.step}/${body.total_steps}`
        : ` — ${Math.round(progress * 100)}%`;
      setStatus(`Job ${jobId} generating${stepMsg}…`);
    } else {
      setStatus(`Job ${jobId} ${body.status}…`);
    }
    await new Promise(r => setTimeout(r, POLL_INTERVAL_MS));
  }
}

async function fetchResult(jobId) {
  try {
    const resp = await fetch(`/v1/jobs/${jobId}/result`);
    if (!resp.ok) {
      const detail = await resp.text();
      setError(`Result fetch failed (${resp.status}): ${detail}`);
      setStatus('');
      return;
    }
    const blob = await resp.blob();
    elResultImg.src = URL.createObjectURL(blob);
    elResult.hidden = false;
    setStatus('Done. Saved to the gallery output folder.');
  } catch (err) {
    setError(`Could not fetch result: ${err.message}`);
    setStatus('');
  }
}

// --- Init ------------------------------------------------------------------

function init() {
  elForm = document.getElementById('generate-form');
  elProviderRadios = document.querySelectorAll('input[name="gen-provider"]');
  elModel = document.getElementById('gen-model');
  elModelBadge = document.getElementById('gen-model-badge');
  elPrompt = document.getElementById('gen-prompt');
  elLocalControls = document.getElementById('gen-local-controls');
  elFwControls = document.getElementById('gen-fireworks-controls');
  elModerationControls = document.getElementById('gen-moderation-controls');
  elFwWarn = document.getElementById('gen-fireworks-warn');
  elTogetherWarn = document.getElementById('gen-together-warn');
  elAtlasWarn = document.getElementById('gen-atlascloud-warn');
  elWidth = document.getElementById('gen-width');
  elHeight = document.getElementById('gen-height');
  elAspectRatio = document.getElementById('gen-aspect-ratio');
  elResolution = document.getElementById('gen-resolution');
  elAspect = document.getElementById('gen-aspect');
  elModeration = document.getElementById('gen-moderation');
  elSteps = document.getElementById('gen-steps');
  elGuidance = document.getElementById('gen-guidance');
  elSeed = document.getElementById('gen-seed');
  elImg2img = document.getElementById('gen-img2img');
  elImg2imgTitle = document.getElementById('gen-img2img-title');
  elStrengthBlock = document.getElementById('gen-strength-block');
  elEditHint = document.getElementById('gen-edit-hint');
  elUploadBtn = document.getElementById('gen-upload-btn');
  elSourceFile = document.getElementById('gen-source-file');
  elSourceThumbs = document.getElementById('gen-source-thumbs');
  elSourceLimit = document.getElementById('gen-source-limit');
  elSourceClear = document.getElementById('gen-source-clear');
  elStrength = document.getElementById('gen-strength');
  elStrengthOut = document.getElementById('gen-strength-out');
  elAdvanced = document.getElementById('gen-advanced');
  elSystemPrompt = document.getElementById('gen-system-prompt');
  elSystemNegative = document.getElementById('gen-system-negative');
  elSubmit = document.getElementById('gen-submit');
  elSubmitLabel = document.getElementById('gen-submit-label');
  elProgressFill = document.querySelector('#gen-submit .gen-progress-fill');
  elStatus = document.getElementById('gen-status');
  elError = document.getElementById('gen-error');
  elResult = document.getElementById('gen-result');
  elResultImg = document.getElementById('gen-result-img');
  elResultGallery = document.getElementById('gen-result-gallery');

  elProviderRadios.forEach(r => r.addEventListener('change', () => {
    saveProviderPref();
    populateModels();
    applyProviderUI();
  }));
  elModel.addEventListener('change', () => {
    saveModelPref();
    applyProviderUI();
  });
  elAspectRatio.addEventListener('change', applyDimPrefs);
  elResolution.addEventListener('change', applyDimPrefs);
  elUploadBtn.addEventListener('click', () => elSourceFile.click());
  elSourceFile.addEventListener('change', () => {
    if (elSourceFile.files && elSourceFile.files.length) addFiles(elSourceFile.files);
    // Reset so re-picking the same file (after a remove) still fires `change`.
    elSourceFile.value = '';
  });
  elSourceClear.addEventListener('click', clearSource);
  elStrength.addEventListener('input', () => {
    elStrengthOut.textContent = Math.round(parseFloat(elStrength.value) * 100) + '%';
  });
  elForm.addEventListener('submit', submit);

  restoreDimPrefs();
  restoreProviderPref();
  loadModels().then(loadDeepLinkImage);
  loadSystemPromptDefaults();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
