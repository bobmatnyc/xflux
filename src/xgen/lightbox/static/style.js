/**
 * xgen Apply Style page
 *
 * Why: A no-build client for the "Apply Style" feature (POST /v1/style/apply).
 *      Lets a user browse style templates (GET /v1/style/templates), pick one,
 *      upload/drop/paste a source photo, optionally override
 *      instruction/guidance/steps/target_long_edge, submit, and see a
 *      before/after result in a synced zoom/pan viewer — reusing the Improve
 *      page's viewer/drop/save-as/poll scaffolding (see improve.js) rather
 *      than re-inventing it. Also ships a Template Builder <dialog> for
 *      create/edit/delete of USER-tier templates (POST/PUT/DELETE
 *      /v1/style/templates[/{name}]); builtin/project templates are
 *      read-only and a 403 from DELETE is surfaced as a friendly message.
 * What: Renders template cards from StyleTemplateInfo (name/description/tags/
 *       source_root/has_reference_thumbnail). When has_reference_thumbnail is
 *       true, the card's thumb renders an <img src="/v1/style/templates/
 *       {name}/thumbnail"> (GET .../thumbnail streams the resolved
 *       reference_thumbnail/example_image bytes); an onerror handler falls
 *       back to the two-letter placeholder glyph if the fetch ever fails.
 *       Submits multipart/form-data
 *       (`spec` JSON + `file`) to POST /v1/style/apply, polls
 *       GET /v1/jobs/{id} to a terminal state, then fetches
 *       GET /v1/jobs/{id}/result and shows it in the After pane.
 * Test: Open at http://host:8080/style — template cards render, selecting one
 *       enables Apply once a source photo is also loaded, submitting shows the
 *       progress overlay then the result, Save/Save As work, and "+ New
 *       template" opens the builder dialog which can create/edit/delete a
 *       user-tier template and refresh the gallery.
 */

'use strict';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const POLL_INTERVAL_MS = 1000;
const POLL_STALL_TIMEOUT_MS = 10 * 60 * 1000; // 10 minutes of inactivity

// Style-apply jobs never report step-level progress (see xgen.api.jobs's
// _style_seam docstring — mirrors plain "generate" jobs), so the overlay here
// is purely time-based (no real-step handoff like improve.js's develop
// overlay).
const STYLE_OVERLAY_EXPECTED_MS = 60000;
const STYLE_OVERLAY_MIN_PCT = 8;
const STYLE_OVERLAY_MAX_PCT = 92;
const STYLE_OVERLAY_SUCCESS_HIDE_DELAY_MS = 260;

const ZOOM_MIN = 0.1;
const ZOOM_MAX = 20;
const ZOOM_BUTTON_FACTOR = 1.25;
const ZOOM_WHEEL_FACTOR = 1.1;

// ---------------------------------------------------------------------------
// DOM refs (resolved after DOMContentLoaded)
// ---------------------------------------------------------------------------

let elTemplateGrid, elTemplateGalleryEmpty, elTemplateGalleryError, elNewTemplateBtn;
let elForm, elSourceFile, elSubmitBtn, elSelectedTemplateSummary;
let elInstructionOverride, elGuidanceOverride, elStepsOverride, elTargetLongEdgeOverride;
let elStatusMsg, elErrorMsg;
let elBeforeFrame, elAfterFrame, elBeforeImg, elAfterImg, elBeforePlaceholder, elAfterPlaceholder;
let elZoomOutBtn, elZoomInBtn, elZoomFitBtn, elZoom100Btn, elZoomLevel;
let elUploadBtn, elSaveResultBtn;
let elSaveAsBtn, elSaveAsMenu, elSaveAsFormatBtns;
let elSaveAsChangeFolder, elSaveAsFolderDivider;
let elStyleOverlay, elStyleOverlayBackdrop, elStyleOverlayRing, elStyleOverlayPercent;
let elStyleOverlayLabel, elStyleOverlayElapsed;

let elTemplateBuilderDialog, elTemplateBuilderForm, elTemplateBuilderTitle;
let elTplName, elTplDescription, elTplInstruction, elTplModel, elTplGuidance, elTplSteps;
let elTplTargetLongEdge, elTplTags, elTplReferenceThumbnail;
let elTemplateBuilderError, elTemplateBuilderDelete, elTemplateBuilderCancel;

// Result blob/URL/job-id bookkeeping for Save/Save As (mirrors improve.js).
let currentResultBlob = null;
let currentResultUrl = null;
let currentJobId = null;

// Template gallery state.
let templates = []; // StyleTemplateInfo[] from GET /v1/style/templates
let selectedTemplateName = null;
// 'create' | 'edit' — which mode the builder dialog is in.
let builderMode = 'create';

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

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str == null ? '' : String(str);
  return div.innerHTML;
}

/** True once a template is selected AND a source photo is loaded. */
function updateSubmitEnabled() {
  elSubmitBtn.disabled = !(selectedTemplateName && elSourceFile.files[0]);
}

// ---------------------------------------------------------------------------
// Template gallery
// ---------------------------------------------------------------------------

/**
 * Fetch GET /v1/style/templates and render the gallery grid.
 *
 * Why: The single entry point for populating (and refreshing after a
 *      create/edit/delete) the template gallery.
 */
async function loadTemplates() {
  elTemplateGalleryError.hidden = true;
  try {
    const resp = await fetch('/v1/style/templates');
    if (!resp.ok) {
      throw new Error(`GET /v1/style/templates failed (${resp.status})`);
    }
    templates = await resp.json();
  } catch (err) {
    elTemplateGalleryError.textContent = `Could not load style templates: ${err.message}`;
    elTemplateGalleryError.hidden = false;
    templates = [];
  }
  renderTemplateGrid();
}

/** Render `templates` as clickable cards into #template-grid. */
function renderTemplateGrid() {
  elTemplateGrid.innerHTML = '';
  elTemplateGalleryEmpty.hidden = templates.length !== 0;

  for (const tpl of templates) {
    const card = document.createElement('div');
    card.className = 'template-card';
    card.dataset.name = tpl.name;
    card.setAttribute('role', 'radio');
    card.setAttribute('tabindex', '0');
    card.setAttribute('aria-checked', String(tpl.name === selectedTemplateName));
    if (tpl.name === selectedTemplateName) card.classList.add('selected');

    const isUserTier = tpl.source_root === 'global';
    const tagsHtml = (tpl.tags || [])
      .map(t => `<span class="template-card-tag">${escapeHtml(t)}</span>`)
      .join('');

    const initials = escapeHtml(tpl.name.slice(0, 2).toUpperCase());
    const thumbInner = tpl.has_reference_thumbnail
      ? `<img src="/v1/style/templates/${encodeURIComponent(tpl.name)}/thumbnail" alt="">`
      : initials;

    card.innerHTML = `
      <div class="template-card-thumb" aria-hidden="true">${thumbInner}</div>
      <div class="template-card-body">
        <span class="template-card-badge">${escapeHtml(tpl.source_root)}</span>
        <span class="template-card-name">${escapeHtml(tpl.name)}</span>
        <span class="template-card-description">${escapeHtml(tpl.description || '')}</span>
        <div class="template-card-tags">${tagsHtml}</div>
      </div>
      <div class="template-card-actions">
        <button type="button" class="tpl-edit-btn" data-name="${escapeHtml(tpl.name)}">${isUserTier ? 'Edit' : 'View'}</button>
      </div>
    `;

    // Graceful degrade: if the thumbnail route 404s (file removed, disk
    // error) fall back to the two-letter placeholder glyph rather than a
    // broken-image icon.
    const thumbImg = card.querySelector('.template-card-thumb img');
    if (thumbImg) {
      thumbImg.addEventListener('error', () => {
        const thumbDiv = thumbImg.parentElement;
        thumbImg.remove();
        thumbDiv.textContent = tpl.name.slice(0, 2).toUpperCase();
      });
    }

    card.addEventListener('click', event => {
      if (event.target.closest('.tpl-edit-btn')) return;
      selectTemplate(tpl.name);
    });
    card.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        selectTemplate(tpl.name);
      }
    });

    elTemplateGrid.appendChild(card);
  }

  for (const btn of elTemplateGrid.querySelectorAll('.tpl-edit-btn')) {
    btn.addEventListener('click', event => {
      event.stopPropagation();
      openTemplateBuilderForEdit(btn.dataset.name);
    });
  }
}

/** Select `name` as the active template: updates state, card highlighting, and the summary line. */
function selectTemplate(name) {
  selectedTemplateName = name;
  for (const card of elTemplateGrid.querySelectorAll('.template-card')) {
    const isSelected = card.dataset.name === name;
    card.classList.toggle('selected', isSelected);
    card.setAttribute('aria-checked', String(isSelected));
  }
  const tpl = templates.find(t => t.name === name);
  if (tpl) {
    elSelectedTemplateSummary.textContent = `Selected: ${tpl.name}${tpl.description ? ' — ' + tpl.description : ''}`;
    elSelectedTemplateSummary.classList.add('has-selection');
  }
  updateSubmitEnabled();
  saveSessionSettingsDebounced();
}

// ---------------------------------------------------------------------------
// Template Builder dialog (create / edit / delete of USER-tier templates)
// ---------------------------------------------------------------------------

/** Populate #tpl-model from GET /v1/models, filtered to edit-kind models (dev-kontext etc). */
async function populateModelSelect() {
  const current = elTplModel.value;
  elTplModel.innerHTML = '';
  let names = ['dev-kontext'];
  try {
    const resp = await fetch('/v1/models');
    if (resp.ok) {
      const models = await resp.json();
      const editModels = models.filter(m => m.kind === 'edit').map(m => m.name);
      if (editModels.length > 0) names = editModels;
    }
  } catch {
    // Network error: keep the dev-kontext fallback rather than an empty select.
  }
  for (const name of names) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = name;
    elTplModel.appendChild(opt);
  }
  if (names.includes(current)) elTplModel.value = current;
}

/** Reset the builder form to blank "create new template" state and open it. */
async function openTemplateBuilderForCreate() {
  builderMode = 'create';
  elTemplateBuilderTitle.textContent = 'New style template';
  elTemplateBuilderForm.reset();
  elTplName.disabled = false;
  elTemplateBuilderDelete.hidden = true;
  setBuilderError(null);
  await populateModelSelect();
  elTemplateBuilderDialog.showModal();
}

/** Load `name`'s full detail via GET /v1/style/templates/{name} and open the builder for editing. */
async function openTemplateBuilderForEdit(name) {
  setBuilderError(null);
  try {
    const resp = await fetch(`/v1/style/templates/${encodeURIComponent(name)}`);
    if (!resp.ok) throw new Error(`Could not load template ${name} (${resp.status})`);
    const detail = await resp.json();

    builderMode = 'edit';
    elTemplateBuilderTitle.textContent =
      detail.source_root === 'global' ? `Edit ${detail.name}` : `View ${detail.name} (read-only)`;
    await populateModelSelect();

    elTplName.value = detail.name;
    // The name is the URL/route key for PUT/DELETE — never rename in place.
    elTplName.disabled = true;
    elTplDescription.value = detail.description || '';
    elTplInstruction.value = detail.instruction;
    elTplModel.value = detail.model;
    elTplGuidance.value = detail.guidance ?? '';
    elTplSteps.value = detail.steps ?? '';
    elTplTargetLongEdge.value = detail.target_long_edge ?? '';
    elTplTags.value = (detail.tags || []).join(', ');
    // detail.reference_thumbnail is a resolved ABSOLUTE path (server-side
    // only); detail.reference_thumbnail_relative is the raw, template-dir-
    // relative string as stored in template.yaml — the value the PUT body
    // actually expects — so re-saving an unchanged edit preserves it instead
    // of silently wiping the thumbnail reference.
    elTplReferenceThumbnail.value = detail.reference_thumbnail_relative || '';

    const isUserTier = detail.source_root === 'global';
    for (const el of elTemplateBuilderForm.elements) el.disabled = !isUserTier;
    elTplName.disabled = true; // never editable regardless of tier
    elTemplateBuilderDelete.hidden = !isUserTier;

    elTemplateBuilderDialog.showModal();
  } catch (err) {
    setError(`Could not open template editor: ${err.message}`);
  }
}

function setBuilderError(text) {
  if (text) {
    elTemplateBuilderError.textContent = text;
    elTemplateBuilderError.hidden = false;
  } else {
    elTemplateBuilderError.textContent = '';
    elTemplateBuilderError.hidden = true;
  }
}

function closeTemplateBuilder() {
  elTemplateBuilderDialog.close();
}

/** Build a StyleTemplateBody-shaped object from the builder form. */
function buildTemplateBody() {
  const body = {
    name: elTplName.value.trim(),
    description: elTplDescription.value.trim(),
    instruction: elTplInstruction.value,
    model: elTplModel.value,
  };
  if (elTplGuidance.value !== '') body.guidance = parseFloat(elTplGuidance.value);
  if (elTplSteps.value !== '') body.steps = parseInt(elTplSteps.value, 10);
  if (elTplTargetLongEdge.value !== '') body.target_long_edge = parseInt(elTplTargetLongEdge.value, 10);
  if (elTplReferenceThumbnail.value.trim() !== '') {
    body.reference_thumbnail = elTplReferenceThumbnail.value.trim();
  }
  const tags = elTplTags.value
    .split(',')
    .map(t => t.trim())
    .filter(Boolean);
  if (tags.length > 0) body.tags = tags;
  return body;
}

/** Submit handler for the builder form: POST (create) or PUT (edit) /v1/style/templates[/{name}]. */
async function submitTemplateBuilder(event) {
  event.preventDefault();
  setBuilderError(null);
  const body = buildTemplateBody();
  const isEdit = builderMode === 'edit';
  const url = isEdit
    ? `/v1/style/templates/${encodeURIComponent(body.name)}`
    : '/v1/style/templates';
  try {
    const resp = await fetch(url, {
      method: isEdit ? 'PUT' : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const detail = await resp.text();
      setBuilderError(`Save failed (${resp.status}): ${detail}`);
      return;
    }
    const saved = await resp.json();
    closeTemplateBuilder();
    await loadTemplates();
    selectTemplate(saved.name);
  } catch (err) {
    setBuilderError(`Network error: ${err.message}`);
  }
}

/** Delete handler: DELETE /v1/style/templates/{name}; surfaces a 403 (builtin/project) gracefully. */
async function deleteTemplateBuilder() {
  const name = elTplName.value;
  if (!name) return;
  if (!window.confirm(`Delete style template "${name}"? This cannot be undone.`)) return;
  try {
    const resp = await fetch(`/v1/style/templates/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    });
    if (resp.status === 403) {
      setBuilderError('This template is builtin/project-tier and cannot be deleted.');
      return;
    }
    if (!resp.ok && resp.status !== 204) {
      const detail = await resp.text();
      setBuilderError(`Delete failed (${resp.status}): ${detail}`);
      return;
    }
    closeTemplateBuilder();
    if (selectedTemplateName === name) {
      selectedTemplateName = null;
      elSelectedTemplateSummary.textContent = 'No style selected — choose one above.';
      elSelectedTemplateSummary.classList.remove('has-selection');
      updateSubmitEnabled();
    }
    await loadTemplates();
  } catch (err) {
    setBuilderError(`Network error: ${err.message}`);
  }
}

// ---------------------------------------------------------------------------
// Source file selection (file input, drag-and-drop, paste) — mirrors improve.js
// ---------------------------------------------------------------------------

function setSourceFile(file) {
  const dataTransfer = new DataTransfer();
  dataTransfer.items.add(file);
  elSourceFile.files = dataTransfer.files;
  elSourceFile.dispatchEvent(new Event('change'));
}

/**
 * Deep-link intake: if this page was opened as `?image=<gallery-relative-path>`
 * (the gallery's "Open in Apply Style" action — see openCurrentImageIn() in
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
 *       after the path's basename, and calls setSourceFile(). Meant to run
 *       AFTER restoreSession() so an explicit deep-link always wins over a
 *       stale saved session. Failures surface via setError().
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

function setupBeforeDropTarget() {
  window.addEventListener('dragover', event => event.preventDefault());
  window.addEventListener('drop', event => event.preventDefault());

  const activate = event => {
    event.preventDefault();
    elBeforeFrame.classList.add('drop-active');
  };
  elBeforeFrame.addEventListener('dragenter', activate);
  elBeforeFrame.addEventListener('dragover', activate);
  elBeforeFrame.addEventListener('dragleave', event => {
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
        'Could not read the dropped item. Drag it from Finder, copy/paste it, ' +
          'or click Upload to choose a file.'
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
// Zoom/pan viewer (synchronised before/after comparison) — mirrors improve.js
// ---------------------------------------------------------------------------

const viewerState = { zoom: 1, panX: 0, panY: 0 };

function renderViewerTransform() {
  const transform = `translate(${viewerState.panX}px, ${viewerState.panY}px) scale(${viewerState.zoom})`;
  elBeforeImg.style.transform = transform;
  elAfterImg.style.transform = transform;
  updateZoomLevelDisplay();
}

function resetViewerTransform() {
  viewerState.zoom = 1;
  viewerState.panX = 0;
  viewerState.panY = 0;
  renderViewerTransform();
}

function referenceImageForZoom() {
  if (!elAfterImg.hidden && elAfterImg.naturalWidth > 0) return elAfterImg;
  if (!elBeforeImg.hidden && elBeforeImg.naturalWidth > 0) return elBeforeImg;
  return null;
}

function containScaleFor(imgEl) {
  const frame = imgEl === elAfterImg ? elAfterFrame : elBeforeFrame;
  if (!imgEl.naturalWidth || !imgEl.naturalHeight) return 1;
  const scaleX = frame.clientWidth / imgEl.naturalWidth;
  const scaleY = frame.clientHeight / imgEl.naturalHeight;
  return Math.min(scaleX, scaleY);
}

function updateZoomLevelDisplay() {
  const ref = referenceImageForZoom();
  const containScale = ref ? containScaleFor(ref) : 1;
  const percent = Math.round(viewerState.zoom * containScale * 100);
  elZoomLevel.textContent = `${percent}%`;
}

function clampZoom(zoom) {
  return Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoom));
}

function zoomAt(factor, frameX, frameY, frame) {
  const centerX = frame.clientWidth / 2;
  const centerY = frame.clientHeight / 2;
  const newZoom = clampZoom(viewerState.zoom * factor);
  if (newZoom === viewerState.zoom) return;
  const contentX = (frameX - centerX - viewerState.panX) / viewerState.zoom;
  const contentY = (frameY - centerY - viewerState.panY) / viewerState.zoom;
  viewerState.panX = frameX - centerX - newZoom * contentX;
  viewerState.panY = frameY - centerY - newZoom * contentY;
  viewerState.zoom = newZoom;
  renderViewerTransform();
}

function zoomAboutCenter(factor) {
  viewerState.zoom = clampZoom(viewerState.zoom * factor);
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

function setupViewerDragPan(frame) {
  let dragging = false;
  let startX = 0;
  let startY = 0;
  let startPanX = 0;
  let startPanY = 0;

  frame.addEventListener('pointerdown', event => {
    dragging = true;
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
  elZoomFitBtn.addEventListener('click', setZoomFit);
  elZoom100Btn.addEventListener('click', setZoomActualPixels);
  elUploadBtn.addEventListener('click', () => elSourceFile.click());
  elSaveResultBtn.addEventListener('click', () => saveResult());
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
// Style-apply progress overlay (time-based estimate — no real-step data;
// see module docstring)
// ---------------------------------------------------------------------------

let styleOverlayState = null;
let styleOverlayRaf = null;

function formatElapsedClock(ms) {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

function setStyleOverlayPercent(percent) {
  const clamped = Math.max(0, Math.min(100, percent));
  const sweepDeg = clamped * 3.6;
  const midDeg = sweepDeg / 2;
  elStyleOverlayRing.style.background =
    `conic-gradient(from -90deg, #2f6bff 0deg, #8b3cf0 ${midDeg}deg, ` +
    `#e24bf2 ${sweepDeg}deg, rgba(255,255,255,0.14) ${sweepDeg}deg 360deg)`;
  elStyleOverlayPercent.textContent = `${Math.round(clamped)}%`;
}

function stopStyleOverlayAnimation() {
  if (styleOverlayRaf !== null) {
    cancelAnimationFrame(styleOverlayRaf);
    styleOverlayRaf = null;
  }
}

/** Start the style-apply overlay: a single time-based percent estimate + live elapsed clock. */
function startStyleOverlay() {
  stopStyleOverlayAnimation();
  styleOverlayState = { phase: 'queued', queuedStart: performance.now(), runningStart: null, displayPercent: 0 };

  if (!elBeforeImg.hidden && elBeforeImg.src) {
    elStyleOverlayBackdrop.src = elBeforeImg.src;
    elStyleOverlayBackdrop.hidden = false;
  } else {
    elStyleOverlayBackdrop.hidden = true;
  }

  elStyleOverlayLabel.textContent = 'Queued…';
  elStyleOverlayElapsed.textContent = '0:00';
  setStyleOverlayPercent(0);
  elStyleOverlay.hidden = false;

  const tick = () => {
    if (!styleOverlayState) return;
    const now = performance.now();
    const start =
      styleOverlayState.phase === 'running' && styleOverlayState.runningStart !== null
        ? styleOverlayState.runningStart
        : styleOverlayState.queuedStart;
    const elapsed = now - start;
    const tau = STYLE_OVERLAY_EXPECTED_MS / 3;
    const percent = STYLE_OVERLAY_MIN_PCT + (STYLE_OVERLAY_MAX_PCT - STYLE_OVERLAY_MIN_PCT) * (1 - Math.exp(-elapsed / tau));
    styleOverlayState.displayPercent = Math.max(styleOverlayState.displayPercent, percent);
    setStyleOverlayPercent(styleOverlayState.displayPercent);
    elStyleOverlayElapsed.textContent = formatElapsedClock(now - styleOverlayState.queuedStart);
    styleOverlayRaf = requestAnimationFrame(tick);
  };
  styleOverlayRaf = requestAnimationFrame(tick);
}

function setStyleOverlayPhase(status) {
  if (!styleOverlayState) return;
  if (status === 'running') {
    if (styleOverlayState.phase !== 'running') {
      styleOverlayState.phase = 'running';
      styleOverlayState.runningStart = performance.now();
    }
    elStyleOverlayLabel.textContent = 'Applying style…';
  } else if (status === 'queued') {
    elStyleOverlayLabel.textContent = 'Queued…';
  }
}

function finishStyleOverlaySuccess() {
  stopStyleOverlayAnimation();
  if (!styleOverlayState) return;
  elStyleOverlayLabel.textContent = 'Done';
  setStyleOverlayPercent(100);
  setTimeout(() => {
    elStyleOverlay.hidden = true;
    styleOverlayState = null;
  }, STYLE_OVERLAY_SUCCESS_HIDE_DELAY_MS);
}

function hideStyleOverlay() {
  stopStyleOverlayAnimation();
  elStyleOverlay.hidden = true;
  styleOverlayState = null;
}

// ---------------------------------------------------------------------------
// Submission + polling
// ---------------------------------------------------------------------------

/** Build a StyleApplyRequest-shaped object (minus source_path/file) from the form. */
function buildApplyRequest() {
  const req = { template_name: selectedTemplateName };
  const instruction = elInstructionOverride.value.trim();
  if (instruction) req.instruction_override = instruction;
  if (elGuidanceOverride.value !== '') req.guidance = parseFloat(elGuidanceOverride.value);
  if (elStepsOverride.value !== '') req.steps = parseInt(elStepsOverride.value, 10);
  if (elTargetLongEdgeOverride.value !== '') {
    req.target_long_edge = parseInt(elTargetLongEdgeOverride.value, 10);
  }
  return req;
}

async function submitStyleApply(event) {
  event.preventDefault();
  setError(null);

  const file = elSourceFile.files[0];
  if (!file) {
    setError('Choose a source photo first.');
    return;
  }
  if (!selectedTemplateName) {
    setError('Choose a style template first.');
    return;
  }

  // #113: buffer the bytes BEFORE the FormData exists, so an unreadable source
  // fails here with an actionable message in the page's own error banner
  // instead of being posted as an empty body (which the server can only
  // report as "spec Field required" — the wrong field entirely). Done before
  // any of the "Applying style…" pane setup below, so this early return has no
  // UI state to unwind. readFileForUpload() lives in the shared
  // /upload-bytes.js module loaded by style.html.
  let fileBytes;
  setStatus('Reading file…');
  try {
    fileBytes = await readFileForUpload(file);
  } catch (err) {
    setError(err.message);
    setStatus('');
    return;
  }

  const spec = buildApplyRequest();
  const formData = new FormData();
  formData.append('spec', JSON.stringify(spec));
  // The third argument is required: the server derives the upload's extension
  // (and therefore whether to run the RAW decoder) from the part's filename —
  // see _safe_upload_suffix in xgen/api/deps.py. A Blob appended without it
  // would arrive as "blob" and lose the .CR2/.NEF/.jpeg suffix.
  formData.append('file', fileBytes, file.name);

  elSubmitBtn.disabled = true;
  elAfterImg.hidden = true;
  elAfterFrame.classList.remove('has-result');
  elAfterPlaceholder.hidden = false;
  elAfterPlaceholder.textContent = 'Applying style…';
  setStatus('Submitting…');
  startStyleOverlay();

  elSaveResultBtn.disabled = true;
  elSaveAsBtn.disabled = true;
  closeSaveAsMenu();
  currentResultBlob = null;
  currentResultUrl = null;
  currentJobId = null;

  let jobId;
  try {
    const resp = await fetch('/v1/style/apply', { method: 'POST', body: formData });
    if (!resp.ok) {
      const detail = await resp.text();
      setError(`Submit failed (${resp.status}): ${detail}`);
      updateSubmitEnabled();
      setStatus('');
      hideStyleOverlay();
      return;
    }
    const body = await resp.json();
    jobId = body.job_id;
  } catch (err) {
    setError(`Network error: ${err.message}`);
    updateSubmitEnabled();
    setStatus('');
    hideStyleOverlay();
    return;
  }

  // Persist the job id (+ submit time) the moment it's known, so a reload
  // mid-poll can re-attach to it — see saveSessionJobStart()/reattachJob().
  saveSessionJobStart(jobId);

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
        hideStyleOverlay();
        setError(`Status check failed (${resp.status}).`);
        setStatus('');
        return;
      }
      statusBody = await resp.json();
    } catch (err) {
      hideStyleOverlay();
      setError(`Network error while polling: ${err.message}`);
      setStatus('');
      return;
    }

    if (statusBody.status === 'succeeded') {
      finishStyleOverlaySuccess();
      setStatus('Succeeded — fetching result…');
      await fetchResult(jobId);
      return;
    }
    if (statusBody.status === 'failed') {
      hideStyleOverlay();
      setError(statusBody.error || 'Style-apply job failed.');
      setStatus('');
      elAfterPlaceholder.textContent = 'Choose a style and press Apply Style';
      return;
    }

    if (statusBody.status !== lastStatus) {
      lastActivity = Date.now();
      lastStatus = statusBody.status;
    } else if (Date.now() - lastActivity > POLL_STALL_TIMEOUT_MS) {
      hideStyleOverlay();
      setError('The style-apply job appears to have stalled (no progress for 10 minutes).');
      setStatus('');
      elAfterPlaceholder.textContent = 'Choose a style and press Apply Style';
      return;
    }

    setStyleOverlayPhase(statusBody.status);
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
      elAfterPlaceholder.textContent = 'Choose a style and press Apply Style';
      return;
    }
    const blob = await resp.blob();
    elAfterImg.src = URL.createObjectURL(blob);
    elAfterImg.hidden = false;
    elAfterPlaceholder.hidden = true;
    elAfterImg.addEventListener('load', updateZoomLevelDisplay, { once: true });
    setStatus('Done.');

    currentResultBlob = blob;
    currentResultUrl = elAfterImg.src;
    currentJobId = jobId;
    elSaveResultBtn.disabled = false;
    elSaveAsBtn.disabled = false;
    elAfterFrame.classList.add('has-result');
    saveSessionResult(jobId, blob);
  } catch (err) {
    setError(`Network error fetching result: ${err.message}`);
    setStatus('');
    elAfterPlaceholder.textContent = 'Choose a style and press Apply Style';
  }
}

/** Format `date` as "YYYYMMDD-HHMMSS" for a download filename. */
function formatTimestampForFilename(date) {
  const pad = n => String(n).padStart(2, '0');
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  );
}

function resultFilenameStem() {
  return `xflux-style-${formatTimestampForFilename(new Date())}`;
}

// ---------------------------------------------------------------------------
// Save As (format popover) — mirrors improve.js
// ---------------------------------------------------------------------------

const SAVE_AS_EXTENSIONS = { png: 'png', jpeg: 'jpg', tiff: 'tiff' };
const HAS_DIRECTORY_PICKER = 'showDirectoryPicker' in window && 'showSaveFilePicker' in window;
const SAVE_FORMAT_STORAGE_KEY = 'xflux-style-save-format';

function getSavedFormat() {
  try {
    const stored = localStorage.getItem(SAVE_FORMAT_STORAGE_KEY);
    return stored && SAVE_AS_EXTENSIONS[stored] ? stored : 'png';
  } catch {
    return 'png';
  }
}

function setSavedFormat(fmt) {
  try {
    localStorage.setItem(SAVE_FORMAT_STORAGE_KEY, fmt);
  } catch {
    // Storage disabled/full: save still proceeds, just not remembered.
  }
}

const SAVE_DIR_DB_NAME = 'xflux-style';
// Bumped 1 -> 2 to add SESSION_STORE alongside the pre-existing SAVE_DIR_STORE
// (see the "Per-tool session persistence" section below) — a single shared
// onupgradeneeded creates whichever of the two stores is missing.
const SAVE_DIR_DB_VERSION = 2;
const SAVE_DIR_STORE = 'handles';
const SAVE_DIR_KEY = 'save-directory';
const SESSION_STORE = 'session';
const SESSION_KEY = 'current';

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

async function idbGetSaveDirHandle() {
  const db = await openSaveDirDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(SAVE_DIR_STORE, 'readonly');
    const req = tx.objectStore(SAVE_DIR_STORE).get(SAVE_DIR_KEY);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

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
// back to /style without losing the loaded source, current result, selected
// template + overrides, or an in-flight style-apply job. Mirrors improve.js's
// own session-persistence section; see that file's module docstring for the
// full design rationale.
// ---------------------------------------------------------------------------

let isRestoringSession = false;
let sessionRecord = null;

function emptySessionRecord() {
  return {
    sourceBlob: null,
    fileName: null,
    fileType: null,
    resultBlob: null,
    currentJobId: null,
    submitTimestamp: null,
    selectedTemplateName: null,
    overrides: null,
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

/** Snapshot the selected template + override fields into a plain object. */
function captureSettingsState() {
  return {
    selectedTemplateName,
    overrides: {
      instruction: elInstructionOverride.value,
      guidance: elGuidanceOverride.value,
      steps: elStepsOverride.value,
      targetLongEdge: elTargetLongEdgeOverride.value,
    },
  };
}

/**
 * Apply the override-fields half of a captureSettingsState()-shaped object.
 * The template-selection half (selectedTemplateName) is applied separately
 * by restoreSession() once loadTemplates() has populated the gallery — the
 * template cards this needs to select don't exist yet at DOMContentLoaded.
 */
function applyOverridesState(s) {
  if (!s || !s.overrides) return;
  elInstructionOverride.value = s.overrides.instruction || '';
  elGuidanceOverride.value = s.overrides.guidance || '';
  elStepsOverride.value = s.overrides.steps || '';
  elTargetLongEdgeOverride.value = s.overrides.targetLongEdge || '';
}

/** Persist the current template selection/overrides snapshot. Cheap — never touches a blob. */
function saveSessionSettings() {
  if (isRestoringSession || !sessionRecord) return;
  const s = captureSettingsState();
  sessionRecord.selectedTemplateName = s.selectedTemplateName;
  sessionRecord.overrides = s.overrides;
  idbSetSession(sessionRecord).catch(() => {});
}

let settingsSaveDebounceTimer = null;
function saveSessionSettingsDebounced() {
  clearTimeout(settingsSaveDebounceTimer);
  settingsSaveDebounceTimer = setTimeout(saveSessionSettings, 400);
}

/**
 * Persist a freshly-chosen source file as a brand-new session, discarding any
 * previously-saved result/job/template selection.
 */
async function saveSessionSource(file) {
  if (isRestoringSession) return;
  sessionRecord = emptySessionRecord();
  sessionRecord.sourceBlob = file;
  sessionRecord.fileName = file.name;
  sessionRecord.fileType = file.type;
  const s = captureSettingsState();
  sessionRecord.selectedTemplateName = s.selectedTemplateName;
  sessionRecord.overrides = s.overrides;
  try {
    await idbSetSession(sessionRecord);
  } catch {
    // Best-effort persistence — must never block the apply workflow itself.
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
 * Re-attach to a style-apply job that was in flight (or had already
 * finished) when the page was last left, using the LIVE status from
 * GET /v1/jobs/{id}. See improve.js's reattachJob() for the full rationale —
 * this mirrors it, using the style overlay instead of the develop overlay
 * (style-apply jobs report no real-step progress, so there is no buildSpec()
 * equivalent needed to seed it).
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
    setError(statusBody.error || 'Style-apply job failed while away.');
    return;
  }

  elAfterPlaceholder.hidden = false;
  elAfterPlaceholder.textContent = 'Applying style…';
  setStatus(`Job ${jobId} ${statusBody.status}… (resumed)`);
  startStyleOverlay();
  if (submitTimestamp && styleOverlayState) {
    styleOverlayState.queuedStart = performance.now() - (Date.now() - submitTimestamp);
  }
  elSubmitBtn.disabled = true;
  await pollJob(jobId);
  updateSubmitEnabled();
}

/**
 * Rehydrate the page from a saved per-tool session, if one exists — called
 * once from DOMContentLoaded, AFTER loadTemplates() has populated the
 * gallery (the template-selection restore below needs the cards to exist).
 * See improve.js's restoreSession() for the full rationale; this mirrors it.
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

    applyOverridesState(session);
    if (session.selectedTemplateName && templates.some(t => t.name === session.selectedTemplateName)) {
      selectTemplate(session.selectedTemplateName);
    }
    updateSubmitEnabled();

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
      elSaveAsBtn.disabled = false;
      setStatus('Restored previous result.');
    }
  } finally {
    isRestoringSession = false;
  }

  if (session.currentJobId) {
    await reattachJob(session.currentJobId, session.submitTimestamp);
  }
}

let savedDirHandle = null;

async function loadSaveDirHandle() {
  try {
    savedDirHandle = await idbGetSaveDirHandle();
  } catch {
    savedDirHandle = null;
  }
  updateSaveFolderLabel();
}

function updateSaveFolderLabel() {
  if (!elSaveAsChangeFolder) return;
  elSaveAsChangeFolder.textContent = savedDirHandle
    ? `Change folder (${savedDirHandle.name})`
    : 'Save to folder…';
}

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

async function ensureDirHandlePermission(handle) {
  try {
    const opts = { mode: 'readwrite' };
    if ((await handle.queryPermission(opts)) === 'granted') return true;
    return (await handle.requestPermission(opts)) === 'granted';
  } catch {
    return false;
  }
}

async function writeBlobToDirectory(dirHandle, filename, blob) {
  const fileHandle = await dirHandle.getFileHandle(filename, { create: true });
  const writable = await fileHandle.createWritable();
  await writable.write(blob);
  await writable.close();
}

function triggerDownload(url, filename) {
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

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
    if (HAS_DIRECTORY_PICKER && savedDirHandle) {
      const permitted = await ensureDirHandlePermission(savedDirHandle);
      if (permitted) {
        try {
          await writeBlobToDirectory(savedDirHandle, filename, blob);
          setStatus(`Saved ${filename} to ${savedDirHandle.name}.`);
          return;
        } catch (err) {
          setError(`Couldn't write to ${savedDirHandle.name}: ${err.message}`);
        }
      }
    }
    triggerDownload(url, filename);
  } finally {
    if (revoke) {
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  }
}

function isSaveAsMenuOpen() {
  return !elSaveAsMenu.hidden;
}

function handleSaveAsOutsideClick(event) {
  if (elSaveAsMenu.contains(event.target) || event.target === elSaveAsBtn) return;
  closeSaveAsMenu();
}

function handleSaveAsEscape(event) {
  if (event.key !== 'Escape') return;
  closeSaveAsMenu();
  elSaveAsBtn.focus();
}

function openSaveAsMenu() {
  elSaveAsMenu.hidden = false;
  elSaveAsBtn.setAttribute('aria-expanded', 'true');
  document.addEventListener('pointerdown', handleSaveAsOutsideClick, true);
  document.addEventListener('keydown', handleSaveAsEscape, true);
}

function closeSaveAsMenu() {
  elSaveAsMenu.hidden = true;
  elSaveAsBtn.setAttribute('aria-expanded', 'false');
  document.removeEventListener('pointerdown', handleSaveAsOutsideClick, true);
  document.removeEventListener('keydown', handleSaveAsEscape, true);
}

function toggleSaveAsMenu() {
  if (isSaveAsMenuOpen()) {
    closeSaveAsMenu();
  } else {
    openSaveAsMenu();
  }
}

async function saveAsFormat(fmt) {
  closeSaveAsMenu();
  await saveResult(fmt);
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', async () => {
  elTemplateGrid = document.getElementById('template-grid');
  elTemplateGalleryEmpty = document.getElementById('template-gallery-empty');
  elTemplateGalleryError = document.getElementById('template-gallery-error');
  elNewTemplateBtn = document.getElementById('new-template-btn');

  elForm = document.getElementById('style-form');
  elSourceFile = document.getElementById('source-file');
  elSubmitBtn = document.getElementById('submit-btn');
  elSelectedTemplateSummary = document.getElementById('selected-template-summary');
  elInstructionOverride = document.getElementById('instruction-override');
  elGuidanceOverride = document.getElementById('guidance-override');
  elStepsOverride = document.getElementById('steps-override');
  elTargetLongEdgeOverride = document.getElementById('target-long-edge-override');

  elStatusMsg = document.getElementById('status-msg');
  elErrorMsg = document.getElementById('error-msg');

  elBeforeFrame = document.getElementById('before-frame');
  elAfterFrame = document.getElementById('after-frame');
  elBeforeImg = document.getElementById('before-img');
  elAfterImg = document.getElementById('after-img');
  elBeforePlaceholder = document.getElementById('before-placeholder');
  elAfterPlaceholder = document.getElementById('after-placeholder');

  elZoomOutBtn = document.getElementById('zoom-out-btn');
  elZoomInBtn = document.getElementById('zoom-in-btn');
  elZoomFitBtn = document.getElementById('zoom-fit-btn');
  elZoom100Btn = document.getElementById('zoom-100-btn');
  elZoomLevel = document.getElementById('zoom-level');
  elUploadBtn = document.getElementById('upload-btn');
  elSaveResultBtn = document.getElementById('save-result-btn');
  elSaveAsBtn = document.getElementById('save-as-btn');
  elSaveAsMenu = document.getElementById('save-as-menu');
  elSaveAsFormatBtns = document.querySelectorAll('#save-as-menu .save-as-format');
  elSaveAsChangeFolder = document.getElementById('save-as-change-folder');
  elSaveAsFolderDivider = document.getElementById('save-as-folder-divider');

  elStyleOverlay = document.getElementById('style-overlay');
  elStyleOverlayBackdrop = document.getElementById('style-overlay-backdrop');
  elStyleOverlayRing = document.getElementById('style-overlay-ring');
  elStyleOverlayPercent = document.getElementById('style-overlay-percent');
  elStyleOverlayLabel = document.getElementById('style-overlay-label');
  elStyleOverlayElapsed = document.getElementById('style-overlay-elapsed');

  elTemplateBuilderDialog = document.getElementById('template-builder-dialog');
  elTemplateBuilderForm = document.getElementById('template-builder-form');
  elTemplateBuilderTitle = document.getElementById('template-builder-title');
  elTplName = document.getElementById('tpl-name');
  elTplDescription = document.getElementById('tpl-description');
  elTplInstruction = document.getElementById('tpl-instruction');
  elTplModel = document.getElementById('tpl-model');
  elTplGuidance = document.getElementById('tpl-guidance');
  elTplSteps = document.getElementById('tpl-steps');
  elTplTargetLongEdge = document.getElementById('tpl-target-long-edge');
  elTplTags = document.getElementById('tpl-tags');
  elTplReferenceThumbnail = document.getElementById('tpl-reference-thumbnail');
  elTemplateBuilderError = document.getElementById('template-builder-error');
  elTemplateBuilderDelete = document.getElementById('template-builder-delete');
  elTemplateBuilderCancel = document.getElementById('template-builder-cancel');

  setupBeforeDropTarget();

  elSourceFile.addEventListener('change', () => {
    const file = elSourceFile.files[0];
    if (file) {
      elBeforeImg.src = URL.createObjectURL(file);
      elBeforeImg.hidden = false;
      elBeforePlaceholder.hidden = true;
      elBeforeFrame.classList.add('has-image');
      elBeforeImg.addEventListener('load', updateZoomLevelDisplay, { once: true });
      // A real, user-chosen source always supersedes whatever session was
      // saved before (restoreSession()'s silent DataTransfer assignment
      // never dispatches this 'change' event).
      saveSessionSource(file);
    } else {
      elBeforeImg.hidden = true;
      elBeforePlaceholder.hidden = false;
      elBeforeFrame.classList.remove('has-image');
    }
    elAfterImg.hidden = true;
    elAfterImg.removeAttribute('src');
    elAfterFrame.classList.remove('has-result');
    elAfterPlaceholder.hidden = false;
    elAfterPlaceholder.textContent = 'Choose a style and press Apply Style';
    resetViewerTransform();

    elSaveResultBtn.disabled = true;
    elSaveAsBtn.disabled = true;
    closeSaveAsMenu();
    currentResultBlob = null;
    currentResultUrl = null;
    currentJobId = null;

    updateSubmitEnabled();
  });

  elNewTemplateBtn.addEventListener('click', openTemplateBuilderForCreate);
  elTemplateBuilderForm.addEventListener('submit', submitTemplateBuilder);
  elTemplateBuilderCancel.addEventListener('click', closeTemplateBuilder);
  elTemplateBuilderDelete.addEventListener('click', deleteTemplateBuilder);

  setupViewer();
  renderViewerTransform();

  elForm.addEventListener('submit', submitStyleApply);

  // Cheap settings persistence: any 'change'/'input' anywhere on the page
  // schedules a debounced save (see saveSessionSettingsDebounced()).
  document.addEventListener('change', saveSessionSettingsDebounced);
  document.addEventListener('input', saveSessionSettingsDebounced);

  // Templates must be loaded (so the gallery has cards to select) before
  // restoreSession() can reapply a saved template selection.
  await loadTemplates();
  await restoreSession();

  // Deep-link intake (?image=<gallery path>) runs LAST so an explicit "Open in
  // Apply Style" from the gallery always supersedes whatever restoreSession()
  // rehydrated. No-op when the URL carries no ?image.
  await loadDeepLinkImage();
});
