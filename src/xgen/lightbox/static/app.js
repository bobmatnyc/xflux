/**
 * xgen Lightbox SPA
 *
 * Why: A no-build single-page app to browse and review generated images without
 *      leaving the browser. Hash-based routing (#/path) keeps navigation bookmarkable.
 *      The lightbox overlay's "Save" and "Save to Photos" actions reuse the same
 *      native-save.js bridge as the Improve page (see improve.js's matching Why
 *      note): inside the xflux desktop app, pywebview's embedded WKWebView does
 *      not honour `<a download>` — clicking one navigates the whole window to
 *      the raw image instead of writing to Downloads — so Save routes through
 *      window.pywebview.api.save_image (saveImageNative()) there instead. "Save
 *      to Photos" has no browser equivalent and stays hidden outside the
 *      desktop app.
 * What: Fetches /api/list for directory listings; renders dir chips and an image grid
 *       with lazy-loaded thumbnails. Click → lightbox overlay: an image-dominant
 *       detail view (header title/close, a large centered image with prev/next,
 *       and a footer strip of sidecar metadata + Save/Copy/Save to Photos/Move
 *       to Trash actions — see .lb-panel in style.css), plus keyboard nav
 *       (saveCurrentLightboxImage(), copyCurrentLightboxImage(),
 *       saveCurrentLightboxImageToPhotos(), deleteCurrentImage()). Copy puts the
 *       FULL-RESOLUTION file on the clipboard via the shared copy-image.js
 *       helper — the async Clipboard API works in the desktop app's WKWebView,
 *       so unlike Save it needs no native bridge.
 * Test: Open in browser at http://host:8080; navigate dirs, click thumbnails,
 *       verify Esc closes lightbox, arrow keys move between images, Save
 *       downloads the shown image, and "Save to Photos" stays hidden (no
 *       window.pywebview in a real browser).
 */

'use strict';

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/** @type {Array<{name:string, path:string, image_url:string, thumb_url:string, sidecar:object|null, mtime?:number}>} */
let currentImages = [];
let lbIndex = 0;
/** Current browse path (mirrors hashToPath()); kept in sync by loadPath(). */
let currentPath = '';
/** Which top-level view is showing: 'recents' (landing) or 'browse' (folders). */
let currentView = 'browse';

/** How long the lightbox Copy button shows its "Copied ✓" confirmation, in ms. */
const LB_COPY_FLASH_MS = 2000;

// ---------------------------------------------------------------------------
// DOM refs (resolved after DOMContentLoaded)
// ---------------------------------------------------------------------------
let elBreadcrumbs, elReadme, elDirs, elImages, elEmptyMsg, elClearFolderBtn;
let elRecents, elRecentsList, elRecentsEmpty, elLogoHome;
let elLightbox, elLbBackdrop, elLbClose, elLbPrev, elLbNext, elLbImg, elLbTitle, elLbMeta, elLbDeleteBtn;
let elLbSaveBtn, elLbSavePhotosBtn, elLbCopyBtn;
let elLbOpenImproveBtn, elLbOpenStyleBtn, elLbOpenGenerateBtn;

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------

/** Derive the current browse path from the URL hash (#/a/b → "a/b", # → ""). */
function hashToPath() {
  const h = window.location.hash;
  if (!h || h === '#' || h === '#/') return '';
  return h.replace(/^#\/?/, '');
}

/** Set the URL hash for a given browse path (push to history). */
function navigateTo(path) {
  window.location.hash = path ? '#/' + path : '#/';
}

/**
 * Return to the Recents landing view without leaving a '#/path' browse route.
 *
 * Why: Recents is the bare-URL landing (no hash). A user browsing folders needs
 *      a way back; clearing the hash via history.pushState avoids firing a
 *      hashchange (which would re-enter loadPath) so we drive loadRecents once.
 */
function goRecents() {
  if (window.location.hash) {
    history.pushState('', document.title, window.location.pathname + window.location.search);
  }
  loadRecents();
}

/** Format an epoch-seconds mtime as a short, locale-aware date/time string. */
function formatMtime(mtime) {
  if (typeof mtime !== 'number' || !isFinite(mtime)) return '';
  const d = new Date(mtime * 1000);
  return d.toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

/**
 * Load and render the Recents landing view: a compact list of the most recently
 * generated images across all date folders, newest-first.
 *
 * Why: The default gallery view is "what did I just make", not a folder grid.
 * What: Switches the top-level view to 'recents' (hiding the folder-browser
 *       sections), fetches /api/recent?limit=20, and renders a compact
 *       thumbnail grid. "Clear folder" is meaningless across folders, so it
 *       stays hidden here.
 */
async function loadRecents() {
  currentView = 'recents';
  elRecents.hidden = false;
  elDirs.hidden = true;
  elImages.hidden = true;
  elReadme.hidden = true;
  elEmptyMsg.hidden = true;
  elClearFolderBtn.hidden = true;

  let data;
  try {
    const resp = await fetch('/api/recent?limit=20');
    if (!resp.ok) {
      elRecentsList.innerHTML = `<p class="empty-msg">Error loading recents (${resp.status}).</p>`;
      return;
    }
    data = await resp.json();
  } catch (err) {
    elRecentsList.innerHTML = `<p class="empty-msg">Network error: ${err.message}</p>`;
    return;
  }
  renderRecents(data.images || []);
}

/** Fetch directory data from the API and render it. */
async function loadPath(path) {
  // Leaving the Recents landing → show the folder-browser sections again.
  currentView = 'browse';
  elRecents.hidden = true;
  elDirs.hidden = false;
  elImages.hidden = false;

  let data;
  try {
    const url = '/api/list' + (path ? '?path=' + encodeURIComponent(path) : '');
    const resp = await fetch(url);
    if (!resp.ok) {
      elImages.innerHTML = `<p class="empty-msg">Error loading directory (${resp.status}).</p>`;
      return;
    }
    data = await resp.json();
  } catch (err) {
    elImages.innerHTML = `<p class="empty-msg">Network error: ${err.message}</p>`;
    return;
  }

  currentPath = data.path || '';
  renderBreadcrumbs(data.breadcrumbs || []);
  renderReadme(data.readme_html || null);
  renderDirs(data.dirs || []);
  renderImages(data.images || []);
  elClearFolderBtn.hidden = (data.images || []).length === 0;
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function renderBreadcrumbs(crumbs) {
  elBreadcrumbs.innerHTML = '';
  crumbs.forEach((crumb, i) => {
    const isLast = i === crumbs.length - 1;
    const span = document.createElement('span');
    span.className = 'crumb' + (isLast ? ' current' : '');
    span.textContent = crumb.name;
    if (!isLast) {
      span.addEventListener('click', () => navigateTo(crumb.path));
    }
    elBreadcrumbs.appendChild(span);
    if (!isLast) {
      const sep = document.createElement('span');
      sep.className = 'crumb-sep';
      sep.textContent = '/';
      elBreadcrumbs.appendChild(sep);
    }
  });
}

function renderReadme(html) {
  if (html) {
    elReadme.innerHTML = html;
    elReadme.hidden = false;
  } else {
    elReadme.innerHTML = '';
    elReadme.hidden = true;
  }
}

function renderDirs(dirs) {
  elDirs.innerHTML = '';
  dirs.forEach(dir => {
    const chip = document.createElement('div');
    chip.className = 'dir-item';
    chip.innerHTML = '<span class="dir-icon">&#128193;</span>';
    const label = document.createElement('span');
    label.textContent = dir.name;
    chip.appendChild(label);
    chip.addEventListener('click', () => navigateTo(dir.path));
    elDirs.appendChild(chip);
  });
}

/**
 * Build one thumbnail tile (.thumb-card) that opens the lightbox at `idx`.
 *
 * Why: The folder-browse grid and the Recents grid render the SAME tile, so the
 *      identical click/keyboard → openLightbox(idx) wiring (and thus Save/Save
 *      to Photos/Delete) is shared, not duplicated.
 * What: opts.label — a visible caption under the tile (folder grid: filename);
 *       omit for a caption-less tile (Recents, which is compact). opts.title —
 *       a hover tooltip on the tile (Recents: prompt + model·date).
 */
function createThumbCard(img, idx, opts = {}) {
  const card = document.createElement('div');
  card.className = 'thumb-card';
  card.setAttribute('role', 'button');
  card.setAttribute('tabindex', '0');
  card.setAttribute('aria-label', img.name);
  if (opts.title) card.title = opts.title;

  const wrap = document.createElement('div');
  wrap.className = 'thumb-wrap';

  const thumbEl = document.createElement('img');
  thumbEl.className = 'thumb-img';
  thumbEl.alt = img.name;
  thumbEl.loading = 'lazy';
  thumbEl.onload = () => thumbEl.classList.add('loaded');
  thumbEl.src = img.thumb_url;

  wrap.appendChild(thumbEl);
  card.appendChild(wrap);

  if (opts.label) {
    const label = document.createElement('div');
    label.className = 'thumb-label';
    label.textContent = opts.label;
    card.appendChild(label);
  }

  card.addEventListener('click', () => openLightbox(idx));
  card.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') openLightbox(idx); });
  return card;
}

function renderImages(images) {
  currentImages = images;
  elImages.innerHTML = '';

  const isEmpty = images.length === 0 && elDirs.children.length === 0;
  elEmptyMsg.hidden = !isEmpty;

  images.forEach((img, idx) => {
    elImages.appendChild(createThumbCard(img, idx, { label: img.name }));
  });
}

/**
 * Render the Recents landing as a dense grid of SMALL thumbnails, newest-first.
 *
 * Why: A compact "what did I just make" strip. Reuses the folder-grid tile
 *      (createThumbCard) so the SAME lightbox/save/delete machinery
 *      (openLightbox → currentImages[lbIndex]) works unchanged.
 * What: Sets currentImages to the recents set, then appends caption-less tiles
 *       (compact) whose hover title carries the prompt and "model · date" — the
 *       prompt/model come from the item's sidecar (fall back to filename/blank).
 */
function renderRecents(items) {
  currentImages = items;
  lbIndex = 0;
  elRecentsList.innerHTML = '';
  elRecentsEmpty.hidden = items.length !== 0;

  items.forEach((img, idx) => {
    const sc = img.sidecar;
    const prompt = (sc && sc.prompt) ? String(sc.prompt) : img.name;
    const model = (sc && sc.model) ? String(sc.model) : '';
    const date = formatMtime(img.mtime);
    const meta = model && date ? `${model} · ${date}` : (model || date);
    const title = meta ? `${prompt}\n${meta}` : prompt;
    elRecentsList.appendChild(createThumbCard(img, idx, { title }));
  });
}

// ---------------------------------------------------------------------------
// Lightbox
// ---------------------------------------------------------------------------

function openLightbox(index) {
  if (!currentImages.length) return;
  lbIndex = index;
  showLightboxImage(lbIndex);
  elLightbox.hidden = false;
  document.body.style.overflow = 'hidden';
  elLbClose.focus();
}

function closeLightbox() {
  elLightbox.hidden = true;
  document.body.style.overflow = '';
  elLbImg.src = '';
  elLbTitle.textContent = '';
  elLbMeta.innerHTML = '';
}

function showLightboxImage(index) {
  const img = currentImages[index];
  if (!img) return;
  lbIndex = index;

  elLbImg.src = img.image_url;
  elLbImg.alt = img.name;

  // Prev/next visibility
  elLbPrev.style.display = index > 0 ? '' : 'none';
  elLbNext.style.display = index < currentImages.length - 1 ? '' : 'none';

  // Metadata panel
  renderLightboxMeta(img);
}

/**
 * Render the lightbox footer's "History / What was done" panel + header title.
 *
 * Why: The detail view is a vertical stack (header/image/footer, not a side
 *      column — see .lb-panel in style.css) so the title lives in the slim
 *      header (#lb-title) while the provenance lives in the footer
 *      (#lb-meta-fields, still referenced by elLbMeta). /api/list and
 *      /api/recent already return the ENTIRE sidecar dict; this detects which
 *      of the four producers wrote it (Develop / Style / Infographic /
 *      Generate) and shows only the fields that matter for that shape, rather
 *      than the old hardcoded Generate-only subset.
 * What: Shape discriminators (checked in this order, each unique to one
 *       producer): `ops_applied` → Develop (develop/pipeline.py), then
 *       `style_template` → Style (styles/apply.py's provenance merge), then
 *       `format` → Infographic (infographic/pipeline.py), else → Generate
 *       (generators/image.py). Each renderer skips absent fields, truncates
 *       long paths (full path in the hover tooltip), and never dumps raw JSON.
 */
function renderLightboxMeta(img) {
  elLbTitle.textContent = img.name;
  elLbMeta.innerHTML = '';

  const sc = img.sidecar;
  if (!sc) {
    const p = document.createElement('p');
    p.className = 'meta-empty';
    p.textContent = 'No history recorded for this image.';
    elLbMeta.appendChild(p);
    return;
  }

  if (Array.isArray(sc.ops_applied)) {
    renderDevelopHistory(sc);
  } else if (sc.style_template) {
    renderStyleHistory(sc);
  } else if (sc.format) {
    renderInfographicHistory(sc);
  } else {
    renderGenerateHistory(sc);
  }
}

/** Last path segment of a "/"-separated path (basename), or the input as-is. */
function basename(p) {
  const parts = String(p).split('/').filter(Boolean);
  return parts.length ? parts[parts.length - 1] : String(p);
}

/**
 * Append a labelled row to the history panel. Skips null/undefined/'' so an
 * absent field never renders an empty row. opts.full spans the full width
 * (for the main prompt/source line); opts.valueClass/opts.title decorate the
 * value; opts.title is the untruncated hover tooltip.
 */
function appendMetaRow(label, value, opts = {}) {
  if (value === null || value === undefined || value === '') return;
  const row = document.createElement('div');
  row.className = 'meta-row' + (opts.full ? ' meta-row-full' : '');
  const lbl = document.createElement('span');
  lbl.className = 'meta-label';
  lbl.textContent = label;
  const val = document.createElement('span');
  val.className = 'meta-value' + (opts.valueClass ? ' ' + opts.valueClass : '');
  val.textContent = String(value);
  if (opts.title) val.title = opts.title;
  row.appendChild(lbl);
  row.appendChild(val);
  elLbMeta.appendChild(row);
}

/** Render a filesystem path readably: show the last two segments when long,
 *  with the full path as the hover tooltip. Skips empty paths. */
function appendPathRow(label, fullPath, opts = {}) {
  if (!fullPath) return;
  const s = String(fullPath);
  const parts = s.split('/').filter(Boolean);
  const short = parts.length > 2 ? '…/' + parts.slice(-2).join('/') : s;
  appendMetaRow(label, short, Object.assign({ title: s, valueClass: 'meta-path' }, opts));
}

/** Append an ordered chip list (e.g. Develop's ops_applied). Skips empties. */
function appendChipsRow(label, items) {
  if (!Array.isArray(items) || items.length === 0) return;
  const row = document.createElement('div');
  row.className = 'meta-row meta-row-full';
  const lbl = document.createElement('span');
  lbl.className = 'meta-label';
  lbl.textContent = label;
  const chips = document.createElement('div');
  chips.className = 'meta-chips';
  items.forEach(item => {
    const chip = document.createElement('span');
    chip.className = 'meta-chip';
    chip.textContent = String(item);
    chips.appendChild(chip);
  });
  row.appendChild(lbl);
  row.appendChild(chips);
  elLbMeta.appendChild(row);
}

/** A numeric value only when it is a meaningful (non-zero) number; else null,
 *  so appendMetaRow skips it. Slider knobs default to 0/None when untouched. */
function meaningfulNum(v) {
  return typeof v === 'number' && v !== 0 ? v : null;
}

/**
 * Develop shape: the input photo, the ordered ops that ran, the meaningful
 * deterministic knobs (only those actually set), and any generative sub-steps
 * (object removal / AI enhance). Pulls readable values from `params` (a full
 * DevelopSpec dump) rather than dumping the whole JSON.
 */
function renderDevelopHistory(sc) {
  const p = (sc.params && typeof sc.params === 'object') ? sc.params : {};
  appendPathRow('Source', sc.source, { full: true });
  appendChipsRow('Ops applied', sc.ops_applied);

  if (Array.isArray(p.crop)) appendMetaRow('Crop', p.crop.join(', '));
  if (Array.isArray(p.crop_aspect)) appendMetaRow('Aspect', p.crop_aspect.join(':'));

  if (p.wb_auto) {
    appendMetaRow('White balance', 'Auto');
  } else {
    const wb = [];
    if (meaningfulNum(p.wb_temp)) wb.push('temp ' + p.wb_temp);
    if (meaningfulNum(p.wb_tint)) wb.push('tint ' + p.wb_tint);
    if (wb.length) appendMetaRow('White balance', wb.join(', '));
  }

  appendMetaRow('Dehaze', meaningfulNum(p.dehaze));
  appendMetaRow('Sharpen', meaningfulNum(p.sharpen));
  appendMetaRow('Clarity', meaningfulNum(p.clarity));
  appendMetaRow('Tone', meaningfulNum(p.tone));
  appendMetaRow('Vibrance', meaningfulNum(p.vibrance));
  appendMetaRow('Defringe', meaningfulNum(p.defringe));
  appendMetaRow('Acutance', meaningfulNum(p.acutance));
  appendMetaRow('Aperture (DoF)', meaningfulNum(p.aperture));
  appendMetaRow('Format', p.output_format);

  if (p.ai_enhance) {
    const mode = p.ai_enhance_mode || 'on';
    const res = p.upscale_resolution ? ' → ' + p.upscale_resolution : '';
    appendMetaRow('AI enhance', mode + res);
  }
  if (sc.removal) {
    const instr = p.remove_instruction || p.remove_prompt || 'applied';
    appendMetaRow('Object removal', instr);
  }
}

/**
 * Style shape: reuses the Generate sidecar (prompt/model/seed) PLUS the two
 * fields styles/apply.py's provenance merge adds — the style template applied
 * and the ORIGINAL source photo.
 */
function renderStyleHistory(sc) {
  appendMetaRow('Prompt', sc.prompt, { full: true, valueClass: 'meta-prompt' });
  appendMetaRow('Style template', sc.style_template);
  appendPathRow('Source photo', sc.source_image, { full: true });
  appendMetaRow('Model', sc.model);
  appendMetaRow('Seed', sc.seed);
  appendMetaRow('Steps', sc.steps);
  appendMetaRow('Guidance', sc.guidance);
  if (sc.width && sc.height) appendMetaRow('Size', `${sc.width} × ${sc.height}`);
}

/** Infographic shape: the prompt, the render format, and the model. */
function renderInfographicHistory(sc) {
  appendMetaRow('Prompt', sc.prompt, { full: true, valueClass: 'meta-prompt' });
  appendMetaRow('Format', sc.format);
  appendMetaRow('Model', sc.model);
}

/**
 * Generate shape (the default): prompt/model/seed/steps/guidance/size/quantize,
 * plus loras, a controls summary, the anatomy-guard outcome, and — when the
 * image was an img2img render — its source photo + strength.
 */
function renderGenerateHistory(sc) {
  appendMetaRow('Prompt', sc.prompt, { full: true, valueClass: 'meta-prompt' });
  // Provider is only present on cloud-provider sidecars (e.g. "fireworks");
  // appendMetaRow skips it for local generations, which don't record it.
  appendMetaRow('Provider', sc.provider);
  appendMetaRow('Model', sc.model);
  appendMetaRow('Seed', sc.seed);
  appendMetaRow('Steps', sc.steps);
  appendMetaRow('Guidance', sc.guidance);
  if (sc.width && sc.height) appendMetaRow('Size', `${sc.width} × ${sc.height}`);
  appendMetaRow('Quantize', sc.quantize);

  if (Array.isArray(sc.loras) && sc.loras.length) {
    const names = sc.loras.map(l =>
      Array.isArray(l) ? `${basename(l[0])} ×${l[1]}` : String(l)
    );
    appendMetaRow('LoRAs', names.join(', '));
  }

  if (sc.controls && typeof sc.controls === 'object') {
    const active = Object.entries(sc.controls)
      .filter(([, v]) => v !== null && v !== undefined && v !== '' && v !== false)
      .map(([k]) => k);
    if (active.length) appendMetaRow('Controls', active.join(', '));
  }

  if (sc.anatomy_guard && typeof sc.anatomy_guard === 'object' && sc.anatomy_guard.ran) {
    const g = sc.anatomy_guard;
    const retries = typeof g.retries_used === 'number' && g.retries_used > 0
      ? ` (${g.retries_used} ${g.retries_used === 1 ? 'retry' : 'retries'})`
      : '';
    appendMetaRow('Anatomy guard', (g.verdict || 'ran') + retries);
  }

  if (sc.img2img && sc.img2img.source_image) {
    appendPathRow('Img2img source', sc.img2img.source_image, { full: true });
    if (sc.img2img.strength !== null && sc.img2img.strength !== undefined) {
      appendMetaRow('Img2img strength', sc.img2img.strength);
    }
  }
}

// ---------------------------------------------------------------------------
// Save / Save to Photos (native-save.js bridge inside the desktop app;
// plain browser download otherwise)
// ---------------------------------------------------------------------------

/**
 * Save the currently-open lightbox image, natively inside the desktop app
 * or via a browser download otherwise.
 *
 * Why: Gallery images are already-persisted files served from image_url;
 *      "Save" here means "put a copy wherever the user chooses" — a native
 *      "Save As…" dialog in the desktop app (nothing in that path ever
 *      navigates the window, unlike a plain `<a download>` — see this
 *      file's top Why note and native-save.js), or the standard browser
 *      Downloads behaviour in a plain browser tab.
 * What: Fetches img.image_url (same-origin) as a blob. Inside the desktop
 *       app (hasNativeSaveApi()), awaits saveImageNative(blob, img.name)
 *       and alerts on any non-cancelled failure. Otherwise builds a
 *       one-shot `<a download>` object-URL click, identical to the
 *       browser's native "Save Image As" behaviour. Network/fetch failures
 *       and any other exception surface via window.alert(), matching this
 *       file's existing error-handling convention (deleteCurrentImage(),
 *       clearFolder()).
 * Test: Not unit-testable from this file (no real window.pywebview/DOM
 *       download harness here); the served routes it depends on
 *       (image_url) are covered by tests/test_lightbox.py.
 */
async function saveCurrentLightboxImage() {
  const img = currentImages[lbIndex];
  if (!img) return;

  elLbSaveBtn.disabled = true;
  try {
    const resp = await fetch(img.image_url);
    if (!resp.ok) {
      window.alert(`Failed to fetch image for saving (${resp.status}).`);
      return;
    }
    const blob = await resp.blob();

    if (hasNativeSaveApi()) {
      const result = await saveImageNative(blob, img.name);
      if (!result || (!result.saved && result.reason !== 'cancelled')) {
        window.alert(`Couldn't save ${img.name}: ${(result && result.detail) || 'unknown error'}`);
      }
      return;
    }

    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = img.name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    window.alert(`Network error saving image: ${err.message}`);
  } finally {
    elLbSaveBtn.disabled = false;
  }
}

/**
 * Import the currently-open lightbox image into the macOS Photos library.
 *
 * Why: Desktop-only — Photos.app has no browser equivalent, so the button
 *      wired to this stays `hidden` unless hasNativePhotosApi() (checked
 *      once at DOMContentLoaded below).
 * What: Fetches img.image_url as a blob, then awaits
 *       saveToPhotosNative(blob, img.name) (native-save.js); alerts on any
 *       failure via window.alert(), matching this file's existing
 *       error-handling convention.
 * Test: Not unit-testable from this file — see saveCurrentLightboxImage's
 *       Test note.
 */
async function saveCurrentLightboxImageToPhotos() {
  const img = currentImages[lbIndex];
  if (!img) return;

  elLbSavePhotosBtn.disabled = true;
  try {
    const resp = await fetch(img.image_url);
    if (!resp.ok) {
      window.alert(`Failed to fetch image for Photos import (${resp.status}).`);
      return;
    }
    const blob = await resp.blob();
    const result = await saveToPhotosNative(blob, img.name);
    if (!result || !result.saved) {
      window.alert(`Couldn't import into Photos: ${(result && result.detail) || 'unknown error'}`);
    }
  } catch (err) {
    window.alert(`Network error importing into Photos: ${err.message}`);
  } finally {
    elLbSavePhotosBtn.disabled = false;
  }
}

/**
 * Copy the currently-open lightbox image to the clipboard at full resolution.
 *
 * Why: The detail view is where every other per-image action already lives
 *      (Save, Save to Photos, Open in…, Move to Trash), and it is the only place
 *      a specific image is unambiguously "the current one" — the grid has no
 *      per-item controls at all, so putting Copy on a thumbnail would introduce
 *      a hover-action pattern this UI does not otherwise have. Copying the
 *      full-resolution file (image_url) rather than the grid thumbnail is the
 *      point: a 256 px JPEG preview pasted into another app would be a silent
 *      downgrade of what the user asked for.
 * What: Hands copyImage() (copy-image.js) the UN-AWAITED fetch chain for
 *       img.image_url, so the ClipboardItem is built inside this click's own
 *       turn while the user gesture is still live — awaiting the blob first is
 *       what breaks the copy (see copy-image.js's header). A non-OK response is
 *       turned into a thrown Error inside the chain so it surfaces through
 *       copyImage()'s own {copied:false, reason:'error'} result rather than
 *       reaching the clipboard as an empty write. Success flashes the button
 *       label ("Copied ✓ (2.4 MB)") for FLASH_MS and restores it; failure goes
 *       to window.alert(), matching this file's existing convention
 *       (saveCurrentLightboxImage(), deleteCurrentImage(), clearFolder()).
 * Test: Wiring is asserted from the served JS in tests/test_serve_copy_image.py;
 *       the clipboard behaviour itself is not reachable from a JS test runner
 *       here — see copy-image.js's Test note.
 */
async function copyCurrentLightboxImage() {
  const img = currentImages[lbIndex];
  if (!img) return;

  const originalLabel = elLbCopyBtn.textContent;
  elLbCopyBtn.disabled = true;
  elLbCopyBtn.textContent = 'Copying…';

  const result = await copyImage(
    fetch(img.image_url).then(resp => {
      if (!resp.ok) throw new Error(`could not fetch the image (${resp.status})`);
      return resp.blob();
    }),
    img.name
  );

  elLbCopyBtn.disabled = false;
  if (result.copied) {
    const size = describeCopyBytes(result.bytes);
    elLbCopyBtn.textContent = size ? `Copied ✓ (${size})` : 'Copied ✓';
    setTimeout(() => { elLbCopyBtn.textContent = originalLabel; }, LB_COPY_FLASH_MS);
  } else {
    elLbCopyBtn.textContent = originalLabel;
    window.alert(`Couldn't copy ${img.name}: ${result.detail || result.reason}`);
  }
}

// ---------------------------------------------------------------------------
// "Open in…" — hand the current image off to a tool page as its source
// ---------------------------------------------------------------------------

/**
 * Navigate to a tool page (Improve / Apply Style), handing off the current
 * lightbox image as its source via the `?image=<gallery-relative-path>`
 * deep-link shim.
 *
 * Why: "Open in Improve/Apply Style" continues editing the exact gallery image
 *      the user is looking at with no re-download/re-upload. img.path is the
 *      gallery-relative path /api/image already serves (see the API's image
 *      dict) and is exactly what the target page's DOMContentLoaded shim
 *      (loadDeepLinkImage() in improve.js/style.js) fetches back into a File
 *      and passes to setSourceFile() — so no server change is needed. The
 *      whole-window navigation mirrors the header's own <a href="/improve">
 *      tool links, so it behaves identically in a browser tab and inside the
 *      pywebview desktop app.
 * What: Builds `<page>?image=<encodeURIComponent(img.path)>` and assigns
 *       window.location.href. No-op when no image is open or it lacks a path.
 */
function openCurrentImageIn(page) {
  const img = currentImages[lbIndex];
  if (!img || !img.path) return;
  window.location.href = page + '?image=' + encodeURIComponent(img.path);
}

// ---------------------------------------------------------------------------
// Delete / clear (Trash-based, recoverable — see /api/image DELETE, /api/clear)
// ---------------------------------------------------------------------------

/**
 * Delete the currently-open lightbox image after a confirm; refresh grid/overlay.
 *
 * Why: `fetch` + `confirm` both yield the event loop, so the user can navigate
 *      (Prev/Next, or open a different thumbnail) — mutating the global
 *      `lbIndex` — before this `await` resolves. Splicing by the stale
 *      `lbIndex` then removes the WRONG entry from `currentImages`, leaving
 *      the grid showing a thumbnail for a file that's already in the Trash
 *      (broken image) while a still-live file silently disappears from view
 *      until a reload. Track the deleted image and the currently-shown image
 *      by identity (path), not by index, to stay correct across that race.
 */
async function deleteCurrentImage() {
  const img = currentImages[lbIndex];
  if (!img) return;

  const ok = window.confirm(
    `Move "${img.name}" to the Trash?\n\nThis moves the file (and its metadata) to your ` +
    'Mac\'s Trash — it is not permanently deleted and can be restored from there.'
  );
  if (!ok) return;

  const deletedPath = img.path;
  elLbDeleteBtn.disabled = true;
  let resp;
  try {
    resp = await fetch('/api/image?path=' + encodeURIComponent(deletedPath), { method: 'DELETE' });
  } catch (err) {
    window.alert(`Network error deleting image: ${err.message}`);
    elLbDeleteBtn.disabled = false;
    return;
  }
  elLbDeleteBtn.disabled = false;
  if (!resp.ok) {
    window.alert(`Failed to delete image (${resp.status}).`);
    return;
  }

  // Resolve against current state, not the (possibly stale) lbIndex captured
  // above — the user may have navigated while the DELETE request was in flight.
  const shownPath = currentImages[lbIndex] ? currentImages[lbIndex].path : null;
  const deletedIdx = currentImages.findIndex(i => i.path === deletedPath);
  if (deletedIdx !== -1) currentImages.splice(deletedIdx, 1);
  // Refresh whichever view is showing so the deleted row/thumbnail disappears.
  if (currentView === 'recents') {
    renderRecents(currentImages);
  } else {
    renderImages(currentImages);
    elClearFolderBtn.hidden = currentImages.length === 0;
  }

  if (currentImages.length === 0) {
    closeLightbox();
    return;
  }

  // Stay on whatever the user is currently viewing if it survived the delete;
  // otherwise fall back to advancing to the next remaining image.
  let nextIndex = shownPath ? currentImages.findIndex(i => i.path === shownPath) : -1;
  if (nextIndex === -1) nextIndex = Math.min(lbIndex, currentImages.length - 1);
  showLightboxImage(nextIndex);
}

/** Clear all images (non-recursive) in the current folder after a strong confirm. */
async function clearFolder() {
  const count = currentImages.length;
  if (count === 0) return;

  const ok = window.confirm(
    `Move all ${count} image${count === 1 ? '' : 's'} in this folder to the Trash?\n\n` +
    'This does not touch subfolders. Files move to your Mac\'s Trash — they are not ' +
    'permanently deleted and can be restored from there.'
  );
  if (!ok) return;

  elClearFolderBtn.disabled = true;
  let resp;
  try {
    resp = await fetch('/api/clear', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: currentPath }),
    });
  } catch (err) {
    window.alert(`Network error clearing folder: ${err.message}`);
    elClearFolderBtn.disabled = false;
    return;
  }
  elClearFolderBtn.disabled = false;
  if (!resp.ok) {
    window.alert(`Failed to clear folder (${resp.status}).`);
    return;
  }

  closeLightbox();
  await loadPath(currentPath);
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
  elBreadcrumbs = document.getElementById('breadcrumbs');
  elReadme = document.getElementById('readme');
  elDirs = document.getElementById('dirs');
  elImages = document.getElementById('images');
  elEmptyMsg = document.getElementById('empty-msg');
  elClearFolderBtn = document.getElementById('clear-folder-btn');
  elRecents = document.getElementById('recents');
  elRecentsList = document.getElementById('recents-list');
  elRecentsEmpty = document.getElementById('recents-empty');
  elLogoHome = document.getElementById('logo-home');
  elLightbox = document.getElementById('lightbox');
  elLbBackdrop = document.getElementById('lb-backdrop');
  elLbClose = document.getElementById('lb-close');
  elLbPrev = document.getElementById('lb-prev');
  elLbNext = document.getElementById('lb-next');
  elLbImg = document.getElementById('lb-img');
  elLbTitle = document.getElementById('lb-title');
  elLbMeta = document.getElementById('lb-meta-fields');
  elLbDeleteBtn = document.getElementById('lb-delete-btn');
  elLbSaveBtn = document.getElementById('lb-save-btn');
  elLbSavePhotosBtn = document.getElementById('lb-save-photos-btn');
  elLbCopyBtn = document.getElementById('lb-copy-btn');
  elLbOpenImproveBtn = document.getElementById('lb-open-improve-btn');
  elLbOpenStyleBtn = document.getElementById('lb-open-style-btn');
  elLbOpenGenerateBtn = document.getElementById('lb-open-generate-btn');

  // "Save to Photos" only exists inside the desktop app (Photos.app has no
  // browser equivalent) — stays hidden in a plain browser tab. See
  // native-save.js's hasNativePhotosApi().
  elLbSavePhotosBtn.hidden = !hasNativePhotosApi();

  // Copy needs navigator.clipboard.write + ClipboardItem. Both are present in
  // the desktop app's WKWebView and in every current browser, but an engine
  // without them can only fail on click, so hide rather than offer a dead
  // control — same treatment as "Save to Photos" above. See
  // copy-image.js's canCopyImages().
  elLbCopyBtn.hidden = !canCopyImages();

  // Lightbox controls
  elLbClose.addEventListener('click', closeLightbox);
  elLbBackdrop.addEventListener('click', closeLightbox);
  elLbPrev.addEventListener('click', e => { e.stopPropagation(); showLightboxImage(lbIndex - 1); });
  elLbNext.addEventListener('click', e => { e.stopPropagation(); showLightboxImage(lbIndex + 1); });
  elLbSaveBtn.addEventListener('click', e => { e.stopPropagation(); saveCurrentLightboxImage(); });
  elLbSavePhotosBtn.addEventListener('click', e => { e.stopPropagation(); saveCurrentLightboxImageToPhotos(); });
  elLbCopyBtn.addEventListener('click', e => { e.stopPropagation(); copyCurrentLightboxImage(); });
  elLbOpenImproveBtn.addEventListener('click', e => { e.stopPropagation(); openCurrentImageIn('/improve'); });
  elLbOpenStyleBtn.addEventListener('click', e => { e.stopPropagation(); openCurrentImageIn('/style'); });
  elLbOpenGenerateBtn.addEventListener('click', e => { e.stopPropagation(); openCurrentImageIn('/generate'); });
  elLbDeleteBtn.addEventListener('click', e => { e.stopPropagation(); deleteCurrentImage(); });

  // Delete / clear
  elClearFolderBtn.addEventListener('click', clearFolder);

  // Logo → Recents landing (home). Keyboard-accessible (role=button).
  elLogoHome.addEventListener('click', goRecents);
  elLogoHome.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); goRecents(); } });

  // Keyboard navigation
  document.addEventListener('keydown', e => {
    if (elLightbox.hidden) return;
    if (e.key === 'Escape') { closeLightbox(); return; }
    if (e.key === 'ArrowLeft' && lbIndex > 0) showLightboxImage(lbIndex - 1);
    if (e.key === 'ArrowRight' && lbIndex < currentImages.length - 1) showLightboxImage(lbIndex + 1);
  });

  // Hash-based routing
  window.addEventListener('hashchange', () => loadPath(hashToPath()));

  // Drag-and-drop guard: the gallery has no dropzone of its own (unlike
  // Improve/Style). Without this, a file dropped here falls through to the
  // browser/WKWebView default, which navigates the whole window to the
  // dropped `file://` — tearing down the app. Every other non-receiving
  // screen (credits/help/settings) carries the same guard — see
  // static/drop-guard.js.
  window.addEventListener('dragover', e => e.preventDefault());
  window.addEventListener('drop', e => e.preventDefault());

  // Initial load: a bare URL (no hash) lands on Recents; any explicit '#/…'
  // browse route (including '#/' for the root grid via Browse-all/breadcrumb)
  // goes straight to the folder browser. Folder navigation via hashchange is
  // unchanged below.
  const initialHash = window.location.hash;
  if (initialHash === '' || initialHash === '#') {
    loadRecents();
  } else {
    loadPath(hashToPath());
  }
});
