"""FastAPI application factory for the xgen Lightbox web service.

Why: A no-build SPA to browse and review generated images, rooted at a
     configurable directory. Reachable from other devices on the network for remote review.
What: create_lightbox_app(root) builds a FastAPI app with:
     - GET /             → serve the Home tool-launcher (home.html)
     - GET /gallery      → serve the recents/folder gallery SPA (index.html)
     - GET /app.js       → serve SPA JavaScript
     - GET /native-save.js → shared desktop-app native-save bridge (gallery + Improve)
     - GET /upload-bytes.js → shared readFileForUpload() upload-buffering helper
                             (Improve, Style, Video, Generate — see #113)
     - GET /copy-image.js → shared copyImage() clipboard helper (Improve + gallery)
     - GET /error-copy.js → shared copy-the-error-banner helper (every tool page)
     - GET /output-status.js → shared output-volume alert; polls /v1/output/status
                             and banners an unmounted output volume before the
                             user sets up a job (every work/results page)
     - GET /style.css    → serve SPA stylesheet
     - GET /api/list     → directory listing with dirs, images, breadcrumbs, readme_html
     - GET /api/image    → serve original image via FileResponse
     - GET /api/thumb    → on-the-fly JPEG thumbnail (Pillow, disk-cached)
     - DELETE /api/image → move one image + sidecar + cached thumb to Trash
     - POST /api/clear   → move all images (non-recursive) in a directory to Trash
     - GET /credits      → app/version/license/attribution page
     - GET /help         → static help page
     - GET /settings     → warm-model controls + status + debug-log toggle
     Browsing/serving routes are read-only. The two destructive routes
     (DELETE /api/image, POST /api/clear) are bounded to root by _safe_resolve()
     and move files to the OS Trash via send2trash — never a hard delete.
     Path traversal is blocked by _safe_resolve() on every path parameter.
Test: TestClient(create_lightbox_app(tmp_path)) — see tests/test_lightbox.py.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import tempfile
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

import send2trash
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

from xgen import __version__
from xgen.config import AppConfig

# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
# The Markdown→sanitised-HTML implementation now lives in xgen.infographic.render
# (one implementation, shared by the README renderer here and the infographic
# markdown renderer). Imported under the historical private name so the rest of
# this module (and its tests, which exercise it via /api/list) is unchanged.
from xgen.infographic.render import render_markdown as _render_markdown  # noqa: E402

# ---------------------------------------------------------------------------
# Path security
# ---------------------------------------------------------------------------


def _safe_resolve(root: Path, relpath: str) -> Path:
    """Resolve a user-supplied relative path against root, rejecting traversal.

    Why: All API path parameters come from the network; without confinement a
         crafted path like "../../etc/passwd" would read outside the browse root.
    What: Rejects absolute paths (starts with '/') immediately. Rejects any
         path component equal to '..' before resolving. Resolves the candidate
         (following symlinks). Verifies the resolved path is_relative_to the
         resolved root. Returns the resolved Path on success.
         Raises HTTPException 403 for attacks, 404 if the path does not exist.
    Test: "../../etc/passwd" → 403. "/etc/passwd" → 403.
         "a/../b" with '..' component → 403.
         "subdir/image.png" within root → resolved Path returned.
         Valid but non-existent path → 404.
    """
    # Belt 1: absolute paths are never relative to root.
    if Path(relpath).is_absolute():
        raise HTTPException(status_code=403, detail="Absolute paths are not permitted")

    # Belt 2: any '..' component is a traversal attempt.
    parts = Path(relpath).parts
    if ".." in parts:
        raise HTTPException(status_code=403, detail="Path traversal is not permitted")

    candidate = (root / relpath).resolve()
    resolved_root = root.resolve()

    # Belt 3: after symlink resolution the candidate must still be inside root.
    if not candidate.is_relative_to(resolved_root):
        raise HTTPException(status_code=403, detail="Path is outside the browse root")

    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {relpath!r}")

    return candidate


def _current_resolved_root(config: AppConfig | None, fallback_root: Path) -> Path:
    """Resolve the Lightbox browse root FRESH for the current request.

    Why: create_lightbox_app used to freeze root.resolve() once in its closure,
         so a runtime change to where outputs land (the Settings-page
         output_root override, and — once the vault ships — an unlocked private
         vault) was invisible to the browse/recents views until the server was
         restarted. Resolving per-request instead makes those views follow the
         effective output root live.
    What: With no config (the standalone `xgen lightbox` CLI path passes none),
         returns fallback_root.resolve() unchanged — that path has no override
         to honour. With a config, returns config._resolve_output_base()
         .resolve() (the persisted output_root override when set, else the
         effective output_dir default) — EXCEPT an explicit api_lightbox_root
         override, when set, still wins over that default (it is a deliberate
         "browse this exact directory" pin, not derived from output_dir).
    Test: config=None -> fallback_root.resolve(). config with output_root
         changed on disk -> the new root, without recreating the app (see
         tests/test_lightbox.py::test_browse_root_follows_output_root_live).
         config with api_lightbox_root set -> that override (see
         tests/test_serve_lightbox.py::TestLightboxRootOverride).
    """
    if config is None:
        return fallback_root.resolve()
    override = config.api_lightbox_root
    if override is not None:
        return override.resolve()
    return config._resolve_output_base().resolve()


# ---------------------------------------------------------------------------
# Thumbnail cache
# ---------------------------------------------------------------------------

_THUMB_CACHE_DIR: Path = Path(tempfile.gettempdir()) / "xgen-lightbox-cache"
_THUMB_SIZE_MIN: int = 64
_THUMB_SIZE_MAX: int = 1024
_THUMB_SIZE_DEFAULT: int = 256

# Image file extensions served by /api/image and /api/thumb.
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})


def _thumb_cache_key(source: Path, size: int) -> Path:
    """Return the cache-file path for a thumbnail, keyed by source path+mtime+size.

    Why: Keying by mtime_ns ensures the cache is automatically invalidated if
         the source file changes, without requiring a manual flush.
    What: SHA-256 of "{abs_path}|{mtime_ns}|{size}" → hex → _THUMB_CACHE_DIR/<hex>.jpg.
    Test: Same source+mtime+size → equal result. After mtime change → different result.
    """
    mtime_ns = source.stat().st_mtime_ns
    key = f"{source.resolve()}|{mtime_ns}|{size}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    return _THUMB_CACHE_DIR / f"{digest}.jpg"


def _make_thumbnail(source: Path, size: int) -> Path:
    """Generate (or return cached) a JPEG thumbnail for source at most size×size px.

    Why: Full-resolution images may be 5+ MB; thumbnails keep the grid snappy.
    What: Checks cache first; on miss opens source with Pillow, calls thumbnail()
         to fit within size×size, converts to RGB (handles RGBA/P PNGs),
         saves as JPEG quality=85 to the cache dir. Returns cache path.
         Raises HTTPException 415 for corrupt files (OSError) or decompression
         bombs (Image.DecompressionBombError) rather than propagating a 500.
    Test: Call with a valid PNG → cache file exists, dimensions ≤ size. Second
         call returns same path without re-reading the source (cache hit).
         Corrupt file or bomb → HTTPException 415.
    """
    _THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _thumb_cache_key(source, size)
    if cache_path.exists():
        return cache_path
    try:
        with Image.open(source) as img:
            # Honor EXIF Orientation so thumbnails of portrait-tagged photos are
            # upright, matching the browser-rendered full image. No-op without EXIF.
            oriented = ImageOps.exif_transpose(img)
            oriented.thumbnail((size, size))
            rgb = oriented.convert("RGB")
            rgb.save(cache_path, "JPEG", quality=85)
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=415,
            detail="Image cannot be processed: corrupt or oversized file",
        )
    return cache_path


# ---------------------------------------------------------------------------
# Delete / clear (Trash-based, recoverable)
# ---------------------------------------------------------------------------


class ClearRequest(BaseModel):
    """Request body for POST /api/clear.

    Why: A JSON body (rather than a query param) keeps the bulk-clear request
         symmetric with other POST routes and avoids URL-length concerns for
         deeply-nested paths.
    What: path — relative directory path within root ('' = root itself).
    Test: ClearRequest(path="subdir") round-trips via model_dump().
    """

    path: str = ""


def _delete_image_and_sidecar(img_path: Path) -> bool:
    """Move an image, its JSON sidecar, and its cached thumbnail out of the way.

    Why: DELETE /api/image and POST /api/clear both need to remove one image
         plus its optional sidecar and cached thumbnail; sharing this helper
         avoids duplicating the three-artifact cleanup across both routes.
    What: Computes the default-size thumb cache path (the one thumb_url from
         /api/list actually requests, since the SPA never passes ?size=) BEFORE
         deleting — the cache key is derived from the source file's mtime, so
         it must be read while the file still exists. Sends the image (and the
         sidecar, if present) to the OS Trash via send2trash — recoverable via
         Finder. The thumb cache file is a disposable derived artifact, not a
         user file, so it is unlinked directly rather than trashed.
    Test: image with sidecar + cached thumb → both send2trash'd, cache file
         removed, returns True. Image without sidecar → returns False.
    """
    thumb_cache_path = _thumb_cache_key(img_path, _THUMB_SIZE_DEFAULT)
    sidecar_path = img_path.with_suffix(".json")
    sidecar_deleted = sidecar_path.is_file()

    send2trash.send2trash(str(img_path))
    if sidecar_deleted:
        send2trash.send2trash(str(sidecar_path))
    if thumb_cache_path.exists():
        thumb_cache_path.unlink(missing_ok=True)

    return sidecar_deleted


# ---------------------------------------------------------------------------
# Recents scan (default landing view)
# ---------------------------------------------------------------------------

# Output is organised under root/YYYY-MM-DD/ date folders (see CLAUDE.md). The
# names sort lexically == chronologically, which lets /api/recent walk the
# newest folders first and stop early instead of statting the whole tree.
_DATE_DIR_RE: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _image_entry(entry: Path, resolved_root: Path, mtime: float) -> dict[str, object]:
    """Build the per-image dict shared with /api/list, plus an `mtime` field.

    Why: /api/recent must emit the exact shape /api/list's images[] uses so the
         SPA's existing lightbox/save/delete/thumbnail code needs no plumbing
         changes; the extra `mtime` lets the recents list render the date without
         a second round-trip.
    What: Mirrors /api/list's image dict (name, path, image_url, thumb_url,
         sidecar) and appends `mtime` (epoch seconds). Sidecar JSON is parsed
         best-effort; a missing/corrupt sidecar yields None (never fatal).
    Test: exercised via GET /api/recent in tests/test_lightbox.py.
    """
    entry_rel = str(entry.relative_to(resolved_root))
    sidecar_path = entry.with_suffix(".json")
    sidecar: object = None
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            sidecar = None

    encoded_rel = quote(entry_rel, safe="/")
    return {
        "name": entry.name,
        "path": entry_rel,
        "image_url": f"/api/image?path={encoded_rel}",
        "thumb_url": f"/api/thumb?path={encoded_rel}",
        "sidecar": sidecar,
        "mtime": mtime,
    }


def _gather_images(directory: Path, recursive: bool) -> list[tuple[float, Path]]:
    """Collect (mtime, path) for image files in a directory, resilient to churn.

    Why: The recents scan walks a live output tree where files can be written or
         moved mid-scan; a single vanished file must never crash the request.
    What: Iterates the directory (rglob when recursive, to reach the nested
         `images/` subfolder xgen writes into), keeps files whose suffix is in
         _IMAGE_EXTENSIONS, and pairs each with its stat().st_mtime. Any per-entry
         OSError (file removed, unreadable) is skipped — no bare except.
    Test: exercised via GET /api/recent in tests/test_lightbox.py.
    """
    out: list[tuple[float, Path]] = []
    try:
        entries = list(directory.rglob("*") if recursive else directory.iterdir())
    except OSError:
        return out
    for entry in entries:
        if entry.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        try:
            if not entry.is_file():
                continue
            mtime = entry.stat().st_mtime
        except OSError:
            continue  # file vanished / became unreadable mid-scan
        out.append((mtime, entry))
    return out


def _collect_recent_images(resolved_root: Path, limit: int) -> list[dict[str, object]]:
    """Return up to `limit` most-recently-generated images, newest mtime first.

    Why: The gallery's default landing view is a compact "recents" list of the
         latest generated outputs across all date folders, not a single-folder
         grid.
    What: Collects loose images directly under root, then walks root/YYYY-MM-DD
         date folders newest-name-first (recursing into each to reach the nested
         `images/` subdir). Short-circuits once enough date-folder images have
         been gathered: because outputs are date-organised and file mtime tracks
         the folder date, older folders cannot hold newer images, so the rest of
         the tree is never statted. Everything collected is then sorted by mtime
         descending and sliced to `limit`. Scope is intentionally the standard
         output layout (root + YYYY-MM-DD folders); non-date subfolders are
         reachable via the normal folder browser, not recents.
    Test: two YYYY-MM-DD/images/ folders with controlled mtimes → newest-first,
         limit respected, null sidecar tolerated (tests/test_lightbox.py).
    """
    if not resolved_root.is_dir():
        return []

    collected: list[tuple[float, Path]] = []
    # Loose images directly under root (unusual, but keep them visible). Not
    # counted toward the short-circuit — their mtimes carry no folder ordering.
    collected.extend(_gather_images(resolved_root, recursive=False))

    try:
        date_dirs = sorted(
            (d for d in resolved_root.iterdir() if d.is_dir() and _DATE_DIR_RE.match(d.name)),
            key=lambda d: d.name,
            reverse=True,
        )
    except OSError:
        date_dirs = []

    date_gathered = 0
    for date_dir in date_dirs:
        imgs = _gather_images(date_dir, recursive=True)
        collected.extend(imgs)
        date_gathered += len(imgs)
        if date_gathered >= limit:
            break

    collected.sort(key=lambda pair: pair[0], reverse=True)
    return [_image_entry(entry, resolved_root, mtime) for mtime, entry in collected[:limit]]


# ---------------------------------------------------------------------------
# Static asset routes (SPA + tool pages) — one parametrized table
# ---------------------------------------------------------------------------
# The routes below (index/app.js/style.css, the /improve /generate /style
# /settings /infographic /video tool pages + their .js, and the
# shared vendored/no-build assets) are ~20 near-identical closures that each
# read one file under static/ and return it with a fixed Content-Type and
# Cache-Control. Describing them as data lets _register_static_assets()
# register them all with one loop instead of one closure per route.
# /credits is NOT in this table — it does server-side {{VERSION}} templating
# and stays its own route in create_lightbox_app().

_NO_STORE = "no-store"
_CACHE_FOREVER = "public, max-age=31536000, immutable"


class _StaticAsset(NamedTuple):
    """One static-asset route: URL path -> file under static/ + response shape.

    Why: Every field mirrors something the original per-route closures
         varied: the registered path, the file to read, its Content-Type,
         whether it needs the text/HTMLResponse leg or the bytes/Response
         leg, and its Cache-Control (or none).
    What: route — URL path passed to lb_app.get(). filename — path relative
         to static_dir. media_type — Content-Type used for the bytes leg (the
         html leg always serves text/html via HTMLResponse, unchanged from
         before). html — True to read_text()+HTMLResponse, False to
         read_bytes()+Response(media_type=...). cache_control — Cache-Control
         header value, or None to omit the header (matches "/", "/app.js",
         "/style.css", which set none today).
    Test: exercised via every route in _STATIC_ASSETS below, covered by
         tests/test_lightbox.py and tests/test_serve_settings.py.
    """

    route: str
    filename: str
    media_type: str
    html: bool
    cache_control: str | None


_STATIC_ASSETS: tuple[_StaticAsset, ...] = (
    # Home — the tool-launcher landing page. no-store (assets change between
    # versions/restarts, like the other tool pages).
    _StaticAsset("/", "home.html", "text/html", True, _NO_STORE),
    # Gallery — the recents/folder image browser (formerly served at "/").
    # Kept with no Cache-Control to match its historical "/" behaviour; its
    # own JS (app.js) and data endpoints (/api/list, /api/recent, /api/image,
    # /api/thumb) are unchanged and stay at their existing paths.
    _StaticAsset("/gallery", "index.html", "text/html", True, None),
    _StaticAsset("/app.js", "app.js", "application/javascript", False, None),
    _StaticAsset("/style.css", "style.css", "text/css", False, None),
    # Tool pages — HTML + JS pairs, all no-store (assets change between
    # versions/restarts, mirrors /improve's original rationale).
    _StaticAsset("/improve", "improve.html", "text/html", True, _NO_STORE),
    _StaticAsset("/improve.js", "improve.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/generate", "generate.html", "text/html", True, _NO_STORE),
    _StaticAsset("/generate.js", "generate.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/style", "style.html", "text/html", True, _NO_STORE),
    _StaticAsset("/style.js", "style.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/settings", "settings.html", "text/html", True, _NO_STORE),
    _StaticAsset("/settings.js", "settings.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/infographic", "infographic.html", "text/html", True, _NO_STORE),
    _StaticAsset("/infographic.js", "infographic.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/video", "video.html", "text/html", True, _NO_STORE),
    _StaticAsset("/video.js", "video.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/help", "help.html", "text/html", True, _NO_STORE),
    # Vendored/version-pinned bundles — cached forever (immutable).
    _StaticAsset(
        "/mermaid.min.js", "mermaid.min.js", "application/javascript", False, _CACHE_FOREVER
    ),
    _StaticAsset("/vendor/pico.min.css", "vendor/pico.min.css", "text/css", False, _CACHE_FOREVER),
    # Shared cross-page JS modules — no-store (change across app versions).
    _StaticAsset("/native-save.js", "native-save.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/theme.js", "theme.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/drop-guard.js", "drop-guard.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/upload-bytes.js", "upload-bytes.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/copy-image.js", "copy-image.js", "application/javascript", False, _NO_STORE),
    _StaticAsset("/error-copy.js", "error-copy.js", "application/javascript", False, _NO_STORE),
    _StaticAsset(
        "/output-status.js", "output-status.js", "application/javascript", False, _NO_STORE
    ),
    _StaticAsset("/favicon.svg", "favicon.svg", "image/svg+xml", False, _NO_STORE),
)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_lightbox_app(root: Path, config: AppConfig | None = None) -> FastAPI:
    """Build and return the xgen Lightbox FastAPI application.

    Why: Factory pattern lets tests inject an arbitrary root (e.g. tmp_path)
         without touching env vars or module-level state. Mirrors create_app().
    What: Creates a FastAPI instance; attaches the static SPA/tool-page routes
         (/, /app.js, /style.css, /improve, /style, /credits, /help, …) and the
         API routes (/api/list, /api/image, /api/thumb, DELETE /api/image,
         POST /api/clear). Browsing/serving routes are read-only. DELETE
         /api/image and POST /api/clear are the only routes that mutate the
         filesystem — both move files to the OS Trash via send2trash (never a
         hard delete) and are bounded to root by _safe_resolve(), same as
         every other path parameter in this module.
    Test: TestClient(create_lightbox_app(tmp_path)) → see tests/test_lightbox.py.
    """
    # The browse root is resolved FRESH per request (see _resolved_root below),
    # NOT frozen here, so the browse/recents views follow a changed output_root
    # (and, once it ships, an unlocked private vault) without a serve restart.
    static_dir = Path(__file__).parent / "static"

    def _resolved_root() -> Path:
        """Return the effective browse root for the current request.

        Why: Threads the freshly-resolved root through every route in place of
             a frozen closure variable so a runtime root change is honoured live.
        What: Delegates to _current_resolved_root(config, root); config is the
             AppConfig passed by the server mount (None for the standalone CLI).
        Test: Covered indirectly by every /api/* route test plus the live-follow
             test in tests/test_lightbox.py.
        """
        return _current_resolved_root(config, root)

    lb_app = FastAPI(
        title="xgen Lightbox",
        description="Browse and review generated images.",
    )

    # -----------------------------------------------------------------------
    # Static SPA + tool-page assets — registered from _STATIC_ASSETS
    # -----------------------------------------------------------------------

    def _register_static_asset(asset: _StaticAsset) -> None:
        """Register one GET route that serves a fixed static file.

        Why: ~20 lightbox routes only differ in path, filename, media type,
             and Cache-Control (see _STATIC_ASSETS above); this loop-friendly
             registrar replaces ~20 near-identical closures with one, while
             keeping each route's exact prior behavior — same path, same
             file, same Content-Type, same Cache-Control (or its absence).
        What: Reads the file fresh on every request (mirrors the prior
             per-route closures — no caching of file contents here beyond
             the thumbnail/markdown caches elsewhere in this module). HTML
             assets (asset.html) are read as text and returned as
             HTMLResponse, matching the prior response_class=HTMLResponse
             routes; others are read as bytes and returned as a generic
             Response with asset.media_type, matching the prior routes.
             Cache-Control is set only when asset.cache_control is not
             None — "/", "/app.js", "/style.css" pass headers=None exactly
             as before (no header emitted).
        Test: every route in _STATIC_ASSETS is exercised by
             tests/test_lightbox.py and tests/test_serve_settings.py
             (status, Content-Type, body, Cache-Control).
        """
        file_path = static_dir / asset.filename
        headers = {"Cache-Control": asset.cache_control} if asset.cache_control else None

        if asset.html:

            async def _serve_html() -> HTMLResponse:
                return HTMLResponse(content=file_path.read_text(encoding="utf-8"), headers=headers)

            lb_app.get(  # type: ignore[misc, unused-ignore]
                asset.route, response_class=HTMLResponse, include_in_schema=False
            )(_serve_html)
        else:

            async def _serve_bytes() -> Response:
                return Response(
                    content=file_path.read_bytes(), media_type=asset.media_type, headers=headers
                )

            lb_app.get(asset.route, include_in_schema=False)(_serve_bytes)  # type: ignore[misc, unused-ignore]

    for _asset in _STATIC_ASSETS:
        _register_static_asset(_asset)

    # -----------------------------------------------------------------------
    # /video-extend — legacy redirect into the unified Video page's Extend tab
    # -----------------------------------------------------------------------
    # The standalone Video Extend page was folded into /video behind a
    # Generate|Extend tab switch; the old route now 301-redirects to
    # /video#extend so bookmarks/old links land directly on the Extend tab
    # (video.js reads the #extend hash on load). No standalone HTML/JS asset
    # remains for it.

    @lb_app.get("/video-extend", include_in_schema=False)  # type: ignore[misc, unused-ignore]
    async def video_extend_redirect() -> RedirectResponse:
        return RedirectResponse(url="/video#extend", status_code=301)

    # -----------------------------------------------------------------------
    # Static Credits page — not in _STATIC_ASSETS: does {{VERSION}} templating
    # -----------------------------------------------------------------------

    @lb_app.get("/credits", response_class=HTMLResponse, include_in_schema=False)  # type: ignore[misc, unused-ignore]
    async def credits_index() -> HTMLResponse:
        """Serve the Credits page (app name, version, author, license, attributions).

        Why: Users reviewing a local-only app still want to know what version
             they're running and what it's built on/licensed under.
        What: Reads static/credits.html and injects xgen.__version__ server-side
             by replacing the "{{VERSION}}" placeholder — the version is never
             hardcoded in the template. Reuses style.css; no-store like the
             other tool pages (assets change between versions/restarts).
        Test: GET /credits -> 200, Content-Type includes text/html, body
             contains the real xgen.__version__ string.
        """
        html = (static_dir / "credits.html").read_text(encoding="utf-8")
        html = html.replace("{{VERSION}}", __version__)
        return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})

    # -----------------------------------------------------------------------
    # API: directory listing
    # -----------------------------------------------------------------------

    @lb_app.get("/api/list")  # type: ignore[misc, unused-ignore]
    async def api_list(
        path: str = Query(default="", description="Relative path within root ('' = root)"),
    ) -> dict[str, object]:
        """List a directory: subdirs, images, breadcrumbs, and optional readme_html.

        Why: The SPA needs structured directory metadata to render the browse UI
             and inline sidecar metadata without a second round-trip per image.
        What: Resolves path safely against root. Returns:
             - path: normalised relpath ('' for root)
             - breadcrumbs: [{name, path}] from root to current dir
             - dirs: [{name, path}] sorted by name
             - images: [{name, path, image_url, thumb_url, sidecar}] sorted by name
               where sidecar is the parsed JSON from the companion .json file or null
             - readme_html: rendered README.md in the directory or null
        Test: GET /api/list → 200 with dirs/images. GET /api/list?path=subdir
             returns breadcrumbs with two crumbs. GET /api/list?path=../../etc → 403.
        """
        resolved_root = _resolved_root()
        dir_path = _safe_resolve(resolved_root, path) if path else resolved_root

        if not dir_path.is_dir():
            raise HTTPException(status_code=404, detail=f"{path!r} is not a directory")

        rel = dir_path.relative_to(resolved_root)
        path_str = "" if not rel.parts else str(rel)

        # Breadcrumbs: always start with root.
        crumbs: list[dict[str, str]] = [{"name": "root", "path": ""}]
        accumulator = Path()
        for part in rel.parts:
            accumulator = accumulator / part
            crumbs.append({"name": part, "path": str(accumulator)})

        dirs: list[dict[str, str]] = []
        images: list[dict[str, object]] = []

        for entry in sorted(dir_path.iterdir(), key=lambda e: e.name.lower()):
            entry_rel = str(entry.relative_to(resolved_root))

            if entry.is_dir():
                dirs.append({"name": entry.name, "path": entry_rel})
            elif entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS:
                sidecar_path = entry.with_suffix(".json")
                sidecar: object = None
                if sidecar_path.is_file():
                    try:
                        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        sidecar = None

                encoded_rel = quote(entry_rel, safe="/")
                images.append(
                    {
                        "name": entry.name,
                        "path": entry_rel,
                        "image_url": f"/api/image?path={encoded_rel}",
                        "thumb_url": f"/api/thumb?path={encoded_rel}",
                        "sidecar": sidecar,
                    }
                )

        # README rendering — optional, never fatal.
        readme_html: str | None = None
        readme_file = dir_path / "README.md"
        if readme_file.is_file():
            try:
                readme_html = _render_markdown(readme_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                readme_html = None

        return {
            "path": path_str,
            "breadcrumbs": crumbs,
            "dirs": dirs,
            "images": images,
            "readme_html": readme_html,
        }

    # -----------------------------------------------------------------------
    # API: recents (default landing view)
    # -----------------------------------------------------------------------

    @lb_app.get("/api/recent")  # type: ignore[misc, unused-ignore]
    async def api_recent(
        limit: int = Query(default=20, description="Max recent images to return (clamped 1–200)"),
    ) -> dict[str, object]:
        """List the most-recently-generated images across all date folders.

        Why: The gallery defaults to a compact "recents" list — the newest
             generated outputs, newest-first — instead of a single-folder grid.
        What: Clamps limit to 1–200 (forgiving, never a 422), then walks the
             browse root and its YYYY-MM-DD date folders newest-first via
             _collect_recent_images(). Returns {"images": [...], "limit": N}
             where each image uses the SAME shape as /api/list's images[]
             (name, path, image_url, thumb_url, sidecar) plus an `mtime` epoch
             field for date rendering. The scan is confined to root and is
             resilient to files disappearing mid-scan.
        Test: GET /api/recent → newest-first, ≤ limit, includes mtime, reuses
             the /api/list shape, tolerates null sidecars (tests/test_lightbox.py).
        """
        limit = max(1, min(limit, 200))
        images = _collect_recent_images(_resolved_root(), limit)
        return {"images": images, "limit": limit}

    # -----------------------------------------------------------------------
    # API: full image
    # -----------------------------------------------------------------------

    @lb_app.get("/api/image")  # type: ignore[misc, unused-ignore]
    async def api_image(
        path: str = Query(..., description="Relative path to the image file"),
    ) -> FileResponse:
        """Serve the original image file at full resolution.

        Why: Lightbox overlay needs the full-res image for zoom/review.
        What: _safe_resolve() confines the path to root; extension is checked
             against _IMAGE_EXTENSIONS (mirrors the thumb route); FileResponse
             streams the file with the correct Content-Type.
             Returns 403 for traversal, 404 if not found, 415 for non-images.
        Test: GET /api/image?path=test.png → 200, Content-Type: image/png.
             GET /api/image?path=../../etc/passwd → 403.
             GET /api/image?path=README.md → 415.
        """
        img_path = _safe_resolve(_resolved_root(), path)
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Not a file")
        if img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Not a supported image type")
        media_type, _ = mimetypes.guess_type(str(img_path))
        return FileResponse(
            path=str(img_path),
            media_type=media_type or "application/octet-stream",
        )

    # -----------------------------------------------------------------------
    # API: thumbnail
    # -----------------------------------------------------------------------

    @lb_app.get("/api/thumb")  # type: ignore[misc, unused-ignore]
    async def api_thumb(
        path: str = Query(..., description="Relative path to the image file"),
        size: int = Query(
            default=_THUMB_SIZE_DEFAULT,
            ge=_THUMB_SIZE_MIN,
            le=_THUMB_SIZE_MAX,
            description="Bounding box in pixels (64–1024)",
        ),
    ) -> FileResponse:
        """Return an on-the-fly JPEG thumbnail, generated and cached on demand.

        Why: Full-resolution images may be 5+ MB each; thumbnails keep the image
             grid responsive even over a VPN or slow link (typical ~100 Mbps).
        What: _safe_resolve() confines path. _make_thumbnail() checks the disk
             cache (keyed by abs path + mtime + size); on miss generates via Pillow
             thumbnail() and saves as JPEG to the temp cache dir. Returns cache path
             as a JPEG FileResponse. size is clamped to [64, 1024].
        Test: GET /api/thumb?path=test.png → 200, Content-Type: image/jpeg,
             body is valid JPEG with dimensions ≤ size. Second call returns same
             content (no OSError). Traversal → 403.
        """
        img_path = _safe_resolve(_resolved_root(), path)
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Not a file")
        if img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Not a supported image type")
        cache_path = _make_thumbnail(img_path, size)
        return FileResponse(path=str(cache_path), media_type="image/jpeg")

    # -----------------------------------------------------------------------
    # API: delete a single image (Trash-based, recoverable)
    # -----------------------------------------------------------------------

    @lb_app.delete("/api/image")  # type: ignore[misc, unused-ignore]
    async def delete_image(
        path: str = Query(..., description="Relative path to the image file"),
    ) -> dict[str, object]:
        """Move a single image (and its sidecar/cached thumb) to the OS Trash.

        Why: Lets a reviewer discard a bad generation from the Lightbox overlay
             without leaving the browser. Trash-based (send2trash), not a hard
             delete, so it is recoverable via Finder.
        What: _safe_resolve() confines path exactly like every other route;
             extension is checked against _IMAGE_EXTENSIONS (mirrors /api/image,
             /api/thumb). _delete_image_and_sidecar() sends the image and its
             .json sidecar (if present) to Trash and purges the cached thumb.
             No render_lock — this is not a render, just a file move.
        Test: DELETE /api/image?path=alpha.png -> 200, {"deleted": "alpha.png",
             "sidecar_deleted": true/false}. Traversal/absolute path -> 403.
             Non-existent path -> 404. Non-image extension -> 415.
        """
        img_path = _safe_resolve(_resolved_root(), path)
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Not a file")
        if img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Not a supported image type")

        sidecar_deleted = _delete_image_and_sidecar(img_path)
        return {"deleted": path, "sidecar_deleted": sidecar_deleted}

    # -----------------------------------------------------------------------
    # API: clear a directory (non-recursive, Trash-based, recoverable)
    # -----------------------------------------------------------------------

    @lb_app.post("/api/clear")  # type: ignore[misc, unused-ignore]
    async def clear_directory(req: ClearRequest) -> dict[str, object]:
        """Move every image in one directory (not subdirectories) to the OS Trash.

        Why: Lets a reviewer bulk-discard a whole shoot/batch from the folder
             view. Deliberately non-recursive — mirrors /api/list's single-level
             semantics — so clearing a folder never touches nested subdirectories.
        What: _safe_resolve() confines req.path exactly like /api/list (empty
             path = root). Iterates dir_path.iterdir() (NOT rglob/recursive),
             and for each immediate-child file whose extension is in
             _IMAGE_EXTENSIONS, calls _delete_image_and_sidecar(). No render_lock
             — this is not a render, just a batch of file moves.
        Test: POST /api/clear {"path": "subdir"} -> 200, {"cleared": N, "path":
             "subdir"}; images in a nested sub-subdir are left untouched.
             Traversal/absolute path -> 403. Non-directory path -> 404.
        """
        resolved_root = _resolved_root()
        dir_path = _safe_resolve(resolved_root, req.path) if req.path else resolved_root
        if not dir_path.is_dir():
            raise HTTPException(status_code=404, detail=f"{req.path!r} is not a directory")

        rel = dir_path.relative_to(resolved_root)
        path_str = "" if not rel.parts else str(rel)

        cleared = 0
        for entry in dir_path.iterdir():
            if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS:
                _delete_image_and_sidecar(entry)
                cleared += 1

        return {"cleared": cleared, "path": path_str}

    return lb_app
