"""Native macOS desktop launcher: pywebview window over an in-process uvicorn server.

Why: `xflux serve` already exposes the Lightbox UI over HTTP, but that means a
     Terminal window, a browser tab, and manual server lifecycle management.
     A native window that owns the server's lifecycle (starts it on launch,
     lets process exit tear it down on quit) gives a real double-clickable
     desktop app experience while reusing 100% of the existing FastAPI +
     Lightbox stack — no separate UI implementation.
What: main() is the single entry point, used both by `xgen app` / `xflux app`
      and by the .app bundle's launcher script (`python -m xgen.desktop.launcher`).
      It picks a free ephemeral port, starts xgen.api.create_app() under
      uvicorn on a background daemon thread, then immediately creates a
      pywebview window (on the current, must-be-main-on-macOS thread) showing
      a branded inline splash — no blank window during boot. webview.start()
      runs _finish_boot on a background thread, which polls /v1/health and
      then swaps the splash for the live Lightbox URL (or shows an in-splash
      error on timeout). When the window is closed, webview.start() returns,
      the process exits, and the daemon uvicorn thread dies with it — no
      explicit shutdown or PID reaping is implemented or needed.
Test: The composable helpers (_find_free_port, _prepare_env, _build_server,
      _run_server_in_thread, _wait_for_health, _finish_boot,
      _write_app_info_file) are each unit-tested in isolation — see
      tests/test_desktop_launcher.py. main() itself calls webview.start(),
      which opens a real GUI window and blocks, so it is verified
      interactively (see docs/desktop.md) rather than in the automated test
      suite.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from xgen import __version__

if TYPE_CHECKING:
    import uvicorn
    import webview

logger = logging.getLogger(__name__)

#: Default native window size — generous enough for an image gallery grid.
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 860

#: Filename for the app-discovery file written under Application Support —
#: see _write_app_info_file.
_APP_INFO_FILENAME = "app.json"

#: Health-poll ceiling. Model loads are lazy (first job), so server boot to a
#: 200 from /v1/health is near-instant in practice; this only needs to be
#: generous enough to absorb a slow-starting machine, not a model load.
_HEALTH_POLL_TIMEOUT_S = 15.0
_HEALTH_POLL_INTERVAL_S = 0.1

#: Minimum wall-clock time the boot splash stays on screen before advancing to
#: the live UI. On a warm/fast local machine /v1/health answers within a few
#: milliseconds, so without a floor the splash is swapped for the home grid before
#: it ever visibly paints — the user sees the app (and no version line) instantly,
#: as if the app has no splash at all. Advancing at max(this floor, health-ready)
#: guarantees the branded splash — and the version it carries — is actually seen.
_DEFAULT_SPLASH_MIN_SECONDS = 1.5

#: Env var overriding _DEFAULT_SPLASH_MIN_SECONDS (set to 0 for an instant
#: advance in tests or for an impatient user). Parsed as a float; a malformed
#: value falls back to the default.
_SPLASH_MIN_SECONDS_ENV = "XGEN_SPLASH_MIN_SECONDS"

#: Set when the user clicks the boot splash to dismiss it early. Shared across
#: threads: _finish_boot (webview.start's background thread) waits on it while
#: holding the min-splash floor, and _DesktopApi.dismiss_splash (invoked on the
#: pywebview bridge thread by the splash's click handler) sets it.
#: threading.Event.set() is thread-safe, so no extra locking is needed. It only
#: ever short-circuits the ARTIFICIAL floor — never the health wait, which
#: _finish_boot always completes first — so a click can never navigate to
#: the home grid before the in-process server is actually up. Setting it when no boot
#: is in progress is harmless: no thread is waiting on it, so nothing navigates.
_splash_dismissed = threading.Event()

#: Name macOS should present for this process in the menu bar, the About item,
#: and (with the icon override) the Dock — see _apply_macos_app_identity.
_APP_DISPLAY_NAME = "xflux"

#: Env var (exported by the .app launcher script) pointing at the bundle's
#: xflux.icns, used to override the Dock/About icon so it isn't Python's rocket.
#: Absent when the launcher runs outside the .app (e.g. `xflux app`), in which
#: case the icon override is skipped — the name override still applies.
_APP_ICNS_ENV = "XGEN_APP_ICNS"

#: Ceiling for the `osascript` subprocess that imports a result into Photos —
#: generous enough to absorb Photos.app cold-launching (it may not already be
#: running), but bounded so a hung/misbehaving Photos never wedges the save
#: action forever. See _DesktopApi.save_to_photos.
_PHOTOS_IMPORT_TIMEOUT_S = 30.0

#: window.create_file_dialog()'s "save" dialog type — pywebview.FileDialog.SAVE's
#: underlying value (stable since the deprecated webview.SAVE_DIALOG constant,
#: which was also 30; pywebview 5.0-6.2 both agree). Hardcoded rather than
#: `from webview import FileDialog` so _DesktopApi.save_image stays callable
#: (and unit-testable against a stub window) without pywebview installed —
#: the `desktop` extra is optional and NOT part of the default `uv sync` /
#: CI dependency set (see pyproject.toml's `dev` group vs. `desktop` extra).
_SAVE_DIALOG_TYPE = 30

#: window.create_file_dialog()'s "choose folder" dialog type —
#: pywebview.FileDialog.FOLDER's underlying value (== the deprecated
#: webview.FOLDER_DIALOG constant, 20; OPEN=10, FOLDER=20, SAVE=30, stable
#: across pywebview 5.0-6.2). Hardcoded for the same reason as
#: _SAVE_DIALOG_TYPE: _DesktopApi.choose_output_dir must stay importable/
#: unit-testable against a stub window without pywebview installed (the
#: `desktop` extra is optional and absent from the CI dependency set).
_FOLDER_DIALOG_TYPE = 20

#: Branded boot splash shown in the window the instant it opens, before the
#: in-process server is confirmed healthy. Self-contained (inline SVG, no
#: external assets) so it renders offline with zero network round-trips. The
#: {{VERSION}} placeholder is substituted with the real semantic version at
#: module load — mirroring the credits page's pattern (see lightbox/app.py) —
#: so the boot splash carries the version (the About screen, _ABOUT_HTML, does
#: the same substitution for its own window).
#: `from xgen import __version__` is a plain module constant (no lazy-mflux
#: cost) and the parent `xgen` package is necessarily already imported by the
#: time this submodule loads.
_SPLASH_HTML = (
    (Path(__file__).parent / "splash.html")
    .read_text(encoding="utf-8")
    .replace("{{VERSION}}", __version__)
)

#: Dedicated "About xflux" panel shown in a SEPARATE, small window by the
#: application-menu About action (see _show_about). Unlike _SPLASH_HTML this is
#: NOT a boot affordance — it has NO loading spinner and no "Starting…" status:
#: nothing is loading when About is invoked (boot is long over), and the MAIN app
#: window is never touched. It carries the same branding + {{VERSION}} line as the
#: splash so the two look of-a-piece, but its whole-page click calls a DIFFERENT
#: bridge method (_AboutWindowApi.close, not dismiss_splash) that destroys just
#: the About window, leaving the app exactly as it was — the user is never
#: stranded. The {{VERSION}} placeholder is substituted at module load, mirroring
#: _SPLASH_HTML.
_ABOUT_HTML = (
    (Path(__file__).parent / "about.html")
    .read_text(encoding="utf-8")
    .replace("{{VERSION}}", __version__)
)

#: Dimensions for the small, non-resizable About window — a compact centered
#: panel, not a full app-sized window.
ABOUT_WINDOW_WIDTH = 420
ABOUT_WINDOW_HEIGHT = 340


def _find_free_port() -> int:
    """Return an ephemeral TCP port that was free at the moment of the call.

    Why: uvicorn needs a concrete port before it starts; binding port 0 asks
         the OS to allocate an unused one. Closing this probe socket before
         handing the port to uvicorn leaves a small TOCTOU race — another
         process could bind the same port in between. That risk is accepted
         as reasonable for a single-user local desktop app (not a shared
         server); a collision would surface as a clear uvicorn bind error
         rather than silent misbehaviour.
    What: Binds a socket to ("127.0.0.1", 0), reads the OS-assigned port,
         closes the socket, and returns the port number.
    Test: Call twice in a row; both calls return valid ephemeral-range port
         numbers. See tests/test_desktop_launcher.py.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _prepare_env() -> None:
    """Set environment variables required before the first `import xgen`.

    Why: xgen.cli instantiates a module-level AppConfig() at import time, and
         AppConfig (pydantic-settings) reads XGEN_* env vars at instantiation.
         Any env var meant to influence that config — most importantly
         XGEN_API_SERVE_LIGHTBOX, which must be on for the Lightbox UI to
         mount at "/" — must therefore be set before any xgen module is
         imported. An existing XGEN_HOME is left untouched so a user who
         already exported it (e.g. via the bin/xflux launcher script) keeps
         their chosen project root and .env resolution.
    What: Force-sets XGEN_API_SERVE_LIGHTBOX=1 — the desktop app's entire
         purpose is to display the Lightbox UI, so this is not optional.
         Does not read or write XGEN_HOME.
    Test: Clear XGEN_API_SERVE_LIGHTBOX, call _prepare_env(), assert it reads
         "1" afterward. See tests/test_desktop_launcher.py.
    """
    os.environ["XGEN_API_SERVE_LIGHTBOX"] = "1"


def _build_server(port: int) -> uvicorn.Server:
    """Build (but do not start) a uvicorn Server bound to 127.0.0.1:port.

    Why: Kept separate from _run_server_in_thread so callers (including
         tests) can construct a real server against a real create_app() —
         /v1/health never touches mflux or loads model weights — and drive
         it directly without opening a GUI window.
    What: Imports uvicorn and xgen.api.create_app lazily (both live behind
         the optional `desktop`/`api` extras), builds the FastAPI app via
         create_app(), and returns a uvicorn.Server configured to bind only
         127.0.0.1 with log_level="warning" (there is no terminal for a
         desktop-app user to read verbose per-request access logs).
    Test: _build_server(0) returns a uvicorn.Server whose .config.app is the
         FastAPI instance returned by create_app(). See
         tests/test_desktop_launcher.py.
    """
    import uvicorn  # noqa: PLC0415

    from xgen.api import create_app  # noqa: PLC0415

    fast_app = create_app()
    config = uvicorn.Config(fast_app, host="127.0.0.1", port=port, log_level="warning")
    return uvicorn.Server(config)


def _run_server_in_thread(server: uvicorn.Server) -> threading.Thread:
    """Start a uvicorn Server on a background daemon thread and return it.

    Why: pywebview's webview.start() must run on the macOS main thread (a
         Cocoa/AppKit requirement), so the HTTP server has to live elsewhere.
         A daemon thread means the server needs no explicit shutdown call —
         it dies immediately when the process exits (i.e. when the window is
         closed and webview.start() returns on the main thread).
    What: Wraps server.run() — uvicorn's synchronous entry point, which
         manages its own asyncio event loop internally — in a daemon Thread
         and starts it immediately.
    Test: Start a server built by _build_server on a free port; assert the
         returned thread is alive and GET /v1/health eventually returns 200.
         See tests/test_desktop_launcher.py.
    """
    thread = threading.Thread(target=server.run, name="xgen-desktop-uvicorn", daemon=True)
    thread.start()
    return thread


def _wait_for_health(
    port: int,
    timeout_s: float = _HEALTH_POLL_TIMEOUT_S,
    interval_s: float = _HEALTH_POLL_INTERVAL_S,
) -> None:
    """Poll GET /v1/health until it returns 200, or raise after timeout_s.

    Why: The native window must not open against a server that is not yet
         accepting connections (that would show a connection-refused page).
         Model loads are lazy (first job), so this only waits on
         process/socket readiness — near-instant in practice — while the
         timeout guards against a genuine startup failure (e.g. an exception
         inside the uvicorn thread, or the freed port having been re-claimed
         by another process in the TOCTOU window described in
         _find_free_port).
    What: Loops GET requests to http://127.0.0.1:<port>/v1/health every
         interval_s; any HTTP 200 response is treated as ready and returns
         immediately. Connection errors are expected during the brief
         startup window and are swallowed. Raises RuntimeError with a clear,
         actionable message if timeout_s elapses without a 200.
    Test: Point at a server that starts responding after a short delay;
         assert this returns without raising. Point at a port with nothing
         listening and a tiny timeout_s; assert RuntimeError is raised. See
         tests/test_desktop_launcher.py.
    """
    url = f"http://127.0.0.1:{port}/v1/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with contextlib.suppress(urllib.error.URLError, OSError):
            with urllib.request.urlopen(url, timeout=1.0) as response:  # noqa: S310
                if response.status == 200:
                    return
        time.sleep(interval_s)
    raise RuntimeError(
        f"xgen desktop server did not become healthy within {timeout_s:.0f}s "
        f"(polled {url}). Check for a port collision or a startup exception "
        "on the background uvicorn thread."
    )


def _app_info_path() -> Path:
    """Return the path to the app-discovery JSON file under Application Support.

    Why: Centralises the path so _write_app_info_file and its atexit cleanup
         agree on exactly one location, and reuses xgen.paths'
         _xflux_support_dir() (the same helper xgen.settings_store and
         xgen.paths' own presets/themes/style-templates dirs already use)
         instead of hardcoding "~/Library/Application Support/xflux" again.
    What: Returns _xflux_support_dir() / "app.json". Does not create the
          parent directory.
    Test: See tests/test_desktop_launcher.py — matches
         xgen.paths._xflux_support_dir() / "app.json".
    """
    from xgen.paths import (
        _xflux_support_dir,  # noqa: PLC0415 — lazy: avoids importing xgen at module load
    )

    return _xflux_support_dir() / _APP_INFO_FILENAME


def _remove_app_info_file(path: Path) -> None:
    """Best-effort delete of the app-discovery file on clean exit.

    Why: Registered via atexit so a reader (an external agent/tool driving
         the live app's REST API) does not find a stale port pointing at a
         process that has already quit. A leftover file is explicitly
         tolerated (see _write_app_info_file's Why note) — a reader verifies
         liveness via GET /v1/health on the recorded port — so this cleanup
         is a nicety, not a correctness requirement.
    What: Unlinks `path`, swallowing any OSError (missing file, permissions,
          etc.) — cleanup must never raise during interpreter shutdown.
    Test: See tests/test_desktop_launcher.py — removes an existing file;
         a missing file is a silent no-op.
    """
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _write_app_info_file(port: int) -> None:
    """Best-effort write of app.json for external discovery of the running app.

    Why: The desktop app serves the full /v1 REST API on an EPHEMERAL port
         chosen at launch (_find_free_port), which makes an already-running
         instance hard to find from outside the process — an agent or CLI
         tool that wants to drive the live app (rather than spawning a
         second `xflux serve`) has no way to learn the port. Writing a
         small, well-known JSON file to Application Support solves this
         without adding a discovery protocol. Must NEVER block or fail app
         launch: called right after the server is confirmed healthy (see
         _finish_boot), so any failure here (permissions, disk full) is
         logged and swallowed rather than propagated — a missing app.json
         just means external discovery degrades, not that the app fails to
         open.
    What: Writes {"port": port, "url": "http://127.0.0.1:<port>", "pid":
          os.getpid(), "started_at": <ISO 8601 UTC timestamp>} to
          _app_info_path() (creating the Application Support directory if
          needed), then registers _remove_app_info_file via atexit so a
          clean quit removes it (a stale file left behind after a crash/
          force-quit is acceptable — see _remove_app_info_file's Why note;
          a reader confirms liveness with GET /v1/health).
    Test: See tests/test_desktop_launcher.py — writes valid JSON with the
         documented keys to a tmp Application Support dir (XGEN_SUPPORT_DIR
         monkeypatched); a write failure (e.g. a read-only parent dir) is
         swallowed without raising.
    """
    try:
        path = _app_info_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        app_info = {
            "port": port,
            "url": f"http://127.0.0.1:{port}",
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(),
        }
        path.write_text(json.dumps(app_info, indent=2), encoding="utf-8")
        atexit.register(_remove_app_info_file, path)
    except OSError:
        logger.warning("Failed to write app-discovery file %s", _APP_INFO_FILENAME, exc_info=True)


def _decode_data_url(data_url: str) -> bytes:
    """Decode a `data:<mime>;base64,<payload>` URL to raw bytes.

    Why: _DesktopApi.save_image receives the result image as a data URL (the
         front end reads the blob via FileReader.readAsDataURL() before
         calling into the native bridge — see improve.js's
         saveViaNativeApi()), which is the only representation pywebview's
         JS↔Python bridge can pass as a plain JSON-serialisable string.
    What: Splits on the first comma and base64-decodes the payload. Raises
         ValueError if the input isn't a base64 data URL — a malformed
         argument must fail loudly rather than silently write garbage bytes
         to whatever path the user chose in the save dialog.
    Test: test_decode_data_url_round_trips and
         test_decode_data_url_rejects_malformed_input in
         tests/test_desktop_launcher.py.
    """
    header, _, payload = data_url.partition(",")
    if not payload or "base64" not in header:
        raise ValueError(f"Expected a base64 data URL, got: {data_url[:40]!r}")
    return base64.b64decode(payload)


def _photos_import_applescript(path: Path) -> str:
    """Build the AppleScript source that imports `path` into Photos.app.

    Why: `osascript -e '<script>'` is the standard way to drive Photos.app
         from a subprocess (Photos has no CLI or public non-AppleScript
         automation surface) — _DesktopApi.save_to_photos shells out to it.
    What: Escapes backslashes and double quotes in the POSIX path before
         embedding it in an AppleScript string literal (an unescaped `"` in
         the path would terminate the string early and either break the
         script or, worst case, inject unintended AppleScript), then wraps
         it in `tell application "Photos" to import POSIX file "<path>"`.
    Test: test_photos_import_applescript_escapes_quotes in
         tests/test_desktop_launcher.py.
    """
    escaped = str(path).replace("\\", "\\\\").replace('"', '\\"')
    return f'tell application "Photos" to import POSIX file "{escaped}"'


class _DesktopApi:
    """Native pywebview JS-API bridge, exposed to the front end as `window.pywebview.api`.

    Why: The Save/Save As buttons on the Improve screen (and the Lightbox
         gallery) used to save exclusively via an `<a download>` click (see
         improve.js's triggerDownload()). Chromium honours the `download`
         attribute as a same-tab Downloads-folder write; pywebview's
         embedded WKWebView on macOS does NOT — it treats the anchor as a
         plain navigation, so clicking Save replaced the entire app window
         with the raw image. Exposing native methods here lets the front end
         (which feature-detects `window.pywebview.api.*` — see the shared
         native-save.js) route the desktop app's Save through a real
         "Save As…" system dialog and a direct file write, and offers a
         second, desktop-only "Save to Photos" action with no browser
         equivalent — neither ever touches window navigation. The in-browser
         (non-desktop) path is untouched — it still uses
         triggerDownload()/the File System Access API, since window.pywebview
         does not exist there.
    What: Public methods save_image(data_url, suggested_name),
         save_to_photos(data_url, suggested_name), choose_output_dir(), and
         dismiss_splash(), all
         exposed automatically by pywebview.create_window(js_api=...) — every
         public method becomes `window.pywebview.api.<name>()` returning a
         Promise. dismiss_splash() lets the boot splash's click handler skip the
         artificial min-splash floor (see _splash_dismissed / _finish_boot).
         `self.window`
         is set by main() right after create_window() returns (the js_api
         instance is constructed before the window it will act on exists),
         so save_image is a no-op error until then — which in practice is
         always before the window is visible to a user. save_to_photos needs
         no window reference (Photos import is a headless subprocess call).
    Test: tests/test_desktop_launcher.py exercises save_image directly
         against a _StubWindow whose create_file_dialog is monkeypatched to
         return a chosen path, None (cancelled), or raise — covering the
         success, cancellation, and decode-error paths — and save_to_photos
         with subprocess.run monkeypatched to simulate a successful import, a
         non-zero osascript exit, and a missing-osascript OSError. The front
         end's feature-detection branch (native-save.js) is not unit-testable
         from Python; see docs/desktop.md for how it was verified
         interactively.
    """

    def __init__(self) -> None:
        self.window: webview.Window | None = None

    def save_image(self, data_url: str, suggested_name: str) -> dict[str, str | bool]:
        """Prompt a native "Save As…" dialog and write `data_url`'s bytes to the chosen path.

        Why: The one operation the desktop Save button needs that a browser
             download does not: a real file-system write with no window
             navigation involved anywhere in the path.
        What: Decodes `data_url` (_decode_data_url); opens
             window.create_file_dialog(_SAVE_DIALOG_TYPE, save_filename=...);
             normalises the backend-inconsistent return (Cocoa hands back a
             bare path str, others a 1-element sequence) to the full chosen
             path, writes the bytes and returns
             {"saved": True, "path": <path>}. Returns
             {"saved": False, "reason": "cancelled"} if the dialog is
             dismissed (create_file_dialog returns falsy), or
             {"saved": False, "reason": "error", "detail": <message>} on a
             decode failure or a write OSError — both are non-fatal to the
             caller (improve.js treats "cancelled" as silent, anything else
             as a surfaced error), and neither ever touches window.load_url
             or window.load_html.
        Test: test_save_image_writes_chosen_path,
             test_save_image_handles_cancelled_dialog,
             test_save_image_reports_decode_error in
             tests/test_desktop_launcher.py.
        """
        if self.window is None:
            return {"saved": False, "reason": "error", "detail": "window not ready"}

        try:
            payload = _decode_data_url(data_url)
        except ValueError as exc:
            return {"saved": False, "reason": "error", "detail": str(exc)}

        result = self.window.create_file_dialog(_SAVE_DIALOG_TYPE, save_filename=suggested_name)
        if not result:
            return {"saved": False, "reason": "cancelled"}

        # pywebview's SAVE-dialog return type is backend-inconsistent: the macOS
        # Cocoa backend returns the chosen path as a bare `str` (NSSavePanel.
        # filename()), while others return a 1-element sequence of paths. Indexing
        # `result[0]` on a bare string takes only its first character ("/"), so on
        # macOS every save wrote to the filesystem root and failed with
        # `FileExistsError: [Errno 17] File exists: '/'`. Normalise both shapes to
        # the full chosen path before writing.
        chosen = result if isinstance(result, str) else result[0]
        path = Path(chosen)
        try:
            path.write_bytes(payload)
        except OSError as exc:
            return {"saved": False, "reason": "error", "detail": str(exc)}
        return {"saved": True, "path": str(path)}

    def choose_output_dir(self) -> str | None:
        """Prompt a native "choose folder" dialog; return the chosen path (or None).

        Why: The Settings page's "Output location" control needs a real native
             folder picker inside the desktop app — a browser `<input>` can only
             take a typed path. This bridge method opens the system folder
             chooser; the JS layer then POSTs the returned path to
             PUT /v1/settings so the actual create + writability validation
             happens server-side (unified with the browser text-input path),
             never here. Persistence deliberately does NOT happen in this
             method.
        What: Opens window.create_file_dialog(_FOLDER_DIALOG_TYPE); normalises
             the backend-inconsistent return (macOS Cocoa hands back a bare
             path str, others a 1-element sequence) to the full chosen path and
             returns it as a str. Returns None when the window isn't ready yet,
             the user cancels (create_file_dialog returns falsy), or the dialog
             call raises — every failure mode is swallowed so the bridge never
             crashes the app (mirrors save_image / save_to_photos' contract).
        Test: test_choose_output_dir_returns_chosen_path,
             test_choose_output_dir_returns_string_dialog_result,
             test_choose_output_dir_handles_cancelled_dialog,
             test_choose_output_dir_swallows_dialog_error,
             test_choose_output_dir_before_window_is_set in
             tests/test_desktop_launcher.py.
        """
        if self.window is None:
            return None
        try:
            result = self.window.create_file_dialog(_FOLDER_DIALOG_TYPE)
        except Exception as exc:  # noqa: BLE001 - bridge must never crash the app
            logger.warning("choose_output_dir dialog failed: %s", exc)
            return None
        if not result:
            return None
        # Same backend-inconsistent return shape as save_image's SAVE dialog:
        # Cocoa returns a bare str, others a 1-element sequence. Normalise both.
        chosen = result if isinstance(result, str) else result[0]
        return str(chosen)

    def save_to_photos(self, data_url: str, suggested_name: str) -> dict[str, str | bool]:
        """Import `data_url`'s bytes into the macOS Photos library.

        Why: Photos has no browser equivalent and no public non-AppleScript
             automation surface — the only route in is writing the image to
             a real file, then handing that path to Photos via `osascript`.
             No dialog is involved (unlike save_image), so there is no
             "cancelled" outcome here — only success or an error.
        What: Decodes `data_url` (_decode_data_url) and writes it to a
             NamedTemporaryFile (suffix taken from `suggested_name`, default
             ".png"), then runs
             `osascript -e 'tell application "Photos" to import POSIX file
             "<temp path>"'` (_photos_import_applescript) via subprocess.run
             with a bounded timeout. Returns {"saved": True} on a zero exit
             code. Returns {"saved": False, "reason": "error", "detail": ...}
             on: a decode failure, a temp-file write OSError, a non-zero
             osascript exit (detail = its stderr, or the exit code if empty),
             an OSError running osascript itself (e.g. not found — this
             feature is macOS-only but must never crash on another
             platform), or a timeout. The temp file is always removed
             (success or failure) in a `finally` — nothing is left behind for
             the caller to clean up. Never raises — every failure mode is
             caught and reported in the returned dict, per this module's
             "no bare except / no silent crash" contract.
        Test: test_save_to_photos_imports_successfully,
             test_save_to_photos_reports_nonzero_osascript_exit,
             test_save_to_photos_reports_missing_osascript,
             test_save_to_photos_reports_decode_error, and
             test_save_to_photos_cleans_up_temp_file in
             tests/test_desktop_launcher.py, all with subprocess.run
             monkeypatched (never actually invokes osascript/Photos.app).
        """
        try:
            payload = _decode_data_url(data_url)
        except ValueError as exc:
            return {"saved": False, "reason": "error", "detail": str(exc)}

        suffix = Path(suggested_name).suffix or ".png"
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(payload)
                tmp_path = Path(tmp.name)
        except OSError as exc:
            return {"saved": False, "reason": "error", "detail": str(exc)}

        try:
            script = _photos_import_applescript(tmp_path)
            # Fixed argv, no shell=True, no user-controlled executable path.
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=_PHOTOS_IMPORT_TIMEOUT_S,
            )
            if proc.returncode != 0:
                detail = proc.stderr.strip() or f"osascript exited {proc.returncode}"
                return {"saved": False, "reason": "error", "detail": detail}
            return {"saved": True}
        except OSError as exc:
            # e.g. osascript not found (non-macOS) — surface, never raise.
            return {"saved": False, "reason": "error", "detail": str(exc)}
        except subprocess.TimeoutExpired:
            return {"saved": False, "reason": "error", "detail": "Photos import timed out"}
        finally:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)

    def dismiss_splash(self) -> dict[str, bool]:
        """Dismiss the boot splash early: skip the artificial min-splash floor.

        Why: A user who doesn't want to wait out the min-splash floor (see
             _DEFAULT_SPLASH_MIN_SECONDS) can click anywhere on the splash to
             advance to the home grid immediately. The splash's click
             handler reaches Python through this bridge method (the splash is
             loaded via load_html, not served over HTTP, so it can only call
             back via window.pywebview.api). This NEVER short-circuits the
             health wait — _finish_boot always finishes _wait_for_health before
             consulting the dismiss event — so a click can only skip the
             ARTIFICIAL floor, never navigate to a server that isn't up yet.
        What: Sets the module-level _splash_dismissed event and returns
             immediately. threading.Event.set() is thread-safe (this runs on
             pywebview's bridge thread; _finish_boot waits on the same event on
             its own thread), needs no window reference, and never raises — a
             no-op-safe call. When no boot is in progress (e.g. _finish_boot is
             long done and nothing is waiting on the event) it is harmless: it
             just sets an event with no waiter, so nothing navigates.
        Test: test_dismiss_splash_sets_module_event_and_is_harmless and the
             short-circuit tests in tests/test_desktop_launcher.py.
        """
        _splash_dismissed.set()
        return {"dismissed": True}


class _AboutWindowApi:
    """js_api bridge for the separate About window — its close() destroys it.

    Why: The About panel (about.html) is its OWN small pywebview window, not an
         overlay on the main app. Its whole-page click handler needs a way back
         to Python to dismiss itself; a per-window js_api gives it exactly one:
         `window.pywebview.api.close()` in the About window resolves to THIS
         object (each create_window() gets its own js_api). Keeping this separate
         from _DesktopApi (the main window's bridge) means the About window can
         only close itself — it has no save/photos/splash surface — and the main
         window's bridge is never involved in the About lifecycle.
    What: A single public method, close(), exposed as
         `window.pywebview.api.close()`. `self.window` is back-linked by
         _show_about right after create_window() returns (the js_api instance is
         constructed before the window exists — same pattern as _DesktopApi). It
         calls window.destroy() to close ONLY the About window (the app keeps
         running while the main window is open) and NEVER raises — a
         double-click, or a click after the window is already gone, is a safe
         no-op that reports {"closed": False}.
    Test: test_about_window_api_close_destroys_window,
         test_about_window_api_close_is_noop_before_window_set, and
         test_about_window_api_close_survives_destroy_error in
         tests/test_desktop_launcher.py, using a stub window that records
         destroy() (or raises from it) — no real webview.Window.
    """

    def __init__(self) -> None:
        self.window: webview.Window | None = None

    def close(self) -> dict[str, bool]:
        """Destroy the About window; a no-op (never raises) if it is already gone.

        Why: Called from the About panel's whole-page click handler (and safe to
             call more than once — e.g. a rapid double-click, or after the
             title-bar close already destroyed the window). Closing must NEVER
             raise back across the JS bridge or crash the app.
        What: If self.window is unset (bridge wired but no window — should not
             happen in practice) returns {"closed": False}. Otherwise calls
             window.destroy(), returning {"closed": True} on success or
             {"closed": False} if destroy() raises (already-destroyed window),
             logged at debug. Only the About window is destroyed; the main app
             window is untouched, so the app keeps running.
        Test: See _AboutWindowApi's Test note.
        """
        window = self.window
        if window is None:
            return {"closed": False}
        try:
            window.destroy()
        except Exception:  # already-closed window etc. — closing must never raise
            logger.debug("About window close: window already destroyed", exc_info=True)
            return {"closed": False}
        return {"closed": True}


def _splash_min_seconds() -> float:
    """Return the minimum splash-visible duration (seconds), env-overridable.

    Why: The floor that guarantees the branded splash actually paints (see
         _DEFAULT_SPLASH_MIN_SECONDS) must be overridable — 0 for an instant
         advance in the test suite (no real 1.5 s waits) or for an impatient
         user via XGEN_SPLASH_MIN_SECONDS.
    What: Reads XGEN_SPLASH_MIN_SECONDS; returns _DEFAULT_SPLASH_MIN_SECONDS
         when unset or unparseable (logged), else the parsed float clamped to
         a non-negative value.
    Test: test_splash_min_seconds_* in tests/test_desktop_launcher.py — default
         when unset, honoured when set (including 0), default on garbage.
    """
    raw = os.environ.get(_SPLASH_MIN_SECONDS_ENV)
    if raw is None:
        return _DEFAULT_SPLASH_MIN_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning(
            "Ignoring malformed %s=%r; using default %.1fs",
            _SPLASH_MIN_SECONDS_ENV,
            raw,
            _DEFAULT_SPLASH_MIN_SECONDS,
        )
        return _DEFAULT_SPLASH_MIN_SECONDS


def _finish_boot(
    window: webview.Window,
    port: int,
    *,
    min_splash_seconds: float | None = None,
    dismiss_event: threading.Event | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> None:
    """Background-thread callback: wait for server health, then swap in the UI.

    Why: webview.start(func=...) runs `func` on its own background thread once
         the native event loop is up, which is exactly where the (potentially
         several-hundred-ms) health poll belongs — the splash is already on
         screen by the time this runs, so the boot wait is invisible rather
         than a blank window. On a warm local server /v1/health answers almost
         instantly, which would swap the splash for the home grid before it visibly
         paints; so the advance is gated on max(min-splash-floor, health-ready)
         — the splash (and its version line) is guaranteed to be seen. Sleeping
         the remainder here is safe: this runs on webview.start's background
         thread, not the Cocoa main thread that drives the window. Keeping this
         separate from main() lets it be unit-tested against a fake window
         object (and injected clock/sleep) without opening a real GUI. The
         app-discovery file (_write_app_info_file) is written here — AFTER
         health is confirmed, not right after the port is chosen — so a reader
         that finds app.json can trust GET /v1/health on that port will respond.
    What: Captures a monotonic start, calls _wait_for_health(port); on success,
          waits out any remainder of min_splash_seconds still owed (0 if health
          already took longer than the floor) — but INTERRUPTIBLY: the wait is
          dismiss_event.wait(remaining), so a user clicking the splash (which
          sets the event via _DesktopApi.dismiss_splash) advances immediately
          instead of sitting out the full floor. This only short-circuits the
          artificial floor; health was already awaited above, so a click can
          never navigate before the server is up (a click that lands BEFORE
          health is ready just pre-sets the event — this function still finishes
          _wait_for_health first, then the wait returns instantly). Then writes
          the app-discovery file (_write_app_info_file — best-effort, never
          raises) and navigates the already-open window to the live Lightbox
          Home (/) — the tool-launcher landing page, a grid of tool tiles
          (Generate/Improve/Apply Style/Infographic/Video + Gallery/Settings/
          Help/Credits) — via window.load_url() — the sole navigation,
          fired exactly once. On failure (RuntimeError from a timeout), reveals
          the splash's error panel via window.evaluate_js() — swapping
          #boot-status for #boot-error — immediately (no min-splash wait; there
          is an error to surface), instead of hanging on the spinner forever;
          app.json is NOT written in that case. min_splash_seconds defaults to
          _splash_min_seconds() (env-driven) when None; dismiss_event defaults to
          the module-level _splash_dismissed when None; monotonic is injectable
          for deterministic testing.
    Test: test_finish_boot_loads_home_grid_on_success,
          test_finish_boot_shows_error_on_timeout,
          test_finish_boot_enforces_min_splash_duration /
          test_finish_boot_zero_min_splash_advances_immediately, and the
          dismiss short-circuit tests in tests/test_desktop_launcher.py, all
          using a stub window (no real webview.Window) and an injected
          clock/fake-or-preset event (no real 1.5 s waits).
    """
    if min_splash_seconds is None:
        min_splash_seconds = _splash_min_seconds()
    if dismiss_event is None:
        dismiss_event = _splash_dismissed
    started_at = monotonic()
    try:
        _wait_for_health(port)
    except RuntimeError as exc:
        message = json.dumps(str(exc))
        window.evaluate_js(
            "document.getElementById('boot-status').hidden = true;"
            "document.getElementById('boot-hint').hidden = true;"
            "document.getElementById('boot-error').hidden = false;"
            f"document.getElementById('boot-error-detail').textContent = {message};"
        )
        return
    remaining = min_splash_seconds - (monotonic() - started_at)
    if remaining > 0:
        # Interruptible floor: return as soon as `remaining` elapses OR the user
        # clicks the splash (dismiss_event set), whichever comes first. Never
        # gates the health wait — that always completed above.
        dismiss_event.wait(remaining)
    _write_app_info_file(port)
    window.load_url(f"http://127.0.0.1:{port}/")


def _show_about(
    state: dict[str, webview.Window | None],
    create_window: Callable[..., webview.Window | None],
) -> None:
    """Open (or re-focus) the separate, spinner-less About window.

    Why: The native "About xflux" menu action must show an About screen WITHOUT
         disturbing the running app. Loading About into the main window (the
         earlier approach) stranded the user on a dead-end screen; instead this
         spawns a small, dedicated child window and leaves the main window
         exactly as it was. Because the About panel is its own window, closing
         it (title-bar button or a whole-panel click → _AboutWindowApi.close →
         destroy) returns the user to the untouched app with nothing to "navigate
         back" to — the whole stranding problem disappears. Only ONE About window
         is kept at a time: a second invocation while one is open re-focuses the
         existing panel instead of stacking duplicates (`state` tracks it, and an
         `events.closed` handler clears the tracker so a later click opens a fresh
         one).
    What: If `state["window"]` still holds an open About window, brings it to the
          front (best-effort `.show()`) and returns. Otherwise builds an
          _AboutWindowApi, calls `create_window("About xflux", html=_ABOUT_HTML,
          width/height=ABOUT_WINDOW_*, resizable=False, js_api=...)`, back-links
          the new window onto the api (so close() can destroy it), records it in
          `state`, and subscribes an `events.closed` handler that resets
          `state["window"]` to None. `create_window` is injected (defaults, in
          main(), to `webview.create_window`) so this is unit-testable against a
          fake window factory with no real GUI. A None return from create_window
          (pywebview's "called from the wrong place" signal) is tolerated.
    Test: test_show_about_creates_separate_window,
          test_show_about_focuses_existing_window_instead_of_duplicating, and
          test_show_about_closed_event_clears_tracker in
          tests/test_desktop_launcher.py, using a fake create_window and a stub
          window that records create/destroy/show and exposes an events.closed
          subscription point — no real webview.Window, no GUI.
    """
    existing = state.get("window")
    if existing is not None:
        # Already open — bring it forward rather than opening a second panel.
        with contextlib.suppress(Exception):
            existing.show()
        return

    about_api = _AboutWindowApi()
    about_window = create_window(
        "About xflux",
        html=_ABOUT_HTML,
        width=ABOUT_WINDOW_WIDTH,
        height=ABOUT_WINDOW_HEIGHT,
        resizable=False,
        js_api=about_api,
    )
    # create_window returns None only when called from an unsupported context;
    # nothing to track or wire up in that case.
    if about_window is None:
        return
    about_api.window = about_window
    state["window"] = about_window

    def _forget() -> None:
        # Runs when the About window closes (title-bar button OR close() →
        # destroy()); drop the reference so the next About click opens a fresh
        # panel instead of trying to re-focus a dead window.
        state["window"] = None

    with contextlib.suppress(Exception):
        about_window.events.closed += _forget


def _apply_macos_app_identity() -> None:
    """Best-effort: make macOS present this process as 'xflux', not 'Python'.

    Why: The .app launcher execs a bare `python -m xgen.desktop.launcher`, so
         the running process is a generic Python interpreter. macOS derives the
         bold application-menu title, the About item, and (by default) the Dock
         icon from the *running executable's* bundle — Python's — not from the
         xflux.app wrapper's Info.plist. So the menu bar reads "Python", the
         About item is "About Python", and the Dock shows the Python rocket.
         Overriding CFBundleName / CFBundleDisplayName on the live main-bundle
         info dictionary before AppKit builds the menu is the well-precedented
         fix for the name; setting the application icon image from the bundle's
         .icns (passed via XGEN_APP_ICNS by the launcher) corrects the icon.
    What: macOS-only (no-op elsewhere). Lazily imports PyObjC inside a try — if
         the desktop extra isn't installed (e.g. run outside `--extra desktop`,
         or on CI) it degrades to a logged no-op and never raises. Mutates the
         mutable main-bundle info dictionary to set the display name, then, if
         XGEN_APP_ICNS points at a readable .icns, sets it as the application
         icon image. Each step is independently guarded so a failure in one
         (or a missing icon path) never blocks the other or app launch.
    Test: test_apply_macos_app_identity_noop_off_darwin and
         test_apply_macos_app_identity_survives_missing_pyobjc in
         tests/test_desktop_launcher.py (the live AppKit menu-bar/Dock effect is
         GUI-only and verified interactively — see docs/desktop.md).
    """
    if sys.platform != "darwin":
        return
    try:
        from Foundation import NSBundle  # noqa: PLC0415
    except ImportError:
        logger.debug("PyObjC/Foundation unavailable; skipping macOS app-identity override")
        return

    bundle = NSBundle.mainBundle()
    if bundle is not None:
        info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
        if info is not None:
            info["CFBundleName"] = _APP_DISPLAY_NAME
            info["CFBundleDisplayName"] = _APP_DISPLAY_NAME

    icns_path = os.environ.get(_APP_ICNS_ENV)
    if not icns_path or not Path(icns_path).is_file():
        return
    try:
        from AppKit import NSApplication, NSImage  # noqa: PLC0415
    except ImportError:
        logger.debug("PyObjC/AppKit unavailable; skipping Dock-icon override")
        return
    image = NSImage.alloc().initWithContentsOfFile_(icns_path)
    if image is not None and image.isValid():
        NSApplication.sharedApplication().setApplicationIconImage_(image)


def _remove_default_about_item() -> None:
    """Drop pywebview's generic-panel 'About' item so only our About one remains.

    Why: pywebview always builds the bold macOS application menu (titled
         'xflux' after _apply_macos_app_identity) with an 'About xflux' item
         hardwired to `orderFrontStandardAboutPanel:` — the generic grey macOS
         About panel — and exposes no public API to redefine it (see
         _add_app_menu in pywebview's cocoa backend). main() adds OUR own
         'About xflux' item (which opens the dedicated About window) into that
         same application menu via the `__app__` magic-title menu, but
         pywebview's default one sits above it, so the user would see TWO 'About
         xflux' items and the top (standard) one would open the generic panel,
         not our About window. Removing the default item here leaves exactly one
         'About xflux' — ours — that opens the branded, versioned About window,
         matching what the user expects.
    What: macOS-only (no-op elsewhere), best-effort — degrades to a logged
         no-op if PyObjC is unavailable and never raises (a menu tidy must
         never crash or block launch). The menu is built by pywebview on the
         main thread only once its run loop is running, so the edit is deferred
         onto the main thread via AppHelper.callAfter. That callback walks the
         application (index-0) submenu, removes the item whose action is
         `orderFrontStandardAboutPanel:`, and tidies the separator pywebview
         inserted below it (now leading). Our 'About xflux' is untouched — its
         action is pywebview's own menu-trampoline selector, not
         `orderFrontStandardAboutPanel:`.
    Test: test_remove_default_about_item_noop_off_darwin and
         test_remove_default_about_item_survives_missing_pyobjc in
         tests/test_desktop_launcher.py (the live menu edit is GUI-only and
         verified interactively — see docs/desktop.md).
    """
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication  # noqa: PLC0415
        from PyObjCTools import AppHelper  # noqa: PLC0415
    except ImportError:
        logger.debug("PyObjC unavailable; leaving pywebview's default About menu item in place")
        return

    def _dedupe() -> None:
        try:
            app = NSApplication.sharedApplication()
            main_menu = app.mainMenu()
            if main_menu is None or main_menu.numberOfItems() == 0:
                return
            app_menu = main_menu.itemAtIndex_(0).submenu()
            if app_menu is None:
                return
            for i in range(app_menu.numberOfItems()):
                action = app_menu.itemAtIndex_(i).action()
                if action is not None and str(action) == "orderFrontStandardAboutPanel:":
                    app_menu.removeItemAtIndex_(i)
                    # pywebview puts a separator between the default About and
                    # our custom items; with the default gone it would lead the
                    # menu, so drop it too.
                    if app_menu.numberOfItems() > 0 and app_menu.itemAtIndex_(0).isSeparatorItem():
                        app_menu.removeItemAtIndex_(0)
                    return
        except Exception:  # a best-effort menu tidy must never crash the app
            logger.debug("Could not remove the default About menu item", exc_info=True)

    AppHelper.callAfter(_dedupe)


def main() -> None:
    """Launch the xflux desktop app: in-process server + native window.

    Why: Single entry point for both the `xgen app` / `xflux app` CLI command
         and the double-clickable .app bundle (whose launcher script execs
         `uv run python -m xgen.desktop.launcher`). Owns the full app
         lifecycle end to end. The window is created against the branded
         splash immediately — before the server is confirmed healthy — so
         the user sees the app's own chrome instead of a blank window during
         the (usually sub-second) boot gap.
    What: Sets required env vars (_prepare_env), picks a free ephemeral port
         (_find_free_port), builds and starts a uvicorn server for
         xgen.api.create_app() on a background daemon thread (_build_server,
         _run_server_in_thread) — but does NOT block on health yet. Then, on
         THIS thread (must be the process main thread on macOS), creates a
         pywebview window loaded with the inline splash HTML, wired to a
         _DesktopApi instance via js_api= (so the front end's Save/Save to
         Photos buttons can call window.pywebview.api.save_image — a native
         "Save As…" dialog + direct file write, never a window-navigating
         `<a download>` — and .save_to_photos, an osascript-driven Photos
         import), and calls webview.start(func=_finish_boot, args=(window, port),
         menu=[...]): pywebview runs _finish_boot on a background thread once
         its event loop is up, which polls /v1/health, holds the splash for at
         least the min-splash floor (see _finish_boot), and then swaps it for
         the live Lightbox home grid (or shows an in-splash error on
         timeout), while webview.start() itself blocks the main thread showing
         the window until it's closed. Just before webview.start,
         _apply_macos_app_identity() renames the process from "Python" to
         "xflux" (menu bar / About) and sets the Dock icon — best-effort,
         macOS-only, never fatal. The standard application-menu "About xflux"
         action opens a small, separate About window (_show_about) — spinner-less
         and leaving the main window untouched — without re-running _finish_boot:
         our About item is injected into the app menu via the "__app__" magic
         title and pywebview's default generic-panel "About" is removed
         (_remove_default_about_item) so exactly one "About xflux" — ours —
         remains. The daemon server thread is torn down implicitly by process
         exit.
    Test: Not exercised directly by the automated suite (webview.start()
         opens a real GUI window and blocks the calling thread). Each helper
         it composes — including _finish_boot — is unit-tested individually
         — see tests/test_desktop_launcher.py — and docs/desktop.md
         documents the interactive verification steps for the window itself.
    """
    _prepare_env()

    port = _find_free_port()
    server = _build_server(port)
    _run_server_in_thread(server)

    import webview  # noqa: PLC0415
    from webview.menu import Menu, MenuAction  # noqa: PLC0415

    desktop_api = _DesktopApi()
    window = webview.create_window(
        "xflux",
        html=_SPLASH_HTML,
        width=DEFAULT_WINDOW_WIDTH,
        height=DEFAULT_WINDOW_HEIGHT,
        background_color="#0a0b14",
        js_api=desktop_api,
    )
    # create_window() only returns None when called *after* webview.start()
    # from within another callback — not the case for this, its first call.
    assert window is not None, "create_window() unexpectedly returned None"
    # desktop_api is constructed before the window it will act on exists, so
    # the back-reference is completed here, right after create_window()
    # returns — see _DesktopApi's Why note.
    desktop_api.window = window

    # Tracks the single open About window (see _show_about) so a repeat "About
    # xflux" click re-focuses it instead of stacking duplicates. Mutated only on
    # the main thread (menu callback / the window's own closed event).
    about_state: dict[str, webview.Window | None] = {"window": None}

    def _about() -> None:
        """Native "About xflux" menu callback: open the separate About window.

        Spawns a small, dedicated About window (via _show_about →
        webview.create_window) and leaves the MAIN window completely untouched —
        it never navigates the app or re-runs boot. Clicking the About panel (or
        its title-bar close button) destroys just that window and returns the
        user to the still-running app. A second click while the About window is
        open re-focuses it rather than opening a duplicate. create_window from a
        menu callback runs on the macOS main thread (AppKit dispatches menu
        actions there), which is where pywebview requires window creation.
        """
        _show_about(about_state, webview.create_window)

    # Rename the process from "Python" to "xflux" (and set the Dock icon) before
    # AppKit builds the menu bar inside webview.start — best-effort, never fatal.
    _apply_macos_app_identity()

    # Inject our splash "About xflux" INTO the standard application menu (the
    # "__app__" magic title), then remove pywebview's default generic-panel
    # "About xflux" so the single item the user reaches shows the splash. The
    # removal is deferred onto the main thread (AppHelper.callAfter) because the
    # menu is only built once webview.start's run loop starts.
    app_menu = [Menu("__app__", [MenuAction("About xflux", _about)])]
    _remove_default_about_item()
    webview.start(_finish_boot, (window, port), menu=app_menu)


if __name__ == "__main__":
    main()
